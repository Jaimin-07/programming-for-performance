// CS610 Assignment 3, Problem 1
// uint64 inclusive scan: CPU reference, CTE basic/streamed, UVM basic/prefetch+advice.
// Usage: prob1.out <N or 2^k> [device_memory_limit_GiB=2]; 0 disables the limit.
// Unsigned sums intentionally wrap modulo 2^64. No scan libraries are used.
#include <algorithm>
#include <cerrno>
#include <climits>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using std::cout;
using std::endl;

#define cudaCheckError(call) gpuAssert((call), __FILE__, __LINE__)
inline void gpuAssert(cudaError_t code, const char* file, int line,
                      bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

static void hint_check(cudaError_t code, const char* what) {
  if (code != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(code));
    exit(EXIT_FAILURE);
  }
}

constexpr int BLK = 256;           // threads per block (all kernels)
constexpr int ITEMS = 4;           // items per thread in the optimized scan
    // elements per block, basic kernel
     // log2(TILE_BASIC)
constexpr int TILE_OPT = BLK * ITEMS;
constexpr int SHIFT_OPT = 10;      // log2(TILE_OPT)
constexpr int NS = 3;              // streams used by the pipelined versions
constexpr uint64_t GiB = 1ull << 30;

static_assert((1 << SHIFT_OPT) == TILE_OPT, "shift mismatch");

static cudaError_t prefetch_to(const void* p, size_t bytes, int device,
                               cudaStream_t st) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
  cudaMemLocation loc{};
  if (device == cudaCpuDeviceId) {
    loc.type = cudaMemLocationTypeHost;
    loc.id = 0;
  } else {
    loc.type = cudaMemLocationTypeDevice;
    loc.id = device;
  }
  return cudaMemPrefetchAsync(p, bytes, loc, 0, st);
#else
  return cudaMemPrefetchAsync(p, bytes, device, st);
#endif
}

static cudaError_t advise(const void* p, size_t bytes, cudaMemoryAdvise adv,
                          int device) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
  cudaMemLocation loc{};
  if (device == cudaCpuDeviceId) {
    loc.type = cudaMemLocationTypeHost;
    loc.id = 0;
  } else {
    loc.type = cudaMemLocationTypeDevice;
    loc.id = device;
  }
  return cudaMemAdvise(p, bytes, adv, loc);
#else
  return cudaMemAdvise(p, bytes, adv, device);
#endif
}

template <int B, int I>
__global__ void __launch_bounds__(B)
    scan_block_opt(const uint64_t* in, uint64_t* out, uint64_t* sums,
                   uint64_t n) {
  constexpr int NW = B / 32;
  constexpr uint64_t TILE = (uint64_t)B * I;
  __shared__ unsigned long long wtot[NW];

  const uint64_t base = (uint64_t)blockIdx.x * TILE;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int w = t >> 5;
  const uint64_t off = base + (uint64_t)t * I;
  const bool full = (base + TILE <= n);

  unsigned long long v[I];
  if (full) {
    const ulonglong2* p = reinterpret_cast<const ulonglong2*>(in + off);
#pragma unroll
    for (int j = 0; j < I / 2; j++) {
      const ulonglong2 x = p[j];
      v[2 * j] = x.x;
      v[2 * j + 1] = x.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < I; j++)
      v[j] = (off + j < n) ? in[off + j] : 0ull;
  }

#pragma unroll
  for (int j = 1; j < I; j++)
    v[j] += v[j - 1];
  const unsigned long long tsum = v[I - 1];

  unsigned long long x = tsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const unsigned long long y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d)
      x += y;
  }
  if (lane == 31)
    wtot[w] = x;
  __syncthreads();

  if (w == 0) {
    unsigned long long sw = (lane < NW) ? wtot[lane] : 0ull;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const unsigned long long y = __shfl_up_sync(0xffffffffu, sw, d);
      if (lane >= d)
        sw += y;
    }
    if (lane < NW)
      wtot[lane] = sw;
  }
  __syncthreads();

  const unsigned long long excl = x - tsum + (w > 0 ? wtot[w - 1] : 0ull);
#pragma unroll
  for (int j = 0; j < I; j++)
    v[j] += excl;

  if (full) {
    ulonglong2* p = reinterpret_cast<ulonglong2*>(out + off);
#pragma unroll
    for (int j = 0; j < I / 2; j++) {
      ulonglong2 y;
      y.x = v[2 * j];
      y.y = v[2 * j + 1];
      p[j] = y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < I; j++)
      if (off + j < n)
        out[off + j] = v[j];
  }
  if (sums != nullptr && t == B - 1)
    sums[blockIdx.x] = v[I - 1];
}

__global__ void add_offsets(uint64_t* out, const uint64_t* sums, uint64_t n,
                            int tile_shift, const uint64_t* carry) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const uint64_t b = i >> tile_shift;
  uint64_t off = 0;
  if (sums != nullptr && b > 0)
    off = sums[b - 1];
  if (carry != nullptr)
    off += *carry;
  out[i] += off;
}

__global__ void set_carry(uint64_t* carry, const uint64_t* last) {
  *carry = *last;
}

struct ScanPlan {
  int shift = 0;
  uint64_t tile = 0;
  std::vector<uint64_t> cnt;     // cnt[l]: elements at level l (for nmax)
  std::vector<uint64_t*> sums;   // sums[l], l >= 1: device arrays
};

static ScanPlan make_plan(uint64_t nmax, int shift) {
  ScanPlan P;
  P.shift = shift;
  P.tile = 1ull << shift;
  P.cnt.push_back(nmax);
  P.sums.push_back(nullptr);
  while (P.cnt.back() > P.tile) {
    const uint64_t nb = (P.cnt.back() + P.tile - 1) >> shift;
    P.cnt.push_back(nb);
    uint64_t* d = nullptr;
    cudaCheckError(cudaMalloc(&d, nb * sizeof(uint64_t)));
    P.sums.push_back(d);
  }
  return P;
}

static void free_plan(ScanPlan& P) {
  for (size_t l = 1; l < P.sums.size(); l++)
    cudaCheckError(cudaFree(P.sums[l]));
  P.sums.clear();
  P.cnt.clear();
}

static void launch_block_scan(const uint64_t* in, uint64_t* out, uint64_t* sums,
                              uint64_t n, uint64_t nb,
                              cudaStream_t st) {
  scan_block_opt<BLK, ITEMS><<<(unsigned)nb, BLK, 0, st>>>(in, out, sums, n);
  cudaCheckError(cudaGetLastError());
}

static int scan_phase1(const uint64_t* in, uint64_t* out, uint64_t n,
                       ScanPlan& P, cudaStream_t st) {
  std::vector<uint64_t> cs; // element count per level for this n
  const uint64_t* i_ = in;
  uint64_t* o_ = out;
  uint64_t c = n;
  int j = 0;
  while (true) {
    cs.push_back(c);
    const uint64_t nb = (c + P.tile - 1) >> P.shift;
    uint64_t* s = (nb > 1) ? P.sums[j + 1] : nullptr;
    launch_block_scan(i_, o_, s, c, nb, st);
    if (nb <= 1)
      break;
    i_ = o_ = P.sums[j + 1];
    c = nb;
    j++;
  }
  for (int l = j - 1; l >= 1; --l) {
    add_offsets<<<(unsigned)((cs[l] + 255) / 256), 256, 0, st>>>(
        P.sums[l], P.sums[l + 1], cs[l], P.shift, nullptr);
    cudaCheckError(cudaGetLastError());
  }
  return j;
}

static void scan_phase2(uint64_t* out, uint64_t n, ScanPlan& P, int top,
                        const uint64_t* carry, cudaStream_t st) {
  if (top == 0 && carry == nullptr)
    return;
  add_offsets<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(
      out, top >= 1 ? P.sums[1] : nullptr, n, P.shift, carry);
  cudaCheckError(cudaGetLastError());
}

using Clock = std::chrono::steady_clock;
static double now_ms() {
  return std::chrono::duration<double, std::milli>(
             Clock::now().time_since_epoch())
      .count();
}

__host__ void generate_random(uint64_t* a, uint64_t n, uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (uint64_t i = 0; i < n; i++)
    a[i] = rng();
}

__host__ void inclusive_prefix_sum(const uint64_t* input, uint64_t* output,
                                   uint64_t n) {
  if (n == 0)
    return;
  output[0] = input[0];
  for (uint64_t i = 1; i < n; i++)
    output[i] = output[i - 1] + input[i];
}

__host__ bool check_result(const uint64_t* w_ref, const uint64_t* w_opt,
                           const uint64_t size) {
  for (uint64_t i = 0; i < size; i++) {
    if (w_ref[i] != w_opt[i]) {
      cout << "Differences found between the two arrays (first at index " << i
           << ": expected " << w_ref[i] << ", got " << w_opt[i] << ")\n";
      return false;
    }
  }
  return true;
}

static uint64_t round_down(uint64_t x, uint64_t m) { return (x / m) * m; }
static uint64_t round_up(uint64_t x, uint64_t m) { return ((x + m - 1) / m) * m; }

static void* alloc_aligned(size_t bytes) {
  bytes = round_up(bytes ? bytes : 1, 4096);
  void* p = std::aligned_alloc(4096, bytes);
  if (!p) {
    fprintf(stderr, "host allocation of %zu bytes failed\n", bytes);
    exit(EXIT_FAILURE);
  }
  return p;
}

// A single driver implements synchronous CTE and the three-stream pipeline.
static double run_cte(const uint64_t* h_in, uint64_t* h_out, uint64_t N,
                      uint64_t B, bool pipelined) {
  B = std::min(B, round_up(N, TILE_OPT));
  const uint64_t batches = (N + B - 1) / B;
  const int streams = pipelined ? NS : 1;
  uint64_t* buffer[NS]{};
  ScanPlan plan[NS];
  cudaStream_t stream[NS]{};
  for (int s = 0; s < streams; ++s) {
    cudaCheckError(cudaMalloc(&buffer[s], B * sizeof(uint64_t)));
    plan[s] = make_plan(B, SHIFT_OPT);
    if (pipelined)
      cudaCheckError(cudaStreamCreateWithFlags(&stream[s], cudaStreamNonBlocking));
  }
  uint64_t* carry = nullptr;
  cudaCheckError(cudaMalloc(&carry, sizeof(uint64_t)));
  cudaCheckError(cudaMemset(carry, 0, sizeof(uint64_t)));
  std::vector<cudaEvent_t> done(pipelined ? batches : 0);
  for (auto& e : done)
    cudaCheckError(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  cudaCheckError(cudaDeviceSynchronize());

  const double start = now_ms();
  if (pipelined) {
    cudaCheckError(cudaHostRegister(const_cast<uint64_t*>(h_in), N * 8,
                                    cudaHostRegisterDefault));
    cudaCheckError(cudaHostRegister(h_out, N * 8, cudaHostRegisterDefault));
  }
  for (uint64_t k = 0; k < batches; ++k) {
    const int s = k % streams;
    const uint64_t off = k * B, count = std::min(B, N - off);
    if (pipelined)
      cudaCheckError(cudaMemcpyAsync(buffer[s], h_in + off, count * 8,
                                     cudaMemcpyHostToDevice, stream[s]));
    else
      cudaCheckError(cudaMemcpy(buffer[s], h_in + off, count * 8, cudaMemcpyHostToDevice));
    const int top = scan_phase1(buffer[s], buffer[s], count, plan[s], stream[s]);
    if (pipelined && k)
      cudaCheckError(cudaStreamWaitEvent(stream[s], done[k - 1], 0));
    scan_phase2(buffer[s], count, plan[s], top, carry, stream[s]);
    set_carry<<<1, 1, 0, stream[s]>>>(carry, buffer[s] + count - 1);
    cudaCheckError(cudaGetLastError());
    if (pipelined) {
      cudaCheckError(cudaEventRecord(done[k], stream[s]));
      cudaCheckError(cudaMemcpyAsync(h_out + off, buffer[s], count * 8,
                                     cudaMemcpyDeviceToHost, stream[s]));
    } else {
      cudaCheckError(cudaMemcpy(h_out + off, buffer[s], count * 8, cudaMemcpyDeviceToHost));
    }
  }
  cudaCheckError(cudaDeviceSynchronize());
  if (pipelined) {
    cudaCheckError(cudaHostUnregister(const_cast<uint64_t*>(h_in)));
    cudaCheckError(cudaHostUnregister(h_out));
  }
  const double elapsed = now_ms() - start;
  for (auto& e : done) cudaCheckError(cudaEventDestroy(e));
  for (int s = 0; s < streams; ++s) {
    free_plan(plan[s]);
    cudaCheckError(cudaFree(buffer[s]));
    if (pipelined) cudaCheckError(cudaStreamDestroy(stream[s]));
  }
  cudaCheckError(cudaFree(carry));
  return elapsed;
}

static const char* uvm_name(int mode) {
  switch (mode) {
  case 0: return "UVM-basic";
  case 1: return "UVM-opt-v1(prefetch)";
  case 2: return "UVM-opt-v2(prefetch+readmostly)";
  case 3: return "UVM-opt-v3(batched-prefetch)";
  case 4: return "UVM-opt-v4(batched-prefetch+readmostly)";
  }
  return "?";
}

static double run_uvm(int mode, const uint64_t* h_in, const uint64_t* ref,
                      uint64_t N, uint64_t Bu, bool& ok) {
  int dev = 0;
  cudaCheckError(cudaGetDevice(&dev));
  uint64_t *m_in = nullptr, *m_out = nullptr;
  cudaCheckError(cudaMallocManaged(&m_in, N * sizeof(uint64_t)));
  cudaCheckError(cudaMallocManaged(&m_out, N * sizeof(uint64_t)));
  std::memcpy(m_in, h_in, N * sizeof(uint64_t)); // pages start on the host

  const bool batched = (mode == 3 || mode == 4);

  double ms = 0.0;
  if (!batched) {
    ScanPlan P = make_plan(N, SHIFT_OPT);
    cudaStream_t st;
    cudaCheckError(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaCheckError(cudaDeviceSynchronize());

    const size_t bytes = N * sizeof(uint64_t);
    const double t0 = now_ms();
    if (mode == 2)
      hint_check(advise(m_in, bytes, cudaMemAdviseSetReadMostly, dev),
                 "advise ReadMostly(in)");
    if (mode == 1 || mode == 2)
      hint_check(prefetch_to(m_in, bytes, dev, st), "prefetch in -> GPU");
    if (mode >= 1)
      hint_check(prefetch_to(m_out, bytes, dev, st), "prefetch out -> GPU");

    const int top = scan_phase1(m_in, m_out, N, P, st);
    scan_phase2(m_out, N, P, top, nullptr, st);

    if (mode >= 1) {
      hint_check(prefetch_to(m_out, bytes, cudaCpuDeviceId, st),
                 "prefetch out -> CPU");
      cudaCheckError(cudaStreamSynchronize(st));
    } else {
      cudaCheckError(cudaStreamSynchronize(st));
      volatile uint64_t sink = 0;
      for (uint64_t i = 0; i < N; i += 512)
        sink = sink + m_out[i];
    }
    cudaCheckError(cudaDeviceSynchronize());
    const double t1 = now_ms();
    ms = t1 - t0;
    free_plan(P);
    cudaCheckError(cudaStreamDestroy(st));
  } else {
    Bu = std::min(Bu, round_up(N, TILE_OPT));
    const uint64_t nbatch = (N + Bu - 1) / Bu;
    ScanPlan P[NS];
    cudaStream_t st[NS];
    for (int s = 0; s < NS; s++) {
      P[s] = make_plan(Bu, SHIFT_OPT);
      cudaCheckError(cudaStreamCreateWithFlags(&st[s], cudaStreamNonBlocking));
    }
    uint64_t* d_carry = nullptr;
    cudaCheckError(cudaMalloc(&d_carry, sizeof(uint64_t)));
    cudaCheckError(cudaMemset(d_carry, 0, sizeof(uint64_t)));
    std::vector<cudaEvent_t> done(nbatch);
    for (auto& e : done)
      cudaCheckError(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    cudaCheckError(cudaDeviceSynchronize());

    const double t0 = now_ms();
    if (mode == 4)
      hint_check(advise(m_in, N * sizeof(uint64_t), cudaMemAdviseSetReadMostly,
                        dev),
                 "advise ReadMostly(in)");
    for (uint64_t k = 0; k < nbatch; k++) {
      const int s = (int)(k % NS);
      const uint64_t off = k * Bu;
      const uint64_t cnt = std::min(Bu, N - off);
      const size_t cb = cnt * sizeof(uint64_t);
      hint_check(prefetch_to(m_in + off, cb, dev, st[s]), "prefetch in chunk");
      hint_check(prefetch_to(m_out + off, cb, dev, st[s]), "prefetch out chunk");
      const int top = scan_phase1(m_in + off, m_out + off, cnt, P[s], st[s]);
      if (k > 0)
        cudaCheckError(cudaStreamWaitEvent(st[s], done[k - 1], 0));
      scan_phase2(m_out + off, cnt, P[s], top, d_carry, st[s]);
      set_carry<<<1, 1, 0, st[s]>>>(d_carry, m_out + off + cnt - 1);
      cudaCheckError(cudaGetLastError());
      cudaCheckError(cudaEventRecord(done[k], st[s]));
      hint_check(prefetch_to(m_out + off, cb, cudaCpuDeviceId, st[s]),
                 "prefetch out chunk -> CPU");
    }
    cudaCheckError(cudaDeviceSynchronize());
    const double t1 = now_ms();
    ms = t1 - t0;

    for (auto& e : done)
      cudaCheckError(cudaEventDestroy(e));
    for (int s = 0; s < NS; s++) {
      free_plan(P[s]);
      cudaCheckError(cudaStreamDestroy(st[s]));
    }
    cudaCheckError(cudaFree(d_carry));
  }

  ok = (ref == nullptr) ? true : check_result(ref, m_out, N);
  cudaCheckError(cudaFree(m_in));
  cudaCheckError(cudaFree(m_out));
  return ms;
}

static uint64_t parse_count(const char* s) {
  char* end = nullptr;
  errno = 0;
  uint64_t base = std::strtoull(s, &end, 10);
  if (s[0] == '-' || end == s || errno || base == 0) return 0;
  if (*end == 0) return base;
  if (*end++ != '^' || *end == 0 || *end == '-') return 0;
  char* tail = nullptr;
  unsigned long exponent = std::strtoul(end, &tail, 10);
  if (tail == end || *tail || errno || exponent > 63) return 0;
  uint64_t result = 1;
  while (exponent--) {
    if (result > UINT64_MAX / base) return 0;
    result *= base;
  }
  return result;
}

static void report(const char* name, double ms, bool ok) {
  printf("%-44s %12.3f ms   %s\n", name, ms, ok ? "OK" : "MISMATCH");
  printf("RESULT,%s,%.3f,%s\n", name, ms, ok ? "OK" : "FAIL");
  fflush(stdout);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: %s <N | 2^k> [gpu_mem_limit_gb=2 (0 = off)]\n",
            argv[0]);
    return EXIT_FAILURE;
  }
  const uint64_t N = parse_count(argv[1]);
  const uint64_t limit_gb = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 2;
  if (limit_gb > 1024) { fprintf(stderr, "Invalid memory limit\n"); return 1; }
  if (N == 0 || N > (SIZE_MAX - 4096) / sizeof(uint64_t)) {
    fprintf(stderr, "N must be a positive representable element count\n");
    return EXIT_FAILURE;
  }

  cudaCheckError(cudaFree(0)); // create the context outside the timed regions
  cudaDeviceProp prop;
  cudaCheckError(cudaGetDeviceProperties(&prop, 0));
  if (!prop.managedMemory || !prop.concurrentManagedAccess) {
    fprintf(stderr, "This GPU/platform does not support the required UVM oversubscription mode\n");
    return EXIT_FAILURE;
  }

  size_t free_b = 0, total_b = 0;
  cudaCheckError(cudaMemGetInfo(&free_b, &total_b));
  void* hog = nullptr;
  if (limit_gb > 0 && free_b > limit_gb * GiB + (64ull << 20)) {
    cudaCheckError(cudaMalloc(&hog, free_b - limit_gb * GiB));
  }
  size_t free_now = 0;
  cudaCheckError(cudaMemGetInfo(&free_now, &total_b));

  if (free_now < (32ull << 20)) {
    fprintf(stderr, "Insufficient free GPU memory\n"); return EXIT_FAILURE;
  }
  if (N > (uint64_t)prop.maxGridSize[0] * BLK) {
    fprintf(stderr, "N exceeds the supported launch grid\n"); return EXIT_FAILURE;
  }
  const uint64_t usable = (uint64_t)(0.80 * (double)free_now);
  uint64_t B_basic = round_down(usable / sizeof(uint64_t), TILE_OPT);
  uint64_t B_opt = round_down(usable / (NS * sizeof(uint64_t)), TILE_OPT);
  uint64_t B_uvm = round_down(usable / (NS * 2 * sizeof(uint64_t)), TILE_OPT);
  const uint64_t cap = std::max<uint64_t>(TILE_OPT, round_up((N + 7) / 8, TILE_OPT));
  B_opt = std::max<uint64_t>(TILE_OPT, std::min(B_opt, cap));
  B_uvm = std::max<uint64_t>(TILE_OPT, std::min(B_uvm, cap));
  B_basic = std::max<uint64_t>(TILE_OPT, B_basic);

  if (const char* test_batch = std::getenv("P1_TEST_BATCH")) {
    uint64_t b = parse_count(test_batch);
    if (!b || b % TILE_OPT || b > B_basic || b > B_opt || b > B_uvm) {
      fprintf(stderr, "P1_TEST_BATCH must be a tile-aligned count below every batch limit\n");
      return EXIT_FAILURE;
    }
    B_basic = B_opt = B_uvm = b;
  }
  printf("GPU: %s, total %.2f GB, usable after limit %.2f GB\n", prop.name,
         (double)total_b / GiB, (double)free_now / GiB);
  printf("N = %llu elements (%.3f GB per array)%s\n", (unsigned long long)N,
         (double)N * 8 / GiB,
         (N * 8 > free_now) ? "  -> input oversubscribes GPU memory" : "");
  printf("batch size (elements): CTE-basic %llu, CTE-opt %llu, UVM-batched %llu\n",
         (unsigned long long)B_basic, (unsigned long long)B_opt,
         (unsigned long long)B_uvm);

  auto* h_in = static_cast<uint64_t*>(alloc_aligned(N * sizeof(uint64_t)));
  auto* h_ref = static_cast<uint64_t*>(alloc_aligned(N * sizeof(uint64_t)));
  auto* h_out = static_cast<uint64_t*>(alloc_aligned(N * sizeof(uint64_t)));
  generate_random(h_in, N, 20261026ull);

  double t0 = now_ms();
  inclusive_prefix_sum(h_in, h_ref, N);
  report("CPU-reference", now_ms() - t0, true);

  {
    const uint64_t nw = 5000;
    auto* a = static_cast<uint64_t*>(alloc_aligned(nw * sizeof(uint64_t)));
    auto* b = static_cast<uint64_t*>(alloc_aligned(nw * sizeof(uint64_t)));
    std::fill(a, a + nw, 1);
    run_cte(a, b, nw, 2048, false);
    run_cte(a, b, nw, 2048, true);
    std::free(a);
    std::free(b);
  }

  bool all_ok = true;

  std::memset(h_out, 0, N * sizeof(uint64_t));
  double ms = run_cte(h_in, h_out, N, B_basic, false);
  bool ok = check_result(h_ref, h_out, N);
  all_ok &= ok;
  report("CTE-basic", ms, ok);

  std::memset(h_out, 0, N * sizeof(uint64_t));
  ms = run_cte(h_in, h_out, N, B_opt, true);
  ok = check_result(h_ref, h_out, N);
  all_ok &= ok;
  report("CTE-opt", ms, ok);

  ms = run_uvm(0, h_in, h_ref, N, B_uvm, ok);
  all_ok &= ok;
  report(uvm_name(0), ms, ok);

  double best_ms = 1e300;
  int best_mode = -1;
  for (int mode = 1; mode <= 4; mode++) {
    ms = run_uvm(mode, h_in, h_ref, N, B_uvm, ok);
    all_ok &= ok;
    report(uvm_name(mode), ms, ok);
    if (ok && ms < best_ms) {
      best_ms = ms;
      best_mode = mode;
    }
  }
  if (best_mode > 0) {
    printf("Best UVM-opt variant: %s (%.3f ms)\n", uvm_name(best_mode), best_ms);
    printf("RESULT,UVM-opt-best,%.3f,%s\n", best_ms, uvm_name(best_mode));
  }

  if (hog)
    cudaCheckError(cudaFree(hog));
  std::free(h_in);
  std::free(h_ref);
  std::free(h_out);
  printf(all_ok ? "ALL VERSIONS MATCH THE HOST RESULT\n"
                : "SOME VERSION DID NOT MATCH THE HOST RESULT\n");
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
