// CS610 Assignment 3, Problem 2
// Chaining hash tables: 3000 buckets, separate insert/search kernels, uint32 key/value.
// Slabs: 128 bytes, 15 pairs in words 0..29, word 31 links the next slab.
// Usage: prob2.out insert.bin search.bin [--reps R] [--profile]
// --profile skips the extra all-key validation to isolate the profiled workload.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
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

constexpr uint32_t NUM_BUCKETS = 3000;       // fixed by the assignment
constexpr uint32_t MAX_PAIRS = 100000;       // max pairs in the table / batch
constexpr uint32_t NIL = 0xFFFFFFFFu;        // end of a linked-list chain
constexpr uint32_t LINK_BUSY = 0xFFFFFFFFu;
constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;
constexpr uint32_t PAIRS_PER_SLAB = 15;
constexpr int LL_THREADS = 256;
constexpr int SLAB_THREADS = 128;            // multiple of 32 (warp-cooperative)

__host__ __device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}
__host__ __device__ __forceinline__ uint32_t bucket_of(uint32_t key) {
  return hash32(key) % NUM_BUCKETS;
}

__device__ __forceinline__ uint32_t load_cg(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldcg(p);
#else
  return *p;
#endif
}

struct Node {
  uint32_t key;
  uint32_t val;
  uint32_t next; // index into the node pool, NIL = end
  uint32_t pad;
};

struct LLTable {
  uint32_t* head;    // [NUM_BUCKETS] index of the first node, NIL = empty
  Node* pool;        // node pool
  uint32_t* counter; // next free node
  uint32_t capacity; // number of nodes in the pool
  uint32_t* overflow;
};

__global__ void ll_insert(LLTable t, const uint32_t* keys, const uint32_t* vals,
                          uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n)
    return;
  const uint32_t key = keys[tid];
  const uint32_t b = bucket_of(key);

  const uint32_t idx = atomicAdd(t.counter, 1u); // dynamic node allocation
  if (idx >= t.capacity) {
    atomicExch(t.overflow, 1u);
    return;
  }
  t.pool[idx].key = key;
  t.pool[idx].val = vals[tid];

  uint32_t old = load_cg(&t.head[b]);
  while (true) {
    t.pool[idx].next = old;
    __threadfence(); // node contents must be visible before it is linked
    const uint32_t prev = atomicCAS(&t.head[b], old, idx);
    if (prev == old)
      break;
    old = prev;
  }
}

__global__ void ll_search(LLTable t, const uint32_t* keys, uint32_t* out,
                          uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n)
    return;
  const uint32_t key = keys[tid];
  uint32_t idx = t.head[bucket_of(key)];
  uint32_t res = 0;
  while (idx != NIL) {
    const Node nd = t.pool[idx];
    if (nd.key == key) {
      res = nd.val;
      break;
    }
    idx = nd.next;
  }
  out[tid] = res;
}

struct SlabTable {
  uint32_t* slabs;   // slab s occupies words [32*s, 32*s+31]
  uint32_t* counter; // number of dynamically allocated slabs so far
  uint32_t capacity; // total number of slabs (base + dynamic)
  uint32_t* overflow;
};

__global__ void slab_insert(SlabTable t, const uint32_t* keys,
                            const uint32_t* vals, uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  bool active = tid < n;
  uint32_t key = 0, val = 0, bucket = 0;
  if (active) {
    key = keys[tid];
    val = vals[tid];
    bucket = bucket_of(key);
  }

  uint32_t pending;
  while ((pending = __ballot_sync(FULL_MASK, active)) != 0) {
    const int src = __ffs(pending) - 1;
    const uint32_t skey = __shfl_sync(FULL_MASK, key, src);
    const uint32_t sval = __shfl_sync(FULL_MASK, val, src);
    const uint32_t sbucket = __shfl_sync(FULL_MASK, bucket, src);

    uint32_t slab = sbucket; // the base slab of the bucket
    bool finished = false;
    while (!finished) {     // warp-uniform loop
      const uint32_t word = load_cg(&t.slabs[(size_t)slab * 32 + lane]);
      const uint32_t empty = __ballot_sync(
          FULL_MASK, (word == 0u) && ((lane & 1) == 0) && (lane < 30));
      if (empty != 0u) {
        const int dst = __ffs(empty) - 1; // first free key word
        int success = 0;
        if (lane == src) {
          unsigned long long* addr = reinterpret_cast<unsigned long long*>(
              &t.slabs[(size_t)slab * 32 + dst]);
          const unsigned long long desired =
              ((unsigned long long)sval << 32) | (unsigned long long)skey;
          success = (atomicCAS(addr, 0ull, desired) == 0ull) ? 1 : 0;
        }
        success = __shfl_sync(FULL_MASK, success, src);
        if (success) {
          if (lane == src)
            active = false;
          finished = true;
        }
      } else {
        uint32_t next = __shfl_sync(FULL_MASK, word, 31);
        if (next == LINK_BUSY) continue; // another warp is publishing a new slab
        if (next == 0u) {
          uint32_t fresh = 0;
          if (lane == src) {
            uint32_t* link = &t.slabs[(size_t)slab * 32 + 31];
            const uint32_t prev = atomicCAS(link, 0u, LINK_BUSY);
            if (prev == 0u) {
              const uint32_t idx = NUM_BUCKETS + atomicAdd(t.counter, 1u);
              if (idx < t.capacity) {
                __threadfence();
                atomicExch(link, idx);
                fresh = idx;
              } else {
                atomicExch(t.overflow, 1u);
                atomicExch(link, 0u);
              }
            } else {
              fresh = prev;
            }
          }
          next = __shfl_sync(FULL_MASK, fresh, src);
          if (next == LINK_BUSY) continue;
          if (next == 0u) {
            if (lane == src) active = false;
            finished = true;
          }
        }
        if (!finished)
          slab = next;
      }
    }
  }
}

__global__ void slab_search(SlabTable t, const uint32_t* keys, uint32_t* out,
                            uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  bool active = tid < n;
  uint32_t key = 0, bucket = 0;
  if (active) {
    key = keys[tid];
    bucket = bucket_of(key);
  }

  uint32_t pending;
  while ((pending = __ballot_sync(FULL_MASK, active)) != 0) {
    const int src = __ffs(pending) - 1;
    const uint32_t skey = __shfl_sync(FULL_MASK, key, src);
    const uint32_t sbucket = __shfl_sync(FULL_MASK, bucket, src);

    uint32_t slab = sbucket;
    uint32_t result = 0;
    bool finished = false;
    while (!finished) {
      const uint32_t word = t.slabs[(size_t)slab * 32 + lane];
      const uint32_t match = __ballot_sync(
          FULL_MASK, ((lane & 1) == 0) && (lane < 30) && (word == skey));
      if (match != 0u) {
        const int ml = __ffs(match) - 1;
        result = __shfl_sync(FULL_MASK, word, ml + 1); // value is next word
        finished = true;
      } else {
        const uint32_t next = __shfl_sync(FULL_MASK, word, 31);
        if (next == 0u)
          finished = true; // not found
        else
          slab = next;
      }
    }
    if (lane == src) {
      out[tid] = result;
      active = false;
    }
  }
}

struct DeviceState {
  uint32_t *d_keys = nullptr, *d_vals = nullptr, *d_out = nullptr;
  LLTable ll{};
  SlabTable sl{};
  uint32_t cap_batch = 0;
  uint32_t ll_nodes_used = 0, slabs_used = 0;
  bool built = false;
};
static DeviceState G;

static std::unordered_map<uint32_t, uint32_t> g_ref;
static int g_reps = 10;
static bool g_profile = false;

static void reset_ll() {
  cudaCheckError(cudaMemset(G.ll.head, 0xFF, NUM_BUCKETS * sizeof(uint32_t)));
  cudaCheckError(cudaMemset(G.ll.counter, 0, sizeof(uint32_t)));
  cudaCheckError(cudaMemset(G.ll.overflow, 0, sizeof(uint32_t)));
}
static void reset_slab() {
  cudaCheckError(cudaMemset(G.sl.slabs, 0,
                            (size_t)G.sl.capacity * 32 * sizeof(uint32_t)));
  cudaCheckError(cudaMemset(G.sl.counter, 0, sizeof(uint32_t)));
  cudaCheckError(cudaMemset(G.sl.overflow, 0, sizeof(uint32_t)));
}

static void alloc_tables(uint32_t n) {
  const uint32_t cap = std::max<uint32_t>(n, MAX_PAIRS);
  G.cap_batch = cap;
  cudaCheckError(cudaMalloc(&G.d_keys, cap * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&G.d_vals, cap * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&G.d_out, cap * sizeof(uint32_t)));

  G.ll.capacity = cap + 1024;
  cudaCheckError(cudaMalloc(&G.ll.head, NUM_BUCKETS * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&G.ll.pool, (size_t)G.ll.capacity * sizeof(Node)));
  cudaCheckError(cudaMalloc(&G.ll.counter, sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&G.ll.overflow, sizeof(uint32_t)));

  G.sl.capacity = NUM_BUCKETS + cap / PAIRS_PER_SLAB + 1;
  cudaCheckError(cudaMalloc(&G.sl.slabs,
                            (size_t)G.sl.capacity * 32 * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&G.sl.counter, sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&G.sl.overflow, sizeof(uint32_t)));
  reset_ll();
  reset_slab();
}

static void free_tables() {
  cudaFree(G.d_keys);
  cudaFree(G.d_vals);
  cudaFree(G.d_out);
  cudaFree(G.ll.head);
  cudaFree(G.ll.pool);
  cudaFree(G.ll.counter);
  cudaFree(G.ll.overflow);
  cudaFree(G.sl.slabs);
  cudaFree(G.sl.counter);
  cudaFree(G.sl.overflow);
}

static bool read_file(const char* path, std::vector<uint32_t>& data) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open trace file %s\n", path);
    return false;
  }
  std::fseek(f, 0, SEEK_END);
  const long bytes = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (bytes < 0 || bytes % sizeof(uint32_t) || bytes > 2L * MAX_PAIRS * 4) {
    fprintf(stderr, "invalid or oversized trace: %s\n", path);
    std::fclose(f); return false;
  }
  data.resize(bytes / sizeof(uint32_t));
  const size_t got = std::fread(data.data(), sizeof(uint32_t), data.size(), f);
  std::fclose(f);
  return got == data.size();
}

template <class Launch, class Reset>
static float time_kernel(Launch launch, Reset reset) {
  if (!g_profile) {
  reset();
  cudaCheckError(cudaDeviceSynchronize());
  launch();
  cudaCheckError(cudaDeviceSynchronize());
}
  cudaEvent_t a, b;
  cudaCheckError(cudaEventCreate(&a));
  cudaCheckError(cudaEventCreate(&b));
  float total = 0.f;
  for (int r = 0; r < g_reps; r++) {
    reset();
    cudaCheckError(cudaDeviceSynchronize());
    cudaCheckError(cudaEventRecord(a));
    launch();
    cudaCheckError(cudaEventRecord(b));
    cudaCheckError(cudaEventSynchronize(b));
    float ms = 0.f;
    cudaCheckError(cudaEventElapsedTime(&ms, a, b));
    total += ms;
  }
  cudaCheckError(cudaEventDestroy(a));
  cudaCheckError(cudaEventDestroy(b));
  return total / (float)g_reps;
}

static unsigned grid_for(uint32_t n, int threads) {
  return (n + threads - 1) / threads;
}

static bool check_result(const std::vector<uint32_t>&,
                         const std::vector<uint32_t>&, const char*);

static bool insert_host(const char* trace) {
  std::vector<uint32_t> raw;
  if (!read_file(trace, raw))
    return false;
  if (raw.size() % 2 || raw.size() / 2 > MAX_PAIRS) {
    fprintf(stderr, "insert trace must contain at most 100000 complete pairs\n");
    return false;
  }
  const uint32_t n = (uint32_t)(raw.size() / 2);

  std::vector<uint32_t> keys(n), vals(n);
  g_ref.clear();
  for (uint32_t i = 0; i < n; i++) {
    keys[i] = raw[2 * i];
    vals[i] = raw[2 * i + 1];
    if (!keys[i] || !vals[i] || !g_ref.emplace(keys[i], vals[i]).second) {
      fprintf(stderr, "insert trace contains a zero or duplicate key\n"); return false;
    }
  }
  alloc_tables(n);

  printf("insert trace %s: %u key/value pairs\n", trace, n);
  G.built = true;
  if (n == 0) return true;

  cudaCheckError(cudaMemcpy(G.d_keys, keys.data(), n * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemcpy(G.d_vals, vals.data(), n * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  float ll_ms = time_kernel(
      [&] {
        ll_insert<<<grid_for(n, LL_THREADS), LL_THREADS>>>(G.ll, G.d_keys,
                                                          G.d_vals, n);
        cudaCheckError(cudaGetLastError());
      },
      reset_ll);
  uint32_t used = 0, ovf = 0;
  cudaCheckError(cudaMemcpy(&used, G.ll.counter, 4, cudaMemcpyDeviceToHost));
  cudaCheckError(cudaMemcpy(&ovf, G.ll.overflow, 4, cudaMemcpyDeviceToHost));
  G.ll_nodes_used = used;
  if (ovf || used != n) { fprintf(stderr, "linked-list allocation failed\n"); return false; }
  printf("[linked list] insert kernel: %9.4f ms (avg of %d)  nodes used %u%s\n",
         ll_ms, g_reps, used, ovf ? "  OVERFLOW!" : "");
  printf("RESULT,ll_insert,%.5f\n", ll_ms);

  cudaCheckError(cudaMemcpy(G.d_keys, keys.data(), n * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemcpy(G.d_vals, vals.data(), n * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  float sl_ms = time_kernel(
      [&] {
        slab_insert<<<grid_for(n, SLAB_THREADS), SLAB_THREADS>>>(
            G.sl, G.d_keys, G.d_vals, n);
        cudaCheckError(cudaGetLastError());
      },
      reset_slab);
  cudaCheckError(cudaMemcpy(&used, G.sl.counter, 4, cudaMemcpyDeviceToHost));
  cudaCheckError(cudaMemcpy(&ovf, G.sl.overflow, 4, cudaMemcpyDeviceToHost));
  G.slabs_used = used;
  if (ovf) { fprintf(stderr, "slab allocation failed\n"); return false; }
  printf("[slab list  ] insert kernel: %9.4f ms (avg of %d)  slabs: %u base + "
         "%u dynamic%s\n",
         sl_ms, g_reps, NUM_BUCKETS, used,
         ovf ? "  OVERFLOW!" : "");
  printf("RESULT,slab_insert,%.5f\n", sl_ms);
  if (!g_profile) {
    std::vector<uint32_t> out(n);
    ll_search<<<grid_for(n, LL_THREADS), LL_THREADS>>>(G.ll, G.d_keys, G.d_out, n);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaMemcpy(out.data(), G.d_out, n * 4, cudaMemcpyDeviceToHost));
    if (!check_result(keys, out, "linked list: every inserted key")) return false;
    slab_search<<<grid_for(n, SLAB_THREADS), SLAB_THREADS>>>(G.sl, G.d_keys, G.d_out, n);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaMemcpy(out.data(), G.d_out, n * 4, cudaMemcpyDeviceToHost));
    if (!check_result(keys, out, "slab list: every inserted key")) return false;
  }
  G.built = true;
  return true;
}

static bool check_result(const std::vector<uint32_t>& search_keys,
                         const std::vector<uint32_t>& gpu_vals,
                         const char* name) {
  size_t bad = 0, hits = 0;
  for (size_t i = 0; i < search_keys.size(); i++) {
    const auto it = g_ref.find(search_keys[i]);
    const uint32_t expect = (it == g_ref.end()) ? 0u : it->second;
    hits += (it != g_ref.end());
    if (gpu_vals[i] != expect) {
      if (bad < 5)
        fprintf(stderr, "  mismatch (%s) key %u: expected %u, got %u\n", name,
                search_keys[i], expect, gpu_vals[i]);
      bad++;
    }
  }
  printf("check_result [%s]: %s (%zu keys, %zu hits, %zu mismatches)\n", name,
         bad == 0 ? "PASS" : "FAIL", search_keys.size(), hits, bad);
  return bad == 0;
}

static bool search_host(const char* trace) {
  std::vector<uint32_t> keys;
  if (!read_file(trace, keys))
    return false;
  const uint32_t n = (uint32_t)keys.size();
  if (n > MAX_PAIRS || std::find(keys.begin(), keys.end(), 0u) != keys.end()) {
    fprintf(stderr, "invalid search trace (zero key or more than 100000 keys)\n");
    return false;
  }
  printf("search trace %s: %u keys\n", trace, n);
  if (!G.built || n == 0)
    return n == 0;
  if (n > G.cap_batch) {
    fprintf(stderr, "search batch larger than allocated buffers\n");
    return false;
  }
  cudaCheckError(cudaMemcpy(G.d_keys, keys.data(), n * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  std::vector<uint32_t> out(n);
  bool ok = true;

  auto no_reset = [] {};

  cudaCheckError(cudaMemset(G.d_out, 0xAB, n * sizeof(uint32_t)));
  float ll_ms = time_kernel(
      [&] {
        ll_search<<<grid_for(n, LL_THREADS), LL_THREADS>>>(G.ll, G.d_keys,
                                                          G.d_out, n);
        cudaCheckError(cudaGetLastError());
      },
      no_reset);
  cudaCheckError(cudaMemcpy(out.data(), G.d_out, n * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
  printf("[linked list] search kernel: %9.4f ms (avg of %d)\n", ll_ms, g_reps);
  printf("RESULT,ll_search,%.5f\n", ll_ms);
  ok &= check_result(keys, out, "linked list");

  cudaCheckError(cudaMemset(G.d_out, 0xAB, n * sizeof(uint32_t)));
  float sl_ms = time_kernel(
      [&] {
        slab_search<<<grid_for(n, SLAB_THREADS), SLAB_THREADS>>>(
            G.sl, G.d_keys, G.d_out, n);
        cudaCheckError(cudaGetLastError());
      },
      no_reset);
  cudaCheckError(cudaMemcpy(out.data(), G.d_out, n * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
  printf("[slab list  ] search kernel: %9.4f ms (avg of %d)\n", sl_ms, g_reps);
  printf("RESULT,slab_search,%.5f\n", sl_ms);
  ok &= check_result(keys, out, "slab list");
  return ok;
}

int main(int argc, char** argv) {
  const char* insert_trace = nullptr;
  const char* search_trace = nullptr;
  for (int i = 1; i < argc; i++) {
    if (!std::strcmp(argv[i], "--reps") && i + 1 < argc)
      g_reps = std::max(1, std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--profile"))
      g_profile = true;
    else if (!insert_trace)
      insert_trace = argv[i];
    else if (!search_trace)
      search_trace = argv[i];
  }
  if (!insert_trace || !search_trace) {
    fprintf(stderr,
            "Usage: %s <insert_trace.bin> <search_trace.bin> [--reps R] "
            "[--profile]\n",
            argv[0]);
    return EXIT_FAILURE;
  }
  cudaCheckError(cudaFree(0));

  bool ok = insert_host(insert_trace); // Calls the GPU kernel insert()
  ok = ok && search_host(search_trace); // Calls the GPU kernel search()
  free_tables();
  printf(ok ? "ALL CHECKS PASSED\n" : "SOME CHECK FAILED\n");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
