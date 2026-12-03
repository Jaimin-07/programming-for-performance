// Compile:
// g++ -std=c++17 -O3 -mavx2 -msse4.1 -Wall -Wextra -static-libstdc++ problem2.cpp -o problem2

// Run:
// ./problem2

#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <x86intrin.h>

using std::cout;
using std::endl;
using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;

#define N (1 << 16)
#define SSE_WIDTH_BITS (128)
#define ALIGN (32)

// debug print utils
void print_array(const int* array) {
    for (int i = 0; i < N; i++) {
        cout << array[i] << "\t";
    }
    cout << "\n";
}

void print128i_u32(__m128i var, int start) {
    alignas(ALIGN) uint32_t val[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(val), var);
    cout << "Values [" << start << ":" << start + 3 << "]: "
         << val[0] << " " << val[1] << " "
         << val[2] << " " << val[3] << "\n";
}

void print128i_u64(__m128i var) {
    alignas(ALIGN) uint64_t val[2];
    _mm_store_si128(reinterpret_cast<__m128i*>(val), var);
    cout << "Values [0:1]: " << val[0] << " " << val[1] << "\n";
}

__attribute__((optimize("no-tree-vectorize"))) int
ref_version(int* __restrict__ source, int* __restrict__ dest) {
    source = static_cast<int*>(__builtin_assume_aligned(source, ALIGN));
    dest = static_cast<int*>(__builtin_assume_aligned(dest, ALIGN));

    int tmp = 0;
    for (int i = 0; i < N; i++) {
        dest[i] = tmp;
        tmp += source[i];
    }
    return tmp;
}

__attribute__((noinline))
int sse4_version(const int* __restrict__ source,
                 int* __restrict__ dest) {
    int running_sum = 0;

    for (int i = 0; i < N; i += 4) {
        // load 4 ints
        __m128i x =
            _mm_load_si128(reinterpret_cast<const __m128i*>(source + i));

        // shift & add for prefix sum inside vector
        __m128i t = _mm_slli_si128(x, 4);
        x = _mm_add_epi32(x, t);

        t = _mm_slli_si128(x, 8);
        x = _mm_add_epi32(x, t);

        // turn into exclusive prefix sum
        __m128i exclusive = _mm_slli_si128(x, 4);

        // add carry from prev blocks
        __m128i offset = _mm_set1_epi32(running_sum);
        exclusive = _mm_add_epi32(exclusive, offset);

        _mm_store_si128(reinterpret_cast<__m128i*>(dest + i), exclusive);

        // save last element for next block
        running_sum += _mm_extract_epi32(x, 3);
    }

    return running_sum;
}

__attribute__((noinline))
int avx2_version(const int* source, int* dest) {
    int running_sum = 0;

    for (int i = 0; i < N; i += 8) {
        // load 8 ints
        __m256i x =
            _mm256_load_si256(reinterpret_cast<const __m256i*>(source + i));

        // prefix sum in each 128-bit lane
        __m256i t = _mm256_slli_si256(x, 4);
        x = _mm256_add_epi32(x, t);

        t = _mm256_slli_si256(x, 8);
        x = _mm256_add_epi32(x, t);

        // split into lower and upper halves
        __m128i lower = _mm256_castsi256_si128(x);
        __m128i upper = _mm256_extracti128_si256(x, 1);

        // make both exclusive
        __m128i exclusive_lower = _mm_slli_si128(lower, 4);
        __m128i exclusive_upper = _mm_slli_si128(upper, 4);

        // add lower sum to upper half
        int lower_sum = _mm_extract_epi32(lower, 3);
        __m128i lower_offset = _mm_set1_epi32(lower_sum);

        upper = _mm_add_epi32(upper, lower_offset);
        exclusive_upper = _mm_add_epi32(exclusive_upper, lower_offset);

        // merge back to 256-bit
        __m256i result = _mm256_castsi128_si256(exclusive_lower);
        result = _mm256_inserti128_si256(result, exclusive_upper, 1);

        // add global running sum offset
        __m256i global_offset = _mm256_set1_epi32(running_sum);
        result = _mm256_add_epi32(result, global_offset);

        _mm256_store_si256(reinterpret_cast<__m256i*>(dest + i), result);

        // update running sum
        running_sum += _mm_extract_epi32(upper, 3);
    }

    return running_sum;
}

__attribute__((optimize("no-tree-vectorize"))) int main() {
    int* array =
        static_cast<int*>(aligned_alloc(ALIGN, N * sizeof(int)));
    std::fill(array, array + N, 1);

    int* ref_res =
        static_cast<int*>(aligned_alloc(ALIGN, N * sizeof(int)));
    std::fill(ref_res, ref_res + N, 0);

    HRTimer start = HR::now();
    int val_ser = ref_version(array, ref_res);
    HRTimer end = HR::now();

    auto duration = duration_cast<microseconds>(end - start).count();
    auto serial_time = duration;

    cout << "Serial version: " << val_ser
         << " time: " << duration << " us" << endl;

    int* sse_res =
        static_cast<int*>(aligned_alloc(ALIGN, N * sizeof(int)));
    std::fill(sse_res, sse_res + N, 0);

    start = HR::now();
    int val_sse = sse4_version(array, sse_res);
    end = HR::now();

    duration = duration_cast<microseconds>(end - start).count();
    auto sse_time = duration;

    assert(val_ser == val_sse && "SSE total is wrong!");

    for (int i = 0; i < N; i++) {
        assert(ref_res[i] == sse_res[i] && "SSE result is wrong!");
    }

    cout << "SSE version: " << val_sse
         << " time: " << duration << " us" << endl;

    free(sse_res);

    int* avx2_res =
        static_cast<int*>(aligned_alloc(ALIGN, N * sizeof(int)));
    std::fill(avx2_res, avx2_res + N, 0);

    start = HR::now();
    int val_avx2 = avx2_version(array, avx2_res);
    end = HR::now();

    duration = duration_cast<microseconds>(end - start).count();
    auto avx2_time = duration;

    assert(val_ser == val_avx2 && "AVX2 total is wrong!");

    for (int i = 0; i < N; i++) {
        assert(ref_res[i] == avx2_res[i] && "AVX2 result is wrong!");
    }

    cout << "AVX2 version: " << val_avx2
         << " time: " << duration << " us" << endl;

    if (sse_time > 0) {
        cout << "SSE4 speedup over serial: "
             << static_cast<double>(serial_time) / sse_time
             << "x" << endl;
    }

    if (avx2_time > 0) {
        cout << "AVX2 speedup over serial: "
             << static_cast<double>(serial_time) / avx2_time
             << "x" << endl;
    }

    free(avx2_res);
    free(ref_res);
    free(array);

    return EXIT_SUCCESS;
}
