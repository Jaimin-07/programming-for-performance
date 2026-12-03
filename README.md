# Programming for Performance

A collection of C++ and CUDA implementations exploring CPU cache locality, multithreading, SIMD vectorization, search-space pruning, GPU memory management, and parallel data structures. The implementations compare optimized approaches with reference versions where provided, using timing and correctness checks.

## Implementations

| Module | Problem | Techniques |
| --- | --- | --- |
| [Assignment 1](assignment-01/) | Matrix multiplication | Naive and blocked multiplication, block-size exploration |
| | Concurrent word counting | POSIX threads, bounded producer-consumer queue, mutexes |
| [Assignment 2](assignment-02/) | Exclusive prefix sum | Scalar, SSE4 and AVX2 implementations |
| | Integer matrix multiplication | Tiling, SSE4/AVX2, aligned and unaligned memory accesses |
| | Grid search | Partial-sum bounds and early rejection |
| [Assignment 3](assignment-03/) | GPU inclusive prefix sum | Explicit transfers, CUDA streams, unified memory, prefetch and advice |
| | GPU hash table | Chained linked lists and warp-cooperative slab lists; insert/search kernels |

## Requirements

- Linux (or compatible Linux environment), GNU Make, GCC with C++17 support.
- x86 CPU supporting SSE4.1 and AVX2 for Assignment 2.
- NVIDIA GPU, compatible CUDA toolkit and driver for Assignment 3. The default architecture is `sm_86`; set `ARCH` to match your GPU. Unified-memory oversubscription requires platform support.

## Build and run

Run these commands from the repository root, one section at a time.

### Assignment 1 — cache locality and concurrency

```bash
cd assignment-01
make
./problem-2/matrix_multiply
./problem-3/word_count problem-3/test1/input 2 2
cd ..
```

The matrix benchmark uses a large fixed matrix and can take significant time. The word-count example uses the supplied five text files with two producers and two consumers.

### Assignment 2 — SIMD and search optimization

```bash
cd assignment-02
make
./problem2/problem2
./problem3/problem3
(cd problem4 && ./problem4)
cd ..
```

The grid-search program must run in the directory containing `disp.txt` and `grid.txt`. Its search may be computationally expensive. The SIMD benchmarks compare against scalar implementations and print timings; matrix multiplication also checks correctness.

### Assignment 3 — CUDA parallel algorithms

```bash
cd assignment-03
make ARCH=sm_86
./problem1/prob1.out 1048576 0
./problem2/prob2.out problem2/traces/t1_insert.bin problem2/traces/t1_search.bin --reps 3
cd ..
```

The scan accepts an element count or `2^k` and an optional device-memory limit in GiB (0 disables the limit). The hash-table benchmark includes normal, collision-heavy and edge-case binary traces. Generate an additional workload with:

```bash
cd assignment-03
./problem2/gen_traces 1000 1000 50 42 random /tmp/example
./problem2/prob2.out /tmp/example_insert.bin /tmp/example_search.bin
cd ..
```

## Evaluation

The programs contain their own benchmark instrumentation and, where implemented, reference-result checks. Performance depends on compiler flags, CPU/GPU architecture, workload size and memory behavior. No hardware-independent speedup is claimed. CUDA execution requires a suitable GPU and is not verified as part of this repository packaging.

## Repository layout

Each assignment contains its own Makefile, source code and applicable test inputs. Use `make clean` inside the corresponding folder to remove executables. Original submission reports are not included. Assignment numbering is retained for navigation; source filenames have been simplified.
