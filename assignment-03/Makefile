SHELL := /bin/bash
CXX := g++
NVCC := nvcc
ARCH ?= sm_86
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra
CUDAFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo

.PHONY: all problem1 problem2 clean
all: problem1 problem2
problem1: problem1/prob1.out
problem2: problem2/prob2.out problem2/gen_traces
problem1/prob1.out: problem1/prob1.cu
	$(NVCC) $(CUDAFLAGS) $< -o $@
problem2/prob2.out: problem2/prob2.cu
	$(NVCC) $(CUDAFLAGS) $< -o $@
problem2/gen_traces: problem2/gen_traces.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
clean:
	rm -f problem1/prob1.out problem2/prob2.out problem2/gen_traces
