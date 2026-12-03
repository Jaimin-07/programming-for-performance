CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra
LDLIBS = -static-libstdc++
SIMD_FLAGS = -mavx2 -msse4.1

.PHONY: all problem2 problem3 problem4 clean

all: problem2 problem3 problem4

problem2: problem2/problem2
problem3: problem3/problem3
problem4: problem4/problem4

problem2/problem2: problem2/problem2.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SIMD_FLAGS) $(LDFLAGS) $< -o $@ $(LDLIBS)

problem3/problem3: problem3/problem3.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SIMD_FLAGS) $(LDFLAGS) $< -o $@ $(LDLIBS)

problem4/problem4: problem4/problem4.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -ffp-contract=off $(LDFLAGS) $< -o $@ $(LDLIBS)

# Remove only the compiled executables.
clean:
	rm -f problem2/problem2 problem3/problem3 problem4/problem4

