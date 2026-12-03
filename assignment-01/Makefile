CXX = g++
CXXFLAGS = -O2 -std=c++17
.PHONY: all problem2 problem3 clean
all: problem2 problem3
problem2: problem-2/matrix_multiply
problem3: problem-3/word_count
problem-2/matrix_multiply: problem-2/solution.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
problem-3/word_count: problem-3/solution.cpp problem-3/solution.h
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
clean:
	rm -f problem-2/matrix_multiply problem-3/word_count
