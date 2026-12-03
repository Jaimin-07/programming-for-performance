#include <iostream>
#include <random>
#include <chrono>
#include <vector>
#include <algorithm>
#include <tuple>

using namespace std;
using namespace chrono;


// Block matrix multiplication
void blockMatrixMultiplication(vector<int>& A, vector<int>& B,
                               vector<int>& C, int iBlock,
                               int jBlock, int kBlock, int N)
{
    for (int ii = 0; ii < N; ii += iBlock)
    {
        for (int jj = 0; jj < N; jj += jBlock)
        {
            for (int kk = 0; kk < N; kk += kBlock)
            {
                // Handle last incomplete block
                int iEnd = min(ii + iBlock, N);
                int jEnd = min(jj + jBlock, N);
                int kEnd = min(kk + kBlock, N);

                for (int i = ii; i < iEnd; i++)
                {
                    for (int j = jj; j < jEnd; j++)
                    {
                        for (int k = kk; k < kEnd; k++)
                        {
                            C[i * N + j] +=
                                A[i * N + k] * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}


// Naive matrix multiplication
void naiveMatrixMultiplication(vector<int>& A, vector<int>& B,
                               vector<int>& C, int N)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            for (int k = 0; k < N; k++)
            {
                C[i * N + j] +=
                    A[i * N + k] * B[k * N + j];
            }
        }
    }
}


int main()
{
    int N = 2048;
    int runs = 3;

    vector<int> A(N * N);
    vector<int> B(N * N);
    vector<int> C(N * N, 0);

    // Random values for A and B
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<int> dist(0, 100);

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            A[i * N + j] = dist(gen);
            B[i * N + j] = dist(gen);
        }
    }


    // Naive matrix multiplication
    double totalTime = 0.0;

    for (int run = 0; run < runs; run++)
    {
        fill(C.begin(), C.end(), 0);

        auto start = high_resolution_clock::now();

        naiveMatrixMultiplication(A, B, C, N);

        auto end = high_resolution_clock::now();

        double time =
            duration_cast<duration<double>>(end - start).count();

        totalTime += time;
    }

    double avgNaive = totalTime / runs;

    cout << "Naive Matrix Multiplication\n";
    cout << "Average time: " << avgNaive << " seconds\n\n";


    // Different block sizes
    vector<tuple<int, int, int>> blockSizes =
    {
        {2, 2, 2},
        {3, 3, 3},
        {4, 4, 4},
        {6, 6, 6},
        {8, 8, 8},
        {12, 12, 12},
        {16, 16, 16},
        {20, 20, 20},
        {32, 32, 32},
        {64, 64, 64},
        {2, 4, 4},
        {4, 4, 8},
        {8, 4, 4}
    };

    cout << "Block matrix multiplication\n";

    // Test each block configuration
    for (auto [iBlock, jBlock, kBlock] : blockSizes)
    {
        totalTime = 0.0;

        for (int run = 0; run < runs; run++)
        {
            fill(C.begin(), C.end(), 0);

            auto start = high_resolution_clock::now();

            blockMatrixMultiplication(
                A, B, C,
                iBlock, jBlock, kBlock, N
            );

            auto end = high_resolution_clock::now();

            double time =
                duration_cast<duration<double>>(end - start).count();

            totalTime += time;
        }

        double avgTime = totalTime / runs;

        cout << "Block Sizes i = " << iBlock
             << ", j = " << jBlock
             << ", k = " << kBlock
             << " : Average time = "
             << avgTime << " sec\n";
    }

    return 0;
}