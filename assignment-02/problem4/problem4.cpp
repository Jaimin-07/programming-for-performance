// Compile: g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -static-libstdc++ problem4.cpp -o problem4
// Run: ./problem4 (keep disp.txt and grid.txt in the same working directory)

#include <cmath>
#include <algorithm>
#include <limits>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace std;

// Helper: Early rejection check. Skips the search branch early if remaining bounds fail target tolerance.
bool reject_partial(double current_sum, int start_col, int row_idx,
                    double target_val, double tol_val,
                    double min_bounds[10][10], double max_bounds[10][10]) {
  double low_val = current_sum;
  double high_val = current_sum;

  for (int col_idx = start_col; col_idx < 10; ++col_idx) {
    low_val = low_val + min_bounds[row_idx][col_idx];
    high_val = high_val + max_bounds[row_idx][col_idx];
  }

  double low_diff = low_val - target_val;
  double high_diff = high_val - target_val;
  return low_diff > tol_val || high_diff < -tol_val;
}

void gridloopsearch(
    double dd1, double dd2, double dd3, double dd4, double dd5, double dd6, double dd7, double dd8,
    double dd9, double dd10, double dd11, double dd12, double dd13, double dd14, double dd15,
    double dd16, double dd17, double dd18, double dd19, double dd20, double dd21, double dd22,
    double dd23, double dd24, double dd25, double dd26, double dd27, double dd28, double dd29,
    double dd30, double c11, double c12, double c13, double c14, double c15, double c16, double c17,
    double c18, double c19, double c110, double d1, double ey1, double c21, double c22, double c23,
    double c24, double c25, double c26, double c27, double c28, double c29, double c210, double d2,
    double ey2, double c31, double c32, double c33, double c34, double c35, double c36, double c37,
    double c38, double c39, double c310, double d3, double ey3, double c41, double c42, double c43,
    double c44, double c45, double c46, double c47, double c48, double c49, double c410, double d4,
    double ey4, double c51, double c52, double c53, double c54, double c55, double c56, double c57,
    double c58, double c59, double c510, double d5, double ey5, double c61, double c62, double c63,
    double c64, double c65, double c66, double c67, double c68, double c69, double c610, double d6,
    double ey6, double c71, double c72, double c73, double c74, double c75, double c76, double c77,
    double c78, double c79, double c710, double d7, double ey7, double c81, double c82, double c83,
    double c84, double c85, double c86, double c87, double c88, double c89, double c810, double d8,
    double ey8, double c91, double c92, double c93, double c94, double c95, double c96, double c97,
    double c98, double c99, double c910, double d9, double ey9, double c101, double c102,
    double c103, double c104, double c105, double c106, double c107, double c108, double c109,
    double c1010, double d10, double ey10, double kk, bool use_extra);

double a[120];
double b[30];

int main() {
  ifstream disp_file("./disp.txt");
  if (!disp_file) {
    cerr << "Error: could not open disp.txt\n";
    return EXIT_FAILURE;
  }

  for (int i = 0; i < 120; ++i) {
    if (!(disp_file >> a[i])) {
      cerr << "Error: expected 120 numeric values in disp.txt\n";
      return EXIT_FAILURE;
    }
  }
  disp_file.close();

  ifstream grid_file("./grid.txt");
  if (!grid_file) {
    cerr << "Error: could not open grid.txt\n";
    return EXIT_FAILURE;
  }

  for (int i = 0; i < 30; ++i) {
    if (!(grid_file >> b[i])) {
      cerr << "Error: expected 30 numeric values in grid.txt\n";
      return EXIT_FAILURE;
    }
  }
  grid_file.close();

  for (int i = 0; i < 10; ++i) {
    double start = b[3*i];
    double end = b[3*i + 1];
    double step = b[3*i + 2];
    if (step == 0) {
      cerr << "Expected a nonzero grid step.\n";
      return EXIT_FAILURE;
    }
    double count = floor((end - start) / step);
    if (count < 0 || count > numeric_limits<int>::max()) {
      cerr << "Grid direction or loop count is invalid.\n";
      return EXIT_FAILURE;
    }
  }

  double kk = 0.3;

  for (int version = 1; version <= 2; ++version) {
    bool use_extra = (version == 2);
    if (version == 1)
        cout << "Version 1: LICM + local temporaries + 4-way unrolling + early rejection\n";
    else
        cout << "\nVersion 2: LICM + local temporaries + outer-loop pruning + 4-way unrolling + early rejection\n";
    
    auto begin_grid = chrono::steady_clock::now();
    
    gridloopsearch(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                   b[13], b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24],
                   b[25], b[26], b[27], b[28], b[29], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                   a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19],
                   a[20], a[21], a[22], a[23], a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31],
                   a[32], a[33], a[34], a[35], a[36], a[37], a[38], a[39], a[40], a[41], a[42], a[43],
                   a[44], a[45], a[46], a[47], a[48], a[49], a[50], a[51], a[52], a[53], a[54], a[55],
                   a[56], a[57], a[58], a[59], a[60], a[61], a[62], a[63], a[64], a[65], a[66], a[67],
                   a[68], a[69], a[70], a[71], a[72], a[73], a[74], a[75], a[76], a[77], a[78], a[79],
                   a[80], a[81], a[82], a[83], a[84], a[85], a[86], a[87], a[88], a[89], a[90], a[91],
                   a[92], a[93], a[94], a[95], a[96], a[97], a[98], a[99], a[100], a[101], a[102],
                   a[103], a[104], a[105], a[106], a[107], a[108], a[109], a[110], a[111], a[112],
                   a[113], a[114], a[115], a[116], a[117], a[118], a[119], kk, use_extra);
                   
    auto end_main = chrono::steady_clock::now();
    double seconds = chrono::duration<double>(end_main - begin_grid).count();
    cout << fixed << setprecision(6)
         << "Total time = " << seconds << " seconds\n";
  }

  return EXIT_SUCCESS;
}

void gridloopsearch(
    double dd1, double dd2, double dd3, double dd4, double dd5, double dd6, double dd7, double dd8,
    double dd9, double dd10, double dd11, double dd12, double dd13, double dd14, double dd15,
    double dd16, double dd17, double dd18, double dd19, double dd20, double dd21, double dd22,
    double dd23, double dd24, double dd25, double dd26, double dd27, double dd28, double dd29,
    double dd30, double c11, double c12, double c13, double c14, double c15, double c16, double c17,
    double c18, double c19, double c110, double d1, double ey1, double c21, double c22, double c23,
    double c24, double c25, double c26, double c27, double c28, double c29, double c210, double d2,
    double ey2, double c31, double c32, double c33, double c34, double c35, double c36, double c37,
    double c38, double c39, double c310, double d3, double ey3, double c41, double c42, double c43,
    double c44, double c45, double c46, double c47, double c48, double c49, double c410, double d4,
    double ey4, double c51, double c52, double c53, double c54, double c55, double c56, double c57,
    double c58, double c59, double c510, double d5, double ey5, double c61, double c62, double c63,
    double c64, double c65, double c66, double c67, double c68, double c69, double c610, double d6,
    double ey6, double c71, double c72, double c73, double c74, double c75, double c76, double c77,
    double c78, double c79, double c710, double d7, double ey7, double c81, double c82, double c83,
    double c84, double c85, double c86, double c87, double c88, double c89, double c810, double d8,
    double ey8, double c91, double c92, double c93, double c94, double c95, double c96, double c97,
    double c98, double c99, double c910, double d9, double ey9, double c101, double c102,
    double c103, double c104, double c105, double c106, double c107, double c108, double c109,
    double c1010, double d10, double ey10, double kk, bool use_extra) {
  
  double x1, x2, x3, x4, x5, x6, x7, x8, x9, x10;
  double q1, q2, q3, q4, q5, q6, q7, q8, q9, q10;
  long pnts = 0;
  double e1, e2, e3, e4, e5, e6, e7, e8, e9, e10;

  ofstream results(use_extra ? "results-mixed-pruning.txt" : "results-class-only.txt");
  if (!results) {
    cerr << "Error creating results file!\n";
    exit(EXIT_FAILURE);
  }

  results << fixed << setprecision(6);

  e1 = kk * ey1;
  e2 = kk * ey2;
  e3 = kk * ey3;
  e4 = kk * ey4;
  e5 = kk * ey5;
  e6 = kk * ey6;
  e7 = kk * ey7;
  e8 = kk * ey8;
  e9 = kk * ey9;
  e10 = kk * ey10;

  x1 = dd1;
  x2 = dd4;
  x3 = dd7;
  x4 = dd10;
  x5 = dd13;
  x6 = dd16;
  x7 = dd19;
  x8 = dd22;
  x9 = dd25;
  x10 = dd28;

  int s1, s2, s3, s4, s5, s6, s7, s8, s9, s10;
  s1 = floor((dd2 - dd1) / dd3);
  s2 = floor((dd5 - dd4) / dd6);
  s3 = floor((dd8 - dd7) / dd9);
  s4 = floor((dd11 - dd10) / dd12);
  s5 = floor((dd14 - dd13) / dd15);
  s6 = floor((dd17 - dd16) / dd18);
  s7 = floor((dd20 - dd19) / dd21);
  s8 = floor((dd23 - dd22) / dd24);
  s9 = floor((dd26 - dd25) / dd27);
  s10 = floor((dd29 - dd28) / dd30);

  if (use_extra) {
    // Precompute bounds for term pruning
    double min_bounds[10][10];
    double max_bounds[10][10];
    for (int col = 0; col < 10; ++col) {
      double start_val = b[3*col];
      double step_val = b[3*col + 2];
      int count = floor((b[3*col + 1] - start_val) / step_val);
      double first_elem = start_val + 0 * step_val;
      double last_elem = start_val + (count > 0 ? count - 1 : 0) * step_val;

      for (int row = 0; row < 10; ++row) {
        double coeff_val = a[12*row + col];
        double first_term = coeff_val * first_elem;
        double last_term = coeff_val * last_elem;
        min_bounds[row][col] = min(first_term, last_term);
        max_bounds[row][col] = max(first_term, last_term);
      }
    }

  // Meaning of partial_i_k:
  // - 'i' is the constraint equation index (1 to 10).
  // - 'k' is the loop level up to which terms are accumulated (using x1 to xk).
  // Example: partial_2_3 is the partial sum for equation 2 using x1, x2, and x3.

  for (int r1 = 0; r1 < s1; ++r1) {
    x1 = dd1 + r1 * dd3;

    double partial_1_1 = c11 * x1;
    double partial_1_2 = c21 * x1;
    double partial_1_3 = c31 * x1;
    double partial_1_4 = c41 * x1;
    double partial_1_5 = c51 * x1;
    double partial_1_6 = c61 * x1;
    double partial_1_7 = c71 * x1;
    double partial_1_8 = c81 * x1;
    double partial_1_9 = c91 * x1;
    double partial_1_10 = c101 * x1;

    // Prune branch early if bounds checking fails
    if (reject_partial(partial_1_1, 1, 0, d1, e1, min_bounds, max_bounds) ||
        reject_partial(partial_1_2, 1, 1, d2, e2, min_bounds, max_bounds) ||
        reject_partial(partial_1_3, 1, 2, d3, e3, min_bounds, max_bounds) ||
        reject_partial(partial_1_4, 1, 3, d4, e4, min_bounds, max_bounds) ||
        reject_partial(partial_1_5, 1, 4, d5, e5, min_bounds, max_bounds) ||
        reject_partial(partial_1_6, 1, 5, d6, e6, min_bounds, max_bounds) ||
        reject_partial(partial_1_7, 1, 6, d7, e7, min_bounds, max_bounds) ||
        reject_partial(partial_1_8, 1, 7, d8, e8, min_bounds, max_bounds) ||
        reject_partial(partial_1_9, 1, 8, d9, e9, min_bounds, max_bounds) ||
        reject_partial(partial_1_10, 1, 9, d10, e10, min_bounds, max_bounds))
      continue;

    for (int r2 = 0; r2 < s2; ++r2) {
      x2 = dd4 + r2 * dd6;

      double partial_2_1 = partial_1_1 + c12 * x2;
      double partial_2_2 = partial_1_2 + c22 * x2;
      double partial_2_3 = partial_1_3 + c32 * x2;
      double partial_2_4 = partial_1_4 + c42 * x2;
      double partial_2_5 = partial_1_5 + c52 * x2;
      double partial_2_6 = partial_1_6 + c62 * x2;
      double partial_2_7 = partial_1_7 + c72 * x2;
      double partial_2_8 = partial_1_8 + c82 * x2;
      double partial_2_9 = partial_1_9 + c92 * x2;
      double partial_2_10 = partial_1_10 + c102 * x2;

      if (reject_partial(partial_2_1, 2, 0, d1, e1, min_bounds, max_bounds) ||
          reject_partial(partial_2_2, 2, 1, d2, e2, min_bounds, max_bounds) ||
          reject_partial(partial_2_3, 2, 2, d3, e3, min_bounds, max_bounds) ||
          reject_partial(partial_2_4, 2, 3, d4, e4, min_bounds, max_bounds) ||
          reject_partial(partial_2_5, 2, 4, d5, e5, min_bounds, max_bounds) ||
          reject_partial(partial_2_6, 2, 5, d6, e6, min_bounds, max_bounds) ||
          reject_partial(partial_2_7, 2, 6, d7, e7, min_bounds, max_bounds) ||
          reject_partial(partial_2_8, 2, 7, d8, e8, min_bounds, max_bounds) ||
          reject_partial(partial_2_9, 2, 8, d9, e9, min_bounds, max_bounds) ||
          reject_partial(partial_2_10, 2, 9, d10, e10, min_bounds, max_bounds))
        continue;

      for (int r3 = 0; r3 < s3; ++r3) {
        x3 = dd7 + r3 * dd9;

        double partial_3_1 = partial_2_1 + c13 * x3;
        double partial_3_2 = partial_2_2 + c23 * x3;
        double partial_3_3 = partial_2_3 + c33 * x3;
        double partial_3_4 = partial_2_4 + c43 * x3;
        double partial_3_5 = partial_2_5 + c53 * x3;
        double partial_3_6 = partial_2_6 + c63 * x3;
        double partial_3_7 = partial_2_7 + c73 * x3;
        double partial_3_8 = partial_2_8 + c83 * x3;
        double partial_3_9 = partial_2_9 + c93 * x3;
        double partial_3_10 = partial_2_10 + c103 * x3;

        if (reject_partial(partial_3_1, 3, 0, d1, e1, min_bounds, max_bounds) ||
            reject_partial(partial_3_2, 3, 1, d2, e2, min_bounds, max_bounds) ||
            reject_partial(partial_3_3, 3, 2, d3, e3, min_bounds, max_bounds) ||
            reject_partial(partial_3_4, 3, 3, d4, e4, min_bounds, max_bounds) ||
            reject_partial(partial_3_5, 3, 4, d5, e5, min_bounds, max_bounds) ||
            reject_partial(partial_3_6, 3, 5, d6, e6, min_bounds, max_bounds) ||
            reject_partial(partial_3_7, 3, 6, d7, e7, min_bounds, max_bounds) ||
            reject_partial(partial_3_8, 3, 7, d8, e8, min_bounds, max_bounds) ||
            reject_partial(partial_3_9, 3, 8, d9, e9, min_bounds, max_bounds) ||
            reject_partial(partial_3_10, 3, 9, d10, e10, min_bounds, max_bounds))
          continue;

        for (int r4 = 0; r4 < s4; ++r4) {
          x4 = dd10 + r4 * dd12;

          double partial_4_1 = partial_3_1 + c14 * x4;
          double partial_4_2 = partial_3_2 + c24 * x4;
          double partial_4_3 = partial_3_3 + c34 * x4;
          double partial_4_4 = partial_3_4 + c44 * x4;
          double partial_4_5 = partial_3_5 + c54 * x4;
          double partial_4_6 = partial_3_6 + c64 * x4;
          double partial_4_7 = partial_3_7 + c74 * x4;
          double partial_4_8 = partial_3_8 + c84 * x4;
          double partial_4_9 = partial_3_9 + c94 * x4;
          double partial_4_10 = partial_3_10 + c104 * x4;

          if (reject_partial(partial_4_1, 4, 0, d1, e1, min_bounds, max_bounds) ||
              reject_partial(partial_4_2, 4, 1, d2, e2, min_bounds, max_bounds) ||
              reject_partial(partial_4_3, 4, 2, d3, e3, min_bounds, max_bounds) ||
              reject_partial(partial_4_4, 4, 3, d4, e4, min_bounds, max_bounds) ||
              reject_partial(partial_4_5, 4, 4, d5, e5, min_bounds, max_bounds) ||
              reject_partial(partial_4_6, 4, 5, d6, e6, min_bounds, max_bounds) ||
              reject_partial(partial_4_7, 4, 6, d7, e7, min_bounds, max_bounds) ||
              reject_partial(partial_4_8, 4, 7, d8, e8, min_bounds, max_bounds) ||
              reject_partial(partial_4_9, 4, 8, d9, e9, min_bounds, max_bounds) ||
              reject_partial(partial_4_10, 4, 9, d10, e10, min_bounds, max_bounds))
            continue;
    
          for (int r5 = 0; r5 < s5; ++r5) {
            x5 = dd13 + r5 * dd15;

            double partial_5_1 = partial_4_1 + c15 * x5;
            double partial_5_2 = partial_4_2 + c25 * x5;
            double partial_5_3 = partial_4_3 + c35 * x5;
            double partial_5_4 = partial_4_4 + c45 * x5;
            double partial_5_5 = partial_4_5 + c55 * x5;
            double partial_5_6 = partial_4_6 + c65 * x5;
            double partial_5_7 = partial_4_7 + c75 * x5;
            double partial_5_8 = partial_4_8 + c85 * x5;
            double partial_5_9 = partial_4_9 + c95 * x5;
            double partial_5_10 = partial_4_10 + c105 * x5;

            if (reject_partial(partial_5_1, 5, 0, d1, e1, min_bounds, max_bounds) ||
                reject_partial(partial_5_2, 5, 1, d2, e2, min_bounds, max_bounds) ||
                reject_partial(partial_5_3, 5, 2, d3, e3, min_bounds, max_bounds) ||
                reject_partial(partial_5_4, 5, 3, d4, e4, min_bounds, max_bounds) ||
                reject_partial(partial_5_5, 5, 4, d5, e5, min_bounds, max_bounds) ||
                reject_partial(partial_5_6, 5, 5, d6, e6, min_bounds, max_bounds) ||
                reject_partial(partial_5_7, 5, 6, d7, e7, min_bounds, max_bounds) ||
                reject_partial(partial_5_8, 5, 7, d8, e8, min_bounds, max_bounds) ||
                reject_partial(partial_5_9, 5, 8, d9, e9, min_bounds, max_bounds) ||
                reject_partial(partial_5_10, 5, 9, d10, e10, min_bounds, max_bounds))
              continue;

            for (int r6 = 0; r6 < s6; ++r6) {
              x6 = dd16 + r6 * dd18;

              double partial_6_1 = partial_5_1 + c16 * x6;
              double partial_6_2 = partial_5_2 + c26 * x6;
              double partial_6_3 = partial_5_3 + c36 * x6;
              double partial_6_4 = partial_5_4 + c46 * x6;
              double partial_6_5 = partial_5_5 + c56 * x6;
              double partial_6_6 = partial_5_6 + c66 * x6;
              double partial_6_7 = partial_5_7 + c76 * x6;
              double partial_6_8 = partial_5_8 + c86 * x6;
              double partial_6_9 = partial_5_9 + c96 * x6;
              double partial_6_10 = partial_5_10 + c106 * x6;

              if (reject_partial(partial_6_1, 6, 0, d1, e1, min_bounds, max_bounds) ||
                  reject_partial(partial_6_2, 6, 1, d2, e2, min_bounds, max_bounds) ||
                  reject_partial(partial_6_3, 6, 2, d3, e3, min_bounds, max_bounds) ||
                  reject_partial(partial_6_4, 6, 3, d4, e4, min_bounds, max_bounds) ||
                  reject_partial(partial_6_5, 6, 4, d5, e5, min_bounds, max_bounds) ||
                  reject_partial(partial_6_6, 6, 5, d6, e6, min_bounds, max_bounds) ||
                  reject_partial(partial_6_7, 6, 6, d7, e7, min_bounds, max_bounds) ||
                  reject_partial(partial_6_8, 6, 7, d8, e8, min_bounds, max_bounds) ||
                  reject_partial(partial_6_9, 6, 8, d9, e9, min_bounds, max_bounds) ||
                  reject_partial(partial_6_10, 6, 9, d10, e10, min_bounds, max_bounds))
                continue;

              for (int r7 = 0; r7 < s7; ++r7) {
                x7 = dd19 + r7 * dd21;

                double partial_7_1 = partial_6_1 + c17 * x7;
                double partial_7_2 = partial_6_2 + c27 * x7;
                double partial_7_3 = partial_6_3 + c37 * x7;
                double partial_7_4 = partial_6_4 + c47 * x7;
                double partial_7_5 = partial_6_5 + c57 * x7;
                double partial_7_6 = partial_6_6 + c67 * x7;
                double partial_7_7 = partial_6_7 + c77 * x7;
                double partial_7_8 = partial_6_8 + c87 * x7;
                double partial_7_9 = partial_6_9 + c97 * x7;
                double partial_7_10 = partial_6_10 + c107 * x7;

                if (reject_partial(partial_7_1, 7, 0, d1, e1, min_bounds, max_bounds) ||
                    reject_partial(partial_7_2, 7, 1, d2, e2, min_bounds, max_bounds) ||
                    reject_partial(partial_7_3, 7, 2, d3, e3, min_bounds, max_bounds) ||
                    reject_partial(partial_7_4, 7, 3, d4, e4, min_bounds, max_bounds) ||
                    reject_partial(partial_7_5, 7, 4, d5, e5, min_bounds, max_bounds) ||
                    reject_partial(partial_7_6, 7, 5, d6, e6, min_bounds, max_bounds) ||
                    reject_partial(partial_7_7, 7, 6, d7, e7, min_bounds, max_bounds) ||
                    reject_partial(partial_7_8, 7, 7, d8, e8, min_bounds, max_bounds) ||
                    reject_partial(partial_7_9, 7, 8, d9, e9, min_bounds, max_bounds) ||
                    reject_partial(partial_7_10, 7, 9, d10, e10, min_bounds, max_bounds))
                  continue;

                for (int r8 = 0; r8 < s8; ++r8) {
                  x8 = dd22 + r8 * dd24;

                  double partial_8_1 = partial_7_1 + c18 * x8;
                  double partial_8_2 = partial_7_2 + c28 * x8;
                  double partial_8_3 = partial_7_3 + c38 * x8;
                  double partial_8_4 = partial_7_4 + c48 * x8;
                  double partial_8_5 = partial_7_5 + c58 * x8;
                  double partial_8_6 = partial_7_6 + c68 * x8;
                  double partial_8_7 = partial_7_7 + c78 * x8;
                  double partial_8_8 = partial_7_8 + c88 * x8;
                  double partial_8_9 = partial_7_9 + c98 * x8;
                  double partial_8_10 = partial_7_10 + c108 * x8;

                  if (reject_partial(partial_8_1, 8, 0, d1, e1, min_bounds, max_bounds) ||
                      reject_partial(partial_8_2, 8, 1, d2, e2, min_bounds, max_bounds) ||
                      reject_partial(partial_8_3, 8, 2, d3, e3, min_bounds, max_bounds) ||
                      reject_partial(partial_8_4, 8, 3, d4, e4, min_bounds, max_bounds) ||
                      reject_partial(partial_8_5, 8, 4, d5, e5, min_bounds, max_bounds) ||
                      reject_partial(partial_8_6, 8, 5, d6, e6, min_bounds, max_bounds) ||
                      reject_partial(partial_8_7, 8, 6, d7, e7, min_bounds, max_bounds) ||
                      reject_partial(partial_8_8, 8, 7, d8, e8, min_bounds, max_bounds) ||
                      reject_partial(partial_8_9, 8, 8, d9, e9, min_bounds, max_bounds) ||
                      reject_partial(partial_8_10, 8, 9, d10, e10, min_bounds, max_bounds))
                    continue;

                  for (int r9 = 0; r9 < s9; ++r9) {
                    x9 = dd25 + r9 * dd27;

                    double partial_9_1 = partial_8_1 + c19 * x9;
                    double partial_9_2 = partial_8_2 + c29 * x9;
                    double partial_9_3 = partial_8_3 + c39 * x9;
                    double partial_9_4 = partial_8_4 + c49 * x9;
                    double partial_9_5 = partial_8_5 + c59 * x9;
                    double partial_9_6 = partial_8_6 + c69 * x9;
                    double partial_9_7 = partial_8_7 + c79 * x9;
                    double partial_9_8 = partial_8_8 + c89 * x9;
                    double partial_9_9 = partial_8_9 + c99 * x9;
                    double partial_9_10 = partial_8_10 + c109 * x9;

                    if (reject_partial(partial_9_1, 9, 0, d1, e1, min_bounds, max_bounds) ||
                        reject_partial(partial_9_2, 9, 1, d2, e2, min_bounds, max_bounds) ||
                        reject_partial(partial_9_3, 9, 2, d3, e3, min_bounds, max_bounds) ||
                        reject_partial(partial_9_4, 9, 3, d4, e4, min_bounds, max_bounds) ||
                        reject_partial(partial_9_5, 9, 4, d5, e5, min_bounds, max_bounds) ||
                        reject_partial(partial_9_6, 9, 5, d6, e6, min_bounds, max_bounds) ||
                        reject_partial(partial_9_7, 9, 6, d7, e7, min_bounds, max_bounds) ||
                        reject_partial(partial_9_8, 9, 7, d8, e8, min_bounds, max_bounds) ||
                        reject_partial(partial_9_9, 9, 8, d9, e9, min_bounds, max_bounds) ||
                        reject_partial(partial_9_10, 9, 9, d10, e10, min_bounds, max_bounds))
                      continue;

                    // Verify final constraints and save valid points
                    auto check_candidate = [&](double candidate_x10) {
                      x10 = candidate_x10;

                      q1 = fabs(partial_9_1 + c110 * x10 - d1);
                      if(q1 > e1) return;

                      q2 = fabs(partial_9_2 + c210 * x10 - d2);
                      if(q2 > e2) return;

                      q3 = fabs(partial_9_3 + c310 * x10 - d3);
                      if(q3 > e3) return;

                      q4 = fabs(partial_9_4 + c410 * x10 - d4);
                      if(q4 > e4) return;
                      
                      q5 = fabs(partial_9_5 + c510 * x10 - d5);
                      if(q5 > e5) return;

                      q6 = fabs(partial_9_6 + c610 * x10 - d6);
                      if(q6 > e6) return;

                      q7 = fabs(partial_9_7 + c710 * x10 - d7);
                      if(q7 > e7) return;

                      q8 = fabs(partial_9_8 + c810 * x10 - d8);
                      if(q8 > e8) return;

                      q9 = fabs(partial_9_9 + c910 * x10 - d9);
                      if(q9 > e9) return;

                      q10 = fabs(partial_9_10 + c1010 * x10 - d10);
                      if(q10 > e10) return;

                      pnts = pnts + 1;

                      results << x1 << '\t';
                      results << x2 << '\t';
                      results << x3 << '\t';
                      results << x4 << '\t';
                      results << x5 << '\t';
                      results << x6 << '\t';
                      results << x7 << '\t';
                      results << x8 << '\t';
                      results << x9 << '\t';
                      results << x10 << '\n';
                    };

                    int r10 = 0;
                    // 4-way loop unrolling for performance enhancement
                    for (; s10 - r10 >= 4; r10 += 4) {
                      check_candidate(dd28 + r10 * dd30);
                      check_candidate(dd28 + (r10 + 1) * dd30);
                      check_candidate(dd28 + (r10 + 2) * dd30);
                      check_candidate(dd28 + (r10 + 3) * dd30);
                    }
                    for (; r10 < s10; ++r10) {
                      check_candidate(dd28 + r10 * dd30);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  } else {
    x10 = dd28;
    for (int r1 = 0; r1 < s1; ++r1) {
      x1 = dd1 + r1 * dd3;
      double partial_1_1 = c11 * x1;
      double partial_1_2 = c21 * x1;
      double partial_1_3 = c31 * x1;
      double partial_1_4 = c41 * x1;
      double partial_1_5 = c51 * x1;
      double partial_1_6 = c61 * x1;
      double partial_1_7 = c71 * x1;
      double partial_1_8 = c81 * x1;
      double partial_1_9 = c91 * x1;
      double partial_1_10 = c101 * x1;
      for (int r2 = 0; r2 < s2; ++r2) {
        x2 = dd4 + r2 * dd6;
        double partial_2_1 = partial_1_1 + c12 * x2;
        double partial_2_2 = partial_1_2 + c22 * x2;
        double partial_2_3 = partial_1_3 + c32 * x2;
        double partial_2_4 = partial_1_4 + c42 * x2;
        double partial_2_5 = partial_1_5 + c52 * x2;
        double partial_2_6 = partial_1_6 + c62 * x2;
        double partial_2_7 = partial_1_7 + c72 * x2;
        double partial_2_8 = partial_1_8 + c82 * x2;
        double partial_2_9 = partial_1_9 + c92 * x2;
        double partial_2_10 = partial_1_10 + c102 * x2;
        for (int r3 = 0; r3 < s3; ++r3) {
          x3 = dd7 + r3 * dd9;
          double partial_3_1 = partial_2_1 + c13 * x3;
          double partial_3_2 = partial_2_2 + c23 * x3;
          double partial_3_3 = partial_2_3 + c33 * x3;
          double partial_3_4 = partial_2_4 + c43 * x3;
          double partial_3_5 = partial_2_5 + c53 * x3;
          double partial_3_6 = partial_2_6 + c63 * x3;
          double partial_3_7 = partial_2_7 + c73 * x3;
          double partial_3_8 = partial_2_8 + c83 * x3;
          double partial_3_9 = partial_2_9 + c93 * x3;
          double partial_3_10 = partial_2_10 + c103 * x3;
          for (int r4 = 0; r4 < s4; ++r4) {
            x4 = dd10 + r4 * dd12;
            double partial_4_1 = partial_3_1 + c14 * x4;
            double partial_4_2 = partial_3_2 + c24 * x4;
            double partial_4_3 = partial_3_3 + c34 * x4;
            double partial_4_4 = partial_3_4 + c44 * x4;
            double partial_4_5 = partial_3_5 + c54 * x4;
            double partial_4_6 = partial_3_6 + c64 * x4;
            double partial_4_7 = partial_3_7 + c74 * x4;
            double partial_4_8 = partial_3_8 + c84 * x4;
            double partial_4_9 = partial_3_9 + c94 * x4;
            double partial_4_10 = partial_3_10 + c104 * x4;
            for (int r5 = 0; r5 < s5; ++r5) {
              x5 = dd13 + r5 * dd15;
              double partial_5_1 = partial_4_1 + c15 * x5;
              double partial_5_2 = partial_4_2 + c25 * x5;
              double partial_5_3 = partial_4_3 + c35 * x5;
              double partial_5_4 = partial_4_4 + c45 * x5;
              double partial_5_5 = partial_4_5 + c55 * x5;
              double partial_5_6 = partial_4_6 + c65 * x5;
              double partial_5_7 = partial_4_7 + c75 * x5;
              double partial_5_8 = partial_4_8 + c85 * x5;
              double partial_5_9 = partial_4_9 + c95 * x5;
              double partial_5_10 = partial_4_10 + c105 * x5;
              for (int r6 = 0; r6 < s6; ++r6) {
                x6 = dd16 + r6 * dd18;
                double partial_6_1 = partial_5_1 + c16 * x6;
                double partial_6_2 = partial_5_2 + c26 * x6;
                double partial_6_3 = partial_5_3 + c36 * x6;
                double partial_6_4 = partial_5_4 + c46 * x6;
                double partial_6_5 = partial_5_5 + c56 * x6;
                double partial_6_6 = partial_5_6 + c66 * x6;
                double partial_6_7 = partial_5_7 + c76 * x6;
                double partial_6_8 = partial_5_8 + c86 * x6;
                double partial_6_9 = partial_5_9 + c96 * x6;
                double partial_6_10 = partial_5_10 + c106 * x6;
                for (int r7 = 0; r7 < s7; ++r7) {
                  x7 = dd19 + r7 * dd21;
                  double partial_7_1 = partial_6_1 + c17 * x7;
                  double partial_7_2 = partial_6_2 + c27 * x7;
                  double partial_7_3 = partial_6_3 + c37 * x7;
                  double partial_7_4 = partial_6_4 + c47 * x7;
                  double partial_7_5 = partial_6_5 + c57 * x7;
                  double partial_7_6 = partial_6_6 + c67 * x7;
                  double partial_7_7 = partial_6_7 + c77 * x7;
                  double partial_7_8 = partial_6_8 + c87 * x7;
                  double partial_7_9 = partial_6_9 + c97 * x7;
                  double partial_7_10 = partial_6_10 + c107 * x7;
                  for (int r8 = 0; r8 < s8; ++r8) {
                    x8 = dd22 + r8 * dd24;
                    double partial_8_1 = partial_7_1 + c18 * x8;
                    double partial_8_2 = partial_7_2 + c28 * x8;
                    double partial_8_3 = partial_7_3 + c38 * x8;
                    double partial_8_4 = partial_7_4 + c48 * x8;
                    double partial_8_5 = partial_7_5 + c58 * x8;
                    double partial_8_6 = partial_7_6 + c68 * x8;
                    double partial_8_7 = partial_7_7 + c78 * x8;
                    double partial_8_8 = partial_7_8 + c88 * x8;
                    double partial_8_9 = partial_7_9 + c98 * x8;
                    double partial_8_10 = partial_7_10 + c108 * x8;
                    for (int r9 = 0; r9 < s9; ++r9) {
                      x9 = dd25 + r9 * dd27;
                      double partial_9_1 = partial_8_1 + c19 * x9;
                      double partial_9_2 = partial_8_2 + c29 * x9;
                      double partial_9_3 = partial_8_3 + c39 * x9;
                      double partial_9_4 = partial_8_4 + c49 * x9;
                      double partial_9_5 = partial_8_5 + c59 * x9;
                      double partial_9_6 = partial_8_6 + c69 * x9;
                      double partial_9_7 = partial_8_7 + c79 * x9;
                      double partial_9_8 = partial_8_8 + c89 * x9;
                      double partial_9_9 = partial_8_9 + c99 * x9;
                      double partial_9_10 = partial_8_10 + c109 * x9;

                      auto check_candidate = [&](double candidate_x10) {
                        x10 = candidate_x10;
                        
                        q1 = fabs(partial_9_1 + c110 * x10 - d1);
                        if(q1 > e1) return;

                        q2 = fabs(partial_9_2 + c210 * x10 - d2);
                        if(q2 > e2) return;

                        q3 = fabs(partial_9_3 + c310 * x10 - d3);
                        if(q3 > e3) return;

                        q4 = fabs(partial_9_4 + c410 * x10 - d4);
                        if(q4 > e4) return;
                        
                        q5 = fabs(partial_9_5 + c510 * x10 - d5);
                        if(q5 > e5) return;

                        q6 = fabs(partial_9_6 + c610 * x10 - d6);
                        if(q6 > e6) return;

                        q7 = fabs(partial_9_7 + c710 * x10 - d7);
                        if(q7 > e7) return;

                        q8 = fabs(partial_9_8 + c810 * x10 - d8);
                        if(q8 > e8) return;

                        q9 = fabs(partial_9_9 + c910 * x10 - d9);
                        if(q9 > e9) return;

                        q10 = fabs(partial_9_10 + c1010 * x10 - d10);
                        if(q10 > e10) return;
                        
                        pnts = pnts + 1;
                        results << x1 << '\t';
                        results << x2 << '\t';
                        results << x3 << '\t';
                        results << x4 << '\t';
                        results << x5 << '\t';
                        results << x6 << '\t';
                        results << x7 << '\t';
                        results << x8 << '\t';
                        results << x9 << '\t';
                        results << x10 << '\n';
                      };

                      int r10 = 0;
                      for (; s10 - r10 >= 4; r10 += 4) {
                        check_candidate(dd28 + (r10 + 0) * dd30);
                        check_candidate(dd28 + (r10 + 1) * dd30);
                        check_candidate(dd28 + (r10 + 2) * dd30);
                        check_candidate(dd28 + (r10 + 3) * dd30);
                      }
                      for (; r10 < s10; ++r10) {
                        check_candidate(dd28 + r10 * dd30);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  results.close();
  if (!results) {
    cerr << "Error writing results file!\n";
    exit(EXIT_FAILURE);
  }
  cout << "result pnts: " << pnts << '\n';
}
