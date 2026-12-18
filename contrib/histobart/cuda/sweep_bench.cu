// Standalone timing of the sweep kernel on synthetic data.
//   sweep_bench  -> one line per configuration, microseconds per tree
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#include "histobart.h"

template <class T>
T* dev(const std::vector<T>& v) {
  T* p;
  cudaMalloc(&p, sizeof(T) * v.size());
  cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice);
  return p;
}

int main(int argc, char** argv) {
  const int trees = 200, L = argc > 1 ? atoi(argv[1]) : 64;
  std::mt19937 rng(0);
  {
    // reference: device to device copy bandwidth
    const size_t bytes = size_t(1) << 30;
    void *x, *y;
    cudaMalloc(&x, bytes); cudaMalloc(&y, bytes);
    cudaMemset(x, 1, bytes); cudaMemset(y, 2, bytes);
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 10; ++k) cudaMemcpy(y, x, bytes, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    const double sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    printf("memcpy_read_plus_write_GB_per_s=%.0f\n", 20.0 * bytes / 1e9 / sec);
    cudaFree(x); cudaFree(y);
  }
  for (int64_t n : {10000, 100000, 1000000, 4000000}) {
    for (int rows : {1, 4}) {
      const size_t tl = size_t(rows) * trees;
      std::vector<float> resid(rows * n);
      std::vector<uint8_t> idx(tl * n);
      std::normal_distribution<float> nd;
      for (auto& x : resid) x = nd(rng);
      // leaves in use grow from 1 to L across the trees, like a real forest
      for (size_t t = 0; t < tl; ++t) {
        const int used = 1 + int(t * 7 % L);
        for (int64_t i = 0; i < n; ++i) idx[t * n + i] = uint8_t(rng() % used);
      }
      std::vector<uint32_t> ti(tl);
      for (size_t t = 0; t < tl; ++t) ti[t] = uint32_t(t % trees);
      std::vector<float> tterm(tl * 16, 0.f), lterm(tl * L * 4, 0.f),
          units(rows * 8);
      for (size_t t = 0; t < tl; ++t) {
        tterm[t * 16 + 5] = tterm[t * 16 + 6] = tterm[t * 16 + 7] = 1e-9f;
        tterm[t * 16 + 9] = tterm[t * 16 + 11] = 1.f;
        tterm[t * 16 + 14] = 1e-6f;
        for (int b = 0; b < L; ++b) lterm[(t * L + b) * 4 + 1] = 1e-6f;
      }
      for (int r = 0; r < rows; ++r) {
        units[r * 8] = 1.f; units[r * 8 + 1] = 1.f; units[r * 8 + 2] = 0.f;
      }

      HistobartSweepArgs a = {};
      a.n = n; a.rows = rows; a.trees = trees; a.leaves = L; a.leaf_f16 = 1;
      a.resid_in = dev(resid);
      a.idx = dev(idx);
      a.move_terms = dev(std::vector<int32_t>(tl * 16, 0));
      a.tree_index = dev(ti);
      a.tree_terms = dev(tterm); a.leaf_terms = dev(lterm); a.units = dev(units);
      float *ro, *lo, *fo, *su; int* ar;
      cudaMalloc(&ro, sizeof(float) * rows * n);
      cudaMalloc(&lo, sizeof(float) * tl * L);
      cudaMalloc(&fo, sizeof(float) * tl * 8);
      cudaMalloc(&su, sizeof(float) * tl * L);
      cudaMalloc(&ar, sizeof(int) * tl);
      a.resid = ro; a.leaf_out = lo; a.flags_out = fo; a.sums = su; a.arrive = ar;

      for (int mode : {0, 1, 2})
        for (int threads : {0, 128, 256, 512})
          for (int ipt : {0, 4, 8, 16})
            for (int debug : {0}) {
              if (debug && threads != 256) continue;
              if (!threads != !ipt) continue;
              a.debug = debug;
              auto run = [&](int reps) {
                auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < reps; ++k) {
                  int e = histobart_sweep(nullptr, &a, 1, 1, mode, ipt, threads);
                  if (e) { printf("error %d\n", e); exit(1); }
                }
                cudaDeviceSynchronize();
                return std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - t0).count() /
                       reps / trees;
              };
              run(2);
              double best = 1e30;
              for (int k = 0; k < 3; ++k) best = std::min(best, run(5));
              printf("n=%lld rows=%d L=%d mode=%d threads=%d ipt=%d debug=%d us_per_tree=%.2f\n",
                     (long long)n, rows, L, mode, threads, ipt, debug, best);
              fflush(stdout);
            }
      for (void* p : {(void*)a.resid_in, (void*)a.idx, (void*)a.tree_index,
                      (void*)a.tree_terms, (void*)a.leaf_terms,
                      (void*)a.units, (void*)ro, (void*)lo, (void*)fo,
                      (void*)su, (void*)ar})
        cudaFree(p);
    }
  }
}
