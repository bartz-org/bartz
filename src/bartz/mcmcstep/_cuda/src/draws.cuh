/* bartz/src/bartz/mcmcstep/_cuda/src/draws.cuh
 *
 * Copyright (c) 2026, The Bartz Contributors
 *
 * This file is part of bartz.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// The draws of precision matrices from their conjugate
// posteriors (bartz's sample_wishart_posterior with its loggamma), and the
// scatter of the leaves they condition on. A thread per chain or per entry.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels.h"
#include "rng.cuh"
#include "terms.cuh"

namespace bartz {

using WishartArgs = ::BartzWishartArgs;
using ScatterArgs = ::BartzScatterArgs;

constexpr int kBoosts = 4;  // n_uniforms of bartz's loggamma

// -jax.random.exponential(key, shape)[i] in float32.
__device__ __forceinline__ float random_log_uniform(Key k, uint64_t i) {
  return log1pf(-bits_to_uniform(random_bits(k, i)));
}

// bartz's loggamma(key, a, shape)[i], with `size` the size of the shape.
__device__ __forceinline__ float loggamma(Key key, float a, uint64_t i, uint64_t size) {
  const Key key_base = split_key(key, 0), key_boost = split_key(key, 1);
  const float ab = a + float(kBoosts);
  const float nu = 2.f * ab;
  const float x = random_normal(key_base, i);
  const float u = 1.f / nu;
  const float t = x * rsqrtf(nu);
  static const float coef[7][3] = {
      {1.0f, -0.2237368f, -0.01513904f},
      {0.4713941f, 0.02607083f, -0.008986007f},
      {0.0001348028f, 0.01128186f, 0.02277679f},
      {-0.008553069f, -0.01153761f, -0.01323293f},
      {0.00312558f, 0.005169654f, -0.006950356f},
      {-0.0008426812f, 0.00253001f, 0.001060438f},
      {0.00009780499f, -0.001450117f, 0.001565326f},
  };
  auto row = [&](int r) { return coef[r][0] + u * (coef[r][1] + u * coef[r][2]); };
  float poly = row(6);
  for (int r = 5; r >= 0; --r) poly = poly * t + row(r);
  poly = fmaxf(poly, 1.17549435e-38f);
  float out = logf(ab) + 3.f * logf(poly);
  float correction = 0.f;
  for (int j = 0; j < kBoosts; ++j)
    correction += random_log_uniform(key_boost, uint64_t(j) * size + i) / (a + float(j));
  return out + correction;
}

// One thread per chain.
__global__ void wishart_kernel(WishartArgs a) {
  const int row = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= a.rows) return;
  const int K = a.k, KK = K * K;
  const Key key = {a.key[2 * row], a.key[2 * row + 1]};
  const Key key0 = split_key(key, 0), key1 = split_key(key, 1);
  const float nu = a.scal[2 * row], marginal_nu = a.scal[2 * row + 1];
  const float* rates = a.rate + int64_t(row) * (a.mode ? KK : 1);
  const float* units = a.unit + int64_t(row) * a.unit_size;
  const float* prec_sum = a.prec_sum + int64_t(row) * a.ps_size;
  const int32_t* fixed = a.fixed ? a.fixed + int64_t(row) * K : nullptr;
  const int32_t* count = a.count + int64_t(row) * a.kc;
  const float* scatter = a.scatter + int64_t(row) * (a.mode == 2 ? KK : K);
  float* out = a.value + int64_t(row) * (a.mode ? KK : 1);
  auto unit = [&](int c) { return units[c % a.unit_size]; };
  const float mult = a.mult ? float(a.mult[row]) : 1.f;

  if (a.mode == 2) {
    float* W = a.work + int64_t(row) * 2 * KK;
    float* A = W + KK;
    auto scale_inv = [&](int i, int j) {
      return rates[i * K + j] + scatter[i * K + j] * (unit(i) * unit(j)) * mult;
    };
    chol_gersh(scale_inv, W, K, true);
    int n = count[0];
    for (int c = 1; c < a.kc; ++c) n = max(n, count[c]);
    const float df = nu + float(n);
    for (int i = 0; i < K; ++i)
      for (int j = 0; j < K; ++j) {
        float v = 0.f;
        if (j < i) v = random_normal(key1, uint64_t(i) * K + j);
        if (j == i)
          v = 1.41421356237309504880f *
              expf(loggamma(key0, (df - float(i)) / 2.f, i, K) / 2.f);
        A[i * K + j] = v;
      }
    for (int j = 0; j < K; ++j) solve_lower_t_s(W, A + j, K, K);
    for (int i = 0; i < K; ++i)
      for (int j = 0; j < K; ++j) {
        float v = 0.f;
        for (int q = 0; q < K; ++q) v += A[i * K + q] * A[j * K + q];
        out[i * K + j] = v;
      }
  } else {
    for (int c = 0; c < K; ++c) {
      const float n = float(count[c % a.kc]);
      const float alpha = marginal_nu / 2.f + n / 2.f;
      const float rate = a.mode ? rates[c * K + c] : rates[0];
      const float u = unit(c);
      const float beta = rate / 2.f + scatter[c] * (u * u) * mult / 2.f;
      float prec = expf(loggamma(key0, alpha, c, K)) / beta;
      if (fixed && fixed[c]) prec = 1.f;
      if (a.mode) {
        for (int d = 0; d < K; ++d) out[c * K + d] = 0.f;
        out[c * K + c] = prec;
      } else {
        out[0] = prec;
      }
    }
  }

  // bartz's step_resid_eff_scale
  for (int c = 0; c < a.eff_size; ++c) {
    const float u = unit(c);
    const float norm2 = scatter[a.mode == 2 ? c * K + c : c] * (u * u);
    float scale = exp2f(rintf(log2f(sqrtf(norm2 / prec_sum[c % a.ps_size]))));
    const int64_t i = int64_t(row) * a.eff_size + c;
    a.eff_out[i] = scale == 0.f ? a.eff_in[i] : scale;
  }
}

// One thread per chain and entry of the scatter matrix of the leaves, plus
// one per chain for their count.
__global__ void scatter_kernel(ScatterArgs a) {
  const int K = a.k, KK = K * K, L = a.leaves;
  const int64_t item = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (item >= int64_t(a.rows) * (KK + 1)) return;
  const int row = int(item / (KK + 1)), e = int(item % (KK + 1));
  const int used = min(a.used[row], a.trees);
  const int64_t base = int64_t(row) * a.trees;
  auto is_leaf = [&](int t, int b) {
    return b == 0 || load_uint(a.split_tree, a.split_bytes, (base + t) * L + b) != 0;
  };
  if (e == KK) {
    int n = 0;
    for (int t = 0; t < used; ++t)
      for (int b = 0; b < L; ++b) n += is_leaf(t, b);
    a.count[row] = n;
  } else {
    const int c = e / K, d = e % K;
    float s = 0.f;
    for (int t = 0; t < used; ++t)
      for (int b = 0; b < L; ++b)
        if (is_leaf(t, b))
          s += load_leaf(a.leaf_tree, a.leaf_bytes, ((base + t) * K + c) * L + b) *
               load_leaf(a.leaf_tree, a.leaf_bytes, ((base + t) * K + d) * L + b);
    a.scatter[int64_t(row) * KK + e] = s;
  }
}

}  // namespace bartz
