/* bartz/src/bartz/mcmcstep/_cuda/src/sparse.cuh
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

// Variable selection. The table of split probabilities the
// proposals draw from, and bartz's step_sparse (step_s with its data
// augmentation, step_theta) as a chain of small kernels.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "kernels.h"
#include "draws.cuh"
#include "forest.cuh"
#include "rng.cuh"

namespace bartz {

using SparseArgs = ::BartzSparseArgs;

constexpr int kSparseThreads = 256;
constexpr float kLogHuge = 46.051701859880914f;  // 20 log(10)
constexpr float kNegInf = -INFINITY;

__device__ __forceinline__ bool is_neg_inf(float x) { return x == kNegInf; }

// jnp.logaddexp
__device__ __forceinline__ float log_add_exp(float x, float y) {
  const float d = x - y;
  if (d != d) return x + y;
  return fmaxf(x, y) + log1pf(expf(-fabsf(d)));
}

// One thread per row of the table of a chain: bartz's categorical_table.
__global__ void table_kernel(ProposeArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trows) return;
  const int row = int(flat / a.trows), tr = int(flat % a.trows);
  const float* log_s = a.log_s + int64_t(row / (a.rows / a.ls_rows)) * a.p;
  const void* blocked = static_cast<const char*>(a.blocked) +
                        int64_t(row / (a.rows / a.bl_rows)) * a.q * a.blocked_bytes;
  float* tab = a.table + int64_t(row) * (a.trows * (a.cols + 2));
  float* logits = tab + int64_t(tr) * a.cols;
  float m = kNegInf;
  for (int c = 0; c < a.cols; ++c) {
    const int j = tr * a.cols + c;
    float v = j < a.p ? log_s[j] : kNegInf;
    int lo = 0, hi = a.q;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (load_uint(blocked, a.blocked_bytes, mid) < j) lo = mid + 1;
      else hi = mid;
    }
    if (lo < a.q && load_uint(blocked, a.blocked_bytes, lo) == j) v = kNegInf;
    logits[c] = v;
    m = fmaxf(m, v);
  }
  const float shift = is_neg_inf(m) ? 0.f : m;
  float sum = 0.f;
  for (int c = 0; c < a.cols; ++c) sum += expf(logits[c] - shift);
  tab[int64_t(a.trows) * a.cols + tr] = m;
  tab[int64_t(a.trows) * (a.cols + 1) + tr] = sum;
}

// bartz's categorical_exclude on the table of a chain: a variable out of
// those not in the sorted `exclude`, `p` if none has weight.
__device__ inline int sparse_variable(const ProposeArgs& a, const float* tab,
                                      const int* exclude, int num_exclude, Key key) {
  const int cols = a.cols, trows = a.trows;
  const float* row_max = tab + int64_t(trows) * cols;
  const float* row_sum = row_max + trows;
  auto masked = [&](int r, int c) {
    const int j = r * cols + c;
    for (int i = 0; i < num_exclude; ++i)
      if (exclude[i] == j) return kNegInf;
    return tab[j];
  };
  // the rows with excluded values, recomputed
  int touched[kMaxDepth];
  float tmax[kMaxDepth], tsum[kMaxDepth];
  int num_touched = 0;
  for (int i = 0; i < num_exclude; ++i) {
    const int r = exclude[i] / cols;
    if (num_touched && touched[num_touched - 1] == r) continue;
    float m = kNegInf;
    for (int c = 0; c < cols; ++c) m = fmaxf(m, masked(r, c));
    const float shift = is_neg_inf(m) ? 0.f : m;
    float sum = 0.f;
    for (int c = 0; c < cols; ++c) sum += expf(masked(r, c) - shift);
    touched[num_touched] = r, tmax[num_touched] = m, tsum[num_touched] = sum;
    ++num_touched;
  }
  auto stats = [&](int r, float* m, float* s) {
    for (int i = 0; i < num_touched; ++i)
      if (touched[i] == r) {
        *m = tmax[i], *s = tsum[i];
        return;
      }
    *m = row_max[r], *s = row_sum[r];
  };
  float top = kNegInf;
  for (int r = 0; r < trows; ++r) {
    float m, s;
    stats(r, &m, &s);
    top = fmaxf(top, m);
  }
  if (is_neg_inf(top)) top = 0.f;
  const int bits_row = int(random_bits(key, 0) >> 2);
  const int bits_col = int(random_bits(key, 1) >> 2);
  const int r = categorical_cumsum(bits_row, trows, [&](int j) {
    float m, s;
    stats(j, &m, &s);
    return expf(m - top) * s;
  });
  if (r >= trows) return a.p;
  float m, s;
  stats(r, &m, &s);
  if (is_neg_inf(m)) m = 0.f;
  const int c = categorical_cumsum(bits_col, cols,
                                   [&](int j) { return expf(masked(r, j) - m); });
  const int u = r * cols + c;
  return u < a.p ? u : a.p;
}

// ---- step_sparse ----------------------------------------------------------

// work slots: floats 0 normalized log_s, 1 rest_ratio, 2 peak, 3 total;
// uints 0 top_bit, 1 varcount; scalars: log_top [32], then these
constexpr int kLogRest = 32, kPEff = 33, kSparseScalars = 34;

struct SparseView {
  const SparseArgs& a;
  int row;
  __device__ SparseView(const SparseArgs& args, int r) : a(args), row(r) {}
  __device__ const float* log_s() const {
    return a.log_s + int64_t(row / (a.rows / a.ls_rows)) * a.p;
  }
  __device__ const void* max_split() const {
    return static_cast<const char*>(a.max_split) +
           int64_t(row / (a.rows / a.ms_rows)) * a.p * a.max_split_bytes;
  }
  __device__ bool selectable(int j) const {
    return load_uint(max_split(), a.max_split_bytes, j) > 0;
  }
  __device__ float* fwork(int slot) const {
    return a.vwork + (int64_t(row) * 4 + slot) * a.p;
  }
  __device__ uint32_t* uwork(int slot) const {
    return a.uwork + (int64_t(row) * 2 + slot) * a.p;
  }
  __device__ float* swork() const { return a.swork + int64_t(row) * kSparseScalars; }
  __device__ Key key() const { return {a.key[2 * row], a.key[2 * row + 1]}; }
  __device__ bool on() const { return a.on[row / (a.rows / a.on_rows)] != 0; }
};


// One thread per chain and predictor.
__global__ void sparse_init_kernel(SparseArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.p) return;
  const int row = int(flat / a.p), j = int(flat % a.p);
  const SparseView v(a, row);
  a.log_s_out[flat] = v.log_s()[j];
  if (j == 0) a.theta_out[row] = a.theta[row / (a.rows / a.th_rows)];
  v.fwork(2)[j] = kNegInf;
  v.fwork(3)[j] = 0.f;
  v.uwork(0)[j] = 0u;
  v.uwork(1)[j] = 0u;
}

// One thread per node: bartz's var_histogram summed over the trees.
__global__ void sparse_hist_kernel(SparseArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trees * a.leaves) return;
  const int row = int(flat / (int64_t(a.trees) * a.leaves));
  if (!SparseView(a, row).on()) return;
  if (!load_uint(a.split_tree, a.split_bytes, flat)) return;
  const int var = load_uint(a.var_tree, a.var_bytes, flat);
  if (var < a.p) atomicAdd(SparseView(a, row).uwork(1) + var, 1u);
}

template <class Op>
__device__ __forceinline__ float block_reduce(float* sh, float local, Op&& op) {
  sh[threadIdx.x] = local;
  __syncthreads();
  if (threadIdx.x == 0) {
    float acc = sh[0];
    for (unsigned i = 1; i < blockDim.x; ++i) acc = op(acc, sh[i]);
    sh[0] = acc;
  }
  __syncthreads();
  const float out = sh[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ float block_sum(float* sh, float local) {
  return block_reduce(sh, local, [](float x, float y) { return x + y; });
}

__device__ __forceinline__ float block_max(float* sh, float local) {
  return block_reduce(sh, local, [](float x, float y) { return fmaxf(x, y); });
}

// The first position of the maximum; a thread without candidates passes a
// negative index.
__device__ __forceinline__ int block_argmax(float* sh, int* shi, float local,
                                            int index, float* value) {
  sh[threadIdx.x] = local;
  shi[threadIdx.x] = index;
  __syncthreads();
  if (threadIdx.x == 0) {
    float best = 0.f;
    int at = -1;
    for (unsigned i = 0; i < blockDim.x; ++i) {
      const float x = sh[i];
      const int j = shi[i];
      if (j < 0) continue;
      const bool x_nan = x != x, b_nan = best != best;
      const bool better = at < 0 || (x_nan && !b_nan) ||
                          (x_nan == b_nan && (x > best || (x == best && j < at))) ||
                          (x_nan && b_nan && j < at);
      if (better) best = x, at = j;
    }
    sh[0] = best;
    shi[0] = at;
  }
  __syncthreads();
  const int out = shi[0];
  *value = sh[0];
  __syncthreads();
  return out;
}

// One block per chain: bartz's S.from_log_s and the count of the selectable
// predictors.
__global__ void sparse_prep_kernel(SparseArgs a) {
  __shared__ float sh[kSparseThreads];
  __shared__ int shi[kSparseThreads];
  const int row = blockIdx.x, tid = threadIdx.x, T = blockDim.x, p = a.p;
  if (!SparseView(a, row).on()) return;
  const SparseView v(a, row);
  const float* x = v.log_s();
  float* ls = v.fwork(0);
  float* rest_ratio = v.fwork(1);
  uint32_t* top_bit = v.uwork(0);
  float* sw = v.swork();

  float count = 0.f, m = kNegInf;
  for (int j = tid; j < p; j += T)
    if (v.selectable(j)) count += 1.f, m = fmaxf(m, x[j]);
  count = block_sum(sh, count);
  if (tid == 0) sw[kPEff] = fmaxf(count, 1.f);
  if (!a.augment) return;

  // log_softmax over the selectable
  m = block_max(sh, m);
  float sum = 0.f;
  for (int j = tid; j < p; j += T)
    if (v.selectable(j)) sum += expf(x[j] - m);
  const float lse = logf(block_sum(sh, sum));
  for (int j = tid; j < p; j += T)
    ls[j] = v.selectable(j) ? (x[j] - m) - lse : kNegInf;

  // the largest, in order, the first of equal ones
  for (int i = 0; i < a.num_top; ++i) {
    float best = 0.f;
    int at = -1;
    for (int j = tid; j < p; j += T)
      if (!top_bit[j] && (at < 0 || ls[j] > best)) best = ls[j], at = j;
    float value;
    at = block_argmax(sh, shi, best, at, &value);
    if (at >= 0 && at % T == tid) top_bit[at] = 1u << i;
    if (tid == 0) sw[i] = value;
    __syncthreads();
  }

  // the total of the others
  float rest_max = kNegInf;
  for (int j = tid; j < p; j += T)
    if (!top_bit[j]) rest_max = fmaxf(rest_max, ls[j]);
  rest_max = block_max(sh, rest_max);
  if (!isfinite(rest_max)) rest_max = 0.f;
  sum = 0.f;
  for (int j = tid; j < p; j += T)
    if (!top_bit[j]) sum += expf(ls[j] - rest_max);
  const float log_rest = logf(block_sum(sh, sum)) + rest_max;
  if (tid == 0) sw[kLogRest] = log_rest;
  for (int j = tid; j < p; j += T)
    rest_ratio[j] = top_bit[j] || is_neg_inf(ls[j]) ? 0.f : expf(ls[j] - log_rest);
}

__device__ __forceinline__ void atomic_max(float* address, float value) {
  int* p = reinterpret_cast<int*>(address);
  int old = *p;
  while (__int_as_float(old) < value) {
    const int seen = atomicCAS(p, old, __float_as_int(value));
    if (seen == old) break;
    old = seen;
  }
}

// One thread per tree: bartz's log_blocked_mass_tree. Leaves the log mass of
// the nodes in the first quarter of the work of the tree, and its maximum by
// predictor in the peaks.
__global__ void sparse_tree_kernel(SparseArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trees) return;
  const int row = int(flat / a.trees), tree = int(flat % a.trees);
  if (!SparseView(a, row).on()) return;
  const SparseView v(a, row);
  const int L = a.leaves, p = a.p;
  TreeView t;
  t.var = static_cast<const char*>(a.var_tree) + flat * L * a.var_bytes;
  t.split = static_cast<const char*>(a.split_tree) + flat * L * a.split_bytes;
  t.max_split = v.max_split();
  t.var_bytes = a.var_bytes;
  t.split_bytes = a.split_bytes;
  t.max_split_bytes = a.max_split_bytes;
  t.L = L;
  t.depth = 31 - __clz(L);
  t.p = p;
  float* mass = a.twork + flat * 4 * L;
  uint32_t* top = reinterpret_cast<uint32_t*>(mass + L);
  float* weight = mass + 2 * L;
  uint32_t* blocks = reinterpret_cast<uint32_t*>(mass + 3 * L);
  const float* rest_ratio = v.fwork(1);
  const uint32_t* top_bit = v.uwork(0);
  const float* sw = v.swork();
  // step_sparse, step_s, sample_s_augmentation, then the trees
  const Key k_aug = split_key(split_key(v.key(), 0), 1);
  const Key key = split_key(split_key(k_aug, 0), tree);

  // bit 0, 1: the node exhausts its variable for the left, right child;
  // bit 2: the node is internal
  for (int n = 0; n < L; ++n) {
    const int s = t.split_at(n);
    uint32_t b = 0;
    if (s) {
      int l, r;
      t.split_range(n, t.var_at(n), &l, &r);
      b = 4u | uint32_t(s == l) | (uint32_t(s == r - 1) << 1);
    }
    blocks[n] = b;
  }
  for (int n = 0; n < L; ++n) {
    const int parent = n >> 1;
    const bool blocked = (blocks[parent] >> (n & 1)) & 1;
    const int var = t.var_at(parent);
    mass[n] = blocked && var < p ? rest_ratio[var] : 0.f;
    top[n] = blocked && var < p ? top_bit[var] : 0u;
  }
  for (int n = 2; n < L; ++n) mass[n] += mass[n >> 1], top[n] += top[n >> 1];
  for (int n = 0; n < L; ++n) {
    if (!(blocks[n] & 4u)) {
      weight[n] = kNegInf;
      continue;
    }
    const float log_rest = sw[kLogRest] + log1pf(-fminf(mass[n], 1.f));
    float log_max = log_rest;
    for (int i = 0; i < a.num_top; ++i)
      if (!((top[n] >> i) & 1u)) log_max = fmaxf(log_max, sw[i]);
    if (is_neg_inf(log_max)) log_max = 0.f;
    float eligible = expf(log_rest - log_max);
    for (int i = 0; i < a.num_top; ++i)
      if (!((top[n] >> i) & 1u)) eligible += expf(sw[i] - log_max);
    const float exponential = -log1pf(-bits_to_uniform(random_bits(key, n)));
    weight[n] = logf(exponential) - (log_max + logf(eligible));
  }
  for (int n = L / 2 - 1; n >= 1; --n)
    weight[n] = log_add_exp(weight[n], log_add_exp(weight[2 * n], weight[2 * n + 1]));
  float* peak = v.fwork(2);
  for (int n = 0; n < L / 2; ++n) {
    const float left = blocks[n] & 1u ? weight[2 * n] : kNegInf;
    const float right = blocks[n] & 2u ? weight[2 * n + 1] : kNegInf;
    const float log_mass = log_add_exp(left, right);
    mass[n] = log_mass;
    const int var = t.var_at(n);
    if ((blocks[n] & 4u) && var < p) atomic_max(peak + var, log_mass);
  }
}

// One thread per node of the upper half of the heaps: the second pass of
// bartz's scatter_logaddexp.
__global__ void sparse_mass_kernel(SparseArgs a) {
  const int half = a.leaves / 2;
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trees * half) return;
  const int64_t tree = flat / half;
  const int n = int(flat % half), row = int(tree / a.trees);
  if (!SparseView(a, row).on()) return;
  const int64_t node = tree * a.leaves + n;
  if (!load_uint(a.split_tree, a.split_bytes, node)) return;
  const int var = load_uint(a.var_tree, a.var_bytes, node);
  if (var >= a.p) return;
  const SparseView v(a, row);
  const float log_mass = a.twork[tree * 4 * a.leaves + n];
  if (is_neg_inf(log_mass)) return;
  atomicAdd(v.fwork(3) + var, expf(log_mass - v.fwork(2)[var]));
}

// jax.scipy.special.ndtr
__device__ __forceinline__ float ndtr_jax(float x) {
  const float w = x * 0.70710678118654752440f, z = fabsf(w);
  const float y = z < 0.70710678118654752440f ? 1.f + erff(w)
                  : (w > 0.f ? 2.f - erfcf(z) : erfcf(z));
  return 0.5f * y;
}

__device__ inline float peizer_pratt_z(float x, float lambda) {
  const float y = (x + 0.5f) / lambda, d = y - 1.f;
  float t;
  if (fabsf(d) < 0.25f) {
    t = 0.f;
    for (int k = 9; k >= 1; --k)
      t = d * ((k & 1 ? -2.f : 2.f) / float((k + 1) * (k + 2)) + t);
  } else {
    t = (1.f - y * y + 2.f * y * logf(y)) / (d * d);
  }
  return (x - lambda + 2.f / 3.f + 0.02f / (x + 1.f)) * sqrtf((1.f + t) / lambda);
}

// bartz's poisson_from_normal
__device__ inline float poisson_from_normal(float z, float lambda) {
  if (lambda < 7.f) {
    constexpr int terms = 23;
    float pmf = expf(-lambda), cdf = pmf;
    for (int k = 1; k < terms; ++k) pmf *= lambda / float(k), cdf += pmf;
    const float u = ndtr_jax(z) * cdf;
    pmf = expf(-lambda), cdf = pmf;
    float count = cdf < u;
    for (int k = 1; k < terms; ++k) pmf *= lambda / float(k), cdf += pmf, count += cdf < u;
    return count;
  }
  const float s = sqrtf(lambda);
  const float x = lambda + s * z - 2.f / 3.f + z * z / 6.f +
                  z * (1.f - z * z) / (72.f * s) + 0.6f;
  const float c = ceilf(x);
  auto zint = [&](float k) {
    return k < 0.f ? kNegInf : peizer_pratt_z(fmaxf(k, 0.f), lambda);
  };
  const float out = c + 1.f - float(zint(c) >= z) - float(zint(c - 1.f) >= z);
  return fmaxf(out, 0.f);
}

// One thread per chain and predictor: the rest of bartz's step_s.
__global__ void sparse_s_kernel(SparseArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.p) return;
  const int row = int(flat / a.p), j = int(flat % a.p);
  if (!SparseView(a, row).on()) return;
  const SparseView v(a, row);
  const Key k_s = split_key(v.key(), 0);
  const float theta = a.theta[row / (a.rows / a.th_rows)];
  float log_alpha = logf(theta / v.swork()[kPEff] + float(v.uwork(1)[j]));
  if (a.augment) {
    const float peak = v.fwork(2)[j];
    const float log_blocked = is_neg_inf(peak) ? kNegInf : peak + logf(v.fwork(3)[j]);
    const float log_rate = v.fwork(0)[j] + log_blocked;
    const bool huge = log_rate > kLogHuge;
    const Key k_poisson = split_key(split_key(k_s, 1), 1);
    const float count =
        poisson_from_normal(random_normal(k_poisson, j), expf(huge ? 0.f : log_rate));
    log_alpha = log_add_exp(log_alpha, huge ? log_rate : logf(count));
  }
  const bool huge = log_alpha > kLogHuge;
  a.log_s_out[flat] =
      huge ? log_alpha : loggamma(split_key(k_s, 0), expf(huge ? 0.f : log_alpha), j, a.p);
}

__device__ inline float stirling_step_series(float w, int num_terms) {
  const float x = 1.f / (2.f * w + 1.f), x2 = x * x;
  float series = x2 / float(2 * num_terms + 1);
  for (int k = num_terms - 1; k >= 1; --k) series = x2 * (1.f / float(2 * k + 1) + series);
  return series;
}

__device__ inline float stirling_series(float z) {
  const float inv = 1.f / z, inv2 = inv * inv;
  const float coefs[7] = {1.f / 12,   -1.f / 360,       1.f / 1260, -1.f / 1680,
                          1.f / 1188, -691.f / 360360, 1.f / 156};
  float series = 0.f;
  for (int i = 6; i >= 0; --i) series = coefs[i] + inv2 * series;
  return inv * series;
}

// bartz's stirling_remainder
__device__ inline float stirling_remainder(float z) {
  if (z >= 4.f) return stirling_series(z);
  float steps = z >= 0.5f ? stirling_step_series(z, 14) : (z + 0.5f) * log1pf(1.f / z) - 1.f;
  for (int k = 1; k < 4; ++k) steps += stirling_step_series(z + float(k), 8);
  return stirling_series(z + 4.f) + steps;
}

// bartz's log_expm1_ratio
__device__ inline float log_expm1_ratio(float x) {
  const float ax = fabsf(x);
  const float neg = ax < 1e-4f ? -ax / 2.f : logf(-expm1f(-ax)) - logf(ax);
  return fmaxf(x, 0.f) + neg;
}

// One block per chain: bartz's step_theta, on the new log_s.
__global__ void sparse_theta_kernel(SparseArgs a) {
  __shared__ float sh[kSparseThreads];
  __shared__ int shi[kSparseThreads];
  const int row = blockIdx.x, tid = threadIdx.x, T = blockDim.x, p = a.p, G = a.num_grid;
  if (!SparseView(a, row).on()) return;
  const SparseView v(a, row);
  const float* x = a.log_s_out + int64_t(row) * p;
  const float* par = a.par + int64_t(row / (a.rows / a.par_rows)) * 4;
  const float pa = par[0], pb = par[1], rho = par[2], range = par[3];
  const float p_eff = v.swork()[kPEff];

  // log_mean_exp_deviation
  float sum = 0.f;
  for (int j = tid; j < p; j += T)
    if (v.selectable(j)) sum += x[j];
  const float mean = block_sum(sh, sum) / p_eff;
  float m = kNegInf;
  for (int j = tid; j < p; j += T)
    if (v.selectable(j)) m = fmaxf(m, x[j] - mean);
  const float shift = fmaxf(block_max(sh, m) - 30.f, 0.f);
  sum = 0.f;
  float resid = 0.f;
  for (int j = tid; j < p; j += T)
    if (v.selectable(j)) sum += expm1f(x[j] - mean - shift), resid += x[j] - mean;
  sum = block_sum(sh, sum);
  resid = block_sum(sh, resid);
  const float deviation = shift + log1pf(sum / p_eff) - resid / p_eff;

  // the log density at the edges of the grid
  float* log_p = a.gwork + int64_t(row) * (G + 1);
  auto edge = [&](int i) {
    return i < G ? -range * (1.f - float(i) / float(G)) + (range / float(G)) * float(i)
                 : range;
  };
  for (int i = tid; i <= G; i += T) {
    const float e = edge(i);
    const float log_lambda = -log_add_exp(0.f, -e), log1m_lambda = -log_add_exp(0.f, e);
    const float log_c = logf(rho / p_eff) + e;
    const float c = expf(log_c), theta = p_eff * c;
    const float log_lk = (p_eff - 1.f) / 2.f * log_c - theta * deviation +
                         stirling_remainder(theta) - p_eff * stirling_remainder(c);
    log_p[i] = pa * log_lambda + pb * log1m_lambda + log_lk;
  }
  __syncthreads();

  // a bin by the Gumbel trick, then a point in it
  const float width = 2.f * range / float(G);
  const Key k_theta = split_key(split_key(v.key(), 1), 0);
  const Key k_point = split_key(split_key(v.key(), 1), 1);
  float best = 0.f;
  int at = -1;
  for (int i = tid; i < G; i += T) {
    const bool empty = is_neg_inf(log_p[i]) || is_neg_inf(log_p[i + 1]);
    const float rise = log_p[i + 1] - log_p[i];
    const float log_pmf = empty ? kNegInf : log_p[i] + logf(width) + log_expm1_ratio(rise);
    const float u = fmaxf(bits_to_uniform(random_bits(k_theta, i)) + 1.17549435e-38f,
                          1.17549435e-38f);
    const float z = log_pmf - logf(-logf(u));
    const bool z_nan = z != z, b_nan = best != best;
    if (at < 0 || (z_nan && !b_nan) || (!b_nan && z > best)) best = z, at = i;
  }
  float value;
  at = block_argmax(sh, shi, best, at, &value);
  if (tid != 0) return;
  const bool empty = is_neg_inf(log_p[at]) || is_neg_inf(log_p[at + 1]);
  float rise = empty ? 0.f : log_p[at + 1] - log_p[at];
  const float u = bits_to_uniform(random_bits(k_point, 0));
  float t = u;
  if (fabsf(rise) >= 1e-4f) {
    t = rise > 0.f ? 1.f + logf(u + (1.f - u) * expf(-rise)) / rise
                   : log1pf(u * expm1f(rise)) / rise;
    t = fminf(fmaxf(t, 0.f), 1.f);
  }
  a.theta_out[row] = rho * expf(edge(at) + width * t);
}

}  // namespace bartz
