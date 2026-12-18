/* bartz/src/bartz/mcmcstep/_cuda/src/terms.cuh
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

// What bartz does on the trees before and after the loop over
// them (caches of the proposed moves, posterior and likelihood terms of the
// leaves, scan order, bookkeeping of the accepted moves), as kernels with a
// thread per tree or per leaf.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels.h"
#include "forest.cuh"
#include "gsweep.cuh"
#include "rng.cuh"

namespace bartz {

using TermsArgs = ::BartzTermsArgs;
using FinishArgs = ::BartzFinishArgs;

constexpr int kAux = 8;  // ints per tree: allowed, lrt_affluent [3], counts [3]

// XLA's single precision erf_inv (Giles' polynomials).
__device__ __forceinline__ float erfinv_f32(float x) {
  float w = -log1pf(-x * x);
  float p;
  if (w < 5.f) {
    w -= 2.5f;
    p = 2.81022636e-08f;
    p = fmaf(p, w, 3.43273939e-07f);
    p = fmaf(p, w, -3.5233877e-06f);
    p = fmaf(p, w, -4.39150654e-06f);
    p = fmaf(p, w, 0.00021858087f);
    p = fmaf(p, w, -0.00125372503f);
    p = fmaf(p, w, -0.00417768164f);
    p = fmaf(p, w, 0.246640727f);
    p = fmaf(p, w, 1.50140941f);
  } else {
    w = sqrtf(w) - 3.f;
    p = -0.000200214257f;
    p = fmaf(p, w, 0.000100950558f);
    p = fmaf(p, w, 0.00134934322f);
    p = fmaf(p, w, -0.00367342844f);
    p = fmaf(p, w, 0.00573950773f);
    p = fmaf(p, w, -0.0076224613f);
    p = fmaf(p, w, 0.00943887047f);
    p = fmaf(p, w, 1.00167406f);
    p = fmaf(p, w, 2.83297682f);
  }
  return fabsf(x) == 1.f ? copysignf(INFINITY, x) : p * x;
}

// jax.random.normal(key, shape)[i] in float32.
__device__ __forceinline__ float random_normal(Key k, uint64_t i) {
  const float lo = -0.99999994f;
  const float u = fmaxf(lo, bits_to_uniform(random_bits(k, i)) * 2.f + lo);
  return 1.41421356237309504880f * erfinv_f32(u);
}

__device__ __forceinline__ float load_leaf(const void* p, int bytes, int64_t i) {
  return bytes == 2 ? __half2float(static_cast<const __half*>(p)[i])
                    : static_cast<const float*>(p)[i];
}

__device__ __forceinline__ int leaf_of_node(int node) {
  return node ? node >> __popc(~node & (node - 1)) >> 1 : 0;
}

// The matrices of a chain.
struct Mats {
  const float* eci;
  const float* lp;
  const float* su;
  int K, su_size, scaled;
  bool mv;
  float used;

  __device__ __forceinline__ float e(int i, int j) const {
    const float v = mv ? eci[i * K + j] : eci[0];
    return scaled ? v * (su[i % su_size] * su[j % su_size]) : v;
  }
  __device__ __forceinline__ float p(int i, int j) const {
    return (mv ? lp[i * K + j] : lp[0]) * used;
  }
};

// bartz's chol_with_gersh of the K x K matrix `m(i, j)`, into W; returns the
// log determinant of the matrix.
template <class M>
__device__ __forceinline__ float chol_gersh(M&& m, float* W, int K,
                                             bool absolute_eps = false) {
  const float eps = 1.1920929e-07f;
  float ref = 0.f;
  for (int i = 0; i < K; ++i) {
    const float d = m(i, i);
    if (isfinite(d) && d > 0.f) ref = fmaxf(ref, d);
  }
  auto scale = [&](int i, float* inv) {
    float d = m(i, i);
    if (!(isfinite(d) && d > 0.f)) d = ref > 0.f ? ref : 1.f;
    const int e = (int(__float_as_uint(d)) >> 23) - 127;
    const int n = (e + 1) >> 1;
    *inv = __uint_as_float(uint32_t(127 - n) << 23);
    return __uint_as_float(uint32_t(n + 127) << 23);
  };
  auto sm = [&](int i, int j) {
    float ii, ij;
    scale(i, &ii);
    scale(j, &ij);
    return m(i, j) * ii * ij;
  };
  float rho = 0.f;
  for (int i = 0; i < K; ++i) {
    float s = 0.f;
    for (int j = 0; j < K; ++j) s += fabsf(sm(i, j));
    rho = fmaxf(rho, s);
  }
  float u = float(K) * rho * eps;
  if (absolute_eps) u += eps;
  for (int attempt = 0; attempt < 2; ++attempt) {
    const float shift = attempt ? u : 0.f;
    bool ok = true;
    for (int j = 0; j < K; ++j) {
      float d = sm(j, j) + shift;
      for (int q = 0; q < j; ++q) d -= W[j * K + q] * W[j * K + q];
      ok = ok && d >= u;
      const float r = sqrtf(d);
      W[j * K + j] = r;
      for (int i = j + 1; i < K; ++i) {
        float s = sm(i, j);
        for (int q = 0; q < j; ++q) s -= W[i * K + q] * W[j * K + q];
        W[i * K + j] = s / r;
      }
      for (int i = 0; i < j; ++i) W[i * K + j] = 0.f;
    }
    if (ok) break;
  }
  float logdet = 0.f;
  for (int i = 0; i < K; ++i) {
    float inv;
    const float s = scale(i, &inv);
    for (int j = 0; j <= i; ++j) W[i * K + j] *= s;
    logdet += logf(W[i * K + i]);
  }
  return 2.f * logdet;
}

// y <- L^-1 y and y <- L^-T y with a stride on y.
__device__ __forceinline__ void solve_lower_s(const float* Lm, float* y, int K, int st) {
  for (int i = 0; i < K; ++i) {
    float s = y[i * st];
    for (int j = 0; j < i; ++j) s -= Lm[i * K + j] * y[j * st];
    y[i * st] = s / Lm[i * K + i];
  }
}
__device__ __forceinline__ void solve_lower_t_s(const float* Lm, float* y, int K, int st) {
  for (int i = K - 1; i >= 0; --i) {
    float s = y[i * st];
    for (int j = i + 1; j < K; ++j) s -= Lm[j * K + i] * y[j * st];
    y[i * st] = s / Lm[i * K + i];
  }
}

// ---- scan order

__global__ void order_init_kernel(uint32_t* order, int rows, int trees) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < int64_t(rows) * trees) order[i] = uint32_t(i % trees);
}

// A stable sort of `src` into `dst` along the trees: by the random bits of
// round `round` of jax's shuffle (round >= 0), or with the trees in use first.
__global__ void order_sort_kernel(const uint32_t* src, uint32_t* dst,
                                  const uint32_t* key, const int32_t* used,
                                  int rows, int trees, int round) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(rows) * trees) return;
  const int row = int(flat / trees), i = int(flat % trees);
  src += int64_t(row) * trees;
  int rank = 0;
  if (round >= 0) {
    // the key of the order is the second one of the split of the key of
    // the acceptance, itself the second one of the split of the step key
    Key k = split_key(split_key({key[2 * row], key[2 * row + 1]}, 1), 1);
    for (int r = 0; r < round; ++r) k = split_key(k, 0);
    k = split_key(k, 1);
    const uint32_t mine = random_bits(k, i);
    for (int j = 0; j < trees; ++j) {
      const uint32_t other = random_bits(k, j);
      rank += other < mine || (other == mine && j < i);
    }
  } else {
    const uint32_t u = uint32_t(used[row]);
    const bool mine = src[i] >= u;
    for (int j = 0; j < trees; ++j) {
      const bool other = src[j] >= u;
      rank += other < mine || (other == mine && j < i);
    }
  }
  dst[int64_t(row) * trees + rank] = src[i];
}

__global__ void order_pos_kernel(const uint32_t* order, uint32_t* pos, int rows,
                                 int trees) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < int64_t(rows) * trees) pos[(i / trees) * trees + order[i]] = uint32_t(i % trees);
}

// ---- terms

struct TermsView {
  int row, tree, K, KK, L, TT, LT, WS;
  int oGather, oLrt, oOff, oPar, US;  // layout of the terms of a tree, units
  int64_t flat, sflat;  // row * trees + (tree, scan position)
  Mats m;

  __device__ __forceinline__ TermsView(const TermsArgs& a, int64_t flat_)
      : flat(flat_) {
    row = int(flat / a.trees), tree = int(flat % a.trees);
    K = a.k, KK = K * K, L = a.leaves;
    if (a.scalar) {
      // the layout of bartz_sweep
      TT = 16, oLrt = 5, oGather = 8, oOff = 12, oPar = 14, US = 8;
    } else {
      TT = kGHeader + 4 * KK + 3 * K;
      oGather = kGGatherL, oLrt = kGHeader, oOff = oLrt + 3 * KK;
      oPar = oOff + 2 * K, US = 3 * K + KK;
    }
    LT = KK + 3 * K;
    WS = KK + 1;
    sflat = int64_t(row) * a.trees + a.scratch[flat];
    m.eci = a.eci + int64_t(row) * (a.mv ? KK : 1);
    m.lp = a.lp + int64_t(row) * (a.mv ? KK : 1);
    m.su = a.sdev_unit + int64_t(row) * a.su_size;
    m.K = K;
    m.su_size = a.su_size;
    m.scaled = a.has_w;
    m.mv = a.mv;
    const int used = a.used[row];
    m.used = float(used > 1 ? used : 1);
  }
};

// Per tree: the caches of counts and precisions with the proposed move
// applied, and the scalar terms of the move.
__global__ void terms_tree_kernel(TermsArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trees) return;
  const TermsView v(a, flat);
  const int L = v.L, K = v.K, KK = v.KK;
  const int32_t* im = a.imoves + flat * 13;
  const float* fm = a.fmoves + flat * 2;
  const bool active = v.tree < a.used[v.row];
  const bool tp = a.to_prune[flat] && active;
  const bool grow = im[1] && active;
  const int mn = a.move_node[flat];
  const int pr = mn < L ? (mn > 0 ? mn : 0) : L - 1;
  const int pl0 = leaf_of_node(mn);
  const int pl = pl0 < L ? pl0 : L - 1;
  const int left = im[6], right = im[7];
  const bool lin = left < L, rin = right < L;

  uint32_t cnt[3] = {0, 0, 0};
  if (a.has_count) {
    uint32_t* c = a.count + flat * L;
    if (tp) {
      const uint32_t total = c[pl] + c[pr];
      c[pl] = total;
      c[pr] = 0;
    }
    const uint32_t c0 = lin ? c[left] : 0, c1 = rin ? c[right] : 0;
    cnt[2] = grow ? c0 : c0 + c1;
    cnt[1] = grow ? a.right_count[flat] : c1;
    cnt[0] = cnt[2] - cnt[1];
    if (lin) c[left] = cnt[0];
    if (rin) c[right] = cnt[1];
  }
  if (a.has_w) {
    const bool left_fewer = cnt[0] <= cnt[1];
    for (int comp = 0; comp < a.comps; ++comp) {
      float* c = a.prec + (flat * a.comps + comp) * L;
      if (tp) {
        const float total = c[pl] + c[pr];
        c[pl] = total;
        c[pr] = 0.f;
      }
      const float c0 = lin ? c[left] : 0.f, c1 = rin ? c[right] : 0.f;
      const float cached_total = grow ? c0 : c0 + c1;
      const float p0 = a.psum[(flat * 2) * a.comps + comp];
      const float p1 = a.psum[(flat * 2 + 1) * a.comps + comp];
      float l, r, total;
      if (a.has_count && a.one_bin) {
        const float fresh = left_fewer ? p0 : p1;
        const float derived = cached_total - fresh;
        l = left_fewer ? fresh : derived;
        r = left_fewer ? derived : fresh;
        total = cached_total;
      } else {
        l = p0, r = p1;
        total = grow ? p0 + p1 : cached_total;
      }
      if (!grow) l = c0, r = c1;
      if (lin) c[left] = l;
      if (rin) c[right] = r;
      a.mprec[flat * a.comps + comp] = total;
    }
  }

  // affluence of the nodes of the move, and veto on the datapoints
  int32_t* aux = a.aux + flat * kAux;
  bool aff[3];
  for (int i = 0; i < 3; ++i) {
    aff[i] = im[3 + i] < L && im[10 + i];
    if (a.has_mdn) aff[i] = aff[i] && int64_t(cnt[i]) >= a.mdn[v.row];
    aux[1 + i] = aff[i];
    aux[4 + i] = int32_t(cnt[i]);
  }
  bool allowed = im[0];
  if (a.has_mpl)
    allowed = allowed && int64_t(cnt[0]) >= a.mpl[v.row] && int64_t(cnt[1]) >= a.mpl[v.row];
  aux[0] = allowed;
  aux[7] = 0;

  // bartz's complete_ratio
  const bool grow_again = im[2] >= 2 || aff[0] || aff[1];
  const float grow_p_prune = grow_again ? 0.5f : 1.f;
  const float prune_p_prune = im[2] ? 0.5f : 1.f;
  const float p_prune = im[1] ? grow_p_prune : prune_p_prune;
  float pnt[3];
  for (int i = 0; i < 3; ++i)
    pnt[i] = im[3 + i] < 2 * L ? a.p_nonterminal[int64_t(v.row) * a.pn_size + im[3 + i]] : 0.5f;
  const float prior_ratio = pnt[2] / (1.f - pnt[2]) *
                            ((1.f - pnt[0] * float(im[10])) * (1.f - pnt[1] * float(im[11])));

  float* tt = a.tree_terms + v.sflat * v.TT;
  tt[kGLogTransPrior] = logf(fm[0] * prior_ratio * p_prune);
  tt[kGLogU] = fm[1];
  tt[kGGrow] = float(im[1]);
  tt[kGAllowed] = float(allowed);
  float* ga = tt + v.oGather;
  ga[0] = float(lin ? left : L - 1);
  ga[1] = float(rin ? right : L - 1);
  ga[2] = float(lin ? left : -1);
  ga[3] = float(rin ? right : -1);
  if (!a.scalar)
    for (int i = kGSetR + 1; i < kGHeader; ++i) tt[i] = 0.f;

  if (v.tree == 0) {
    float* un = a.units + int64_t(v.row) * v.US;
    for (int i = 0; i < v.US; ++i) un[i] = 0.f;
    for (int c = 0; c < K; ++c) {
      const float lu = a.leaf_unit[int64_t(v.row) * a.lu_size + c % a.lu_size];
      un[c] = a.resid_unit[int64_t(v.row) * a.ru_size + c % a.ru_size];
      un[K + c] = lu;
      un[2 * K + c] = a.has_quant
          ? (a.resid_eff_scale[int64_t(v.row) * a.res_size + c % a.res_size] / lu) *
                ldexpf(1.f, a.quant[v.row] - a.nmant)
          : 0.f;
    }
    if (!a.scalar)
      for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) un[3 * K + i * K + j] = a.het ? v.m.e(i, j) : 0.f;
  }
}

// Per leaf, plus the parent of the move as a leaf (slot L) and the prior
// alone (slot L + 1): the terms of the posterior of its value.
__global__ void terms_leaf_kernel(TermsArgs a) {
  const int64_t item = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int slots = a.leaves + 2;
  if (item >= int64_t(a.rows) * a.trees * slots) return;
  const int64_t flat = item / slots;
  const int b = int(item % slots);
  const TermsView v(a, flat);
  const int L = v.L, K = v.K, KK = v.KK;
  const Mats& m = v.m;
  if (b == L + 1 && !a.mv) return;
  float* W = a.work + (flat * slots + b) * v.WS;
  const int32_t* im = a.imoves + flat * 13;

  float* tt = a.tree_terms + v.sflat * v.TT;
  float* lt = a.leaf_terms + (v.sflat * L + (b < L ? b : 0)) * v.LT;
  float* mat = b < L ? lt + K : tt + v.oPar;
  float* cen = mat + KK;

  // precision of the likelihood in the leaf
  auto prec = [&](int comp) {
    if (a.has_w)
      return b < L ? a.prec[(flat * a.comps + comp) * L + b] : a.mprec[flat * a.comps + comp];
    else
      return float(b < L ? a.count[flat * L + b] : uint32_t(a.aux[flat * kAux + 6]));
  };
  auto P = [&](int i, int j) {
    if (b == L + 1) return m.p(i, j);
    return m.p(i, j) + (a.het ? m.e(i, j) * prec(i * K + j) : prec(0) * m.e(i, j));
  };
  const Key key = split_key(split_key({a.key[2 * v.row], a.key[2 * v.row + 1]}, 1), 0);
  auto z = [&](int c) {
    return random_normal(key, uint64_t(int64_t(v.tree) * K + c) * (L + 1) + b);
  };

  if (!a.mv) {
    const float e = m.e(0, 0);
    const float var_post = 1.f / (prec(0) * e + m.p(0, 0));
    mat[0] = var_post * e;
    cen[0] = z(0) * sqrtf(var_post);
  } else {
    W[KK] = chol_gersh(P, W, K);
    if (b == L + 1) return;
    if (a.het) {
      for (int i = 0; i < KK; ++i) mat[i] = W[i];
    } else {
      for (int d = 0; d < K; ++d) {
        for (int c = 0; c < K; ++c) mat[c * K + d] = m.e(c, d);
        solve_lower_s(W, mat + d, K, K);
        solve_lower_t_s(W, mat + d, K, K);
      }
    }
    for (int c = 0; c < K; ++c) cen[c] = z(c);
    solve_lower_t_s(W, cen, K, 1);
  }
  if (b >= L) return;

  // value of the leaf, with the one of a leaf to grow copied to its right child
  float* prev = cen + K;
  const int left = im[6] < L ? im[6] : L - 1;
  const int src = im[1] && b == im[7] ? left : b;
  for (int c = 0; c < K; ++c)
    prev[c] = a.leaf_unit[int64_t(v.row) * a.lu_size + c % a.lu_size] *
              load_leaf(a.leaf_tree, a.leaf_bytes, (flat * K + c) * L + src);
  for (int c = 0; c < K; ++c) {
    float off;
    if (a.het) {
      off = 0.f;
      for (int d = 0; d < K; ++d) off += m.e(c, d) * prec(c * K + d) * prev[d];
    } else {
      off = prec(0) * prev[c];
    }
    lt[c] = off;
  }
}

// Per tree: the terms of the likelihood ratio of the move.
__global__ void terms_like_kernel(TermsArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trees) return;
  const TermsView v(a, flat);
  const int L = v.L, K = v.K, KK = v.KK;
  const Mats& m = v.m;
  const int32_t* im = a.imoves + flat * 13;
  float* tt = a.tree_terms + v.sflat * v.TT;
  float* lrt = tt + v.oLrt;
  float* off = tt + v.oOff;
  const float* par = tt + v.oPar;
  const float* lt = a.leaf_terms + v.sflat * L * v.LT;
  const float* work = a.work + flat * (L + 2) * v.WS;
  // the slots of the left and right children and of the parent
  const int slot[3] = {im[6] < L ? im[6] : L, im[7] < L ? im[7] : L, L};
  float logdet = 0.f, uv[3];
  for (int s = 0; s < 3; ++s) {
    const int b = slot[s];
    const float* mat = b < L ? lt + b * v.LT + K : par;
    float* out = lrt + s * KK;
    if (!a.mv) {
      uv[s] = out[0] = m.e(0, 0) * mat[0];
    } else if (a.het) {
      for (int i = 0; i < KK; ++i) out[i] = work[b * v.WS + i];
    } else {
      for (int c = 0; c < K; ++c)
        for (int d = 0; d < K; ++d) {
          float x = 0.f;
          for (int e = 0; e < K; ++e) x += mat[e * K + c] * m.e(e, d);
          out[c * K + d] = x;
        }
    }
    if (a.mv) logdet += (s == 2 ? 1.f : -1.f) * work[b * v.WS + KK];
  }
  if (a.mv) {
    tt[kGLogSqrt] = (work[(L + 1) * v.WS + KK] + logdet) / 2.f;
  } else {
    const float e = m.e(0, 0);
    const float prior_lrt = e * ((1.f / m.p(0, 0)) * e);
    tt[kGLogSqrt] = logf(uv[0] * uv[1] / (prior_lrt * uv[2])) / 2.f;
  }
  for (int s = 0; s < 2; ++s) {
    const int b = int(tt[v.oGather + s]);
    for (int c = 0; c < K; ++c) off[s * K + c] = lt[b * v.LT + c];
  }
}

// ---- after the loop over the trees

// Per tree: bartz's accept_moves_final_stage, and the leaves back in storage
// order.
__global__ void finish_kernel(FinishArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trees) return;
  const int row = int(flat / a.trees);
  const int L = a.leaves, K = a.k;
  const int64_t sflat = int64_t(row) * a.trees + a.pos[flat];
  const bool visited = int(a.pos[flat]) < a.used[row];
  const int32_t* im = a.imoves + flat * 13;
  const int32_t* aux = a.aux + flat * kAux;
  const float* fl = a.flags + sflat * 8;
  const float* tt = a.tree_terms + sflat * a.tt;
  const bool acc = visited && fl[0] != 0.f, to_prune = visited && fl[1] != 0.f;
  const bool grow = im[1];
  const int node = im[5];

  a.to_prune[flat] = to_prune;
  a.move_node[flat] = node;
  a.tree_life[flat] = acc && !grow && node == 1 ? 0 : a.tree_life_in[flat] + 1;
  a.log_lik[flat] = visited ? fl[2] : 0.f;
  a.log_trans_prior[flat] = tt[kGLogTransPrior];
  if (grow || to_prune) {
    if (node < L)
      store_uint(a.split_tree, a.split_bytes, flat * L + node, to_prune ? 0 : im[9]);
    for (int i = 0; i < 3; ++i)
      if (im[3 + i] < L)
        a.affluence[flat * L + im[3 + i]] = aux[1 + i] && (to_prune != (i < 2));
  }
  for (int c = 0; c < K; ++c)
    for (int b = 0; b < L; ++b) {
      const int64_t dst = (flat * K + c) * L + b;
      if (!visited) {
        if (a.leaf_bytes == 2)
          static_cast<__half*>(a.leaf_tree)[dst] = static_cast<const __half*>(a.leaf_in)[dst];
        else
          static_cast<float*>(a.leaf_tree)[dst] = static_cast<const float*>(a.leaf_in)[dst];
      } else {
        const float x = a.leaf_out[(sflat * K + c) * L + b];
        if (a.leaf_bytes == 2) static_cast<__half*>(a.leaf_tree)[dst] = __float2half(x);
        else static_cast<float*>(a.leaf_tree)[dst] = x;
      }
    }
}

// Per chain: the counts of proposed and accepted moves.
__global__ void finish_count_kernel(FinishArgs a) {
  const int row = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= a.rows) return;
  int n[4] = {0, 0, 0, 0};
  for (int t = 0; t < a.trees; ++t) {
    const int64_t flat = int64_t(row) * a.trees + t;
    const int64_t sflat = int64_t(row) * a.trees + a.pos[flat];
    const bool visited = int(a.pos[flat]) < a.used[row];
    const bool grow = a.imoves[flat * 13 + 1];
    const bool acc = visited && a.flags[sflat * 8] != 0.f;
    n[0] += grow;
    n[1] += a.aux[flat * kAux] && !grow;
    n[2] += acc && grow;
    n[3] += acc && !grow;
  }
  for (int i = 0; i < 4; ++i) a.counts[row * 4 + i] = n[i];
}

}  // namespace bartz
