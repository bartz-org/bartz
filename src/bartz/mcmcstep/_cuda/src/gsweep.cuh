/* bartz/src/bartz/mcmcstep/_cuda/src/gsweep.cuh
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

// General sweep: bartz's loop over trees as one persistent kernel, which
// supports multivariate responses, error scales and missing values (weights on
// the datapoints), a variable number of trees in use, half precision
// residuals.
//
// The datapoints are split in blocks of threads, each of which reduces its
// residuals into a histogram in shared memory. The blocks merge their
// histograms in global memory, wait for each other by spinning on a counter,
// then each accepts the move and samples the leaves on its own. The next pass
// over the data updates the residuals while reducing them by the leaves of the
// next tree. All the blocks have to be resident at once.
//
// A response has K components; the per-leaf reduction then has K sums, kept
// in K slots of the same lane-private shared-memory histogram. With weights
// per pair of components (wmode 2), a datapoint contributes its score
//   s_a = sum_b error_prec[a, b] w[a, b, i] resid_unit[b] resid[b, i],
// so that the reduction is over K values instead of K^2. The per-tree math is
// matrix-valued: the terms of the three nodes of the move and of each leaf
// are either full matrices to multiply by (homoskedastic) or the Cholesky
// factors of the posterior precisions to solve with (`het`).
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels.h"

namespace bartz {

using GSweepArgs = ::BartzGSweepArgs;

constexpr int kGHeader = 16;  // scalars at the head of the terms of a tree
enum GTreeTerm : int {
  kGLogSqrt, kGLogTransPrior, kGLogU, kGGrow, kGAllowed, kGGatherL, kGGatherR,
  kGSetL, kGSetR
};
constexpr int kGCache = 4;  // components up to which runs of leaves are combined

__device__ __forceinline__ float ld(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float ld(const __half* p, int64_t i) {
  return __half2float(p[i]);
}
// Store and return the value as stored.
__device__ __forceinline__ float st(float* p, int64_t i, float v) {
  p[i] = v;
  return v;
}
__device__ __forceinline__ float st(__half* p, int64_t i, float v) {
  const __half h = __float2half(v);
  p[i] = h;
  return __half2float(h);
}
__device__ __forceinline__ float rnd(const float*, float v) { return v; }
__device__ __forceinline__ float rnd(const __half*, float v) {
  return __half2float(__float2half(v));
}

// The 8 values p[0], ..., p[7], with vector loads if p is aligned.
__device__ __forceinline__ void ld8(const float* p, float* v) {
  if ((reinterpret_cast<uintptr_t>(p) & 15) == 0) {
    const float4 lo = *reinterpret_cast<const float4*>(p);
    const float4 hi = *reinterpret_cast<const float4*>(p + 4);
    v[0] = lo.x, v[1] = lo.y, v[2] = lo.z, v[3] = lo.w;
    v[4] = hi.x, v[5] = hi.y, v[6] = hi.z, v[7] = hi.w;
  } else {
    for (int k = 0; k < 8; ++k) v[k] = p[k];
  }
}
__device__ __forceinline__ void ld8(const __half* p, float* v) {
  if ((reinterpret_cast<uintptr_t>(p) & 7) == 0) {
    const uint64_t* q = reinterpret_cast<const uint64_t*>(p);
    const uint64_t lo = q[0], hi = q[1];
    for (int k = 0; k < 4; ++k) {
      v[k] = __half2float(__ushort_as_half((unsigned short)(lo >> (16 * k))));
      v[4 + k] = __half2float(__ushort_as_half((unsigned short)(hi >> (16 * k))));
    }
  } else {
    for (int k = 0; k < 8; ++k) v[k] = __half2float(p[k]);
  }
}
// Store 8 values, which become the values as stored.
__device__ __forceinline__ void st8(float* p, float* v) {
  if ((reinterpret_cast<uintptr_t>(p) & 15) == 0) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
  } else {
    for (int k = 0; k < 8; ++k) p[k] = v[k];
  }
}
__device__ __forceinline__ void st8(__half* p, float* v) {
  __half h[8];
  for (int k = 0; k < 8; ++k) {
    h[k] = __float2half(v[k]);
    v[k] = __half2float(h[k]);
  }
  if ((reinterpret_cast<uintptr_t>(p) & 7) == 0) {
    uint64_t lo = 0, hi = 0;
    for (int k = 0; k < 4; ++k) {
      lo |= uint64_t(__half_as_ushort(h[k])) << (16 * k);
      hi |= uint64_t(__half_as_ushort(h[4 + k])) << (16 * k);
    }
    uint64_t* q = reinterpret_cast<uint64_t*>(p);
    q[0] = lo, q[1] = hi;
  } else {
    for (int k = 0; k < 8; ++k) p[k] = h[k];
  }
}
// Eight consecutive one-byte values, from the aligned words they span.
__device__ __forceinline__ uint64_t load_leaves8(const uint8_t* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const unsigned shift = unsigned(addr & 7) * 8;
  const uint64_t* w = reinterpret_cast<const uint64_t*>(addr - (addr & 7));
  uint64_t x = w[0];
  if (shift) x = (x >> shift) | (w[1] << (64 - shift));
  return x;
}

__device__ __forceinline__ void ldi8(const uint8_t* p, unsigned* b) {
  const uint64_t x = load_leaves8(p);
  for (int k = 0; k < 8; ++k) b[k] = unsigned(x >> (8 * k)) & 0xffu;
}
template <class IdxT>
__device__ __forceinline__ void ldi8(const IdxT* p, unsigned* b) {
  for (int k = 0; k < 8; ++k) b[k] = unsigned(p[k]);
}

// y <- L^-1 y, L lower triangular [K, K].
__device__ __forceinline__ void solve_lower(const float* Lm, float* y, int K) {
  for (int i = 0; i < K; ++i) {
    float s = y[i];
    for (int j = 0; j < i; ++j) s -= Lm[i * K + j] * y[j];
    y[i] = s / Lm[i * K + i];
  }
}
// y <- L^-T y.
__device__ __forceinline__ void solve_lower_t(const float* Lm, float* y, int K) {
  for (int i = K - 1; i >= 0; --i) {
    float s = y[i];
    for (int j = i + 1; j < K; ++j) s -= Lm[j * K + i] * y[j];
    y[i] = s / Lm[i * K + i];
  }
}

// One pass over the items `head` > i >= 0 and i0 + 8 j T + (0, ..., 7) < end
// of a thread, with vector loads: residuals update with the leaves of
// `prev`, then f(leaf in `cur`, weighted updated residuals). K and the
// weights mode WM are static.
template <int K, int WM, bool HasPrev, bool HasCur, class IdxT, class RT,
          class WT, class F>
__device__ __forceinline__ void gpass_wide(
    const RT* rin, RT* resid, const IdxT* prev, const IdxT* cur, const WT* w,
    const float* sdelta, const float* eci, const float* ru, int64_t n,
    int64_t head, int64_t i0, int64_t end, int T, F&& f) {
  auto item = [&](int64_t j) {
    float x[K];
    unsigned pb = 0;
    if (HasPrev) pb = unsigned(prev[j]);
    for (int c = 0; c < K; ++c) {
      x[c] = ld(rin, int64_t(c) * n + j);
      if (HasPrev) x[c] += sdelta[pb * K + c];
      x[c] = st(resid, int64_t(c) * n + j, x[c]);
    }
    if (!HasCur) return;
    float v[K];
    if (WM == 2) {
      for (int c = 0; c < K; ++c) {
        v[c] = 0.0f;
        for (int d = 0; d < K; ++d)
          v[c] += eci[c * K + d] * ld(w, int64_t(c * K + d) * n + j) * ru[d] * x[d];
      }
    } else {
      const float wj = WM == 1 ? ld(w, j) : 1.0f;
      for (int c = 0; c < K; ++c) v[c] = WM == 1 ? x[c] * wj : x[c];
    }
    f(unsigned(cur[j]), v);
  };
  for (int64_t j = 0; j < head; ++j) item(j);
  for (int64_t i = i0; i < end; i += int64_t(8) * T) {
    if (i + 8 > end) {
      for (int64_t j = i; j < end; ++j) item(j);
      break;
    }
    float x[K][8], wv[8];
    unsigned b[8], pb[8];
    for (int c = 0; c < K; ++c) ld8(rin + int64_t(c) * n + i, x[c]);
    if (HasCur) ldi8(cur + i, b);
    if (HasPrev) ldi8(prev + i, pb);
    if (HasCur && WM == 1) ld8(w + i, wv);
    if (HasPrev)
      for (int k = 0; k < 8; ++k)
        for (int c = 0; c < K; ++c) x[c][k] += sdelta[pb[k] * K + c];
    for (int c = 0; c < K; ++c) st8(resid + int64_t(c) * n + i, x[c]);
    if (!HasCur) continue;
    if (WM == 2) {
      float s[K][8];
      for (int c = 0; c < K; ++c) {
        for (int k = 0; k < 8; ++k) s[c][k] = 0.0f;
        for (int d = 0; d < K; ++d) {
          float wm[8];
          ld8(w + int64_t(c * K + d) * n + i, wm);
          const float e = eci[c * K + d] * ru[d];
          for (int k = 0; k < 8; ++k) s[c][k] += e * wm[k] * x[d][k];
        }
      }
      for (int k = 0; k < 8; ++k) {
        float v[K];
        for (int c = 0; c < K; ++c) v[c] = s[c][k];
        f(b[k], v);
      }
    } else {
      for (int k = 0; k < 8; ++k) {
        float v[K];
        for (int c = 0; c < K; ++c) v[c] = WM == 1 ? x[c][k] * wv[k] : x[c][k];
        f(b[k], v);
      }
    }
  }
}

// KC is the number of components if up to kGCache, else 0; WM the weights
// mode, or -1 if not static.
template <class IdxT, class RT, class WT, int KC, int WM>
__global__ void gsweep_kernel(GSweepArgs a) {
  extern __shared__ __align__(8) unsigned char smem_raw[];

  const int cshift = a.col_shift, C = 1 << cshift;
  const int T = blockDim.x, tid = threadIdx.x;
  const int lane = tid % 32, col = lane & (C - 1), warp = tid / 32, warps = T / 32;
  const int L = a.leaves, K = KC ? KC : a.k, LK = L * K, KK = K * K;
  const int NU = 3 * K + KK;            // units of a row
  const int TT = kGHeader + 4 * KK + 3 * K;  // terms of a tree
  const int LT = KK + 3 * K;            // terms of a leaf
  const int row = blockIdx.x / a.blocks_per_row;
  const int chunk = blockIdx.x % a.blocks_per_row;
  const bool writer = chunk == 0;
  const bool shared = a.blocks_per_row > 1;
  const bool het = a.het;
  const bool cached = KC > 0;
  const int64_t n = a.n;

  float* hist = reinterpret_cast<float*>(smem_raw);  // [LK, C]
  float* sdelta = hist + (LK << cshift);             // [L, K]
  float* ssum = sdelta + LK;                         // [L, K]
  float* su = ssum + LK;                             // [NU]
  float* sn = su + NU;                               // [4, K]: left, right, parent, scratch
  float* sh = sn + 4 * K;                            // [4]
  const float *ru = su, *lu = su + K, *qu = su + 2 * K, *eci = su + 3 * K;

  const int64_t rt = int64_t(row) * a.trees;
  const RT* rin0 = static_cast<const RT*>(a.resid_in) + int64_t(row) * K * n;
  RT* resid = static_cast<RT*>(a.resid) + int64_t(row) * K * n;
  const IdxT* idx = static_cast<const IdxT*>(a.idx) + rt * n;
  const WT* w = static_cast<const WT*>(a.w) +
                int64_t(row / (a.rows / a.w_rows)) * (a.wmode == 2 ? KK : 1) * n;
  const int wmode = WM >= 0 ? WM : a.wmode;

  const int64_t begin = min(int64_t(chunk) * a.items_per_block, n);
  const int64_t end = min(begin + a.items_per_block, n);

  for (int b = tid; b < (LK << cshift); b += T) hist[b] = 0.0f;
  for (int b = tid; b < NU; b += T) su[b] = a.units[int64_t(row) * NU + b];
  __syncthreads();

  const int used = max(0, min(a.used[row], a.trees));

  // One pass over the items of this thread: residuals update with the leaves
  // of `prev`, then reduction of the updated residuals by leaf of `cur`.
  auto pass_scalar = [&](const RT* rin, const IdxT* prev, const IdxT* cur) {
    constexpr int U = 4;
    unsigned cb = 0;
    float cv[kGCache];
    for (int c = 0; c < kGCache; ++c) cv[c] = 0.0f;
    auto flush = [&]() {
      for (int c = 0; c < K && c < kGCache; ++c) {
        if (cv[c] != 0.0f && cb < unsigned(L))
          atomicAdd(&hist[((cb * K + c) << cshift) + col], cv[c]);
        cv[c] = 0.0f;
      }
    };
    auto add = [&](unsigned b, int c, float s) {
      if (cached) cv[c] += s;
      else if (b < unsigned(L)) atomicAdd(&hist[((b * K + c) << cshift) + col], s);
    };
    for (int64_t i = begin + tid; i < end; i += int64_t(U) * T) {
      unsigned b[U], pb[U];
      float x0[U], wv[U];
      int64_t j[U];
      bool ok[U];
      for (int u = 0; u < U; ++u) {
        const int64_t ju = i + int64_t(u) * T;
        ok[u] = ju < end;
        j[u] = ok[u] ? ju : i;
      }
      for (int u = 0; u < U; ++u) {
        x0[u] = ld(rin, j[u]);
        b[u] = cur ? unsigned(cur[j[u]]) : 0u;
        pb[u] = prev ? unsigned(prev[j[u]]) : 0u;
        wv[u] = wmode == 1 ? ld(w, j[u]) : 1.0f;
      }
      for (int u = 0; u < U; ++u) {
        if (!ok[u]) continue;
        if (cur && cached && b[u] != cb) {
          flush();
          cb = b[u];
        }
        float v[kGCache];
        for (int c = 0; c < K; ++c) {
          float x = c ? ld(rin, int64_t(c) * n + j[u]) : x0[u];
          if (prev) x += sdelta[pb[u] * K + c];
          x = st(resid, int64_t(c) * n + j[u], x);
          if (cached) v[c] = x;
          if (cur && wmode < 2) add(b[u], c, x * wv[u]);
        }
        if (cur && wmode == 2) {
          for (int c = 0; c < K; ++c) {
            float s = 0.0f;
            for (int d = 0; d < K; ++d) {
              const float x = cached ? v[d] : ld(resid, int64_t(d) * n + j[u]);
              s += eci[c * K + d] * ld(w, int64_t(c * K + d) * n + j[u]) * ru[d] * x;
            }
            add(b[u], c, s);
          }
        }
      }
    }
    if (cur && cached) flush();
  };

  // The same with vector loads, for few components; the chunks are shifted
  // to where `resid` is aligned.
  constexpr int KA = KC ? KC : 1;
  const int sft = int(((16 - (reinterpret_cast<uintptr_t>(resid) & 15)) & 15) / sizeof(RT));
  const int64_t wend = min(end + sft, n);
  const int64_t wbegin = chunk == 0 ? min(int64_t(sft), n) : min(begin + sft, n);
  const int64_t whead = chunk == 0 && tid == 0 ? wbegin : 0;
  unsigned cb = 0;
  float cv[KA];
  for (int c = 0; c < KA; ++c) cv[c] = 0.0f;
  auto flush = [&]() {
    for (int c = 0; c < KA; ++c) {
      if (cv[c] != 0.0f && cb < unsigned(L))
        atomicAdd(&hist[((cb * KA + c) << cshift) + col], cv[c]);
      cv[c] = 0.0f;
    }
  };
  auto acc = [&](unsigned b, const float* v) {
    if (b != cb) {
      flush();
      cb = b;
    }
    for (int c = 0; c < KA; ++c) cv[c] += v[c];
  };
  auto pass = [&](const RT* rin, const IdxT* prev, const IdxT* cur) {
    if (!KC) {
      pass_scalar(rin, prev, cur);
      return;
    }
    const int64_t i0 = wbegin + int64_t(8) * tid;
    if (prev && cur)
      gpass_wide<KA, WM, true, true>(rin, resid, prev, cur, w, sdelta, eci, ru,
                                     n, whead, i0, wend, T, acc);
    else if (cur)
      gpass_wide<KA, WM, false, true>(rin, resid, prev, cur, w, sdelta, eci,
                                      ru, n, whead, i0, wend, T, acc);
    else if (prev)
      gpass_wide<KA, WM, true, false>(rin, resid, prev, cur, w, sdelta, eci,
                                      ru, n, whead, i0, wend, T, acc);
    else
      gpass_wide<KA, WM, false, false>(rin, resid, prev, cur, w, sdelta, eci,
                                       ru, n, whead, i0, wend, T, acc);
    if (cur) flush();
  };

  const IdxT* prev = nullptr;
  for (int t = 0; t < used; ++t) {
    const int64_t bt = rt + t;
    const IdxT* cur = idx + int64_t(a.tree_index[bt]) * n;
    float* gsum = a.sums + bt * LK;

    pass(t == 0 ? rin0 : resid, prev, cur);
    __syncthreads();
    // each warp sums the columns of its slots, clearing them for the next tree
    for (int b = warp; b < LK; b += warps) {
      float h = 0.0f;
      if (lane < C) {
        h = hist[(b << cshift) + lane];
        hist[(b << cshift) + lane] = 0.0f;
      }
      for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
      if (lane == 0) ssum[b] = h;
    }
    __syncthreads();
    if (shared) {
      for (int b = tid; b < LK; b += T)
        if (ssum[b] != 0.0f) atomicAdd(&gsum[b], ssum[b]);
      __syncthreads();
      // barrier: every block of the row has merged its histogram
      if (tid == 0) {
        __threadfence();
        const int before = atomicAdd(&a.arrive[bt], 1);
        if (before + 1 < a.blocks_per_row) {
          const volatile int* arrived = &a.arrive[bt];
          while (*arrived < a.blocks_per_row) {}
        }
        __threadfence();
      }
      __syncthreads();
    }

    // ---- per-tree math, evaluated identically by every block
    const float* sums = shared ? gsum : ssum;
    const float* tt = a.tree_terms + bt * TT;
    if (tid == 0) {
      const float* lrt = tt + kGHeader;  // [3, K, K]
      const float* off = lrt + 3 * KK;   // [2, K]
      const float* mft = off + 2 * K;    // [K, K]
      const float* cent = mft + KK;      // [K]
      const int lc = int(tt[kGGatherL]), rc = int(tt[kGGatherR]);
      for (int c = 0; c < K; ++c) {
        const float u = het ? 1.0f : ru[c];
        sn[c] = sums[lc * K + c] * u + off[c];
        sn[K + c] = sums[rc * K + c] * u + off[K + c];
        sn[2 * K + c] = sn[c] + sn[K + c];
      }
      float qf[3];
      float* y = sn + 3 * K;
      for (int m = 0; m < 3; ++m) {
        const float* r = sn + m * K;
        const float* M = lrt + m * KK;
        float q = 0.0f;
        if (het) {
          for (int c = 0; c < K; ++c) y[c] = r[c];
          solve_lower(M, y, K);
          for (int c = 0; c < K; ++c) q += y[c] * y[c];
        } else {
          for (int c = 0; c < K; ++c) {
            float s = 0.0f;
            for (int d = 0; d < K; ++d) s += M[c * K + d] * r[d];
            q += r[c] * s;
          }
        }
        qf[m] = q;
      }
      const float llr = tt[kGLogSqrt] + 0.5f * (qf[0] + qf[1] - qf[2]);
      const bool grow = tt[kGGrow] != 0.0f;
      float log_ratio = tt[kGLogTransPrior] + llr;
      if (!grow) log_ratio = -log_ratio;
      const bool accept = tt[kGAllowed] != 0.0f && tt[kGLogU] <= log_ratio;
      const bool to_prune = accept != grow;
      // value of the parent as a leaf
      const float* r = sn + 2 * K;
      if (het) {
        for (int c = 0; c < K; ++c) y[c] = r[c];
        solve_lower(mft, y, K);
        solve_lower_t(mft, y, K);
        for (int c = 0; c < K; ++c) y[c] += cent[c];
      } else {
        for (int c = 0; c < K; ++c) {
          float s = 0.0f;
          for (int d = 0; d < K; ++d) s += mft[c * K + d] * r[d];
          y[c] = s + cent[c];
        }
      }
      sh[0] = to_prune ? 1.0f : 0.0f;
      if (writer) {
        float* f = a.flags_out + bt * 8;
        f[0] = accept ? 1.0f : 0.0f;
        f[1] = sh[0];
        f[2] = llr;
      }
    }
    __syncthreads();
    {
      const bool to_prune = sh[0] != 0.0f;
      const int l = int(tt[kGSetL]), r = int(tt[kGSetR]);
      const float* parent = sn + 3 * K;
      for (int b = tid; b < L; b += T) {
        const float* lt = a.leaf_terms + (bt * L + b) * LT;
        const float* off = lt;           // [K]
        const float* mf = off + K;       // [K, K]
        const float* cen = mf + KK;      // [K]
        const float* prv = cen + K;      // [K]
        float* s = ssum + b * K;
        float* o = sdelta + b * K;
        for (int c = 0; c < K; ++c)
          s[c] = sums[b * K + c] * (het ? 1.0f : ru[c]) + off[c];
        if (het) {
          solve_lower(mf, s, K);
          solve_lower_t(mf, s, K);
          for (int c = 0; c < K; ++c) o[c] = s[c] + cen[c];
        } else {
          for (int c = 0; c < K; ++c) {
            float m = 0.0f;
            for (int d = 0; d < K; ++d) m += mf[c * K + d] * s[d];
            o[c] = m + cen[c];
          }
        }
        for (int c = 0; c < K; ++c) {
          float v = o[c];
          if (to_prune && (b == l || b == r)) v = parent[c];
          v = v / lu[c];
          if (qu[c] > 0.0f) v = rintf(v / qu[c]) * qu[c];
          if (a.leaf_f16) v = __half2float(__float2half(v));
          if (writer) a.leaf_out[(bt * K + c) * L + b] = v;
          o[c] = rnd(resid, (prv[c] - lu[c] * v) * (1.0f / ru[c]));
        }
      }
    }
    __syncthreads();
    prev = cur;
  }

  // ---- last tree's update, or a plain copy without trees in use
  if (prev || rin0 != resid) pass(prev ? resid : rin0, prev, nullptr);
}

}  // namespace bartz
