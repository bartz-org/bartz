/* bartz/src/bartz/mcmcstep/_cuda/src/sweep.cuh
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

// Sweep: the acceptance of the moves and the sampling of the
// leaves of a BART MCMC step (bartz's loop over trees) as one persistent
// kernel, with a single pass over the data per tree.
//
// For each tree, every block, in one pass over its slab of datapoints,
//   1. (fused mode) applies to the leaf indices the prune pending from the
//      previous step and the proposed grow move, and counts the datapoints in
//      the new right child,
//   2. applies the previous tree's leaf update to the residuals,
//   3. reduces the updated residuals by leaf of the current tree: each thread
//      write-combines runs of equal leaves in a one-entry cache and spills
//      them to a block-private shared-memory histogram, whose columns are
//      private to a warp lane (histocache privatization),
//   4. merges the histogram into the tree's global per-leaf sums,
// then, after a barrier, every block redundantly evaluates the
// Metropolis-Hastings acceptance and the new leaf values from the sums (a few
// dozen flops), so that the next pass can start without a second barrier.
//
// In fused mode the terms of the acceptance and of the leaf posteriors, which
// depend on the counts, are computed in the kernel, so that the leaf indices
// are read once per MCMC step; otherwise they are inputs.
//
// The kernel is bound by memory latency, not arithmetic: a thread keeps many
// independent loads in flight, and the per-tree terms are requested before
// the pass so that they arrive while it runs.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels.h"
#include "box.cuh"
#include "grow.cuh"

namespace bartz {

using SweepArgs = ::BartzSweepArgs;

constexpr int kSweepCols = 32;   // histogram columns, at most one per warp lane
constexpr int kSweepUnroll = 8;  // loads in flight per thread

// terms of a tree, see BartzSweepArgs::tree_terms
enum TreeTerm : int {
  kLogSqrt, kLogTransPrior, kLogU, kGrow, kAllowed, kLkvL, kLkvR, kLkvT,
  kGatherL, kGatherR, kSetL, kSetR, kOffL, kOffR, kMeanFactorT, kCenteredT,
  kTreeTerms
};
// terms of a leaf, see BartzSweepArgs::leaf_terms
enum LeafTerm : int { kOff, kMeanFactor, kCentered, kPrevLeaf, kLeafTerms };
// fused mode, see BartzSweepArgs::tree_terms, leaf_terms and move_terms
enum FusedTreeTerm : int {
  kFRatio, kFLogU, kFZParent, kFCountL, kFCountR, kFPrevL, kFPrevR
};
enum FusedLeafTerm : int { kFCount, kFZ, kFPrevLeaf };
enum MoveTerm : int {
  kMFlags, kMPruneRight, kMPruneLeft, kMGrowLeft, kMGrowRight, kMVar, kMSplit,
  kMCountL, kMCountR, kMNumGrowable, kMGatherL, kMGatherR, kMSetL, kMSetR,
  kMoveTerms = 16
};
enum MoveFlag : int {
  kFlagPrune = 1, kFlagGrow = 2, kFlagAllowed = 4, kFlagAffL = 8,
  kFlagAffR = 16, kFlagAffT = 32
};
constexpr int kSweepFlags = 8;  // see BartzSweepArgs::flags_out
constexpr int kSweepUnits = 8;  // see BartzSweepArgs::units

// Eight consecutive one-byte values, from the aligned words they span.
__device__ __forceinline__ uint64_t load_leaves8(const uint8_t* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const unsigned shift = unsigned(addr & 7) * 8;
  const uint64_t* w = reinterpret_cast<const uint64_t*>(addr - (addr & 7));
  uint64_t x = w[0];
  if (shift) x = (x >> shift) | (w[1] << (64 - shift));
  return x;
}

// What a pass does to the leaf indices it reads: nothing.
struct NoMove {
  static constexpr bool active = false;
  __device__ __forceinline__ bool beyond(int64_t) const { return false; }
  __device__ __forceinline__ unsigned beyond8(int64_t) const { return 0; }
  __device__ __forceinline__ unsigned apply(int64_t, unsigned v, bool) {
    return v;
  }
  __device__ __forceinline__ uint64_t apply8(int64_t, uint64_t b, unsigned) {
    return b;
  }
};

// What a pass does to the leaf indices it reads: apply the prune pending from
// the previous step and the proposed grow move, storing the indices that
// change, and count the datapoints in the right child of the grow move. The
// predictor is loaded for all datapoints, along with the rest, rather than
// for those in the grown leaf, after their index arrives.
template <class IdxT, class XT>
struct Move {
  static constexpr bool active = true;
  GrowMove m;
  const XT* x;
  IdxT* cur;
  unsigned count;

  __device__ __forceinline__ bool beyond(int64_t j) const {
    return m.grow && int64_t(x[j]) >= m.split;
  }
  // bit k: whether datapoint i + k is beyond the split
  __device__ __forceinline__ unsigned beyond8(int64_t i) const {
    unsigned mask = 0;
    if (!m.grow) return mask;
    if (sizeof(XT) == 1) {
      const uint64_t w = load_leaves8(reinterpret_cast<const uint8_t*>(x) + i);
      for (int k = 0; k < 8; ++k)
        mask |= unsigned(int64_t((w >> (8 * k)) & 0xff) >= m.split) << k;
    } else {
      XT v[8];
      for (int k = 0; k < 8; ++k) v[k] = x[i + k];
      for (int k = 0; k < 8; ++k) mask |= unsigned(int64_t(v[k]) >= m.split) << k;
    }
    return mask;
  }
  __device__ __forceinline__ unsigned moved(unsigned v, bool beyond) {
    unsigned nv = (m.prune && v == m.pr) ? m.pl : v;
    nv = (m.grow && nv == m.gl && beyond) ? m.gr : nv;
    count += unsigned(m.grow && nv == m.gr);
    return nv;
  }
  __device__ __forceinline__ unsigned apply(int64_t j, unsigned v, bool beyond) {
    const unsigned nv = moved(v, beyond);
    if (nv != v) cur[j] = IdxT(nv);
    return nv;
  }
  // The 8 one-byte leaves i, ..., i + 7 at once; returns the new ones.
  __device__ __forceinline__ uint64_t apply8(int64_t i, uint64_t b, unsigned beyond) {
    uint64_t nb = 0;
    for (int k = 0; k < 8; ++k)
      nb |= uint64_t(moved(unsigned(b >> (8 * k)) & 0xffu, (beyond >> k) & 1u))
            << (8 * k);
    if (nb != b) {
      uint8_t* p = reinterpret_cast<uint8_t*>(cur) + i;
      if (reinterpret_cast<uintptr_t>(p) % 8 == 0) {
        *reinterpret_cast<uint64_t*>(p) = nb;
      } else {
        for (int k = 0; k < 8; ++k) p[k] = uint8_t(nb >> (8 * k));
      }
    }
    return nb;
  }
};

// One pass over the items i + k * T < end of this thread: residuals update
// with the leaves of `prev`, then f(leaf in `cur`, updated residual), with
// the leaves of `cur` first updated by `mv`.
template <class IdxT, bool HasPrev, bool HasCur, class M, class F>
__device__ __forceinline__ void sweep_pass(const float* rin, float* rout,
                                           const IdxT* prev, const IdxT* cur,
                                           const float* sdelta, int64_t i,
                                           int64_t end, int T, M& mv, F&& f) {
  constexpr int U = kSweepUnroll;
  const bool store = HasPrev || rin != rout;
  for (; i < end; i += int64_t(U) * T) {
    unsigned b[U], pb[U];
    float v[U];
    bool ok[U], be[U];
    int64_t j[U];
    for (int k = 0; k < U; ++k) {
      const int64_t jk = i + int64_t(k) * T;
      ok[k] = jk < end;
      j[k] = ok[k] ? jk : i;
    }
    for (int k = 0; k < U; ++k) {
      v[k] = rin[j[k]];
      if (HasCur) b[k] = cur[j[k]];
      if (HasPrev) pb[k] = prev[j[k]];
      if (M::active) be[k] = mv.beyond(j[k]);
    }
    for (int k = 0; k < U; ++k) {
      if (HasPrev) v[k] += sdelta[pb[k]];
      if (store && ok[k]) rout[j[k]] = v[k];
    }
    if (HasCur)
      for (int k = 0; k < U; ++k)
        if (ok[k]) {
          if (M::active) b[k] = mv.apply(j[k], b[k], be[k]);
          f(b[k], v[k]);
        }
  }
}

// Like sweep_pass for one-byte leaf indices, with vector loads: each thread
// takes runs of 8 consecutive items i, ..., i + 7 (i + 8 * T further on) as
// two float4 and one 64 bit word per array, a quarter of the memory
// instructions. `i` must be a multiple of 4 floats away from 16-byte
// alignment in both rin and rout; the item `extra`, if not negative, is
// processed too.
template <bool HasPrev, bool HasCur, class M, class F>
__device__ __forceinline__ void sweep_pass_wide(
    const float* rin, float* rout, const uint8_t* prev, const uint8_t* cur,
    const float* sdelta, int64_t i, int64_t end, int T, int64_t extra,
    M& mv, F&& f) {
  const bool store = HasPrev || rin != rout;
  float ev = 0.0f;
  unsigned eb = 0, epb = 0;
  bool ebe = false;
  if (extra >= 0) {
    ev = rin[extra];
    if (HasCur) eb = cur[extra];
    if (HasPrev) epb = prev[extra];
    if (M::active) ebe = mv.beyond(extra);
  }
  for (; i < end; i += int64_t(8) * T) {
    if (i + 8 <= end) {
      const float4 lo = *reinterpret_cast<const float4*>(rin + i);
      const float4 hi = *reinterpret_cast<const float4*>(rin + i + 4);
      uint64_t b = 0, pb = 0;
      unsigned be = 0;
      if (HasCur) b = load_leaves8(cur + i);
      if (HasPrev) pb = load_leaves8(prev + i);
      if (M::active) be = mv.beyond8(i);
      float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      if (HasPrev)
        for (int k = 0; k < 8; ++k) v[k] += sdelta[(pb >> (8 * k)) & 0xff];
      if (store) {
        *reinterpret_cast<float4*>(rout + i) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(rout + i + 4) = make_float4(v[4], v[5], v[6], v[7]);
      }
      if (HasCur) {
        if (M::active) b = mv.apply8(i, b, be);
        for (int k = 0; k < 8; ++k) f(unsigned(b >> (8 * k)) & 0xffu, v[k]);
      }
    } else {
      unsigned b[8], pb[8];
      float v[8];
      bool be[8];
      for (int k = 0; k < 8; ++k) {
        const int64_t j = i + k < end ? i + k : i;
        v[k] = rin[j];
        if (HasCur) b[k] = cur[j];
        if (HasPrev) pb[k] = prev[j];
        if (M::active) be[k] = mv.beyond(j);
      }
      for (int k = 0; k < 8 && i + k < end; ++k) {
        if (HasPrev) v[k] += sdelta[pb[k]];
        if (store) rout[i + k] = v[k];
        if (HasCur) {
          if (M::active) b[k] = mv.apply(i + k, b[k], be[k]);
          f(b[k], v[k]);
        }
      }
    }
  }
  if (extra >= 0) {
    if (HasPrev) ev += sdelta[epb];
    if (store) rout[extra] = ev;
    if (HasCur) {
      if (M::active) eb = mv.apply(extra, eb, ebe);
      f(eb, ev);
    }
  }
}

// Dispatch a pass to the vector or scalar loads.
template <class IdxT, bool HasPrev, bool HasCur, class M, class F>
__device__ __forceinline__ void sweep_pass_any(
    bool wide, const float* rin, float* rout, const IdxT* prev,
    const IdxT* cur, const float* sdelta, int64_t begin, int64_t end, int T,
    int tid, int64_t extra, M& mv, F&& f) {
  if (sizeof(IdxT) == 1 && wide)
    sweep_pass_wide<HasPrev, HasCur>(
        rin, rout, reinterpret_cast<const uint8_t*>(prev),
        reinterpret_cast<const uint8_t*>(cur), sdelta,
        begin + int64_t(8) * tid, end, T, extra, mv, f);
  else
    sweep_pass<IdxT, HasPrev, HasCur>(rin, rout, prev, cur, sdelta,
                                      begin + tid, end, T, mv, f);
}

// Narrow selects a run time number of histogram columns, for many leaves.
template <class IdxT, class XT, bool Narrow>
__global__ void sweep_kernel(SweepArgs a) {
  extern __shared__ __align__(8) unsigned char smem_raw[];

  const int cshift = Narrow ? a.col_shift : 5, C = 1 << cshift;  // histogram columns
  const int T = blockDim.x, tid = threadIdx.x;
  const int lane = tid % 32, col = lane % C, warp = tid / 32, warps = T / 32;
  const int L = a.leaves;
  const int row = blockIdx.x / a.blocks_per_row;
  const int chunk = blockIdx.x % a.blocks_per_row;
  const bool writer = chunk == 0;
  const bool shared = a.blocks_per_row > 1;  // the row spans several blocks
  const bool reg_terms = L <= T;             // one leaf per thread at most
  const bool fused = a.fused;

  float* hist = reinterpret_cast<float*>(smem_raw);  // [L, C]
  float* sdelta = hist + L * C;                      // [L]
  float* ssum = sdelta + L;                          // [L]
  float* sh = ssum + L;                              // [4]
  unsigned* shi = reinterpret_cast<unsigned*>(sh + 4);  // [4]

  const int64_t rt = int64_t(row) * a.trees;
  const float* rin = a.resid_in + int64_t(row) * a.n;
  float* resid = a.resid + int64_t(row) * a.n;
  IdxT* idx = static_cast<IdxT*>(a.idx) + rt * a.n;
  const XT* xrow = static_cast<const XT*>(a.x) +
                   int64_t(row / (a.rows / a.x_rows)) * a.p * a.n;
  const float* unit = a.units + row * kSweepUnits;
  const float ru = unit[0], lu = unit[1], quantum = unit[2];
  const float eci = unit[3], lpci = unit[4];  // error and leaf prior precision
  const unsigned min_node = unsigned(unit[5]), min_leaf = unsigned(unit[6]);
  const float inv_ru = 1.0f / ru;

  // Slab of the row of this block. With vector loads the slabs start at
  // the first 16-byte aligned residual, and the (up to 3) items before it
  // are left to as many threads of the first block.
  const uintptr_t in_al = reinterpret_cast<uintptr_t>(rin) / sizeof(float) % 4;
  const uintptr_t out_al = reinterpret_cast<uintptr_t>(resid) / sizeof(float) % 4;
  const bool wide = a.wide && sizeof(IdxT) == 1 && in_al == out_al;
  const int64_t head = wide ? int64_t((4 - in_al) % 4) : 0;
  const int64_t begin =
      min(head + int64_t(chunk) * a.items_per_block, a.n);
  const int64_t end = min(begin + a.items_per_block, a.n);
  const int64_t extra = wide && chunk == 0 && tid < head && tid < a.n ? tid : -1;

  for (int b = tid; b < L * C; b += T) hist[b] = 0.0f;
  if (tid == 0) shi[2] = 0;
  __syncthreads();

  const IdxT* prev = nullptr;
  for (int t = 0; t < a.trees; ++t) {
    const int64_t bt = rt + t;
    IdxT* cur = idx + int64_t(a.tree_index[bt]) * a.n;
    float* gsum = a.sums + bt * L;
    const float* lterms = a.leaf_terms + bt * L * kLeafTerms;
    const int32_t* mterm = a.move_terms + bt * kMoveTerms;

    // ---- request the terms of the tree; most are used after the pass
    float tt[kTreeTerms];
    int mt[kMoveTerms];
    if (tid == 0) {
      for (int k = 0; k < kTreeTerms; ++k) tt[k] = a.tree_terms[bt * kTreeTerms + k];
      if (fused)
        for (int k = kMCountL; k < kMoveTerms; ++k) mt[k] = mterm[k];
    }
    float lt[kLeafTerms];
    if (reg_terms && tid < L)
      for (int k = 0; k < kLeafTerms; ++k) lt[k] = lterms[tid * kLeafTerms + k];

    // the move to apply to the leaf indices
    GrowMove m;
    m.prune = m.grow = false;
    const XT* x = xrow;
    int mflags = 0;
    if (fused) {
      mflags = mterm[kMFlags];
      m.prune = mflags & kFlagPrune;
      m.grow = mflags & kFlagGrow;
      m.pr = IdxT(mterm[kMPruneRight]);
      m.pl = IdxT(mterm[kMPruneLeft]);
      m.gl = IdxT(mterm[kMGrowLeft]);
      m.gr = IdxT(mterm[kMGrowRight]);
      m.split = mterm[kMSplit];
      x = xrow + int64_t(min(max(mterm[kMVar], 0), a.p - 1)) * a.n;
    }
    const bool moving = m.prune || m.grow;

    // ---- pass over the data: move, pending update, reduction by leaf
    {
      unsigned cb = 0, count = 0;
      float cv = 0.0f;
      auto acc = [&](unsigned b, float v) {
        if (b == cb) {
          cv += v;
        } else {
          if (cv != 0.0f && cb < unsigned(L)) atomicAdd(&hist[(cb << cshift) + col], cv);
          cb = b;
          cv = v;
        }
      };
      // a pass specialized on whether the tree has a move to apply
      auto pass = [&](auto& mv) {
        if (t == 0)
          sweep_pass_any<IdxT, false, true>(wide, rin, resid, prev, cur, sdelta,
                                            begin, end, T, tid, extra, mv, acc);
        else
          sweep_pass_any<IdxT, true, true>(wide, resid, resid, prev, cur,
                                           sdelta, begin, end, T, tid, extra,
                                           mv, acc);
      };
      if (moving) {
        Move<IdxT, XT> mv = {m, x, cur, 0u};
        pass(mv);
        count = mv.count;
      } else {
        NoMove mv;
        pass(mv);
      }
      if (cv != 0.0f && cb < unsigned(L)) atomicAdd(&hist[(cb << cshift) + col], cv);
      if (m.grow) {
        for (int o = 16; o > 0; o >>= 1)
          count += __shfl_xor_sync(0xffffffffu, count, o);
        if (lane == 0 && count) atomicAdd(&shi[2], count);
      }
      __syncthreads();
      if (m.grow && tid == 0) {
        if (shared && shi[2]) atomicAdd(&a.gcount[bt], shi[2]);
        if (shared) shi[2] = 0;
      }
      // each warp sums the columns of its leaves, clearing them for the
      // next tree
      {
        for (int b = warp; b < L; b += warps) {
          float h = 0.0f;
          if (lane < C) {
            h = hist[(b << cshift) + lane];
            hist[(b << cshift) + lane] = 0.0f;
          }
          for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
          if (lane == 0) ssum[b] = h;
        }
        if (shared) {
          // one leaf per thread, so that the global atomics overlap
          __syncthreads();
          for (int b = tid; b < L; b += T)
            if (ssum[b] != 0.0f) atomicAdd(&gsum[b], ssum[b]);
        }
      }
    }

    // ---- barrier: every block of the row has merged its histogram. A spin
    // on a per-tree arrival counter, independent across rows; a row of one
    // block keeps its sums in shared memory and needs none.
    __syncthreads();
    if (shared) {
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
    if (a.ndev > 1)
      box_exchange(a.box + int64_t(row) * a.box_stride, a.inbox, a.relay,
                   int64_t(row) * 2 * a.ndev * L, a.ndev, a.dev, t,
                   shared ? gsum : ssum, ssum, L, writer);

    // ---- per-tree math, evaluated identically by every block
    const float* sums = shared && a.ndev <= 1 ? gsum : ssum;
    float my_sum = 0.0f;
    if (reg_terms && tid < L) my_sum = sums[tid];
    if (tid == 0) {
      float log_sqrt, log_trans_prior, logu, lkv_l, lkv_r, lkv_t, off_l, off_r,
          mean_factor_t, centered_t;
      int lc, rc, set_l, set_r;
      bool grow, allowed;
      if (fused) {
        // counts of the children and of the parent of the move
        grow = m.grow;
        const unsigned c0 = unsigned(mt[kMCountL]), c1 = unsigned(mt[kMCountR]);
        const unsigned total = grow ? c0 : c0 + c1;
        const unsigned right = !grow ? c1 : shared ? a.gcount[bt] : shi[2];
        shi[2] = 0;
        const unsigned left = total - right;
        lc = mt[kMGatherL], rc = mt[kMGatherR];
        set_l = mt[kMSetL], set_r = mt[kMSetR];
        // datapoint thresholds: affluence of the nodes, veto of the move
        const bool aff_l = (mflags & kFlagAffL) && left >= min_node;
        const bool aff_r = (mflags & kFlagAffR) && right >= min_node;
        const bool aff_t = (mflags & kFlagAffT) && total >= min_node;
        allowed = (mflags & kFlagAllowed) && left >= min_leaf && right >= min_leaf;
        // probability of proposing a prune in the inverse transition
        const int num_growable = mt[kMNumGrowable];
        const bool grow_again = num_growable >= 2 || aff_l || aff_r;
        const float p_prune =
            grow ? (grow_again ? 0.5f : 1.0f) : (num_growable ? 0.5f : 1.0f);
        log_trans_prior = logf(tt[kFRatio] * p_prune);
        logu = tt[kFLogU];
        // posterior terms of the three nodes
        auto count_at = [&](int b, float cached) {
          return b == set_l ? left : b == set_r ? right : __float_as_uint(cached);
        };
        const float pl = float(count_at(lc, tt[kFCountL]));
        const float pr = float(count_at(rc, tt[kFCountR]));
        const float var_t = 1.0f / (float(total) * eci + lpci);
        const float mf_l = 1.0f / (pl * eci + lpci) * eci;
        const float mf_r = 1.0f / (pr * eci + lpci) * eci;
        mean_factor_t = var_t * eci;
        centered_t = tt[kFZParent] * sqrtf(var_t);
        lkv_l = eci * mf_l, lkv_r = eci * mf_r, lkv_t = eci * mean_factor_t;
        const float prior_lkv = eci * (1.0f / lpci * eci);
        log_sqrt = logf(lkv_l * lkv_r / (prior_lkv * lkv_t)) * 0.5f;
        off_l = pl * tt[kFPrevL];
        off_r = pr * tt[kFPrevR];
        shi[0] = left;
        shi[1] = right;
        if (writer) {
          float* f = a.flags_out + bt * kSweepFlags;
          f[3] = allowed ? 1.0f : 0.0f;
          f[4] = log_trans_prior;
          f[5] = aff_l ? 1.0f : 0.0f;
          f[6] = aff_r ? 1.0f : 0.0f;
          f[7] = aff_t ? 1.0f : 0.0f;
          unsigned* c = a.counts_out + bt * 3;
          c[0] = left;
          c[1] = right;
          c[2] = total;
        }
      } else {
        log_sqrt = tt[kLogSqrt], log_trans_prior = tt[kLogTransPrior];
        logu = tt[kLogU];
        grow = tt[kGrow] != 0.0f, allowed = tt[kAllowed] != 0.0f;
        lkv_l = tt[kLkvL], lkv_r = tt[kLkvR], lkv_t = tt[kLkvT];
        lc = int(tt[kGatherL]), rc = int(tt[kGatherR]);
        set_l = int(tt[kSetL]), set_r = int(tt[kSetR]);
        off_l = tt[kOffL], off_r = tt[kOffR];
        mean_factor_t = tt[kMeanFactorT], centered_t = tt[kCenteredT];
      }
      const float sl = sums[lc] * ru + off_l;
      const float sr = sums[rc] * ru + off_r;
      const float st = sl + sr;
      const float qf = sl * sl * lkv_l + sr * sr * lkv_r - st * st * lkv_t;
      const float llr = log_sqrt + 0.5f * qf;
      float log_ratio = log_trans_prior + llr;
      if (!grow) log_ratio = -log_ratio;
      const bool accept = allowed && (logu <= log_ratio);
      const bool to_prune = accept != grow;
      sh[0] = to_prune ? 1.0f : 0.0f;
      sh[1] = float(set_l);
      sh[2] = float(set_r);
      sh[3] = st * mean_factor_t + centered_t;
      if (writer) {
        float* f = a.flags_out + bt * kSweepFlags;
        f[0] = accept ? 1.0f : 0.0f;
        f[1] = sh[0];
        f[2] = llr;
      }
    }
    __syncthreads();
    {
      const bool to_prune = sh[0] != 0.0f;
      const int l = int(sh[1]), r = int(sh[2]);
      const float parent = sh[3];
      const unsigned left = shi[0], right = shi[1];
      auto leaf = [&](int b, float sum, const float* term) {
        float off, mean_factor, centered, prev_leaf;
        if (fused) {
          const float prec = float(b == l ? left : b == r ? right
                                   : __float_as_uint(term[kFCount]));
          const float var = 1.0f / (prec * eci + lpci);
          prev_leaf = term[kFPrevLeaf];
          off = prec * prev_leaf;
          mean_factor = var * eci;
          centered = term[kFZ] * sqrtf(var);
        } else {
          off = term[kOff], mean_factor = term[kMeanFactor];
          centered = term[kCentered], prev_leaf = term[kPrevLeaf];
        }
        float v = (sum * ru + off) * mean_factor + centered;
        if (to_prune && (b == l || b == r)) v = parent;
        v = v / lu;
        if (quantum > 0.0f) v = rintf(v / quantum) * quantum;
        if (a.leaf_f16) v = __half2float(__float2half(v));
        if (writer) a.leaf_out[bt * L + b] = v;
        sdelta[b] = (prev_leaf - lu * v) * inv_ru;
      };
      if (reg_terms) {
        if (tid < L) leaf(tid, my_sum, lt);
      } else {
        for (int b = tid; b < L; b += T)
          leaf(b, sums[b], lterms + b * kLeafTerms);
      }
    }
    __syncthreads();
    prev = cur;
  }

  // ---- last tree's update
  NoMove same;
  if (a.trees > 0) {
    sweep_pass_any<IdxT, true, false>(wide, resid, resid, prev, prev, sdelta,
                                      begin, end, T, tid, extra, same,
                                      [](unsigned, float) {});
  } else {
    for (int64_t i = tid; i < a.n; i += T)
      if (chunk == 0) resid[i] = rin[i];
  }
}

}  // namespace bartz
