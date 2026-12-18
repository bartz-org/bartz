/* bartz/src/bartz/mcmcstep/_cuda/src/grow.cuh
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

// Grow: the pass over the leaf indices of the parallel stage of a
// BART MCMC step, for all trees in one kernel. For each tree it
//   1. applies the prune pending from the previous step (right child -> left),
//   2. applies the proposed grow move: the datapoints in the grown leaf whose
//      predictor is beyond the split move to the right child,
//   3. counts the datapoints in the right child.
// A tree without a pending prune or a grow move is left alone, so its blocks
// exit at once, and the indices are updated in place, storing only the words
// that change: the traffic is one read of the indices of the trees with work
// to do, against a read and a write of all the indices.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels.h"

namespace bartz {

using GrowArgs = ::BartzGrowArgs;

enum GrowTerm : int {
  kGrowFlags, kPruneRight, kPruneLeft, kGrowLeft, kGrowRight, kGrowVar,
  kGrowSplit, kGrowTerms = 8
};

struct GrowMove {
  bool prune, grow;
  unsigned pr, pl, gl, gr;
  int64_t split;
};

// The new leaf of datapoint i, given the old one.
template <class XT>
__device__ __forceinline__ unsigned grow_item(const GrowMove& m, const XT* x,
                                              int64_t i, unsigned v,
                                              unsigned& count) {
  if (m.prune && v == m.pr) v = m.pl;
  if (m.grow) {
    if (v == m.gl && int64_t(x[i]) >= m.split) v = m.gr;
    count += v == m.gr;
  }
  return v;
}

__device__ __forceinline__ bool has_byte(uint64_t w, unsigned c) {
  const uint64_t ones = 0x0101010101010101ull;
  const uint64_t y = w ^ (ones * c);
  return ((y - ones) & ~y & (ones << 7)) != 0;
}

// Add the weights of datapoint i, now in leaf v, to the lane-private sums of
// the children of the grow move.
__device__ __forceinline__ void grow_weigh(const GrowArgs& a, const GrowMove& m,
                                           const void* w, float* sw, int lane,
                                           int64_t i, unsigned v) {
  if (!a.w || !m.grow || (v != m.gl && v != m.gr)) return;
  const int side = v == m.gr;
  for (int c = 0; c < a.wcomps; ++c) {
    const int64_t j = int64_t(c) * a.n + i;
    const float x = a.w_f16 ? __half2float(static_cast<const __half*>(w)[j])
                            : static_cast<const float*>(w)[j];
    atomicAdd(&sw[(side * a.wcomps + c) * 32 + lane], x);
  }
}

__device__ __forceinline__ float grow_ld(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float grow_ld(const __half* p, int64_t i) {
  return __half2float(p[i]);
}

// With WC > 0 the weights have WC components of type WT, and their sums are
// kept in registers; else any number and type.
template <class IdxT, class XT, class WT, int WC>
__global__ void grow_kernel(GrowArgs a) {
  extern __shared__ float sw[];  // [2, wcomps, 32] with weights
  const int T = blockDim.x, tid = threadIdx.x;
  const int64_t bt = blockIdx.x / a.blocks_per_tree;  // row and tree
  const int chunk = blockIdx.x % a.blocks_per_tree;
  const int32_t* term = a.terms + bt * kGrowTerms;
  const int flags = term[kGrowFlags];
  if (!flags) return;

  GrowMove m;
  m.prune = flags & 1;
  m.grow = flags & 2;
  m.pr = IdxT(term[kPruneRight]);
  m.pl = IdxT(term[kPruneLeft]);
  m.gl = IdxT(term[kGrowLeft]);
  m.gr = IdxT(term[kGrowRight]);
  m.split = term[kGrowSplit];
  const int row = int(bt / a.trees);
  const XT* x = static_cast<const XT*>(a.x) +
                (int64_t(row / (a.rows / a.x_rows)) * a.p + term[kGrowVar]) * a.n;
  IdxT* idx = static_cast<IdxT*>(a.idx) + bt * a.n;
  const int lane = tid % 32;
  const void* wts = nullptr;
  if (a.w && m.grow) {
    wts = static_cast<const char*>(a.w) + int64_t(row / (a.rows / a.w_rows)) *
                                            a.wcomps * a.n * (a.w_f16 ? 2 : 4);
    for (int b = tid; b < 2 * a.wcomps * 32; b += T) sw[b] = 0.0f;
    __syncthreads();
  }

  constexpr int WA = WC ? WC : 1;
  float acc[2][WA];
  for (int c = 0; c < WA; ++c) acc[0][c] = acc[1][c] = 0.0f;
  auto weigh = [&](int64_t i, unsigned v) {
    if (!WC) {
      grow_weigh(a, m, wts, sw, lane, i, v);
    } else if (wts && (v == m.gl || v == m.gr)) {
      const bool right = v == m.gr;
      for (int c = 0; c < WA; ++c) {
        const float x = grow_ld(static_cast<const WT*>(wts), int64_t(c) * a.n + i);
        acc[0][c] += right ? 0.0f : x;
        acc[1][c] += right ? x : 0.0f;
      }
    }
  };

  unsigned count = 0;
  if (sizeof(IdxT) == 1) {
    // aligned 8-byte words, most of which hold none of the leaves involved;
    // the bytes before the first word go to as many threads of the first block
    uint8_t* b = reinterpret_cast<uint8_t*>(idx);
    const int64_t head = min(int64_t(-reinterpret_cast<uintptr_t>(b) & 7), a.n);
    if (chunk == 0 && tid < head) {
      const unsigned v = b[tid], nv = grow_item(m, x, tid, v, count);
      if (nv != v) b[tid] = uint8_t(nv);
      weigh(tid, nv);
    }
    const int64_t begin = min(head + int64_t(chunk) * a.items_per_block, a.n);
    const int64_t end = min(begin + a.items_per_block, a.n);
    constexpr int U = 4;
    for (int64_t i = begin + int64_t(8) * tid; i < end; i += int64_t(8) * U * T) {
      uint64_t w[U];
      bool whole[U];
      for (int k = 0; k < U; ++k) {
        const int64_t j = i + int64_t(8) * k * T;
        whole[k] = j + 8 <= end;
        w[k] = whole[k] ? *reinterpret_cast<const uint64_t*>(b + j) : 0;
      }
      for (int k = 0; k < U; ++k) {
        const int64_t j = i + int64_t(8) * k * T;
        if (whole[k]) {
          const bool hit = (m.prune && has_byte(w[k], m.pr)) ||
                           (m.grow && (has_byte(w[k], m.gl) || has_byte(w[k], m.gr)));
          if (!hit) continue;
          uint64_t nw = 0;
          for (int c = 0; c < 8; ++c) {
            const unsigned v = unsigned(w[k] >> (8 * c)) & 0xffu;
            const unsigned nv = grow_item(m, x, j + c, v, count);
            weigh(j + c, nv);
            nw |= uint64_t(nv) << (8 * c);
          }
          if (nw != w[k]) *reinterpret_cast<uint64_t*>(b + j) = nw;
        } else {
          for (int64_t c = j; c < end; ++c) {
            const unsigned v = b[c], nv = grow_item(m, x, c, v, count);
            if (nv != v) b[c] = uint8_t(nv);
            weigh(c, nv);
          }
        }
      }
    }
  } else {
    const int64_t begin = min(int64_t(chunk) * a.items_per_block, a.n);
    const int64_t end = min(begin + a.items_per_block, a.n);
    constexpr int U = 8;
    for (int64_t i = begin + tid; i < end; i += int64_t(U) * T) {
      unsigned v[U];
      for (int k = 0; k < U; ++k) {
        const int64_t j = i + int64_t(k) * T;
        v[k] = j < end ? unsigned(idx[j]) : 0;
      }
      for (int k = 0; k < U; ++k) {
        const int64_t j = i + int64_t(k) * T;
        if (j >= end) break;
        const unsigned nv = grow_item(m, x, j, v[k], count);
        if (nv != v[k]) idx[j] = IdxT(nv);
        weigh(j, nv);
      }
    }
  }

  if (m.grow) {
    for (int o = 16; o > 0; o >>= 1) count += __shfl_xor_sync(0xffffffffu, count, o);
    if (tid % 32 == 0 && count) atomicAdd(&a.count[bt], count);
  }
  if (wts && WC)
    for (int c = 0; c < WA; ++c) {
      for (int o = 16; o > 0; o >>= 1) {
        acc[0][c] += __shfl_xor_sync(0xffffffffu, acc[0][c], o);
        acc[1][c] += __shfl_xor_sync(0xffffffffu, acc[1][c], o);
      }
      if (lane == 0) {
        atomicAdd(&sw[c * 32], acc[0][c]);
        atomicAdd(&sw[(WA + c) * 32], acc[1][c]);
      }
    }
  if (wts) {
    __syncthreads();
    for (int b = tid; b < 2 * a.wcomps; b += T) {
      float s = 0.0f;
      for (int c = 0; c < 32; ++c) s += sw[b * 32 + c];
      if (s != 0.0f) atomicAdd(&a.psum[bt * 2 * a.wcomps + b], s);
    }
  }
}

}  // namespace bartz
