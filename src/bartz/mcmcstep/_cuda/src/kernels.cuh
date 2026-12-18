/* bartz/src/bartz/mcmcstep/_cuda/src/kernels.cuh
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

// Single-pass per-leaf reductions for BART MCMC (bartz), built on
// the histocache privatization / write-combining ideas.
//
// Each block owns a contiguous chunk of one (row, datapoints) slab and reduces
// it into a block-private histogram held in shared memory, then merges that
// into the global per-row output. Three strategies, as in histocache:
//
//   kSmemAtomic   block-shared SMEM histogram, block-scope atomics, with
//                 intra-thread run-length write combining.
//   kSmemPrivate  thread-private SMEM histograms (no atomics in the hot loop),
//                 gathered atomic-free inside the block.
//   kCacheSpill   thread-private single-probe SMEM cache as a write-combining
//                 front end, evictions spill to the global output. For bin
//                 counts that do not fit in shared memory.
//
// The "fused" kernels additionally apply the previous tree's leaf update to
// the residuals in the same pass over the data:
//   resid_out[i] = resid[i] + delta_prev[idx_prev[i]]
//   out[idx[i]] += resid_out[i]
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace bartz {

enum Mode : int { kAuto = 0, kSmemAtomic = 1, kSmemPrivate = 2, kCacheSpill = 3, kNoop = 9 };

struct Params {
  int64_t n;            // datapoints per row
  int nbins;            // bins per row
  int blocks_per_row;
  int items_per_block;
  int slots;            // kCacheSpill: cache slots per thread (power of 2)
  // Optional tree selection: idx / idx_prev hold `trees` slabs of n per row,
  // and the slab to use is read on device from t_cur / t_prev (one per row).
  int64_t trees;
  const void* t_cur;
  const void* t_prev;
  int t_bytes;
};

__device__ __forceinline__ int64_t read_index(const void* p, int bytes, int row) {
  switch (bytes) {
    case 1: return static_cast<const uint8_t*>(p)[row];
    case 2: return static_cast<const uint16_t*>(p)[row];
    default: return static_cast<const uint32_t*>(p)[row];
  }
}

__device__ __forceinline__ void merge_add(float* p, float v) { atomicAdd(p, v); }
__device__ __forceinline__ void merge_add(uint32_t* p, uint32_t v) {
  atomicAdd(reinterpret_cast<unsigned int*>(p), v);
}

// Per-datapoint value source. Count: unit weight. Sum: the value. Fused: the
// value after applying the pending leaf update, which is also written back.
template <class IdxT>
struct Source {
  const float* vals;        // [n] or null (count)
  const IdxT* idx_prev;     // [n] or null (not fused)
  const float* delta_prev;  // [nbins] (global or shared copy)
  float* vals_out;          // [n]

  template <class AccT>
  __device__ __forceinline__ AccT load(int64_t i) const {
    if (!vals) return AccT(1);
    float v = vals[i];
    if (idx_prev) {
      v += delta_prev[idx_prev[i]];
      vals_out[i] = v;
    }
    return AccT(v);
  }
};

// Visit the items of this thread, begin + tid + k * T < end, loading four at a
// time so that the global-memory loads overlap instead of being serialized by
// the histogram update.
template <class IdxT, class AccT, class F>
__device__ __forceinline__ void for_each_item(const IdxT* ri,
                                              Source<IdxT>& src, int64_t i,
                                              int64_t end, int T, F&& f) {
  for (; i + 3 * int64_t(T) < end; i += 4 * int64_t(T)) {
    const unsigned b0 = ri[i], b1 = ri[i + T], b2 = ri[i + 2 * T],
                   b3 = ri[i + 3 * T];
    const AccT v0 = src.template load<AccT>(i);
    const AccT v1 = src.template load<AccT>(i + T);
    const AccT v2 = src.template load<AccT>(i + 2 * T);
    const AccT v3 = src.template load<AccT>(i + 3 * T);
    f(b0, v0); f(b1, v1); f(b2, v2); f(b3, v3);
  }
  for (; i < end; i += T) f(unsigned(ri[i]), src.template load<AccT>(i));
}

template <class IdxT, class AccT, int kMode>
__global__ void reduce_kernel(const float* vals, const IdxT* idx, AccT* out,
                              const IdxT* idx_prev, const float* delta_prev,
                              float* vals_out, Params p) {
  extern __shared__ __align__(8) unsigned char smem_raw[];
  const int T = blockDim.x;
  const int tid = threadIdx.x;
  const int row = blockIdx.x / p.blocks_per_row;
  const int64_t begin =
      int64_t(blockIdx.x % p.blocks_per_row) * p.items_per_block;
  const int64_t end = begin + p.items_per_block < p.n
                          ? begin + p.items_per_block : p.n;
  const int nbins = p.nbins;
  const int64_t off = int64_t(row) * p.n;
  const int64_t slab = int64_t(row) * p.trees;
  const IdxT* ri =
      idx + (slab + (p.t_cur ? read_index(p.t_cur, p.t_bytes, row) : 0)) * p.n;
  AccT* rout = out + int64_t(row) * nbins;

  Source<IdxT> src{vals ? vals + off : nullptr,
                   idx_prev ? idx_prev + (slab + (p.t_prev ? read_index(p.t_prev, p.t_bytes, row) : 0)) * p.n
                            : nullptr,
                   delta_prev ? delta_prev + int64_t(row) * nbins : nullptr,
                   vals_out ? vals_out + off : nullptr};

  if (kMode == kSmemAtomic) {
    AccT* hist = reinterpret_cast<AccT*>(smem_raw);
    float* sdelta = reinterpret_cast<float*>(hist + nbins);
    for (int b = tid; b < nbins; b += T) {
      hist[b] = AccT(0);
      if (src.idx_prev) sdelta[b] = src.delta_prev[b];
    }
    __syncthreads();
    if (src.idx_prev) src.delta_prev = sdelta;

    unsigned cur = 0;
    AccT acc = AccT(0);
    for_each_item<IdxT, AccT>(ri, src, begin + tid, end, T,
                              [&](unsigned b, AccT v) {
      if (b == cur) {
        acc += v;
      } else {
        if (acc != AccT(0) && cur < unsigned(nbins)) merge_add(&hist[cur], acc);
        cur = b;
        acc = v;
      }
    });
    if (acc != AccT(0) && cur < unsigned(nbins)) merge_add(&hist[cur], acc);
    __syncthreads();
    for (int b = tid; b < nbins; b += T) {
      const AccT h = hist[b];
      if (h != AccT(0)) merge_add(&rout[b], h);
    }
  } else if (kMode == kSmemPrivate) {
    // layout: hist[b * T + tid]; a warp's accesses to one bin are contiguous
    AccT* hist = reinterpret_cast<AccT*>(smem_raw);
    float* sdelta = reinterpret_cast<float*>(hist + nbins * T);
    for (int b = 0; b < nbins; ++b) hist[b * T + tid] = AccT(0);
    if (src.idx_prev) {
      for (int b = tid; b < nbins; b += T) sdelta[b] = src.delta_prev[b];
      __syncthreads();
      src.delta_prev = sdelta;
    }
    for_each_item<IdxT, AccT>(ri, src, begin + tid, end, T,
                              [&](unsigned b, AccT v) {
      if (b < unsigned(nbins)) hist[b * T + tid] += v;
    });
    __syncthreads();
    // atomic-free in-block gather: tree-reduce each bin over the threads
    for (int stride = T / 2; stride > 0; stride >>= 1) {
      if (tid < stride)
        for (int b = 0; b < nbins; ++b)
          hist[b * T + tid] += hist[b * T + tid + stride];
      __syncthreads();
    }
    for (int b = tid; b < nbins; b += T) {
      const AccT h = hist[b * T];
      if (h != AccT(0)) merge_add(&rout[b], h);
    }
  } else {  // kCacheSpill
    const int S = p.slots;
    int* keys = reinterpret_cast<int*>(smem_raw) + tid * S;
    AccT* sums = reinterpret_cast<AccT*>(smem_raw + sizeof(int) * T * S) + tid * S;
    for (int s = 0; s < S; ++s) keys[s] = -1;
    for_each_item<IdxT, AccT>(ri, src, begin + tid, end, T,
                              [&](unsigned b, AccT v) {
      if (b >= unsigned(nbins)) return;
      const int s = b & (S - 1);
      const int k = keys[s];
      if (k == int(b)) {
        sums[s] += v;
      } else {
        if (k >= 0) merge_add(&rout[k], sums[s]);
        keys[s] = int(b);
        sums[s] = v;
      }
    });
    for (int s = 0; s < S; ++s)
      if (keys[s] >= 0) merge_add(&rout[keys[s]], sums[s]);
  }
}

}  // namespace bartz
