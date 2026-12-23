/* bartz/src/bartz/mcmcstep/_cuda/src/kernels.cu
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

#include <algorithm>

#include "grow.cuh"
#include "gsweep.cuh"
#include "kernels.h"

namespace bartz {
namespace {

constexpr int64_t kSweepSingleBlockItems = 2048;
constexpr size_t kSweepSmemBytes = 40 << 10;  // without opting in to more

int sm_count() {
  static int cached = 0;
  if (!cached) {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    cached = n > 0 ? n : 64;
  }
  return cached;
}

template <class IdxT, class XT, class WT, int WC>
int launch_grow_w(cudaStream_t stream, GrowArgs a) {
  const size_t tl = size_t(a.rows) * a.trees;
  cudaError_t err = cudaMemsetAsync(a.count, 0, sizeof(uint32_t) * tl, stream);
  if (err != cudaSuccess) return int(err);
  const size_t smem = a.w ? sizeof(float) * 2 * a.wcomps * 32 : 0;
  if (a.w) {
    err = cudaMemsetAsync(a.psum, 0, sizeof(float) * tl * 2 * a.wcomps, stream);
    if (err != cudaSuccess) return int(err);
    if (smem > kSweepSmemBytes) {
      err = cudaFuncSetAttribute(grow_kernel<IdxT, XT, WT, WC>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(smem));
      if (err != cudaSuccess) return int(err);
    }
  }
  if (tl == 0 || a.n == 0) return 0;
  const int threads = 256;
  const int ipt = 128;
  const int64_t quantum = int64_t(threads) * 32;
  int64_t ipb = int64_t(threads) * ipt;
  ipb = (ipb + quantum - 1) / quantum * quantum;
  a.items_per_block = int(ipb);
  a.blocks_per_tree = int((a.n + 7 + ipb - 1) / ipb);
  grow_kernel<IdxT, XT, WT, WC><<<unsigned(tl) * a.blocks_per_tree, threads, smem,
                          stream>>>(a);
  return int(cudaGetLastError());
}

template <class IdxT, class XT, class WT>
int launch_grow_t(cudaStream_t s, const GrowArgs& a) {
  switch (a.wcomps) {
    case 1: return launch_grow_w<IdxT, XT, WT, 1>(s, a);
    case 2: return launch_grow_w<IdxT, XT, WT, 2>(s, a);
    case 3: return launch_grow_w<IdxT, XT, WT, 3>(s, a);
    case 4: return launch_grow_w<IdxT, XT, WT, 4>(s, a);
    default: return launch_grow_w<IdxT, XT, float, 0>(s, a);
  }
}

template <class IdxT, class XT>
int launch_grow(cudaStream_t s, const GrowArgs& a) {
  if (!a.w) return launch_grow_w<IdxT, XT, float, 0>(s, a);
  if (a.w_f16) return launch_grow_t<IdxT, XT, __half>(s, a);
  return launch_grow_t<IdxT, XT, float>(s, a);
}

template <class IdxT>
int launch_grow_x(cudaStream_t s, const GrowArgs& a, int x_bytes) {
  switch (x_bytes) {
    case 1: return launch_grow<IdxT, uint8_t>(s, a);
    case 2: return launch_grow<IdxT, uint16_t>(s, a);
    case 4: return launch_grow<IdxT, uint32_t>(s, a);
    default: return -1;
  }
}

template <class IdxT, class RT, class WT, int KC, int WM>
int launch_gsweep_k(cudaStream_t stream, GSweepArgs a) {
  const size_t tl = size_t(a.rows) * a.trees;
  const size_t lk = size_t(a.leaves) * a.k;
  cudaError_t err = cudaMemsetAsync(a.sums, 0, sizeof(float) * tl * lk, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemsetAsync(a.arrive, 0, sizeof(int) * tl, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemsetAsync(a.leaf_out, 0, sizeof(float) * tl * lk, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemsetAsync(a.flags_out, 0, sizeof(float) * tl * 8, stream);
  if (err != cudaSuccess) return int(err);
  if (a.rows == 0 || a.n == 0) return 0;

  const bool single = a.n <= kSweepSingleBlockItems;
  int threads = single ? 512 : 256;
  auto smem_of = [&](int shift) {
    return sizeof(float) *
           (lk * ((size_t(1) << shift) + 2) + 7 * a.k + a.k * a.k + 8);
  };
  a.col_shift = 5;
  while (a.col_shift > 0 && smem_of(a.col_shift) > kSweepSmemBytes) --a.col_shift;
  const size_t smem = smem_of(a.col_shift);
  if (smem > kSweepSmemBytes) {
    err = cudaFuncSetAttribute(gsweep_kernel<IdxT, RT, WT, KC, WM>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               int(smem));
    if (err != cudaSuccess) return int(err);
  }
  int per_sm = 0;
  for (;; threads /= 2) {
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, gsweep_kernel<IdxT, RT, WT, KC, WM>, threads, smem);
    if (err != cudaSuccess) return int(err);
    if (per_sm > 0 || threads <= 32) break;
  }
  if (per_sm <= 0) return -2;
  const int64_t max_blocks = int64_t(per_sm) * sm_count();
  // rows of one block don't wait on each other and need not be all resident
  const int64_t max_bpr = max_blocks < a.rows ? 1 : max_blocks / a.rows;
  const int ipt = KC ? 8 : 4;
  int64_t bpr = single ? 1 : (a.n + int64_t(threads) * ipt - 1) / (int64_t(threads) * ipt);
  bpr = std::clamp<int64_t>(bpr, 1, max_bpr);
  int64_t ipb = (a.n + bpr - 1) / bpr;
  const int64_t quantum = int64_t(threads) * (KC ? 8 : 1);
  ipb = (ipb + quantum - 1) / quantum * quantum;
  a.items_per_block = int(ipb);
  a.blocks_per_row = int((a.n + ipb - 1) / ipb);
  gsweep_kernel<IdxT, RT, WT, KC, WM><<<unsigned(a.rows) * a.blocks_per_row, threads,
                                smem, stream>>>(a);
  return int(cudaGetLastError());
}

template <class IdxT, class RT, class WT, int WM>
int launch_gsweep_w(cudaStream_t s, const GSweepArgs& a) {
  switch (a.k) {
    case 1: return launch_gsweep_k<IdxT, RT, WT, 1, WM>(s, a);
    case 2: return launch_gsweep_k<IdxT, RT, WT, 2, WM>(s, a);
    case 3: return launch_gsweep_k<IdxT, RT, WT, 3, WM>(s, a);
    case 4: return launch_gsweep_k<IdxT, RT, WT, 4, WM>(s, a);
    default: return -1;
  }
}

template <class IdxT, class RT, class WT>
int launch_gsweep(cudaStream_t s, const GSweepArgs& a) {
  if (a.k > kGCache) return launch_gsweep_k<IdxT, RT, WT, 0, -1>(s, a);
  if (a.wmode == 1) return launch_gsweep_w<IdxT, RT, WT, 1>(s, a);
  if (a.wmode == 2) return launch_gsweep_w<IdxT, RT, WT, 2>(s, a);
  return -1;
}

template <class IdxT>
int launch_gsweep_idx(cudaStream_t s, const GSweepArgs& a, int rb, int wb) {
  // without weights their type does not matter
  if (a.wmode == 0 && a.k <= kGCache) {
    if (rb == 4) return launch_gsweep_w<IdxT, float, float, 0>(s, a);
    if (rb == 2) return launch_gsweep_w<IdxT, __half, float, 0>(s, a);
    return -1;
  }
  if (rb == 4 && wb == 4) return launch_gsweep<IdxT, float, float>(s, a);
  if (rb == 4 && wb == 2) return launch_gsweep<IdxT, float, __half>(s, a);
  if (rb == 2 && wb == 4) return launch_gsweep<IdxT, __half, float>(s, a);
  if (rb == 2 && wb == 2) return launch_gsweep<IdxT, __half, __half>(s, a);
  return -1;
}

}  // namespace
}  // namespace bartz

extern "C" int bartz_gsweep(void* stream, const BartzGSweepArgs* args,
                                int idx_bytes, int resid_bytes, int w_bytes) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (!args->wmode) w_bytes = 4;
  {
    using namespace bartz;
    switch (idx_bytes) {
      case 1: return launch_gsweep_idx<uint8_t>(s, *args, resid_bytes, w_bytes);
      case 2: return launch_gsweep_idx<uint16_t>(s, *args, resid_bytes, w_bytes);
      case 4: return launch_gsweep_idx<uint32_t>(s, *args, resid_bytes, w_bytes);
      default: return -1;
    }
  }
}

extern "C" int bartz_grow(void* stream, const BartzGrowArgs* args, int idx_bytes,
                   int x_bytes) {
  auto s = static_cast<cudaStream_t>(stream);
  {
    switch (idx_bytes) {
      case 1: return bartz::launch_grow_x<uint8_t>(s, *args, x_bytes);
      case 2: return bartz::launch_grow_x<uint16_t>(s, *args, x_bytes);
      case 4: return bartz::launch_grow_x<uint32_t>(s, *args, x_bytes);
    }
    return -1;
  }
}

extern "C" int bartz_copy(void* stream, void* dst, const void* src, size_t bytes) {
  if (dst == src || !bytes) return 0;
  return int(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                             static_cast<cudaStream_t>(stream)));
}
