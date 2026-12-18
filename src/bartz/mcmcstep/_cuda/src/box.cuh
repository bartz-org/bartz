/* bartz/src/bartz/mcmcstep/_cuda/src/box.cuh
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

// Box: how the sweep kernels of the devices the data is sharded
// across sum their reductions of a tree among themselves, without the host.
// Each device has an inbox with, for each row, two slots of the tagged sums
// of each device; a device writes its sums into the inboxes of the others and
// polls its own. The inboxes are device memory written by the peers when
// they can access each other, else all are the same mapped host memory. The
// flags are mapped host memory with kBoxHeader words per row, of which word
// `ndev` tells to give up.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace bartz {

constexpr int kBoxHeader = 16;
constexpr uint64_t kBoxSpins = 1ull << 31;  // polls before giving up on a device

// Called by all the threads of all the blocks of a row once its sums of tree
// `t` on this device are in `loc` [size]; returns with the sums across the
// devices in `out` [size], block-private (may be `loc`). The first block of
// the row (`writer`) posts each sum together with its tree, plus one, as a
// single word; the words of the other devices are polled until they carry
// the same tree, so a sum takes one read to fetch and validate, and no fence
// is needed (a system-wide one costs more than the exchange). The sums are
// added in the order of the devices, such that all get the same bits. A
// device is at most one tree ahead of another, so the sums alternate between
// two slots. `off` is the offset of the row in the inboxes. All the blocks
// poll inboxes in device memory; reading host memory is slow, so then
// (`relay` not null) only the writer does, and posts the totals, tagged
// likewise, to the other blocks in `relay`, in the place of its own sums.
__device__ __forceinline__ void box_exchange(float* box, uint64_t* const* inbox,
                                             uint64_t* relay, int64_t off, int nd,
                                             int me, int t, const float* loc,
                                             float* out, int size, bool writer) {
  const int T = blockDim.x, tid = threadIdx.x;
  volatile uint32_t* flag = reinterpret_cast<volatile uint32_t*>(box);
  off += int64_t(t & 1) * nd * size;
  const volatile uint64_t* bs = inbox[me] + off;
  const uint64_t tag = uint64_t(t + 1) << 32;
  auto poll = [&](const volatile uint64_t* word) {
    uint64_t v = 0;
    for (uint64_t spins = 1;; ++spins) {
      v = *word;
      if ((v >> 32) == uint64_t(t + 1)) break;
      if ((spins & 0xfff) == 0 && flag[nd]) break;
      if (spins > kBoxSpins) {
        flag[nd] = 1;
        break;
      }
    }
    return __uint_as_float(uint32_t(v));
  };
  volatile uint64_t* total = relay ? relay + off + int64_t(me) * size : nullptr;
  for (int b = tid; b < size; b += T) {
    if (relay && !writer) {
      out[b] = poll(total + b);
      continue;
    }
    const float mine = loc[b];
    if (writer)
      for (int e = 0; e < nd; ++e) {
        if (e == me) continue;
        volatile uint64_t* dst = inbox[e] + off + int64_t(me) * size;
        dst[b] = tag | __float_as_uint(mine);
      }
    float s = 0.0f;
    for (int e = 0; e < nd; ++e) s += e == me ? mine : poll(bs + e * size + b);
    if (relay) total[b] = tag | __float_as_uint(s);
    out[b] = s;
  }
  __syncthreads();
}

}  // namespace bartz
