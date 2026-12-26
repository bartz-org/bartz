/* bartz/src/bartz/mcmcstep/_cuda/update_leaf_indices.cu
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

// The update of the leaf indices of the MCMC step, for all the trees in one
// launch. See `launch_update_leaf_indices` in `_wrappers.py`.
//
// For each tree, apply the prune pending from the previous step (right child ->
// left child), then the proposed grow move (the datapoints of the leaf beyond the
// split go to the right child), and in the latter case count the datapoints, and
// sum their weights, in the two children.
//
// The indices are read 8 at a time, and most words contain none of the leaves
// involved in the moves. They are updated in place, writing only the words that
// change; the blocks of a tree with nothing to do exit at once.
//
// Compile with C = number of weights per datapoint, possibly 0.

#include "builtins.h"

typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int uint32;
typedef long long int64;
typedef unsigned long long uint64;

// The arrays have a leading axis `rows`, omitted in the comments, for
// independent problems, i.e., the chains. The predictors and the weights have
// `x_rows` and `w_rows` rows, each for as many consecutive rows of the others.
struct Sizes {
  int n, rows, trees, p, x_rows, w_rows;
  int blocks_per_tree, items_per_block;
  int half_weights;  // whether they are stored in half precision
};

enum MoveTerm {
  FLAGS, PRUNE_RIGHT, PRUNE_LEFT, GROW_LEFT, GROW_RIGHT, GROW_VAR, GROW_SPLIT,
  NUM_MOVE_TERMS
};

constexpr int NUM_WEIGHTS = C ? C : 1;  // because arrays can't have length 0
constexpr int UNROLL = 4;

__device__ __forceinline__ float half_to_float(uint16 x) {
  float y;
  asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
  return y;
}

// Whether any byte of `word` is equal to `value`.
__device__ __forceinline__ bool has_byte(uint64 word, uint32 value) {
  const uint64 ones = 0x0101010101010101ull;
  const uint64 x = word ^ (ones * value);
  return ((x - ones) & ~x & (ones << 7)) != 0;
}

// The moves of a tree, and the sums of a thread.
struct Moves {
  bool prune, grow;
  uint32 prune_right, prune_left, grow_left, grow_right;
  int split;
  const uint8* x;   // [n]
  const uint16* half_w;  // [C, n], null if in single precision
  const float* w;        // [C, n]
  int64 n;
  uint32 count[2];
  float sum[2][NUM_WEIGHTS];

  __device__ __forceinline__ bool involve(uint64 leaves) const {
    return (prune && has_byte(leaves, prune_right)) ||
           (grow && (has_byte(leaves, grow_left) || has_byte(leaves, grow_right)));
  }

  // Return the new leaf of datapoint i.
  __device__ __forceinline__ uint32 apply(int64 i, uint32 leaf) {
    if (prune && leaf == prune_right) leaf = prune_left;
    if (grow && (leaf == grow_left || leaf == grow_right)) {
      if (leaf == grow_left && x[i] >= split) leaf = grow_right;
      const bool right = leaf == grow_right;
      count[0] += !right;
      count[1] += right;
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        const int64 j = c * n + i;
        const float wi = half_w ? half_to_float(half_w[j]) : w[j];
        sum[0][c] += right ? 0.0f : wi;
        sum[1][c] += right ? wi : 0.0f;
      }
    }
    return leaf;
  }

  __device__ __forceinline__ void apply(int64 i, uint8* leaves) {
    const uint32 leaf = leaves[i], new_leaf = apply(i, leaf);
    if (new_leaf != leaf) leaves[i] = uint8(new_leaf);
  }
};

template <class T>
__device__ __forceinline__ T warp_sum(T x) {
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

extern "C" __global__ void update_leaf_indices(
    // [trees, n], updated in place
    uint8* leaf_indices,
    // [x_rows, p, n]
    const uint8* X,
    // [trees, NUM_MOVE_TERMS]: 1 if there is a pending prune plus 2 if the move
    // is a grow; right and left child of the prune; left and right child of the
    // grow, its variable and split
    const int* moves,
    // [w_rows, C, n], in half or single precision
    const void* weights,
    // [trees, 2], output, initially 0: datapoints in the left and right child of
    // the grow
    uint32* counts,
    // [trees, C, 2], output, initially 0: sum of the weights, likewise
    float* sums,
    const Sizes* sizes) {
  const Sizes s = *sizes;
  const int64 tree = blockIdx.x / s.blocks_per_tree;  // across rows
  const int chunk = blockIdx.x % s.blocks_per_tree;
  const int threads = blockDim.x, thread = threadIdx.x;
  const int* move = moves + tree * NUM_MOVE_TERMS;
  if (!move[FLAGS]) return;

  const int row = int(tree / s.trees);
  const int64 x_row = row / (s.rows / s.x_rows), w_row = row / (s.rows / s.w_rows);
  const int64 n = s.n;
  Moves m;
  m.prune = move[FLAGS] & 1;
  m.grow = move[FLAGS] & 2;
  m.prune_right = uint8(move[PRUNE_RIGHT]);
  m.prune_left = uint8(move[PRUNE_LEFT]);
  m.grow_left = uint8(move[GROW_LEFT]);
  m.grow_right = uint8(move[GROW_RIGHT]);
  m.split = move[GROW_SPLIT];
  m.x = X + (x_row * s.p + move[GROW_VAR]) * n;
  const int64 w_start = w_row * C * n;
  m.half_w = s.half_weights ? static_cast<const uint16*>(weights) + w_start : nullptr;
  m.w = static_cast<const float*>(weights) + w_start;
  m.n = n;
  for (int side = 0; side < 2; ++side) {
    m.count[side] = 0;
    for (int c = 0; c < NUM_WEIGHTS; ++c) m.sum[side][c] = 0.0f;
  }

  // the first threads take care of the datapoints before the first aligned word
  uint8* leaves = leaf_indices + tree * n;
  const int64 head = min(-reinterpret_cast<int64>(leaves) & 7, n);
  if (chunk == 0 && thread < head) m.apply(thread, leaves);

  const int64 begin = min(head + int64(chunk) * s.items_per_block, n);
  const int64 end = min(begin + s.items_per_block, n);
  const int64 stride = 8 * threads;
  for (int64 i = begin + 8 * thread; i < end; i += UNROLL * stride) {
    // load many words before using them for the loads to overlap
    uint64 words[UNROLL];
    for (int u = 0; u < UNROLL; ++u) {
      const int64 j = i + u * stride;
      words[u] = j + 8 <= end ? *reinterpret_cast<const uint64*>(leaves + j) : 0;
    }
    for (int u = 0; u < UNROLL; ++u) {
      const int64 j = i + u * stride;
      if (j + 8 > end) {
        for (int64 l = j; l < end; ++l) m.apply(l, leaves);
      } else if (m.involve(words[u])) {
        uint64 word = 0;
        for (int b = 0; b < 8; ++b)
          word |= uint64(m.apply(j + b, uint32(words[u] >> (8 * b)) & 0xffu)) << (8 * b);
        if (word != words[u]) *reinterpret_cast<uint64*>(leaves + j) = word;
      }
    }
  }

  if (!m.grow) return;
  #pragma unroll
  for (int side = 0; side < 2; ++side) {
    const uint32 count = warp_sum(m.count[side]);
    if (thread % 32 == 0 && count) atomicAdd(&counts[tree * 2 + side], count);
    #pragma unroll
    for (int c = 0; c < C; ++c) {
      const float sum = warp_sum(m.sum[side][c]);
      if (thread % 32 == 0 && sum != 0.0f)
        atomicAdd(&sums[(tree * C + c) * 2 + side], sum);
    }
  }
}
