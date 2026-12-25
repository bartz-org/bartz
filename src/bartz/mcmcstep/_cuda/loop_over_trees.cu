/* bartz/src/bartz/mcmcstep/_cuda/loop_over_trees.cu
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

// The loop over trees of the MCMC step, for all the trees in one launch. See
// `launch_loop_over_trees` in `_wrappers.py` for the launch.
//
// The datapoints are split between blocks of threads. For each tree, a block
//
//   1. passes over its datapoints, which updates the residuals with the change
//      in the leaves of the previous tree and at once sums them in the leaves of
//      this one, in a histogram in shared memory;
//   2. adds its histogram to the one in global memory, and waits for the other
//      blocks to do the same, spinning on a counter;
//   3. accepts or rejects the move and samples the leaves, repeating the same
//      calculation as the other blocks.
//
// All the blocks have to be on the GPU at the same time, else they would wait
// forever for the ones queued.
//
// Compile with K = number of components of the response, and WEIGHTS = 0 without
// weights on the datapoints, 1 with a scalar weight per datapoint, 2 with a
// [K, K] matrix of weights per datapoint.

#include "builtins.h"

typedef unsigned char uint8;
typedef unsigned short uint16;
typedef unsigned int uint32;
typedef long long int64;
typedef unsigned long long uint64;

// The arrays have a leading axis `rows`, omitted in the comments, for
// independent problems, i.e., the chains. The weights have `w_rows` rows, each
// for as many consecutive rows of the others.
struct Sizes {
  int n, rows, trees, leaves, w_rows;
  int blocks_per_row, items_per_block;
  int col_shift;  // log2 of the columns of the histogram
  int half_leaves, half_weights;  // whether they are stored in half precision
};

constexpr int KK = K * K;
constexpr int NUM_UNITS = 3 * K + KK;
constexpr int NUM_LEAF_TERMS = KK + 3 * K;
constexpr int NUM_TREE_SCALARS = 7;
constexpr int NUM_TREE_TERMS = NUM_TREE_SCALARS + 4 * KK + 3 * K;

// The scalars at the start of the terms of a tree.
enum TreeScalar {
  LOG_SQRT_TERM, LOG_TRANS_PRIOR_RATIO, LOGU, GROW, ALLOWED, LEFT, RIGHT
};

__device__ __forceinline__ float half_to_float(uint16 x) {
  float y;
  asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
  return y;
}

__device__ __forceinline__ uint16 float_to_half(float x) {
  uint16 y;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x));
  return y;
}

// Load 4 aligned floats at once. In assembly because clang would merge it with
// the unaligned loads in `load8`, splitting it.
__device__ __forceinline__ void load4(const float* p, float* v) {
  const auto* global = (const __attribute__((address_space(1))) float4*)p;
  asm("ld.global.v4.f32 {%0, %1, %2, %3}, %4;"
      : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "m"(*global));
}

// Load 8 floats, with vector loads if aligned.
__device__ __forceinline__ void load8(const float* p, float* v) {
  if ((reinterpret_cast<uint64>(p) & 15) == 0) {
    load4(p, v);
    load4(p + 4, v + 4);
  } else {
    for (int j = 0; j < 8; ++j) v[j] = p[j];
  }
}

// Store 8 floats, with vector stores if aligned.
__device__ __forceinline__ void store8(float* p, const float* v) {
  if ((reinterpret_cast<uint64>(p) & 15) == 0) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
  } else {
    for (int j = 0; j < 8; ++j) p[j] = v[j];
  }
}

// Load 8 bytes from the aligned words they span.
__device__ __forceinline__ uint64 load_word(const void* p) {
  const uint64 address = reinterpret_cast<uint64>(p);
  const uint32 shift = uint32(address & 7) * 8;
  const uint64* words = reinterpret_cast<const uint64*>(address - (address & 7));
  const uint64 x = words[0];
  return shift ? (x >> shift) | (words[1] << (64 - shift)) : x;
}

__device__ __forceinline__ void load8(const uint8* p, uint32* v) {
  const uint64 x = load_word(p);
  for (int j = 0; j < 8; ++j) v[j] = uint32(x >> (8 * j)) & 0xffu;
}

__device__ __forceinline__ void load8(const uint16* p, float* v) {
  for (int h = 0; h < 8; h += 4) {
    const uint64 x = load_word(p + h);
    for (int j = 0; j < 4; ++j) v[h + j] = half_to_float(uint16(x >> (16 * j)));
  }
}

// The weights, in half or single precision.
struct Weights {
  const uint16* half;   // null if in single precision
  const float* single;

  __device__ __forceinline__ Weights(const void* data, bool is_half, int64 offset)
      : half(is_half ? static_cast<const uint16*>(data) + offset : nullptr),
        single(static_cast<const float*>(data) + offset) {}

  __device__ __forceinline__ float operator[](int64 i) const {
    return half ? half_to_float(half[i]) : single[i];
  }

  __device__ __forceinline__ void load8(int64 i, float* v) const {
    if (half) ::load8(half + i, v);
    else ::load8(single + i, v);
  }
};

// y <- L^-1 y, with L lower triangular [K, K].
__device__ __forceinline__ void solve_lower(const float* L, float* y) {
  for (int i = 0; i < K; ++i) {
    float s = y[i];
    #pragma unroll
    for (int j = 0; j < i; ++j) s -= L[i * K + j] * y[j];
    y[i] = s / L[i * K + i];
  }
}

// y <- L^-T y
__device__ __forceinline__ void solve_lower_transposed(const float* L, float* y) {
  for (int i = K - 1; i >= 0; --i) {
    float s = y[i];
    for (int j = i + 1; j < K; ++j) s -= L[j * K + i] * y[j];
    y[i] = s / L[i * K + i];
  }
}

// The value of a leaf given its sum of residuals `r` [K]. `factor` [K, K] is the
// Cholesky factor of the posterior precision if WEIGHTS is 2, else the matrix that
// takes the sum to the posterior mean.
__device__ __forceinline__ void sample_leaf(const float* factor, const float* centered,
                                            const float* r, float* value) {
  if (WEIGHTS == 2) {
    for (int c = 0; c < K; ++c) value[c] = r[c];
    solve_lower(factor, value);
    solve_lower_transposed(factor, value);
    for (int c = 0; c < K; ++c) value[c] += centered[c];
  } else {
    for (int c = 0; c < K; ++c) {
      float s = 0.0f;
      for (int d = 0; d < K; ++d) s += factor[c * K + d] * r[d];
      value[c] = s + centered[c];
    }
  }
}

// Sums of a thread for the leaf of the last datapoints it visited, to visit the
// histogram once per run of datapoints in the same leaf.
struct LeafSum {
  float* column;  // of the histogram
  int col_shift;
  uint32 leaf;
  float sum[K];

  __device__ __forceinline__ LeafSum(float* column, int col_shift)
      : column(column), col_shift(col_shift), leaf(0) {
    for (int c = 0; c < K; ++c) sum[c] = 0.0f;
  }

  __device__ __forceinline__ void flush() {
    for (int c = 0; c < K; ++c) {
      if (sum[c] != 0.0f) atomicAdd(&column[(leaf * K + c) << col_shift], sum[c]);
      sum[c] = 0.0f;
    }
  }

  __device__ __forceinline__ void add(uint32 new_leaf, const float* value) {
    if (new_leaf != leaf) {
      flush();
      leaf = new_leaf;
    }
    for (int c = 0; c < K; ++c) sum[c] += value[c];
  }
};

// The data visited by a pass, and the datapoints assigned to a thread.
struct Pass {
  float* resid;          // [K, n]
  Weights w;             // [n] or [K, K, n]
  const float* delta;    // [leaves, K], change of the residuals
  const float* eci;      // [K, K], precision of the error
  const float* units;    // [K], units of the residuals
  int64 n;
  int64 head;            // the thread visits 0, ..., head - 1, then
  int64 begin, end;      // begin + stride * i + (0, ..., 7)
  int64 stride;

  // Residual j, updated with the leaves of `previous`, summed in the ones of
  // `current`.
  template <bool Update, bool Reduce>
  __device__ __forceinline__ void visit(int64 j, const uint8* previous,
                                        const uint8* current, LeafSum& sum) const {
    float x[K], v[K];
    for (int c = 0; c < K; ++c) {
      x[c] = resid[c * n + j];
      if (Update) {
        x[c] += delta[previous[j] * K + c];
        resid[c * n + j] = x[c];
      }
    }
    if (!Reduce) return;
    #pragma unroll
    for (int c = 0; c < K; ++c) {
      if (WEIGHTS == 2) {
        v[c] = 0.0f;
        for (int d = 0; d < K; ++d)
          v[c] += eci[c * K + d] * w[(c * K + d) * n + j] * units[d] * x[d];
      } else {
        v[c] = WEIGHTS == 1 ? x[c] * w[j] : x[c];
      }
    }
    sum.add(current[j], v);
  }

  // The same for the datapoints j, ..., j + 7.
  template <bool Update, bool Reduce>
  __device__ __forceinline__ void visit8(int64 j, const uint8* previous,
                                         const uint8* current, LeafSum& sum) const {
    float x[K][8], v[K][8];
    uint32 leaf[8], previous_leaf[8];
    for (int c = 0; c < K; ++c) load8(resid + c * n + j, x[c]);
    if (Reduce) load8(current + j, leaf);
    if (Update) {
      load8(previous + j, previous_leaf);
      for (int i = 0; i < 8; ++i)
        for (int c = 0; c < K; ++c) x[c][i] += delta[previous_leaf[i] * K + c];
      for (int c = 0; c < K; ++c) store8(resid + c * n + j, x[c]);
    }
    if (!Reduce) return;
    if (WEIGHTS == 2) {
      #pragma unroll
      for (int c = 0; c < K; ++c) {
        for (int i = 0; i < 8; ++i) v[c][i] = 0.0f;
        #pragma unroll
        for (int d = 0; d < K; ++d) {
          float wi[8];
          w.load8((c * K + d) * n + j, wi);
          const float scale = eci[c * K + d] * units[d];
          for (int i = 0; i < 8; ++i) v[c][i] += scale * wi[i] * x[d][i];
        }
      }
    } else {
      float wi[8];
      if (WEIGHTS == 1) w.load8(j, wi);
      for (int c = 0; c < K; ++c)
        for (int i = 0; i < 8; ++i) v[c][i] = WEIGHTS == 1 ? x[c][i] * wi[i] : x[c][i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float vi[K];
      for (int c = 0; c < K; ++c) vi[c] = v[c][i];
      sum.add(leaf[i], vi);
    }
  }

  template <bool Update, bool Reduce>
  __device__ __forceinline__ void run(const uint8* previous, const uint8* current,
                                      LeafSum sum) const {
    for (int64 j = 0; j < head; ++j) visit<Update, Reduce>(j, previous, current, sum);
    int64 j = begin;
    for (; j + 8 <= end; j += stride)
      visit8<Update, Reduce>(j, previous, current, sum);
    for (; j < end; ++j) visit<Update, Reduce>(j, previous, current, sum);
    if (Reduce) sum.flush();
  }
};

extern "C" __global__ void loop_over_trees(
    // [K, n], updated in place
    float* resid_rows,
    // [trees, n]
    const uint8* leaf_indices,
    // [trees], the order in which to visit the trees; all the other arrays with
    // an axis for the trees but `leaf_indices` are sorted in this order
    const uint32* order,
    // [], how many trees to visit
    const int* used_trees,
    // [trees, NUM_TREE_TERMS]: see `TreeScalar`, where LEFT and RIGHT are the
    // indices of the leaves involved in the move, out of bounds if there is no
    // move; the matrices of the likelihood ratio for the left, right and parent
    // node [3, K, K]; the terms to add to the sums in the left and right node
    // [2, K]; the `sample_leaf` factor [K, K] and centered value [K] of the parent
    const float* tree_terms,
    // [trees, leaves, NUM_LEAF_TERMS]: term to add to the sum [K], `sample_leaf`
    // factor [K, K] and centered value [K], current value in data units [K]
    const float* leaf_terms,
    // [NUM_UNITS]: unit of the residuals [K], of the leaves [K], quantum of the
    // leaves in their unit or 0 to not quantize [K], precision of the error
    // [K, K], used only if WEIGHTS is 2
    const float* units_rows,
    // [w_rows, n] or [w_rows, K, K, n], in half or single precision
    const void* w_rows,
    // [trees, K, leaves], output, initially 0, rounded to the storage precision
    float* leaf_out,
    // [trees, 3], output, initially 0: whether the move was accepted, whether
    // to prune, logarithm of the likelihood ratio
    float* move_out,
    // [trees, leaves, K], initially 0
    float* global_sums,
    // [trees], initially 0, how many blocks have added to `global_sums`
    int* arrived,
    const Sizes* sizes) {
  extern __shared__ __align__(8) unsigned char shared_memory[];

  const Sizes s = *sizes;
  const int L = s.leaves, LK = L * K;
  const int threads = blockDim.x, thread = threadIdx.x;
  const int warps = threads / 32, warp = thread / 32, lane = thread % 32;
  const int columns = 1 << s.col_shift;
  const int row = blockIdx.x / s.blocks_per_row;
  const int chunk = blockIdx.x % s.blocks_per_row;
  const bool alone = s.blocks_per_row == 1;
  const int64 n = s.n, first_tree = int64(row) * s.trees;

  float* histogram = reinterpret_cast<float*>(shared_memory);  // [LK, columns]
  float* delta = histogram + (LK << s.col_shift);              // [L, K]
  float* sums = delta + LK;                                    // [L, K]
  float* units = sums + LK;                                    // [NUM_UNITS]
  float* nodes = units + NUM_UNITS;  // [4, K]: left, right, parent, parent value
  float* prune = nodes + 4 * K;      // []
  const float *resid_unit = units, *leaf_unit = units + K, *quantum = units + 2 * K;

  for (int b = thread; b < LK << s.col_shift; b += threads) histogram[b] = 0.0f;
  for (int b = thread; b < NUM_UNITS; b += threads)
    units[b] = units_rows[int64(row) * NUM_UNITS + b];

  // the chunks are shifted to have the first component of the residuals aligned,
  // with the first thread taking care of the start
  float* resid = resid_rows + row * K * n;
  const int64 shift = min((-reinterpret_cast<int64>(resid) & 15) / 4, n);
  const int64 chunk_begin = min(int64(chunk) * s.items_per_block + shift, n);
  const int w_row = row / (s.rows / s.w_rows);
  const Pass pass = {
      resid,
      Weights(w_rows, s.half_weights, w_row * (WEIGHTS == 2 ? KK : 1) * n),
      delta,
      units + 3 * K,
      resid_unit,
      n,
      chunk == 0 && thread == 0 ? shift : 0,
      chunk_begin + 8 * thread,
      min(chunk_begin + s.items_per_block, n),
      8 * threads,
  };
  const LeafSum no_sum(histogram + (lane & (columns - 1)), s.col_shift);
  const uint8* previous = nullptr;
  __syncthreads();

  const int used = max(0, min(used_trees[row], s.trees));
  for (int t = 0; t < used; ++t) {
    const int64 tree = first_tree + t;
    const uint8* current = leaf_indices + (first_tree + order[tree]) * n;

    // sum the residuals in each leaf
    if (t == 0) pass.run<false, true>(previous, current, no_sum);
    else pass.run<true, true>(previous, current, no_sum);
    __syncthreads();

    // sum the columns of the histogram, and clear it for the next tree
    for (int b = warp; b < LK; b += warps) {
      float h = 0.0f;
      if (lane < columns) {
        h = histogram[(b << s.col_shift) + lane];
        histogram[(b << s.col_shift) + lane] = 0.0f;
      }
      for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
      if (lane == 0) sums[b] = h;
    }
    __syncthreads();

    // sum across blocks
    const float* total = sums;
    if (!alone) {
      float* global = global_sums + tree * LK;
      for (int b = thread; b < LK; b += threads)
        if (sums[b] != 0.0f) atomicAdd(&global[b], sums[b]);
      __syncthreads();
      if (thread == 0) {
        __threadfence();
        atomicAdd(&arrived[tree], 1);
        const volatile int* count = &arrived[tree];
        while (*count < s.blocks_per_row) {}
        __threadfence();
      }
      __syncthreads();
      total = global;
    }

    // accept or reject the move, and sample the value of the parent as a leaf
    const float* scalars = tree_terms + tree * NUM_TREE_TERMS;
    const int left = int(scalars[LEFT]), right = int(scalars[RIGHT]);
    if (thread == 0) {
      const float* lrt = scalars + NUM_TREE_SCALARS;
      const float* offset = lrt + 3 * KK;
      const float* factor = offset + 2 * K;
      const float* centered = factor + KK;
      for (int c = 0; c < K; ++c) {
        // the unit is already in the weighted residuals if WEIGHTS is 2
        const float unit = WEIGHTS == 2 ? 1.0f : resid_unit[c];
        nodes[c] = total[min(left, L - 1) * K + c] * unit + offset[c];
        nodes[K + c] = total[min(right, L - 1) * K + c] * unit + offset[K + c];
        nodes[2 * K + c] = nodes[c] + nodes[K + c];
      }
      float* value = nodes + 3 * K;
      float quad[3];
      for (int m = 0; m < 3; ++m) {
        const float* r = nodes + m * K;
        const float* M = lrt + m * KK;
        quad[m] = 0.0f;
        if (WEIGHTS == 2) {
          for (int c = 0; c < K; ++c) value[c] = r[c];
          solve_lower(M, value);
          for (int c = 0; c < K; ++c) quad[m] += value[c] * value[c];
        } else {
          for (int c = 0; c < K; ++c) {
            float mr = 0.0f;
            for (int d = 0; d < K; ++d) mr += M[c * K + d] * r[d];
            quad[m] += r[c] * mr;
          }
        }
      }
      const float log_lk_ratio =
          scalars[LOG_SQRT_TERM] + 0.5f * (quad[0] + quad[1] - quad[2]);
      const bool grow = scalars[GROW] != 0.0f;
      float log_ratio = scalars[LOG_TRANS_PRIOR_RATIO] + log_lk_ratio;
      if (!grow) log_ratio = -log_ratio;
      const bool accept = scalars[ALLOWED] != 0.0f && scalars[LOGU] <= log_ratio;
      *prune = accept != grow;
      sample_leaf(factor, centered, nodes + 2 * K, value);
      if (chunk == 0) {
        move_out[tree * 3] = accept;
        move_out[tree * 3 + 1] = *prune;
        move_out[tree * 3 + 2] = log_lk_ratio;
      }
    }
    __syncthreads();

    // sample the leaves, and get the change in the residuals
    for (int b = thread; b < L; b += threads) {
      const float* offset = leaf_terms + (tree * L + b) * NUM_LEAF_TERMS;
      const float* factor = offset + K;
      const float* centered = factor + KK;
      const float* old = centered + K;
      const bool merged = *prune != 0.0f && (b == left || b == right);
      float r[K], value[K];
      for (int c = 0; c < K; ++c)
        r[c] = total[b * K + c] * (WEIGHTS == 2 ? 1.0f : resid_unit[c]) + offset[c];
      sample_leaf(factor, centered, r, value);
      for (int c = 0; c < K; ++c) {
        float v = (merged ? nodes[3 * K + c] : value[c]) / leaf_unit[c];
        if (quantum[c] > 0.0f) v = rintf(v / quantum[c]) * quantum[c];
        if (s.half_leaves) v = half_to_float(float_to_half(v));
        if (chunk == 0) leaf_out[(tree * K + c) * L + b] = v;
        delta[b * K + c] = (old[c] - leaf_unit[c] * v) * (1.0f / resid_unit[c]);
      }
    }
    __syncthreads();
    previous = current;
  }

  // update the residuals with the last tree
  if (used > 0) pass.run<true, false>(previous, nullptr, no_sum);
}
