/* bartz/src/bartz/mcmcstep/_cuda/src/kernels.h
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

// C API of the bartz CUDA kernels. All pointers are device pointers.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Arguments of bartz_grow. All arrays have a leading [rows] axis.
typedef struct BartzGrowArgs {
  int64_t n;
  int rows, trees;
  int x_rows, p;                         // x is [x_rows, p, n], x_rows 1 or rows
  int blocks_per_tree, items_per_block;  // set by the launcher
  void* idx;             // [trees, n], updated in place
  const void* x;         // predictors
  // [trees, 8]: flags (1 pending prune, 2 grow), right and left child of the
  // prune, left and right child of the grow, its predictor and split
  const int32_t* terms;
  uint32_t* count;       // [trees]: datapoints in the right child of the grow
  // Optional weights of the datapoints, [w_rows, wcomps, n] (w_rows 1 or
  // rows), float32 or (w_f16) float16; their sums over the datapoints in the
  // left and right child of each grow go in psum [trees, 2, wcomps].
  const void* w;
  int wcomps, w_rows, w_f16;
  float* psum;
} BartzGrowArgs;

// The update of the leaf indices of the parallel stage of a BART MCMC step,
// for all trees, in one kernel.
int bartz_grow(void* stream, const BartzGrowArgs* args, int idx_bytes,
                   int x_bytes);

// Arguments of bartz_gsweep. All arrays have a leading [rows] axis but
// the weights, which have [w_rows], 1 or rows.
typedef struct BartzGSweepArgs {
  int64_t n;
  int rows, trees, leaves;
  int k;         // components of the response
  int wmode;     // weights: 0 none, 1 [n], 2 [k, k, n]
  int w_rows;
  int het;       // the matrix terms are Cholesky factors of precisions
  int leaf_f16;  // round the leaves to float16
  int blocks_per_row, items_per_block, col_shift;  // set by the launcher
  const void* resid_in;  // [k, n], float32 or float16
  void* resid;           // output, may alias resid_in
  const void* idx;       // [trees, n]
  const void* w;         // float32 or float16
  const uint32_t* tree_index;  // [trees], the trees in scan order
  const int32_t* used;   // [1], how many trees to visit
  // [trees, 16 + 4 k^2 + 3 k]: log sqrt term, log transition-prior ratio,
  // log uniform, grow, allowed, left and right leaf to gather from and to set
  // (or -1), padding to 16; matrix terms of the likelihood of the left,
  // right and parent node [3, k, k]; offsets of the left and right sums
  // [2, k]; posterior matrix term [k, k] and centered value [k] of the parent
  const float* tree_terms;
  // [trees, leaves, k^2 + 3 k]: offset of the sums [k], posterior matrix
  // term [k, k], centered value [k], current leaf value in data units [k]
  const float* leaf_terms;
  // [3 k + k^2]: resid_unit, leaf_unit, leaf quantum or 0, error precision
  const float* units;
  float* leaf_out;   // [trees, k, leaves], leaf storage units
  float* flags_out;  // [trees, 8]: acc, to_prune, log_lk_ratio
  float* sums;       // [trees, leaves, k], scratch
  int* arrive;       // [trees], scratch
} BartzGSweepArgs;

// The sequential stage of a BART MCMC step for any model, in one kernel.
// Without weights w_bytes is ignored.
int bartz_gsweep(void* stream, const BartzGSweepArgs* args,
                     int idx_bytes, int resid_bytes, int w_bytes);

// Copy `bytes` on the device, unless `dst == src`.
int bartz_copy(void* stream, void* dst, const void* src, size_t bytes);

#ifdef __cplusplus
}
#endif
