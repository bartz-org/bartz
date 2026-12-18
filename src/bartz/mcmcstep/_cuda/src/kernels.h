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

// out[r, b] = sum_i vals[r, i] * (idx[r, i] == b)
int bartz_sum(void* stream, const float* vals, const void* idx,
                  int idx_bytes, float* out, int64_t rows, int64_t n,
                  int nbins, int mode, int items_per_thread);

// out[r, b] = sum_i (idx[r, i] == b)
int bartz_count(void* stream, const void* idx, int idx_bytes,
                    uint32_t* out, int64_t rows, int64_t n, int nbins,
                    int mode, int items_per_thread);

// resid_out[r, i] = resid[r, i] + delta_prev[r, idx_prev[r, i]]
// out[r, b] = sum_i resid_out[r, i] * (idx[r, i] == b)
// If t_cur is not null, idx and idx_prev are the same [rows, trees, n] array
// family and row r uses the slabs t_cur[r] and t_prev[r] (t_bytes wide
// unsigned integers, read on device).
int bartz_update_sum(void* stream, const float* resid, const void* idx,
                         const void* idx_prev, const float* delta_prev,
                         int idx_bytes, float* resid_out, float* out,
                         int64_t rows, int64_t n, int nbins, int mode,
                         int items_per_thread, int64_t trees,
                         const void* t_cur, const void* t_prev, int t_bytes);

// Arguments of bartz_sweep. All arrays have a leading [rows] axis.
typedef struct BartzSweepArgs {
  int64_t n;
  int rows, trees, leaves;
  int blocks_per_row, items_per_block;  // set by the launcher
  int wide;      // vector loads, set by the launcher
  int col_shift;  // log2 of the histogram columns, set by the launcher
  int leaf_f16;  // round the leaves to float16 precision
  int fused;     // apply the moves to the leaf indices, derive the terms
  int x_rows, p;               // fused: x is [x_rows, p, n], x_rows 1 or rows
  const float* resid_in;       // [n]
  float* resid;                // [n], output
  void* idx;                   // [trees, n], storage order; fused: in place
  const void* x;               // fused: predictors
  const uint32_t* tree_index;  // [trees], scan order -> storage order
  // [trees, 16]: log_sqrt_term, log_trans_prior_ratio, logu, grow, allowed,
  // the 3 likelihood ratio terms, the left and right leaf to gather from and
  // (or -1) to set, their offsets, mean_factor and centered leaf of the parent.
  // fused: transition and prior ratio but for the probability of proposing a
  // prune in the inverse move, logu, standard normal of the parent, count (bits
  // of a uint32) and previous leaf of the left and right leaf to gather from
  const float* tree_terms;
  // [trees, leaves, 4]: offset (prec * previous leaf), mean_factor, centered
  // leaf, previous leaf in data units.
  // fused: count (bits of a uint32), standard normal, previous leaf
  const float* leaf_terms;
  // fused, [trees, 16]: flags (1 pending prune, 2 grow, 4 allowed, 8 16 32
  // left, right and parent affluent but for the datapoint thresholds), right
  // and left child of the pending prune, left and right child of the grow,
  // its predictor and split, cached counts of the left and right leaf, number
  // of growable leaves, left and right leaf to gather from and (or -1) to set
  const int32_t* move_terms;
  // [8]: resid_unit, leaf_unit, leaf quantum or 0; fused: error precision,
  // leaf prior precision, min points per decision node and per leaf
  const float* units;
  float* leaf_out;     // [trees, leaves], leaf storage units
  // [trees, 8]: acc, to_prune, log_lk_ratio; fused: allowed,
  // log_trans_prior_ratio, left, right and parent affluent
  float* flags_out;
  uint32_t* counts_out;  // fused, [trees, 3]: points in left, right, parent
  float* sums;         // [trees, leaves], scratch
  int* arrive;         // [trees], scratch
  uint32_t* gcount;    // fused, [trees], scratch
  // data sharded across devices, see BartzGSweepArgs; not if fused
  int ndev, dev, box_stride;
  float* box;
  uint64_t* inbox[16];
  uint64_t* relay;
} BartzSweepArgs;

// The sequential stage of a BART MCMC step, for all trees, in one kernel.
// mode 9 skips the kernel (for timing); items_per_thread and threads tune
// the launch, 0 for automatic.
int bartz_sweep(void* stream, const BartzSweepArgs* args,
                    int idx_bytes, int x_bytes, int mode, int items_per_thread,
                    int threads);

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
                   int x_bytes, int items_per_thread);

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
  // data sharded across devices: the kernels of the devices exchange the sums
  // of each tree through the inboxes, see box.cuh
  int ndev, dev, box_stride;  // devices if > 1, index of this one, flags per row
  float* box;  // flags [rows, box_stride]
  uint64_t* inbox[16];  // of each device [rows, 2, ndev, leaves * k]
  uint64_t* relay;  // if the inboxes are host memory: device memory, same shape
} BartzGSweepArgs;

// Like bartz_gsweep on one of the `ndev` devices the data is sharded
// across. The calls on the devices have to run at the same time, on different
// threads, with the same `key` (2 words) in device memory to pair them, and
// `dev` pointing to the index of the device. Blocks until done.
int bartz_sweep_shard(void* stream, const BartzSweepArgs* args,
                          int idx_bytes, int mode, int ipt, int threads,
                          int ndev, const int32_t* dev, const uint32_t* key);
int bartz_gsweep_shard(void* stream, const BartzGSweepArgs* args,
                           int idx_bytes, int resid_bytes, int w_bytes, int ipt,
                           int threads, int ndev, const int32_t* dev,
                           const uint32_t* key);

// The sequential stage of a BART MCMC step for any model, in one kernel.
// Without weights w_bytes is ignored.
int bartz_gsweep(void* stream, const BartzGSweepArgs* args,
                     int idx_bytes, int resid_bytes, int w_bytes,
                     int items_per_thread, int threads);

// Arguments of bartz_pre. The arrays with a [rows] axis are per chain,
// the others are shared.
typedef struct BartzDataArgs {
  int y_rows, err_rows, inv_rows;  // 1 or rows
  int64_t n;
  int rows, k;
  int kb;         // binary components
  int do_z;       // sample the latent variable, else only reduce
  int inv_bytes;  // 0 without inverse error scales, else 2 or 4
  int inv_comps;  // 1 or k
  int err_comps;  // 1 or k
  int blocks_per_row, items_per_block;  // set by the launcher
  const void* resid_in;  // [rows, k, n], float32 or float16
  void* resid;           // output if do_z, may alias resid_in
  const float* z_in;     // [rows, kb, n]
  float* z;              // output, may alias z_in
  const float* y;        // [k, n]
  const void* inv;       // [inv_comps, n]
  const float* err;      // [err_comps, n] or null
  const int32_t* bidx;   // [kb], the binary components
  // [rows, 3 k]: least |resid| that counts in the mean square, resid_unit,
  // inv_sdev_unit
  const float* par;
  const uint32_t* key;   // [rows, 2], threefry key
  float* ms;             // [rows, k], sum of the squared residuals that count
} BartzDataArgs;

// The pass over the data that opens a BART MCMC step: the sum of squares of
// the residuals and the update of the latent variable of binary regression.
int bartz_pre(void* stream, const BartzDataArgs* args, int resid_bytes);

typedef struct BartzCovArgs {
  int inv_rows;  // 1 or rows
  int64_t n;
  int rows, k;
  int full;       // out is [rows, k, k], else the diagonal [rows, k]
  int inv_bytes, inv_comps;
  int blocks_per_row, items_per_block;  // set by the launcher
  const void* resid;  // [rows, k, n]
  const void* inv;    // [inv_comps, n]
  float* out;
} BartzCovArgs;

// The second moments of the residuals times the inverse error scales.
int bartz_cov(void* stream, const BartzCovArgs* args, int resid_bytes);

typedef struct BartzProposeArgs {
  int ms_rows, bl_rows, ppg_rows;  // 1 or rows
  int ppg_size;
  int rows, trees;
  int leaves;  // nodes in the heap of a tree
  int p;       // predictors
  int q;       // blocked predictors
  int var_bytes, split_bytes, max_split_bytes, blocked_bytes;
  const void* var_tree;      // [rows, trees, leaves]
  void* var_out;             // output, a copy of var_tree with the move applied
  const void* split_tree;    // [rows, trees, leaves]
  const uint8_t* affluence;  // [rows, trees, leaves]
  const void* max_split;     // [p]
  const void* blocked;       // [q], sorted and distinct
  const float* ppg;          // [leaves], weights to pick the leaf to grow
  const int32_t* used;       // [rows], trees in use
  const uint32_t* key;       // [rows, 2]
  int whole_key;             // the key is the one of the step on the trees
  const uint8_t* to_prune;   // [rows, trees], prunes pending from the last step
  const int32_t* move_node;  // [rows, trees], their nodes
  int32_t* gterms;           // [rows, trees, 8], terms of bartz_grow
  // [rows, trees, 13]: allowed, grow, num_growable, lrt_nodes [3], lr_leaves
  // [2], grow_var, grow_split, lrt_growable [3]
  int32_t* imoves;
  float* fmoves;  // [rows, trees, 2]: partial_ratio, logu
  // variable selection: log_s [ls_rows, p], or null; table is work,
  // [rows, trows * (cols + 2)]
  int ls_rows, trows, cols;
  const float* log_s;
  float* table;
} BartzProposeArgs;

// Propose a move for each tree, like bartz's propose_moves.
int bartz_propose(void* stream, const BartzProposeArgs* args);

// Arguments of bartz_terms. Arrays have a leading [rows] axis unless
// marked as common.
typedef struct BartzTermsArgs {
  int pn_size;  // p_nonterminal, mdn, mpl, the units and quant are per row
  int rows, trees, leaves, k;
  int mv;           // the response has a components axis
  int het;          // precisions per leaf are [k, k]
  int has_w;        // there are precision scales (prec, psum, mprec)
  int comps;        // components of a precision
  int has_count;    // there are counts (count, right_count)
  int one_bin;      // derive the precision of the child with more datapoints
  int has_mdn, has_mpl;
  int random_scan;
  int has_quant, nmant;
  int scalar;       // lay out the terms for bartz_sweep
  int leaf_bytes;
  int su_size, lu_size, ru_size, res_size;
  const int32_t* imoves;       // [trees, 13], see BartzProposeArgs
  const float* fmoves;         // [trees, 2]
  const uint8_t* to_prune;     // [trees]
  const int32_t* move_node;    // [trees]
  uint32_t* count;             // [trees, leaves], updated in place
  const uint32_t* right_count; // [trees]
  float* prec;                 // [trees, comps, leaves], updated in place
  const float* psum;           // [trees, 2, comps]
  const void* leaf_tree;       // [trees, k, leaves]
  const float* p_nonterminal;  // common, [2 leaves]
  const int32_t* mdn;          // common, min points per decision node
  const int32_t* mpl;          // common, min points per leaf
  const float* eci;            // error precision, [k, k] or (not mv) scalar
  const float* sdev_unit;      // common, [su_size]
  const float* lp;             // prior precision of the sum of trees, like eci
  const int32_t* used;         // trees in use
  const float* leaf_unit;      // common, [lu_size]
  const float* resid_unit;     // common, [ru_size]
  const float* resid_eff_scale;  // [res_size]
  const int32_t* quant;        // common
  const uint32_t* key;         // [2], the key of the step on the trees
  // outputs
  float* tree_terms;  // as taken by bartz_gsweep, in scan order
  float* leaf_terms;
  float* units;
  uint32_t* order;    // [trees], the trees in scan order
  int32_t* aux;       // [trees, 8]: allowed, lrt_affluent [3], counts [3]
  float* mprec;       // [trees, comps]
  float* work;        // [trees, leaves + 2, k k + 1]
  uint32_t* scratch;  // [trees], on return the scan position of each tree
} BartzTermsArgs;

// What bartz does between the update of the leaf indices and the loop over
// the trees.
int bartz_terms(void* stream, const BartzTermsArgs* args);

typedef struct BartzFinishArgs {
  int rows, trees, leaves, k;
  int tt;  // terms per tree
  int leaf_bytes, split_bytes;
  const int32_t* imoves;
  const int32_t* aux;
  const float* tree_terms;
  const float* flags;        // [trees, 8], in scan order
  const float* leaf_out;     // [trees, k, leaves], in scan order
  const uint32_t* pos;       // [trees]
  const int32_t* used;
  const void* leaf_in;       // [trees, k, leaves]
  const int32_t* tree_life_in;
  // outputs
  void* leaf_tree;
  void* split_tree;          // [trees, leaves], updated in place
  uint8_t* affluence;        // [trees, leaves], updated in place
  int32_t* tree_life;
  uint8_t* to_prune;
  int32_t* move_node;
  float* log_lik;
  float* log_trans_prior;
  int32_t* counts;           // [4]: grow, prune proposed; grow, prune accepted
} BartzFinishArgs;

// What bartz does on the trees after the loop over them.
int bartz_finish(void* stream, const BartzFinishArgs* args);

// Arguments of bartz_wishart: a draw of a precision per row from its
// conjugate posterior, see bartz's sample_wishart_posterior.
typedef struct BartzWishartArgs {
  int rows, k;
  int mode;       // 0 scalar, 1 independent components (diagonal), 2 dense
  int kc;         // counts per row
  int unit_size, ps_size;
  int eff_size;   // scales of the residuals to update per row, or 0
  const uint32_t* key;     // [rows, 2]
  const float* scal;       // common: nu, inv_wishart_marginal_nu
  const float* rate;       // common, [k, k] or scalar
  const int32_t* count;    // [rows, kc]
  const float* scatter;    // [rows, k, k] (dense) or [rows, k]
  const float* unit;       // common, [unit_size], scales the scatter
  const int32_t* mult;     // [rows], multiplies the scatter, or null
  const int32_t* fixed;    // common, [k], components held at 1, or null
  const float* prec_sum;   // common, [ps_size]
  const float* eff_in;     // [rows, eff_size]
  float* value;            // [rows, k, k] or (scalar) [rows]
  float* eff_out;          // [rows, eff_size]
  float* work;             // [rows, 2, k, k]
} BartzWishartArgs;

int bartz_wishart(void* stream, const BartzWishartArgs* args);

// Arguments of bartz_scatter: count and sum of outer products of the
// leaves of the trees in use.
typedef struct BartzScatterArgs {
  int rows, trees, leaves, k;
  int leaf_bytes, split_bytes;
  const void* leaf_tree;   // [rows, trees, k, leaves]
  const void* split_tree;  // [rows, trees, leaves]
  const int32_t* used;     // [rows]
  int32_t* count;          // [rows]
  float* scatter;          // [rows, k, k], in leaf storage units
} BartzScatterArgs;

int bartz_scatter(void* stream, const BartzScatterArgs* args);

// Arguments of bartz_sparse: bartz's step_sparse.
typedef struct BartzSparseArgs {
  int rows, trees, leaves, p;
  int ls_rows, ms_rows, th_rows, par_rows, on_rows;
  int var_bytes, split_bytes, max_split_bytes;
  int augment, num_top, has_theta, num_grid;
  const void* var_tree;    // [rows, trees, leaves]
  const void* split_tree;  // [rows, trees, leaves]
  const void* max_split;   // [ms_rows, p]
  const float* log_s;      // [ls_rows, p]
  const float* theta;      // [th_rows]
  const float* par;        // [par_rows, 4]: a, b, rho, log_theta_range
  const int32_t* on;       // [on_rows], whether to update
  const uint32_t* key;     // [rows, 2]
  float* log_s_out;        // [rows, p]
  float* theta_out;        // [rows]
  float* vwork;            // [rows, 4, p]
  uint32_t* uwork;         // [rows, 2, p]
  float* swork;            // [rows, 34]
  float* twork;            // [rows, trees, 4, leaves]
  float* gwork;            // [rows, num_grid + 1]
} BartzSparseArgs;

int bartz_sparse(void* stream, const BartzSparseArgs* args);

// Copy `bytes` on the device, unless `dst == src`.
int bartz_copy(void* stream, void* dst, const void* src, size_t bytes);

#ifdef __cplusplus
}
#endif
