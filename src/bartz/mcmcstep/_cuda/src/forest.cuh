/* bartz/src/bartz/mcmcstep/_cuda/src/forest.cuh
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

// The parts of a BART MCMC step that work on the trees rather
// than on the datapoints, one thread per tree.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "kernels.h"
#include "rng.cuh"

namespace bartz {

using ProposeArgs = ::BartzProposeArgs;

constexpr int kMaxDepth = 32;

__device__ __forceinline__ int load_uint(const void* p, int bytes, int64_t i) {
  switch (bytes) {
    case 1: return static_cast<const uint8_t*>(p)[i];
    case 2: return static_cast<const uint16_t*>(p)[i];
    default: return int(static_cast<const uint32_t*>(p)[i]);
  }
}

__device__ __forceinline__ void store_uint(void* p, int bytes, int64_t i, int v) {
  switch (bytes) {
    case 1: static_cast<uint8_t*>(p)[i] = uint8_t(v); break;
    case 2: static_cast<uint16_t*>(p)[i] = uint16_t(v); break;
    default: static_cast<uint32_t*>(p)[i] = uint32_t(v);
  }
}

// bartz's categorical_cumsum: a draw from the unnormalized `distr(j)`, j < n,
// by 30 random bits; n if the distribution is null.
template <class F>
__device__ __forceinline__ int categorical_cumsum(int bits30, int n, F&& distr) {
  float total = 0.f;
  for (int j = 0; j < n; ++j) total += distr(j);
  const float scale = 1073741824.f / (total != 0.f ? total : 1.f);
  int sum = 0;
  for (int j = 0; j < n; ++j) sum += int(rintf(distr(j) * scale));
  const int top = sum - 1 > 0 ? sum - 1 : 0;
  const int u = bits30 < top ? bits30 : top;
  int ecdf = 0;
  for (int j = 0; j < n; ++j) {
    ecdf += int(rintf(distr(j) * scale));
    if (ecdf > u) return j;
  }
  return n;
}

// A tree of the forest, as heaps of `L` nodes.
struct TreeView {
  const void* var;
  const void* split;
  const void* max_split;
  int var_bytes, split_bytes, max_split_bytes;
  int L, depth, p;

  __device__ __forceinline__ int var_at(int node) const {
    return load_uint(var, var_bytes, node < L ? node : L - 1);
  }
  __device__ __forceinline__ int split_at(int node) const {
    return load_uint(split, split_bytes, node < L ? node : L - 1);
  }
  // the split of a node, 0 out of the heap
  __device__ __forceinline__ int split_or_0(int node) const {
    return node < L ? load_uint(split, split_bytes, node) : 0;
  }

  // bartz's split_range: the cutpoints of `ref_var` available at `node` are
  // l <= split < r.
  __device__ __forceinline__ void split_range(int node, int ref_var, int* l,
                                              int* r) const {
    int lo = 0;
    int hi = 1 + (ref_var < p ? load_uint(max_split, max_split_bytes, ref_var) : 0);
    for (int j = 0; j < depth - 1; ++j) {
      int index = node >> j;
      const bool right = index & 1;
      index >>= 1;
      const int s = split_at(index);
      if (var_at(index) == ref_var && index != 0) {
        if (right) lo = s > lo ? s : lo;
        else hi = s < hi ? s : hi;
      }
    }
    *l = lo + 1;
    *r = hi;
  }
};

__device__ int sparse_variable(const ProposeArgs& a, const float* tab,
                               const int* exclude, int num_exclude, Key key);

// bartz's propose_moves.
__global__ void propose_kernel(ProposeArgs a) {
  const int64_t flat = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= int64_t(a.rows) * a.trees) return;
  const int row = int(flat / a.trees), tree = int(flat % a.trees);
  const int L = a.leaves, p = a.p;
  const int64_t base = flat * L;
  TreeView t;
  t.var = static_cast<const char*>(a.var_tree) + base * a.var_bytes;
  t.split = static_cast<const char*>(a.split_tree) + base * a.split_bytes;
  t.max_split = static_cast<const char*>(a.max_split) +
                int64_t(row / (a.rows / a.ms_rows)) * p * a.max_split_bytes;
  const void* blocked = static_cast<const char*>(a.blocked) +
                        int64_t(row / (a.rows / a.bl_rows)) * a.q * a.blocked_bytes;
  t.var_bytes = a.var_bytes;
  t.split_bytes = a.split_bytes;
  t.max_split_bytes = a.max_split_bytes;
  t.L = L;
  t.depth = 31 - __clz(L);
  t.p = p;
  const uint8_t* aff = a.affluence + base;
  const float* ppg = a.ppg + int64_t(row / (a.rows / a.ppg_rows)) * a.ppg_size;

  Key chain_key = {a.key[2 * row], a.key[2 * row + 1]};
  if (a.whole_key) chain_key = split_key(chain_key, 0);
  const Key key = split_key(split_key(chain_key, 0), tree);
  const Key k_leaf = split_key(key, 0), k_parent = split_key(key, 1);
  const Key k_unif = split_key(key, 2), k_var = split_key(key, 3);
  const Key k_split = split_key(key, 4);

  // choose_leaf
  int num_growable = 0;
  float grow_norm = 0.f;
  for (int j = 0; j < L; ++j)
    if (aff[j]) ++num_growable, grow_norm += ppg[j];
  auto distr = [&](int j) { return aff[j] ? ppg[j] : 0.f; };
  int leaf_to_grow = categorical_cumsum(int(random_bits(k_leaf, 0) >> 2), L, distr);
  if (!num_growable) leaf_to_grow = 2 * L;
  const float grow_prob =
      distr(leaf_to_grow < L ? leaf_to_grow : L - 1) / (grow_norm != 0.f ? grow_norm : 1.f);
  int grow_num_prunable = 0, prune_num_prunable = 0;
  for (int j = 1; j < L; ++j) {
    const int l = 2 * j, r = 2 * j + 1;
    const int sj = t.split_or_0(j), sl = t.split_or_0(l), sr = t.split_or_0(r);
    prune_num_prunable += sj != 0 && sl == 0 && sr == 0;
    grow_num_prunable += (sj != 0 || j == leaf_to_grow) &&
                         (sl == 0 && l != leaf_to_grow) &&
                         (sr == 0 && r != leaf_to_grow);
  }

  // choose_leaf_parent
  int node_to_prune = L;
  {
    const int u = random_int(k_parent, 0, prune_num_prunable);
    int ecdf = 0;
    for (int j = 1; j < L; ++j) {
      ecdf += t.split_or_0(j) != 0 && t.split_or_0(2 * j) == 0 &&
              t.split_or_0(2 * j + 1) == 0;
      if (ecdf > u) {
        node_to_prune = j;
        break;
      }
    }
    // the unused node 0 has ecdf 0 <= u, it never stops the search
    if (!prune_num_prunable) node_to_prune = 2 * L;
  }
  float prune_norm = 0.f;
  for (int j = 0; j < L; ++j) {
    bool growable = aff[j];
    if (j == (node_to_prune << 1) || j == ((node_to_prune << 1) | 1)) growable = false;
    if (j == node_to_prune) growable = true;
    if (growable) prune_norm += ppg[j];
  }
  const float prune_prob = (node_to_prune < L ? ppg[node_to_prune] : 0.f) /
                           (prune_norm != 0.f ? prune_norm : 1.f);

  // choose between grow and prune
  bool grow_allowed = num_growable > 0;
  const bool prune_allowed = t.split_at(1) != 0;
  if (tree >= a.used[row]) grow_allowed = false;
  const float u = bits_to_uniform(random_bits(k_unif, 0));
  const float exp1mlogu = bits_to_uniform(random_bits(k_unif, 1));
  const float p_grow = grow_allowed && prune_allowed ? 0.5f : float(grow_allowed);
  const bool grow = u < p_grow;
  const int node = grow ? leaf_to_grow : node_to_prune;
  const int left_leaf = node < L ? (node >> __popc(~node & (node - 1)) >> 1) : node;

  // choose_variable: the variables of the ancestors without cutpoints left,
  // sorted, without repetitions
  int ignore[kMaxDepth];
  int num_ignore = 0;
  for (int s = t.depth - 1; s >= 1; --s) {
    const int index = node >> s;
    if (!index) continue;
    const int v = t.var_at(index);
    int l, r;
    t.split_range(node, v, &l, &r);
    if (r - l != 0 || v >= p) continue;
    int pos = 0;
    while (pos < num_ignore && ignore[pos] < v) ++pos;
    if (pos < num_ignore && ignore[pos] == v) continue;
    for (int j = num_ignore; j > pos; --j) ignore[j] = ignore[j - 1];
    ignore[pos] = v;
    ++num_ignore;
  }
  // merge with the blocked variables, which are sorted and distinct
  int num_excluded = 0;
  {
    int i = 0, j = 0;
    while (i < num_ignore || j < a.q) {
      const int x = i < num_ignore ? ignore[i] : p;
      const int y = j < a.q ? load_uint(blocked, a.blocked_bytes, j) : p;
      const int e = x < y ? x : y;
      i += x == e, j += y == e;
      num_excluded += e < p;
    }
  }
  const int num_available_var = p - num_excluded;
  int sampled_var = random_int(k_var, 0, num_available_var);
  {
    const int u0 = sampled_var;
    int i = 0, j = 0, pos = 0;
    while (i < num_ignore || j < a.q) {
      const int x = i < num_ignore ? ignore[i] : p;
      const int y = j < a.q ? load_uint(blocked, a.blocked_bytes, j) : p;
      const int e = x < y ? x : y;
      i += x == e, j += y == e;
      if (e >= p) break;
      const int shifted = u0 + pos < p - 1 ? u0 + pos : p - 1;
      sampled_var += shifted >= e;
      ++pos;
    }
  }
  if (a.log_s)
    sampled_var = sparse_variable(
        a, a.table + int64_t(row) * (a.trows * (a.cols + 2)), ignore, num_ignore, k_var);
  const int existing_var = node < L ? load_uint(t.var, t.var_bytes, node) : 0;
  const int var = grow ? sampled_var : existing_var;

  // choose_split
  int l, r;
  t.split_range(node, var, &l, &r);
  const int sampled_split = l < r ? random_int(k_split, l, r) : 0;
  const int split_idx = grow ? sampled_split : t.split_or_0(node);

  // the ratio of the transition probabilities, but for the reverse move
  const float prob_choose = grow ? grow_prob : prune_prob;
  const int num_prunable = grow ? grow_num_prunable : prune_num_prunable;
  const float inv_ratio = (node != 1 ? 0.5f : 1.f) * prob_choose * float(num_prunable);

  int32_t* im = a.imoves + flat * 13;
  im[0] = grow_allowed || prune_allowed;
  im[1] = grow;
  im[2] = num_growable;
  im[3] = node << 1;
  im[4] = (node << 1) | 1;
  im[5] = node;
  im[6] = left_leaf;
  im[7] = node;
  im[8] = sampled_var;
  im[9] = sampled_split;
  im[10] = num_available_var > 1 || l < split_idx;
  im[11] = num_available_var > 1 || split_idx + 1 < r;
  im[12] = 1;
  float* fm = a.fmoves + flat * 2;
  fm[0] = 1.f / (inv_ratio != 0.f ? inv_ratio : 1.f);
  fm[1] = log1pf(-exp1mlogu);
  // the moves on the leaf indices, for bartz_grow
  const int mn = a.move_node[flat];
  int32_t* gt = a.gterms + flat * 8;
  gt[0] = (a.to_prune[flat] && tree < a.used[row]) + 2 * grow;
  gt[1] = mn;
  gt[2] = mn ? mn >> __popc(~mn & (mn - 1)) >> 1 : 0;
  gt[3] = left_leaf;
  gt[4] = node;
  gt[5] = sampled_var;
  gt[6] = sampled_split;
  gt[7] = 0;
  if (node < L)
    store_uint(static_cast<char*>(a.var_out) + base * a.var_bytes, a.var_bytes, node, var);
}

}  // namespace bartz
