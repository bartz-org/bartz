# bartz/src/bartz/mcmcstep/_cuda/_kernels.py
#
# Copyright (c) 2026, The Bartz Contributors
#
# This file is part of bartz.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""JAX bindings of the CUDA kernels of the MCMC step."""

from dataclasses import replace
from typing import Any, TypeVar

import jax
import numpy as np
from jax import lax, vmap
from jax import numpy as jnp
from jaxtyping import Array, DTypeLike, Shaped

from bartz.grove import node_to_leaf_index
from bartz.mcmcstep import _step
from bartz.mcmcstep._cuda._library import load_library
from bartz.mcmcstep._moves import Moves
from bartz.mcmcstep._state import State, StepConfig

INDEX_DTYPES = (jnp.uint8, jnp.uint16, jnp.uint32)
FLOAT_DTYPES = (jnp.float16, jnp.float32)


T = TypeVar('T')


def nnone(x: T | None) -> T:
    """Return `x`, asserting it is not None."""
    assert x is not None
    return x


def _vary_one(x: Shaped[Array, '...'] | None) -> Shaped[Array, '...'] | None:
    # under vmap the type does not tell if x is varying already, in which
    # case pcast raises
    if x is None or 'data' in getattr(jax.typeof(x), 'vma', ()):
        return x
    try:
        return lax.pcast(x, ('data',), to='varying')
    except ValueError:
        return x


def _vary(config: StepConfig, *xs: Shaped[Array, '...'] | None) -> Any:  # noqa: ANN401
    """Mark as varying over the data shards the outputs of a kernel."""
    if config.data_sharded:
        xs = tuple(map(_vary_one, xs))
    return xs[0] if len(xs) == 1 else xs


def _quantum(
    at_resid_dtype: DTypeLike,
    resid_eff_scale: Shaped[Array, '...'] | float,
    leaf_unit: Shaped[Array, '...'] | float,
    leaf_quantization: Shaped[Array, ''] | int | None,
) -> Shaped[Array, '...'] | float:
    if leaf_quantization is None:
        return jnp.zeros((), jnp.float32)
    else:
        nmant = jnp.finfo(at_resid_dtype).nmant
        return (resid_eff_scale / leaf_unit) * 2.0 ** (leaf_quantization - nmant)


def _gather_set(
    lr: Shaped[Array, '...'], num_leaves: int
) -> tuple[Shaped[Array, '...'], Shaped[Array, '...']]:
    """Leaves to gather from (out of bounds wrap and clamp) and to set (or -1)."""
    in_bounds = (lr >= -num_leaves) & (lr < num_leaves)
    gather = jnp.clip(jnp.where(lr < 0, lr + num_leaves, lr), 0, num_leaves - 1)
    return gather, jnp.where(in_bounds, gather, -1)


def can_sweep(pso: _step.ParallelStageOut, at: _step.SeqStageInAllTrees) -> bool:
    """Whether `sweep` supports the model."""
    state = pso.state
    return (
        state.resid.size > 0
        and state.resid.dtype in FLOAT_DTYPES
        and state.forest.leaf_tree.dtype in FLOAT_DTYPES
        and state.forest.leaf_indices.dtype in INDEX_DTYPES
        and (at.prec_scale is None or at.prec_scale.dtype in FLOAT_DTYPES)
        and not at.data_sharded
    )


def sweep(  # noqa: PLR0915
    resid: Shaped[Array, '...'],
    at: _step.SeqStageInAllTrees,
    pts: _step.SeqStageInPerTree,
    used_trees: Shaped[Array, '...'] | None,
) -> tuple:
    """Run the loop over trees of the sequential stage in one kernel.

    Returns the residuals, then the leaves, whether the moves were accepted,
    whether to prune, and the log likelihood ratios of the trees.
    """
    load_library()
    f32 = jnp.float32
    mv = resid.ndim > 1
    het = at.error_cov_inv is not None
    k = resid.shape[0] if mv else 1
    leaf_dtype = pts.leaf_tree.dtype
    num_trees, *_, num_leaves = pts.leaf_tree.shape
    move = pts.move

    def per_k(x: Shaped[Array, '...'] | float) -> Shaped[Array, '...']:
        return jnp.broadcast_to(jnp.asarray(x, f32), (k,))

    if at.leaf_quantization is None:
        quantum = jnp.zeros(k, f32)
    else:
        quantum = per_k(
            _quantum(
                resid.dtype, at.resid_eff_scale, at.leaf_unit, at.leaf_quantization
            )
        )
    eci = at.error_cov_inv.astype(f32) if het else jnp.zeros((k, k), f32)
    units = jnp.concatenate(
        [per_k(at.resid_unit), per_k(at.leaf_unit), quantum, eci.reshape(-1)]
    )

    # everything as (trees, leaves + 1, ...) with the components last
    prev = jnp.asarray(at.leaf_unit, f32)[..., None] * pts.leaf_tree.astype(f32)
    prev = prev.reshape(num_trees, k, num_leaves).transpose(0, 2, 1)  # (T, L, k)
    prec = pts.prec_tree.astype(f32)
    mf = pts.prelf.mean_factor
    cen = pts.prelf.centered_leaves
    lrt = pts.prelkv.lrt
    if het:
        # prec (T, k, k, L); score offset_a = sum_b eci_ab prec_ab prev_b
        offset = jnp.einsum('ab,tabl,tlb->tla', eci, prec, prev)
        mat = mf.transpose(0, 3, 1, 2)
    elif mv:
        offset = prec[:, :, None] * prev
        mat = mf.transpose(0, 3, 2, 1)
    else:
        offset = prec[:, :, None] * prev
        mat = mf[:, :, None, None]
        cen = cen[:, None, :]
        lrt = lrt[:, :, None, None]
    cen = cen.transpose(0, 2, 1)  # (T, L + 1, k)
    gather, to_set = _gather_set(move.lr_leaves, num_leaves)
    zeros = jnp.zeros((num_trees, 7), f32)
    tree_terms = jnp.concatenate(
        [
            jnp.stack(
                [
                    pts.prelkv.log_sqrt_term,
                    nnone(move.log_trans_prior_ratio),
                    move.logu,
                    move.grow.astype(f32),
                    move.allowed.astype(f32),
                ],
                axis=-1,
            ),
            gather.astype(f32),
            to_set.astype(f32),
            zeros,
            lrt.reshape(num_trees, 3 * k * k),
            jnp.take_along_axis(offset, gather[:, :, None], axis=1).reshape(
                num_trees, 2 * k
            ),
            mat[:, -1, :, :].reshape(num_trees, k * k),
            cen[:, -1, :],
        ],
        axis=-1,
    )
    leaf_terms = jnp.concatenate(
        [
            offset,
            mat[:, :-1, :, :].reshape(num_trees, num_leaves, k * k),
            cen[:, :-1, :],
            prev,
        ],
        axis=-1,
    )

    if at.prec_scale is None:
        wmode, w = 0, jnp.zeros((1,), f32)
    elif at.prec_scale.ndim == 1:
        wmode, w = 1, at.prec_scale
    else:
        wmode, w = 2, at.prec_scale
    if used_trees is None:
        used = jnp.full((1,), num_trees, jnp.int32)
    else:
        used = jnp.minimum(used_trees, num_trees).astype(jnp.int32).reshape(1)

    # under vmap the kernel takes unbatched operands with leading axes of
    # length 1; tie to a batched value all those it indexes by chain
    zero = at.leaf_indices[0, 0] & 0
    zf = zero.astype(f32)
    resid = resid + zero.astype(resid.dtype)
    order = pts.tree_index.astype(jnp.uint32) + zero.astype(jnp.uint32)

    out = (
        jax.ShapeDtypeStruct(resid.shape, resid.dtype),
        jax.ShapeDtypeStruct((num_trees, k, num_leaves), f32),
        jax.ShapeDtypeStruct((num_trees, 8), f32),
        jax.ShapeDtypeStruct((num_trees, num_leaves, k), f32),
        jax.ShapeDtypeStruct((num_trees,), jnp.int32),
    )
    call = jax.ffi.ffi_call('BartzGSweep', out, vmap_method='expand_dims')
    resid, leaf_tree, flags, _, _ = call(
        resid,
        at.leaf_indices,
        w,
        order,
        used + zero.astype(jnp.int32),
        tree_terms + zf,
        leaf_terms + zf,
        units + zf,
        k=np.int32(k),
        mv=np.int32(mv),
        wmode=np.int32(wmode),
        het=np.int32(het),
        leaf_f16=np.int32(leaf_dtype == jnp.float16),
    )
    if not mv:
        leaf_tree = leaf_tree.squeeze(1)
    return (
        resid,
        leaf_tree.astype(leaf_dtype),
        flags[:, 0] != 0,
        flags[:, 1] != 0,
        flags[:, 2],
    )


def can_grow(state: State) -> bool:
    """Whether `grow_caches` supports the model in `state`."""
    return (
        state.resid.size > 0
        and state.forest.leaf_indices.dtype in INDEX_DTYPES
        and state.X.dtype in INDEX_DTYPES
        and (state.prec_scale is None or state.prec_scale.dtype in FLOAT_DTYPES)
    )


def grow_caches(state: State, moves: Moves) -> dict:  # noqa: PLR0915
    """Update the leaf indices and the caches of counts and precisions per leaf.

    Implements bartz's `update_leaf_indices_and_related_caches` with one
    kernel; returns the fields of its output.
    """
    load_library()
    i32 = jnp.int32
    forest = state.forest
    num_trees, _ = forest.leaf_indices.shape
    lr_leaves = moves.lr_leaves
    to_prune, grow_move = forest.to_prune, moves.grow
    if forest.used_trees is None:
        used = None
    else:
        used = jnp.arange(num_trees) < forest.used_trees
        to_prune &= used
        grow_move &= used
    terms = jnp.stack(
        [
            to_prune.astype(i32) + 2 * grow_move.astype(i32),
            forest.move_node.astype(i32),
            node_to_leaf_index(forest.move_node).astype(i32),
            lr_leaves[:, 0].astype(i32),
            lr_leaves[:, 1].astype(i32),
            moves.grow_var.astype(i32),
            moves.grow_split.astype(i32),
            jnp.zeros(num_trees, i32),
        ],
        axis=-1,
    )
    out = [
        jax.ShapeDtypeStruct(forest.leaf_indices.shape, forest.leaf_indices.dtype),
        jax.ShapeDtypeStruct((num_trees,), jnp.uint32),
    ]
    kw: dict = dict(vmap_method='expand_dims', input_output_aliases={0: 0})
    prec_scale = state.prec_scale
    if prec_scale is None:
        call = jax.ffi.ffi_call('BartzGrow', tuple(out), **kw)
        leaf_indices, right_count = call(forest.leaf_indices, state.X, terms)
        psum = None
    else:
        *kk, n = prec_scale.shape
        comps = int(np.prod(kk, dtype=int))
        out.append(jax.ShapeDtypeStruct((num_trees, 2, comps), jnp.float32))
        call = jax.ffi.ffi_call('BartzGrowW', tuple(out), **kw)
        leaf_indices, right_count, psum = call(
            forest.leaf_indices, state.X, terms, prec_scale.reshape(comps, n)
        )
        if state.config.data_sharded:
            psum = lax.psum(_vary(state.config, psum), 'data')
        psum = jnp.moveaxis(psum.reshape(num_trees, 2, *kk), 1, -1)  # (T, *kk, 2)
    leaf_indices, right_count = _vary(state.config, leaf_indices, right_count)
    if state.config.data_sharded:
        right_count = lax.psum(right_count, 'data')

    def keep_unused(
        new: Shaped[Array, '...'], old: Shaped[Array, '...']
    ) -> Shaped[Array, '...']:
        if used is None:
            return new
        else:
            return jnp.where(used.reshape(-1, *[1] * (new.ndim - 1)), new, old)

    count = (
        forest.min_points_per_decision_node is not None
        or forest.min_points_per_leaf is not None
        or prec_scale is None
    )
    count_tree, move_counts = forest.count_tree, None
    if count:
        count_tree = _step.apply_moves_to_leaf_sums(
            nnone(forest.count_tree), to_prune, forest.move_node
        )
        count_tree, lrt = _step.set_move_counts(
            count_tree, replace(moves, grow=grow_move), right_count
        )
        count_tree = keep_unused(count_tree, nnone(forest.count_tree))
        move_counts = _step.Counts(lrt=lrt)

    prec_tree, move_prec = forest.prec_tree, None
    if psum is not None:
        tree = _step.apply_moves_to_leaf_sums(
            nnone(forest.prec_tree), to_prune, forest.move_node
        )
        nd = tree.ndim - 2
        g = grow_move.reshape(-1, *[1] * nd)
        take = vmap(lambda t, i: t.at[..., i].get(mode='fill', fill_value=0))
        cached = take(tree, lr_leaves)  # (T, *kk, 2)
        cached_total = jnp.where(g, cached[..., 0], cached[..., 0] + cached[..., 1])
        if move_counts is not None and state.config.one_bin_prec_reduction:
            # like bartz: the sum of the child with fewer datapoints is the
            # reduction, the other one is derived from the cached total
            left_fewer = (move_counts.lrt[:, 0] <= move_counts.lrt[:, 1]).reshape(
                g.shape
            )
            fresh = jnp.where(left_fewer, psum[..., 0], psum[..., 1])
            derived = cached_total - fresh
            grown = jnp.where(
                left_fewer[..., None],
                jnp.stack([fresh, derived], axis=-1),
                jnp.stack([derived, fresh], axis=-1),
            )
            total = cached_total
        else:
            grown = psum
            total = jnp.where(g, psum[..., 0] + psum[..., 1], cached_total)
        lr = jnp.where(g[..., None], grown, cached)
        put = vmap(lambda t, i, v: t.at[..., i].set(v))
        prec_tree = keep_unused(put(tree, lr_leaves, lr), nnone(forest.prec_tree))
        move_prec = total
    return dict(
        leaf_indices=leaf_indices,
        count_tree=count_tree,
        move_counts=move_counts,
        prec_tree=prec_tree,
        move_prec=move_prec,
    )
