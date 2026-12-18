# bartz/contrib/histobart/histobart/_reduction.py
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

"""JAX bindings of the histobart CUDA kernels and the bartz reduction config."""

import ctypes
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import numpy as np
from bartz.grove import node_to_leaf_index
from bartz.mcmcstep import AutoBatchedReduction, ReductionConfig, _state, _step
from bartz.mcmcstep._reduction import check_dtype
from bartz.npz import serializable
from equinox import field
from jax import lax, random
from jax import numpy as jnp

_INDEX_DTYPES = (jnp.uint8, jnp.uint16, jnp.uint32)
_FLOAT_DTYPES = (jnp.float16, jnp.float32)
_registered = False
TRACES = dict(sweep=0, gsweep=0, grow=0, grow_w=0, fused=0, pre=0, cov=0, propose=0, trees=0, wishart=0, sparse=0, shard=0)



def register(path: str | Path | None = None) -> None:
    """Load `libhistobart.so` and register its handlers with XLA."""
    global _registered  # noqa: PLW0603
    if not _registered:
        if path is None:
            path = Path(__file__).parent / 'libhistobart.so'
        lib = ctypes.cdll.LoadLibrary(str(path))
        for name in ('HistobartSum', 'HistobartCount', 'HistobartUpdateSum', 'HistobartSweep', 'HistobartGrow', 'HistobartStep', 'HistobartGrowW', 'HistobartGSweep', 'HistobartMs', 'HistobartZ', 'HistobartCov', 'HistobartPropose', 'HistobartTerms', 'HistobartFinish', 'HistobartWishart', 'HistobartScatter', 'HistobartSparse', 'HistobartGSweepShard', 'HistobartSweepShard'):
            jax.ffi.register_ffi_target(
                name, jax.ffi.pycapsule(getattr(lib, name)), platform='CUDA'
            )
        _registered = True


def profile(reset: bool = True) -> dict:
    """Milliseconds per call of the kernels, measured if HISTOBART_PROFILE is set."""
    register()
    lib = ctypes.cdll.LoadLibrary(str(Path(__file__).parent / 'libhistobart.so'))
    sec = (ctypes.c_double * 2)()
    calls = (ctypes.c_int64 * 2)()
    lib.histobart_profile(sec, calls, int(reset))
    return {
        name: 1e3 * sec[k] / calls[k]
        for k, name in enumerate(('sweep', 'grow'))
        if calls[k]
    }


def _vary_one(x):
    # under vmap the type does not tell if x is varying already, in which
    # case pcast raises
    if x is None or 'data' in getattr(jax.typeof(x), 'vma', ()):
        return x
    try:
        return lax.pcast(x, ('data',), to='varying')
    except ValueError:
        return x


def _vary(config, *xs):
    """Mark as varying over the data shards the outputs of a kernel."""
    if config.data_sharded:
        xs = tuple(map(_vary_one, xs))
    return xs[0] if len(xs) == 1 else xs


def _noted(name, can, obj):
    """Count in `TRACES` the times a kernel is not used on the gpu."""
    if not can and jax.default_backend() == 'gpu':
        dtypes = sorted(
            {
                str(x.dtype) + ('' if x.size else '[empty]')
                for x in jax.tree.leaves(obj)
                if hasattr(x, 'dtype')
            }
        )
        tag = f'fallback:{name}:' + ','.join(dtypes)
        TRACES[tag] = TRACES.get(tag, 0) + 1
    return can


def _attrs(mode: int, items_per_thread: int) -> dict:
    return dict(mode=np.int32(mode), ipt=np.int32(items_per_thread))


def sum_by_index(values, indices, size: int, *, mode: int = 0, items_per_thread: int = 0):
    """Sum float32 `values[..., n]` into `size` bins given by `indices[..., n]`."""
    register()
    out = jax.ShapeDtypeStruct((*values.shape[:-1], size), jnp.float32)
    call = jax.ffi.ffi_call('HistobartSum', out, vmap_method='broadcast_all')
    return call(values, indices, **_attrs(mode, items_per_thread))


def count(indices, size: int, *, mode: int = 0, items_per_thread: int = 0):
    """Count the occurrences of each bin in `indices[..., n]`."""
    register()
    out = jax.ShapeDtypeStruct((*indices.shape[:-1], size), jnp.uint32)
    call = jax.ffi.ffi_call('HistobartCount', out, vmap_method='broadcast_all')
    return call(indices, **_attrs(mode, items_per_thread))


def update_and_sum(
    resid, all_indices, tree, prev_tree, prev_delta, *, mode: int = 0, items_per_thread: int = 0
):
    """Apply the pending leaf update and reduce the result in one pass.

    Returns ``resid + prev_delta[all_indices[prev_tree]]`` and its per-bin sums
    over ``all_indices[tree]``, with as many bins as `prev_delta`. The rows of
    `all_indices` are selected on device, without materializing them.
    """
    register()
    out = (
        jax.ShapeDtypeStruct(resid.shape, jnp.float32),
        jax.ShapeDtypeStruct(prev_delta.shape, jnp.float32),
    )
    call = jax.ffi.ffi_call('HistobartUpdateSum', out, vmap_method='broadcast_all')
    return call(
        resid, all_indices, tree, prev_tree, prev_delta, **_attrs(mode, items_per_thread)
    )


def _units(*values):
    """Stack scalars into the 8 per-row terms of the sweep kernel."""
    values = [jnp.asarray(v, jnp.float32).reshape(()) for v in values]
    values += [jnp.zeros((), jnp.float32)] * (8 - len(values))
    return jnp.stack(values)


def _quantum(at_resid_dtype, resid_eff_scale, leaf_unit, leaf_quantization):
    if leaf_quantization is None:
        return jnp.zeros((), jnp.float32)
    else:
        nmant = jnp.finfo(at_resid_dtype).nmant
        return (resid_eff_scale / leaf_unit) * 2.0 ** (leaf_quantization - nmant)


def can_fuse(state) -> bool:
    """Whether `accept_moves` supports the model in `state`."""
    forest = state.forest
    return (
        jax.default_backend() == 'gpu'
        and state.resid.ndim == 1
        and state.resid.size > 0
        and state.resid.dtype == jnp.float32
        and forest.leaf_tree.ndim == 2
        and forest.leaf_tree.dtype in (jnp.float16, jnp.float32)
        and state.prec_scale is None
        and forest.used_trees is None
        and forest.count_tree is not None
        and not state.config.data_sharded
        and forest.leaf_indices.dtype in _INDEX_DTYPES
        and state.X.dtype in _INDEX_DTYPES
    )


def accept_moves(
    key_leaves, key_order, state, moves, *, mode: int = 0, items_per_thread: int = 0, threads: int = 0
):
    """Accept the moves and sample the leaves with one pass over the data.

    Replaces bartz's `accept_moves_parallel_stage` and
    `accept_moves_sequential_stage`, drawing the same random numbers.

    Returns
    -------
    The state and the moves, like `accept_moves_sequential_stage`.
    """
    register()
    f32, i32 = jnp.float32, jnp.int32
    forest = state.forest
    num_trees, num_leaves = forest.var_tree.shape
    leaf_dtype = forest.leaf_tree.dtype
    save_ratios = forest.log_likelihood is not None

    # like the parallel stage, but for what depends on the counts
    leaf_tree = _step.adapt_leaf_trees_to_grow_indices(forest.leaf_tree, moves)
    count_tree = _step.apply_moves_to_leaf_sums(
        forest.count_tree, forest.to_prune, forest.move_node
    )
    lr = moves.lr_leaves
    cached = jax.vmap(lambda t, i: t.at[i].get(mode='fill', fill_value=0))(count_tree, lr)
    affluent = (moves.lrt_nodes < num_leaves) & moves.lrt_growable
    pnt = jax.vmap(
        lambda nodes: forest.p_nonterminal.at[nodes].get(mode='fill', fill_value=0.5)
    )(moves.lrt_nodes)
    prior_ratio = (
        pnt[:, 2]
        / (1 - pnt[:, 2])
        * jnp.prod(1 - pnt[:, :2] * moves.lrt_growable[:, :2], axis=-1)
    )
    z = random.normal(key_leaves, (num_trees, num_leaves + 1), f32)
    min_node = forest.min_points_per_decision_node
    min_leaf = forest.min_points_per_leaf
    units = _units(
        state.resid_unit,
        forest.leaf_unit,
        _quantum(
            state.resid.dtype,
            state.resid_eff_scale,
            forest.leaf_unit,
            state.config.leaf_quantization,
        ),
        _step.scaled_error_cov_inv(state),
        _step.leaf_prior_precision(forest),
        0 if min_node is None else min_node,
        0 if min_leaf is None else min_leaf,
    )

    in_bounds = (lr >= -num_leaves) & (lr < num_leaves)
    gather = jnp.clip(jnp.where(lr < 0, lr + num_leaves, lr), 0, num_leaves - 1)
    zeros = jnp.zeros(num_trees, f32)
    at_gather = jax.vmap(lambda t, i: t[i])
    prev_leaf = forest.leaf_unit * leaf_tree.astype(f32)
    count_lr = lax.bitcast_convert_type(at_gather(count_tree, gather), f32)
    prev_lr = at_gather(prev_leaf, gather)
    tree_terms = jnp.stack(
        [
            moves.partial_ratio * prior_ratio,
            moves.logu,
            z[:, -1],
            count_lr[:, 0],
            count_lr[:, 1],
            prev_lr[:, 0],
            prev_lr[:, 1],
        ]
        + [zeros] * 9,
        axis=-1,
    )
    leaf_terms = jnp.stack(
        [
            lax.bitcast_convert_type(count_tree, f32),
            z[:, :-1],
            prev_leaf,
            jnp.zeros((num_trees, num_leaves), f32),
        ],
        axis=-1,
    )
    flags = (
        forest.to_prune.astype(i32)
        + 2 * moves.grow.astype(i32)
        + 4 * moves.allowed.astype(i32)
        + (affluent.astype(i32) * jnp.array([8, 16, 32], i32)).sum(axis=-1)
    )
    izeros = jnp.zeros(num_trees, i32)
    move_terms = jnp.stack(
        [
            flags,
            forest.move_node.astype(i32),
            node_to_leaf_index(forest.move_node).astype(i32),
            lr[:, 0].astype(i32),
            lr[:, 1].astype(i32),
            moves.grow_var.astype(i32),
            moves.grow_split.astype(i32),
            cached[:, 0].astype(i32),
            cached[:, 1].astype(i32),
            moves.num_growable.astype(i32),
            gather[:, 0].astype(i32),
            gather[:, 1].astype(i32),
            jnp.where(in_bounds[:, 0], gather[:, 0], -1).astype(i32),
            jnp.where(in_bounds[:, 1], gather[:, 1], -1).astype(i32),
            izeros,
            izeros,
        ],
        axis=-1,
    )

    # scan order
    if state.config.random_tree_scan:
        order = _step.random_tree_order(key_order, forest)
        tree_terms, leaf_terms, move_terms = (
            a[order, ...] for a in (tree_terms, leaf_terms, move_terms)
        )
    else:
        order = jnp.arange(num_trees)
    order = order.astype(jnp.uint32)

    # under vmap the kernel takes the predictors unbatched, without a copy
    # per chain; tie the other operands to a batched value in any case
    zero = forest.leaf_indices[0, 0] & 0
    units += zero.astype(f32)
    tree_terms += zero.astype(f32)
    leaf_terms += zero.astype(f32)
    move_terms += zero.astype(i32)
    order += zero.astype(jnp.uint32)
    resid = state.resid + zero.astype(f32)

    out = (
        jax.ShapeDtypeStruct(resid.shape, f32),
        jax.ShapeDtypeStruct(forest.leaf_indices.shape, forest.leaf_indices.dtype),
        jax.ShapeDtypeStruct((num_trees, num_leaves), f32),
        jax.ShapeDtypeStruct((num_trees, 8), f32),
        jax.ShapeDtypeStruct((num_trees, 3), jnp.uint32),
        jax.ShapeDtypeStruct((num_trees, num_leaves), f32),
        jax.ShapeDtypeStruct((num_trees,), i32),
        jax.ShapeDtypeStruct((num_trees,), jnp.uint32),
    )
    call = jax.ffi.ffi_call(
        'HistobartStep', out, vmap_method='expand_dims', input_output_aliases={1: 1}
    )
    resid, leaf_indices, leaf_tree, flags, counts, _, _, _ = call(
        resid,
        forest.leaf_indices,
        state.X,
        order,
        tree_terms,
        leaf_terms,
        move_terms,
        units,
        leaf_f16=np.int32(leaf_dtype == jnp.float16),
        threads=np.int32(threads),
        **_attrs(mode, items_per_thread),
    )

    # back to storage order
    if state.config.random_tree_scan:
        inverse = jnp.zeros_like(order).at[order].set(
            jnp.arange(num_trees, dtype=order.dtype), unique_indices=True
        )
        leaf_tree, flags, counts = (a[inverse, ...] for a in (leaf_tree, flags, counts))

    allowed = flags[:, 3] != 0
    log_trans_prior = flags[:, 4]
    count_tree = jax.vmap(lambda t, i, v: t.at[i].set(v))(count_tree, lr, counts[:, :2])
    state = replace(
        state,
        resid=resid,
        forest=replace(
            forest,
            var_tree=moves.var_tree,
            leaf_indices=leaf_indices,
            leaf_tree=leaf_tree.astype(leaf_dtype),
            count_tree=count_tree,
            grow_prop_count=jnp.sum(moves.grow),
            prune_prop_count=jnp.sum(allowed & ~moves.grow),
            log_trans_prior=log_trans_prior if save_ratios else None,
            log_likelihood=flags[:, 2] if save_ratios else None,
        ),
    )
    moves = replace(
        moves,
        allowed=allowed,
        lrt_affluent=flags[:, 5:8] != 0,
        log_trans_prior_ratio=log_trans_prior,
        partial_ratio=None,
        acc=flags[:, 0] != 0,
        to_prune=flags[:, 1] != 0,
    )
    return state, moves


def sweep(resid, at, pts, *, mode: int = 0, items_per_thread: int = 0, threads: int = 0):
    """Run bartz's sequential stage for all trees in one kernel.

    Parameters
    ----------
    resid
        The residuals, float32 ``(n,)``.
    at, pts
        bartz's `SeqStageInAllTrees` and (in scan order) `SeqStageInPerTree`.

    Returns
    -------
    The updated residuals, and the new leaves, acceptance flags, prune flags and log likelihood ratios per tree.
    """
    register()
    f32 = jnp.float32
    leaf_dtype = pts.leaf_tree.dtype
    num_trees, num_leaves = pts.leaf_tree.shape
    move = pts.move
    if at.leaf_quantization is None:
        quantum = jnp.zeros((), f32)
    else:
        nmant = jnp.finfo(resid.dtype).nmant
        quantum = (at.resid_eff_scale / at.leaf_unit) * 2.0 ** (
            at.leaf_quantization - nmant
        )
    units = _units(at.resid_unit, at.leaf_unit, quantum)
    # leaves to gather from (out of bounds indices wrap and clamp) and to set
    # (out of bounds indices are dropped)
    lr = move.lr_leaves
    in_bounds = (lr >= -num_leaves) & (lr < num_leaves)
    gather = jnp.clip(jnp.where(lr < 0, lr + num_leaves, lr), 0, num_leaves - 1)
    prev_leaf = at.leaf_unit * pts.leaf_tree.astype(f32)
    offset = pts.prec_tree.astype(f32) * prev_leaf
    mean_factor = pts.prelf.mean_factor
    centered = pts.prelf.centered_leaves
    tree_terms = jnp.concatenate(
        [
            jnp.stack(
                [
                    pts.prelkv.log_sqrt_term,
                    move.log_trans_prior_ratio,
                    move.logu,
                    move.grow.astype(f32),
                    move.allowed.astype(f32),
                ],
                axis=-1,
            ),
            pts.prelkv.lrt,
            gather.astype(f32),
            jnp.where(in_bounds, gather, -1).astype(f32),
            jnp.take_along_axis(offset, gather, axis=-1),
            mean_factor[:, -1:],
            centered[:, -1:],
        ],
        axis=-1,
    )
    leaf_terms = jnp.stack(
        [offset, mean_factor[:, :-1], centered[:, :-1], prev_leaf], axis=-1
    )
    out = (
        jax.ShapeDtypeStruct(resid.shape, f32),
        jax.ShapeDtypeStruct((num_trees, num_leaves), f32),
        jax.ShapeDtypeStruct((num_trees, 8), f32),
        jax.ShapeDtypeStruct((num_trees, num_leaves), f32),
        jax.ShapeDtypeStruct((num_trees,), jnp.int32),
    )
    call = jax.ffi.ffi_call('HistobartSweep', out, vmap_method='broadcast_all')
    resid, leaf_tree, flags, _, _ = call(
        resid,
        at.leaf_indices,
        pts.tree_index.astype(jnp.uint32),
        tree_terms,
        leaf_terms,
        units,
        leaf_f16=np.int32(leaf_dtype == jnp.float16),
        threads=np.int32(threads),
        **_attrs(mode, items_per_thread),
    )
    return (
        resid,
        leaf_tree.astype(leaf_dtype),
        flags[:, 0] != 0,
        flags[:, 1] != 0,
        flags[:, 2],
    )


def grow(leaf_indices, X, to_prune, move_node, moves, *, items_per_thread: int = 0):
    """Apply the pending prunes and the proposed grow moves to the leaf indices.

    Parameters
    ----------
    leaf_indices
        The leaf of each datapoint in each tree, ``(num_trees, n)``.
    X
        The predictors, ``(p, n)``.
    to_prune, move_node
        The prunes pending from the previous step.
    moves
        The proposed moves.

    Returns
    -------
    The updated leaf indices (in place if XLA can donate the input), and the number of datapoints in the right child of each grow move (0 for the other moves).
    """
    register()
    i32 = jnp.int32
    left, right = moves.lr_leaves[:, 0], moves.lr_leaves[:, 1]
    terms = jnp.stack(
        [
            to_prune.astype(i32) + 2 * moves.grow.astype(i32),
            move_node.astype(i32),
            node_to_leaf_index(move_node).astype(i32),
            left.astype(i32),
            right.astype(i32),
            moves.grow_var.astype(i32),
            moves.grow_split.astype(i32),
            jnp.zeros_like(left, i32),
        ],
        axis=-1,
    )
    num_trees, _ = leaf_indices.shape
    out = (
        jax.ShapeDtypeStruct(leaf_indices.shape, leaf_indices.dtype),
        jax.ShapeDtypeStruct((num_trees,), jnp.uint32),
    )
    call = jax.ffi.ffi_call(
        'HistobartGrow', out, vmap_method='expand_dims', input_output_aliases={0: 0}
    )
    return call(leaf_indices, X, terms, ipt=np.int32(items_per_thread))


def _gather_set(lr, num_leaves):
    """Leaves to gather from (out of bounds wrap and clamp) and to set (or -1)."""
    in_bounds = (lr >= -num_leaves) & (lr < num_leaves)
    gather = jnp.clip(jnp.where(lr < 0, lr + num_leaves, lr), 0, num_leaves - 1)
    return gather, jnp.where(in_bounds, gather, -1)


def can_sweep(pso, at) -> bool:
    """Whether `sweep` or `gsweep` support the model."""
    state = pso.state
    return (
        state.resid.size > 0
        and state.resid.dtype in _FLOAT_DTYPES
        and state.forest.leaf_tree.dtype in _FLOAT_DTYPES
        and state.forest.leaf_indices.dtype in _INDEX_DTYPES
        and (at.prec_scale is None or at.prec_scale.dtype in _FLOAT_DTYPES)
        and not at.data_sharded
    )


def gsweep(resid, at, pts, used_trees=None, *, items_per_thread: int = 0, threads: int = 0):
    """Run bartz's sequential stage for all trees in one kernel, for any model.

    Like `sweep`, with multivariate responses ``(k, n)``, error scales
    (``at.prec_scale``), float16 residuals and a number of trees in use.
    """
    register()
    TRACES['gsweep'] += 1
    f32 = jnp.float32
    mv = resid.ndim > 1
    het = at.error_cov_inv is not None
    k = resid.shape[0] if mv else 1
    leaf_dtype = pts.leaf_tree.dtype
    num_trees, *_, num_leaves = pts.leaf_tree.shape
    move = pts.move

    def per_k(x):
        return jnp.broadcast_to(jnp.asarray(x, f32), (k,))

    if at.leaf_quantization is None:
        quantum = jnp.zeros(k, f32)
    else:
        quantum = per_k(
            _quantum(resid.dtype, at.resid_eff_scale, at.leaf_unit, at.leaf_quantization)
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
                    move.log_trans_prior_ratio,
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
    call = jax.ffi.ffi_call('HistobartGSweep', out, vmap_method='expand_dims')
    resid, leaf_tree, flags, _, _ = call(
        resid,
        at.leaf_indices,
        w,
        order,
        used + zero.astype(jnp.int32),
        tree_terms + zf,
        leaf_terms + zf,
        units + zf,
        ipt=np.int32(items_per_thread),
        threads=np.int32(threads),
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


def can_data(state) -> bool:
    """Whether `pre_step` and `resid_moments` support the model in `state`."""
    inv = state.inv_sdev_scale
    return (
        state.resid.size > 0
        and state.resid.dtype in _FLOAT_DTYPES
        and (inv is None or inv.dtype in _FLOAT_DTYPES)
    )


def _inv_operand(state):
    inv = state.inv_sdev_scale
    if inv is None:
        return jnp.zeros((1,), jnp.float32), 0
    else:
        return inv, inv.shape[0] if inv.ndim > 1 else 1


def pre_step(key, state):
    """Do bartz's `step_resid_inexact_integral` and `step_z` in one kernel."""
    register()
    TRACES['pre'] += 1
    f32 = jnp.float32
    resid = state.resid
    k = resid.shape[0] if resid.ndim > 1 else 1

    def per_k(x):
        return jnp.broadcast_to(jnp.asarray(x, f32), (k,))

    q = state.config.leaf_quantization
    if q is None:
        thr = jnp.zeros(k, f32)
    else:
        thr = 2.0 ** (q + 1) * state.resid_eff_scale / state.resid_unit
        thr = per_k(thr.astype(resid.dtype))
    # tie to a batched value what the kernel indexes by chain, see `gsweep`
    zero = state.forest.leaf_indices[0, 0] & 0
    par = jnp.concatenate(
        [thr, per_k(state.resid_unit), per_k(state.inv_sdev_unit)]
    ) + zero.astype(f32)
    inv, inv_comps = _inv_operand(state)
    attrs = dict(k=np.int32(k), inv_comps=np.int32(inv_comps))
    ms_out = jax.ShapeDtypeStruct((k,), f32)

    if state.z is None:
        call = jax.ffi.ffi_call('HistobartMs', ms_out, vmap_method='expand_dims')
        ms = _vary(state.config, call(resid, inv, par, **attrs))
        z = None
    else:
        if state.binary_indices is None:
            bidx = jnp.arange(k, dtype=jnp.int32)
        else:
            bidx = state.binary_indices.astype(jnp.int32)
        err = state.error_scale
        if err is None:
            err, err_comps = jnp.zeros((1,), f32), 0
        else:
            err_comps = err.shape[0] if err.ndim > 1 else 1
        out = (
            jax.ShapeDtypeStruct(resid.shape, resid.dtype),
            jax.ShapeDtypeStruct(state.z.shape, f32),
            ms_out,
        )
        if state.config.data_sharded:
            # like bartz, decorrelate the seed across the data shards
            key = random.fold_in(key, lax.axis_index('data'))
        call = jax.ffi.ffi_call('HistobartZ', out, vmap_method='expand_dims')
        resid, z, ms = call(
            resid,
            state.z,
            state.y,
            inv,
            err,
            bidx,
            par,
            random.key_data(key).astype(jnp.uint32) + zero.astype(jnp.uint32),
            err_comps=np.int32(err_comps),
            **attrs,
        )
        resid, z, ms = _vary(state.config, resid, z, ms)

    if state.config.data_sharded:
        ms = lax.psum(ms, 'data')
    ms = ms.reshape(resid.shape[:-1]) / jnp.maximum(state.n_non_missing, 1)
    if state.forest.used_trees is not None:
        num_trees, _ = state.forest.var_tree.shape
        ms *= state.forest.used_trees / num_trees
    return replace(
        state,
        resid=resid,
        z=z,
        resid_inexact_integral=state.resid_inexact_integral + ms,
    )


def resid_moments(state, full: bool):
    """Sum over the datapoints the squares of the residuals over the error scales.

    Returns the `(k, k)` matrix of second moments if `full`, else their
    diagonal with the shape of the leading axes of the residuals; in the
    units the residuals and the scales are stored in.
    """
    register()
    TRACES['cov'] += 1
    resid = state.resid
    k = resid.shape[0] if resid.ndim > 1 else 1
    inv, inv_comps = _inv_operand(state)
    shape = (k, k) if full else (k,)
    call = jax.ffi.ffi_call(
        'HistobartCov',
        jax.ShapeDtypeStruct(shape, jnp.float32),
        vmap_method='expand_dims',
    )
    out = call(
        resid,
        inv,
        k=np.int32(k),
        full=np.int32(full),
        inv_comps=np.int32(inv_comps),
    )
    if state.config.data_sharded:
        out = lax.psum(_vary(state.config, out), 'data')
    return out if full else out.reshape(resid.shape[:-1])


def sample_precision(key, prior, count, scatter, unit, *, mult=None, fixed=None, eff=None):
    """Do bartz's `sample_wishart_posterior` in one kernel.

    The scatter is multiplied by the outer product of `unit` with itself and
    by `mult`. `fixed` marks components held at 1. With `eff` (the scales of
    the residuals and the sum of the precision scales), also do
    `step_resid_eff_scale`.
    """
    register()
    TRACES['wishart'] += 1
    f32, i32 = jnp.float32, jnp.int32
    rate = prior.rate
    if rate.ndim == 2:
        k, _ = rate.shape
        mode = 1 if isinstance(prior, _state.DiagWishart) else 2
    else:
        k, mode = 1, 0
    key_data = random.key_data(key).astype(jnp.uint32)
    # tie to a batched value what the kernel indexes by chain
    eff_in, prec_sum = (jnp.zeros((1,)), jnp.zeros((1,))) if eff is None else eff
    zi = key_data[0].astype(i32) & 0
    for x in (rate, count, scatter, unit, mult, fixed, prec_sum, eff_in, prior.nu):
        if x is not None:
            x = jnp.ravel(x)[0]
            zi += (x != x).astype(i32) & 0
    zf = zi.astype(f32)
    key_data += zi.astype(jnp.uint32)

    def dummy(dtype=f32):
        return jnp.zeros((1,), dtype)

    out = (
        jax.ShapeDtypeStruct(rate.shape, f32),
        jax.ShapeDtypeStruct(jnp.shape(eff_in), f32),
        jax.ShapeDtypeStruct((2, k, k), f32),
    )
    call = jax.ffi.ffi_call('HistobartWishart', out, vmap_method='expand_dims')
    value, eff_out, _ = call(
        key_data,
        jnp.stack([prior.nu, prior.inv_wishart_marginal_nu]).astype(f32) + zf,
        rate + zf,
        jnp.atleast_1d(count).astype(i32) + zi,
        scatter.reshape((k, k) if mode == 2 else (k,)) + zf,
        jnp.atleast_1d(unit).astype(f32) + zf,
        dummy(i32) if mult is None else jnp.atleast_1d(mult).astype(i32) + zi,
        dummy(i32) if fixed is None else fixed.astype(i32) + zi,
        jnp.atleast_1d(prec_sum).astype(f32) + zf,
        eff_in + zf,
        k=np.int32(k),
        mode=np.int32(mode),
        has_mult=np.int32(mult is not None),
        has_fixed=np.int32(fixed is not None),
        do_eff=np.int32(eff is not None),
    )
    return value, eff_out


def error_cov_step(key, state, full: bool):
    """Do bartz's `step_error_cov_inv` with kernels only."""
    moments = resid_moments(state, full)
    fixed = None
    if not full and state.binary_indices is not None:
        k, _ = state.error_cov_inv.rate.shape
        fixed = jnp.zeros(k, jnp.int32).at[state.binary_indices].set(1)
    prec, eff = sample_precision(
        key,
        state.error_cov_inv,
        state.n_non_missing,
        moments,
        state.resid_unit * state.inv_sdev_unit,
        fixed=fixed,
        eff=(state.resid_eff_scale, state.sum_diag_prec_scale),
    )
    return replace(
        state,
        resid_eff_scale=eff,
        error_cov_inv=replace(state.error_cov_inv, value=prec),
    )


def can_tree_prior(forest) -> bool:
    """Whether `tree_prior_step` supports the forest."""
    prior = forest.sum_trees_prior_cov_inv
    return (
        forest.leaf_tree.size > 0
        and forest.leaf_tree.dtype in _FLOAT_DTYPES
        and forest.split_tree.dtype in _INDEX_DTYPES
        and (prior.rate.ndim == 0 or not isinstance(prior, _state.DiagWishart))
    )


def tree_prior_step(key, state):
    """Do bartz's `step_sum_trees_prior_cov_inv` with kernels only."""
    register()
    forest = state.forest
    prior = forest.sum_trees_prior_cov_inv
    leaf_tree = forest.leaf_tree
    k = leaf_tree.shape[1] if leaf_tree.ndim == 3 else 1
    used = _used(forest)
    out = (
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((k, k), jnp.float32),
    )
    call = jax.ffi.ffi_call('HistobartScatter', out, vmap_method='expand_dims')
    count, scatter = call(leaf_tree, forest.split_tree, used, k=np.int32(k))
    prec, _ = sample_precision(
        key, prior, count, scatter, forest.leaf_unit, mult=used
    )
    return replace(
        state, forest=replace(forest, sum_trees_prior_cov_inv=replace(prior, value=prec))
    )


def can_propose(forest) -> bool:
    """Whether `propose` supports the forest."""
    blocked = forest.blocked_vars
    return (
        forest.var_tree.size > 0
        and (forest.sparsity.log_s is None or forest.sparsity.log_s.dtype == jnp.float32)
        and forest.var_tree.dtype in _INDEX_DTYPES
        and forest.split_tree.dtype in _INDEX_DTYPES
        and forest.max_split.dtype in _INDEX_DTYPES
        and (blocked is None or blocked.dtype in _INDEX_DTYPES)
    )


def _propose_call(key_data, forest, *, whole_key):
    num_trees, _ = forest.var_tree.shape
    blocked = forest.blocked_vars
    if blocked is None or blocked.size == 0:
        blocked, q = jnp.zeros((1,), jnp.uint32), 0
    else:
        q = blocked.size
    log_s = forest.sparsity.log_s
    sparse = log_s is not None
    if sparse:
        (p,) = log_s.shape
        cols = 1 << (p.bit_length() // 2)
        table_size = (p // cols + 1) * (cols + 2)
    else:
        log_s, table_size = jnp.zeros((1,), jnp.float32), 1
    out = (
        jax.ShapeDtypeStruct(forest.var_tree.shape, forest.var_tree.dtype),
        jax.ShapeDtypeStruct((num_trees, 13), jnp.int32),
        jax.ShapeDtypeStruct((num_trees, 2), jnp.float32),
        jax.ShapeDtypeStruct((num_trees, 8), jnp.int32),
        jax.ShapeDtypeStruct((table_size,), jnp.float32),
    )
    call = jax.ffi.ffi_call('HistobartPropose', out, vmap_method='expand_dims')
    return call(
        forest.var_tree,
        forest.split_tree,
        forest.affluence_tree,
        forest.max_split,
        blocked,
        forest.p_propose_grow,
        _used(forest),
        key_data,
        forest.to_prune,
        forest.move_node,
        log_s,
        q=np.int32(q),
        whole_key=np.int32(whole_key),
        sparse=np.int32(sparse),
    )[:4]


def _batched_zero(forest):
    """A zero that is batched if the forest is, to tie operands to the chains.

    Under vmap the kernels take unbatched operands with leading axes of
    length 1, so those they index by chain must be batched.
    """
    return forest.split_tree[0, 0] & 0


def _used(forest):
    num_trees, _ = forest.var_tree.shape
    zero = _batched_zero(forest).astype(jnp.int32)
    if forest.used_trees is None:
        return zero + num_trees
    else:
        return forest.used_trees.astype(jnp.int32) + zero


def _key_data(key, forest):
    zero = _batched_zero(forest).astype(jnp.uint32)
    return random.key_data(key).astype(jnp.uint32) + zero


def can_sparse(state) -> bool:
    """Whether `sparse_step` supports the model in `state`."""
    forest = state.forest
    sparsity = forest.sparsity
    return (
        sparsity.log_s is not None
        and sparsity.theta is not None
        and sparsity.log_s.dtype == jnp.float32
        and forest.var_tree.size > 0
        and forest.var_tree.dtype in _INDEX_DTYPES
        and forest.split_tree.dtype in _INDEX_DTYPES
        and forest.max_split.dtype in _INDEX_DTYPES
    )


def sparse_step(key, state):
    """Do bartz's `step_sparse` with kernels only."""
    register()
    TRACES['sparse'] += 1
    f32 = jnp.float32
    forest = state.forest
    config = state.config
    sparsity = forest.sparsity
    num_trees, num_leaves = forest.var_tree.shape
    (p,) = forest.max_split.shape
    has_theta = sparsity.rho is not None
    if has_theta:
        par = jnp.stack(
            [
                jnp.asarray(x, f32)
                for x in (sparsity.a, sparsity.b, sparsity.rho, sparsity.log_theta_range)
            ]
        )
    else:
        par = jnp.zeros((4,), f32)
    num_grid = min(max(round(320 * p**0.5), 1000), 10_000)
    on = _batched_zero(forest).astype(jnp.int32) + 1
    if config.sparse_on_at is not None:
        on *= (config.steps_done >= config.sparse_on_at).astype(jnp.int32)

    def spec(shape, dtype=f32):
        return jax.ShapeDtypeStruct(tuple(shape), dtype)

    out = (
        spec((p,)),
        spec(()),
        spec((4, p)),
        spec((2, p), jnp.uint32),
        spec((34,)),
        spec((num_trees, 4, num_leaves)),
        spec((num_grid + 1,)),
    )
    call = jax.ffi.ffi_call('HistobartSparse', out, vmap_method='expand_dims')
    log_s, theta, *_ = call(
        forest.var_tree,
        forest.split_tree,
        forest.max_split,
        sparsity.log_s,
        jnp.asarray(sparsity.theta, f32),
        par,
        on,
        _key_data(key, forest),
        augment=np.int32(config.augment),
        has_theta=np.int32(has_theta),
        num_grid=np.int32(num_grid),
    )
    return replace(
        state,
        forest=replace(forest, sparsity=replace(sparsity, log_s=log_s, theta=theta)),
    )


def propose(key, forest):
    """Do bartz's `propose_moves` in one kernel."""
    register()
    TRACES['propose'] += 1
    var_tree, im, fm, _ = _propose_call(_key_data(key, forest), forest, whole_key=0)
    return _step.Moves(
        allowed=im[:, 0] != 0,
        grow=im[:, 1] != 0,
        num_growable=im[:, 2],
        lrt_nodes=im[:, 3:6],
        lr_leaves=im[:, 6:8],
        partial_ratio=fm[:, 0],
        log_trans_prior_ratio=None,
        grow_var=im[:, 8],
        grow_split=im[:, 9],
        var_tree=var_tree,
        lrt_growable=im[:, 10:13] != 0,
        lrt_affluent=None,
        logu=fm[:, 1],
        acc=None,
        to_prune=None,
    )


def can_step_trees(state) -> bool:
    """Whether `step_trees` supports the model in `state`."""
    forest = state.forest
    ps = state.prec_scale
    return (
        can_propose(forest)
        and state.resid.size > 0
        and state.resid.dtype in _FLOAT_DTYPES
        and forest.leaf_tree.dtype in _FLOAT_DTYPES
        and forest.leaf_indices.dtype in _INDEX_DTYPES
        and state.X.dtype in _INDEX_DTYPES
        and (ps is None or ps.dtype in _FLOAT_DTYPES)
        and (forest.count_tree is None or forest.count_tree.dtype == jnp.uint32)
        and (forest.prec_tree is None or forest.prec_tree.dtype == jnp.float32)
    )


def step_trees(
    key,
    state,
    *,
    grow_items_per_thread=0,
    sweep_mode=0,
    sweep_items_per_thread=0,
    sweep_threads=0,
):
    """Do bartz's `step_trees` with kernels only."""
    register()
    TRACES['trees'] += 1
    f32, i32, u32 = jnp.float32, jnp.int32, jnp.uint32
    forest = state.forest
    config = state.config
    resid = state.resid
    mv = resid.ndim > 1
    k = resid.shape[0] if mv else 1
    num_trees, num_leaves = forest.var_tree.shape
    ps = state.prec_scale
    has_w = ps is not None
    het = has_w and ps.ndim > 1
    comps = k * k if het else 1
    mdn, mpl = forest.min_points_per_decision_node, forest.min_points_per_leaf
    has_count = mdn is not None or mpl is not None or not has_w
    kw = dict(vmap_method='expand_dims')
    zero = _batched_zero(forest)
    zf, zi = zero.astype(f32), zero.astype(i32)
    key_data = _key_data(key, forest)
    used = _used(forest)

    def spec(shape, dtype=f32):
        return jax.ShapeDtypeStruct(tuple(shape), dtype)

    def dummy(dtype=f32):
        return jnp.zeros((1,), dtype) + zero.astype(dtype)

    # propose the moves
    var_tree, im, fm, gterms = _propose_call(key_data, forest, whole_key=1)

    # apply them to the leaf indices
    idx = forest.leaf_indices
    out = [spec(idx.shape, idx.dtype), spec((num_trees,), u32)]
    gkw = dict(kw, input_output_aliases={0: 0})
    ipt = np.int32(grow_items_per_thread)
    if has_w:
        _, n = idx.shape
        out.append(spec((num_trees, 2, comps)))
        call = jax.ffi.ffi_call('HistobartGrowW', tuple(out), **gkw)
        idx, right_count, psum = call(idx, state.X, gterms, ps.reshape(comps, n), ipt=ipt)
    else:
        call = jax.ffi.ffi_call('HistobartGrow', tuple(out), **gkw)
        idx, right_count = call(idx, state.X, gterms, ipt=ipt)
        psum = dummy()
    if config.data_sharded:
        idx, right_count, psum = _vary(config, idx, right_count, psum)
        right_count = lax.psum(right_count, 'data')
        psum = lax.psum(psum, 'data') if has_w else dummy()

    # caches and terms of the moves and of the leaves
    count_in = forest.count_tree if has_count else dummy(u32)
    prec_in = forest.prec_tree if has_w else dummy()
    shards = config.mesh.shape['data'] if config.data_sharded else 1
    scalar = (
        not mv
        and not has_w
        and forest.used_trees is None
        and resid.dtype == jnp.float32
    )
    tt = 16 if scalar else 16 + 4 * k * k + 3 * k
    lt = k * k + 3 * k
    out = (
        spec(count_in.shape, u32),
        spec(prec_in.shape),
        spec((num_trees, tt)),
        spec((num_trees, num_leaves, lt)),
        spec((8 if scalar else 3 * k + k * k,)),
        spec((num_trees,), u32),
        spec((num_trees, 8), i32),
        spec((num_trees, comps)),
        spec((num_trees, num_leaves + 2, k * k + 1)),
        spec((num_trees,), u32),
    )
    quant = config.leaf_quantization
    call = jax.ffi.ffi_call('HistobartTerms', out, **kw)
    count_tree, prec_tree, tree_terms, leaf_terms, units, order, aux, _, _, pos = call(
        im,
        fm,
        forest.to_prune,
        forest.move_node,
        count_in,
        right_count,
        prec_in,
        psum,
        forest.leaf_tree,
        forest.p_nonterminal + zf,
        dummy(i32) if mdn is None else mdn + zi,
        dummy(i32) if mpl is None else mpl + zi,
        state.error_cov_inv.value + zf,
        state.inv_sdev_unit + zf,
        forest.sum_trees_prior_cov_inv.value + zf,
        used,
        forest.leaf_unit + zf,
        state.resid_unit + zf,
        state.resid_eff_scale + zf,
        dummy(i32) if quant is None else quant + zi,
        key_data,
        k=np.int32(k),
        mv=np.int32(mv),
        het=np.int32(het),
        has_w=np.int32(has_w),
        comps=np.int32(comps),
        has_count=np.int32(has_count),
        one_bin=np.int32(config.one_bin_prec_reduction),
        has_mdn=np.int32(mdn is not None),
        has_mpl=np.int32(mpl is not None),
        random_scan=np.int32(config.random_tree_scan),
        has_quant=np.int32(quant is not None),
        nmant=np.int32(jnp.finfo(resid.dtype).nmant),
        scalar=np.int32(scalar),
    )

    # loop over the trees
    leaf_dtype = forest.leaf_tree.dtype
    out = (
        spec(resid.shape, resid.dtype),
        spec((num_trees, k, num_leaves)),
        spec((num_trees, 8)),
        spec((num_trees, num_leaves, k)),
        spec((num_trees,), i32),
    )
    shard_dev = lax.axis_index('data').astype(i32).reshape(1) + zi if shards > 1 else None
    if shards > 1 and scalar:
        # the kernels of the devices sum the reductions of each tree among
        # themselves
        TRACES['shard'] += 1
        call = jax.ffi.ffi_call('HistobartSweepShard', out, **kw)
        resid, leaf_out, flags, _, _ = call(
            resid + zf,
            idx,
            order,
            tree_terms,
            leaf_terms,
            units,
            shard_dev,
            key_data,
            leaf_f16=np.int32(leaf_dtype == jnp.float16),
            threads=np.int32(sweep_threads),
            ndev=np.int32(shards),
            **_attrs(sweep_mode, sweep_items_per_thread),
        )
        resid = _vary(config, resid)
    elif shards > 1:
        TRACES['shard'] += 1
        call = jax.ffi.ffi_call('HistobartGSweepShard', out, **kw)
        resid, leaf_out, flags, _, _ = call(
            resid + zero.astype(resid.dtype),
            idx,
            ps if has_w else dummy(),
            order,
            used,
            tree_terms,
            leaf_terms,
            units,
            shard_dev,
            key_data,
            ipt=np.int32(sweep_items_per_thread),
            threads=np.int32(sweep_threads),
            k=np.int32(k),
            mv=np.int32(mv),
            wmode=np.int32(2 if het else has_w),
            het=np.int32(het),
            leaf_f16=np.int32(leaf_dtype == jnp.float16),
            ndev=np.int32(shards),
        )
        resid = _vary(config, resid)
    elif scalar:
        call = jax.ffi.ffi_call('HistobartSweep', out, **kw)
        resid, leaf_out, flags, _, _ = call(
            resid + zf,
            idx,
            order,
            tree_terms,
            leaf_terms,
            units,
            leaf_f16=np.int32(leaf_dtype == jnp.float16),
            threads=np.int32(sweep_threads),
            **_attrs(sweep_mode, sweep_items_per_thread),
        )
    else:
        call = jax.ffi.ffi_call('HistobartGSweep', out, **kw)
        resid, leaf_out, flags, _, _ = call(
            resid + zero.astype(resid.dtype),
            idx,
            ps if has_w else dummy(),
            order,
            used,
            tree_terms,
            leaf_terms,
            units,
            ipt=np.int32(sweep_items_per_thread),
            threads=np.int32(sweep_threads),
            k=np.int32(k),
            mv=np.int32(mv),
            wmode=np.int32(2 if het else has_w),
            het=np.int32(het),
            leaf_f16=np.int32(leaf_dtype == jnp.float16),
        )

    # bookkeeping
    out = (
        spec(forest.leaf_tree.shape, leaf_dtype),
        spec(forest.split_tree.shape, forest.split_tree.dtype),
        spec(forest.affluence_tree.shape, jnp.bool_),
        spec((num_trees,), i32),
        spec((num_trees,), jnp.bool_),
        spec((num_trees,), i32),
        spec((num_trees,)),
        spec((num_trees,)),
        spec((4,), i32),
    )
    call = jax.ffi.ffi_call('HistobartFinish', out, **kw)
    (
        leaf_tree,
        split_tree,
        affluence_tree,
        tree_life,
        to_prune,
        move_node,
        log_lik,
        log_trans_prior,
        counts,
    ) = call(
        im,
        aux,
        tree_terms,
        flags,
        leaf_out,
        pos,
        used,
        forest.leaf_tree,
        forest.split_tree,
        forest.affluence_tree,
        forest.tree_life,
        k=np.int32(k),
    )
    save_ratios = forest.log_likelihood is not None
    forest = replace(
        forest,
        var_tree=var_tree,
        split_tree=split_tree,
        affluence_tree=affluence_tree,
        leaf_tree=leaf_tree,
        leaf_indices=idx,
        count_tree=count_tree if has_count else forest.count_tree,
        prec_tree=prec_tree if has_w else forest.prec_tree,
        to_prune=to_prune,
        move_node=move_node,
        tree_life=tree_life,
        grow_prop_count=counts[0],
        prune_prop_count=counts[1],
        grow_acc_count=counts[2],
        prune_acc_count=counts[3],
        log_trans_prior=log_trans_prior if save_ratios else None,
        log_likelihood=log_lik if save_ratios else None,
    )
    return replace(state, resid=resid, forest=forest)


def can_grow(state) -> bool:
    """Whether `grow_caches` supports the model in `state`."""
    return (
        state.resid.size > 0
        and state.forest.leaf_indices.dtype in _INDEX_DTYPES
        and state.X.dtype in _INDEX_DTYPES
        and (state.prec_scale is None or state.prec_scale.dtype in _FLOAT_DTYPES)
    )


def grow_caches(state, moves, *, items_per_thread: int = 0) -> dict:
    """Update the leaf indices and the caches of counts and precisions per leaf.

    Implements bartz's `update_leaf_indices_and_related_caches` with one
    kernel; returns the fields of its output.
    """
    register()
    TRACES['grow' if state.prec_scale is None else 'grow_w'] += 1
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
    kw = dict(vmap_method='expand_dims', input_output_aliases={0: 0})
    ipt = np.int32(items_per_thread)
    prec_scale = state.prec_scale
    if prec_scale is None:
        call = jax.ffi.ffi_call('HistobartGrow', tuple(out), **kw)
        leaf_indices, right_count = call(forest.leaf_indices, state.X, terms, ipt=ipt)
        psum = None
    else:
        *kk, n = prec_scale.shape
        comps = int(np.prod(kk, dtype=int))
        out.append(jax.ShapeDtypeStruct((num_trees, 2, comps), jnp.float32))
        call = jax.ffi.ffi_call('HistobartGrowW', tuple(out), **kw)
        leaf_indices, right_count, psum = call(
            forest.leaf_indices, state.X, terms, prec_scale.reshape(comps, n), ipt=ipt
        )
        if state.config.data_sharded:
            psum = lax.psum(_vary(state.config, psum), 'data')
        psum = jnp.moveaxis(psum.reshape(num_trees, 2, *kk), 1, -1)  # (T, *kk, 2)
    leaf_indices, right_count = _vary(state.config, leaf_indices, right_count)
    if state.config.data_sharded:
        right_count = lax.psum(right_count, 'data')

    def keep_unused(new, old):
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
            forest.count_tree, to_prune, forest.move_node
        )
        count_tree, lrt = _step.set_move_counts(
            count_tree, replace(moves, grow=grow_move), right_count
        )
        count_tree = keep_unused(count_tree, forest.count_tree)
        move_counts = _step.Counts(lrt=lrt)

    prec_tree, move_prec = forest.prec_tree, None
    if psum is not None:
        tree = _step.apply_moves_to_leaf_sums(forest.prec_tree, to_prune, forest.move_node)
        nd = tree.ndim - 2
        g = grow_move.reshape(-1, *[1] * nd)
        take = jax.vmap(lambda t, i: t.at[..., i].get(mode='fill', fill_value=0))
        cached = take(tree, lr_leaves)  # (T, *kk, 2)
        cached_total = jnp.where(g, cached[..., 0], cached[..., 0] + cached[..., 1])
        if move_counts is not None and state.config.one_bin_prec_reduction:
            # like bartz: the sum of the child with fewer datapoints is the
            # reduction, the other one is derived from the cached total
            left_fewer = (move_counts.lrt[:, 0] <= move_counts.lrt[:, 1]).reshape(g.shape)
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
        put = jax.vmap(lambda t, i, v: t.at[..., i].set(v))
        prec_tree = keep_unused(put(tree, lr_leaves, lr), forest.prec_tree)
        move_prec = total
    return dict(
        leaf_indices=leaf_indices,
        count_tree=count_tree,
        move_counts=move_counts,
        prec_tree=prec_tree,
        move_prec=move_prec,
    )


@serializable
class HistocacheReduction(ReductionConfig):
    """Indexed reduce with the histobart CUDA kernels.

    Falls back to `fallback` off cuda and for unsupported dtypes.
    """

    mode: int = field(static=True, default=0)
    """Kernel strategy: 0 auto, 1 shared-memory atomics, 2 thread-private
    shared memory, 3 single-probe cache with spill."""

    items_per_thread: int = field(static=True, default=0)
    """Datapoints per thread in a block, 0 for automatic."""

    sweep: bool = field(static=True, default=False)
    """Whether to run the whole loop over trees in one kernel when the model
    allows it (needs bartz with `patches/bartz-sweep-hook.patch`)."""

    sweep_mode: int = field(static=True, default=0)
    """Histogram strategy of the sweep kernel: 0 auto, 1 warp-shared atomics,
    2 thread-private."""

    sweep_items_per_thread: int = field(static=True, default=0)
    """Target datapoints per thread in the sweep kernel, 0 for automatic."""

    sweep_threads: int = field(static=True, default=0)
    """Threads per block in the sweep kernel, 0 for automatic."""

    fused: bool = field(static=True, default=False)
    """As residuals reduction: whether to accept the moves and sample the
    leaves with one pass over the data per MCMC step, in one kernel, when the
    model allows it (needs the patched bartz). Implies `sweep` and `grow`."""

    general: bool = field(static=True, default=False)
    """Whether to use the general sweep kernel even where the scalar one
    applies (for testing)."""

    grow: bool = field(static=True, default=False)
    data: bool = field(static=True, default=False)
    propose: bool = field(static=True, default=False)
    trees: bool = field(static=True, default=False)
    """Do the passes over the data outside the tree loop with kernels."""
    """As count reduction: whether to update the leaf indices and the counts of
    the parallel stage in one kernel (needs the patched bartz)."""

    grow_items_per_thread: int = field(static=True, default=0)
    """Datapoints per thread in the grow kernel, 0 for automatic."""

    fallback: ReductionConfig = AutoBatchedReduction()
    """The reduction used where the kernels do not apply."""

    def __post_init__(self):
        # the one-pass kernel covers part of the models; the others take the
        # grow and sweep kernels
        if self.fused:
            object.__setattr__(self, 'sweep', True)
            object.__setattr__(self, 'grow', True)

    def _error_cov(self, key, state, full):
        return error_cov_step(key, state, full)

    def _can_tree_prior(self, forest):
        return _noted('tree_prior', can_tree_prior(forest), forest)

    def _tree_prior(self, key, state):
        return tree_prior_step(key, state)

    def _can_sparse(self, state):
        can = can_sparse(state)
        sparsity = state.forest.sparsity
        if sparsity.log_s is None or sparsity.theta is None:
            return can  # nothing to do
        else:
            return _noted('sparse', can, state)

    def _sparse(self, key, state):
        return sparse_step(key, state)

    def _can_step_trees(self, state):
        return _noted('step_trees', can_step_trees(state), state)

    def _step_trees(self, key, state):
        return step_trees(
            key,
            state,
            grow_items_per_thread=self.grow_items_per_thread,
            sweep_mode=self.sweep_mode,
            sweep_items_per_thread=self.sweep_items_per_thread,
            sweep_threads=self.sweep_threads,
        )

    def _can_propose(self, forest):
        return _noted('propose', can_propose(forest), forest)

    def _propose(self, key, forest):
        return propose(key, forest)

    def _can_data(self, state):
        return _noted('data', can_data(state), state)

    def _pre(self, key, state):
        return pre_step(key, state)

    def _moments(self, state, full):
        return resid_moments(state, full)

    def _can_grow(self, state):
        return _noted('grow', can_grow(state), state)

    def _grow(self, state, moves):
        return grow_caches(state, moves, items_per_thread=self.grow_items_per_thread)

    def _can_fuse(self, state):
        return self.fused and can_fuse(state)

    def _accept_moves(self, key_leaves, key_order, state, moves):
        return accept_moves(
            key_leaves,
            key_order,
            state,
            moves,
            mode=self.sweep_mode,
            items_per_thread=self.sweep_items_per_thread,
            threads=self.sweep_threads,
        )

    def _can_sweep(self, pso, at):
        return _noted('sweep', can_sweep(pso, at), pso)

    def _sweep(self, resid, at, pts, used_trees=None):
        kw = dict(items_per_thread=self.sweep_items_per_thread, threads=self.sweep_threads)
        if (
            used_trees is None
            and resid.ndim == 1
            and resid.dtype == jnp.float32
            and at.prec_scale is None
            and at.error_cov_inv is None
            and not self.general
        ):
            return sweep(resid, at, pts, mode=self.sweep_mode, **kw)
        else:
            return gsweep(resid, at, pts, used_trees, **kw)

    def _reduce(self, values, indices, /, *, size, subset=None, dtype, data_sharded):
        check_dtype(jnp.asarray(values), dtype)
        is_count = jnp.ndim(values) == 0
        supported = indices.size > 0 and indices.dtype in _INDEX_DTYPES and (
            is_count or values.dtype == jnp.float32
        )
        fallback = partial(
            self.fallback._reduce,  # noqa: SLF001
            values,
            indices,
            size=size,
            subset=subset,
            dtype=dtype,
            data_sharded=data_sharded,
        )
        if not supported:
            _noted('reduce', False, (values, indices))
            return fallback()

        kw = dict(mode=self.mode, items_per_thread=self.items_per_thread)

        def cuda():
            if is_count:
                out = count(indices, size, **kw).astype(dtype) * jnp.asarray(values, dtype)
            else:
                idx = jnp.broadcast_to(indices, values.shape)
                out = sum_by_index(values, idx, size, **kw).astype(dtype)
            if subset is not None:
                out = jnp.take(out, subset, axis=-1, mode='fill', fill_value=0)
            if data_sharded:
                out = lax.psum(out, 'data')
            return out

        # resolved at trace time: `lax.platform_dependent` inside the vmapped
        # loop over trees costs a host round trip per call
        return cuda() if jax.default_backend() == 'gpu' else fallback()
