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

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, TypeVar

import jax
import numpy as np
from jax import lax, random, vmap
from jax import numpy as jnp
from jaxtyping import Array, DTypeLike, Key, Shaped

from bartz.grove import node_to_leaf_index
from bartz.mcmcstep import _state, _step
from bartz.mcmcstep._cuda._library import load_library
from bartz.mcmcstep._moves import Moves
from bartz.mcmcstep._state import DiagWishart, Forest, State, StepConfig, Wishart

INDEX_DTYPES = (jnp.uint8, jnp.uint16, jnp.uint32)
FLOAT_DTYPES = (jnp.float16, jnp.float32)
TRACES = dict(
    sweep=0,
    gsweep=0,
    grow=0,
    grow_w=0,
    fused=0,
    pre=0,
    cov=0,
    propose=0,
    trees=0,
    wishart=0,
    sparse=0,
    shard=0,
)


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


def noted(name: str, can: bool, obj: object) -> bool:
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


def sum_by_index(
    values: Shaped[Array, '...'],
    indices: Shaped[Array, '...'],
    size: int,
    *,
    mode: int = 0,
    items_per_thread: int = 0,
) -> Shaped[Array, '...']:
    """Sum float32 `values[..., n]` into `size` bins given by `indices[..., n]`."""
    load_library()
    out = jax.ShapeDtypeStruct((*values.shape[:-1], size), jnp.float32)
    call = jax.ffi.ffi_call('BartzSum', out, vmap_method='broadcast_all')
    return call(values, indices, **_attrs(mode, items_per_thread))


def count(
    indices: Shaped[Array, '...'],
    size: int,
    *,
    mode: int = 0,
    items_per_thread: int = 0,
) -> Shaped[Array, '...']:
    """Count the occurrences of each bin in `indices[..., n]`."""
    load_library()
    out = jax.ShapeDtypeStruct((*indices.shape[:-1], size), jnp.uint32)
    call = jax.ffi.ffi_call('BartzCount', out, vmap_method='broadcast_all')
    return call(indices, **_attrs(mode, items_per_thread))


def _units(*values: Shaped[Array, '...'] | float | int) -> Shaped[Array, '...']:
    """Stack scalars into the 8 per-row terms of the sweep kernel."""
    terms = [jnp.asarray(v, jnp.float32).reshape(()) for v in values]
    terms += [jnp.zeros((), jnp.float32)] * (8 - len(terms))
    return jnp.stack(terms)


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


def can_fuse(state: State) -> bool:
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
        and forest.leaf_indices.dtype in INDEX_DTYPES
        and state.X.dtype in INDEX_DTYPES
    )


def accept_moves(  # noqa: PLR0915
    key_leaves: Key[Array, '...'],
    key_order: Key[Array, '...'],
    state: State,
    moves: Moves,
    *,
    mode: int = 0,
    items_per_thread: int = 0,
    threads: int = 0,
) -> tuple[State, Moves]:
    """Accept the moves and sample the leaves with one pass over the data.

    Replaces bartz's `accept_moves_parallel_stage` and
    `accept_moves_sequential_stage`, drawing the same random numbers.

    Parameters
    ----------
    key_leaves
    key_order
        The keys of the two stages.
    state
        The MCMC state.
    moves
        The proposed moves.
    mode
    items_per_thread
    threads
        The launch parameters, see `CudaReduction`.

    Returns
    -------
    The state and the moves, like `accept_moves_sequential_stage`.
    """
    load_library()
    f32, i32 = jnp.float32, jnp.int32
    forest = state.forest
    num_trees, num_leaves = forest.var_tree.shape
    leaf_dtype = forest.leaf_tree.dtype
    save_ratios = forest.log_likelihood is not None

    # like the parallel stage, but for what depends on the counts
    leaf_tree = _step.adapt_leaf_trees_to_grow_indices(forest.leaf_tree, moves)
    count_tree = _step.apply_moves_to_leaf_sums(
        nnone(forest.count_tree), forest.to_prune, forest.move_node
    )
    lr = moves.lr_leaves
    cached = vmap(lambda t, i: t.at[i].get(mode='fill', fill_value=0))(count_tree, lr)
    affluent = (moves.lrt_nodes < num_leaves) & moves.lrt_growable
    pnt = vmap(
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
    at_gather = vmap(lambda t, i: t[i])
    prev_leaf = forest.leaf_unit * leaf_tree.astype(f32)
    count_lr = lax.bitcast_convert_type(at_gather(count_tree, gather), f32)
    prev_lr = at_gather(prev_leaf, gather)
    tree_terms = jnp.stack(
        [
            nnone(moves.partial_ratio) * prior_ratio,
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
        'BartzStep', out, vmap_method='expand_dims', input_output_aliases={1: 1}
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
        inverse = (
            jnp.zeros_like(order)
            .at[order]
            .set(jnp.arange(num_trees, dtype=order.dtype), unique_indices=True)
        )
        leaf_tree, flags, counts = (a[inverse, ...] for a in (leaf_tree, flags, counts))

    allowed = flags[:, 3] != 0
    log_trans_prior = flags[:, 4]
    count_tree = vmap(lambda t, i, v: t.at[i].set(v))(count_tree, lr, counts[:, :2])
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


def sweep(
    resid: Shaped[Array, '...'],
    at: _step.SeqStageInAllTrees,
    pts: _step.SeqStageInPerTree,
    *,
    mode: int = 0,
    items_per_thread: int = 0,
    threads: int = 0,
) -> tuple:
    """Run bartz's sequential stage for all trees in one kernel.

    Parameters
    ----------
    resid
        The residuals, float32 ``(n,)``.
    at
    pts
        bartz's `SeqStageInAllTrees` and (in scan order) `SeqStageInPerTree`.
    mode
    items_per_thread
    threads
        The launch parameters, see `CudaReduction`.

    Returns
    -------
    The updated residuals, and the new leaves, acceptance flags, prune flags and log likelihood ratios per tree.
    """
    load_library()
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
                    nnone(move.log_trans_prior_ratio),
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
    call = jax.ffi.ffi_call('BartzSweep', out, vmap_method='broadcast_all')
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


def _gather_set(
    lr: Shaped[Array, '...'], num_leaves: int
) -> tuple[Shaped[Array, '...'], Shaped[Array, '...']]:
    """Leaves to gather from (out of bounds wrap and clamp) and to set (or -1)."""
    in_bounds = (lr >= -num_leaves) & (lr < num_leaves)
    gather = jnp.clip(jnp.where(lr < 0, lr + num_leaves, lr), 0, num_leaves - 1)
    return gather, jnp.where(in_bounds, gather, -1)


def can_sweep(pso: _step.ParallelStageOut, at: _step.SeqStageInAllTrees) -> bool:
    """Whether `sweep` or `gsweep` support the model."""
    state = pso.state
    return (
        state.resid.size > 0
        and state.resid.dtype in FLOAT_DTYPES
        and state.forest.leaf_tree.dtype in FLOAT_DTYPES
        and state.forest.leaf_indices.dtype in INDEX_DTYPES
        and (at.prec_scale is None or at.prec_scale.dtype in FLOAT_DTYPES)
        and not at.data_sharded
    )


def gsweep(  # noqa: PLR0915
    resid: Shaped[Array, '...'],
    at: _step.SeqStageInAllTrees,
    pts: _step.SeqStageInPerTree,
    used_trees: Shaped[Array, '...'] | None = None,
    *,
    items_per_thread: int = 0,
    threads: int = 0,
) -> tuple:
    """Run bartz's sequential stage for all trees in one kernel, for any model.

    Like `sweep`, with multivariate responses ``(k, n)``, error scales
    (``at.prec_scale``), float16 residuals and a number of trees in use.
    """
    load_library()
    TRACES['gsweep'] += 1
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


def can_data(state: State) -> bool:
    """Whether `pre_step` and `resid_moments` support the model in `state`."""
    inv = state.inv_sdev_scale
    return (
        state.resid.size > 0
        and state.resid.dtype in FLOAT_DTYPES
        and (inv is None or inv.dtype in FLOAT_DTYPES)
    )


def _inv_operand(state: State) -> tuple[Shaped[Array, '...'], int]:
    inv = state.inv_sdev_scale
    if inv is None:
        return jnp.zeros((1,), jnp.float32), 0
    else:
        return inv, inv.shape[0] if inv.ndim > 1 else 1


def pre_step(key: Key[Array, '...'], state: State) -> State:
    """Do bartz's `step_resid_inexact_integral` and `step_z` in one kernel."""
    load_library()
    TRACES['pre'] += 1
    f32 = jnp.float32
    resid = state.resid
    k = resid.shape[0] if resid.ndim > 1 else 1

    def per_k(x: Shaped[Array, '...'] | float) -> Shaped[Array, '...']:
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
        call = jax.ffi.ffi_call('BartzMs', ms_out, vmap_method='expand_dims')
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
        call = jax.ffi.ffi_call('BartzZ', out, vmap_method='expand_dims')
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


def resid_moments(state: State, full: bool) -> Shaped[Array, '...']:
    """Sum over the datapoints the squares of the residuals over the error scales.

    Returns the `(k, k)` matrix of second moments if `full`, else their
    diagonal with the shape of the leading axes of the residuals; in the
    units the residuals and the scales are stored in.
    """
    load_library()
    TRACES['cov'] += 1
    resid = state.resid
    k = resid.shape[0] if resid.ndim > 1 else 1
    inv, inv_comps = _inv_operand(state)
    shape = (k, k) if full else (k,)
    call = jax.ffi.ffi_call(
        'BartzCov', jax.ShapeDtypeStruct(shape, jnp.float32), vmap_method='expand_dims'
    )
    out = call(
        resid, inv, k=np.int32(k), full=np.int32(full), inv_comps=np.int32(inv_comps)
    )
    if state.config.data_sharded:
        out = lax.psum(_vary(state.config, out), 'data')
    return out if full else out.reshape(resid.shape[:-1])


def sample_precision(
    key: Key[Array, '...'],
    prior: Wishart | DiagWishart,
    count: Shaped[Array, '...'],
    scatter: Shaped[Array, '...'],
    unit: Shaped[Array, '...'],
    *,
    mult: Shaped[Array, '...'] | None = None,
    fixed: Shaped[Array, '...'] | None = None,
    eff: tuple[Shaped[Array, '...'], Shaped[Array, '...']] | None = None,
) -> tuple:
    """Do bartz's `sample_wishart_posterior` in one kernel.

    The scatter is multiplied by the outer product of `unit` with itself and
    by `mult`. `fixed` marks components held at 1. With `eff` (the scales of
    the residuals and the sum of the precision scales), also do
    `step_resid_eff_scale`.
    """
    load_library()
    TRACES['wishart'] += 1
    f32, i32 = jnp.float32, jnp.int32
    rate = nnone(prior.rate)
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
            first = jnp.ravel(x)[0]
            zi += jnp.isnan(first).astype(i32) & 0
    zf = zi.astype(f32)
    key_data += zi.astype(jnp.uint32)

    def dummy(dtype: DTypeLike = f32) -> Shaped[Array, '...']:
        return jnp.zeros((1,), dtype)

    out = (
        jax.ShapeDtypeStruct(rate.shape, f32),
        jax.ShapeDtypeStruct(jnp.shape(eff_in), f32),
        jax.ShapeDtypeStruct((2, k, k), f32),
    )
    call = jax.ffi.ffi_call('BartzWishart', out, vmap_method='expand_dims')
    value, eff_out, _ = call(
        key_data,
        jnp.stack([nnone(prior.nu), nnone(prior.inv_wishart_marginal_nu)]).astype(f32)
        + zf,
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


def error_cov_step(key: Key[Array, '...'], state: State, full: bool) -> State:
    """Do bartz's `step_error_cov_inv` with kernels only."""
    moments = resid_moments(state, full)
    fixed = None
    if not full and state.binary_indices is not None:
        k, _ = nnone(state.error_cov_inv.rate).shape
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


def can_tree_prior(forest: Forest) -> bool:
    """Whether `tree_prior_step` supports the forest."""
    prior = forest.sum_trees_prior_cov_inv
    return (
        forest.leaf_tree.size > 0
        and forest.leaf_tree.dtype in FLOAT_DTYPES
        and forest.split_tree.dtype in INDEX_DTYPES
        and (nnone(prior.rate).ndim == 0 or not isinstance(prior, _state.DiagWishart))
    )


def tree_prior_step(key: Key[Array, '...'], state: State) -> State:
    """Do bartz's `step_sum_trees_prior_cov_inv` with kernels only."""
    load_library()
    forest = state.forest
    prior = forest.sum_trees_prior_cov_inv
    leaf_tree = forest.leaf_tree
    k = leaf_tree.shape[1] if leaf_tree.ndim == 3 else 1
    used = _used(forest)
    out = (
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((k, k), jnp.float32),
    )
    call = jax.ffi.ffi_call('BartzScatter', out, vmap_method='expand_dims')
    count, scatter = call(leaf_tree, forest.split_tree, used, k=np.int32(k))
    prec, _ = sample_precision(key, prior, count, scatter, forest.leaf_unit, mult=used)
    return replace(
        state,
        forest=replace(forest, sum_trees_prior_cov_inv=replace(prior, value=prec)),
    )


def can_propose(forest: Forest) -> bool:
    """Whether `propose` supports the forest."""
    blocked = forest.blocked_vars
    return (
        forest.var_tree.size > 0
        and (
            forest.sparsity.log_s is None or forest.sparsity.log_s.dtype == jnp.float32
        )
        and forest.var_tree.dtype in INDEX_DTYPES
        and forest.split_tree.dtype in INDEX_DTYPES
        and forest.max_split.dtype in INDEX_DTYPES
        and (blocked is None or blocked.dtype in INDEX_DTYPES)
    )


def _propose_call(
    key_data: Shaped[Array, '...'], forest: Forest, *, whole_key: int
) -> Sequence[Shaped[Array, '...']]:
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
    call = jax.ffi.ffi_call('BartzPropose', out, vmap_method='expand_dims')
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


def _batched_zero(forest: Forest) -> Shaped[Array, '...']:
    """Return a zero that is batched if the forest is, to tie operands to the chains.

    Under vmap the kernels take unbatched operands with leading axes of
    length 1, so those they index by chain must be batched.
    """
    return forest.split_tree[0, 0] & 0


def _used(forest: Forest) -> Shaped[Array, '...']:
    num_trees, _ = forest.var_tree.shape
    zero = _batched_zero(forest).astype(jnp.int32)
    if forest.used_trees is None:
        return zero + num_trees
    else:
        return forest.used_trees.astype(jnp.int32) + zero


def _key_data(key: Key[Array, '...'], forest: Forest) -> Shaped[Array, '...']:
    zero = _batched_zero(forest).astype(jnp.uint32)
    return random.key_data(key).astype(jnp.uint32) + zero


def can_sparse(state: State) -> bool:
    """Whether `sparse_step` supports the model in `state`."""
    forest = state.forest
    sparsity = forest.sparsity
    return (
        sparsity.log_s is not None
        and sparsity.theta is not None
        and sparsity.log_s.dtype == jnp.float32
        and forest.var_tree.size > 0
        and forest.var_tree.dtype in INDEX_DTYPES
        and forest.split_tree.dtype in INDEX_DTYPES
        and forest.max_split.dtype in INDEX_DTYPES
    )


def sparse_step(key: Key[Array, '...'], state: State) -> State:
    """Do bartz's `step_sparse` with kernels only."""
    load_library()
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
                for x in (
                    sparsity.a,
                    sparsity.b,
                    sparsity.rho,
                    sparsity.log_theta_range,
                )
            ]
        )
    else:
        par = jnp.zeros((4,), f32)
    num_grid = min(max(round(320 * p**0.5), 1000), 10_000)
    on = _batched_zero(forest).astype(jnp.int32) + 1
    if config.sparse_on_at is not None:
        on *= (config.steps_done >= config.sparse_on_at).astype(jnp.int32)

    def spec(shape: Sequence[int], dtype: DTypeLike = f32) -> jax.ShapeDtypeStruct:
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
    call = jax.ffi.ffi_call('BartzSparse', out, vmap_method='expand_dims')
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


def propose(key: Key[Array, '...'], forest: Forest) -> Moves:
    """Do bartz's `propose_moves` in one kernel."""
    load_library()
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


def can_step_trees(state: State) -> bool:
    """Whether `step_trees` supports the model in `state`."""
    forest = state.forest
    ps = state.prec_scale
    return (
        can_propose(forest)
        and state.resid.size > 0
        and state.resid.dtype in FLOAT_DTYPES
        and forest.leaf_tree.dtype in FLOAT_DTYPES
        and forest.leaf_indices.dtype in INDEX_DTYPES
        and state.X.dtype in INDEX_DTYPES
        and (ps is None or ps.dtype in FLOAT_DTYPES)
        and (forest.count_tree is None or forest.count_tree.dtype == jnp.uint32)
        and (forest.prec_tree is None or forest.prec_tree.dtype == jnp.float32)
    )


def step_trees(  # noqa: PLR0915
    key: Key[Array, '...'],
    state: State,
    *,
    grow_items_per_thread: int = 0,
    sweep_mode: int = 0,
    sweep_items_per_thread: int = 0,
    sweep_threads: int = 0,
) -> State:
    """Do bartz's `step_trees` with kernels only."""
    load_library()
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
    kw: dict = dict(vmap_method='expand_dims')
    zero = _batched_zero(forest)
    zf, zi = zero.astype(f32), zero.astype(i32)
    key_data = _key_data(key, forest)
    used = _used(forest)

    def spec(shape: Sequence[int], dtype: DTypeLike = f32) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(tuple(shape), dtype)

    def dummy(dtype: DTypeLike = f32) -> Shaped[Array, '...']:
        return jnp.zeros((1,), dtype) + zero.astype(dtype)

    # propose the moves
    var_tree, im, fm, gterms = _propose_call(key_data, forest, whole_key=1)

    # apply them to the leaf indices
    idx = forest.leaf_indices
    out = [spec(idx.shape, idx.dtype), spec((num_trees,), u32)]
    gkw: dict = dict(kw, input_output_aliases={0: 0})
    ipt = np.int32(grow_items_per_thread)
    if has_w:
        _, n = idx.shape
        out.append(spec((num_trees, 2, comps)))
        call = jax.ffi.ffi_call('BartzGrowW', tuple(out), **gkw)
        idx, right_count, psum = call(
            idx, state.X, gterms, ps.reshape(comps, n), ipt=ipt
        )
    else:
        call = jax.ffi.ffi_call('BartzGrow', tuple(out), **gkw)
        idx, right_count = call(idx, state.X, gterms, ipt=ipt)
        psum = dummy()
    if config.data_sharded:
        idx, right_count, psum = _vary(config, idx, right_count, psum)
        right_count = lax.psum(right_count, 'data')
        psum = lax.psum(psum, 'data') if has_w else dummy()

    # caches and terms of the moves and of the leaves
    count_in = nnone(forest.count_tree) if has_count else dummy(u32)
    prec_in = nnone(forest.prec_tree) if has_w else dummy()
    shards = nnone(config.mesh).shape['data'] if config.data_sharded else 1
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
    call = jax.ffi.ffi_call('BartzTerms', out, **kw)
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
    shard_dev = (
        lax.axis_index('data').astype(i32).reshape(1) + zi if shards > 1 else None
    )
    if shards > 1 and scalar:
        # the kernels of the devices sum the reductions of each tree among
        # themselves
        TRACES['shard'] += 1
        call = jax.ffi.ffi_call('BartzSweepShard', out, **kw)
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
        call = jax.ffi.ffi_call('BartzGSweepShard', out, **kw)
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
        call = jax.ffi.ffi_call('BartzSweep', out, **kw)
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
        call = jax.ffi.ffi_call('BartzGSweep', out, **kw)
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
    call = jax.ffi.ffi_call('BartzFinish', out, **kw)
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


def can_grow(state: State) -> bool:
    """Whether `grow_caches` supports the model in `state`."""
    return (
        state.resid.size > 0
        and state.forest.leaf_indices.dtype in INDEX_DTYPES
        and state.X.dtype in INDEX_DTYPES
        and (state.prec_scale is None or state.prec_scale.dtype in FLOAT_DTYPES)
    )


def grow_caches(state: State, moves: Moves, *, items_per_thread: int = 0) -> dict:  # noqa: PLR0915
    """Update the leaf indices and the caches of counts and precisions per leaf.

    Implements bartz's `update_leaf_indices_and_related_caches` with one
    kernel; returns the fields of its output.
    """
    load_library()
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
    kw: dict = dict(vmap_method='expand_dims', input_output_aliases={0: 0})
    ipt = np.int32(items_per_thread)
    prec_scale = state.prec_scale
    if prec_scale is None:
        call = jax.ffi.ffi_call('BartzGrow', tuple(out), **kw)
        leaf_indices, right_count = call(forest.leaf_indices, state.X, terms, ipt=ipt)
        psum = None
    else:
        *kk, n = prec_scale.shape
        comps = int(np.prod(kk, dtype=int))
        out.append(jax.ShapeDtypeStruct((num_trees, 2, comps), jnp.float32))
        call = jax.ffi.ffi_call('BartzGrowW', tuple(out), **kw)
        leaf_indices, right_count, psum = call(
            forest.leaf_indices, state.X, terms, prec_scale.reshape(comps, n), ipt=ipt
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
