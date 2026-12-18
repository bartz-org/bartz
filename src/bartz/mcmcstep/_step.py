# bartz/src/bartz/mcmcstep/_step.py
#
# Copyright (c) 2024-2026, The Bartz Contributors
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

"""Implement `step`, `step_trees`, and the accept-reject logic."""

import math
from dataclasses import replace
from functools import partial
from typing import Literal

from equinox import AbstractVar
from jax import default_backend, lax, named_call, random, tree, vmap
from jax import numpy as jnp
from jax.nn import log_softmax
from jax.scipy.special import logsumexp
from jaxtyping import (
    Array,
    Bool,
    Float,
    Float32,
    Int32,
    Integer,
    Key,
    Shaped,
    UInt,
    UInt32,
)

from bartz._jaxext import (
    InPlace,
    Module,
    cpu_barrier,
    field,
    float32_matmuls,
    forbid_x64,
    jit,
    minimal_unsigned_arange,
    sequential_vmap,
    sliced_map,
    solve_triangular,
    split,
    truncated_normal_onesided,
    variable_length_scan,
    variable_length_update,
    vmap_max,
)
from bartz._jaxext.random import categorical, loggamma, poisson
from bartz.grove import is_leaf_used, node_to_leaf_index, var_histogram
from bartz.mcmcstep._cuda import CudaReduction
from bartz.mcmcstep._moves import Moves, propose_moves, split_range
from bartz.mcmcstep._reduction import (
    AutoOneHotOrPopcountReduction,
    PopcountReduction,
    ReductionConfig,
)
from bartz.mcmcstep._state import (
    DiagWishart,
    Forest,
    State,
    StepConfig,
    Wishart,
    chol_with_gersh,
    default_parallel_block_size,
    leaf_prior_precision,
    num_used_trees,
    parallel_min_blocks,
    round_to_pow2,
    scaled_error_cov_inv,
    shard_map_state,
    split_key_for_chains,
    used_trees_mask,
    vmap_chains,
)


@jit(donate_argnums=(1,))
@forbid_x64
@split_key_for_chains
@shard_map_state
@vmap_chains
@float32_matmuls
def step(key: Key[Array, ''], state: State) -> State:
    """
    Do one MCMC step.

    Parameters
    ----------
    key
        A jax random key.
    state
        A BART mcmc state, as created by `init`.

    Returns
    -------
    The new BART mcmc state.

    Notes
    -----
    The memory of the input state is re-used for the output state, so the input
    state can not be used any more after calling `step`. All this applies
    outside of `jax.jit`.
    """
    keys = split(key, 5)

    config = data_config(state)
    if config is None:
        state = step_resid_inexact_integral(state)
        state = step_z(keys.pop(), state)
    else:
        state = config._pre(keys.pop(), state)  # noqa: SLF001
    state = step_trees(keys.pop(), state)

    state = step_sum_trees_prior_cov_inv(keys.pop(), state)
    state = step_error_cov_inv(keys.pop(), state)
    state = step_sparse(keys.pop(), state)
    return step_config(state)


def cuda_config(config: ReductionConfig) -> CudaReduction | None:
    """Return `config` if it asks for the CUDA kernels and they can run."""
    if isinstance(config, CudaReduction) and default_backend() == 'gpu':
        return config
    else:
        return None


def data_config(state: State) -> CudaReduction | None:
    """Return the config of the kernels for the updates other than the trees, if any."""
    config = cuda_config(state.config.resid_reduction_config)
    if config is not None and config.data and config._can_data(state):  # noqa: SLF001
        return config
    else:
        return None


@named_call
def step_resid_inexact_integral(state: State) -> State:
    """Accumulate the mean square of the residuals subject to rounding.

    Adds to `State.resid_inexact_integral` the current mean square of the
    residuals at or above ``2^(leaf_quantization+1)`` (in
    `State.resid_eff_scale` units), below which the running residual updates
    are exact because the `State.resid` dtype spacing still matches the leaf
    quantum. Without quantization every update rounds and all residuals count.
    """
    # filter away residuals below quantization threshold
    q = state.config.leaf_quantization
    resid = state.resid
    if q is None:
        inexact = resid
    else:
        # the quantization grid follows `resid_eff_scale` while `resid` stays
        # in `resid_unit` units, so the threshold carries their (power of
        # two, hence exact) ratio; it is cast to the resid dtype to keep the
        # comparison from widening the n-sized array
        exact_below = 2.0 ** (q + 1) * state.resid_eff_scale / state.resid_unit
        inexact = jnp.where(
            jnp.abs(resid) >= exact_below[..., None].astype(resid.dtype), resid, 0
        )

    # mask missing datapoints if any
    if state.inv_sdev_scale is not None:
        inexact = jnp.where(state.inv_sdev_scale != 0, inexact, 0)

    # compute mean square residuals above threshold
    ms = jnp.einsum(
        '...n,...n->...', inexact, inexact, preferred_element_type=jnp.float32
    )
    if state.config.data_sharded:
        ms = lax.psum(ms, 'data')
    ms /= jnp.maximum(state.n_non_missing, 1)

    # only the trees in use update the residuals; weight each step here, as
    # `used_trees` may change from one step to the next
    if state.forest.used_trees is not None:
        num_trees, _ = state.forest.var_tree.shape
        ms *= state.forest.used_trees / num_trees

    # accumulate to the running sum
    return replace(state, resid_inexact_integral=state.resid_inexact_integral + ms)


@named_call
def step_trees(key: Key[Array, ''], state: State) -> State:
    """
    Forest sampling step of BART MCMC.

    Parameters
    ----------
    key
        A jax random key.
    state
        A BART mcmc state, as created by `init`.

    Returns
    -------
    The new BART mcmc state.

    Notes
    -----
    This function zeroes the proposal counters.
    """
    config = cuda_config(state.config.resid_reduction_config)
    if config is not None and config.trees and config._can_step_trees(state):  # noqa: SLF001
        return config._step_trees(key, state)  # noqa: SLF001
    keys = split(key)
    if (
        config is not None and config.propose and config._can_propose(state.forest)  # noqa: SLF001
    ):
        moves = config._propose(keys.pop(), state.forest)  # noqa: SLF001
    else:
        moves = propose_moves(keys.pop(), state.forest)
    return accept_moves_and_sample_leaves(keys.pop(), state, moves)


def random_tree_order(key: Key[Array, ''], forest: Forest) -> UInt[Array, ' num_trees']:
    """Draw a random order to visit the trees, with the trees in use first."""
    num_trees, _ = forest.var_tree.shape
    trees = minimal_unsigned_arange(num_trees)
    order = random.permutation(key, trees)
    if forest.used_trees is not None:
        order = order[jnp.argsort(order >= forest.used_trees, stable=True)]
    return order


@named_call
def accept_moves_and_sample_leaves(
    key: Key[Array, ''], state: State, moves: Moves
) -> State:
    """
    Accept or reject the proposed moves and sample the new leaf values.

    Parameters
    ----------
    key
        A jax random key.
    state
        A valid BART mcmc state.
    moves
        The proposed moves, see `propose_moves`.

    Returns
    -------
    A new (valid) BART mcmc state.
    """
    keys = split(key)
    config = cuda_config(state.config.resid_reduction_config)
    if config is not None and config.fused and config._can_fuse(state):  # noqa: SLF001
        # a kernel does everything in one pass over the data
        state, moves = config._accept_moves(keys.pop(), keys.pop(), state, moves)  # noqa: SLF001
    else:
        pso = accept_moves_parallel_stage(keys.pop(), state, moves)
        state, moves = accept_moves_sequential_stage(keys.pop(), pso)
    return accept_moves_final_stage(state, moves)


class Counts(Module):
    """Number of datapoints in the nodes involved in proposed moves for each tree."""

    lrt: UInt[Array, '*num_trees 3']
    """Number of datapoints in the left child, right child, and parent
    (``= left + right``), stacked along the trailing axis."""


class PreLkV(Module):
    """Non-sequential terms of the likelihood ratio for each tree.

    These terms are derived from the leaf precompute terms (`PreLf`) gathered
    at the nodes involved in each move. The terms for the left child, right
    child, and their join (the parent node) are stacked along the axis right
    after the tree axis. Each term is, in the univariate case, the scalar

        ``error_cov_inv^2 / (leaf_prior_cov_inv + n * error_cov_inv)``.

    In the multivariate homoskedastic or scalar-error-scale case, this is the matrix term

        ``error_cov_inv @ inv(leaf_prior_cov_inv + n * error_cov_inv) @ error_cov_inv``.

    In the multivariate case with per-component error scales, this is instead

        ``chol(leaf_prior_cov_inv + n * error_cov_inv)``

    ``n`` is the number of datapoints in the node, or the likelihood precision
    scale in the heteroskedastic case.
    """

    # `log_sqrt_term` is declared before `lrt` so its single (union-free)
    # annotation binds the variadic `*num_trees` axis first; otherwise the
    # runtime typechecker can greedily mis-bind `*num_trees` against the `k`
    # axis of the `... | ... k k` union (the multivariate and univariate
    # layouts are rank-ambiguous).
    log_sqrt_term: Float32[Array, '*num_trees']
    """The logarithm of the square root term of the likelihood ratio."""

    lrt: Float32[Array, '*num_trees 3'] | Float32[Array, '*num_trees 3 k k']
    """Scaled full conditional variance, scaled covariance, or precision
    cholesky, for the left child, right child, and their join."""


class PreLf(Module):
    """Pre-computed terms used to sample leaves from their posterior.

    These terms can be computed in parallel across trees.

    For each tree and leaf, the terms are scalars in the univariate case
    (`PreLfUV`), and matrices/vectors in the multivariate case (`PreLfMV`,
    `PreLfMVHet`). The leaves are indexed like `bartz.mcmcstep.Forest.leaf_tree`,
    followed by the parent node of the move, which shares its index with its
    left child.

    Abstract base: the layouts differ in rank, so they live in concrete
    subclasses with union-free annotations; a single class carrying a shape
    union would make the greedy variadic mis-bind against the ``k`` axes under
    the runtime typechecker. The concrete class also tags the meaning of
    `mean_factor`, which drives the dispatch in `precompute_likelihood_terms`
    and in the sequential stage. The ``num_trees`` axis is variadic so the same
    annotations also match a per-element layout if vmapped over trees.
    """

    mean_factor: AbstractVar[
        Float32[Array, '*num_trees max_num_leaves_plus_1']
        | Float32[Array, '*num_trees k k max_num_leaves_plus_1']
    ]
    """The factor to be right-multiplied by the sum of the scaled residuals to
    obtain the posterior mean."""

    centered_leaves: AbstractVar[
        Float32[Array, '*num_trees max_num_leaves_plus_1']
        | Float32[Array, '*num_trees k max_num_leaves_plus_1']
    ]
    """The mean-zero normal values to be added to the posterior mean to
    obtain the posterior leaf samples."""


class PreLfUV(PreLf):
    """`PreLf` for the univariate case."""

    mean_factor: Float32[Array, '*num_trees max_num_leaves_plus_1']
    """``error_cov_inv / prec``, where ``prec`` is the posterior precision of
    the leaf."""

    centered_leaves: Float32[Array, '*num_trees max_num_leaves_plus_1']
    """Zero-mean normal draws with the posterior variance of each leaf."""


class PreLfMV(PreLf):
    """`PreLf` for the multivariate homoskedastic or scalar-error-scale case."""

    mean_factor: Float32[Array, '*num_trees k k max_num_leaves_plus_1']
    """``error_cov_inv @ inv(prec)``, where ``prec`` is the posterior precision
    of the leaf."""

    centered_leaves: Float32[Array, '*num_trees k max_num_leaves_plus_1']
    """Zero-mean normal draws with the posterior covariance of each leaf."""

    logdet_prec: Float32[Array, '*num_trees max_num_leaves_plus_1']
    """The log-determinant of the posterior precision of each leaf."""


class PreLfMVHet(PreLf):
    """`PreLf` for the multivariate case with per-component error scales."""

    mean_factor: Float32[Array, '*num_trees k k max_num_leaves_plus_1']
    """The lower Cholesky factor of the posterior precision of each leaf; the
    mean solve happens downstream in the sequential stage."""

    centered_leaves: Float32[Array, '*num_trees k max_num_leaves_plus_1']
    """Zero-mean normal draws with the posterior covariance of each leaf."""


class ParallelStageOut(Module):
    """The output of `accept_moves_parallel_stage`."""

    state: State
    """A partially updated BART mcmc state."""

    moves: Moves
    """The proposed moves, with `partial_ratio` set to `None` and
    `log_trans_prior_ratio` set to its final value."""

    # `num_trees` stays a fixed (non-variadic) axis: `ParallelStageOut` is always
    # built with the tree axis present (never per tree under vmap), so the union
    # is disambiguated by rank/dtype and needs no anchor (cf. `PreLf`).
    prec_trees: (
        Float32[Array, 'num_trees max_num_leaves']
        | UInt32[Array, 'num_trees max_num_leaves']
        | Float32[Array, 'num_trees k k max_num_leaves']
    )
    """The likelihood precision scale in each leaf, in the same version of
    each tree as the leaf indices."""

    prelkv: PreLkV
    """Object with pre-computed terms of the likelihood ratios."""

    prelf: PreLf
    """Object with pre-computed terms of the leaf samples."""


@named_call
def accept_moves_parallel_stage(
    key: Key[Array, ''], state: State, moves: Moves
) -> ParallelStageOut:
    """
    Pre-compute quantities used to accept moves, in parallel across trees.

    Parameters
    ----------
    key
        A jax random key.
    state
        A BART mcmc state.
    moves
        The proposed moves, see `propose_moves`.

    Returns
    -------
    An object with all that could be done in parallel.
    """
    # apply the prunes pending from the previous step to the leaf indices,
    # then, where the new move is grow, modify the state like the move was
    # accepted; update the related caches at the leaves involved in the moves
    if can_grow(state):
        updated = grow_leaf_indices_and_counts(state, moves)
    else:
        updated = update_leaf_indices_and_related_caches(state, moves)
    state = replace(
        state,
        forest=replace(
            state.forest,
            var_tree=moves.var_tree,
            leaf_indices=updated.leaf_indices,
            leaf_tree=adapt_leaf_trees_to_grow_indices(state.forest.leaf_tree, moves),
            count_tree=updated.count_tree,
            prec_tree=updated.prec_tree,
        ),
    )
    move_counts = updated.move_counts

    # affluence of the nodes touched by each move: whether they would be
    # growable as leaves (admissible rule + enough datapoints). The children
    # must also lie within the heap, i.e. not be at the bottom level; the
    # parent always does. These feed the transition ratio and the final
    # `affluence_tree` update.
    _, max_num_leaves = state.forest.var_tree.shape
    lrt_affluent = (moves.lrt_nodes < max_num_leaves) & moves.lrt_growable
    if state.forest.min_points_per_decision_node is not None:
        assert move_counts is not None
        lrt_affluent &= move_counts.lrt >= state.forest.min_points_per_decision_node
    moves = replace(moves, lrt_affluent=lrt_affluent)

    # veto grove move if new leaves don't have enough datapoints
    if state.forest.min_points_per_leaf is not None:
        assert move_counts is not None
        moves = replace(
            moves,
            allowed=moves.allowed
            & jnp.all(
                move_counts.lrt[..., :2] >= state.forest.min_points_per_leaf, axis=-1
            ),
        )

    # the likelihood precision scale in each leaf is the number of datapoints
    # without error scales
    if state.prec_scale is None:
        assert move_counts is not None
        prec_trees = state.forest.count_tree
        parent_prec = move_counts.lrt[..., 2]
    else:
        prec_trees = state.forest.prec_tree
        parent_prec = updated.move_prec
    assert prec_trees is not None
    assert parent_prec is not None

    # compute some missing information about moves
    moves = complete_ratio(moves, state.forest.p_nonterminal)
    save_ratios = state.forest.log_likelihood is not None
    state = replace(
        state,
        forest=replace(
            state.forest,
            grow_prop_count=jnp.sum(moves.grow),
            prune_prop_count=jnp.sum(moves.allowed & ~moves.grow),
            log_trans_prior=moves.log_trans_prior_ratio if save_ratios else None,
        ),
    )

    # `prec_trees` and the per-leaf residual sums are in stored `prec_scale`
    # units, so their common `inv_sdev_unit ** 2` factor is folded into the
    # error precision once here instead
    error_cov_inv = scaled_error_cov_inv(state)
    leaf_prior_cov_inv = leaf_prior_precision(state.forest)

    prelf = precompute_leaf_terms(
        key,
        # the parent node of each move is not a leaf in the same version of the
        # tree as its children, so it goes after the leaves
        jnp.concatenate([prec_trees, parent_prec[..., None]], axis=-1),
        error_cov_inv,
        leaf_prior_cov_inv,
    )
    prelkv = precompute_likelihood_terms(
        error_cov_inv, leaf_prior_cov_inv, prelf, moves
    )

    return ParallelStageOut(
        state=state, moves=moves, prec_trees=prec_trees, prelkv=prelkv, prelf=prelf
    )


class RelatedCaches(Module):
    """The caches related to `bartz.mcmcstep.Forest.leaf_indices`."""

    count_tree: UInt32[Array, 'num_trees max_num_leaves'] | None
    """See `bartz.mcmcstep.Forest.count_tree`."""

    move_counts: Counts | None
    """The number of datapoints in the nodes involved in the moves, `None` if
    not counted."""

    prec_tree: (
        Float32[Array, 'num_trees max_num_leaves']
        | Float32[Array, 'num_trees k k max_num_leaves']
        | None
    )
    """See `bartz.mcmcstep.Forest.prec_tree`."""

    move_prec: Float32[Array, ' num_trees'] | Float32[Array, 'num_trees k k'] | None
    """The likelihood precision scale in the parent node of each move, `None`
    without `prec_tree`."""


class LeafIndicesAndRelatedCaches(RelatedCaches):
    """The output of `update_leaf_indices_and_related_caches`."""

    leaf_indices: UInt[Array, 'num_trees n']
    """The leaf indices in the deeper version of each tree (post-GROW,
    pre-PRUNE)."""


class LeafIndicesInputs(Module):
    """The inputs to `update_leaf_indices_and_related_caches` that are separate for each tree."""

    to_prune: Bool[Array, ' num_trees']
    """See `bartz.mcmcstep.Forest.to_prune`."""

    move_node: Int32[Array, ' num_trees']
    """See `bartz.mcmcstep.Forest.move_node`."""

    moves: Moves
    """The proposed moves, see `propose_moves`."""

    caches: RelatedCaches
    """The caches to update."""


@named_call
def update_leaf_indices_and_related_caches(
    state: State, moves: Moves
) -> LeafIndicesAndRelatedCaches:
    """
    Update the leaf indices and related caches to apply the moves.

    Apply the prunes pending from the previous step and the grow moves to the
    leaf indices, and to the cached number of datapoints per leaf and its
    version weighted by error precision scale. The trees not in use are skipped
    if the trees are processed in blocks, see
    `bartz.mcmcstep.StepConfig.parallel_block_size`.

    Parameters
    ----------
    state
        A BART mcmc state.
    moves
        The proposed moves, see `propose_moves`.

    Returns
    -------
    The updated leaf indices and caches, for the deeper version of each tree (post-GROW, pre-PRUNE).
    """
    forest = state.forest  # alias for brevity

    # whether to count datapoints per leaf
    count = (
        forest.min_points_per_decision_node is not None
        or forest.min_points_per_leaf is not None
        or state.prec_scale is None
    )

    # These two functions take all the trees, or a block of them. A tree not in
    # use has no pending prune and no allowed move, so they have no effect on
    # it.

    def update_leaf_indices(
        leaf_indices: UInt[Array, 'trees n'], xs: LeafIndicesInputs
    ) -> UInt[Array, 'trees n']:
        """Apply pending prunes from last MCMC step, then apply proposed grow moves."""
        leaf_indices = apply_moves_to_leaf_indices(
            leaf_indices, xs.to_prune, xs.move_node
        )
        return apply_grow_to_indices(xs.moves, leaf_indices, state.X)

    def compute_caches(
        leaf_indices: UInt[Array, 'trees n'], xs: LeafIndicesInputs
    ) -> RelatedCaches:
        """Update likelihood precision caches."""
        caches = xs.caches
        if count:
            assert caches.count_tree is not None
            count_tree = apply_moves_to_leaf_sums(
                caches.count_tree, xs.to_prune, xs.move_node
            )
            count_tree, move_counts = compute_count_trees(
                count_tree, leaf_indices, xs.moves, state.config
            )
            caches = replace(caches, count_tree=count_tree, move_counts=move_counts)

        if state.prec_scale is not None:
            assert caches.prec_tree is not None
            prec_tree = apply_moves_to_leaf_sums(
                caches.prec_tree, xs.to_prune, xs.move_node
            )
            prec_tree, move_prec = compute_prec_trees(
                prec_tree,
                state.prec_scale,
                leaf_indices,
                xs.moves,
                caches.move_counts,
                config=state.config,
            )
            caches = replace(caches, prec_tree=prec_tree, move_prec=move_prec)

        return caches

    old_caches = RelatedCaches(forest.count_tree, None, forest.prec_tree, None)
    xs = LeafIndicesInputs(forest.to_prune, forest.move_node, moves, old_caches)

    def run(
        *, block_size: int | None
    ) -> tuple[UInt[Array, 'num_trees n'], RelatedCaches]:
        """Compute everything `block_size` trees at a time."""
        return variable_length_update(
            update_leaf_indices,
            compute_caches,
            forest.leaf_indices,
            xs,
            forest.used_trees,
            block_size=block_size,
        )

    def run_default(
        platform: Literal['cpu', 'gpu'],
    ) -> tuple[UInt[Array, 'num_trees n'], RelatedCaches]:
        """Compute everything in blocks of the default size for the platform."""
        assert forest.used_trees is not None
        num_trees, n = forest.leaf_indices.shape
        block_size = default_parallel_block_size(num_trees, n, platform)
        in_blocks = partial(run, block_size=block_size)
        if platform == 'cpu' and block_size < num_trees:
            # pick the faster of the two at run time; with the branches the
            # other way around, or with `lax.cond` on some versions of jax, xla
            # would copy the leaf indices, see jax issue #39449
            at_once = cpu_at_once_is_faster(forest.used_trees, num_trees, block_size)
            return lax.switch(
                at_once.astype(jnp.int32), (in_blocks, partial(run, block_size=None))
            )
        else:
            return in_blocks()

    used = used_trees_mask(forest)
    if used is None:
        leaf_indices, caches = run(block_size=None)

    else:
        block_size = state.config.parallel_block_size
        if block_size is None:
            leaf_indices, caches = lax.platform_dependent(
                cpu=partial(run_default, 'cpu'), cuda=partial(run_default, 'gpu')
            )
        else:
            leaf_indices, caches = run(block_size=block_size)

        # the caches come out zero for the trees not in use, restore them
        count_tree, prec_tree = tree.map(
            lambda new, old: jnp.where(
                used.reshape(-1, *[1] * (new.ndim - 1)), new, old
            ),
            (caches.count_tree, caches.prec_tree),
            (forest.count_tree, forest.prec_tree),
        )
        caches = replace(caches, count_tree=count_tree, prec_tree=prec_tree)

    return LeafIndicesAndRelatedCaches(
        leaf_indices=leaf_indices,
        count_tree=caches.count_tree,
        move_counts=caches.move_counts,
        prec_tree=caches.prec_tree,
        move_prec=caches.move_prec,
    )


def grow_config(state: State) -> CudaReduction | None:
    """Return the config of the kernel that updates the leaf indices, if any."""
    configs = (state.config.count_reduction_config, state.config.resid_reduction_config)
    for config in map(cuda_config, configs):
        if config is not None and config.grow and config._can_grow(state):  # noqa: SLF001
            return config
    return None


def can_grow(state: State) -> bool:
    """Whether a kernel updates the leaf indices."""
    return grow_config(state) is not None


def grow_leaf_indices_and_counts(
    state: State, moves: Moves
) -> LeafIndicesAndRelatedCaches:
    """Implement `update_leaf_indices_and_related_caches` with a kernel."""
    config = grow_config(state)
    assert config is not None
    return LeafIndicesAndRelatedCaches(**config._grow(state, moves))  # noqa: SLF001


@vmap
def set_move_counts(
    tree: UInt32[Array, ' max_num_leaves'], moves: Moves, right_count: UInt32[Array, '']
) -> tuple[UInt32[Array, ' max_num_leaves'], UInt32[Array, ' 3']]:
    """Update the cached counts given the count in the right child of a grow move."""
    cached = tree.at[moves.lr_leaves].get(mode='fill', fill_value=0)
    total = jnp.where(moves.grow, cached[0], cached[0] + cached[1])
    # the children of a prune move are leaves, where the cache is valid
    right = jnp.where(moves.grow, right_count, cached[1])
    lr = jnp.stack([total - right, right])
    tree = tree.at[moves.lr_leaves].set(lr)
    return tree, jnp.concatenate([lr, total[None]])


def cpu_at_once_is_faster(
    used_trees: Int32[Array, ''], num_trees: int, block_size: int
) -> Bool[Array, '']:
    """Tell if on cpu updating all the trees at once is faster than the blocks in use."""
    used_blocks = -(-vmap_max(used_trees) // block_size)
    return used_blocks * parallel_min_blocks('cpu') > num_trees // block_size


@named_call
def apply_grow_to_indices(
    moves: Moves, leaf_indices: UInt[Array, 'num_trees n'], X: UInt[Array, 'p n']
) -> UInt[Array, 'num_trees n']:
    """
    Update the leaf indices to apply a grow move.

    Parameters
    ----------
    moves
        The proposed moves, see `propose_moves`.
    leaf_indices
        The index of the leaf each datapoint falls into, with the prunes
        pending from the previous step already applied.
    X
        The predictors matrix.

    Returns
    -------
    The updated leaf indices.

    Notes
    -----
    The datapoints that go to the left child keep the index of the leaf, see
    `bartz.grove.node_to_leaf_index`.
    """
    return _apply_grow_to_indices(moves, leaf_indices, X)


@partial(vmap, in_axes=(0, 0, None))
def _apply_grow_to_indices(
    moves: Moves, leaf_indices: UInt[Array, ' n'], X: UInt[Array, 'p n']
) -> UInt[Array, ' n']:
    """Implement `apply_grow_to_indices`."""
    left, right = moves.lr_leaves.astype(leaf_indices.dtype)
    x: UInt[Array, ' n'] = X[moves.grow_var, :]
    go_right = moves.grow & (x >= moves.grow_split)
    return jnp.where(go_right & (leaf_indices == left), right, leaf_indices)


def append_total(lr: Shaped[Array, '*k_k 2']) -> Shaped[Array, '*k_k 3']:
    """Stack (left, right) values with their total, left + right."""
    total = lr[..., 0] + lr[..., 1]
    return jnp.concatenate([lr, total[..., None]], axis=-1)


def set_leaf_pair(
    leaf_tree: Float32[Array, '*k max_num_leaves'],
    value: Float32[Array, '*k 1'],
    where: Bool[Array, ''],
    indices: Int32[Array, ' 2'],
) -> Float32[Array, '*k max_num_leaves']:
    """Set the leaves at two indices to a value, if `where`."""
    # on gpu a scatter is a kernel of its own, while xla merges the selects
    # with the operations around them; on cpu the scatter is faster with deep
    # trees
    return lax.platform_dependent(
        leaf_tree,
        value,
        where,
        indices,
        cpu=set_leaf_pair_scatter,
        default=set_leaf_pair_select,
    )


def set_leaf_pair_scatter(
    leaf_tree: Float32[Array, '*k max_num_leaves'],
    value: Float32[Array, '*k 1'],
    where: Bool[Array, ''],
    indices: Int32[Array, ' 2'],
) -> Float32[Array, '*k max_num_leaves']:
    """Implement `set_leaf_pair` with a scatter."""
    *_, max_num_leaves = leaf_tree.shape
    return leaf_tree.at[..., jnp.where(where, indices, max_num_leaves)].set(value)


def set_leaf_pair_select(
    leaf_tree: Float32[Array, '*k max_num_leaves'],
    value: Float32[Array, '*k 1'],
    where: Bool[Array, ''],
    indices: Int32[Array, ' 2'],
) -> Float32[Array, '*k max_num_leaves']:
    """Implement `set_leaf_pair` with elementwise selects."""
    *_, max_num_leaves = leaf_tree.shape
    index = jnp.arange(max_num_leaves)
    first, second = indices
    return jnp.where(where & ((index == first) | (index == second)), value, leaf_tree)


def _compute_count_or_prec_trees(
    prec_scale: Float[Array, ' n'] | Float[Array, 'k k n'] | None,
    trees: UInt32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees k k max_num_leaves'],
    leaf_indices: UInt[Array, 'num_trees n'],
    moves: Moves,
    counts: Counts | None,
    *,
    config: StepConfig,
) -> (
    tuple[UInt32[Array, 'num_trees max_num_leaves'], UInt32[Array, 'num_trees 3']]
    | tuple[Float32[Array, 'num_trees max_num_leaves'], Float32[Array, 'num_trees 3']]
    | tuple[
        Float32[Array, 'num_trees k k max_num_leaves'],
        Float32[Array, 'num_trees k k 3'],
    ]
):
    """Implement `compute_count_trees` and `compute_prec_trees`."""

    def all_trees() -> (
        tuple[UInt32[Array, 'num_trees max_num_leaves'], UInt32[Array, 'num_trees 3']]
        | tuple[
            Float32[Array, 'num_trees max_num_leaves'], Float32[Array, 'num_trees 3']
        ]
        | tuple[
            Float32[Array, 'num_trees k k max_num_leaves'],
            Float32[Array, 'num_trees k k 3'],
        ]
    ):
        compute = vmap(
            partial(_compute_count_or_prec_tree, config=config),
            in_axes=(None, 0, 0, 0, 0),
        )
        return compute(prec_scale, trees, leaf_indices, moves, counts)

    # the trees are batched on cpu to bound the temporaries of the reduction,
    # which the popcount count does not produce
    popcount = prec_scale is None and isinstance(
        config.count_reduction_config, PopcountReduction | AutoOneHotOrPopcountReduction
    )
    if config.prec_count_num_trees is None or popcount:
        return all_trees()

    batch_size = config.prec_count_num_trees

    def compute(
        args: tuple[
            UInt32[Array, ' max_num_leaves']
            | Float32[Array, ' max_num_leaves']
            | Float32[Array, 'k k max_num_leaves'],
            UInt[Array, ' n'],
            Moves,
            Counts | None,
        ],
    ) -> (
        tuple[UInt32[Array, ' max_num_leaves'], UInt32[Array, ' 3']]
        | tuple[Float32[Array, ' max_num_leaves'], Float32[Array, ' 3']]
        | tuple[Float32[Array, 'k k max_num_leaves'], Float32[Array, 'k k 3']]
    ):
        tree, leaf_indices, moves, counts = args
        return _compute_count_or_prec_tree(
            prec_scale, tree, leaf_indices, moves, counts, config=config
        )

    def tree_batches() -> (
        tuple[UInt32[Array, 'num_trees max_num_leaves'], UInt32[Array, 'num_trees 3']]
        | tuple[
            Float32[Array, 'num_trees max_num_leaves'], Float32[Array, 'num_trees 3']
        ]
        | tuple[
            Float32[Array, 'num_trees k k max_num_leaves'],
            Float32[Array, 'num_trees k k 3'],
        ]
    ):
        # sliced_map instead of lax.map because under the chain vmap lax.map's
        # reshape of the tree axis becomes a transpose of `leaf_indices` that
        # xla materializes in full (cf. `SeqStageInAllTrees.leaf_indices`)
        return sliced_map(
            compute, (trees, leaf_indices, moves, counts), batch_size=batch_size
        )

    # the tree batching bounds the reduction temporaries on cpu; on gpu those
    # fuse anyway
    return lax.platform_dependent(cpu=tree_batches, cuda=all_trees)


def _compute_count_or_prec_tree(
    prec_scale: Float[Array, ' n'] | Float[Array, 'k k n'] | None,
    tree: UInt32[Array, ' max_num_leaves']
    | Float32[Array, ' max_num_leaves']
    | Float32[Array, 'k k max_num_leaves'],
    leaf_indices: UInt[Array, ' n'],
    moves: Moves,
    counts: Counts | None,
    *,
    config: StepConfig,
) -> (
    tuple[UInt32[Array, ' max_num_leaves'], UInt32[Array, ' 3']]
    | tuple[Float32[Array, ' max_num_leaves'], Float32[Array, ' 3']]
    | tuple[Float32[Array, 'k k max_num_leaves'], Float32[Array, 'k k 3']]
):
    """Update the cached count or precision tree for a single tree."""
    *_, max_num_leaves = tree.shape
    left, right = moves.lr_leaves

    # the cached tree is valid at the leaves, and the move only changes the
    # values at the leaves it involves, so update them alone. The total is
    # cached: at the left child if the move grows, because it takes over the
    # index of its parent, split in the children if the move prunes.
    cached = tree.at[..., moves.lr_leaves].get(mode='fill', fill_value=0)
    cached_total = jnp.where(
        moves.grow, cached[..., 0], cached[..., 0] + cached[..., 1]
    )

    if prec_scale is None:
        # count only the right child and derive the left one. This is exact in
        # integers, and the one-bin reduction fuses better than a two-bin one.
        right_count = config.count_reduction_config._reduce(  # noqa: SLF001
            1,
            leaf_indices,
            size=max_num_leaves,
            subset=right[None],
            dtype=jnp.uint32,
            data_sharded=config.data_sharded,
        ).squeeze(-1)
        lr = jnp.stack([cached_total - right_count, right_count])
        total = cached_total

    elif counts is not None and config.one_bin_prec_reduction:
        # like the counts, reduce into one child alone and derive the other.
        # In floating point the derived child carries the rounding error of
        # the parent's sum, so derive the child with more datapoints, whose
        # precision is at least half the parent's divided by the spread of
        # the datapoints' precisions. On prune the children are cached leaves,
        # so the reduction, computed anyway for all the trees, is discarded.
        left_fewer = counts.lrt[0] <= counts.lrt[1]
        fresh = config.prec_reduction_config._reduce(  # noqa: SLF001
            prec_scale,
            leaf_indices,
            size=max_num_leaves,
            subset=jnp.where(left_fewer, left, right)[None],
            dtype=jnp.float32,
            data_sharded=config.data_sharded,
        ).squeeze(-1)
        derived = cached_total - fresh
        grown = jnp.where(
            left_fewer,
            jnp.stack([fresh, derived], axis=-1),
            jnp.stack([derived, fresh], axis=-1),
        )
        lr = jnp.where(moves.grow, grown, cached)
        total = cached_total

    else:
        # reduce into both children of the move; neither is derived by
        # difference, because in floating point that would lose precision on a
        # small leaf next to a large one
        lr = config.prec_reduction_config._reduce(  # noqa: SLF001
            prec_scale,
            leaf_indices,
            size=max_num_leaves,
            subset=moves.lr_leaves,
            dtype=jnp.float32,
            data_sharded=config.data_sharded,
        )
        total = lr[..., 0] + lr[..., 1]

    # the total goes apart from the cache, where the parent node shares its
    # element with the left child
    tree = tree.at[..., moves.lr_leaves].set(lr)
    return tree, jnp.concatenate([lr, total[..., None]], axis=-1)


@named_call
def apply_moves_to_leaf_sums(
    trees: UInt32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees k k max_num_leaves'],
    to_prune: Bool[Array, ' num_trees'],
    move_node: Int32[Array, ' num_trees'],
) -> (
    UInt32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees k k max_num_leaves']
):
    """
    Apply the prunes pending from the previous step to per-leaf sums.

    Parameters
    ----------
    trees
        The sum of something over the datapoints in each leaf, see
        `bartz.mcmcstep.Forest.count_tree`.
    to_prune
        Whether the last move on each tree ended in a prune yet to be applied.
    move_node
        The node the last move on each tree operated on.

    Returns
    -------
    The updated sums, with the right child of a pruned node moved into the left one, that shares its index with the node.
    """
    return _apply_moves_to_leaf_sums(trees, to_prune, move_node)


@vmap
def _apply_moves_to_leaf_sums(
    tree: Shaped[Array, '*k_k max_num_leaves'],
    to_prune: Bool[Array, ''],
    move_node: Int32[Array, ''],
) -> Shaped[Array, '*k_k max_num_leaves']:
    """Implement `apply_moves_to_leaf_sums`."""
    *_, max_num_leaves = tree.shape
    lr_leaves = jnp.stack([node_to_leaf_index(move_node), move_node])
    lr = tree[..., lr_leaves]
    total = lr[..., 0] + lr[..., 1]
    merged = jnp.stack([total, jnp.zeros_like(total)], axis=-1)
    return tree.at[..., jnp.where(to_prune, lr_leaves, max_num_leaves)].set(merged)


@named_call
def compute_count_trees(
    count_trees: UInt32[Array, 'num_trees max_num_leaves'],
    leaf_indices: UInt[Array, 'num_trees n'],
    moves: Moves,
    config: StepConfig,
) -> tuple[UInt32[Array, 'num_trees max_num_leaves'], Counts]:
    """
    Update the cached number of datapoints per leaf at the moves' nodes.

    Parameters
    ----------
    count_trees
        The cached number of points in each leaf; valid at the leaves of the
        pre-move trees.
    leaf_indices
        The index of the leaf each datapoint falls into, with the deeper version
        of the tree (post-GROW, pre-PRUNE).
    moves
        The proposed moves, see `propose_moves`.
    config
        The MCMC configuration.

    Returns
    -------
    count_trees : UInt32[Array, 'num_trees max_num_leaves']
        The updated cache, valid at the leaves of the deeper version of the trees.
    counts : Counts
        The counts of the number of points in the leaves grown or pruned by the
        moves.
    """
    count_trees, lrt = _compute_count_or_prec_trees(
        None, count_trees, leaf_indices, moves, None, config=config
    )
    return count_trees, Counts(lrt=lrt)


@named_call
def compute_prec_trees(
    prec_trees: Float32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees k k max_num_leaves'],
    prec_scale: Float[Array, ' n'] | Float[Array, 'k k n'],
    leaf_indices: UInt[Array, 'num_trees n'],
    moves: Moves,
    counts: Counts | None,
    *,
    config: StepConfig,
) -> (
    tuple[Float32[Array, 'num_trees max_num_leaves'], Float32[Array, ' num_trees']]
    | tuple[
        Float32[Array, 'num_trees k k max_num_leaves'], Float32[Array, 'num_trees k k']
    ]
):
    """
    Update the cached per-leaf likelihood precision scale at the moves' nodes.

    Parameters
    ----------
    prec_trees
        The cached likelihood precision scale in each leaf; valid at the leaves
        of the pre-move trees.
    prec_scale
        The scale of the precision of the error on each datapoint.
    leaf_indices
        The index of the leaf each datapoint falls into, with the deeper version
        of the tree (post-GROW, pre-PRUNE).
    moves
        The proposed moves, see `propose_moves`.
    counts
        The datapoint counts at the moves' nodes, see `compute_count_trees`, or
        `None` if they are not tracked. If given, they speed up the update.
    config
        The MCMC configuration.

    Returns
    -------
    prec_trees : Float32[Array, 'num_trees max_num_leaves'] | Float32[Array, 'num_trees k k max_num_leaves']
        The updated cache, valid at the leaves of the deeper version of the trees.
    parent_prec : Float32[Array, ' num_trees'] | Float32[Array, 'num_trees k k']
        The likelihood precision scale in the node each move operates on.
    """
    prec_trees, lrt = _compute_count_or_prec_trees(
        prec_scale, prec_trees, leaf_indices, moves, counts, config=config
    )
    return prec_trees, lrt[..., 2]


@partial(vmap, in_axes=(0, None))
def complete_ratio(moves: Moves, p_nonterminal: Float32[Array, ' heap_size']) -> Moves:
    """
    Complete non-likelihood MH ratio calculation.

    This function adds the probability of choosing a prune move over the grow
    move in the inverse transition, and the prior odds that the modified node
    is nonterminal with terminal children.

    Parameters
    ----------
    moves
        The proposed moves. Must have already been updated to keep into account
        the thresholds on the number of datapoints per node, this happens in
        `accept_moves_parallel_stage`.
    p_nonterminal
        The a priori probability of each node being nonterminal conditional on
        its ancestors, including at the maximum depth where it should be zero.

    Returns
    -------
    The updated moves, with `partial_ratio=None` and `log_trans_prior_ratio` set.
    """
    assert moves.lrt_affluent is not None

    # can the children be grown by the proposal? `lrt_affluent` already folds
    # in the `min_points_per_decision_node` threshold, because the grow
    # proposal draws from the pool of leaves that pass it. This enters only the
    # transition probability.

    # p_prune if grow
    other_growable_leaves = moves.num_growable >= 2
    grow_again_allowed = other_growable_leaves | jnp.any(moves.lrt_affluent[:2])
    grow_p_prune = jnp.where(grow_again_allowed, 0.5, 1.0)

    # p_prune if prune
    prune_p_prune = jnp.where(moves.num_growable, 0.5, 1)

    # select p_prune
    p_prune = jnp.where(moves.grow, grow_p_prune, prune_p_prune)

    # prior odds of the node being nonterminal, times the prior probability of
    # both children being terminal. The children terminality uses the
    # admissibility ignoring counts, because the count thresholds restrict the
    # support of the prior rather than the conditional non-terminal
    # probabilities, so they cancel in the prior ratio between two trees in
    # the support. The fill value avoids a 0 and then an inf in the log if the
    # move is not allowed and the indices are out of bounds.
    pnt = p_nonterminal.at[moves.lrt_nodes].get(mode='fill', fill_value=0.5)
    prior_ratio = pnt[2] / (1 - pnt[2]) * jnp.prod(1 - pnt[:2] * moves.lrt_growable[:2])

    assert moves.partial_ratio is not None
    return replace(
        moves,
        log_trans_prior_ratio=jnp.log(moves.partial_ratio * prior_ratio * p_prune),
        partial_ratio=None,
    )


@named_call
def adapt_leaf_trees_to_grow_indices(
    leaf_trees: Float[Array, 'num_trees max_num_leaves']
    | Float[Array, 'num_trees k max_num_leaves'],
    moves: Moves,
) -> (
    Float[Array, 'num_trees max_num_leaves']
    | Float[Array, 'num_trees k max_num_leaves']
):
    """
    Modify leaves such that post-grow indices work on the original tree.

    The value of the leaf to grow is copied to what would be its right child if
    the grow move was accepted; the left one takes over its index.

    Parameters
    ----------
    leaf_trees
        The leaf values.
    moves
        The proposed moves, see `propose_moves`.

    Returns
    -------
    The modified leaf values.
    """
    return _adapt_leaf_trees_to_grow_indices(leaf_trees, moves)


@vmap
def _adapt_leaf_trees_to_grow_indices(
    leaf_trees: Float[Array, ' max_num_leaves'] | Float[Array, ' k max_num_leaves'],
    moves: Moves,
) -> Float[Array, ' max_num_leaves'] | Float[Array, ' k max_num_leaves']:
    """Implement `adapt_leaf_trees_to_grow_indices`."""
    *_, max_num_leaves = leaf_trees.shape
    left, right = moves.lr_leaves
    return leaf_trees.at[..., jnp.where(moves.grow, right, max_num_leaves)].set(
        leaf_trees[..., left]
    )


def _logdet_from_chol(L: Float32[Array, '... k k']) -> Float32[Array, '...']:
    """Compute logdet of A = LL' via Cholesky (sum of log of diag^2)."""
    diags: Float32[Array, '... k'] = jnp.diagonal(L, axis1=-2, axis2=-1)
    return 2.0 * jnp.sum(jnp.log(diags), axis=-1)


def compute_B(
    error_cov_inv: Float32[Array, 'k k'],
    resid: Float32[Array, 'k k max_num_leaves_plus_1'] | Float32[Array, 'k k 3'],
) -> Float32[Array, 'k max_num_leaves_plus_1'] | Float32[Array, 'k 3']:
    """Compute the leaf score from the leaf precision-scaled sum of residuals."""
    return jnp.einsum('ab,ab...->a...', error_cov_inv, resid)


# keep the leaf axis trailing, faster for the unrolled matvec
@partial(vmap, in_axes=-1, out_axes=-1)
def solve_leaf(
    L: Float32[Array, 'k k'], b: Float32[Array, ' k']
) -> Float32[Array, ' k']:
    """Compute ``(L L^T)^-1 b``, the leaf posterior mean from its score."""
    y = solve_triangular(L, b[:, None], lower=True)
    return solve_triangular(L, y, lower=True, trans='T').squeeze(-1)


def _precompute_leaf_terms_uv(
    key: Key[Array, ''],
    prec_trees: Float32[Array, 'num_trees max_num_leaves_plus_1']
    | UInt32[Array, 'num_trees max_num_leaves_plus_1'],
    error_cov_inv: Float32[Array, ''],
    leaf_prior_cov_inv: Float32[Array, ''],
    z: Float32[Array, 'num_trees max_num_leaves_plus_1'] | None = None,
) -> PreLfUV:
    prec_lk = prec_trees * error_cov_inv
    var_post = jnp.reciprocal(prec_lk + leaf_prior_cov_inv)
    if z is None:
        z = random.normal(key, prec_trees.shape, error_cov_inv.dtype)
    return PreLfUV(
        mean_factor=var_post * error_cov_inv,
        # | mean = mean_lk * prec_lk * var_post
        # | resid_tree = mean_lk * prec_tree  -->
        # |    -->  mean_lk = resid_tree / prec_tree  (kind of)
        # | mean_factor =
        # |    = mean / resid_tree =
        # |    = resid_tree / prec_tree * prec_lk * var_post / resid_tree =
        # |    = 1 / prec_tree * prec_tree / sigma2 * var_post =
        # |    = var_post / sigma2
        centered_leaves=z * jnp.sqrt(var_post),
    )


def _precompute_leaf_terms_mv(
    key: Key[Array, ''],
    prec_trees: Float32[Array, 'num_trees max_num_leaves_plus_1']
    | UInt32[Array, 'num_trees max_num_leaves_plus_1'],
    error_cov_inv: Float32[Array, 'k k'],
    leaf_prior_cov_inv: Float32[Array, 'k k'],
    z: Float32[Array, 'num_trees k max_num_leaves_plus_1'] | None = None,
) -> PreLfMV:
    num_trees, max_num_leaves_plus_1 = prec_trees.shape
    k, _ = error_cov_inv.shape
    if z is None:
        z = random.normal(key, (num_trees, k, max_num_leaves_plus_1))

    def per_leaf(
        prec: Float32[Array, ''] | UInt32[Array, ''], z: Float32[Array, ' k']
    ) -> tuple[Float32[Array, 'k k'], Float32[Array, ' k'], Float32[Array, '']]:
        L_prec = chol_with_gersh(leaf_prior_cov_inv + prec * error_cov_inv)
        Y = solve_triangular(L_prec, error_cov_inv, lower=True)
        mean_factor = solve_triangular(L_prec, Y, trans='T', lower=True).mT
        centered = solve_triangular(L_prec, z[:, None], trans='T', lower=True).squeeze(
            -1
        )
        # only a few leaves per tree end up using their logdet, but reducing
        # right away is lighter on memory than storing diagonals for later
        return mean_factor, centered, _logdet_from_chol(L_prec)

    # vmap over trees then over leaves; the leaf axis is trailing in both
    # `prec_trees`/`z` (in_axes) and the stored output (out_axes=-1)
    return PreLfMV(*vmap(vmap(per_leaf, in_axes=(0, -1), out_axes=-1))(prec_trees, z))


def _precompute_leaf_terms_mv_het(
    key: Key[Array, ''],
    prec_trees: Float32[Array, 'num_trees k k max_num_leaves_plus_1'],
    error_cov_inv: Float32[Array, 'k k'],
    leaf_prior_cov_inv: Float32[Array, 'k k'],
    z: Float32[Array, 'num_trees k max_num_leaves_plus_1'] | None = None,
) -> PreLfMVHet:
    num_trees, k, _, max_num_leaves_plus_1 = prec_trees.shape
    if z is None:
        z = random.normal(key, (num_trees, k, max_num_leaves_plus_1))

    def per_leaf(
        prec: Float32[Array, 'k k'], z: Float32[Array, ' k']
    ) -> tuple[Float32[Array, 'k k'], Float32[Array, ' k']]:
        # mean_factor stores the precision cholesky itself; the mean solve happens
        # downstream in `accept_move_and_sample_leaves`
        L_prec = chol_with_gersh(leaf_prior_cov_inv + error_cov_inv * prec)
        centered = solve_triangular(L_prec, z[:, None], trans='T', lower=True).squeeze(
            -1
        )
        return L_prec, centered

    # vmap over trees then over leaves; the leaf axis is trailing in both
    # `prec_trees`/`z` (in_axes=-1) and the stored output (out_axes=-1)
    return PreLfMVHet(
        *vmap(vmap(per_leaf, in_axes=(-1, -1), out_axes=-1))(prec_trees, z)
    )


@named_call
def precompute_leaf_terms(
    key: Key[Array, ''],
    prec_trees: Float32[Array, 'num_trees max_num_leaves_plus_1']
    | UInt32[Array, 'num_trees max_num_leaves_plus_1']
    | Float32[Array, 'num_trees k k max_num_leaves_plus_1'],
    error_cov_inv: Float32[Array, ''] | Float32[Array, 'k k'],
    leaf_prior_cov_inv: Float32[Array, ''] | Float32[Array, 'k k'],
    z: Float32[Array, 'num_trees max_num_leaves_plus_1']
    | Float32[Array, 'num_trees k max_num_leaves_plus_1']
    | None = None,
) -> PreLf:
    """
    Pre-compute terms used to sample leaves from their posterior.

    Handles both univariate and multivariate cases based on the shape of the
    input arrays.

    Parameters
    ----------
    key
        A jax random key.
    prec_trees
        The likelihood precision scale in each leaf, followed by the one in the
        parent node of the move.
    error_cov_inv
        The inverse error variance (univariate) or the inverse of error
        covariance matrix (multivariate). If `prec_scale` is set, this is the
        global error precision factor, with the squared `inv_sdev_unit` folded in
        (see `bartz.mcmcstep.State.inv_sdev_unit`).
    leaf_prior_cov_inv
        The inverse prior variance of each leaf (univariate) or the inverse of
        prior covariance matrix of each leaf (multivariate).
    z
        Optional standard normal noise to use for sampling the centered leaves.
        This is intended for testing purposes only.

    Returns
    -------
    Pre-computed terms for leaf sampling.
    """
    if error_cov_inv.ndim == 0:
        return _precompute_leaf_terms_uv(
            key, prec_trees, error_cov_inv, leaf_prior_cov_inv, z
        )
    elif prec_trees.ndim == 4:
        return _precompute_leaf_terms_mv_het(
            key, prec_trees, error_cov_inv, leaf_prior_cov_inv, z
        )
    else:
        return _precompute_leaf_terms_mv(
            key, prec_trees, error_cov_inv, leaf_prior_cov_inv, z
        )


@vmap
def _gather_lrt(
    leaf_values: Float32[Array, '*k_k max_num_leaves_plus_1'],
    lr_leaves: Int32[Array, ' 2'],
) -> Float32[Array, ' 3 *k_k']:
    """Gather per-tree leaf values at the left child, right child, and parent."""
    lrt = jnp.concatenate([leaf_values[..., lr_leaves], leaf_values[..., -1:]], axis=-1)
    return jnp.moveaxis(lrt, -1, 0)


def _precompute_likelihood_terms_uv(
    error_cov_inv: Float32[Array, ''],
    leaf_prior_cov_inv: Float32[Array, ''],
    prelf: PreLfUV,
    lr_leaves: Int32[Array, 'num_trees 2'],
) -> PreLkV:
    # mean_factor is error_cov_inv / prec, complete the sandwich
    lrt = error_cov_inv * _gather_lrt(prelf.mean_factor, lr_leaves)
    # the same value with the prior-only precision, computed with the same
    # operations as in `_precompute_leaf_terms_uv` such that it matches `lrt`
    # bitwise on empty nodes and the ratio is exactly 1 without data
    prior_lrt = error_cov_inv * (jnp.reciprocal(leaf_prior_cov_inv) * error_cov_inv)
    log_sqrt_term = jnp.log(lrt[..., 0] * lrt[..., 1] / (prior_lrt * lrt[..., 2])) / 2
    return PreLkV(lrt=lrt, log_sqrt_term=log_sqrt_term)


def _precompute_likelihood_terms_mv(
    error_cov_inv: Float32[Array, 'k k'],
    leaf_prior_cov_inv: Float32[Array, 'k k'],
    prelf: PreLfMV,
    lr_leaves: Int32[Array, 'num_trees 2'],
) -> PreLkV:
    logdet_prior = _logdet_from_chol(chol_with_gersh(leaf_prior_cov_inv))
    logdet_prec = _gather_lrt(prelf.logdet_prec, lr_leaves)
    log_sqrt_term = (logdet_prior + logdet_prec @ jnp.array([-1.0, -1.0, 1.0])) / 2

    # mean_factor is error_cov_inv @ inv(prec), complete the sandwich
    mean_factor = _gather_lrt(prelf.mean_factor, lr_leaves)  # (num_trees, 3, k, k)
    return PreLkV(lrt=mean_factor @ error_cov_inv, log_sqrt_term=log_sqrt_term)


def _precompute_likelihood_terms_mv_het(
    leaf_prior_cov_inv: Float32[Array, 'k k'],
    prelf: PreLfMVHet,
    lr_leaves: Int32[Array, 'num_trees 2'],
) -> PreLkV:
    logdet_prior = _logdet_from_chol(chol_with_gersh(leaf_prior_cov_inv))

    # mean_factor is the precision cholesky itself
    L = _gather_lrt(prelf.mean_factor, lr_leaves)  # (num_trees, 3, k, k)
    log_sqrt_term = (
        logdet_prior + _logdet_from_chol(L) @ jnp.array([-1.0, -1.0, 1.0])
    ) / 2
    return PreLkV(lrt=L, log_sqrt_term=log_sqrt_term)


@named_call
def precompute_likelihood_terms(
    error_cov_inv: Float32[Array, ''] | Float32[Array, 'k k'],
    leaf_prior_cov_inv: Float32[Array, ''] | Float32[Array, 'k k'],
    prelf: PreLf,
    moves: Moves,
) -> PreLkV:
    """
    Pre-compute terms used in the likelihood ratio of the acceptance step.

    The likelihood ratio terms are mostly a subset of the leaf sampling terms,
    so they are derived from `prelf`, gathered at the nodes involved in the
    moves.

    Parameters
    ----------
    error_cov_inv
        The inverse error variance (univariate) or the inverse of the error
        covariance matrix (multivariate). If `prec_scale` is set, this is the
        global error precision factor, with the squared `inv_sdev_unit` folded in
        (see `bartz.mcmcstep.State.inv_sdev_unit`).
    leaf_prior_cov_inv
        The inverse prior variance of each leaf (univariate) or the inverse of
        prior covariance matrix of each leaf (multivariate).
    prelf
        The pre-computed terms of the leaf sampling, see `precompute_leaf_terms`.
    moves
        The proposed moves, see `propose_moves`.

    Returns
    -------
    Pre-computed terms of the likelihood ratio, one per tree.
    """
    if isinstance(prelf, PreLfUV):
        return _precompute_likelihood_terms_uv(
            error_cov_inv, leaf_prior_cov_inv, prelf, moves.lr_leaves
        )
    elif isinstance(prelf, PreLfMVHet):
        return _precompute_likelihood_terms_mv_het(
            leaf_prior_cov_inv, prelf, moves.lr_leaves
        )
    else:
        assert isinstance(prelf, PreLfMV)
        return _precompute_likelihood_terms_mv(
            error_cov_inv, leaf_prior_cov_inv, prelf, moves.lr_leaves
        )


@named_call
def accept_moves_sequential_stage(
    key: Key[Array, ''], pso: ParallelStageOut
) -> tuple[State, Moves]:
    """
    Accept/reject the moves one tree at a time.

    This is the most performance-sensitive function because it contains all and
    only the parts of the algorithm that can not be parallelized across trees.

    Parameters
    ----------
    key
        A jax random key, used to draw the order in which to visit the trees
        with `random_tree_order` if `StepConfig.random_tree_scan` is set.
    pso
        The output of `accept_moves_parallel_stage`.

    Returns
    -------
    state : State
        A partially updated BART mcmc state.
    moves : Moves
        The accepted/rejected moves, with `acc` and `to_prune` set.
    """
    # wrap together all per-tree inputs, but `leaf_indices`
    num_trees, _ = pso.state.forest.leaf_indices.shape
    pts = SeqStageInPerTree(
        pso.state.forest.leaf_tree,
        pso.prec_trees,
        pso.moves,
        minimal_unsigned_arange(num_trees),
        pso.prelkv,
        pso.prelf,
    )

    # Permute the per-tree stuff from storage order to scan order. Permuting
    # up-front is more efficient than indexing the arrays with the permutation
    # indices in the loop because of xla quirks.
    order = None
    if pso.state.config.random_tree_scan:
        order = random_tree_order(key, pso.state.forest)
        pts = tree.map(lambda x: x[order, ...], pts)

    # wrap together all inputs that are not per tree
    at = SeqStageInAllTrees(
        pso.state.X,
        # `leaf_indices` is per-tree, but it's passed all at once from here as
        # a workaround to avoid copies created by xla
        pso.state.forest.leaf_indices,
        pso.state.config.resid_reduction_config,
        pso.state.config.data_sharded,
        pso.state.prec_scale,
        pso.state.forest.log_likelihood is not None,
        scaled_error_cov_inv(pso.state) if isinstance(pso.prelf, PreLfMVHet) else None,
        pso.state.forest.leaf_unit,
        pso.state.resid_unit,
        pso.state.resid_eff_scale,
        pso.state.config.leaf_quantization,
    )

    # With a fixed number of trees, the loop over them has fixed length and is
    # unrolled as configured. Otherwise it goes in blocks, which are fully
    # unrolled, so that only the loop over blocks checks its condition.
    used_trees = pso.state.forest.used_trees
    unroll = pso.state.config.sequential_unroll if used_trees is None else True
    block_size = pso.state.config.sequential_block_size

    config = sweep_config(pso, at)
    if config is not None:
        # a kernel runs the whole loop over trees
        resid, *out = config._sweep(  # noqa: SLF001
            pso.state.resid, at, pts, used_trees
        )
        acc, to_prune, leaf_tree, log_lk_ratio = out[1], out[2], out[0], out[3]
        if not at.save_ratios:
            log_lk_ratio = None
        pertree_out = SeqStageOutPerTree(
            acc=acc, to_prune=to_prune, leaf_tree=leaf_tree, log_lk_ratio=log_lk_ratio
        )
        return finish_sequential_stage(pso, resid, pertree_out, order)

    # Invoke the loop over trees differently depending on the device type. Both
    # the cpu and cuda branch are traced by jax, but only one is compiled by
    # xla.
    resid, pertree_out = lax.platform_dependent(
        pso.state.resid,
        at,
        pts,
        used_trees,
        # On cpu, loop over chains instead of vmapping over them, for two
        # reasons: 1) It's substantially faster in general. We observed
        # empirically that, with vmapped chains, the running time scales
        # super-linearly with number of chains at high n, which is weird. At
        # low n no substantial difference. I guess bad xla:cpu code generation.
        # 2) With random scan order, it's even slower, which we attributed to
        # the materialization of copies of the rows of `leaf_indices` instead
        # of fusing the reads into their users. Here xla:cpu can fuse a slice
        # but not a gather.
        cpu=sequential_vmap(
            partial(
                loop_over_trees,
                unroll=unroll,
                block_size=2 if block_size is None else block_size,
            ),
            # This is our own custom `sequential_vmap`, not
            # `jax.custom_batching.sequential_vmap`, to add the `in_place`
            # parameter, that here we use to avoid an extra copy of a
            # single-chain `leaf_indices` by not slicing over it. The
            # copy-on-slice happens because a slice that's used as loop input
            # (here the loop is the one over trees, while the loop over chains
            # created by the batching rule of `sequential_vmap` is the one
            # taking the slice) is materialized because it can't be fused
            # across the loop boundary.
            in_place=lambda _resid, at, _pts, _used_trees: at.leaf_indices,
        ),
        cuda=partial(
            loop_over_trees,
            unroll=unroll,
            # the gpu takes larger blocks (4 instead of 2) because it checks
            # the loop condition from the host. Higher than 2 is not reliable
            # on cpu, sometimes it's much slower. Probably bad xla:cpu as
            # usual.
            block_size=4 if block_size is None else block_size,
        ),
    )

    return finish_sequential_stage(pso, resid, pertree_out, order)


def sweep_config(
    pso: ParallelStageOut, at: 'SeqStageInAllTrees'
) -> CudaReduction | None:
    """Return the config of the kernel that runs the loop over trees, if any."""
    config = cuda_config(at.resid_reduction_config)
    if config is not None and config.sweep and config._can_sweep(pso, at):  # noqa: SLF001
        return config
    else:
        return None


def finish_sequential_stage(
    pso: ParallelStageOut,
    resid: Float[Array, ' n'] | Float[Array, ' k n'],
    pertree_out: 'SeqStageOutPerTree',
    order: UInt[Array, ' num_trees'] | None,
) -> tuple[State, Moves]:
    """Store the outputs of the loop over trees in the state and moves."""
    num_trees, _ = pso.state.forest.leaf_indices.shape
    # permute back output arrays with a tree axis to storage order
    if order is not None:
        # invert the permutation with a scatter, not `argsort`: since jax
        # 0.11.2, xla:gpu rewrites `argsort(order)` into a scatter that indexes
        # the chains in the dtype of `order`, which wraps around with many
        # chains (openxla/xla#54126)
        inverse = (
            jnp.zeros_like(order)
            .at[order]
            .set(minimal_unsigned_arange(num_trees), unique_indices=True)
        )
        pertree_out = tree.map(lambda y: y[inverse, ...], pertree_out)

    # store the results in `state` and `moves`, then return
    state = replace(
        pso.state,
        resid=resid,
        forest=replace(
            pso.state.forest,
            leaf_tree=pertree_out.leaf_tree,
            log_likelihood=pertree_out.log_lk_ratio,
        ),
    )
    moves = replace(pso.moves, acc=pertree_out.acc, to_prune=pertree_out.to_prune)

    return state, moves


class SeqStageInAllTrees(Module):
    """The inputs to `accept_move_and_sample_leaves` that are shared by all trees."""

    X: UInt[Array, 'p n']
    """The predictors."""

    leaf_indices: UInt[Array, 'num_trees n'] | InPlace
    """The leaf indices for the largest version of each tree compatible with
    the move. Kept whole here and sliced per tree with
    `SeqStageInPerTree.tree_index`, instead of consumed as scan xs, because
    the scan batching rules move the chain axis of closed-over values to the
    front, matching the storage layout, while the xs rule would transpose it
    to after the tree axis. When looping over the chains, a view of the leaf
    indices of all the chains, see `accept_moves_sequential_stage`."""

    resid_reduction_config: ReductionConfig
    """How to sum the residuals in each leaf."""

    data_sharded: bool = field(static=True)
    """Whether the data axis is sharded across devices."""

    prec_scale: Float[Array, ' n'] | Float[Array, 'k k n'] | None
    """The scale of the precision of the error on each datapoint. If None, it
    is assumed to be 1."""

    save_ratios: bool = field(static=True)
    """Whether to save the acceptance ratios."""

    error_cov_inv: Float32[Array, 'k k'] | None
    """The global error precision scale, with the squared `inv_sdev_unit` folded
    in (see `bartz.mcmcstep.State.inv_sdev_unit`). Set only in the
    multivariate case with per-component error scales, where the sequential
    stage needs it to compute the leaf scores."""

    leaf_unit: Float32[Array, ''] | Float32[Array, ' k']
    """The storage unit of the leaf values, see `bartz.mcmcstep.Forest.leaf_unit`."""

    resid_unit: Float32[Array, ''] | Float32[Array, ' k']
    """The storage unit of the residuals, see `bartz.mcmcstep.State.resid_unit`."""

    resid_eff_scale: Float32[Array, ''] | Float32[Array, ' k']
    """The measured scale of the residuals, see `bartz.mcmcstep.State.resid_eff_scale`."""

    leaf_quantization: Int32[Array, ''] | None
    """Leaf quantization setting, see `bartz.mcmcstep.StepConfig`."""


class SeqStageInPerTree(Module):
    """The inputs to `accept_move_and_sample_leaves` that are separate for each tree."""

    # Although consumed one tree at a time by `lax.scan`, this object is only
    # ever constructed in the stacked (batched) form fed to the scan, so
    # `num_trees` stays a fixed (non-variadic) leading axis disambiguated by
    # rank/dtype (cf. `ParallelStageOut`); the per-tree slices reach `loop` via
    # scan, which does not re-run `__init__`.
    leaf_tree: (
        Float[Array, 'num_trees max_num_leaves']
        | Float[Array, 'num_trees k max_num_leaves']
    )
    """The leaf values of the trees."""

    prec_tree: (
        Float32[Array, 'num_trees max_num_leaves']
        | UInt32[Array, 'num_trees max_num_leaves']
        | Float32[Array, 'num_trees k k max_num_leaves']
    )
    """The likelihood precision scale in each leaf, in the same version of
    each tree as the leaf indices."""

    move: Moves
    """The proposed move, see `propose_moves`."""

    tree_index: UInt[Array, ' num_trees']
    """The index of the tree, used to slice `SeqStageInAllTrees.leaf_indices`."""

    prelkv: PreLkV
    """The pre-computed terms of the likelihood ratio which are specific to the tree."""

    prelf: PreLf
    """The pre-computed terms of the leaf sampling which are specific to the tree."""


class SeqStageOutPerTree(Module):
    """The outputs of `accept_move_and_sample_leaves` that are separate for each tree."""

    # Constructed one tree at a time, then stacked along a leading tree axis by
    # the loop over trees. `acc` comes first to fix `num_trees` before the
    # union in `leaf_tree` is checked, else its first alternative would match a
    # multivariate tree with `num_trees` set to `k`.
    acc: Bool[Array, '*num_trees']
    """Whether the move was accepted."""

    to_prune: Bool[Array, '*num_trees']
    """Whether, to reflect the acceptance status of the move, the state should
    be updated by pruning the leaves involved in the move."""

    leaf_tree: (
        Float[Array, '*num_trees max_num_leaves']
        | Float[Array, '*num_trees k max_num_leaves']
    )
    """The new leaf values of the tree."""

    log_lk_ratio: Float32[Array, '*num_trees'] | None
    """The logarithm of the likelihood ratio for the move. `None` if not to be
    saved."""


def loop_over_trees(
    resid: Float[Array, ' n'] | Float[Array, ' k n'],
    at: SeqStageInAllTrees,
    pts: SeqStageInPerTree,
    used_trees: Int32[Array, ''] | None,
    *,
    unroll: int | bool,
    block_size: int,
) -> tuple[Float[Array, ' n'] | Float[Array, ' k n'], SeqStageOutPerTree]:
    """Apply `accept_move_and_sample_leaves` to the trees in order.

    The loop is a `variable_length_scan` over the first `used_trees` trees.
    """

    def loop(
        resid: Float[Array, ' n'] | Float[Array, ' k n'],
        pt: SeqStageInPerTree,
        use: Bool[Array, ''] | None,
    ) -> tuple[Float[Array, ' n'] | Float[Array, ' k n'], SeqStageOutPerTree]:
        return accept_move_and_sample_leaves(resid, at, pt, use)

    return variable_length_scan(
        loop, resid, pts, used_trees, block_size=block_size, unroll=unroll
    )


@named_call
def accept_move_and_sample_leaves(
    resid: Float[Array, ' n'] | Float[Array, ' k n'],
    at: SeqStageInAllTrees,
    pt: SeqStageInPerTree,
    use: Bool[Array, ''] | None = None,
) -> tuple[Float[Array, ' n'] | Float[Array, ' k n'], SeqStageOutPerTree]:
    """
    Accept or reject a proposed move and sample the new leaf values.

    Parameters
    ----------
    resid
        The residuals (data minus forest value), in units of `at.resid_unit`
        and a possibly narrow dtype (see `State.resid`). The reduction over the
        residuals runs in these units; the per-leaf sums are scaled back to data
        units afterwards.
    at
        The inputs that are the same for all trees.
    pt
        The inputs that are separate for each tree.
    use
        If `False`, leave the residuals unchanged, and the other outputs are to
        be discarded. `None` is equivalent to `True`.

    Returns
    -------
    resid : Float[Array, 'n'] | Float[Array, ' k n']
        The updated residuals, in the same stored units and dtype as the input.
    out : SeqStageOutPerTree
        The other outputs.
    """
    leaf_indices = at.leaf_indices[pt.tree_index, :]

    # sum residuals in each leaf, in tree proposed by grow move
    if at.prec_scale is None:
        scaled_resid = resid
    else:
        scaled_resid = resid * at.prec_scale

    *_, max_num_leaves = pt.leaf_tree.shape

    resid_tree = sum_resid(
        scaled_resid,
        leaf_indices,
        max_num_leaves,
        at.resid_reduction_config,
        at.data_sharded,
    )

    # the residuals are stored and reduced in units of `resid_unit` (and a
    # possibly narrow dtype) for bandwidth; the float32 per-leaf sums are scaled
    # back to data units here, after the reduction and before everything else.
    # with error scales, the sums keep the stored `prec_scale` units, whose
    # `inv_sdev_unit ** 2` factor is folded into the error precision instead
    resid_tree *= at.resid_unit[..., None]

    # convert the starting tree to data units; multiplying by the float32
    # scale also takes care of upcasting narrow leaf dtypes
    prev_leaf_tree = at.leaf_unit[..., None] * pt.leaf_tree

    # subtract starting tree from function
    resid_tree += pt.prec_tree * prev_leaf_tree

    # sum residuals in parent node modified by move and compute likelihood;
    # the parent goes after the leaves, where `prelf` has its terms
    assert pt.move.lr_leaves.dtype == jnp.int32
    resid_lrt = append_total(resid_tree[..., pt.move.lr_leaves])
    resid_tree = jnp.concatenate([resid_tree, resid_lrt[..., 2:]], axis=-1)

    log_lk_ratio = compute_likelihood_ratio(resid_lrt, pt.prelkv, at.error_cov_inv)

    # calculate accept/reject ratio; the ratio is filled in by `complete_ratio`
    assert pt.move.log_trans_prior_ratio is not None
    log_ratio = pt.move.log_trans_prior_ratio + log_lk_ratio
    log_ratio = jnp.where(pt.move.grow, log_ratio, -log_ratio)
    if not at.save_ratios:
        log_lk_ratio = None

    # determine whether to accept the move
    acc = pt.move.allowed & (pt.move.logu <= log_ratio)

    # compute leaves posterior and sample leaves
    if at.error_cov_inv is not None:
        # multivariate w/ per-component error scales
        b_tree = compute_B(at.error_cov_inv, resid_tree)
        mean_post = solve_leaf(pt.prelf.mean_factor, b_tree)
    elif resid.ndim > 1:
        # multivariate homoskedastic or scalar error scales
        mean_post = jnp.einsum('kil,kl->il', pt.prelf.mean_factor, resid_tree)
    else:
        # univariate
        mean_post = resid_tree * pt.prelf.mean_factor
    leaf_tree = mean_post + pt.prelf.centered_leaves

    # split the parent off the leaves; if it ends up a leaf, copy its value
    # to the indices of its children, such that the leaf indices point to the
    # correct leaf. The left one is its own index, while the mirroring on the
    # right one persists into the output state, where it keeps the
    # not-yet-pruned `leaf_indices` valid to evaluate the trees
    to_prune = acc ^ pt.move.grow
    leaf_tree = set_leaf_pair(
        leaf_tree[..., :max_num_leaves],
        leaf_tree[..., max_num_leaves:],
        to_prune,
        pt.move.lr_leaves,
    )

    # round the new leaves to the storage units and dtype; the residuals are
    # then updated with the rounded values to stay consistent with the trees
    leaf_tree = leaf_tree / at.leaf_unit[..., None]
    if at.leaf_quantization is not None:
        # quantize the leaves such that the residual updates below are mostly
        # exact. the target grid is the spacing of `resid.dtype` values of
        # magnitude 2^leaf_quantization in units of the measured residual
        # scale, so 2^(leaf_quantization - nmant) * resid_eff_scale in data
        # units; dividing by leaf_unit converts it to the leaf units
        # `leaf_tree` is in here. the scales are powers of two, so the quantum
        # is one too and the leaf storage dtype's own (coarser) rounding below
        # preserves multiples of it.
        nmant = jnp.finfo(resid.dtype).nmant
        quantum = (at.resid_eff_scale / at.leaf_unit) * 2.0 ** (
            at.leaf_quantization - nmant
        )
        leaf_tree = jnp.round(leaf_tree / quantum[..., None]) * quantum[..., None]
    # round to the storage dtype explicitly before converting: xla's
    # excess-precision optimization (on by default) may otherwise elide the
    # narrowing conversion in the `leaf_delta` computation below, updating the
    # residuals with unrounded leaves while the trees store rounded ones
    finfo = jnp.finfo(pt.leaf_tree.dtype)
    leaf_tree = lax.reduce_precision(leaf_tree, finfo.nexp, finfo.nmant)
    leaf_tree = leaf_tree.astype(pt.leaf_tree.dtype)

    # replace old tree with new tree in function values; the per-leaf data-unit
    # delta is converted back to the stored residual units and dtype *before* the
    # scatter, so the n-sized update stays in the narrow `resid` storage
    leaf_delta = prev_leaf_tree - at.leaf_unit[..., None] * leaf_tree
    # `resid_unit` is a power of 2, so its reciprocal is exact
    inv_resid_unit = jnp.reciprocal(at.resid_unit)
    if use is not None:
        # the conversion factor zeroes the delta of a tree not in use, instead
        # of an elementwise select that xla on gpu would repeat for each
        # datapoint
        inv_resid_unit = jnp.where(use, inv_resid_unit, 0.0)
    delta = (leaf_delta * inv_resid_unit[..., None]).astype(resid.dtype)
    # on cpu, materialize the per-leaf delta, else xla fuses its computation
    # into the gather and repeats it for each datapoint; on gpu that is cheaper
    # than the extra kernel launch
    delta = cpu_barrier(delta)
    resid += delta[..., leaf_indices]

    out = SeqStageOutPerTree(
        acc=acc, to_prune=to_prune, leaf_tree=leaf_tree, log_lk_ratio=log_lk_ratio
    )
    return resid, out


@named_call
def sum_resid(
    scaled_resid: Float[Array, ' n'] | Float[Array, 'k n'] | Float[Array, 'k k n'],
    leaf_indices: UInt[Array, ' n'],
    max_num_leaves: int,
    reduction_config: ReductionConfig,
    data_sharded: bool,
) -> (
    Float32[Array, ' {max_num_leaves}']
    | Float32[Array, 'k {max_num_leaves}']
    | Float32[Array, 'k k {max_num_leaves}']
):
    """
    Sum the residuals in each leaf.

    Parameters
    ----------
    scaled_resid
        The residuals (data minus forest value) multiplied by the error
        precision scale.
    leaf_indices
        The leaf indices of the tree (in which leaf each data point falls into).
    max_num_leaves
        The size of the leaf arrays, see `bartz.mcmcstep.Forest.leaf_tree`.
    reduction_config
        How to sum the residuals in each leaf.
    data_sharded
        Whether the data axis is sharded; if true, the result is psum-reduced
        across the ``'data'`` axis of the enclosing `shard_map`.

    Returns
    -------
    The per-leaf sum, with the same leading dimensions as ``scaled_resid`` and a trailing axis over the leaves.
    """
    return reduction_config._reduce(  # noqa: SLF001
        scaled_resid,
        leaf_indices,
        size=max_num_leaves,
        dtype=jnp.float32,
        data_sharded=data_sharded,
    )


def _compute_likelihood_ratio_uv(
    resid_lrt: Float32[Array, ' 3'], prelkv: PreLkV
) -> Float32[Array, '']:
    # quadratic form r * v * r for each of the (left, right, total) terms
    qf = resid_lrt * resid_lrt * prelkv.lrt
    exp_term = 0.5 * (qf @ jnp.array([1.0, 1.0, -1.0]))
    return prelkv.log_sqrt_term + exp_term


def _compute_likelihood_ratio_mv(
    resid_lrt: Float32[Array, 'k 3'], prelkv: PreLkV
) -> Float32[Array, '']:
    # quadratic form r' M r for each of the (left, right, total) terms
    qf = jnp.einsum('it,tij,jt->t', resid_lrt, prelkv.lrt, resid_lrt)
    exp_term = 0.5 * (qf @ jnp.array([1.0, 1.0, -1.0]))
    return prelkv.log_sqrt_term + exp_term


def _compute_likelihood_ratio_mv_het(
    resid_lrt: Float32[Array, 'k k 3'],
    error_cov_inv: Float32[Array, 'k k'],
    prelkv: PreLkV,
) -> Float32[Array, '']:
    b = compute_B(error_cov_inv, resid_lrt)  # (k, 3)
    y = solve_triangular(prelkv.lrt, b.T[..., None], lower=True).squeeze(-1)  # (3, k)
    qf = jnp.einsum('ti,ti->t', y, y)
    exp_term = 0.5 * (qf @ jnp.array([1.0, 1.0, -1.0]))
    return prelkv.log_sqrt_term + exp_term


@named_call
def compute_likelihood_ratio(
    resid_lrt: (Float32[Array, ' 3'] | Float32[Array, 'k 3'] | Float32[Array, 'k k 3']),
    prelkv: PreLkV,
    error_cov_inv: Float32[Array, 'k k'] | None,
) -> Float32[Array, '']:
    """
    Compute the likelihood ratio of a grow move.

    Parameters
    ----------
    resid_lrt
        The sum of the residuals (scaled by error precision scale) of the
        datapoints falling in the left child, right child, and parent node
        involved in the move, stacked along the trailing axis.
    prelkv
        The pre-computed terms of the likelihood ratio, see
        `precompute_likelihood_terms`.
    error_cov_inv
        The global error precision scale, with the squared `inv_sdev_unit` folded
        in (see `bartz.mcmcstep.State.inv_sdev_unit`). Set only in the
        multivariate case with per-component error scales.

    Returns
    -------
    The log-likelihood ratio log P(data | new tree) - log P(data | old tree).
    """
    if error_cov_inv is not None:
        return _compute_likelihood_ratio_mv_het(resid_lrt, error_cov_inv, prelkv)
    elif resid_lrt.ndim > 1:
        return _compute_likelihood_ratio_mv(resid_lrt, prelkv)
    else:
        return _compute_likelihood_ratio_uv(resid_lrt, prelkv)


@named_call
def accept_moves_final_stage(state: State, moves: Moves) -> State:
    """
    Post-process the mcmc state after accepting/rejecting the moves.

    This function is separate from `accept_moves_sequential_stage` to signal it
    can work in parallel across trees.

    The prunes are not applied to `bartz.mcmcstep.Forest.leaf_indices` here;
    they are recorded in `to_prune`/`move_node` and applied at the beginning of
    the next step.

    Parameters
    ----------
    state
        A partially updated BART mcmc state.
    moves
        The proposed moves (see `propose_moves`) as updated by
        `accept_moves_sequential_stage`.

    Returns
    -------
    The fully updated BART mcmc state.
    """
    assert moves.acc is not None
    assert moves.to_prune is not None
    return replace(
        state,
        forest=replace(
            state.forest,
            grow_acc_count=jnp.sum(moves.acc & moves.grow),
            prune_acc_count=jnp.sum(moves.acc & ~moves.grow),
            to_prune=moves.to_prune,
            move_node=moves.lrt_nodes[..., 2],
            tree_life=update_tree_life(state.forest.tree_life, moves),
            split_tree=apply_moves_to_split_trees(state.forest.split_tree, moves),
            affluence_tree=apply_moves_to_affluence_trees(
                state.forest.affluence_tree, moves
            ),
        ),
    )


def update_tree_life(
    tree_life: Int32[Array, ' num_trees'], moves: Moves
) -> Int32[Array, ' num_trees']:
    """Age the trees by one step, resetting those just pruned to a lone root."""
    assert moves.acc is not None
    pruned_to_root = moves.acc & ~moves.grow & (moves.lrt_nodes[:, 2] == 1)
    return jnp.where(pruned_to_root, 0, tree_life + 1)


@named_call
def apply_moves_to_leaf_indices(
    leaf_indices: UInt[Array, 'num_trees n'],
    to_prune: Bool[Array, ' num_trees'],
    move_node: Int32[Array, ' num_trees'],
) -> UInt[Array, 'num_trees n']:
    """
    Apply the prunes pending from the previous step to the leaf indices.

    Parameters
    ----------
    leaf_indices
        The index of the leaf each datapoint falls into, in the largest version
        of each tree compatible with the last moves (see
        `Forest.leaf_indices`).
    to_prune
        Whether the last move on each tree ended in a prune yet to be applied.
    move_node
        The node the last move on each tree operated on.

    Returns
    -------
    The updated leaf indices.
    """
    return _apply_moves_to_leaf_indices(leaf_indices, to_prune, move_node)


@vmap
def _apply_moves_to_leaf_indices(
    leaf_indices: UInt[Array, ' n'],
    to_prune: Bool[Array, ''],
    move_node: Int32[Array, ''],
) -> UInt[Array, ' n']:
    """Implement `apply_moves_to_leaf_indices`."""
    # the left child shares its index with the node
    left = node_to_leaf_index(move_node).astype(leaf_indices.dtype)
    right = move_node.astype(leaf_indices.dtype)
    return jnp.where(to_prune & (leaf_indices == right), left, leaf_indices)


@named_call
def apply_moves_to_split_trees(
    split_tree: UInt[Array, 'num_trees max_num_leaves'], moves: Moves
) -> UInt[Array, 'num_trees max_num_leaves']:
    """
    Update the split trees to match the accepted move.

    Parameters
    ----------
    split_tree
        The cutpoints of the decision nodes in the initial trees.
    moves
        The proposed moves (see `propose_moves`), as updated by
        `accept_moves_sequential_stage`.

    Returns
    -------
    The updated split trees.
    """
    return _apply_moves_to_split_trees(split_tree, moves)


@vmap
def _apply_moves_to_split_trees(
    split_tree: UInt[Array, ' max_num_leaves'], moves: Moves
) -> UInt[Array, ' max_num_leaves']:
    """Implement `apply_moves_to_split_trees`."""
    assert moves.to_prune is not None
    # a single scatter serves both cases: an accepted grow writes the new
    # cutpoint, while pruning (accepted prune or rejected grow) zeroes the node
    return split_tree.at[
        jnp.where(moves.grow | moves.to_prune, moves.lrt_nodes[2], split_tree.size)
    ].set(jnp.where(moves.to_prune, 0, moves.grow_split).astype(split_tree.dtype))


@named_call
def apply_moves_to_affluence_trees(
    affluence_tree: Bool[Array, 'num_trees max_num_leaves'], moves: Moves
) -> Bool[Array, 'num_trees max_num_leaves']:
    """
    Update the affluence trees to match the accepted move.

    The affluence tree marks the growable leaves; this restores that invariant
    after the move by re-marking only the nodes it touched, starting from the
    clean pre-move mask.

    Parameters
    ----------
    affluence_tree
        The mask of the growable leaves in the initial trees.
    moves
        The proposed moves (see `propose_moves`), as updated by
        `accept_moves_sequential_stage`.

    Returns
    -------
    The updated affluence trees.
    """
    return _apply_moves_to_affluence_trees(affluence_tree, moves)


@vmap
def _apply_moves_to_affluence_trees(
    affluence_tree: Bool[Array, ' max_num_leaves'], moves: Moves
) -> Bool[Array, ' max_num_leaves']:
    """Implement `apply_moves_to_affluence_trees`."""
    assert moves.to_prune is not None
    assert moves.lrt_affluent is not None
    # GROW: node becomes internal, children become leaves with their affluence.
    # PRUNE (accepted prune or rejected grow): node becomes a leaf with its
    # affluence, children are deleted. Either way all three nodes are written:
    # the mask keeps the affluence of the nodes that become leaves and zeroes
    # the rest. If no move is applied (a rejected prune), the indices resolve
    # to `size` and the writes drop.
    becomes_leaf = moves.to_prune ^ jnp.array([True, True, False])
    return affluence_tree.at[
        jnp.where(moves.grow | moves.to_prune, moves.lrt_nodes, affluence_tree.size)
    ].set(moves.lrt_affluent & becomes_leaf)


@jit
def _sample_wishart_bartlett(
    key: Key[Array, ''],
    df: Float32[Array, ''] | float,
    scale_inv: Float32[Array, 'k k'],
) -> Float32[Array, 'k k']:
    """
    Sample a precision matrix W ~ Wishart(df, scale_inv^-1) using Bartlett decomposition.

    Parameters
    ----------
    key
        A JAX random key
    df
        Degrees of freedom
    scale_inv
        Scale matrix of the corresponding Inverse Wishart distribution

    Returns
    -------
    A sample from Wishart(df, scale)
    """
    keys = split(key)

    # Diagonal elements: A_ii ~ sqrt(chi^2(df - i)), with chi^2(k) = Gamma(k/2, scale=2).
    # sqrt(2 * Gamma) = sqrt(2) * exp(loggamma / 2), folding the sqrt into the exp.
    k, _ = scale_inv.shape
    df_vector = df - jnp.arange(k)
    diag_A = jnp.sqrt(2.0) * jnp.exp(loggamma(keys.pop(), df_vector / 2.0) / 2.0)

    off_diag_A = random.normal(keys.pop(), (k, k))
    A = jnp.tril(off_diag_A, -1) + jnp.diag(diag_A)
    L = chol_with_gersh(scale_inv, absolute_eps=True)
    T = solve_triangular(L, A, lower=True, trans='T')

    return T @ T.T


def sample_wishart_posterior(
    key: Key[Array, ''],
    prior: Wishart,
    count: Int32[Array, ''] | Int32[Array, ' k'],
    scatter: Float32[Array, ''] | Float32[Array, ' k'] | Float32[Array, 'k k'],
) -> Float32[Array, ''] | Float32[Array, 'k k']:
    """Draw a precision matrix from its conjugate posterior.

    Parameters
    ----------
    key
        A jax random key.
    prior
        The prior on the precision; `Wishart.nu` and `Wishart.rate` must be set.
    count
        The number of observations. It can vary per component only with a
        `DiagWishart` prior. Fractional counts are not supported.
    scatter
        The sum of the outer products of the observations: the full matrix with
        a dense `Wishart` prior, only its diagonal with a `DiagWishart`, a
        scalar sum of squares in the univariate case.

    Returns
    -------
    A draw from the posterior, with the same shape as `Wishart.rate`.
    """
    assert prior.nu is not None
    assert prior.rate is not None

    if prior.rate.ndim == 2 and not isinstance(prior, DiagWishart):
        assert scatter.shape == prior.rate.shape
        return _sample_wishart_bartlett(key, prior.nu + count, prior.rate + scatter)
    else:
        # independent gamma per component; the variance df matches the inverse
        # wishart marginals
        marginal_nu = prior.inv_wishart_marginal_nu
        assert marginal_nu is not None
        alpha = marginal_nu / 2 + count / 2

        kshape = prior.rate.shape[:1]
        assert scatter.shape == kshape
        rate = jnp.diagonal(prior.rate) if kshape else prior.rate
        beta = rate / 2 + scatter / 2

        # draw the gamma from the first of a split, mirroring the Bartlett
        # sampler in the dense path so the two branches coincide at k=1
        keys = split(key)
        prec = jnp.exp(loggamma(keys.pop(), alpha, kshape)) / beta
        if kshape:
            prec = jnp.diag(prec)
        return prec


def step_resid_eff_scale(
    state: State,
    norm2: Float32[Array, ''] | Float32[Array, ' k'],
    prec_sum: Float32[Array, ''] | Float32[Array, ' k'],
) -> State:
    """Update `State.resid_eff_scale` with the measured scale of the residuals.

    Parameters
    ----------
    state
        A BART MCMC state.
    norm2
        The squared (precision-scaled, masked) norm of the residuals in data units.
    prec_sum
        The sum of the precision scales (unmasked-datapoint count without
        error scales), matching the scaling of `norm2`.

    Returns
    -------
    The state with `resid_eff_scale` set to the residual rms rounded to a power of two.
    """
    scale = round_to_pow2(jnp.sqrt(norm2 / prec_sum))
    # keep the previous scale if the residuals vanish
    scale = jnp.where(scale == 0, state.resid_eff_scale, scale)
    return replace(state, resid_eff_scale=scale)


def _step_error_cov_inv_mv(key: Key[Array, ''], state: State) -> State:
    # keep the residuals in their stored (narrow) dtype and resid_unit units;
    # the reduction accumulates in float32 and its (k, k) result is rescaled to
    # data units, so no n-sized float32 array is ever materialized
    config = data_config(state)

    # unit of the stored precision-scaled residuals: `resid` is in `resid_unit`
    # units and `inv_sdev_scale` in `inv_sdev_unit` units (1 without error
    # scales, per-component with 2-D `inv_sdev_scale`)
    scale = state.resid_unit * state.inv_sdev_unit

    if config is None:
        resid = state.resid
        if state.inv_sdev_scale is not None:
            resid *= state.inv_sdev_scale
        rrt = jnp.einsum('an,bn->ab', resid, resid, preferred_element_type=jnp.float32)
    else:
        return config._error_cov(key, state, True)  # noqa: SLF001
    rrt *= jnp.outer(scale, scale)
    if state.config.data_sharded:
        rrt = lax.psum(rrt, 'data')

    # we take the max as a way to take any of the in this case equal values in
    # n_non_missing
    count = jnp.max(state.n_non_missing)

    prec = sample_wishart_posterior(key, state.error_cov_inv, count, rrt)
    state = step_resid_eff_scale(state, jnp.diagonal(rrt), state.sum_diag_prec_scale)
    return replace(state, error_cov_inv=replace(state.error_cov_inv, value=prec))


def _step_error_cov_inv_diag(key: Key[Array, ''], state: State) -> State:
    """Per-component inverse-gamma update for univariate, mixed, and partial-missing paths."""
    # keep the residuals in their stored (narrow) dtype and resid_unit units;
    # the reduction accumulates in float32 and its small result is rescaled to
    # data units, so no n-sized float32 array is ever materialized
    config = data_config(state)

    # `resid` is stored in `resid_unit` units and `inv_sdev_scale` in
    # `inv_sdev_unit` units (1 without error scales)
    if config is None:
        resid = state.resid
        if state.inv_sdev_scale is not None:
            resid *= state.inv_sdev_scale
        norm2 = jnp.einsum(
            '...n,...n->...', resid, resid, preferred_element_type=jnp.float32
        )
    else:
        return config._error_cov(key, state, False)  # noqa: SLF001
    norm2 *= jnp.square(state.resid_unit * state.inv_sdev_unit)
    if state.config.data_sharded:
        norm2 = lax.psum(norm2, 'data')

    prec = sample_wishart_posterior(
        key, state.error_cov_inv, state.n_non_missing, norm2
    )
    if state.binary_indices is not None:
        # the binary components have unit error variance, they have no prior
        prec = prec.at[state.binary_indices, state.binary_indices].set(
            1.0, unique_indices=True
        )
    state = step_resid_eff_scale(state, norm2, state.sum_diag_prec_scale)
    return replace(state, error_cov_inv=replace(state.error_cov_inv, value=prec))


@named_call
def step_error_cov_inv(key: Key[Array, ''], state: State) -> State:
    """MCMC-update the inverse error covariance, if it has a prior."""
    if state.error_cov_inv.nu is None:
        return state
    elif state.error_cov_inv.value.ndim == 2 and not isinstance(
        state.error_cov_inv, DiagWishart
    ):
        return _step_error_cov_inv_mv(key, state)
    else:
        return _step_error_cov_inv_diag(key, state)


def leaf_scatter(
    forest: Forest,
) -> tuple[Int32[Array, ''], Float32[Array, ''] | Float32[Array, 'k k']]:
    """Count the leaves of the trees in use and sum their outer products.

    Parameters
    ----------
    forest
        The forest, with no chain axis.

    Returns
    -------
    count : Int32[Array, '']
        The total number of leaves over the trees in use.
    scatter : Float32[Array, ''] | Float32[Array, 'k k']
        The sum over the leaves of the outer product of the values, in data units.
    """
    # the value on the dangling right child of a pruned node mirrors the
    # parent's, so mask on the actual leaves only
    is_leaf = is_leaf_used(forest.split_tree)
    used = used_trees_mask(forest)
    if used is not None:
        is_leaf &= used[:, None]
    count = jnp.sum(is_leaf)
    leaf_tree = forest.leaf_tree
    if leaf_tree.ndim == 3:
        scatter = jnp.einsum(
            'tan,tbn,tn->ab',
            leaf_tree,
            leaf_tree,
            is_leaf,
            preferred_element_type=jnp.float32,
        )
        scatter *= jnp.outer(forest.leaf_unit, forest.leaf_unit)
    else:
        scatter = jnp.einsum(
            'tn,tn,tn->',
            leaf_tree,
            leaf_tree,
            is_leaf,
            preferred_element_type=jnp.float32,
        )
        scatter *= jnp.square(forest.leaf_unit)
    return count, scatter


@named_call
def step_sum_trees_prior_cov_inv(key: Key[Array, ''], state: State) -> State:
    """MCMC-update the sum of trees prior precision from its conjugate posterior, if it has a prior."""
    prior = state.forest.sum_trees_prior_cov_inv
    config = data_config(state)
    if prior.nu is None:
        return state
    elif config is not None and config._can_tree_prior(state.forest):  # noqa: SLF001
        return config._tree_prior(key, state)  # noqa: SLF001
    else:
        count, scatter = leaf_scatter(state.forest)
        # the precision of a leaf is the one of the sum times the trees in use
        scatter *= num_used_trees(state.forest)
        prec = sample_wishart_posterior(key, prior, count, scatter)
        return replace(
            state,
            forest=replace(
                state.forest, sum_trees_prior_cov_inv=replace(prior, value=prec)
            ),
        )


@named_call
def step_z(key: Key[Array, ''], state: State) -> State:
    """
    MCMC-update the latent variable for binary regression, if any.

    Parameters
    ----------
    key
        A jax random key.
    state
        A BART MCMC state.

    Returns
    -------
    The updated BART MCMC state.
    """
    if state.z is None:
        return state

    inv_sdev = state.inv_sdev_scale
    inv_sdev_unit = state.inv_sdev_unit
    err_scale = state.error_scale
    if state.binary_indices is not None:
        resid_unit = state.resid_unit[state.binary_indices]
        resid = state.resid[state.binary_indices, :]
        binary_y = state.y[state.binary_indices, :] != 0
        # per-component scales (2-D) are restricted to the binary components;
        # a scalar-per-datapoint scale (1-D) is shared and broadcasts as-is
        if inv_sdev is not None and inv_sdev.ndim > 1:
            inv_sdev = inv_sdev[state.binary_indices, :]
            inv_sdev_unit = inv_sdev_unit[state.binary_indices]
        if err_scale is not None and err_scale.ndim > 1:
            err_scale = err_scale[state.binary_indices, :]
    else:
        resid_unit = state.resid_unit
        resid = state.resid
        binary_y = state.y != 0

    trees_plus_offset = state.z - resid * resid_unit[..., None]
    if state.config.data_sharded:
        # decorrelate the seed across data shards; the seed is replicated
        # because the trees and most of the algorithm are replicated
        key = random.fold_in(key, lax.axis_index('data'))

    if err_scale is None:
        # homoskedastic probit: the latent error has unit scale. A missingness
        # mask (without error scales) needs no handling here: masked points are
        # dropped from the likelihood, so their latent is sampled like any other.
        resid = truncated_normal_onesided(key, (), ~binary_y, -trees_plus_offset)
    else:
        # heteroskedastic probit: the latent error has per-datapoint scale
        # `err_scale`, so threshold in standardized units, then rescale.
        assert inv_sdev is not None
        # masked datapoints draw garbage, but every consumer of `resid` scales
        # it by the (zero) `inv_sdev`, so the value is irrelevant as long as finite
        resid = err_scale * truncated_normal_onesided(
            key, (), ~binary_y, -trees_plus_offset * inv_sdev * inv_sdev_unit[..., None]
        )
    z = trees_plus_offset + resid

    resid = (resid / resid_unit[..., None]).astype(state.resid.dtype)
    if state.binary_indices is not None:
        resid = state.resid.at[state.binary_indices, :].set(resid, unique_indices=True)

    return replace(state, z=z, resid=resid)


# the log of a magnitude beyond which random fluctuations of the size of its
# square root are below float32 resolution
LOG_HUGE = 20 * math.log(10)


class S(Module):
    """Split probabilities, with the largest ones singled out."""

    log_s: Float32[Array, ' p']
    """The log split probabilities normalized over the selectable variables,
    -inf for the others."""

    log_top: Float32[Array, ' m']
    """The largest log split probabilities."""

    top_bit: UInt32[Array, ' p']
    """``2^i`` for the variable with the i-th largest split probability, 0 for
    the others."""

    log_rest: Float32[Array, '']
    """The log total split probability of the variables not in `log_top`."""

    rest_ratio: Float32[Array, ' p']
    """The split probability of each variable relative to the total of the
    variables not in `log_top`, 0 for those in `log_top`."""

    @classmethod
    def from_log_s(
        cls, log_s: Float32[Array, ' p'], selectable: Bool[Array, ' p'], num_top: int
    ) -> 'S':
        """Normalize `log_s` and single out its `num_top` largest values."""
        # mask and normalize log_s, all -inf if no variable is selectable
        log_s = log_softmax(log_s, where=selectable)

        # find the top probabilities
        (p,) = log_s.shape
        num_top = min(num_top, p)
        log_top, top_vars = lax.top_k(log_s, num_top)

        # index the top probabilities as bit positions
        assert num_top <= 32  # the bits fit in uint32
        top_bit = (
            jnp.zeros(p, jnp.uint32)
            .at[top_vars]
            .set(jnp.uint32(1) << jnp.arange(num_top, dtype=jnp.uint32))
        )

        # compute the total probability of other values
        log_rest_s = log_s.at[top_vars].set(-jnp.inf)
        log_rest = logsumexp(log_rest_s)

        # 0 for the top and unselectable variables, also when there are no others
        rest_ratio = jnp.where(
            jnp.isneginf(log_rest_s), 0.0, jnp.exp(log_rest_s - log_rest)
        )

        return cls(
            log_s=log_s,
            log_top=log_top,
            top_bit=top_bit,
            log_rest=log_rest,
            rest_ratio=rest_ratio,
        )


def log_blocked_mass_tree(
    key: Key[Array, ''],
    var_tree: UInt[Array, ' max_num_leaves'],
    split_tree: UInt[Array, ' max_num_leaves'],
    max_split: UInt[Array, ' p'],
    s: S,
) -> tuple[Int32[Array, ' max_num_leaves//2'], Float32[Array, ' max_num_leaves//2']]:
    """Data-augmentation mass blocked by a single tree, per blocking node.

    At each internal node, draws the latent augmentation weight ``lambda / e``
    (``lambda`` exponential, ``e`` the eligible split probability mass at the
    node), to add to every variable ineligible at that node. A node makes its
    splitting variable ineligible in the subtrees of the children where it
    exhausts the cutpoints, so the mass blocked for a variable is the sum, over
    the nodes splitting on it, of the weights in those subtrees.

    Parameters
    ----------
    key
        Random key for sampling.
    var_tree
        The splitting axes of the tree.
    split_tree
        The splitting points of the tree.
    max_split
        The maximum split index for each variable.
    s
        Split probabilities normalized over selectable variables, with the
        largest ones singled out.

    Returns
    -------
    var : Int32[Array, ' max_num_leaves//2']
        The splitting variable of each node in the upper half of the heap, `p`
        at non-internal nodes.
    log_mass : Float32[Array, ' max_num_leaves//2']
        The log of the mass the node blocks for its variable.
    """
    (max_num_leaves,) = split_tree.shape
    max_depth = max_num_leaves.bit_length() - 1
    p = max_split.size
    nodes = jnp.arange(max_num_leaves)
    split = split_tree.astype(jnp.int32)
    is_internal = split_tree.astype(bool)

    # Range [lo, hi) of cutpoints still available for each node's own splitting
    # variable, given the constraints inherited from the ancestors.
    lo, hi = vmap(split_range, in_axes=(None, None, None, 0, 0))(
        var_tree, split_tree, max_split, nodes, var_tree
    )

    # An internal node exhausts its own variable for a child when its cutpoint
    # sits at the matching end of the available range, so the variable becomes
    # ineligible throughout that child's subtree. Row 0 is the left child (low
    # end lo), row 1 the right child (high end hi - 1).
    blocks = is_internal & (split == jnp.stack([lo, hi - 1]))

    # A node can block at most its own splitting variable, so the per-variable
    # totals are recovered from these per-node blocks via top-down/bottom-up
    # accumulation over depth levels, rather than scanning each node's ancestors.

    # Ineligible mass per node: the s-mass of the variables blocked along the
    # path from the root. Each variable is blocked at exactly one node per path,
    # so summing the per-node increments top-down reproduces the per-node sum
    # over distinct ineligible variables. The variables with the largest
    # split probabilities are tracked as bits instead, as subtracting their
    # mass from 1 would cancel. As the bits do not repeat along a path, summing
    # them is the same as or-ing them.
    parent = nodes >> 1
    side = nodes & 1  # 0 if the node is a left child, 1 if a right child
    parent_blocks = blocks[side, parent]
    # var_tree[parent] is a valid index wherever parent_blocks holds (the parent
    # is then internal); elsewhere the clamped gather is masked away
    parent_var = var_tree[parent]
    ineligible_mass = jnp.where(parent_blocks, s.rest_ratio[parent_var], 0.0)
    ineligible_top = jnp.where(parent_blocks, s.top_bit[parent_var], 0)
    for level in range(1, max_depth):
        lhs, rhs = 1 << level, 1 << (level + 1)
        parent_mass = jnp.repeat(ineligible_mass[lhs >> 1 : rhs >> 1], 2)
        ineligible_mass = ineligible_mass.at[lhs:rhs].add(parent_mass)
        parent_top = jnp.repeat(ineligible_top[lhs >> 1 : rhs >> 1], 2)
        ineligible_top = ineligible_top.at[lhs:rhs].add(parent_top)

    # on cpu, materialize the accumulation and the eligible mass below, else xla
    # fuses their computations into their many uses and repeats them
    ineligible_mass, ineligible_top = cpu_barrier((ineligible_mass, ineligible_top))

    # Eligible mass per node, in log space: the largest split probabilities not
    # ineligible, plus the others minus the ineligible ones. It is positive at
    # internal nodes (the split variable is eligible), the clip only guards
    # against round-off. The sum is shifted by the largest term; this is faster
    # on cpu than a chain of logaddexp.
    log_rest = s.log_rest + jnp.log1p(-jnp.minimum(ineligible_mass, 1.0))
    (num_top,) = s.log_top.shape
    is_eligible = tuple(((ineligible_top >> i) & 1) == 0 for i in range(num_top))
    log_max = log_rest
    for i in range(num_top):
        log_max = jnp.where(is_eligible[i], jnp.maximum(log_max, s.log_top[i]), log_max)
    log_max = jnp.where(jnp.isneginf(log_max), 0.0, log_max)
    eligible = jnp.exp(log_rest - log_max)
    for i in range(num_top):
        eligible += jnp.where(is_eligible[i], jnp.exp(s.log_top[i] - log_max), 0.0)
    log_eligible = cpu_barrier(log_max + jnp.log(eligible))

    # Per-node augmentation weight lambda_b / e_b, zero at non-internal nodes. The
    # eligible mass can be tiny, so the weights and their sums below are in log
    # space, as they can exceed the float32 range.
    log_weight = jnp.log(random.exponential(key, (max_num_leaves,))) - log_eligible
    log_weight = jnp.where(is_internal, log_weight, -jnp.inf)

    # Subtree weight: total weight of each node's internal descendants and itself,
    # accumulated bottom-up. The children of the deepest decision level are leaves
    # and contribute nothing.
    log_subtree_weight = log_weight
    for level in range(max_depth - 2, -1, -1):
        lhs, rhs = 1 << level, 1 << (level + 1)
        children = log_subtree_weight[2 * lhs : 2 * rhs].reshape(-1, 2)
        children = jnp.logaddexp(children[:, 0], children[:, 1])
        log_subtree_weight = log_subtree_weight.at[lhs:rhs].set(
            jnp.logaddexp(log_subtree_weight[lhs:rhs], children)
        )

    # A variable blocked by node b at one of its children is ineligible in that
    # whole child subtree, so it accumulates the subtree weight. Only the upper
    # half of nodes have internal children (the deepest decision nodes block
    # into leaves, contributing nothing); their children are exactly
    # subtree_weight reshaped into [left, right] pairs.
    half = max_num_leaves // 2
    children = jnp.where(
        blocks[:, :half], log_subtree_weight.reshape(-1, 2).T, -jnp.inf
    )
    log_mass = jnp.logaddexp(*children)
    # int32 such that the out-of-bounds index p does not wrap around
    var = jnp.where(is_internal[:half], var_tree[:half], jnp.int32(p))
    return var, log_mass


def scatter_logaddexp(
    size: int, indices: Integer[Array, ' n'], values: Float32[Array, ' n']
) -> Float32[Array, ' {size}']:
    """Accumulate `values` at `indices` with `jnp.logaddexp`, ignoring indices out of bounds."""
    # jnp.logaddexp.at would also do this, but its implementation is much worse,
    # it uses a lax.scan along the reduction axis
    peak = jnp.full(size, -jnp.inf).at[indices].max(values, mode='drop')
    peak_at = peak.at[indices].get(mode='fill', fill_value=-jnp.inf)
    terms = jnp.where(jnp.isneginf(values), 0.0, jnp.exp(values - peak_at))
    total = jnp.zeros(size).at[indices].add(terms, mode='drop')
    return jnp.where(jnp.isneginf(peak), -jnp.inf, peak + jnp.log(total))


def sample_s_augmentation(key: Key[Array, ''], forest: Forest) -> Float32[Array, ' p']:
    """Sample the data-augmentation counts for the exact full conditional of `s`.

    At each internal node, the variables with no available cutpoint given the
    ancestors (plus the globally blocked ones) cannot be split on, so the plain
    Dirichlet update for `s` is only approximate. This samples, for each
    variable, the number of ineligible draws discarded before each realized
    split, to be added to the variable usage counts.

    Parameters
    ----------
    key
        Random key for sampling.
    forest
        The forest, providing the trees and the current `log_s`.

    Returns
    -------
    The log of the discarded-draws count for each variable.
    """
    assert forest.sparsity.log_s is not None
    keys = split(key)
    (num_trees, max_num_leaves) = forest.var_tree.shape

    # split probabilities normalized over the selectable (non-blocked) variables,
    # with the largest ones singled out. A node has less than max_depth
    # ineligible variables, one per ancestor. If some are not among the
    # largest, their mass is subtracted from the total of the others, and at
    # least max_depth + 1 of the 2 max_depth largest are eligible, each larger
    # than all the others: so the relative error of the eligible mass is about
    # float32 eps times p / (max_depth + 1).
    max_depth = max_num_leaves.bit_length() - 1
    s = S.from_log_s(forest.sparsity.log_s, forest.max_split > 0, 2 * max_depth)

    # blocked_mass[j] = sum over internal nodes where j is ineligible of
    # lambda_b / e_b, with lambda_b ~ Exponential(1); accumulated over the nodes
    # of all the trees at once, as a total per tree would take p values
    var, log_mass = vmap(log_blocked_mass_tree, in_axes=(0, 0, 0, None, None))(
        keys.pop(num_trees), forest.var_tree, forest.split_tree, forest.max_split, s
    )
    (p,) = forest.max_split.shape
    log_blocked_mass = scatter_logaddexp(p, var.reshape(-1), log_mass.reshape(-1))

    # the per-node discarded-draw counts are negative-multinomial, with no
    # closed form when summed over nodes, but their Gamma-Poisson mixture does:
    # A_j | {lambda_b} ~ Poisson(s_j * blocked_mass[j]), independent across j.
    # The counts can be huge, so they are in log space. Above 10^20, their
    # relative fluctuations are below float32 resolution, so the count is its
    # mean.
    log_rate = s.log_s + log_blocked_mass
    huge = log_rate > LOG_HUGE
    rate = jnp.exp(jnp.where(huge, 0.0, log_rate))
    count = poisson(keys.pop(), rate, dtype=jnp.float32)
    return jnp.where(huge, log_rate, jnp.log(count))


@named_call
def step_s(key: Key[Array, ''], state: State) -> State:
    """
    Update `log_s` using Dirichlet sampling.

    The prior is s ~ Dirichlet(theta/p, ..., theta/p), and the posterior
    is s ~ Dirichlet(theta/p + varcount, ..., theta/p + varcount), where
    varcount is the count of how many times each variable is used in the
    current forest. The variables with ``max_split == 0`` are excluded, also
    from the count `p`, and get arbitrary values.

    Parameters
    ----------
    key
        Random key for sampling.
    state
        The current BART state.

    Returns
    -------
    Updated BART state with re-sampled `log_s`.

    Notes
    -----
    By default this full conditional is approximate, because it ignores the
    decision rules forbidden by the ancestors of each node. If
    ``state.config.augment`` is set, the forbidden rules are accounted for
    exactly with the data augmentation of `sample_s_augmentation`.
    """
    assert state.forest.sparsity.theta is not None

    # reserve the Dirichlet draw key first and unconditionally, so it does not
    # depend on whether augmentation is on; then the two modes draw identically
    # when there are no forbidden rules, since the augmentation is exactly zero
    keys = split(key)
    log_s_key = keys.pop()

    # histogram current variable usage
    (p,) = state.forest.max_split.shape
    varcount = var_histogram(
        p, state.forest.var_tree, state.forest.split_tree, sum_batch_axis=-1
    )

    # the Dirichlet posterior concentration, optionally completed with the exact
    # accounting of forbidden rules via data augmentation, in log space as the
    # augmentation counts can be huge
    p_eff = count_selectable(state.forest.max_split > 0)
    log_alpha = jnp.log(state.forest.sparsity.theta / p_eff + varcount)
    if state.config.augment:
        log_alpha = jnp.logaddexp(
            log_alpha, sample_s_augmentation(keys.pop(), state.forest)
        )

    # sample from the Dirichlet posterior and update the forest with the new s;
    # above 10^20, the relative fluctuations of Gamma(alpha) are below float32
    # resolution, so log Gamma(alpha) is log(alpha)
    huge = log_alpha > LOG_HUGE
    alpha = jnp.exp(jnp.where(huge, 0.0, log_alpha))
    log_s = jnp.where(huge, log_alpha, loggamma(log_s_key, alpha))
    return replace(
        state,
        forest=replace(
            state.forest, sparsity=replace(state.forest.sparsity, log_s=log_s)
        ),
    )


@named_call
def step_theta(
    key: Key[Array, ''], state: State, *, num_grid: int | None = None
) -> State:
    """
    Update `theta`.

    The prior is theta / (theta + rho) ~ Beta(a, b).

    Parameters
    ----------
    key
        Random key for sampling.
    state
        The current BART state.
    num_grid
        The number of bins of the grid used to sample ``log(theta / rho)``. If
        not specified, it grows with the number of predictors, see Notes.

    Returns
    -------
    Updated BART state with re-sampled `theta`.

    Notes
    -----
    The draw is from an approximation of the full conditional of ``v =
    log(theta / rho)``, which interpolates its logarithm linearly between the
    edges of the bins of an evenly spaced grid over the range of `v` allowed by
    `Sparsity.log_theta_range`. The full conditional of `v` gets
    narrower with the number of predictors `p`, roughly with standard deviation
    ``1 / sqrt(p)``, so by default the number of bins is ``320 sqrt(p)``, clipped
    to [1000, 10000]. Beyond that, the approximation is accurate only to
    within a bin.
    """
    forest = state.forest
    assert forest.sparsity.log_s is not None
    assert forest.sparsity.rho is not None
    assert forest.sparsity.a is not None
    assert forest.sparsity.b is not None
    assert forest.sparsity.log_theta_range is not None

    if num_grid is None:
        (p,) = forest.max_split.shape
        num_grid = min(max(round(320 * p**0.5), 1000), 10_000)

    keys = split(key)

    # log_p(v) is the exact full conditional log pdf of v
    log_p = partial(
        _log_p_v,
        log_s=forest.sparsity.log_s,
        selectable=forest.max_split > 0,
        a=forest.sparsity.a,
        b=forest.sparsity.b,
        rho=forest.sparsity.rho,
    )

    # the mass of each bin, under the log-linear interpolation of the density
    grid_range = forest.sparsity.log_theta_range
    width = 2 * grid_range / num_grid
    edges = jnp.linspace(-grid_range, grid_range, num_grid + 1)
    # on cpu, materialize the log density, else xla fuses its computation into
    # its two uses per bin below and repeats it
    log_p_edges = cpu_barrier(log_p(edges))
    rise = jnp.diff(log_p_edges)  # change of the log density across each bin
    log_pmf = log_p_edges[:-1] + jnp.log(width) + log_expm1_ratio(rise)

    # where the log density overflows to -inf, the interpolated density is 0
    # across the bin, while the arithmetic above would give nan
    void = jnp.isneginf(log_p_edges[:-1]) | jnp.isneginf(log_p_edges[1:])
    rise = jnp.where(void, 0.0, rise)
    log_pmf = jnp.where(void, -jnp.inf, log_pmf)

    # on cpu, materialize log_pmf, else xla fuses its computation into each of
    # the two reductions in `categorical` and repeats it
    log_pmf = cpu_barrier(log_pmf)

    # draw a bin, then a point within it
    i = categorical(keys.pop(), log_pmf)
    v = edges[i] + width * sample_unit_exponential(keys.pop(), rise[i])

    theta = forest.sparsity.rho * jnp.exp(v)
    return replace(
        state, forest=replace(forest, sparsity=replace(forest.sparsity, theta=theta))
    )


def log_expm1_ratio(x: Float32[Array, '*shape']) -> Float32[Array, '*shape']:
    """Compute ``log((exp(x) - 1) / x)``, the log mass of ``exp(x t) dt`` on ``[0, 1]``."""
    # (e^x - 1) / x = e^x (1 - e^-x) / x, use the form with a negative exponent
    abs_x = jnp.abs(x)
    small = abs_x < 1e-4
    safe_abs_x = jnp.where(small, 1.0, abs_x)
    log_ratio_neg = jnp.where(
        small, -abs_x / 2, jnp.log(-jnp.expm1(-safe_abs_x)) - jnp.log(safe_abs_x)
    )
    return jnp.maximum(x, 0.0) + log_ratio_neg


def sample_unit_exponential(
    key: Key[Array, ''], x: Float32[Array, '']
) -> Float32[Array, '']:
    """Sample `t` in ``[0, 1]`` with density proportional to ``exp(x t)``."""
    u = random.uniform(key)
    small = jnp.abs(x) < 1e-4
    x = jnp.where(small, 1.0, x)  # avoid non-finite intermediates in the `small` case
    # invert the cdf (e^(x t) - 1) / (e^x - 1), written such that the
    # exponential can not overflow
    t_negative = jnp.log1p(u * jnp.expm1(jnp.minimum(x, 0.0))) / x
    t_positive = 1 + jnp.log(u + (1 - u) * jnp.exp(-jnp.maximum(x, 0.0))) / x
    t = jnp.where(x > 0, t_positive, t_negative)
    return jnp.where(small, u, jnp.clip(t, 0.0, 1.0))


def _log_p_v(
    v: Float32[Array, '*shape'],
    *,
    log_s: Float32[Array, ' p'],
    selectable: Bool[Array, ' p'],
    a: Float32[Array, ''],
    b: Float32[Array, ''],
    rho: Float32[Array, ''],
) -> Float32[Array, '*shape']:
    """Compute the unnormalized full conditional of ``v = log(theta / rho)``.

    With ``lambda = theta / (theta + rho)``, the Beta(a, b) prior density of
    `lambda`, times the Jacobian ``dlambda / dv = lambda (1 - lambda)``, gives
    the prior density of `v`, proportional to ``lambda^a (1 - lambda)^b``. The
    likelihood is the Dirichlet density of ``s = softmax(log_s)`` over the
    `p_eff` `selectable` variables, with concentration ``theta / p_eff``.
    """
    log_lambda = -jnp.logaddexp(0.0, -v)
    log1m_lambda = -jnp.logaddexp(0.0, v)
    p_eff = count_selectable(selectable)
    log_c = jnp.log(rho / p_eff) + v  # c = theta / p_eff
    c = jnp.exp(log_c)
    theta = p_eff * c

    # log of the Dirichlet density, Gamma(theta) / Gamma(c)^p prod(s)^c, up to
    # factors constant in theta. Expanding the log-gammas with Stirling's
    # formula, the terms of order theta log theta cancel exactly, leaving minus
    # theta times the divergence -log p - mean(log s) >= 0 of s from uniform,
    # computed from the unnormalized log_s. This avoids cancellations in float32.
    r_theta, r_c = stirling_remainder(jnp.stack([theta, c]))
    deviation = log_mean_exp_deviation(log_s, selectable)
    log_lk = (p_eff - 1) / 2 * log_c - theta * deviation + r_theta - p_eff * r_c

    return a * log_lambda + b * log1m_lambda + log_lk


def count_selectable(selectable: Bool[Array, ' p']) -> Int32[Array, '']:
    """Count the true entries, but at least 1 to be safe as divisor."""
    return jnp.maximum(jnp.count_nonzero(selectable), 1)


def log_mean_exp_deviation(
    x: Float32[Array, ' p'], where: Bool[Array, ' p']
) -> Float32[Array, '']:
    """Compute ``log(mean(exp(x - mean(x))))`` over `where` without cancellation, 0 if empty."""
    num = count_selectable(where)

    def mean(y: Float32[Array, ' p']) -> Float32[Array, '']:
        # not jnp.mean, which gives nan if `where` is all false
        return jnp.sum(y, where=where) / num

    x -= mean(x)
    # shift only if exp(x) could overflow, else expm1 retains the precision
    shift = jnp.maximum(jnp.max(x, where=where, initial=-jnp.inf) - 30.0, 0.0)
    # the result is invariant to shifting x, so remove the residual mean that
    # the centering leaves due to rounding
    return shift + jnp.log1p(mean(jnp.expm1(x - shift))) - mean(x)


def stirling_remainder(z: Float32[Array, '*shape']) -> Float32[Array, '*shape']:
    """Compute ``log Gamma(z) - (z - 1/2) log z + z - log(2 pi) / 2``, for ``z > 0``."""
    # use the recurrence r(z) = r(z + 1) + (z + 1/2) log(1 + 1/z) - 1 to bring
    # the argument where the asymptotic series is accurate
    shift = 4
    steps = stirling_step(z)
    for k in range(1, shift):
        steps += stirling_step_series(z + k)
    return jnp.where(
        z >= shift,
        stirling_series(jnp.maximum(z, shift)),
        stirling_series(z + shift) + steps,
    )


def stirling_series(z: Float32[Array, '*shape']) -> Float32[Array, '*shape']:
    """Asymptotic series of `stirling_remainder`, accurate in float32 for ``z >= 4``."""
    inv = jnp.reciprocal(z)
    inv2 = jnp.square(inv)
    coefs = (1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188, -691 / 360360, 1 / 156)
    series = 0.0
    for coef in reversed(coefs):
        series = coef + inv2 * series
    return inv * series


def stirling_step(w: Float32[Array, '*shape']) -> Float32[Array, '*shape']:
    """Compute ``(w + 1/2) log(1 + 1/w) - 1``, for ``w > 0``."""
    # below w = 1/2 the cancellation in the direct formula is mild
    direct = (w + 0.5) * jnp.log1p(jnp.reciprocal(w)) - 1
    series = stirling_step_series(jnp.maximum(w, 0.5), num_terms=14)
    return jnp.where(w >= 0.5, series, direct)


def stirling_step_series(
    w: Float32[Array, '*shape'], num_terms: int = 8
) -> Float32[Array, '*shape']:
    """Compute ``(w + 1/2) log(1 + 1/w) - 1`` without cancellation.

    The default `num_terms` is accurate for ``w >= 1``, 14 for ``w >= 1/2``.
    """
    # with x = 1 / (2 w + 1), it's atanh(x) / x - 1 = sum_k x^2k / (2k + 1)
    x2 = jnp.square(jnp.reciprocal(2 * w + 1))
    series = x2 / (2 * num_terms + 1)
    for k in range(num_terms - 1, 0, -1):
        series = x2 * (1 / (2 * k + 1) + series)
    return series


@named_call
def step_sparse(key: Key[Array, ''], state: State) -> State:
    """
    Update the sparsity parameters.

    This invokes `step_s`, and then `step_theta` only if the parameters of
    the theta prior are defined.

    Parameters
    ----------
    key
        Random key for sampling.
    state
        The current BART state.

    Returns
    -------
    Updated BART state with re-sampled `log_s` and `theta`.
    """
    config = data_config(state)
    if (
        config is not None
        and state.forest.sparsity.log_s is not None
        and config._can_sparse(state)  # noqa: SLF001
    ):
        return config._sparse(key, state)  # noqa: SLF001
    if state.config.sparse_on_at is not None:
        state = lax.cond(
            state.config.steps_done < state.config.sparse_on_at,
            lambda _key, state: state,
            _step_sparse,
            key,
            state,
        )
    return state


def _step_sparse(key: Key[Array, ''], state: State) -> State:
    keys = split(key)
    state = step_s(keys.pop(), state)
    if state.forest.sparsity.rho is not None:
        state = step_theta(keys.pop(), state)
    return state


@named_call
def step_config(state: State) -> State:
    config = state.config
    config = replace(config, steps_done=config.steps_done + 1)
    return replace(state, config=config)
