# bartz/src/bartz/mcmcstep/_state.py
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

"""Module defining the BART MCMC state and initialization."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial, reduce, wraps
from typing import Literal, NamedTuple, TypedDict, TypeVar, cast
from warnings import warn

import jax
import numpy
from equinox import error_if, filter_jit
from jax import NamedSharding, device_put, lax, make_mesh, random, shard_map, tree, vmap
from jax import numpy as jnp
from jax.sharding import AxisType, Mesh, PartitionSpec
from jax.typing import DTypeLike
from jaxtyping import (
    Array,
    Bool,
    Float,
    Float32,
    Int32,
    Integer,
    Key,
    PyTree,
    Shaped,
    UInt,
    UInt32,
)
from numpy import ndarray

from bartz._jaxext import (
    Module,
    cholesky,
    field,
    float32_matmuls,
    forbid_x64,
    get_cpu_thread_count,
    jaxtyping_disabled,
    jit,
    jit_active,
    minimal_unsigned_arange,
    minimal_unsigned_dtype,
    solve_triangular,
)
from bartz.grove import tree_depths
from bartz.mcmcstep._axes import CHAIN_AXIS, chain_vmap_axes, data_vmap_axes
from bartz.mcmcstep._lazy import (
    _is_lazy_or_none,
    _lazy_from_array,
    _LazyArray,
    _wrap_chain,
    add_dummy_axis,
    lazy,
)
from bartz.mcmcstep._reduction import (
    AutoBatchedReduction,
    AutoOneHotOrPopcountReduction,
    AutoOneHotReduction,
    ReductionConfig,
)
from bartz.npz import serializable

ArrayLike = Array | ndarray

FloatLike = float | Float[ArrayLike, '']


class OutcomeType(Enum):
    """Likelihood types for each outcome component in the regression."""

    continuous = 'continuous'
    """Continuous outcome with Normal error."""

    binary = 'binary'
    """Binary outcome in {0, 1} with probit link."""


T = TypeVar('T')


@serializable
class Wishart(Module):
    """A precision matrix with a Wishart prior, bundled with its current value.

    Represents a random precision (inverse covariance) ``value`` drawn from a
    Wishart prior with degrees of freedom `nu` and rate matrix `rate`. The
    univariate case (``k = 1``) is the Gamma special case; the relationship to
    the inverse-gamma prior on the variance is ``alpha = nu / 2``,
    ``beta = rate / 2``. The prior mean of the precision is ``nu * rate^-1``.
    Each marginal error variance (diagonal of the inverse) is inverse-gamma
    with ``alpha = inv_wishart_marginal_nu / 2``, ``beta = rate_ii / 2``.

    Set `nu` and `rate` to `None` to represent a precision held fixed at `value`
    with no prior (e.g. the identity in binary regression).
    """

    nu: Float32[Array, ''] | None
    """Degrees of freedom of the Wishart prior, or `None` if there is no prior."""

    rate: Float32[Array, ''] | Float32[Array, 'k k'] | None
    """The rate matrix of the Wishart prior (scalar for univariate), or `None`
    if there is no prior. Equal to the inverse-gamma ``scale`` in the
    univariate case."""

    value: Float32[Array, '*chains k k'] | Float32[Array, '*chains'] = field(
        chains=CHAIN_AXIS
    )
    """The precision matrix (scalar for univariate)."""

    def __init__(
        self,
        nu: FloatLike | None,
        rate: FloatLike | Float[ArrayLike, 'k k'] | None,
        value: FloatLike
        | Float[ArrayLike, '*chains k k']
        | Float[ArrayLike, '*chains'],
    ) -> None:
        # `init` passes a deferred `_LazyArray` (cast to `Array`) for `value` to
        # route it through sharding.
        assert (nu is None) == (rate is None), 'set both or neither of nu and rate'
        self.nu = None if nu is None else jnp.asarray(nu, jnp.float32)
        self.rate = None if rate is None else jnp.asarray(rate, jnp.float32)
        if isinstance(value, _LazyArray):
            self.value = cast(Array, value)
        else:
            self.value = jnp.asarray(value, jnp.float32)

    @classmethod
    def from_inv_wishart_marginal_nu(
        cls,
        marginal_nu: FloatLike,
        rate: FloatLike | Float[ArrayLike, 'k k'],
        value: FloatLike
        | Float[ArrayLike, '*chains k k']
        | Float[ArrayLike, '*chains'],
    ) -> 'Wishart':
        """Build the prior from the degrees of freedom of each marginal variance.

        Sets ``nu = marginal_nu + k - 1``, the inverse of
        `inv_wishart_marginal_nu`.
        """
        if jnp.ndim(rate) == 0:
            nu = marginal_nu
        else:
            k, _ = jnp.shape(rate)
            nu = marginal_nu + (k - 1)
        return cls(nu=nu, rate=rate, value=value)

    @property
    def inv_wishart_marginal_nu(self) -> Float32[Array, ''] | None:
        """Degrees of freedom of the inverse-gamma marginal of each variance.

        Equal to ``nu - k + 1``, or `None` if there is no prior.
        """
        if self.nu is None:
            return None
        else:
            assert self.rate is not None
            if self.rate.ndim == 0:
                return self.nu
            else:
                k, _ = self.rate.shape
                return self.nu - (k - 1)


@serializable
class DiagWishart(Wishart):
    """A diagonal precision matrix with independent chi-square diagonal entries.

    Despite the name this is not a Wishart restricted to diagonal matrices, but
    a convenience type: a diagonal precision whose entries are mutually
    independent, each with its own Gamma (scaled chi-square) prior. Only the
    multivariate (matrix) case is supported.

    With the same `nu` and `rate`, each component's variance has the same prior
    as the corresponding marginal variance under the dense `Wishart`: the gamma
    shape of each precision entry is ``inv_wishart_marginal_nu / 2``, not
    ``nu / 2``.

    Used for mixed binary-continuous regression and for continuous multivariate
    regression with per-datapoint missingness.
    """

    def __init__(
        self,
        nu: FloatLike | None,
        rate: FloatLike | Float[ArrayLike, 'k k'] | None,
        value: FloatLike
        | Float[ArrayLike, '*chains k k']
        | Float[ArrayLike, '*chains'],
    ) -> None:
        # explicit (delegating) init so the static checker uses this signature
        # instead of synthesizing a stricter one from the inherited fields
        assert rate is None or jnp.ndim(rate) == 2, (
            'DiagWishart supports only the multivariate (matrix) case'
        )
        super().__init__(nu, rate, value)


@serializable
class Sparsity(Module):
    """The parameters of the prior probability of the variables to split along."""

    log_s: Float32[Array, '*chains p'] | None = field(chains=CHAIN_AXIS)
    """The logarithm of the prior probability for choosing a variable to split
    along in a decision rule. Not normalized. Variables that do not have any
    available decision rule at a given node are masked away. If `None`, use a
    uniform distribution. Without `theta`, it is constant and shared by the
    chains, see `has_chains`."""

    theta: Float32[Array, '*chains'] | None = field(chains=CHAIN_AXIS)
    """The concentration parameter for the Dirichlet prior on the variable
    distribution `s`. If not set, `log_s` is left constant."""

    a: Float32[Array, ''] | None
    """First shape parameter of the prior on `theta`. If not set, `theta` is
    left constant."""

    b: Float32[Array, ''] | None
    """Second shape parameter of the prior on `theta`. If not set, `theta` is
    left constant."""

    rho: Float32[Array, ''] | None
    """Scale parameter of the prior on `theta`. If not set, `theta` is left constant."""

    log_theta_range: Float32[Array, ''] | None
    """The domain of `theta` is ``|log(theta / rho)| <= log_theta_range``.
    `None` if `theta` is constant."""

    @property
    def has_chains(self) -> bool:
        """Whether `log_s` and `theta` carry a chain axis.

        Only if `theta` is set and has a chain axis: otherwise `log_s` is
        constant and shared by the chains.
        """
        return self.theta is not None and self.theta.ndim > 0


@serializable
class Forest(Module):
    """Represents the MCMC state of a sum of trees."""

    # Implementation note related to runtime type checking: Heap-array fields
    # follow the `bartz.grove.TreesTrace` convention: the union-free integer
    # trees are declared before `leaf_tree` and carry the bindable
    # `max_num_leaves` axis, while `p_nonterminal` is checked against
    # `2*max_num_leaves`. Declaring a union-free `*chains`
    # field first binds the variadic chain axis (plus `num_trees` and
    # `max_num_leaves`) before `leaf_tree`'s `... | ... k ...` union is
    # evaluated, so the runtime typechecker can't mis-bind `*chains` against
    # the `k` axis of a multivariate forest (the layouts are otherwise
    # rank-ambiguous). No dummy anchor field needed.

    var_tree: UInt[Array, '*chains num_trees max_num_leaves'] = field(chains=CHAIN_AXIS)
    """Variables/predictors/axes of decision rules."""

    split_tree: UInt[Array, '*chains num_trees max_num_leaves'] = field(
        chains=CHAIN_AXIS
    )
    """Cutpoints/boundaries of decision rules."""

    affluence_tree: Bool[Array, '*chains num_trees max_num_leaves'] = field(
        chains=CHAIN_AXIS
    )
    """Marks leaves that can be grown."""

    leaf_tree: (
        Float[Array, '*chains num_trees max_num_leaves']
        | Float[Array, '*chains num_trees k max_num_leaves']
    ) = field(chains=CHAIN_AXIS)
    """The leaf values, in units of `leaf_unit`, laid out as in
    `bartz.grove.TreeHeaps`. The function computed by the forest is
    ``offset + leaf_unit * (sum of leaves)``."""

    leaf_unit: Float32[Array, ''] | Float32[Array, ' k']
    """The storage unit of the leaves. Keeps the stored values O(1) whatever
    the data units, so they do not under/overflow narrow `leaf_tree` dtypes.
    Set to the marginal prior standard deviation of a leaf with all the trees
    in use, rounded to a power of two so converting to and from data units is
    exact."""

    offset: Float32[Array, ''] | Float32[Array, ' k']
    """Constant shift added to the scaled sum of trees, see `leaf_tree`."""

    used_trees: Int32[Array, '*chains'] | None = field(chains=CHAIN_AXIS)
    """The number of trees in use, `None` if all the trees are always in use.
    Only the first `used_trees` trees in the arrays are part of the model;
    `step` skips the others in the sequential accept/reject loop and, on gpu or
    with few trees in use, in the update of `leaf_indices`. The other trees
    shall be lone roots with zero leaves, as `step` keeps them, such that the
    function computed by the forest is the sum of all the trees anyway."""

    grow_prop_count: Int32[Array, '*chains'] = field(chains=CHAIN_AXIS)
    """The number of grow proposals made during the last MCMC step."""

    prune_prop_count: Int32[Array, '*chains'] = field(chains=CHAIN_AXIS)
    """The number of prune proposals made during the last MCMC step."""

    grow_acc_count: Int32[Array, '*chains'] = field(chains=CHAIN_AXIS)
    """The number of grow moves accepted during the last MCMC step."""

    prune_acc_count: Int32[Array, '*chains'] = field(chains=CHAIN_AXIS)
    """The number of prune moves accepted during the last MCMC step."""

    max_split: UInt[Array, ' p']
    """The maximum split index for each predictor. The predictors with 0 are
    ignored, as if they did not exist."""

    blocked_vars: UInt[Array, ' q'] | None
    """The indices of the predictors with ``max_split == 0``, padded with
    values >= p, or `None` if there are none. Redundant with `max_split`, it
    speeds up proposing moves."""

    p_nonterminal: Float32[Array, ' 2*max_num_leaves']
    """The prior probability of each node being nonterminal (conditional on its
    ancestors leaving at least one available decision rule). Includes the nodes
    at maximum depth which shall be set to 0."""

    p_propose_grow: Float32[Array, ' max_num_leaves']
    """The unnormalized probability of picking a leaf for a grow proposal."""

    leaf_indices: UInt[Array, '*chains num_trees n'] = field(chains=CHAIN_AXIS, data=-1)
    """The index in `leaf_tree` of the leaf each datapoint falls into, for
    each tree, in the largest version of the tree compatible with the last
    moves.

    A pending prune (accepted prune or rejected grow, marked per-tree by
    `to_prune`) is not yet applied to the indices; `step` folds it in at the
    beginning of the next iteration. Evaluating the trees at these indices is
    correct anyway because `leaf_tree` mirrors the value of a pruned node onto
    its dangling right child, while the left one shares its index."""

    to_prune: Bool[Array, '*chains num_trees'] = field(chains=CHAIN_AXIS)
    """Whether the last move on each tree ended in a prune (accepted prune or
    rejected grow) whose application to `leaf_indices` is still pending."""

    move_node: Int32[Array, '*chains num_trees'] = field(chains=CHAIN_AXIS)
    """The node the last move on each tree operated on (the leaf to grow or
    the node to prune). Meaningful only where `to_prune` is set."""

    tree_life: Int32[Array, '*chains num_trees'] = field(chains=CHAIN_AXIS)
    """The number of MCMC steps since each tree was last pruned to a lone root,
    or since the start."""

    count_tree: UInt32[Array, '*chains num_trees max_num_leaves'] | None = field(
        chains=CHAIN_AXIS
    )
    """The number of datapoints at each index in `leaf_indices`, so in the same
    version of each tree: with a pending prune, the children are still counted
    apart. `None` if there are per-datapoint error scales and no
    minimum-points-per-node constraints, which makes the counts unused."""

    prec_tree: (
        Float32[Array, '*chains num_trees max_num_leaves']
        | Float32[Array, '*chains num_trees k k max_num_leaves']
        | None
    ) = field(chains=CHAIN_AXIS)
    """The sum of `State.prec_scale` over the datapoints at each index in
    `leaf_indices`, in the same units. `None` if there are no per-datapoint
    error scales, in which case `count_tree` takes its place."""

    min_points_per_decision_node: Int32[Array, ''] | None
    """The minimum number of data points in a decision node."""

    min_points_per_leaf: Int32[Array, ''] | None
    """The minimum number of data points in a leaf node."""

    log_trans_prior: Float32[Array, '*chains num_trees'] | None = field(
        chains=CHAIN_AXIS
    )
    """The log transition and prior Metropolis-Hastings ratio for the proposed
    move on each tree. Arbitrary for a tree without an allowed move, like those
    not in use."""

    log_likelihood: Float32[Array, '*chains num_trees'] | None = field(
        chains=CHAIN_AXIS
    )
    """The log likelihood ratio, dirty like `log_trans_prior`."""

    sum_trees_prior_cov_inv: Wishart
    """The prior precision matrix of the sum of trees (a scalar inverse
    variance for univariate), with its Wishart prior. Conditional on the tree
    structures, the leaves of the trees in use have zero mean and precision
    ``used_trees * sum_trees_prior_cov_inv.value`` (``num_trees`` if
    `used_trees` is not set), such that the prior covariance of the sum of
    trees does not depend on the number of trees. If `Wishart.nu` is `None`,
    the precision is held fixed."""

    sparsity: Sparsity
    """The parameters of the prior probability of the variables to split
    along."""

    @property
    def has_chains(self) -> bool:
        """Whether non-constant attributes in the forest carry an explicit chain axis."""
        return self.var_tree.ndim > 2


@serializable
class StepConfig(Module):
    """Options for the MCMC step."""

    steps_done: Int32[Array, '']
    """The number of MCMC steps completed so far."""

    sparse_on_at: Int32[Array, ''] | None
    """After how many steps to turn on variable selection. If `None`, variable
    selection is disabled."""

    resid_reduction_config: ReductionConfig
    """How to sum the residuals in each leaf."""

    count_reduction_config: ReductionConfig
    """How to count the datapoints in each leaf."""

    prec_reduction_config: ReductionConfig
    """How to sum the likelihood precisions in each leaf."""

    prec_count_num_trees: int | None = field(static=True)
    """Batch size for processing trees to compute count and prec trees, see `init`."""

    one_bin_prec_reduction: bool = field(static=True)
    """Whether to sum the precisions in only one child of a grown node and
    derive the other by difference. Ignored (always off) if there's no
    constraint on the number of points per leaf
    (`Forest.min_points_per_decision_node` and `Forest.min_points_per_leaf` are
    `None`)."""

    sequential_unroll: int | bool = field(static=True)
    """How much to unroll the sequential accept/reject loop over trees in
    `step`, if `Forest.used_trees` is not set. See the ``unroll`` argument of
    `jax.lax.scan`."""

    sequential_block_size: int | None = field(static=True)
    """If `Forest.used_trees` is set, the sequential accept/reject loop over
    trees in `step` visits them in fully unrolled blocks of this size, and
    checks whether there are trees in use left only between blocks. The visits
    to the trees not in use in the last block have no effect. If `None`, 2 on
    cpu and 4 on gpu."""

    parallel_block_size: int | None = field(static=True)
    """If `Forest.used_trees` is set, the update of `Forest.leaf_indices` and
    related caches in `step`, which is parallel across trees, processes the
    trees in blocks of this size, a divisor of the number of trees, stopping
    after the trees in use. If `None`, the size is set based on the number of
    datapoints, and on cpu all the trees are processed at once instead unless
    few are in use."""

    use_custom_kernels: Literal['auto', 'always', 'no'] = field(static=True)
    """Whether to use custom CUDA kernels for the heaviest parts of `step` on
    NVIDIA GPUs, which are typically 1.5 to 3 times as fast as the jax
    implementation. If ``'auto'``, use them where possible; if ``'always'``,
    raise an error where they are not supported; if ``'no'``, never use them.
    The samples are the same up to numerical error.

    The kernels require jax >= 0.12.1, and support up to 4 outcome components,
    up to 8 tree levels, `State.X` in uint8, `State.resid` in float32,
    `Forest.leaf_tree` in float16, `State.prec_scale` in float16 or float32,
    and no `leaf_quantization`. If the datapoints are sharded across devices,
    only some of the kernels are used. Do not use the kernels on a GPU shared
    between processes with NVIDIA's Multi-Process Service (MPS), because they
    could hang."""

    random_tree_scan: bool = field(static=True)
    """Whether the sequential accept/reject loop over trees in `step` visits
    the trees in a new random order at each step, instead of in storage
    order."""

    augment: bool = field(static=True)
    """Whether to account exactly, via data augmentation, for the decision
    rules forbidden by the ancestors of each node when updating
    `Sparsity.log_s`."""

    mesh: Mesh | None = field(static=True)
    """The mesh used to shard data and computation across multiple devices."""

    leaf_quantization: Int32[Array, ''] | None = None
    """If set, quantize the leaves to multiples of ``eps(resid dtype) * 2 **
    leaf_quantization`` in `State.resid_eff_scale` units, which makes the
    running updates of `State.resid` mostly exact, (almost) stopping their
    random-walk rounding drift, assuming ``|resid| < 2 ** (leaf_quantization +
    1)`` holds (in the same units) for most datapoints most of the time.
    Intended mostly for use with float16 residuals. Sensible settings are 0 and
    1, with 0 leaving some drift, 1 practically no drift, and no setting above
    1 justifying the reduced accuracy. With enough datapoints or trees the
    MCMC breaks down because the sampled leaf variation becomes smaller than
    the quantum, so this setting can not be used liberally."""

    @property
    def data_sharded(self) -> bool:
        """Whether the data axis is sharded across devices."""
        return self.mesh is not None and 'data' in self.mesh.axis_names


@serializable
class State(Module):
    """Represents the MCMC state of BART."""

    _chain_anchor: Float32[Array, '*chains'] = field(chains=CHAIN_AXIS)
    """Unused per-chain scalar, declared first as a runtime-typechecker anchor.
    Its single (union-free) ``*chains`` annotation binds the variadic chain
    axis before the ``... | ... k ...`` unions of `z`/`resid` (z over the
    binary-outcome ``kb`` axis) are checked; otherwise those can mis-bind
    ``*chains`` against the outcome axis for a multivariate-without-chains
    state (the layouts are rank-ambiguous). Unlike `Forest`, `State` has no
    genuine union-free chain field to reorder into this slot, so a dummy one is
    carried."""

    X: UInt[Array, 'p n'] = field(data=-1)
    """The predictors."""

    y: Float32[Array, ' n'] | Float32[Array, 'k n'] = field(data=-1)
    """The response, in data units. Binary components are stored as 0/1.
    Missing values are replaced by `Forest.offset`."""

    z: None | Float32[Array, '*chains n'] | Float32[Array, '*chains kb n'] = field(
        chains=CHAIN_AXIS, data=-1
    )
    """The latent outcomes for binary regression. `None` in continuous
    regression. In the mixed binary-continuous case, only the binary outcome
    components are stored."""

    binary_indices: None | Int32[Array, ' kb']
    """The indices of binary outcome components in the full list of outcome
    components. `None` when there are no binary components."""

    resid: Float[Array, '*chains n'] | Float[Array, '*chains k n'] = field(
        chains=CHAIN_AXIS, data=-1
    )
    """The residuals, ``resid_unit * resid = (y or z) - sum of trees``."""

    resid_unit: Float32[Array, ''] | Float32[Array, ' k']
    """The storage unit of `resid` (see `init`'s ``resid_dtype``), same scheme
    as `Forest.leaf_unit`. Set to the marginal prior standard deviation of the
    sum of trees, rounded to a power of two."""

    resid_eff_scale: Float32[Array, '*chains'] | Float32[Array, '*chains k'] = field(
        chains=CHAIN_AXIS
    )
    """The measured scale of the residuals (their precision-weighted root mean
    square in data units), rounded to a power of two. Sets the leaf
    quantization grid (see `StepConfig.leaf_quantization`). Initialized to
    `resid_unit`, then tracks the MCMC (while the storage unit of `resid` stays
    fixed at `resid_unit`). Not updated in purely binary regression, where the
    scale of the latent residuals should be stable."""

    resid_inexact_integral: Float32[Array, '*chains'] | Float32[Array, '*chains k'] = (
        field(chains=CHAIN_AXIS)
    )
    """Sum over the MCMC steps done of the mean square of the residuals (in
    `resid_unit` units) large enough that their running updates round, times
    the fraction of trees in use. Used by `sum_trees_eps` to estimate the
    accumulated rounding drift."""

    error_cov_inv: Wishart
    """The inverse error covariance (``error_cov_inv.value``, scalar for
    univariate) with its Wishart prior. Fixed at the identity with no prior in
    binary regression."""

    error_scale: Float32[Array, ' n'] | Float32[Array, 'k n'] | None = field(data=-1)
    """The per-datapoint error scales (the ``error_scale`` argument of `init`).
    The error precision on a datapoint is ``error_cov_inv.value /
    outer(error_scale, error_scale)``. For binary components the (fixed, unit)
    probit latent error is scaled instead, so the success probability is
    ``Phi(sum of trees / error_scale)``. `inv_sdev_scale` and `prec_scale` are
    derived from this and the missingness mask."""

    prec_scale: Float[Array, ' n'] | Float[Array, 'k k n'] | None = field(data=-1)
    """The scale on the error precision, ``prec_scale = outer(inv_sdev_scale,
    inv_sdev_scale)`` per datapoint (``inv_sdev_scale ** 2`` for scalar
    scales), so it's in units of ``inv_sdev_unit ** 2``. Stored, like
    `inv_sdev_scale`, in `init`'s ``prec_scale_dtype``."""

    inv_sdev_scale: Float[Array, ' n'] | Float[Array, 'k n'] | None = field(data=-1)
    """``inv_sdev_scale * inv_sdev_unit = 1 / error_scale``, zeroed at missing
    datapoints. Not `None` when ``missing`` is set even if fit without error
    scales."""

    inv_sdev_unit: Float32[Array, ''] | Float32[Array, ' k']
    """The storage unit of `inv_sdev_scale`, to avoid under/overflow with short
    dtypes; same scheme as `Forest.leaf_unit`. Set to the root mean square of
    ``1 / error_scale`` over non-missing datapoints, rounded to a power of two;
    1 if fit without error scales. Constant along the MCMC."""

    n_non_missing: Int32[Array, ''] | Int32[Array, ' k']
    """The number of non-missing datapoints."""

    sum_diag_prec_scale: Float32[Array, ''] | Float32[Array, ' k']
    """``sum(1 / error_scale ** 2)`` over non-missing datapoints; equal to
    `n_non_missing` if fit without error scales."""

    forest: Forest
    """The sum of trees model."""

    config: StepConfig
    """Metadata and configurations for the MCMC step."""

    @property
    def has_chains(self) -> bool:
        """Whether non-constant attributes in the state carry an explicit chain axis."""
        return self.forest.has_chains

    def num_chains(self) -> int | None:
        """Return the number of chains, or `None` if not multichain."""
        if not self.has_chains:
            return None
        c = chain_vmap_axes(self.forest).var_tree
        return self.forest.var_tree.shape[c]

    @jit
    def sum_trees_eps(self) -> Float32[Array, ''] | Float32[Array, ' k']:
        """Estimate the absolute accuracy limit of the sum of trees (in data units).

        The analogue of ``finfo(dtype).eps`` for the sum of trees. This combines three
        terms: floating point resolution, random walk accumulation of numerical error
        on running residuals, and if leaf quantization is active, breakdown of the
        mcmc due to the quantization being too coarse. The latter term is currently
        broken actually, sorry about that.
        """
        resolution, drift, snap = self._sum_trees_eps()
        return jnp.maximum(jnp.maximum(resolution, drift), snap)

    def _sum_trees_eps(
        self,
    ) -> tuple[
        Float32[Array, ''] | Float32[Array, ' k'],
        Float32[Array, ''] | Float32[Array, ' k'],
        Float32[Array, ''] | Float32[Array, ' k'],
    ]:
        """Return the resolution, drift, and snap terms of `sum_trees_eps` separately."""
        eps_leaf = jnp.finfo(self.forest.leaf_tree.dtype).eps
        eps_resid = jnp.finfo(self.resid.dtype).eps

        # the trees in use, on average over the chains and in total
        split_tree = self.forest.split_tree
        *chains, num_trees, _ = split_tree.shape
        used_trees = jnp.mean(num_used_trees(self.forest))
        num_used = used_trees * math.prod(chains)

        # the prior standard deviation of a leaf; `resid_unit` is the one of
        # the sum of trees (up to rounding)
        leaf_sdev = self.resid_unit * lax.rsqrt(jnp.maximum(used_trees, 1.0))

        # rounding of the stored leaves at their typical magnitude
        dtype_quantum = eps_leaf * leaf_sdev

        if self.config.leaf_quantization is None:
            resolution = dtype_quantum
            # float leaf storage rounds relative to the leaf magnitude, so
            # leaves near zero keep a fine grid and sampling is not pinned
            snap = jnp.zeros_like(dtype_quantum)
        else:
            # quantized leaves all sit on one grid closed under addition (the
            # scales are powers of two, so leaf storage rounds within the
            # grid even where its spacing is coarser), so the sum resolves
            # multiples of the quantum whatever the number of trees
            q = self.config.leaf_quantization
            scale_chain_axes = range(self.resid_eff_scale.ndim - self.resid_unit.ndim)
            eff_scale = jnp.mean(self.resid_eff_scale, axis=tuple(scale_chain_axes))
            managed_quantum = eps_resid * eff_scale * 2.0**q
            resolution = jnp.maximum(managed_quantum, dtype_quantum)

            # determine average error precision; the folded `inv_sdev_unit`
            # puts the stored `prec_scale` mean in data units
            prec = scaled_error_cov_inv(self)
            n_eff = jnp.maximum(self.n_non_missing, 1)
            if self.prec_scale is not None:
                prec *= self.prec_scale.sum(axis=-1, dtype=jnp.float32) / n_eff

            # convert precision to variance and average it over chains
            if self.resid_unit.ndim:
                error_var = jnp.diagonal(
                    inv_via_chol_with_gersh(prec), axis1=-2, axis2=-1
                )
            else:
                error_var = jnp.reciprocal(prec)
            var_chain_axes = range(error_var.ndim - self.resid_unit.ndim)
            error_var = jnp.mean(error_var, axis=tuple(var_chain_axes))

            # a quantized leaf moves only when its full conditional mean
            # crosses half a quantum; the mean responds to the leaf's average
            # residual through the posterior shrinkage factor s = t / (1 + t),
            # t = (leaf_sdev / error_sdev)^2 * n_leaf, so residual features
            # smaller than quantum / (2 s) cannot move the sampler. Typical
            # values are used for the error variance (chain mean, datapoint
            # mean of prec_scale) and n_leaf (datapoints over leaves per tree
            # in use; the trees not in use have no splits).
            num_splits = jnp.count_nonzero(split_tree)
            leaves_per_tree = 1.0 + num_splits / jnp.maximum(num_used, 1)
            n_leaf = n_eff / leaves_per_tree
            t = jnp.square(leaf_sdev) * n_leaf / error_var
            snap = managed_quantum / 2.0 * (1.0 + jnp.reciprocal(t))

        # random walk drift of the accumulated rounding errors: each of the
        # `used_trees` updates per step charges eps_resid * |resid| to the
        # residuals large enough to round, whose mean square, times
        # `used_trees / num_trees`, is integrated over the steps done in
        # `resid_inexact_integral`
        integral = self.resid_inexact_integral
        chain_axes = range(integral.ndim - self.resid_unit.ndim)
        integral = jnp.mean(integral, axis=tuple(chain_axes))
        drift = eps_resid * self.resid_unit * jnp.sqrt(num_trees * integral)

        return resolution, drift, snap


def check_diagonal(rate: Float32[Array, 'k k']) -> Float32[Array, 'k k']:
    """Raise if the Wishart `rate` is not diagonal."""
    diag = jnp.diag(jnp.diag(rate))
    return error_if(rate, jnp.any(rate != diag), 'error_cov_inv.rate must be diagonal')


def check_binary_unit_precision(
    value: Float32[Array, 'k k'], binary_mask: Sequence[bool]
) -> Float32[Array, 'k k']:
    """Raise if the binary diagonal entries of `value` are not fixed at 1."""
    binary = jnp.array(binary_mask)
    off_unit = jnp.any(binary & (jnp.diag(value) != 1.0))
    return error_if(
        value,
        off_unit,
        'binary error precision must be 1 (the default for a zero rate)',
    )


def init_shape_shifting_parameters(
    *,
    y: Float32[Array, ' n'] | Float32[Array, 'k n'],
    outcome_type: OutcomeType | list[OutcomeType],
    offset: Float32[Array, ''] | Float32[Array, ' k'],
    error_scale: Float32[ArrayLike, ' n'] | Float32[ArrayLike, 'k n'] | None,
    error_cov_inv: Wishart | None,
    sum_trees_prior_cov_inv: Wishart,
    missing: Bool[ArrayLike, ' n'] | Bool[ArrayLike, 'k n'] | None,
) -> tuple[bool, tuple[int, ...], Wishart, None | Int32[Array, ' kb']]:
    """
    Check and initialize parameters that change array type/shape based on outcome kind.

    Parameters
    ----------
    y
        The response variable (used only for shape checks).
    outcome_type
        Whether the regression is continuous or binary. Can be a list of
        `OutcomeType` for per-component specification in the multivariate case.
    offset
        The offset to add to the predictions.
    error_scale
        Per-datapoint error scales, ``(n,)`` or ``(k, n)`` (used only for
        shape checks).
    error_cov_inv
        The Wishart prior on the error precision and its initial value, or
        `None` for binary regression. The mixed and partial-missing diagonal
        modes require a `DiagWishart`; in the mixed case the binary components
        must have an initial precision of 1.
    sum_trees_prior_cov_inv
        The Wishart prior on the precision of the sum of trees and its initial
        value (used only for shape and type checks).
    missing
        The per-datapoint missingness mask, used to detect partial missingness
        (2-D mask) so that diagonal-mode initialization is selected.

    Returns
    -------
    is_binary
        Whether all outcomes are binary.
    kshape
        The outcome shape, empty for univariate, (k,) for multivariate.
    error_cov_inv
        The Wishart prior with its initial value resolved for the outcome kind.
    binary_indices
        The indices of binary outcome components, or `None` if there are none.
    """
    kshape = offset.shape

    # determine per-component outcome kinds
    if isinstance(outcome_type, list):
        assert kshape, 'per-component outcome_type requires multivariate y'
        (k,) = kshape
        assert len(outcome_type) == k
        binary_mask = [t is OutcomeType.binary for t in outcome_type]
        is_binary = all(binary_mask)
        is_mixed = any(binary_mask) and not is_binary
    else:
        is_binary = outcome_type is OutcomeType.binary
        is_mixed = False

    if is_mixed:
        binary_indices = jnp.array([i for i, b in enumerate(binary_mask) if b])
    else:
        binary_indices = None

    partial_missing = missing is not None and missing.ndim == 2 and kshape

    assert (
        error_scale is None
        or error_scale.shape == y.shape  # (k, n)
        or error_scale.shape == y.shape[-1:]  # (n,)
    )

    # All-binary: no prior, the precision is fixed at the identity.
    if is_binary:
        assert error_cov_inv is None, 'no error covariance prior in binary regression'
        value = jnp.eye(kshape[0]) if kshape else jnp.array(1.0)
        error_cov_inv = Wishart(nu=None, rate=None, value=value)

    # Mixed binary-continuous, or continuous-mv with 2-D missingness: diagonal
    # error covariance, updated component-wise. The caller must supply a
    # `DiagWishart`; in the mixed case the binary components must have unit
    # initial precision (see `DiagWishart`).
    elif is_mixed or partial_missing:
        assert isinstance(error_cov_inv, DiagWishart), (
            'mixed binary-continuous or partial-missing regression requires a '
            'DiagWishart error_cov_inv prior'
        )
        assert error_cov_inv.rate is not None
        assert error_cov_inv.rate.shape == 2 * kshape
        assert error_cov_inv.value.shape == 2 * kshape
        rate = check_diagonal(error_cov_inv.rate)
        value = check_diagonal(error_cov_inv.value)
        if is_mixed:
            value = check_binary_unit_precision(value, binary_mask)
        error_cov_inv = replace(error_cov_inv, rate=rate, value=value)

    # All-continuous: a dense `Wishart`.
    else:
        assert error_cov_inv is not None
        assert type(error_cov_inv) is Wishart, (
            'continuous regression requires a dense Wishart error_cov_inv prior'
        )
        rate = error_cov_inv.rate
        if rate is None:
            warn(
                '`error_cov_inv` has no prior, so the error precision is held '
                'fixed at its initial value'
            )
        else:
            assert rate.shape == 2 * kshape
        assert error_cov_inv.value.shape == 2 * kshape

    assert y.shape[:-1] == kshape

    assert type(sum_trees_prior_cov_inv) is Wishart, (
        'sum_trees_prior_cov_inv must be a dense Wishart'
    )
    assert sum_trees_prior_cov_inv.value.shape == 2 * kshape
    if sum_trees_prior_cov_inv.rate is not None:
        assert sum_trees_prior_cov_inv.rate.shape == 2 * kshape

    return is_binary, kshape, error_cov_inv, binary_indices


def check_splitless_vars(
    filter_splitless_vars: int,
    max_split: UInt[Array, ' p'],
    offset: Float32[Array, ''] | Float32[Array, ' k'],
) -> Float32[Array, ''] | Float32[Array, ' k']:
    """Check there aren't too many deactivated predictors."""
    msg = (
        f'there are more than {filter_splitless_vars=} predictors with no splits, '
        'please increase `filter_splitless_vars` or investigate the missing splits'
    )
    return error_if(offset, jnp.sum(max_split == 0) > filter_splitless_vars, msg)


def parse_outcome_type(
    outcome_type: 'OutcomeType | str | Sequence[OutcomeType | str]',
) -> 'OutcomeType | list[OutcomeType]':
    """Normalize outcome_type to enum (or list of enums)."""
    if isinstance(outcome_type, Sequence) and not isinstance(outcome_type, str):
        return [OutcomeType(t) for t in outcome_type]
    else:
        return OutcomeType(outcome_type)


def parse_p_nonterminal(
    p_nonterminal: Float32[ArrayLike, ' d'],
) -> Float32[Array, ' d+1']:
    """Check it's in (0, 1) and pad with a 0 at the end."""
    p_nonterminal = jnp.asarray(p_nonterminal)
    ok = (p_nonterminal > 0) & (p_nonterminal < 1)
    p_nonterminal = error_if(p_nonterminal, ~ok, 'p_nonterminal must be in (0, 1)')
    return jnp.pad(p_nonterminal, (0, 1))


def parse_used_trees(
    used_trees: int | Integer[ArrayLike, ''] | None, num_trees: int
) -> Int32[Array, ''] | None:
    """Check `used_trees` is in [0, num_trees]."""
    if used_trees is None:
        return None
    else:
        used_trees = jnp.asarray(used_trees, jnp.int32)
        bad = (used_trees < 0) | (used_trees > num_trees)
        return error_if(used_trees, bad, f'used_trees must be in [0, {num_trees}]')


def parse_parallel_block_size(
    parallel_block_size: int | None, num_trees: int
) -> int | None:
    """Check `parallel_block_size` is a positive divisor of `num_trees`."""
    if parallel_block_size is not None and (
        parallel_block_size < 1 or num_trees % parallel_block_size
    ):
        msg = f'{parallel_block_size=} is not a positive divisor of {num_trees=}'
        raise ValueError(msg)
    else:
        return parallel_block_size


def parse_sequential_block_size(sequential_block_size: int | None) -> int | None:
    """Check `sequential_block_size` is positive."""
    if sequential_block_size is not None and sequential_block_size < 1:
        msg = f'{sequential_block_size=} is not positive'
        raise ValueError(msg)
    else:
        return sequential_block_size


def parse_use_custom_kernels(
    use_custom_kernels: Literal['auto', 'always', 'no'],
) -> Literal['auto', 'always', 'no']:
    """Check `use_custom_kernels` is one of the options."""
    if use_custom_kernels in ('auto', 'always', 'no'):
        return use_custom_kernels
    else:
        msg = f"{use_custom_kernels=} is not 'auto', 'always', or 'no'"
        raise ValueError(msg)


def check_equal_blocks(num_trees: int) -> None:
    """Raise if `num_trees` is not a multiple of `PARALLEL_MIN_BLOCKS`, see `init`."""
    if num_trees % PARALLEL_MIN_BLOCKS:
        lower = num_trees - num_trees % PARALLEL_MIN_BLOCKS
        upper = lower + PARALLEL_MIN_BLOCKS
        nearest = f'{lower} or {upper}' if lower else f'{upper}'
        msg = (
            f'{num_trees=} is not a multiple of {PARALLEL_MIN_BLOCKS}, as required '
            f'if `used_trees` is set; use {nearest}, or set `check_num_trees=False`'
        )
        raise ValueError(msg)


@forbid_x64
def make_p_nonterminal(
    d: int, alpha: FloatLike = 0.95, beta: FloatLike = 2.0
) -> Float32[Array, ' {d}']:
    """Prepare the `p_nonterminal` argument to `init`.

    It is calculated according to the formula:

        P_nt(depth) = alpha / (1 + depth)^beta,     with depth 0-based

    Parameters
    ----------
    d
        The maximum depth of the trees (d=0 means tree with only root node)
    alpha
        The a priori probability of the root node having children, conditional
        on it being possible
    beta
        The exponent of the power decay of the probability of having children
        with depth.

    Returns
    -------
    An array of probabilities, one per tree level but the last.
    """
    assert d >= 0
    depth = jnp.arange(d)
    return alpha / (1 + depth).astype(float) ** beta


@forbid_x64
@float32_matmuls
def init(
    *,
    X: UInt[ArrayLike, 'p n'],
    y: Float32[ArrayLike, ' n'] | Float32[ArrayLike, ' k n'],
    outcome_type: OutcomeType | str | Sequence[OutcomeType | str] = 'continuous',
    offset: FloatLike | Float[ArrayLike, ' k'],
    max_split: UInt[ArrayLike, ' p'],
    num_trees: int,
    used_trees: int | Integer[ArrayLike, ''] | None = None,
    check_num_trees: bool = True,
    p_nonterminal: Float32[ArrayLike, ' d'],
    sum_trees_prior_cov_inv: Wishart,
    leaf_dtype: DTypeLike = jnp.float32,
    prec_scale_dtype: DTypeLike = jnp.float32,
    resid_dtype: DTypeLike = jnp.float32,
    leaf_quantization: int | Integer[ArrayLike, ''] | None = None,
    error_cov_inv: Wishart | None = None,
    error_scale: Float32[ArrayLike, ' n'] | Float32[ArrayLike, 'k n'] | None = None,
    missing: Bool[ArrayLike, ' n'] | Bool[ArrayLike, 'k n'] | None = None,
    min_points_per_decision_node: int | Integer[ArrayLike, ''] | None = None,
    min_points_per_leaf: int | Integer[ArrayLike, ''] | None = None,
    resid_reduction_config: ReductionConfig = AutoBatchedReduction(),
    count_reduction_config: ReductionConfig = AutoOneHotOrPopcountReduction(),
    prec_reduction_config: ReductionConfig = AutoOneHotReduction(),
    prec_count_num_trees: int | None | Literal['auto'] = 'auto',
    one_bin_prec_reduction: bool | Literal['auto'] = 'auto',
    sequential_unroll: int | bool = 2,
    sequential_block_size: int | None = None,
    parallel_block_size: int | None = None,
    use_custom_kernels: Literal['auto', 'always', 'no'] = 'auto',
    random_tree_scan: bool = False,
    save_ratios: bool = False,
    filter_splitless_vars: int = 0,
    log_s: Float32[ArrayLike, ' p'] | None = None,
    theta: FloatLike | None = None,
    a: FloatLike | None = None,
    b: FloatLike | None = None,
    rho: FloatLike | None = None,
    sparse_on_at: int | Integer[ArrayLike, ''] | None = None,
    augment: bool = True,
    num_chains: int | None = None,
    mesh: Mesh | dict[str, int] | None = None,
) -> State:
    """
    Make a BART posterior sampling MCMC initial state.

    Parameters
    ----------
    X
        The predictors. Note this is trasposed compared to the usual convention.
    y
        The response. If two-dimensional, the outcome is multivariate with the
        first axis indicating the component. For binary data, non-zero means 1,
        zero means 0.
    outcome_type
        Whether the regression is continuous or binary (probit). Can also be a
        sequence of `OutcomeType` values, one per outcome component, for mixed
        binary-continuous multivariate regression.
    offset
        Constant shift added to the sum of trees. 0 if not specified.
    max_split
        The maximum split index for each variable. All split ranges start at 1.
        The variables with 0 are ignored, as if they did not exist, see
        `filter_splitless_vars`.
    num_trees
        The maximum number of trees.
    used_trees
        The initial number of trees. If not specified, the number of trees is
        fixed at `num_trees`. For best performance, leave this unset when the
        number of trees is fixed.
    check_num_trees
        Whether to raise an error if `used_trees` is specified and `num_trees`
        is not a multiple of 8, such that the trees divide into equal blocks.
    p_nonterminal
        The probability of a nonterminal node at each depth. The maximum depth
        of the trees is the length of this array. Use `make_p_nonterminal` to
        set it with the conventional formula.
    sum_trees_prior_cov_inv
        The Wishart prior on the precision of the sum of trees (a scalar
        inverse variance for univariate) and its initial value; the precision
        of a leaf is the number of trees in use times that, see
        `Forest.sum_trees_prior_cov_inv`. Set `Wishart.nu` and `Wishart.rate`
        to `None` to hold the precision fixed. Must be a dense `Wishart`, not
        a `DiagWishart`.
    leaf_dtype
    prec_scale_dtype
    resid_dtype
        Storage dtypes for, respectively: leaves (`Forest.leaf_tree`), derived
        error scales (`State.prec_scale` and `State.inv_sdev_scale`; the raw
        `State.error_scale` stays float32), and running residuals
        (`State.resid`). These quantities are stored in scaled units so that
        narrow dtypes do not under/overflow (see `Forest.leaf_unit`), though
        float16 error scales may still overflow if their dynamic range is high
        enough. Leaf full conditionals are always computed and sampled in
        float32. Narrow residual dtypes may easily break the MCMC,
        `resid_dtype` is an experimental setting.
    leaf_quantization
        Quantize the leaves to (almost) stop the numerical drift of the running
        residuals, see `StepConfig.leaf_quantization`.
    error_cov_inv
        The prior and initial value of the error term precision matrix (see
        `Wishart`). Leave it unspecified for binary regression. Mixed
        binary-continuous and per-outcome-component missingness require a
        `DiagWishart`.
    error_scale
        Per-datapoint error scales (called ``w`` in the R package BART3); see
        `State.error_scale`. An unspecified `error_scale` is equivalent to
        ``error_scale = 1`` for all datapoints.
    missing
        Boolean mask indicating which datapoints are missing. `True` marks
        entries to be ignored by the MCMC. The masked values of `y` may be
        anything, even non-finite. If `missing` is 2-D, `error_cov_inv` must
        be a `DiagWishart`.
    min_points_per_decision_node
    min_points_per_leaf
        The minimum number of datapoints in a decision node and in a leaf,
        respectively; 0 if not specified. The leaf constraint is not taken into
        account in the proposal distribution because that would be expensive.
        The two are independent and not checked for coherence; it makes sense
        to set ``min_points_per_decision_node >= 2 * min_points_per_leaf``.
    resid_reduction_config
    count_reduction_config
    prec_reduction_config
        How to sum the residuals, count the datapoints, and sum the likelihood
        precisions in each leaf, respectively. See `ReductionConfig` and its
        subclasses.
    prec_count_num_trees
        The number of trees to process at a time on cpu when computing the
        likelihood precision or counting datapoints, except for counts with the
        default popcount reduction, which needs no batching. If `None`, do all
        trees at once, which may use too much memory. If 'auto' (default), it's
        chosen automatically.
    one_bin_prec_reduction
        Whether to turn on the optimization of summing the likelihood
        precisions in only one child of a grown node and deriving the other by
        subtracting it from the parent. The default ``'auto'`` will try to turn
        it on and raise/warn if not possible.
    sequential_unroll
        See `StepConfig.sequential_unroll`. Unrolling may speed up the MCMC at
        the cost of longer compilation; 1 means no unrolling.
    sequential_block_size
        Computational performance parameter. Larger `sequential_block_size` may
        speed up the MCMC on GPU at the cost of longer compilation. See
        `StepConfig.sequential_block_size`.
    parallel_block_size
        Computational performance parameter, a divisor of `num_trees`. See
        `StepConfig.parallel_block_size`.
    use_custom_kernels
        Use custom CUDA kernels for speed. They are enabled automatically when
        available by default (``'auto'``), turn them off (``'no'``) if using
        NVIDIA's Multi-Process Service (MPS). See
        `StepConfig.use_custom_kernels`.
    random_tree_scan
        If `True`, run the Gibbs scan over trees in random order (different on
        each MCMC iteration) instead of in fixed order.
    save_ratios
        Whether to save the Metropolis-Hastings ratios.
    filter_splitless_vars
        The maximum number of variables without splits that can be ignored. If
        there are more, `init` raises an exception.
    log_s
    theta
    a
    b
    rho
        Sparsity (variable selection) parameters, see `Sparsity.log_s` and
        `Sparsity.theta`. If `rho`, `a`, `b` are set, an unspecified `theta` is
        initialized to `rho`; if `theta` is set, an unspecified `log_s` is
        initialized to uniform.
    sparse_on_at
        After how many MCMC steps to turn on variable selection.
    augment
        See `StepConfig.augment`. If disabled, forbidden decision rules are
        ignored when counting variable usage, which may be faster but is
        an approximation.
    num_chains
        The number of independent MCMC chains. Single chain with scalar values
        if not specified.
    mesh
        A jax mesh used to shard data and computation across multiple devices.
        If it has a 'chains' axis, that axis is used to shard the chains. If it
        has a 'data' axis, that axis is used to shard the datapoints.

        As a shorthand, if a dictionary mapping axis names to axis size is
        passed, the corresponding mesh is created, e.g., ``dict(chains=4,
        data=2)`` will let jax pick 8 devices to split chains (which must be a
        multiple of 4) across 4 pairs of devices, where in each pair the data
        is split in two.

        Note: if a mesh is passed, the arrays are always sharded according to
        it. In particular even if the mesh has no 'chains' or 'data' axis, the
        arrays will be replicated on all devices in the mesh.

    Returns
    -------
    An initialized BART MCMC state.

    Raises
    ------
    ValueError
        If arguments unused in binary regression are set, if `num_trees` fails
        the check enabled by `check_num_trees`, or if a block size is invalid.

    Notes
    -----
    In decision nodes, the values in ``X[i, :]`` are compared to a cutpoint out
    of the range ``[1, 2, ..., max_split[i]]``. A point belongs to the left
    child iff ``X[i, j] < cutpoint``. Thus it makes sense for ``X[i, :]`` to be
    integers in the range ``[0, 1, ..., max_split[i]]``.

    In general the arrays passed to this function as arguments may be donated,
    invalidating them. Create copies before passing them to `init` if this
    happens and you need them again.
    """
    # convert to array all array-like arguments that are used in other
    # configurations but don't need further processing themselves
    X = jnp.asarray(X)
    y = jnp.asarray(y)
    assert y.dtype == jnp.float32
    offset = jnp.asarray(offset)
    max_split = jnp.asarray(max_split)
    error_scale = asarray_or_none(error_scale)
    missing = asarray_or_none(missing)
    assert missing is None or missing.ndim <= y.ndim

    # normalize outcome_type to enum (or list of enums)
    outcome_type = parse_outcome_type(outcome_type)

    # check p_nonterminal and pad it with a 0 at the end (still not final shape)
    p_nonterminal = parse_p_nonterminal(p_nonterminal)

    used_trees = parse_used_trees(used_trees, num_trees)

    # process arguments that change depending on outcome type
    is_binary, kshape, error_cov_inv, binary_indices = init_shape_shifting_parameters(
        y=y,
        outcome_type=outcome_type,
        offset=offset,
        error_scale=error_scale,
        error_cov_inv=error_cov_inv,
        sum_trees_prior_cov_inv=sum_trees_prior_cov_inv,
        missing=missing,
    )

    storage = determine_storage_params(
        leaf_dtype=leaf_dtype,
        prec_scale_dtype=prec_scale_dtype,
        resid_dtype=resid_dtype,
        sum_trees_prior_cov_inv=sum_trees_prior_cov_inv.value,
        kshape=kshape,
        num_trees=num_trees,
    )

    # extract array sizes from arguments
    (num_levels,) = p_nonterminal.shape
    p, n = X.shape

    if check_num_trees and used_trees is not None:
        check_equal_blocks(num_trees)

    # check and initialize sparsity parameters
    if not all_none_or_not_none(rho, a, b):
        msg = 'rho, a, b are not either all `None` or all set'
        raise ValueError(msg)
    if theta is None and rho is not None:
        theta = rho
    if log_s is None and theta is not None:
        log_s = jnp.zeros(max_split.size)
    if not all_none_or_not_none(theta, sparse_on_at):
        msg = 'sparsity params (either theta or rho,a,b) and sparse_on_at must be either all None or all set'
        raise ValueError(msg)

    # determine settings for reductions
    mesh = parse_mesh(num_chains, mesh)
    red_cfg = parse_reduction_configs(
        resid_reduction_config=resid_reduction_config,
        count_reduction_config=count_reduction_config,
        prec_reduction_config=prec_reduction_config,
        prec_count_num_trees=prec_count_num_trees,
        y=y,
        num_trees=num_trees,
        num_chains=num_chains,
        mesh=mesh,
    )

    # check there aren't too many deactivated predictors
    offset = check_splitless_vars(filter_splitless_vars, max_split, offset)

    heap_size = 2**num_levels
    max_num_leaves = heap_size // 2

    # Assemble the state, shard it, then fill in the post-shard fields. This
    # whole region runs with type-checking disabled because the state carries
    # deliberately wrong-typed intermediates parked in its fields for sharding:
    # `_LazyArray` leaves (each chain-bearing leaf is built at its core no-chain
    # shape, then `add_chains` wraps it to broadcast in the chain axis) and the
    # user `missing` mask in the `inv_sdev_scale` slot. The context ends once
    # every field has been replaced by its final, correctly-typed array.
    with jaxtyping_disabled():
        state = State(
            _chain_anchor=lazy(jnp.zeros, ()),  # typechecker chain anchor
            X=X,
            y=y,
            z=(
                lazy(jnp.full, y.shape, offset[..., None])
                if is_binary
                else lazy(
                    jnp.full, (binary_indices.size, n), offset[binary_indices, None]
                )
                if binary_indices is not None
                else None
            ),
            binary_indices=binary_indices,
            resid=(
                lazy(jnp.zeros, y.shape, storage.resid_dtype)
                if is_binary
                # resid is created later after y and offset are sharded
                else cast(Array, None)
            ),
            resid_unit=storage.resid_unit,
            resid_eff_scale=lazy(jnp.full, kshape, storage.resid_unit),
            resid_inexact_integral=lazy(jnp.zeros, kshape),
            # only `value` carries the chain axis, so it becomes the lazy leaf;
            # the prior params `nu`/`rate` are shared across chains
            error_cov_inv=replace(
                error_cov_inv, value=_lazy_from_array(error_cov_inv.value)
            ),
            # `error_scale` goes straight to its field; `missing` is parked in
            # the `inv_sdev_scale` slot so it gets sharded with everything
            # else. `compute_scale_related_attrs` derives `prec_scale` and
            # `inv_sdev_scale` post-shard.
            error_scale=error_scale,
            prec_scale=None,
            inv_sdev_scale=missing,
            # invalid placeholders; the true values are set post-shard by
            # `compute_scale_related_attrs`
            inv_sdev_unit=cast(Array, None),
            n_non_missing=cast(Array, None),
            sum_diag_prec_scale=cast(Array, None),
            forest=Forest(
                leaf_tree=lazy(
                    jnp.zeros, (num_trees, *kshape, max_num_leaves), storage.leaf_dtype
                ),
                leaf_unit=storage.leaf_unit,
                offset=offset,
                var_tree=lazy(
                    jnp.zeros,
                    (num_trees, max_num_leaves),
                    minimal_unsigned_dtype(p - 1),
                ),
                split_tree=lazy(
                    jnp.zeros, (num_trees, max_num_leaves), max_split.dtype
                ),
                affluence_tree=lazy(
                    initial_affluence_tree,
                    (num_trees, max_num_leaves),
                    n,
                    min_points_per_decision_node,
                    max_split,
                ),
                blocked_vars=get_blocked_vars(filter_splitless_vars, max_split),
                max_split=max_split,
                used_trees=_lazy_from_array(used_trees),
                grow_prop_count=lazy(jnp.zeros, (), int),
                grow_acc_count=lazy(jnp.zeros, (), int),
                prune_prop_count=lazy(jnp.zeros, (), int),
                prune_acc_count=lazy(jnp.zeros, (), int),
                p_nonterminal=p_nonterminal[tree_depths(heap_size)],
                p_propose_grow=p_nonterminal[tree_depths(max_num_leaves)],
                leaf_indices=lazy(
                    jnp.zeros,
                    (num_trees, n),
                    minimal_unsigned_dtype(max_num_leaves - 1),
                ),
                # no pending prune: `step` starts by applying the pending
                # prunes to `leaf_indices`, which shall be a no-op on init
                to_prune=lazy(jnp.zeros, (num_trees,), bool),
                move_node=lazy(jnp.zeros, (num_trees,), jnp.int32),
                tree_life=lazy(jnp.zeros, (num_trees,), jnp.int32),
                # the counts serve the minimum-points constraints and stand in
                # for the precisions when there are no per-datapoint scales
                # (`prec_scale` is set iff `error_scale` or `missing` is given)
                count_tree=(
                    lazy(initial_count_tree, (num_trees, max_num_leaves), n)
                    if min_points_per_decision_node is not None
                    or min_points_per_leaf is not None
                    or (error_scale is None and missing is None)
                    else None
                ),
                # prec_tree is created later, it needs the sharded prec_scale
                prec_tree=None,
                min_points_per_decision_node=asarray_or_none(
                    min_points_per_decision_node
                ),
                min_points_per_leaf=asarray_or_none(min_points_per_leaf),
                log_trans_prior=lazy(jnp.zeros, (num_trees,)) if save_ratios else None,
                log_likelihood=lazy(jnp.zeros, (num_trees,)) if save_ratios else None,
                # only `value` carries the chain axis, see `error_cov_inv`
                sum_trees_prior_cov_inv=replace(
                    sum_trees_prior_cov_inv,
                    value=_lazy_from_array(sum_trees_prior_cov_inv.value),
                ),
                sparsity=Sparsity(
                    log_s=_lazy_from_array(asarray_or_none(log_s)),
                    theta=_lazy_from_array(asarray_or_none(theta)),
                    rho=asarray_or_none(rho),
                    a=asarray_or_none(a),
                    b=asarray_or_none(b),
                    log_theta_range=None if rho is None else jnp.float32(40.0),
                ),
            ),
            config=StepConfig(
                steps_done=jnp.int32(0),
                sparse_on_at=asarray_or_none(sparse_on_at),
                sequential_unroll=sequential_unroll,
                sequential_block_size=parse_sequential_block_size(
                    sequential_block_size
                ),
                parallel_block_size=parse_parallel_block_size(
                    parallel_block_size, num_trees
                ),
                use_custom_kernels=parse_use_custom_kernels(use_custom_kernels),
                random_tree_scan=random_tree_scan,
                augment=augment,
                mesh=mesh,
                leaf_quantization=asarray_or_none(leaf_quantization),
                # invalid placeholder; the true value is set post-shard, it
                # depends on `compute_scale_related_attrs`
                one_bin_prec_reduction=cast(bool, None),
                **red_cfg,
            ),
        )

        # add the chain axis to every chain-marked leaf at the position
        # declared by its field metadata
        state = add_chains(state, num_chains)

        # delete big input arrays such that they can be deleted as soon as they
        # are sharded, only those arrays that contain an (n,) sized axis
        del X, error_scale, missing, y

        # move all arrays to the appropriate device and instantiate lazy arrays
        state = shard_state(state)

        # replace y at masked positions post-shard (the mask is parked in
        # `inv_sdev_scale`), before `resid` is derived from y
        if state.inv_sdev_scale is not None:
            state = replace(
                state, y=sanitize_y(state.y, state.inv_sdev_scale, state.forest.offset)
            )

        # derive the scale arrays and their constant summaries after sharding
        # to do the calculation on the right devices. `state.error_scale`
        # already holds the sharded user-supplied scale and
        # `state.inv_sdev_scale` holds the parked `missing` mask.
        # `compute_scale_related_attrs` does not donate `error_scale`, so it
        # stays in place; the derived scales fold in the mask, the raw scale
        # does not.
        attrs = compute_scale_related_attrs(
            state.error_scale, state.inv_sdev_scale, storage.prec_scale_dtype, n
        )
        state = replace(
            state,
            prec_scale=attrs.prec_scale,
            inv_sdev_scale=attrs.inv_sdev_scale,
            inv_sdev_unit=attrs.inv_sdev_unit,
            n_non_missing=attrs.n_non_missing,
            sum_diag_prec_scale=attrs.sum_diag_prec_scale,
            config=replace(
                state.config,
                one_bin_prec_reduction=resolve_one_bin_prec_reduction(
                    one_bin_prec_reduction,
                    has_counts=min_points_per_decision_node is not None
                    or min_points_per_leaf is not None,
                    has_error_scale=state.error_scale is not None,
                    error_scale_min_max_ratio=attrs.error_scale_min_max_ratio,
                    n=n,
                ),
            ),
        )

        # calculate initial resid in the continuous outcome case, such that y
        # and offset are already sharded if needed
        if state.resid is None:
            state = set_initial_resid(state, num_chains, storage.resid_dtype)
            # charge the one-time rounding of the initial residuals into storage
            # when it uses a dtype narrower than y (else the cast is exact)
            if jnp.finfo(storage.resid_dtype).nmant < jnp.finfo(state.y.dtype).nmant:
                state = replace(
                    state,
                    resid_inexact_integral=initial_resid_inexact_integral(
                        state.resid, state.n_non_missing, num_trees
                    ),
                )

        # calculate the initial prec_tree from the sharded prec_scale
        if state.prec_scale is not None:
            state = set_initial_prec_tree(state, num_chains, num_trees, max_num_leaves)

    # all the wrong-typed intermediates have now been replaced by their final
    # values, so type-checking can resume; make all types strong to avoid
    # unwanted recompilations
    return remove_weak_types(state)


def parse_float_dtype(dtype: DTypeLike) -> jnp.dtype:
    """Normalize a storage dtype and check it is floating point."""
    dtype = jnp.dtype(dtype)
    assert jnp.issubdtype(dtype, jnp.floating)
    return dtype


def compute_sum_sdev(
    sum_trees_prior_cov_inv: Float32[Array, ''] | Float32[Array, 'k k'],
    kshape: tuple[int, ...],
) -> Float32[Array, ''] | Float32[Array, ' k']:
    """Compute the marginal prior standard deviation of the sum of trees.

    A degenerate prior precision (e.g., infinite, from `bartz.Bart` with
    constant ``y``) yields a zero or non-finite scale; fall back to 1 to avoid
    nan leaves (an infinite precision pins the leaves to zero anyway).
    """
    if kshape:
        cov = inv_via_chol_with_gersh(sum_trees_prior_cov_inv)
        sdev = jnp.sqrt(jnp.diagonal(cov))
    else:
        sdev = jnp.sqrt(jnp.reciprocal(sum_trees_prior_cov_inv))
    return jnp.where(jnp.isfinite(sdev) & (sdev > 0), sdev, 1.0)


def round_to_pow2(x: Float32[Array, '*shape']) -> Float32[Array, '*shape']:
    """Round to the nearest power of two."""
    # note: don't use exp2, not exact. `2 ** x` checked exact on cpu & cuda.
    return 2 ** jnp.round(jnp.log2(x))


def scaled_error_cov_inv(
    state: State,
) -> Float32[Array, '*chains'] | Float32[Array, '*chains k k']:
    """Return the error precision with ``inv_sdev_unit ** 2`` folded in.

    `State.prec_scale` and everything summed from it (`Forest.prec_tree`, the
    per-leaf precision-scaled residual sums) are stored in units of
    ``State.inv_sdev_unit ** 2``, so their products with this scaled precision
    are in data units. Returns ``error_cov_inv.value`` as-is when there are no
    per-datapoint error scales.
    """
    value = state.error_cov_inv.value
    unit = state.inv_sdev_unit
    if state.prec_scale is None:
        return value
    elif unit.ndim:
        return value * (unit[:, None] * unit[None, :])
    else:
        return value * jnp.square(unit)


@dataclass(frozen=True)
class StorageParams:
    """Storage dtypes and units for the leaves and residuals."""

    leaf_dtype: jnp.dtype
    prec_scale_dtype: jnp.dtype
    resid_dtype: jnp.dtype
    leaf_unit: Float32[Array, ''] | Float32[Array, ' k']
    resid_unit: Float32[Array, ''] | Float32[Array, ' k']


def determine_storage_params(
    *,
    leaf_dtype: DTypeLike,
    prec_scale_dtype: DTypeLike,
    resid_dtype: DTypeLike,
    sum_trees_prior_cov_inv: Float32[Array, ''] | Float32[Array, 'k k'],
    kshape: tuple[int, ...],
    num_trees: int,
) -> StorageParams:
    """Normalize the storage dtypes and compute the leaf and residual units."""
    sum_sdev = compute_sum_sdev(sum_trees_prior_cov_inv, kshape)
    return StorageParams(
        leaf_dtype=parse_float_dtype(leaf_dtype),
        prec_scale_dtype=parse_float_dtype(prec_scale_dtype),
        resid_dtype=parse_float_dtype(resid_dtype),
        # the leaves are the smallest with all the trees in use
        leaf_unit=round_to_pow2(sum_sdev / max(num_trees, 1) ** 0.5),
        resid_unit=round_to_pow2(sum_sdev),
    )


def set_initial_resid(
    state: 'State', num_chains: int | None, resid_dtype: jnp.dtype
) -> 'State':
    """Build the continuous-outcome `resid` and shard it.

    Called post-shard so the captured ``state.y``, ``state.forest.offset`` and
    ``state.binary_indices`` are already on the target devices. Sharding axes are
    read via `chain_vmap_axes` / `data_vmap_axes` on a shape preview where the
    new `resid` leaf has the chain-extended ``ndim`` (inflated by a placeholder
    when `num_chains` is not `None`).
    """
    inner = _LazyArray(
        initial_resid,
        state.y.shape,
        state.y,
        state.forest.offset,
        state.binary_indices,
        state.resid_unit,
        resid_dtype,
    )
    preview_resid = add_dummy_axis(inner) if num_chains is not None else inner
    preview = replace(state, resid=preview_resid)
    chain_axis = chain_vmap_axes(preview).resid
    data_axis = data_vmap_axes(preview).resid
    resid = _wrap_chain(inner, chain_axis, num_chains)
    resid = shard_leaf(resid, chain_axis, data_axis, state.config.mesh)
    return replace(state, resid=resid)


@jit
def initial_resid_inexact_integral(
    resid: Float[Array, '*chains n'] | Float[Array, '*chains k n'],
    n_non_missing: Int32[Array, ''] | Int32[Array, ' k'],
    num_trees: int,
) -> Float32[Array, '*chains'] | Float32[Array, '*chains k']:
    """Seed value for `State.resid_inexact_integral` from the initial rounding.

    Casting the initial residuals to a storage dtype narrower than `y` rounds
    them once, and the running updates never fix this offset (they either round
    again, which the per-step accounting covers, or preserve it exactly), so it
    is charged upfront as one tree-update's worth of rounding.
    """
    # masked residuals are set to 0 at this stage, so they drop out of the sum
    ms = jnp.einsum('...n,...n->...', resid, resid, preferred_element_type=jnp.float32)
    ms /= jnp.maximum(n_non_missing, 1)
    return ms / num_trees


def initial_resid(  # noqa: PLR0917, `_LazyArray` passes arguments by position
    shape: tuple[int, ...],
    y: Float32[Array, ' n'] | Float32[Array, 'k n'],
    offset: Float32[Array, ''] | Float32[Array, ' k'],
    binary_indices: Int32[Array, ' kb'] | None,
    resid_unit: Float32[Array, ''] | Float32[Array, ' k'],
    resid_dtype: jnp.dtype,
) -> Float[Array, ' n'] | Float[Array, 'k n']:
    """Calculate the initial value for `State.resid` in the continuous outcome case.

    The residual is stored in units of `resid_unit` and dtype `resid_dtype`. In
    the mixed binary-continuous case, binary rows are zeroed out (their residual
    starts at ``z - trees - offset = 0``).
    """
    resid = jnp.broadcast_to(y - offset[..., None], shape)
    if binary_indices is not None:
        resid = resid.at[..., binary_indices, :].set(0.0, unique_indices=True)
    return (resid / resid_unit[..., None]).astype(resid_dtype)


def initial_affluence_tree(
    shape: tuple[int, ...],
    n: int,
    min_points_per_decision_node: int | None,
    max_split: UInt[Array, ' p'],
) -> Shaped[Array, '...']:
    """Create the initial value of `Forest.affluence_tree`."""
    enough_points = (
        True
        if min_points_per_decision_node is None
        else n >= min_points_per_decision_node
    )
    return jnp.zeros(shape, bool).at[..., 1].set(enough_points & jnp.any(max_split))


def initial_count_tree(shape: tuple[int, ...], n: int) -> Shaped[Array, '...']:
    """Create the initial value of `Forest.count_tree`: all datapoints in the root."""
    return jnp.zeros(shape, jnp.uint32).at[..., 0].set(n)


def set_initial_prec_tree(
    state: State, num_chains: int | None, num_trees: int, max_num_leaves: int
) -> State:
    """Build the cached per-leaf precision for root-only trees and shard it.

    Called post-shard so the captured ``state.prec_scale`` is already on the
    target devices; mirrors `set_initial_resid`.
    """
    assert state.prec_scale is not None
    shape = (num_trees, *state.prec_scale.shape[:-1], max_num_leaves)
    inner = _LazyArray(initial_prec_tree, shape, state.prec_scale)
    preview_tree = add_dummy_axis(inner) if num_chains is not None else inner
    preview = replace(state, forest=replace(state.forest, prec_tree=preview_tree))
    chain_axis = chain_vmap_axes(preview).forest.prec_tree
    prec_tree = _wrap_chain(inner, chain_axis, num_chains)
    prec_tree = shard_leaf(prec_tree, chain_axis, None, state.config.mesh)
    return replace(state, forest=replace(state.forest, prec_tree=prec_tree))


def initial_prec_tree(
    shape: tuple[int, ...], prec_scale: Float[Array, ' n'] | Float[Array, 'k k n']
) -> (
    Float32[Array, 'num_trees max_num_leaves']
    | Float32[Array, 'num_trees k k max_num_leaves']
):
    """Create the initial value of `Forest.prec_tree`: all datapoints in the root."""
    return (
        jnp.zeros(shape, jnp.float32)
        .at[..., 0]
        .set(prec_scale.sum(axis=-1, dtype=jnp.float32))
    )


@jit(donate_argnums=(0,))
def sanitize_y(
    y: Float32[Array, ' n'] | Float32[Array, 'k n'],
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'],
    offset: Float32[Array, ''] | Float32[Array, ' k'],
) -> Float32[Array, ' n'] | Float32[Array, 'k n']:
    """Replace `y` with `offset` at masked positions.

    The MCMC ignores masked datapoints through their zeroed precision, but the
    values parked in `y` still enter `resid`; garbage values of large magnitude
    would degrade the accuracy of quantities derived from it, like the ``y -
    resid`` train predictions. Donates `y` to overwrite it in place.
    """
    return jnp.where(missing, offset[..., None], y)


class ScaleRelatedAttrs(NamedTuple):
    """Output of `compute_scale_related_attrs`."""

    inv_sdev_scale: Float[Array, ' n'] | Float[Array, 'k n'] | None
    prec_scale: Float[Array, ' n'] | Float[Array, 'k k n'] | None
    inv_sdev_unit: Float32[Array, ''] | Float32[Array, ' k']
    n_non_missing: Int32[Array, ''] | Int32[Array, ' k']
    sum_diag_prec_scale: Float32[Array, ''] | Float32[Array, ' k']
    error_scale_min_max_ratio: Float32[Array, '']


@jit(donate_argnums=(1,), static_argnums=(2, 3))
def compute_scale_related_attrs(
    error_scale: Float32[Array, ' n'] | Float32[Array, 'k n'] | None,
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'] | None,
    prec_scale_dtype: jnp.dtype,
    n: int,
) -> ScaleRelatedAttrs:
    """Compute all the fixed quantities derived from `error_scale` and `missing`."""
    if error_scale is None and missing is None:
        n_non_missing = jnp.full((), n)
        return ScaleRelatedAttrs(
            inv_sdev_scale=None,
            prec_scale=None,
            inv_sdev_unit=jnp.float32(1.0),
            n_non_missing=n_non_missing,
            sum_diag_prec_scale=n_non_missing.astype(jnp.float32),
            error_scale_min_max_ratio=jnp.float32(1.0),
        )

    # compute inv_sdev_scale
    if error_scale is None:
        inv_sdev_scale = jnp.array(1.0)  # becomes a vector with the `where` below
    else:
        inv_sdev_scale = jnp.reciprocal(error_scale)
    if missing is not None:
        inv_sdev_scale = jnp.where(missing, 0.0, inv_sdev_scale)

    # count non-missing points, and the equivalent error-scaled quantity
    n_non_missing = jnp.sum(inv_sdev_scale != 0, axis=-1)
    sum_diag_prec_scale = jnp.einsum('...n,...n->...', inv_sdev_scale, inv_sdev_scale)

    # min(error_scale) / max(error_scale), with the missing datapoints taken
    # to have infinite error scale
    if inv_sdev_scale.size:
        max_inv_sdev = jnp.max(inv_sdev_scale)
        error_scale_min_max_ratio = jnp.min(inv_sdev_scale) / jnp.where(
            max_inv_sdev > 0, max_inv_sdev, 1.0
        )
    else:
        error_scale_min_max_ratio = jnp.float32(1.0)

    # compute inv_sdev_unit and factor it out of inv_sdev_scale
    inv_sdev_unit = round_to_pow2(
        jnp.sqrt(sum_diag_prec_scale / jnp.maximum(n_non_missing, 1))
    )
    inv_sdev_unit = jnp.where(inv_sdev_unit, inv_sdev_unit, 1.0)
    inv_sdev_scale = inv_sdev_scale / inv_sdev_unit[..., None]

    # compute prec_scale
    if inv_sdev_scale.ndim == 1:
        prec_scale = jnp.square(inv_sdev_scale)
    else:
        prec_scale = jnp.einsum('an,bn->abn', inv_sdev_scale, inv_sdev_scale)

    return ScaleRelatedAttrs(
        inv_sdev_scale=inv_sdev_scale.astype(prec_scale_dtype),
        prec_scale=prec_scale.astype(prec_scale_dtype),
        inv_sdev_unit=inv_sdev_unit,
        n_non_missing=n_non_missing,
        sum_diag_prec_scale=sum_diag_prec_scale,
        error_scale_min_max_ratio=error_scale_min_max_ratio,
    )


def resolve_one_bin_prec_reduction(
    one_bin_prec_reduction: bool | Literal['auto'],
    *,
    has_counts: bool,
    has_error_scale: bool,
    error_scale_min_max_ratio: Float32[Array, ''],
    n: int,
) -> bool:
    """Resolve the `one_bin_prec_reduction` argument of `init`."""
    if isinstance(one_bin_prec_reduction, bool):
        return one_bin_prec_reduction
    elif not has_counts:
        # without the counts the setting is ignored
        return False
    elif not has_error_scale:
        # the precisions are 0 or 1, so their sums are exact up to float32
        # mantissa bits
        return n <= 2**24
    elif jit_active():
        msg = (
            "The setting `one_bin_prec_reduction='auto'` needs to read the values "
            "of `error_scale`, but `bartz.mcmcstep.init()` can't do it because it "
            'has been invoked inside a `jax.jit`-compiled function. Set it '
            'explicitly (as `Bart(..., init_kw=dict(one_bin_prec_reduction='
            'True/False))` if using `Bart`), it is safe to set it to `True` if '
            'max(error_scale) / min(error_scale) <= 100 and no datapoint is '
            'missing'
        )
        raise ValueError(msg)
    elif (ratio := error_scale_min_max_ratio.item()) >= 0.01:
        return True
    else:
        if ratio > 0:
            reason = f'`error_scale` spans a ratio of {1 / ratio:.3g} > 100'
        else:
            reason = 'some datapoints are missing'
        msg = (
            '`one_bin_prec_reduction` optimization set automatically to `False` '
            f'because {reason}, which might make it numerically unstable; set it '
            'explicitly to silence this warning'
        )
        warn(msg)
        return False


def get_blocked_vars(
    filter_splitless_vars: int, max_split: UInt[Array, ' p']
) -> None | UInt[Array, ' q']:
    """Initialize the `blocked_vars` field."""
    if filter_splitless_vars:
        (p,) = max_split.shape
        (blocked_vars,) = jnp.nonzero(
            max_split == 0, size=filter_splitless_vars, fill_value=p
        )
        return blocked_vars.astype(minimal_unsigned_dtype(p))
        # see `fully_used_variables` for the type cast
    else:
        return None


def add_chains(state: 'State', num_chains: int | None) -> 'State':
    """Extend chain-marked `_LazyArray` leaves to include a chain axis of size `num_chains`.

    Walks `state`, asks `chain_vmap_axes` where each leaf's chain axis lives,
    and wraps the carried `_LazyArray` so its factory creates the core array
    and then broadcasts a chain axis in at that position. To make
    `chain_vmap_axes` normalize against the chain-extended ``ndim``, the
    lookup is done on a shape preview built via `add_dummy_axis`. No-op when
    `num_chains` is `None`.

    Chain-marked leaves are required to be `_LazyArray` (or `None`); eager
    arrays at chain-marked positions are rejected so that all chain insertion
    happens at concretization time inside `shard_state`.
    """
    if num_chains is None:
        return state
    preview = add_dummy_axis(state)
    chain_axes = chain_vmap_axes(preview)

    def wrap(leaf: object, chain_axis: int | None) -> object:
        if chain_axis is None or leaf is None:
            return leaf
        assert isinstance(leaf, _LazyArray), (
            f'expected _LazyArray for chain-marked leaf, got {type(leaf).__name__}'
        )
        return _wrap_chain(leaf, chain_axis, num_chains)

    return tree.map(wrap, state, chain_axes, is_leaf=_is_lazy_or_none)


def parse_mesh(
    num_chains: int | None, mesh: Mesh | dict[str, int] | None
) -> Mesh | None:
    """Parse the `mesh` argument."""
    if mesh is None:
        return None

    # convert dict format to actual mesh
    if not isinstance(mesh, Mesh):
        assert set(mesh).issubset({'chains', 'data'})
        mesh = make_mesh(
            tuple(mesh.values()), tuple(mesh), axis_types=(AxisType.Auto,) * len(mesh)
        )

    # the chains mesh axis must be consistent with the number of chains
    if 'chains' in mesh.axis_names:
        if num_chains is None:
            msg = "mesh has a 'chains' axis but num_chains is None (scalar, no chain axis)"
            raise ValueError(msg)
        chains_axis = get_axis_size(mesh, 'chains')
        if num_chains % chains_axis:
            msg = (
                f"mesh 'chains' axis of size {chains_axis} does not divide "
                f'num_chains={num_chains}'
            )
            raise ValueError(msg)

    # check the axes we use are in auto mode
    assert 'chains' not in mesh.axis_names or 'chains' in mesh.auto_axes
    assert 'data' not in mesh.axis_names or 'data' in mesh.auto_axes

    return mesh


@partial(filter_jit, donate='all')
# jit and donate because otherwise type conversion would create copies
def remove_weak_types(x: PyTree[Array, 'T']) -> PyTree[Array, 'T']:
    """Make all types strong.

    This is to avoid recompilation in `run_mcmc` or `step`.
    """

    def remove_weak(x: T) -> T:
        if isinstance(x, Array) and x.weak_type:
            return cast(T, x.astype(x.dtype))
        else:
            return x

    return tree.map(remove_weak, x)


def shard_state(state: State) -> State:
    """Place all arrays on the appropriate devices, and instantiate lazily defined arrays."""
    mesh = state.config.mesh
    axes = chain_vmap_axes(state), data_vmap_axes(state)

    def shard_lazy(
        x: Shaped[Array, '...'] | Shaped[_LazyArray, '...'] | None,
        chain_axis: int | None,
        data_axis: int | None,
    ) -> Shaped[Array, '...'] | None:
        if isinstance(x, _LazyArray):
            return shard_leaf(x, chain_axis, data_axis, mesh)
        else:
            return x

    def shard_eager(
        orig: Shaped[Array, '...'] | Shaped[_LazyArray, '...'] | None,
        x: Shaped[Array, '...'] | None,
        chain_axis: int | None,
        data_axis: int | None,
    ) -> Shaped[Array, '...'] | None:
        if isinstance(orig, _LazyArray):
            return x
        else:
            return shard_leaf(x, chain_axis, data_axis, mesh)

    # instantiate the lazy arrays first because `shard_leaf` donates the eager
    # arrays, which lazy arrays may capture
    new_state = tree.map(shard_lazy, state, *axes, is_leaf=_is_lazy_or_none)
    return tree.map(shard_eager, state, new_state, *axes, is_leaf=_is_lazy_or_none)


def leaf_partition_spec(
    ndim: int, chain_axis: int | None, data_axis: int | None, mesh: Mesh
) -> PartitionSpec:
    """Build a `PartitionSpec` for a leaf with the given chain/data axes."""
    spec = [None] * ndim
    if chain_axis is not None and 'chains' in mesh.axis_names:
        spec[chain_axis] = 'chains'
    if data_axis is not None and 'data' in mesh.axis_names:
        spec[data_axis] = 'data'

    # remove trailing Nones to be consistent with jax's output, it's useful
    # for comparing shardings during debugging
    while spec and spec[-1] is None:
        spec.pop()

    return PartitionSpec(*spec)


def shard_leaf(
    x: Shaped[Array, '*shape'] | None | Shaped[_LazyArray, '*shape'],
    chain_axis: int | None,
    data_axis: int | None,
    mesh: Mesh | None,
) -> Shaped[Array, '*shape'] | None:
    """Create `x` if it's lazy and shard it."""
    if x is None:
        return None

    if mesh is None:
        sharding = None
    else:
        spec = leaf_partition_spec(x.ndim, chain_axis, data_axis, mesh)
        sharding = NamedSharding(mesh, spec)

    if isinstance(x, _LazyArray):
        if mesh is not None and not jit_active():
            x = tree.map(partial(put_on_mesh, mesh=mesh), x)
        x = concretize_lazy_array(x, sharding)
    elif sharding is not None:
        x = device_put(x, sharding, donate=True)

    return x


def put_on_mesh(x: T, mesh: Mesh) -> T:
    """Replicate `x` over `mesh` if it's an array that lives on other devices.

    This makes arrays committed elsewhere acceptable to `jit` alongside arrays
    sharded over `mesh`.
    """
    if isinstance(x, Array) and x.sharding.device_set != set(mesh.devices.flat):
        # only small arrays are expected here, the largest being `log_s`
        # with shape (p,)
        assert x.nbytes <= 100 * 2**20, f'replicating a large array {x.shape=}'
        return cast(T, device_put(x, NamedSharding(mesh, PartitionSpec())))
    else:
        return x


@filter_jit
# jit such that in recent jax versions the shards are created on the right
# devices immediately instead of being created on the wrong device and then
# copied
def concretize_lazy_array(
    x: Shaped[_LazyArray, '*shape'], sharding: NamedSharding | None
) -> Shaped[Array, '*shape']:
    """Create an array from an abstract spec on the appropriate devices."""
    array = x()
    if sharding is not None:
        array = lax.with_sharding_constraint(array, sharding)
    return array


def all_none_or_not_none(*args: object) -> bool:
    is_none = [x is None for x in args]
    return all(is_none) or not any(is_none)


def asarray_or_none(x: object) -> Shaped[Array, '...'] | None:
    if x is None:
        return None
    return jnp.asarray(x)


class ReductionConfigs(TypedDict):
    """Fields of `StepConfig` related to reductions."""

    resid_reduction_config: ReductionConfig
    count_reduction_config: ReductionConfig
    prec_reduction_config: ReductionConfig
    prec_count_num_trees: int | None


def parse_reduction_configs(
    *,
    resid_reduction_config: ReductionConfig,
    count_reduction_config: ReductionConfig,
    prec_reduction_config: ReductionConfig,
    prec_count_num_trees: int | None | Literal['auto'],
    y: Float32[Array, ' n'] | Float32[Array, ' k n'] | Bool[Array, ' n'],
    num_trees: int,
    num_chains: int | None,
    mesh: Mesh | None,
) -> ReductionConfigs:
    """Determine settings for indexed reduces."""
    n = y.shape[-1]
    n //= get_axis_size(mesh, 'data')  # per-device datapoints

    # chains are vmapped together on each device, so they share the per-step
    # memory of the per-tree reduction
    chains_per_device = (num_chains or 1) // get_axis_size(mesh, 'chains')

    # the reduction configs carry their own datapoint-batch settings (resolved
    # per-platform at run time when 'auto', see `ReductionConfig`), so they are
    # stored verbatim; only `prec_count_num_trees`, which does not depend on the
    # platform, is resolved here
    return dict(
        resid_reduction_config=resid_reduction_config,
        count_reduction_config=count_reduction_config,
        prec_reduction_config=prec_reduction_config,
        prec_count_num_trees=parse_prec_count_num_trees(
            prec_count_num_trees, num_trees, n * chains_per_device
        ),
    )


def parse_prec_count_num_trees(
    prec_count_num_trees: int | None | Literal['auto'], num_trees: int, n: int
) -> int | None:
    """Return the number of trees to process at a time or determine it automatically."""
    if prec_count_num_trees != 'auto':
        return prec_count_num_trees
    max_n_by_ntree = 2**27  # about 100M
    pcnt = max_n_by_ntree // max(1, n)
    pcnt = min(num_trees, pcnt)
    pcnt = max(1, pcnt)
    pcnt = search_divisor(
        pcnt, num_trees, max(1, pcnt // 2), max(1, min(num_trees, pcnt * 2))
    )
    if pcnt >= num_trees:
        pcnt = None
    return pcnt


# With a variable number of trees, `step` can update the leaf indices of the
# trees in use in equal blocks. By default a block has about
# `PARALLEL_BLOCK_NUMEL[platform]` (tree, datapoint) pairs, but there are at
# least `parallel_min_blocks(platform)` blocks; unless all the trees have less
# than that many pairs, or their number has no suitable divisor, then they are
# a single block, processed at once like a fixed number of trees.

# On gpu, enough pairs to saturate it, so a block of trees takes about as long
# as its share of all the trees at once. On cpu, enough for the overhead of an
# iteration of the loop over blocks to be small next to the work on a block.
PARALLEL_BLOCK_NUMEL = dict(cpu=2**20, gpu=2**26)

# Depending on the sizes, xla on gpu may write a block through a temporary
# instead of in place. The minimum number of blocks on gpu bounds the temporary
# to a fraction of the leaf indices, also with many chains. `init` wants a
# variable number of trees to be a multiple of it, such that they always divide
# into this many blocks.
PARALLEL_MIN_BLOCKS = 8


def default_parallel_block_size(
    num_trees: int, n: int, platform: Literal['cpu', 'gpu']
) -> int:
    """Pick the default of `StepConfig.parallel_block_size`.

    Parameters
    ----------
    num_trees
        The maximum number of trees.
    n
        The number of datapoints.
    platform
        The platform the MCMC runs on.

    Returns
    -------
    The number of trees in a block, a divisor of `num_trees`.
    """
    target = PARALLEL_BLOCK_NUMEL[platform] // max(1, n)
    up = num_trees // parallel_min_blocks(platform)
    # WORKAROUND(jax<0.12.0): on cpu, xla copies the leaf indices around the
    # choice at run time between blocks and all the trees in `step`, so make a
    # single block; once unsupported, drop `copies`
    copies = platform == 'cpu' and jax.__version_info__ < (0, 12, 0)
    if target >= num_trees or up == 0 or copies:
        return num_trees
    else:
        target = max(1, min(target, up))
        # the divisor closest to the target, but not much smaller
        size = search_divisor(target, num_trees, -(-target // 2), up)
        # the search returns the target if there is no such divisor
        return size if num_trees % size == 0 else num_trees


def parallel_min_blocks(platform: Literal['cpu', 'gpu']) -> int:
    """Return the minimum number of blocks of trees to update the leaf indices in.

    On cpu, the blocks in use are processed alone only if they are at most 1 in
    this many, else all the trees at once are faster.
    """
    if platform == 'cpu':
        # Xla:cpu updates a block of trees on one thread, and all the trees at
        # once split across all the threads. So the blocks in use alone are no
        # slower if they are at most 1 in as many as the threads; make it twice
        # as many, because a tree takes somewhat longer in a block. Without a
        # cpu backend this is not used, any number of threads will do.
        return 2 * (get_cpu_thread_count() or 1)
    else:
        return PARALLEL_MIN_BLOCKS


def search_divisor(target_divisor: int, dividend: int, low: int, up: int) -> int:
    """Find the divisor closest to `target_divisor` in [low, up] if `target_divisor` is not already.

    If there is none, give up and return `target_divisor`.
    """
    assert target_divisor >= 1
    assert 1 <= low <= up <= dividend
    if dividend % target_divisor == 0:
        return target_divisor
    candidates = numpy.arange(low, up + 1)
    divisors = candidates[dividend % candidates == 0]
    if divisors.size == 0:
        return target_divisor
    penalty = numpy.abs(divisors - target_divisor)
    closest = numpy.argmin(penalty)
    return divisors[closest].item()


def get_axis_size(mesh: Mesh | None, axis_name: str) -> int:
    if mesh is None or axis_name not in mesh.shape:
        return 1
    else:
        return mesh.shape[axis_name]


def chol_with_gersh(
    mat: Float32[Array, '*batch_shape k k'], absolute_eps: bool = False
) -> Float32[Array, '*batch_shape k k']:
    """Cholesky with Gershgorin stabilization if near singular, supports batching."""
    return _chol_with_gersh_impl(mat, absolute_eps)


@partial(jnp.vectorize, signature='(k,k)->(k,k)', excluded=(1,))
def _chol_with_gersh_impl(
    mat: Float32[Array, '*batch_shape k k'], absolute_eps: bool
) -> Float32[Array, '*batch_shape k k']:
    # standardize to ~unit diagonal first, so the Gershgorin shift is relative
    # to each component's scale instead of a single absolute value set by the
    # largest one (which would swamp components with much smaller variance, e.g.
    # mixing a heavily-scaled continuous outcome with O(1) binary ones).
    # degenerate (non-positive or non-finite, e.g. infinite precision from a
    # constant outcome) diagonals fall back to the largest finite scale, which
    # leaves an infinite diagonal infinite (pinning that leaf to zero). The
    # scales are powers of 2, so the scaling is exact, and a diagonal matrix
    # gives the same factor as a plain Cholesky
    diag = jnp.diagonal(mat)
    finite_pos = jnp.isfinite(diag) & (diag > 0)
    ref = reduce_last(jnp.where(finite_pos, diag, 0.0), lax.max, 0.0)
    scale = jnp.where(finite_pos, diag, jnp.where(ref > 0, ref, 1.0))
    scale, inv_scale = pow2_near_sqrt(scale)
    mat = mat * inv_scale[:, None] * inv_scale[None, :]
    rho = reduce_last(reduce_last(jnp.abs(mat), lax.add, 0.0), lax.max, 0.0)
    eps = jnp.finfo(mat.dtype).eps
    k, _ = mat.shape
    u = k * rho * eps
    if absolute_eps:
        u += eps

    # the shift guarantees the factorization succeeds, but it biases the
    # inverse by a relative u / lambda_min in the weakest direction, so it's
    # used only if the factorization without has a pivot (squared diagonal
    # entry of the factor) below u, i.e., smaller than the pivots that the
    # shift guarantees, or fails (nan). Both factorizations are always done,
    # stacked in a single batched call.
    # select instead of u * eye, which would be nan off-diagonal if u = inf
    shifted = jnp.where(jnp.eye(k, dtype=bool), mat + u, mat)
    plain, shifted = cholesky(jnp.stack([mat, shifted]))
    well_conditioned = reduce_last(
        jnp.square(jnp.diagonal(plain)) >= u, lax.bitwise_and, True
    )
    L = jnp.where(well_conditioned, plain, shifted)
    return scale[:, None] * L


def pow2_near_sqrt(
    x: Float32[Array, '*shape'],
) -> tuple[Float32[Array, '*shape'], Float32[Array, '*shape']]:
    """Return a power of 2 near the square root of finite `x` > 0, and its reciprocal."""
    # with x = m 2^e, 1 <= m < 2, 2^ceil(e/2) is the power of 2 nearest to
    # sqrt(x) (up to ties); reading e from the bits is much faster than log2.
    # Subnormals have e = -127 in the bits, giving 2^-63, still normal.
    assert x.dtype == jnp.float32
    e = (lax.bitcast_convert_type(x, jnp.int32) >> 23) - 127
    n = (e + 1) >> 1
    pow2 = lax.bitcast_convert_type((n + 127) << 23, jnp.float32)
    inv_pow2 = lax.bitcast_convert_type((127 - n) << 23, jnp.float32)
    return pow2, inv_pow2


# up to this axis length, reductions are faster unrolled; empty axes are left
# to the library
UNROLL_REDUCE_MAX_SIZE = 3


def reduce_last(
    x: Shaped[Array, '*shape n'],
    op: Callable[[Array, Array], Array],
    initial: bool | float,
) -> Shaped[Array, '*shape']:
    """Reduce the last axis with the binary operation `op`."""
    *_, n = x.shape
    if 0 < n <= UNROLL_REDUCE_MAX_SIZE:
        return reduce(op, (x[..., i] for i in range(n)))
    else:
        init = jnp.asarray(initial, x.dtype)
        return lax.reduce(x, init, op, (x.ndim - 1,))


def inv_via_chol_with_gersh(
    mat: Float32[Array, '*batch_shape k k'],
) -> Float32[Array, '*batch_shape k k']:
    """Compute matrix inverse via Cholesky with Gershgorin stabilization.

    DO NOT USE THIS FUNCTION UNLESS YOU REALLY NEED TO.
    """
    # mat = L L^T
    # mat^-1 = L^-T L^-1 = L^-T I L^-1 = L^-T (L^-T I)^T
    # I suspect this to be more accurate than (L^-1 I)^T (L^-1 I)
    L = chol_with_gersh(mat)
    eye = jnp.broadcast_to(jnp.eye(mat.shape[-1]), mat.shape)
    Ltinv = solve_triangular(L, eye, trans='T', lower=True)
    return solve_triangular(L, Ltinv.mT, trans='T', lower=True)


# The chain decorators below are generic over the state type, so that they
# preserve `State` subclasses.
# WORKAROUND(python<3.12): replace with PEP 695 type parameters on the
# decorators, e.g. `def vmap_chains[S: State](...)`.
StateT = TypeVar('StateT', bound=State)


def split_key_for_chains(
    fun: Callable[[Key[Array, ''] | Key[Array, ' num_chains'], StateT], StateT],
) -> Callable[[Key[Array, ''], StateT], StateT]:
    """Split a single PRNG key into per-chain keys before calling `fun`.

    When the state is multichain, the input key is split into
    ``state.num_chains()`` keys. For single-chain states, the key is passed
    through unchanged.
    """

    @wraps(fun)
    def wrapped(key: Key[Array, ''], state: StateT) -> StateT:
        num_chains = state.num_chains()
        if num_chains is None:
            return fun(key, state)
        keys = random.split(key, num_chains)
        return fun(keys, state)

    return wrapped


def partition_specs(x: PyTree, mesh: Mesh) -> PyTree[PartitionSpec]:
    """Per-leaf `PartitionSpec`s derived from chain/data `field` markers.

    Each array leaf is sharded over ``'chains'`` along its chain axis and over
    ``'data'`` along its data axis, when those axes are marked (see `field`)
    and present in `mesh`; all other axes are replicated.

    Parameters
    ----------
    x
        A pytree of arrays carrying chain/data `field` markers.
    mesh
        The device mesh to shard over.

    Returns
    -------
    A pytree matching `x` with a `PartitionSpec` in place of each array leaf.
    """
    return tree.map(
        lambda leaf, ca, da: leaf_partition_spec(leaf.ndim, ca, da, mesh),
        x,
        chain_vmap_axes(x),
        data_vmap_axes(x),
    )


def shard_map_state(
    fun: Callable[[Key[Array, ''] | Key[Array, ' num_chains'], StateT], StateT],
) -> Callable[[Key[Array, ''] | Key[Array, ' num_chains'], StateT], StateT]:
    """Wrap a ``(keys, state) -> state`` function in a manual `jax.shard_map`.

    Uses `state.config.mesh` (static). No-op when the mesh is `None`. The keys
    input is sharded across ``'chains'`` when the state is multichain and
    ``'chains'`` is in the mesh; otherwise the keys are replicated. State
    leaves are sharded according to their `chains`/`data` field metadata. The
    output sharding matches the input sharding.
    """

    @wraps(fun)
    def wrapped(
        key: Key[Array, ''] | Key[Array, ' num_chains'], state: StateT
    ) -> StateT:
        mesh = state.config.mesh
        if mesh is None:
            return fun(key, state)

        if state.has_chains and 'chains' in mesh.axis_names:
            key_spec = PartitionSpec('chains')
        else:
            key_spec = PartitionSpec()

        state_specs = partition_specs(state, mesh)

        mapped = shard_map(
            fun,
            mesh=mesh,
            in_specs=(key_spec, state_specs),
            out_specs=state_specs,
            **get_shard_map_patch_kwargs(),
        )
        return mapped(key, state)

    return wrapped


def vmap_chains(
    fun: Callable[[Key[Array, ''], StateT], StateT],
) -> Callable[[Key[Array, ' num_chains'] | Key[Array, ''], StateT], StateT]:
    """Vmap a ``(key, state) -> state`` function over chain axes.

    When the state is multichain, `keys` must have a leading chain axis and
    `fun` is vmapped over it together with the chain axes of `state`. For
    single-chain states, the function is called unchanged.
    """

    @wraps(fun)
    def wrapped(
        keys: Key[Array, ' num_chains'] | Key[Array, ''], state: StateT
    ) -> StateT:
        if not state.has_chains:
            return fun(keys, state)
        state_axes = chain_vmap_axes(state)
        vmapped_fun = vmap(fun, in_axes=(0, state_axes), out_axes=state_axes)
        return vmapped_fun(keys, state)

    return wrapped


def used_trees_mask(forest: Forest) -> Bool[Array, '*chains num_trees'] | None:
    """Mark the trees in use, `None` if all are, assuming `CHAIN_AXIS` is 0."""
    if forest.used_trees is None:
        return None
    else:
        *_, num_trees, _ = forest.var_tree.shape
        trees = minimal_unsigned_arange(num_trees)
        return trees < forest.used_trees[..., None]


def num_used_trees(forest: Forest) -> Int32[Array, '*chains'] | int:
    """Return the number of trees in use, see `Forest.used_trees`."""
    if forest.used_trees is None:
        *_, num_trees, _ = forest.var_tree.shape
        return num_trees
    else:
        return forest.used_trees


def leaf_prior_precision(forest: Forest) -> Float32[Array, ''] | Float32[Array, 'k k']:
    """Return the prior precision of a leaf of a forest without a chain axis.

    See `Forest.sum_trees_prior_cov_inv`. Without trees in use it is the one of
    a single tree, such that an infinite precision does not turn into nan.
    """
    used_trees = jnp.maximum(num_used_trees(forest), 1)
    return forest.sum_trees_prior_cov_inv.value * used_trees


def outcome_target(state: State) -> Float32[Array, ' n'] | Float32[Array, 'k n']:
    """Return the outcome the forest fits, with the latent one for binary components."""
    if state.binary_indices is not None:
        assert state.z is not None
        return state.y.at[state.binary_indices, :].set(state.z, unique_indices=True)
    elif state.z is not None:
        return state.z
    else:
        return state.y


class ShardMapPatchKwargs(TypedDict, total=False):
    check_vma: bool


def get_shard_map_patch_kwargs() -> ShardMapPatchKwargs:
    # bug: jax 0.8.1-0.8.2: vmap(shard_map(psum)), jax#34249; the
    # jax_disable_vmap_shmap_error config did not work.

    # WORKAROUND(jax<=0.8.2): remove this whole function when jax > 0.8.2
    buggy = ('0.8.1', '0.8.2')
    if jax.__version__ in buggy:
        return {'check_vma': False}
    return {}
