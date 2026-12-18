# bartz/src/bartz/_interface.py
#
# Copyright (c) 2025-2026, The Bartz Contributors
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

"""Main high-level interface of the package."""

import pickle
from collections.abc import Collection, Hashable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from enum import Enum
from functools import cached_property
from os import PathLike
from pathlib import Path

# WORKAROUND(python<3.15): use frozendict instead of MappingProxyType
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypedDict, cast, runtime_checkable
from warnings import warn

import jax
import jax.numpy as jnp
from equinox import Module, error_if, field, tree_at
from jax import Device, debug_nans, device_put, lax, make_mesh, random, tree, vmap
from jax.nn import logmeanexp, softmax
from jax.scipy.special import log_ndtr, ndtr, ndtri
from jax.scipy.stats import norm
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from jax.typing import DTypeLike
from jaxtyping import Array, Bool, Float, Float32, Int32, Key, Real, Shaped, UInt
from numpy import ndarray

from bartz._jaxext import (
    equal_shards,
    forbid_x64,
    get_available_cpu_count,
    is_key,
    jit,
    jit_active,
    project,
    solve_triangular,
    split,
)
from bartz.grove import (
    TreesTrace,
    check_trace,
    evaluate_forest,
    format_tree,
    points_per_node_distr,
)
from bartz.mcmcloop import (
    BurninTrace,
    Callback,
    CallbackTuple,
    CheckPlatformCallback,
    MainTrace,
    MainTraceWithTrainPred,
    PrintCallback,
    RunMCMCResult,
    TqdmCallback,
    VarprobInState,
    compute_varcount,
    evaluate_trace,
    run_mcmc,
)
from bartz.mcmcstep import DiagWishart, Forest, OutcomeType, Wishart, make_p_nonterminal
from bartz.mcmcstep._axes import chain_vmap_axes, trace_sample_axes
from bartz.mcmcstep._state import (
    ArrayLike,
    FloatLike,
    State,
    chol_with_gersh,
    init,
    inv_via_chol_with_gersh,
    leaf_partition_spec,
    outcome_target,
)
from bartz.mcmcstep._step import _logdet_from_chol, count_selectable
from bartz.npz import serializable
from bartz.npz._npz import check_class, load_npz, save_npz
from bartz.prepcovars import Binner, BinnerFactory, UniqueQuantileBinner


class PredictKind(Enum):
    R"""Kind of output of `Bart.predict`.

    The shapes are for multivariate outcomes with ``k`` components, at ``m``
    test points, with ``ndpost = num_chains * n_save`` posterior samples. For
    univariate outcomes, drop the ``k`` axes. The kinds ending in
    ``_samples`` have a value for each posterior sample, the others summarize
    the posterior. The covariances are across the outcome components, at each
    test point. The intervals have the lower and upper bounds along the first
    axis.

    In the formulas, :math:`s = 1, \ldots, S` indexes the posterior samples,
    :math:`f_s` is the latent sum of trees at a test point, :math:`\mu_s` and
    :math:`\Sigma_s` are the mean and covariance of the outcome given the
    parameters in sample :math:`s`, and a bar denotes the average over the
    samples, e.g., :math:`\bar f = \frac1S \sum_{s=1}^S f_s`.
    """

    latent_samples = 'latent_samples'
    R"""Shape ``(ndpost, k, m)``.

    The latent sum of trees :math:`f_s`. On continuous components, it's the
    conditional mean of the outcome; on binary components, it's the probit of
    the probability of 1, times the error scale.
    """

    latent_mean = 'latent_mean'
    R"""Shape ``(k, m)``.

    Posterior mean of `PredictKind.latent_samples`.

    .. math::
        \bar f
    """

    latent_cov = 'latent_cov'
    R"""Shape ``(k, k, m)``.

    Posterior covariance of `PredictKind.latent_samples`, i.e., the
    covariance of their empirical distribution.

    .. math::
        \frac1S \sum_{s=1}^S (f_s - \bar f) (f_s - \bar f)^T
    """

    latent_var = 'latent_var'
    """Shape ``(k, m)``.

    The diagonal of `PredictKind.latent_cov`.
    """

    latent_sdev = 'latent_sdev'
    """Shape ``(k, m)``.

    The square root of `PredictKind.latent_var`.
    """

    latent_interval = 'latent_interval'
    """Shape ``(2, k, m)``.

    Equal-tailed interval with probability `level` of
    `PredictKind.latent_samples`, i.e., their quantiles at ``(1 - level) / 2``
    and ``(1 + level) / 2`` as computed by
    ``numpy.quantile(..., method='hazen')``. ``Bart.score(..., kind='coverage',
    target='latent')`` is the fraction of truths inside the interval.
    """

    mean_samples = 'mean_samples'
    R"""Shape ``(ndpost, k, m)``.

    The conditional mean of the outcome :math:`\mu_s`. On continuous
    components, it's `PredictKind.latent_samples`; on binary components, it's
    the probability of 1, :math:`\Phi(f_s / w)` with :math:`w` the error
    scale.
    """

    mean = 'mean'
    R"""Shape ``(k, m)``.

    Posterior mean of `PredictKind.mean_samples`, which is also the mean of
    the posterior predictive distribution of the outcome.

    .. math::
        \bar \mu
    """

    mean_cov = 'mean_cov'
    R"""Shape ``(k, k, m)``.

    Posterior covariance of `PredictKind.mean_samples`, see
    `PredictKind.latent_cov`.

    .. math::
        \frac1S \sum_{s=1}^S (\mu_s - \bar \mu) (\mu_s - \bar \mu)^T
    """

    mean_var = 'mean_var'
    """Shape ``(k, m)``.

    The diagonal of `PredictKind.mean_cov`.
    """

    mean_sdev = 'mean_sdev'
    """Shape ``(k, m)``.

    The square root of `PredictKind.mean_var`.
    """

    mean_interval = 'mean_interval'
    """Shape ``(2, k, m)``.

    `PredictKind.latent_interval` of `PredictKind.mean_samples`.
    ``Bart.score(..., kind='coverage', target='mean')`` is the fraction of
    truths inside the interval.
    """

    cond_cov_samples = 'cond_cov_samples'
    R"""Shape ``(ndpost, k, k, m)``.

    The conditional covariance of the outcome :math:`\Sigma_s`. On continuous
    components, it's the covariance of the error, scaled by the error scales;
    binary components are independent of the others, with variance
    :math:`\mu_s (1 - \mu_s)`.
    """

    cond_var_samples = 'cond_var_samples'
    """Shape ``(ndpost, k, m)``.

    The diagonal of `PredictKind.cond_cov_samples`.
    """

    cond_sdev_samples = 'cond_sdev_samples'
    """Shape ``(ndpost, k, m)``.

    The square root of `PredictKind.cond_var_samples`.
    """

    cond_cov = 'cond_cov'
    R"""Shape ``(k, k, m)``.

    Posterior mean of `PredictKind.cond_cov_samples`.

    .. math::
        \bar \Sigma
    """

    cond_var = 'cond_var'
    """Shape ``(k, m)``.

    The diagonal of `PredictKind.cond_cov`.
    """

    cond_sdev = 'cond_sdev'
    """Shape ``(k, m)``.

    The square root of `PredictKind.cond_var`, which differs from the
    posterior mean of `PredictKind.cond_sdev_samples`.
    """

    outcome_samples = 'outcome_samples'
    """Shape ``(ndpost, k, m)``.

    Draws of the outcome from its conditional distribution in each posterior
    sample, i.e., a sample of the posterior predictive distribution. Requires
    `key`.
    """

    outcome_cov = 'outcome_cov'
    R"""Shape ``(k, k, m)``.

    Covariance of the posterior predictive distribution of the outcome, the
    sum of `PredictKind.cond_cov` and `PredictKind.mean_cov` by the law of
    total covariance.

    .. math::
        \bar \Sigma
        + \frac1S \sum_{s=1}^S (\mu_s - \bar \mu) (\mu_s - \bar \mu)^T
    """

    outcome_var = 'outcome_var'
    R"""Shape ``(k, m)``.

    The diagonal of `PredictKind.outcome_cov`. On binary components, it's
    :math:`\bar \mu (1 - \bar \mu)`.
    """

    outcome_sdev = 'outcome_sdev'
    """Shape ``(k, m)``.

    The square root of `PredictKind.outcome_var`.
    """

    outcome_interval = 'outcome_interval'
    R"""Shape ``(2, k, m)``, NaN on binary components.

    Equal-tailed interval with probability `level` of the posterior
    predictive distribution of the outcome, i.e., of the mixture of the
    conditional distributions in the posterior samples. The bounds are its
    exact quantiles, computed by root finding rather than from
    `PredictKind.outcome_samples`. ``Bart.score(..., kind='coverage')`` is the
    fraction of truths inside the interval.

    .. math::
        \left[F^{-1}\left(\frac{1 - \mathtt{level}}2\right),
        F^{-1}\left(\frac{1 + \mathtt{level}}2\right)\right], \qquad
        F(t) = \frac1S \sum_{s=1}^S \Phi\left(\frac{t - f_s}{\sigma_s}\right)

    where :math:`\sigma_s^2` is the diagonal entry of :math:`\Sigma_s`.
    """


# groups of predict kinds
LATENT_PREDICTIONS = (
    PredictKind.latent_samples,
    PredictKind.latent_mean,
    PredictKind.latent_cov,
    PredictKind.latent_var,
    PredictKind.latent_sdev,
    PredictKind.latent_interval,
)
MEAN_PREDICTIONS = (
    PredictKind.mean_samples,
    PredictKind.mean,
    PredictKind.mean_cov,
    PredictKind.mean_var,
    PredictKind.mean_sdev,
    PredictKind.mean_interval,
)
COV_PREDICTIONS = (
    PredictKind.latent_cov,
    PredictKind.mean_cov,
    PredictKind.cond_cov_samples,
    PredictKind.cond_cov,
    PredictKind.outcome_cov,
)
INTERVAL_PREDICTIONS = (
    PredictKind.latent_interval,
    PredictKind.mean_interval,
    PredictKind.outcome_interval,
)

# shapes of the outputs of `Bart.predict`, and of the multivariate layout with
# k = 1 used internally for univariate outcomes
MultivariatePrediction = (
    Float32[Array, 'k m']
    | Float32[Array, 'k k m']
    | Float32[Array, 'ndpost k m']
    | Float32[Array, 'ndpost k k m']
    | Float32[Array, '2 k m']
)
Prediction = (
    Float32[Array, ' m']
    | Float32[Array, 'ndpost m']
    | Float32[Array, '2 m']
    | MultivariatePrediction
)


class ScoreKind(Enum):
    R"""Kind of score computed by `Bart.score`.

    The shapes are for multivariate outcomes with ``k`` components, at ``m``
    test points, with ``ndpost = num_chains * n_save`` posterior samples. For
    univariate outcomes, drop the ``k`` axis. The kinds ``loglik``, ``lpd``,
    ``mlpd``, and ``logloss`` are available only for univariate outcomes, use
    their ``_joint`` or ``_marginal`` variants for multivariate outcomes. The
    kinds based on the density of the outcome (``loglik*``, ``lpd*``,
    ``mlpd*``, ``logloss``) and ``brier`` require ``target='outcome'``.

    In the formulas, :math:`s = 1, \ldots, S` indexes the posterior samples,
    :math:`i = 1, \ldots, m` the test points, and :math:`j = 1, \ldots, k` the
    outcome components (dropped if univariate). :math:`y_{ji}` is `truth`,
    :math:`p_s` the density of the outcome given the parameters in sample
    :math:`s` (the probability for binary components), :math:`F_{ji}` the
    cumulative distribution function (cdf) of the posterior of the `target`,
    and :math:`[\cdot]` is 1 if the condition holds and 0 otherwise. The
    expectations over the posterior are exact averages over the samples.

    For the outcome, :math:`F_{ji}` is the posterior predictive, the mixture of
    the distributions of the outcome given the parameters in the samples. For
    the mean and the latent, it's the empirical cdf interpolation defined as the
    inverse of ``numpy.quantile(..., method='hazen')``.
    """

    loglik = 'loglik'
    R"""Range (-∞, ∞), or (-∞, 0] for a binary outcome, higher is better, shape
    ``(ndpost, m)``. Univariate only.

    Log likelihood of each test point under each posterior sample.

    .. math::
        \log p_s(y_i)
    """

    loglik_joint = 'loglik_joint'
    R"""Range (-∞, ∞), or (-∞, 0] if all outcome components are binary, higher
    is better, shape
    ``(ndpost, m)``.

    `ScoreKind.loglik` with the density joint across the outcome components.

    .. math::
        \log p_s(y_{1i}, \ldots, y_{ki})
    """

    loglik_marginal = 'loglik_marginal'
    R"""Range (-∞, ∞), or (-∞, 0] on binary components, higher is better,
    shape ``(ndpost, k, m)``.

    `ScoreKind.loglik` with the marginal density of each outcome component.
    The marginalization is over the other components, given the parameters,
    so this is not the marginal likelihood of Bayesian model comparison.

    .. math::
        \log p_s(y_{ji})
    """

    lpd = 'lpd'
    R"""Range (-∞, ∞), or (-∞, 0] for a binary outcome, higher is better, shape
    ``(m,)``. Univariate only.

    Log predictive density of each test point, i.e., the log of the posterior
    mean of the likelihood.

    .. math::
        \log \frac1S \sum_{s=1}^S p_s(y_i)
    """

    lpd_joint = 'lpd_joint'
    R"""Range (-∞, ∞), or (-∞, 0] if all outcome components are binary, higher
    is better, shape
    ``(m,)``.

    `ScoreKind.lpd` with the density joint across the outcome components.

    .. math::
        \log \frac1S \sum_{s=1}^S p_s(y_{1i}, \ldots, y_{ki})
    """

    lpd_marginal = 'lpd_marginal'
    R"""Range (-∞, ∞), or (-∞, 0] on binary components, higher is better,
    shape ``(k, m)``.

    `ScoreKind.lpd` with the marginal density of each outcome component, see
    `ScoreKind.loglik_marginal`.

    .. math::
        \log \frac1S \sum_{s=1}^S p_s(y_{ji})
    """

    mlpd = 'mlpd'
    R"""Range (-∞, ∞), or (-∞, 0] for a binary outcome, higher is better,
    scalar. Univariate only.

    Mean log predictive density, the average of `ScoreKind.lpd` over the test
    points.

    .. math::
        \frac1m \sum_{i=1}^m \log \frac1S \sum_{s=1}^S p_s(y_i)
    """

    mlpd_joint = 'mlpd_joint'
    R"""Range (-∞, ∞), or (-∞, 0] if all outcome components are binary, higher
    is better, scalar.

    Average of `ScoreKind.lpd_joint` over the test points.

    .. math::
        \frac1m \sum_{i=1}^m \log \frac1S \sum_{s=1}^S
        p_s(y_{1i}, \ldots, y_{ki})
    """

    mlpd_marginal = 'mlpd_marginal'
    R"""Range (-∞, ∞), or (-∞, 0] on binary components, higher is better,
    shape ``(k,)``.

    Average of `ScoreKind.lpd_marginal` over the test points.

    .. math::
        \frac1m \sum_{i=1}^m \log \frac1S \sum_{s=1}^S p_s(y_{ji})
    """

    logloss = 'logloss'
    R"""Range [0, ∞), lower is better, scalar. Univariate binary only.

    Log loss, or cross-entropy, of the predicted probabilities
    ``predict(kind='mean')``. It's the negative of `ScoreKind.mlpd`.

    .. math::
        -\frac1m \sum_{i=1}^m
        \left(y_i \log \hat p_i + (1 - y_i) \log(1 - \hat p_i)\right),
        \qquad \hat p_i = \frac1S \sum_{s=1}^S p_s(y_i = 1)
    """

    mse = 'mse'
    R"""Range [0, ∞), lower is better, shape ``(k,)``.

    Mean squared error of the posterior mean of the `target`, which is
    ``predict(kind='mean')`` with ``target='outcome'`` or ``'mean'``.

    .. math::
        \frac1m \sum_{i=1}^m \left(y_{ji} - \hat y_{ji}\right)^2,
        \qquad \hat y_{ji} = \int t \,\mathrm dF_{ji}(t)
    """

    rmse = 'rmse'
    R"""Range [0, ∞), lower is better, shape ``(k,)``.

    Square root of `ScoreKind.mse`.

    .. math::
        \sqrt{\frac1m \sum_{i=1}^m \left(y_{ji} - \hat y_{ji}\right)^2}
    """

    r2 = 'r2'
    R"""Range (-∞, 1], higher is better, shape ``(k,)``.

    Coefficient of determination, the fraction of the variance of `truth`
    across the test points explained by the posterior mean of the `target`,
    with :math:`\hat y_{ji}` as in `ScoreKind.mse`.

    .. math::
        1 - \frac{\sum_{i=1}^m (y_{ji} - \hat y_{ji})^2}
        {\sum_{i=1}^m (y_{ji} - \bar y_j)^2},
        \qquad \bar y_j = \frac1m \sum_{i=1}^m y_{ji}
    """

    brier = 'brier'
    R"""Range [0, 1], lower is better, shape ``(k,)``, NaN on continuous
    components.

    Brier score, the `ScoreKind.mse` of the predicted probabilities of the
    binary components.

    .. math::
        \frac1m \sum_{i=1}^m \left(y_{ji} - \hat p_{ji}\right)^2,
        \qquad \hat p_{ji} = \frac1S \sum_{s=1}^S p_s(y_{ji} = 1)
    """

    crps = 'crps'
    R"""Range [0, ∞), lower is better, shape ``(k,)``.

    Continuous ranked probability score, the integrated squared difference
    between the cumulative distribution function of the posterior of the
    `target` and a step at `truth`, averaged over the test points. With
    ``target='outcome'``, it equals `ScoreKind.brier` on binary components,
    and its cost is quadratic in the number of posterior samples. With
    ``target='mean'`` or ``'latent'``, :math:`F_{ji}` is the plain empirical
    distribution of the samples, without interpolation.

    .. math::
        \frac1m \sum_{i=1}^m \int_{-\infty}^\infty \mathrm dt
        \left(F_{ji}(t) - [t \ge y_{ji}]\right)^2
    """

    pit = 'pit'
    R"""Range [0, 1], ideally uniform across the test points, shape ``(k, m)``,
    NaN on binary components with ``target='outcome'``.

    Probability integral transform, the cumulative distribution function of
    the posterior of the `target` evaluated at `truth`. If the posterior is
    calibrated, it's uniformly distributed across the test points.

    .. math::
        F_{ji}(y_{ji})
    """

    coverage = 'coverage'
    R"""Range [0, 1], ideally equal to `level`, shape ``(k,)``, NaN on binary
    components with ``target='outcome'``.

    Fraction of test points where `truth` lies in the equal-tailed interval
    of the posterior of the `target` with probability `level`, i.e., between
    its quantiles at ``(1 - level) / 2`` and ``(1 + level) / 2``.

    .. math::
        \frac1m \sum_{i=1}^m \left[
        F_{ji}^{-1}\left(\frac{1 - \mathtt{level}}2\right) \le y_{ji} \le
        F_{ji}^{-1}\left(\frac{1 + \mathtt{level}}2\right) \right]
    """


class ScoreTarget(Enum):
    """Quantity scored by `Bart.score`, of which `truth` is the true value."""

    outcome = 'outcome'
    """The outcome, with its posterior predictive distribution, the
    distribution of `PredictKind.outcome_samples`. On binary components,
    `truth` is cast to boolean like `y_train`."""

    mean = 'mean'
    """The conditional mean of the outcome, which is the probability of 1 on
    binary components, with the distribution of the samples
    `PredictKind.mean_samples` defined in `ScoreKind`."""

    latent = 'latent'
    """The latent sum of trees, with the distribution of the samples
    `PredictKind.latent_samples` defined in `ScoreKind`."""


# groups of score kinds
DENSITY_KINDS = (
    ScoreKind.loglik,
    ScoreKind.loglik_joint,
    ScoreKind.loglik_marginal,
    ScoreKind.lpd,
    ScoreKind.lpd_joint,
    ScoreKind.lpd_marginal,
    ScoreKind.mlpd,
    ScoreKind.mlpd_joint,
    ScoreKind.mlpd_marginal,
    ScoreKind.logloss,
)
JOINT_KINDS = (ScoreKind.loglik_joint, ScoreKind.lpd_joint, ScoreKind.mlpd_joint)
UNIVARIATE_KINDS = (ScoreKind.loglik, ScoreKind.lpd, ScoreKind.mlpd, ScoreKind.logloss)


@runtime_checkable
class DataFrame(Protocol):
    """DataFrame duck-type for `Bart`."""

    @property
    def columns(self) -> Collection[str]:
        """The names of the columns."""
        ...

    def to_numpy(self) -> Shaped[ndarray, '*shape']:
        """Convert the dataframe to a 2d numpy array with columns on the second axis."""
        ...


@runtime_checkable
class Series(Protocol):
    """Series duck-type for `Bart`."""

    @property
    def name(self) -> Hashable:
        """The name of the series."""
        ...

    def to_numpy(self) -> Shaped[ndarray, '*shape']:
        """Convert the series to a 1d numpy array."""
        ...


class SparseConfig(Module):
    R"""
    Configuration of a sparsity-inducing variable selection prior.

    This is the prior of [1]_. Pass an instance to the `sparse` argument of
    `Bart` to activate variable selection on the predictors. The prior on the
    choice of predictor for each decision rule is

    .. math::
        (s_1, \ldots, s_p) \sim
        \operatorname{Dirichlet}(\mathtt{theta}/p, \ldots, \mathtt{theta}/p),

    where p counts only the predictors with decision rules, as the others are
    ignored (see the `rm_const` argument of `Bart`). If `theta` is not
    specified, it's a priori distributed according to

    .. math::
        \frac{\mathtt{theta}}{\mathtt{theta} + \mathtt{rho}} \sim
        \operatorname{Beta}(\mathtt{a}, \mathtt{b}).

    References
    ----------
    .. [1] Linero, Antonio R. (2018). “Bayesian Regression Trees for
       High-Dimensional Prediction and Variable Selection”. In: Journal of the
       American Statistical Association 113.522, pp. 626-636.
    """

    theta: FloatLike | None = None
    """Concentration of the Dirichlet prior. If not specified, it is sampled
    from a Beta prior parametrized by `a`, `b` and `rho`. If set directly, it
    should be in the ballpark of the predictor count p or lower."""

    a: FloatLike = 0.5
    """Shape parameter of the Beta prior on ``theta / (theta + rho)``."""

    b: FloatLike = 1.0
    """Shape parameter of the Beta prior on ``theta / (theta + rho)``."""

    rho: FloatLike | None = None
    """Scale of the Beta prior on `theta`. If not specified, set to the number
    of predictors p. Lower values prefer more sparsity."""

    augment: bool = field(static=True, default=True)
    """Whether to account exactly for the decision rules forbidden by the
    ancestors of each node when updating the variable selection probabilities,
    using data augmentation. On by default. Setting it to `False` ignores the
    forbidden rules, which is faster but only approximate. This matters most
    with few predictors with few cutpoints each, where the same predictor
    cannot be re-used down a branch."""

    enabled: bool = field(static=True, default=True)
    """Whether variable selection is active."""


@serializable
class Bart(Module):
    R"""
    Nonparametric regression with Bayesian Additive Regression Trees (BART).

    Regress `y_train` on `x_train` with a latent mean function represented as
    a sum of decision trees [2]_. The inference is carried out by sampling the
    posterior distribution of the tree ensemble with an MCMC.

    Parameters
    ----------
    x_train
        The training predictors. Missing values are not supported: NaN raises
        an error.
    y_train
        The training responses. For univariate regression, a 1D array of shape
        `(n,)`. For multivariate regression, a 2D array of shape `(k, n)` where
        `k` is the number of response components, as introduced in [3]_. For
        binary regression, the convention is that non-zero values mean 1, zero
        mean 0, like booleans.
    outcome_type
        The type of regression. ``'continuous'`` for continuous regression,
        ``'binary'`` for binary regression with probit link. For multivariate
        regression, a scalar value applies to all components; alternatively, a
        sequence of per-component types (e.g., ``['binary', 'continuous']``)
        specifies mixed outcome types. Binary components in multivariate
        outcomes follow the multivariate probit BART formulation of [4]_.
    sparse
        A `SparseConfig` for the sparsity-inducing variable selection prior of
        [1]_. Disabled by default; pass a `SparseConfig` to enable it.
    varprob
        The probability distribution over the `p` predictors for choosing a
        predictor to split on in a decision node a priori. It does not need to
        be normalized to sum to 1. A zero excludes a predictor. If not
        specified, use a uniform distribution. If `sparse` is enabled, this is
        only the initial value for the MCMC, and must be > 0.
    binner
        A callable that, given the training predictors and a random key,
        returns a `~bartz.prepcovars.Binner` instance. The default is
        `~bartz.prepcovars.UniqueQuantileBinner`, which places cutpoints at
        the quantiles of each predictor. Other built-in options are
        `~bartz.prepcovars.RangeEvenBinner` (evenly-spaced cutpoints over the
        observed range) and `~bartz.prepcovars.GivenSplitsBinner` (R BART
        ``xinfo`` format). To pass options, use `functools.partial`, e.g.
        ``binner=partial(UniqueQuantileBinner, max_bins=128)``.
    rm_const
        How to treat predictors with no associated decision rules (i.e., there
        are no available cutpoints for that predictor). If `True` (default),
        they are ignored. If `False`, an error is raised if there are any,
        apart from those excluded by `varprob`.
    sigma_df
        The degrees of freedom of the prior on the error precision. For
        multivariate regression with `k` components, the Wishart degrees of
        freedom are set to ``sigma_df + k - 1``, such that each marginal error
        variance keeps ``sigma_df`` degrees of freedom; the same holds when the
        error covariance is restricted to diagonal.
    sigma_scale
        Sets the scale of the prior on the error precision. If 'auto'
        (default), the prior is scaled so that the prior harmonic mean of the
        error variance is ``var(y_train)``, where with `error_scale` the
        variance is a precision-weighted one that estimates the error variance
        at unit error scale. Otherwise, ``square(sigma_scale)`` is the prior
        harmonic mean of the error variance. For multivariate regression this
        applies to the marginal variance of each component, whatever `k`, and
        a scalar is broadcast to all components. For mixed outcome types,
        binary components are ignored.
    sigma_init
        The initial value of the error standard deviation in the MCMC. If
        'auto' (default), the initial error precision is set to ``diag(1 /
        var(y_train))``, with the same precision-weighted variance as
        `sigma_scale` when `error_scale` is given. Otherwise, the initial
        precision is ``diag(1 / square(sigma_init))``; for multivariate
        regression a scalar is broadcast to all components. For mixed outcome
        types, binary components are ignored.
    k
        The inverse scale of the prior standard deviation on the latent mean
        function, relative to half the observed range of `y_train`. If `y_train`
        has less than two elements, `k` is ignored and the scale is set to 1.
    power
    base
        Parameters of the prior on tree node generation. The probability that a
        node at depth `d` (0-based) is non-terminal is ``base / (1 + d) **
        power``.
    tau_num
        The numerator in the expression that determines the prior standard
        deviation of leaves. If not specified, default to ``(max(y_train) -
        min(y_train)) / 2`` (or 1 if `y_train` has less than two elements) for
        continuous regression, and 3 for binary regression. For multivariate
        regression, the range is computed per component. For mixed outcome
        types, each component uses the default for its type.
    sigma_mu_df
        If specified, the prior precision of the leaves is sampled in the MCMC
        instead of being held fixed. The prior is Wishart (Gamma in the
        univariate case) with ``sigma_mu_df + k - 1`` degrees of freedom for
        `k` outcome components, such that each marginal leaf variance keeps
        ``sigma_mu_df`` degrees of freedom, like `sigma_df`. The prior harmonic
        mean of each marginal leaf variance, which is also its initial value,
        is the fixed value otherwise set by `tau_num` and the `k` argument (the
        leaf scale, not the number of components).
    offset
        The prior mean of the latent mean function. If not specified, it is set
        to the mean of `y_train` for continuous regression, and to
        ``Phi^-1(mean(y_train != 0))`` for binary regression. If `y_train` is
        empty, `offset` is set to 0. With binary regression, if `y_train` is
        all zero or all non-zero, it is set to ``Phi^-1(1/(n+1))`` or
        ``Phi^-1(n/(n+1))``, respectively. For multivariate regression, can be
        a scalar (broadcast to all components) or a `(k,)` vector. If not
        specified, it is set to the per-component mean of `y_train`. For mixed
        outcome types, each component uses the default for its type.
    error_scale
        Coefficients that rescale the error standard deviation on each
        datapoint ("w" in BART3). Not specifying `error_scale` is equivalent to
        setting it to 1 for all datapoints. Shape ``(n,)`` applies the same
        scalar scale to every outcome component; for multivariate regression,
        ``(k, n)`` instead supplies a per-component scale per datapoint.
        Supported with binary (probit) outcomes, where it scales the latent
        error so the success probability is ``Phi(latent / error_scale)``,
        including the binary components of a mixed regression.
    missing
        Boolean mask with the same shape as `y_train`; `True` marks entries
        to be ignored by the MCMC. The values of `y_train` at masked
        positions are ignored and may be anything, even non-finite. If 2-D,
        the error covariance must be diagonal.
    num_trees
        The number of trees used to represent the latent mean function.
    n_save
        The number of MCMC samples to save, after burn-in, per chain. The
        total trace length across all chains is ``num_chains * n_save``.
    n_burn
        The number of initial MCMC samples to discard as burn-in. This number
        of samples is discarded from each chain.
    n_skip
        The thinning factor for the MCMC samples, after burn-in.
    printevery
        The number of iterations (including thinned-away ones) between each log
        line. Set to `None` to disable progress reporting entirely (this ignores
        `pbar`). ^C interrupts the MCMC only every `printevery` iterations, so
        with reporting disabled it's impossible to kill the MCMC conveniently.
    pbar
        If `True`, show a `tqdm` progress bar instead of printing log lines. The
        bar advances every iteration and refreshes the acceptance statistics
        every `printevery` iterations. Ignored if `printevery` is `None`.
    num_chains
        The number of independent Markov chains to run.

        The difference between ``num_chains=None`` and ``num_chains=1`` is that
        in the latter case in the object attributes and some methods there will
        be an explicit chain axis of size 1.
    num_chain_devices
        The number of devices to spread the chains across. Must be a divisor of
        `num_chains`. Each device will run a fraction of the chains. If 'auto'
        (default), use as many of the available devices (all the devices of
        the platform, or the `devices` list if set) as possible, leaving room
        for `num_data_devices`. On cpu, where jax devices are virtual, the
        number of available cores is the limit, and a warning suggests
        creating more devices if there are not enough.
    num_data_devices
        The number of devices to split datapoints across. Must be a divisor of
        `n`. This is useful only with very high `n`, about > 1000_000. `predict`
        parallelizes across the same devices, splitting the test points; the
        number of test points must be a multiple of `num_data_devices` as well.

        If both num_chain_devices and num_data_devices are specified, the total
        number of devices used is the product of the two.
    devices
        One or more devices used to run the MCMC on. If not specified, the
        computation will follow the placement of the input arrays. If a list of
        devices, this argument can be longer than the number of devices needed.
    seed
        The seed for the random number generator.
    maxdepth
        The maximum depth of the trees, with the root at depth 0: a tree has at
        most ``2 ** maxdepth`` leaves.
    precompute_predict_train
        If `True`, compute the predictions at the training points during the
        MCMC. Off by default; makes ``predict('train', ...)`` faster at the cost
        of more memory.
    init_kw
        Additional arguments passed to `bartz.mcmcstep.init`.
    run_mcmc_kw
        Additional arguments passed to `bartz.mcmcloop.run_mcmc`.

    Notes
    -----
    On gpu, the leaves of the trees are stored in float16 (see the
    ``leaf_dtype`` argument of `bartz.mcmcstep.init`), which limits the
    signal-to-noise ratio of the fit to less than about 1000, a limit that
    should always hold in realistic usage.

    bartz computes in 32 bit, and raises an error if ``jax_enable_x64`` is set
    or if passed 64-bit jax arrays. numpy arrays are converted to 32 bit.

    References
    ----------
    .. [1] Linero, Antonio R. (2018). “Bayesian Regression Trees for
       High-Dimensional Prediction and Variable Selection”. In: Journal of the
       American Statistical Association 113.522, pp. 626-636.
    .. [2] Hugh A. Chipman, Edward I. George, Robert E. McCulloch "BART:
       Bayesian additive regression trees," The Annals of Applied Statistics,
       Ann. Appl. Stat. 4(1), 266-298, (March 2010).
    .. [3] Um, Seungha, Antonio R. Linero, Debajyoti Sinha, and Dipankar
       Bandyopadhyay (2023). "Bayesian additive regression trees for
       multivariate skewed responses". In: Statistics in Medicine 42.3,
       pp. 246-263.
    .. [4] Goh, Yong Chen, Wuu Kuang Soh, Andrew C. Parnell, and Keefe
       Murphy (2024). "Joint Models for Handling Non-Ignorable Missing
       Data using Bayesian Additive Regression Trees: Application to
       Leaf Photosynthetic Traits Data". arXiv:2412.14946 [stat.ME].

    """

    _main_trace: MainTrace
    _burnin_trace: BurninTrace
    _mcmc_state: State
    _mcmc_callback: Callback | None
    _binner: Binner
    # WORKAROUND(jax<0.9.1): use `jax.tree.static` instead of `field(static=True)`
    _x_train_fmt: Any = field(static=True)
    _device: Device | None = field(static=True)

    @forbid_x64
    def __init__(
        self,
        x_train: Real[ArrayLike, 'p n'] | DataFrame,
        y_train: Float32[ArrayLike, ' n']
        | Float32[ArrayLike, 'k n']
        | Series
        | DataFrame,
        *,
        outcome_type: OutcomeType | str | Sequence[OutcomeType | str] = 'continuous',
        sparse: SparseConfig = SparseConfig(enabled=False),
        varprob: Float[ArrayLike, ' p'] | None = None,
        binner: BinnerFactory = UniqueQuantileBinner,
        rm_const: bool = True,
        sigma_df: FloatLike = 3.0,
        sigma_scale: FloatLike | Float[ArrayLike, ' k'] | Literal['auto'] = 'auto',
        sigma_init: FloatLike | Float[ArrayLike, ' k'] | Literal['auto'] = 'auto',
        k: FloatLike = 2.0,
        power: FloatLike = 2.0,
        base: FloatLike = 0.95,
        tau_num: FloatLike | None = None,
        sigma_mu_df: FloatLike | None = None,
        offset: FloatLike | Float[ArrayLike, ' k'] | None = None,
        error_scale: Float[ArrayLike, ' n']
        | Float[ArrayLike, 'k n']
        | Series
        | DataFrame
        | None = None,
        missing: Bool[ArrayLike, ' n']
        | Bool[ArrayLike, 'k n']
        | Series
        | DataFrame
        | None = None,
        num_trees: int = 200,
        n_save: int = 1000,
        n_burn: int = 1000,
        n_skip: int = 1,
        printevery: int | None = 100,
        pbar: bool = True,
        num_chains: int | None = 4,
        num_chain_devices: int | None | Literal['auto'] = 'auto',
        num_data_devices: int | None = None,
        devices: Literal['cpu', 'gpu'] | Device | Sequence[Device] | None = None,
        seed: int | Key[Array, ''] = 0,
        maxdepth: int = 5,
        precompute_predict_train: bool = False,
        init_kw: Mapping = MappingProxyType({}),
        run_mcmc_kw: Mapping = MappingProxyType({}),
    ) -> None:
        # check data and put it in the right format
        x_train, x_train_fmt = _process_predictor_input(x_train)
        raise_if_nan(start_nan_check(x_train))
        y_train = _process_response_input(y_train)
        check_length(y_train, 'y_train', x_train, 'x_train')

        if error_scale is not None:
            # `error_scale` is donated downstream as `init`'s `error_scale`, which
            # keeps it (sharded) as `State.error_scale` for prediction
            error_scale = _process_response_input(error_scale)
            check_length(error_scale, 'error_scale', x_train, 'x_train')

        if missing is not None:
            missing = _process_response_input(missing, dtype=jnp.bool_)
            check_length(missing, 'missing', x_train, 'x_train')

        # check data types are correct for continuous/binary/multivariate regression
        outcome_type, binary_mask = _check_type_settings(
            y_train, outcome_type, error_scale
        )

        # process "standardization" settings
        offset = _process_offset_settings(
            y_train,
            binary_mask,
            missing,
            None if offset is None else jnp.asarray(offset, jnp.float32),
        )
        sum_trees_prior_cov_inv = _process_leaf_variance_settings(
            y_train,
            binary_mask,
            missing,
            k=jnp.asarray(k, jnp.float32),
            tau_num=None if tau_num is None else jnp.asarray(tau_num, jnp.float32),
            sigma_mu_df=None
            if sigma_mu_df is None
            else jnp.asarray(sigma_mu_df, jnp.float32),
        )
        error_cov_inv = _process_error_variance_settings(
            y_train,
            binary_mask,
            missing,
            outcome_type=outcome_type,
            sigma_df=sigma_df,
            sigma_scale=sigma_scale,
            sigma_init=sigma_init,
            error_scale=error_scale,
        )

        check_augment_depth(sparse, maxdepth, x_train.shape[0])

        # split the user-provided seed into an mcmc key and a binner key
        if not is_key(seed):
            seed = random.key(seed)
        keys = split(seed)

        # construct the binner and bin x_train
        binner_obj = binner(x_train, key=keys.pop())
        x_train = binner_obj.bin(x_train)
        # copy max_split because `mcmcstep.init` donates it
        max_split = jnp.array(binner_obj.max_split)

        warn_byte_boundaries(x_train, max_split, maxdepth)

        # setup and run mcmc
        initial_state, mcmc_key, device, check_platform = _setup_mcmc(
            keys.pop(),
            x_train,
            y_train,
            outcome_type=outcome_type,
            offset=offset,
            error_scale=error_scale,
            missing=missing,
            max_split=max_split,
            sum_trees_prior_cov_inv=sum_trees_prior_cov_inv,
            error_cov_inv=error_cov_inv,
            power=power,
            base=base,
            maxdepth=maxdepth,
            num_trees=num_trees,
            init_kw=init_kw,
            rm_const=rm_const,
            sparse=sparse,
            varprob=varprob,
            num_chains=num_chains,
            num_chain_devices=num_chain_devices,
            num_data_devices=num_data_devices,
            devices=devices,
            n_burn=n_burn,
        )
        result = _run_mcmc(
            mcmc_key,
            initial_state,
            n_save,
            n_burn=n_burn,
            n_skip=n_skip,
            printevery=printevery,
            pbar=pbar,
            precompute_predict_train=precompute_predict_train,
            run_mcmc_kw=run_mcmc_kw,
            check_platform=check_platform,
        )

        # set private attributes
        self._main_trace = result.main_trace
        self._burnin_trace = result.burnin_trace
        self._mcmc_state = result.final_state
        self._mcmc_callback = result.final_callback
        self._binner = binner_obj
        self._x_train_fmt = x_train_fmt
        self._device = device

    @forbid_x64
    def predict(
        self,
        x_test: Real[ArrayLike, 'p m'] | DataFrame | Literal['train'],
        *,
        kind: PredictKind | str = 'mean',
        key: Key[Array, ''] | None = None,
        level: FloatLike | None = None,
        error_scale: Float[ArrayLike, ' m']
        | Float[ArrayLike, 'k m']
        | Series
        | DataFrame
        | None = None,
    ) -> Prediction:
        """
        Compute predictions at `x_test`.

        Parameters
        ----------
        x_test
            The test predictors, or the string ``'train'`` to compute
            predictions on the training data. Missing values are not supported:
            NaN raises an error.
        kind
            The kind of output. See `PredictKind` for details.
        key
            Jax random key, required when ``kind='outcome_samples'``.
        level
            The probability of the intervals with the ``*_interval`` kinds, in
            (0, 1). Required with them, and must be `None` with the other kinds.
        error_scale
            Per-observation error scale. Used with the ``cond_*`` and
            ``outcome_*`` kinds, and with the ``mean*`` kinds if some outcome
            component is binary (since the success probability is
            ``Phi(latent / error_scale)``). Required when used, if the model
            was fit with `error_scale` and ``x_test`` is new data, otherwise
            must be `None`. Shape matches the shape used at fitting: ``(m,)``
            for scalar scales, ``(k, m)`` for multivariate per-component
            scales.

        Returns
        -------
        Predictions at `x_test` in the requested format.

        Raises
        ------
        ValueError
            If `x_test` contains NaN or has a different format than `x_train`,
            or if `level` or `error_scale` are specified when they should be
            `None` or vice versa, or if `error_scale` does not match the
            datapoints of `x_test`, or if the model splits datapoints across
            devices (`num_data_devices`) and the number of test points is not a
            multiple of the number of data devices.

        Notes
        -----
        If the model splits datapoints across devices (`num_data_devices`),
        the test points and the returned predictions are split the same way.
        """
        # parse arguments
        kind = PredictKind(kind)
        if kind is PredictKind.outcome_samples and key is None:
            msg = '`key` not specified'
            raise ValueError(msg)
        setting = f'kind={kind.value!r}'
        level = check_level(level, used=kind in INTERVAL_PREDICTIONS, setting=setting)
        error_scale = self._process_error_scale_test(
            x_test, error_scale, basis=kind, setting=setting
        )
        x_test_is_train = isinstance(x_test, str) and x_test == 'train'
        has_binary = self._mcmc_state.z is not None
        nan_filled = kind is PredictKind.outcome_interval and has_binary

        # use the predictions precomputed during the MCMC, if available
        if x_test_is_train and isinstance(self._main_trace, MainTraceWithTrainPred):
            with allow_nans(nan_filled):
                return predict_train(
                    key,
                    self._main_trace,
                    error_scale=error_scale,
                    binary_indices=self._mcmc_state.binary_indices,
                    has_binary=has_binary,
                    kind=kind,
                    level=level,
                )

        # new test set, or no precomputed train set predictions
        else:
            x_test, x_test_has_nan = self._process_x_test(x_test, error_scale)

            # place new test data on the devices of the model; the training data
            # is already in place
            if not x_test_is_train:
                x_test, error_scale = self._device_put_test(x_test, error_scale)

            # invoke jitted implementation
            with allow_nans(nan_filled):
                out = predict(
                    key,
                    self._main_trace,
                    x_test,
                    error_scale=error_scale,
                    binary_indices=self._mcmc_state.binary_indices,
                    has_binary=has_binary,
                    kind=kind,
                    level=level,
                    # the test points are sharded over the mesh 'data' axis (when
                    # there is one): the training data at `init`, new test data by
                    # `_device_put_test`. `evaluate_trace` can't detect this on its
                    # own at trace time, so declare it.
                    test_points='shard_and_autobatch',
                )

            # wait for the NaN check only now, to overlap it with dispatching
            raise_if_nan(x_test_has_nan)

            return out

    @forbid_x64
    def score(
        self,
        x_test: Real[ArrayLike, 'p m'] | DataFrame | Literal['train'],
        truth: Float32[ArrayLike, ' m']
        | Float32[ArrayLike, 'k m']
        | Series
        | DataFrame,
        *,
        kind: ScoreKind | str,
        target: ScoreTarget | str = 'outcome',
        level: FloatLike | None = None,
        error_scale: Float[ArrayLike, ' m']
        | Float[ArrayLike, 'k m']
        | Series
        | DataFrame
        | None = None,
    ) -> (
        Float32[Array, '']
        | Float32[Array, ' k']
        | Float32[Array, ' m']
        | Float32[Array, 'k m']
        | Float32[Array, 'ndpost m']
        | Float32[Array, 'ndpost k m']
    ):
        """
        Score the predictions at `x_test` against `truth`.

        Parameters
        ----------
        x_test
            The test predictors, or the string ``'train'`` to score on the
            training data.
        truth
            The true values of `target` at the test points, in the same format
            as `y_train`. Missing values are not supported.
        kind
            The score to compute. See `ScoreKind` for details.
        target
            The quantity to score. See `ScoreTarget` for details.
        level
            The probability of the intervals with ``kind='coverage'``, in
            (0, 1). Required with it, and must be `None` with the other kinds.
        error_scale
            Per-observation error scale, in the same format as in `predict`.
            Used with ``target='outcome'``, except by ``'mse'``, ``'rmse'``,
            and ``'r2'`` if no outcome component is binary, and with
            ``target='mean'`` if some outcome component is binary. Required
            when used, if the model was fit with `error_scale` and ``x_test``
            is new data, otherwise must be `None`.

        Returns
        -------
        The score in the format of `kind`.

        Raises
        ------
        ValueError
            If `kind` does not apply to the outcome types of the model or to
            `target`, if `truth` or `error_scale` do not match the test points
            or the outcome components, or if `level` or `error_scale` are
            specified when they should be `None` or vice versa. Also, in the
            cases listed in `predict`.
        """
        kind = ScoreKind(kind)
        target = ScoreTarget(target)
        level = self._check_score_args(kind, target, level)

        error_scale = self._process_error_scale_test(
            x_test,
            error_scale,
            basis=score_basis(kind, target),
            setting=f'kind={kind.value!r} and target={target.value!r}',
        )

        # `predict` processes and validates x_test
        latent = self.predict(x_test, kind=PredictKind.latent_samples)
        _, *test_shape = latent.shape
        if error_scale is not None:
            check_length(error_scale, 'error_scale', latent, 'x_test')

        # parse `truth`
        truth = _process_response_input(truth)
        if truth.shape != tuple(test_shape):
            msg = f'`truth` has shape {truth.shape}, expected {tuple(test_shape)}.'
            raise ValueError(msg)

        # place the new test data on the devices of the model. With 'train',
        # `error_scale` is the array of the model, already in place, which
        # must not be donated.
        truth = self._device_put_test_array(truth)
        x_test_is_train = isinstance(x_test, str) and x_test == 'train'
        if error_scale is not None and not x_test_is_train:
            error_scale = self._device_put_test_array(error_scale)

        nan_filled = kind is ScoreKind.brier or (
            target is ScoreTarget.outcome
            and kind in (ScoreKind.pit, ScoreKind.coverage)
        )
        with allow_nans(nan_filled):
            return score(
                latent,
                self._main_trace.error_cov_inv,
                truth,
                error_scale=error_scale,
                binary_indices=self._mcmc_state.binary_indices,
                has_binary=self._mcmc_state.z is not None,
                kind=kind,
                target=target,
                level=level,
            )

    def _check_score_args(
        self, kind: ScoreKind, target: ScoreTarget, level: FloatLike | None
    ) -> Float[Array, ''] | None:
        """Raise if `kind` does not apply to the model or `target`, and check `level`."""
        has_binary = self._mcmc_state.z is not None
        all_binary = has_binary and self._mcmc_state.binary_indices is None
        univariate = self._mcmc_state.y.ndim == 1
        outcome = target is ScoreTarget.outcome

        if kind in UNIVARIATE_KINDS and not univariate:
            if kind is ScoreKind.logloss:
                alternatives = "the negative of kind='mlpd_joint' or 'mlpd_marginal'"
            else:
                alternatives = f"kind='{kind.value}_joint' or '{kind.value}_marginal'"
            msg = (
                f'kind={kind.value!r} is ambiguous with multivariate outcomes,'
                f' use {alternatives}'
            )
            raise ValueError(msg)
        if kind is ScoreKind.logloss and not all_binary:
            msg = "kind='logloss' requires a binary outcome"
            raise ValueError(msg)
        if kind is ScoreKind.brier and not has_binary:
            msg = "kind='brier' requires binary outcome components"
            raise ValueError(msg)
        if (kind in DENSITY_KINDS or kind is ScoreKind.brier) and not outcome:
            msg = f"kind={kind.value!r} requires target='outcome'"
            raise ValueError(msg)
        if kind in (ScoreKind.pit, ScoreKind.coverage) and outcome and all_binary:
            msg = (
                f"kind={kind.value!r} with target='outcome' requires continuous"
                ' outcome components'
            )
            raise ValueError(msg)

        used = kind is ScoreKind.coverage
        return check_level(level, used=used, setting=f'kind={kind.value!r}')

    def _drop_device_info(self) -> 'Bart':
        """Return a copy of the model without device placement metadata.

        Clear the meshes in the MCMC state config and in the traces, and the
        explicitly requested device. Only this static metadata is dropped: the
        arrays keep their actual placement.
        """
        config = replace(self._mcmc_state.config, mesh=None)
        main_trace = replace(self._main_trace, mesh=None)
        burnin_trace = replace(self._burnin_trace, mesh=None)
        obj = tree_at(
            lambda b: (b._mcmc_state.config, b._main_trace, b._burnin_trace),  # noqa: SLF001
            self,
            (config, main_trace, burnin_trace),
        )
        # `_device` is a static field, out of `tree_at`'s reach, so modify the
        # fresh copy in place
        object.__setattr__(obj, '_device', None)
        return obj

    def save_npz(self, path: str | PathLike) -> None:
        """Save the fitted model to a compressed npz archive.

        Parameters
        ----------
        path
            The file to write to.

        Notes
        -----
        The archive holds the whole model, readable without pickle. The arrays
        are copied to host memory and all device/sharding placement is
        dropped; `load_npz` reconstructs a single-device model. The model may
        contain instances of custom classes, e.g., a callback passed through
        ``run_mcmc_kw``; register their classes with `bartz.npz.serializable`.

        Files written by a bartz release can be loaded by later releases, but
        not by earlier ones; files written by development versions may not be.
        """
        save_npz(path, self._drop_device_info())

    @classmethod
    def load_npz(cls, path: str | PathLike) -> 'Bart':
        """Load a model saved with `save_npz`.

        Parameters
        ----------
        path
            The file to read from.

        Returns
        -------
        The loaded model, on the default device.
        """
        return check_class(load_npz(path), cls, path)

    def dump(self, path: str | PathLike) -> None:
        """Serialize the fitted model to a file with `pickle`.

        .. deprecated:: 0.14.0
            Use `save_npz` instead.

        Parameters
        ----------
        path
            The file to write to.

        Notes
        -----
        Intended for short-term storage (e.g. caching across processes), not
        long-term archival: the format depends on the versions of bartz, jax and
        equinox. The arrays are copied to host memory and all device/sharding
        placement is dropped; `load` reconstructs a single-device model.
        """
        warn(
            '`Bart.dump` is deprecated, use `Bart.save_npz`',
            DeprecationWarning,
            stacklevel=2,
        )
        # drop all device info (`Device` objects are not picklable), then
        # gather any sharded arrays to host (dropping their sharding); the
        # reload is single-device
        obj = self._drop_device_info()
        obj = jax.device_get(obj)
        with Path(path).open('wb') as file:
            pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | PathLike) -> 'Bart':
        """Load a model saved with `dump`.

        .. deprecated:: 0.14.0
            Use `load_npz` instead.

        Parameters
        ----------
        path
            The file to read from.

        Returns
        -------
        The deserialized model, on host memory with no device placement.

        Raises
        ------
        TypeError
            If the file does not contain a `Bart` instance.
        """
        warn(
            '`Bart.load` is deprecated, use `Bart.load_npz`',
            DeprecationWarning,
            stacklevel=2,
        )
        with Path(path).open('rb') as file:
            obj = pickle.load(file)  # noqa: S301, the user owns the file
        if not isinstance(obj, cls):
            msg = f'unpickled a {type(obj).__name__}, not a {cls.__name__}'
            raise TypeError(msg)
        return obj

    @property
    def offset(self) -> Float32[Array, ''] | Float32[Array, ' k']:
        """The prior mean of the latent mean function."""
        return self._mcmc_state.forest.offset

    @property
    def n_save(self) -> int:
        """The number of posterior samples after burn-in saved per chain."""
        *_, n_save = self._main_trace.grow_prop_count.shape
        return n_save

    @property
    def num_chains(self) -> int | None:
        """The number of chains, `None` if scalar."""
        return self._mcmc_state.num_chains()

    @property
    def ndpost(self) -> int:
        """The total number of posterior samples after burn-in across all chains."""
        return self._main_trace.grow_prop_count.size

    @property
    def num_trees(self) -> int:
        """Return the number of trees used in the model."""
        *_, num_trees, _ = self._mcmc_state.forest.split_tree.shape
        return num_trees

    @forbid_x64
    def get_latent_prec(
        self, only_continuous: bool = False
    ) -> (
        Float32[Array, ' n_burn_plus_n_save']
        | Float32[Array, 'n_burn_plus_n_save k k']
        | Float32[Array, 'num_chains n_burn_plus_n_save']
        | Float32[Array, 'num_chains n_burn_plus_n_save k k']
    ):
        """Return the posterior samples of the latent error precision matrix.

        Parameters
        ----------
        only_continuous
            If `True` and the model has mixed binary-continuous outcomes,
            return only the submatrix for the continuous components.

        Returns
        -------
        MCMC samples of the error precision matrix.

        Raises
        ------
        ValueError
             If `only_continuous` is `True` but the model has only binary
             outcomes, so there is no continuous submatrix to return.

        Notes
        -----
        This method is meant to check for convergence, so it returns the full
        MCMC trace and does not concatenate chains together. For probit
        regression, this returns the precision of the latent error term, not
        the Bernoulli precision for the binary outcome. For heteroskedastic
        regression, the returned precision is the global precision parameter,
        that would have to be divided by a squared error scale to get the
        precision on a given datapoint.
        """
        binary_indices = self._mcmc_state.binary_indices
        if (
            only_continuous
            and binary_indices is None
            and self._mcmc_state.z is not None
        ):
            msg = 'Model has only binary outcomes, so there is no continuous submatrix to return.'
            raise ValueError(msg)

        return get_latent_prec(
            self._burnin_trace,
            self._main_trace,
            binary_indices,
            only_continuous=only_continuous,
        )

    @forbid_x64
    def get_error_sdev(
        self, mean: bool = False
    ) -> (
        Float32[Array, ' ndpost']
        | Float32[Array, 'ndpost k']
        | Float32[Array, '']
        | Float32[Array, ' k']
    ):
        """Return the error standard deviation, post-burnin, chains concatenated.

        Parameters
        ----------
        mean
            If `True`, average the error covariance matrix across samples before
            taking the square root, returning a single scalar or vector instead
            of posterior samples.

        Returns
        -------
        Posterior samples (or single estimate) of the error standard deviation; NaN for binary outcomes.

        Notes
        -----
        Binary outcomes do have a standard deviation of course, but it's not
        returned by this method because that would require to evaluate
        predictions on a given X, since the Bernoulli variance is p(1-p).
        """
        # binary outcomes are filled with NaN, so disable the NaN check
        with debug_nans(False):
            return get_error_sdev(
                self._main_trace,
                self._mcmc_state.binary_indices,
                has_binary=self._mcmc_state.z is not None,
                mean=mean,
            )

    @cached_property
    @forbid_x64
    def accept(
        self,
    ) -> (
        Float32[Array, ' n_burn_plus_n_save']
        | Float32[Array, 'num_chains n_burn_plus_n_save']
    ):
        """Fraction of trees with an accepted grow or prune move at each iteration.

        Includes the burn-in iterations and does not concatenate the chains, to
        allow checking convergence. The iterations thinned away by `n_skip` are
        not recorded.
        """
        return get_accept(self._burnin_trace, self._main_trace)

    @cached_property
    @forbid_x64
    def varcount(self) -> Int32[Array, 'ndpost p']:
        """Histogram of predictor usage for decision rules in the trees."""
        p = self._mcmc_state.forest.max_split.size
        return varcount(p, self._main_trace)

    @cached_property
    @forbid_x64
    def varcount_mean(self) -> Float32[Array, ' p']:
        """Average of `varcount` across MCMC iterations."""
        return self.varcount.mean(axis=0)

    @cached_property
    @forbid_x64
    def varprob(self) -> Float32[Array, 'ndpost p']:
        """Posterior samples of the probability of choosing each predictor for a decision rule."""
        return varprob(self._mcmc_state.forest, self._main_trace)

    @cached_property
    @forbid_x64
    def varprob_mean(self) -> Float32[Array, ' p']:
        """The marginal posterior probability of each predictor being chosen for a decision rule."""
        return self.varprob.mean(axis=0)

    def _process_error_scale_test(
        self,
        x_test: Real[ArrayLike, 'p m'] | DataFrame | Literal['train'],
        error_scale: Float[ArrayLike, ' m']
        | Float[ArrayLike, 'k m']
        | Series
        | DataFrame
        | None,
        *,
        basis: PredictKind,
        setting: str,
    ) -> Float32[Array, ' m'] | Float32[Array, 'k m'] | None:
        """Validate and resolve the error scales for prediction or scoring.

        Parameters
        ----------
        x_test
            The raw (not yet processed) test predictors, or ``'train'``.
        error_scale
            User-provided per-observation error scale, or `None`.
        basis
            The kind of predictions the computation is based on.
        setting
            Description of the arguments that determine `basis`, for error
            messages.

        Returns
        -------
        The resolved error scale as a float32 array, or `None` if not applicable.

        Raises
        ------
        ValueError
            If `error_scale` is specified when it should be `None`, or missing
            when required.
        """
        x_test_is_train = isinstance(x_test, str) and x_test == 'train'
        train_error_scale = self._mcmc_state.error_scale
        has_train_error_scale = train_error_scale is not None
        # the error scales enter the distribution of the outcome given the
        # parameters, and so the mean of binary outcomes, since P(y=1) =
        # Phi(latent / scale), but not the latent
        uses_error_scale = basis not in LATENT_PREDICTIONS and (
            self._mcmc_state.z is not None or basis not in MEAN_PREDICTIONS
        )

        if not has_train_error_scale or not uses_error_scale:
            if error_scale is not None:
                if has_train_error_scale:
                    msg = (
                        f'`error_scale` must be `None` with {setting}, because'
                        ' the result does not depend on it (the error scales'
                        ' enter the distribution of the outcome, and the mean'
                        ' of binary outcomes)'
                    )
                else:
                    msg = (
                        '`error_scale` must be `None` because the model was fit'
                        ' without `error_scale`'
                    )
                raise ValueError(msg)
            return None

        if x_test_is_train:
            if error_scale is not None:
                msg = (
                    "`error_scale` must be `None` when x_test='train'"
                    ' (the training error scales are used automatically)'
                )
                raise ValueError(msg)
            return train_error_scale

        # new test data, model was fit with error scales
        if error_scale is None:
            msg = (
                '`error_scale` is required because the model was fit with'
                ' `error_scale` and x_test is new data'
            )
            raise ValueError(msg)
        error_scale_test = _process_response_input(error_scale)
        assert train_error_scale is not None  # checked above
        # the per-observation axis is checked separately, against x_test
        if error_scale_test.shape[:-1] != train_error_scale.shape[:-1]:
            msg = (
                f'`error_scale` shape mismatch with the training error scales: '
                f'got {error_scale_test.shape=}, but the leading dimensions must '
                f'match the training {train_error_scale.shape=} (only the '
                f'per-observation axis may differ).'
            )
            raise ValueError(msg)
        return error_scale_test

    def _process_x_test(
        self,
        x_test: Real[ArrayLike, 'p m'] | DataFrame | Literal['train'],
        error_scale: Float32[Array, ' m'] | Float32[Array, 'k m'] | None,
    ) -> tuple[UInt[Array, 'p m'], Bool[Array, ''] | None]:
        """Convert x_test to binned format suitable for prediction.

        Also return the pending NaN check on x_test, see `start_nan_check`.
        """
        if isinstance(x_test, str):
            if x_test != 'train':
                msg = (
                    f"x_test must be an array, a DataFrame, or 'train', got {x_test!r}"
                )
                raise ValueError(msg)
            return self._mcmc_state.X, None

        else:
            x_test, x_test_fmt = _process_predictor_input(x_test)
            has_nan = start_nan_check(x_test)
            if x_test_fmt != self._x_train_fmt:
                msg = f'Input format mismatch: {x_test_fmt=} != x_train_fmt={self._x_train_fmt!r}'
                raise ValueError(msg)
            if error_scale is not None:
                check_length(error_scale, 'error_scale', x_test, 'x_test')
            return self._binner.bin(x_test), has_nan

    def _device_put_test(
        self,
        x_test: UInt[Array, 'p m'],
        error_scale: Float32[Array, ' m'] | Float32[Array, 'k m'] | None,
    ) -> tuple[UInt[Array, 'p m'], Float32[Array, ' m'] | Float32[Array, 'k m'] | None]:
        """Place new test data on the devices of the model, see `_device_put_test_array`."""
        put = self._device_put_test_array
        return put(x_test), None if error_scale is None else put(error_scale)

    def _device_put_test_array(
        self, a: Shaped[Array, '*shape m']
    ) -> Shaped[Array, '*shape m']:
        """Place a new test array, with the observations on the last axis, on the devices of the model.

        Mirror the placement of the training data done at fit time: shard over
        the mesh if there is one (the observation axis over 'data'), else move
        to the device requested explicitly at construction, if any. The input
        is donated, so it must not be used elsewhere.
        """
        mesh = self._mcmc_state.config.mesh
        if mesh is not None:
            return device_put(
                a,
                NamedSharding(mesh, leaf_partition_spec(a.ndim, None, -1, mesh)),
                donate=True,
            )
        elif self._device is not None:
            return device_put(a, self._device, donate=True)
        else:
            return a

    def _check_trees(
        self, error: bool = False
    ) -> UInt[Array, 'num_chains n_save num_trees']:
        """Apply `bartz.grove.check_trace` to all the tree draws.

        Parameters
        ----------
        error
            If `True`, throw an error if any invalid trees are found.

        Returns
        -------
        An array where non-zero entries indicate invalid trees.

        Raises
        ------
        RuntimeError
            If `error` is `True` and any invalid trees are found.
        """
        out = check_trees(self._main_trace, self._mcmc_state.forest.max_split)
        if error:
            bad_count = jnp.count_nonzero(out).item()
            if bad_count > 0:
                msg = f'Found {bad_count} invalid trees in the MCMC trace.'
                raise RuntimeError(msg)
        return out

    def _tree_goes_bad(self) -> Bool[Array, 'num_chains n_save num_trees']:
        """Find iterations where a tree becomes invalid.

        Returns
        -------
        An array where ``(i, j, k)`` is `True` if tree `k` is invalid at iteration `j` in chain `i` but not at iteration ``j - 1``.
        """
        return tree_goes_bad(self._main_trace, self._mcmc_state.forest.max_split)

    def _check_replicated_trees(self) -> None:
        """Check that the trees are equal across data-sharded devices.

        If the data is sharded across devices, verify that the trees (which
        should be replicated) are identical on all shards.

        Raises
        ------
        RuntimeError
            If the trees differ across devices.
        """
        state = self._mcmc_state
        mesh = state.config.mesh
        if mesh is not None and 'data' in mesh.axis_names:
            # drop the data-sharded `leaf_indices` (not replicated) before the
            # cross-shard equality check; `None` is a deliberately off-type
            # placeholder, so use `tree_at`, which (unlike `dataclasses.replace`)
            # bypasses the `__init__` type checks
            replicated_forest = tree_at(lambda f: f.leaf_indices, state.forest, None)
            equal = equal_shards(
                replicated_forest, 'data', in_specs=PartitionSpec(), mesh=mesh
            )
            equal_array = jnp.stack(tree.leaves(equal))
            all_equal = jnp.all(equal_array)
            if not all_equal.item():
                msg = 'The trees differ across data-sharded devices.'
                raise RuntimeError(msg)

    def _compare_resid(
        self,
    ) -> tuple[
        Float32[Array, '*num_chains n'] | Float32[Array, '*num_chains k n'],
        Float32[Array, '*num_chains n'] | Float32[Array, '*num_chains k n'],
    ]:
        """Re-compute residuals to compare them with the updated ones.

        Returns
        -------
        resid1
            The final state of the residuals updated during the MCMC.
        resid2
            The residuals computed from the final state of the trees.
        """
        return compare_resid(self._mcmc_state)

    def _points_per_node_distr(
        self, node_type: Literal['leaf', 'leaf-parent']
    ) -> Int32[Array, '*num_chains n_save n_plus_1']:
        return points_per_node_distr_trace(
            self._mcmc_state.X, self._main_trace, node_type
        )

    def _points_per_decision_node_distr(
        self,
    ) -> Int32[Array, '*num_chains n_save n_plus_1']:
        """Histogram of number of points belonging to parent-of-leaf nodes.

        Returns
        -------
        For each chain, a matrix where each row contains a histogram of number of points.
        """
        return self._points_per_node_distr('leaf-parent')

    def _points_per_leaf_distr(self) -> Int32[Array, '*num_chains n_save n_plus_1']:
        """Histogram of number of points belonging to leaves.

        Returns
        -------
        A matrix where each row contains a histogram of number of points.
        """
        return self._points_per_node_distr('leaf')

    def _print_tree(
        self, i_chain: int, i_sample: int, i_tree: int, print_all: bool = False
    ) -> None:
        """Print a single tree in human-readable format.

        Parameters
        ----------
        i_chain
            The index of the MCMC chain.
        i_sample
            The index of the (post-burnin) sample in the chain.
        i_tree
            The index of the tree in the sample.
        print_all
            If `True`, also print the content of unused node slots.
        """
        trace = self._main_trace
        trees = project(TreesTrace, trace)
        index = (i_chain, i_sample, i_tree) if trace.has_chains else (i_sample, i_tree)
        # index the tree arrays, leaving the (unbatched) leaf scale alone; the
        # trailing ellipsis covers the extra `k` axis of multivariate leaves
        trees = tree_at(
            lambda t: (t.var_tree, t.split_tree, t.leaf_tree),
            trees,
            replace_fn=lambda x: x[(*index, ...)],
        )
        s = format_tree(trees, print_all=print_all)
        print(s)  # noqa: T201, this method is intended for debug


def _process_predictor_input(
    x: Real[ArrayLike, 'p n'] | DataFrame,
) -> tuple[Shaped[Array, 'p n'], Any]:
    if isinstance(x, DataFrame):
        fmt = dict(kind='dataframe', columns=list(x.columns))
        x = x.to_numpy().T
    else:
        fmt = dict(kind='array', num_covar=x.shape[0])
    x = jnp.asarray(x)
    assert x.ndim == 2
    return x, fmt


def start_nan_check(x: Shaped[Array, 'p n']) -> Bool[Array, ''] | None:
    """Dispatch checking predictors for NaN, without waiting for the result.

    Returns `None` if the check does not apply, i.e., under jit or with
    non-floating predictors.
    """
    if jnp.issubdtype(x.dtype, jnp.floating) and not jit_active():
        return any_nan(x)
    else:
        return None


def raise_if_nan(has_nan: Bool[Array, ''] | None) -> None:
    """Wait for the result of `start_nan_check` and raise if it found NaN."""
    if has_nan is not None and has_nan.item():
        msg = 'predictors contain NaN; missing predictor values are not supported'
        raise ValueError(msg)


@jit
def any_nan(x: Float[Array, '*shape']) -> Bool[Array, '']:
    # A sum of non-negative terms is nan iff a term is nan, provided the
    # accumulator has inf to overflow to, hence float32 (some float8 types lack
    # inf). Unlike isnan or min/max, this fuses with the reduction and reliably
    # propagates nan on cpu.
    return jnp.isnan(jnp.sum(jnp.abs(x), dtype=jnp.float32))


def _process_response_input(
    arr: Shaped[ArrayLike, ' n'] | Shaped[ArrayLike, 'k n'] | Series | DataFrame,
    /,
    *,
    dtype: DTypeLike = jnp.float32,
) -> Shaped[Array, ' n'] | Shaped[Array, 'k n']:
    if isinstance(arr, DataFrame):
        arr = arr.to_numpy().T
    elif isinstance(arr, Series):
        arr = arr.to_numpy()
    # one unconditional copy, safe to donate downstream
    arr = jnp.array(arr, dtype, copy=True)
    if arr.ndim < 1 or arr.ndim > 2:
        msg = f'response-like input must be 1D (n,) or 2D (k, n). Got {arr.ndim=}.'
        raise ValueError(msg)
    return arr


def check_length(
    a: Shaped[Array, '*k n'], a_name: str, x: Shaped[Array, '*p m'], x_name: str
) -> None:
    """Check that `a` and `x`, named `a_name` and `x_name`, have as many datapoints on the last axis."""
    *_, n = a.shape
    *_, m = x.shape
    if n != m:
        msg = f'`{a_name}` has {n} datapoints, but `{x_name}` has {m}.'
        raise ValueError(msg)


def check_augment_depth(sparse: SparseConfig, maxdepth: int, p: int) -> None:
    # the augmentation tracks min(2 maxdepth, p) variables as bits of a uint32
    if sparse.enabled and sparse.augment and min(2 * maxdepth, p) > 32:
        msg = (
            f'maxdepth={maxdepth} > 16 with p={p} > 32 predictors is not '
            'supported with `SparseConfig(augment=True)`, set `augment=False`'
        )
        raise ValueError(msg)


def warn_byte_boundaries(
    x_train: UInt[Array, 'p n'], max_split: UInt[Array, ' p'], maxdepth: int
) -> None:
    """Warn if settings make arrays wider than one byte per element."""
    itemsize = max(x_train.dtype.itemsize, max_split.dtype.itemsize)
    if itemsize > 1:
        msg = (
            'More than 255 cutpoints per predictor make the binned predictors '
            f'and split points {8 * itemsize}-bit instead of 8-bit, increasing '
            'memory usage and running time. Consider using at most 255 cutpoints.'
        )
        warn(msg)
    if maxdepth > 8:
        msg = (
            f'maxdepth={maxdepth} > 8 makes the leaf indices 16-bit instead of '
            '8-bit, increasing memory usage and running time. Consider using '
            'maxdepth <= 8. Through bartz.stochtree.BARTModel, the equivalent '
            'is mean_forest_params=dict(max_depth=8) in sample().'
        )
        warn(msg)


def _check_type_settings(
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    outcome_type: OutcomeType | str | Sequence[OutcomeType | str],
    error_scale: Float[Array, ' n'] | Float[Array, 'k n'] | None,
) -> tuple[OutcomeType | tuple[OutcomeType, ...], Bool[Array, ''] | Bool[Array, ' k']]:
    # standardize outcome_type to OutcomeType or tuple[OutcomeType, ...]
    if isinstance(outcome_type, Sequence) and not isinstance(outcome_type, str):
        outcome_type = tuple(OutcomeType(t) for t in outcome_type)
        num_types = len(outcome_type)
        if len(set(outcome_type)) == 1:
            outcome_type = outcome_type[0]
    else:
        num_types = None
        outcome_type = OutcomeType(outcome_type)

    # validation
    if num_types is not None and (y_train.ndim != 2 or num_types != y_train.shape[0]):
        msg = (
            f'Sequence outcome_type of length {num_types}'
            f' requires y_train.shape=({num_types}, n),'
            f' found {y_train.shape=}.'
        )
        raise ValueError(msg)
    if (
        error_scale is not None
        and error_scale.ndim == 2
        and (y_train.ndim != 2 or error_scale.shape[0] != y_train.shape[0])
    ):
        msg = (
            f'2D error_scale (per-component scales) requires y_train of '
            f'shape (k, n) with matching k; got {error_scale.shape=}, '
            f'{y_train.shape=}.'
        )
        raise ValueError(msg)

    if isinstance(outcome_type, tuple):
        binary_mask = jnp.array([t is OutcomeType.binary for t in outcome_type])
    else:
        binary_mask = jnp.bool_(outcome_type is OutcomeType.binary)
    binary_mask = jnp.broadcast_to(binary_mask, y_train.shape[:-1])

    return outcome_type, binary_mask


class SparseKwArgs(TypedDict):
    theta: FloatLike | None
    a: FloatLike | None
    b: FloatLike | None
    rho: FloatLike | None
    sparse_on_at: int | None
    augment: bool


def _process_sparsity_settings(
    max_split: UInt[Array, ' p'], sparse: SparseConfig, n_burn: int
) -> SparseKwArgs:
    """Return the arguments for `mcmcstep.init` related to sparsity."""
    theta = a = b = rho = sparse_on_at = None
    if sparse.enabled:
        sparse_on_at = n_burn // 2
        if sparse.theta is not None:
            theta = sparse.theta
        else:
            a, b, rho = sparse.a, sparse.b, sparse.rho
            if rho is None:
                # ignore predictors without decision rules
                rho = count_selectable(max_split > 0).astype(jnp.float32)
    return SparseKwArgs(
        theta=theta,
        a=a,
        b=b,
        rho=rho,
        sparse_on_at=sparse_on_at,
        augment=sparse.augment,
    )


@jit
def _process_offset_settings(
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    binary_mask: Bool[Array, ''] | Bool[Array, ' k'],
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'] | None,
    offset: Float32[Array, ''] | Float32[Array, ' k'] | None,
) -> Float32[Array, ''] | Float32[Array, ' k']:
    """Determine and return offset."""
    if offset is not None:
        return jnp.broadcast_to(offset, y_train.shape[:-1])
    if y_train.shape[-1] < 1:
        return jnp.zeros(y_train.shape[:-1])

    if missing is None:
        *_, n_valid = y_train.shape
        prop = (y_train != 0).mean(-1)
        mean = y_train.mean(-1)
    else:
        *_, n = y_train.shape
        n_valid = n - jnp.count_nonzero(missing, axis=-1)
        safe_n = jnp.maximum(n_valid, 1)
        prop = jnp.where(missing, 0, y_train != 0).sum(-1) / safe_n
        mean = jnp.where(missing, 0.0, y_train).sum(-1) / safe_n

    bound = jnp.reciprocal(1.0 + n_valid)
    binary_offset = ndtri(jnp.clip(prop, bound, 1 - bound))
    offset = jnp.where(binary_mask, binary_offset, mean)
    return jnp.where(n_valid > 0, offset, 0.0)


@jit
def _process_leaf_variance_settings(
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    binary_mask: Bool[Array, ''] | Bool[Array, ' k'],
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'] | None,
    *,
    k: Float[Array, ''],
    tau_num: Float[Array, ''] | None,
    sigma_mu_df: Float[Array, ''] | None,
) -> Wishart:
    """Return `sum_trees_prior_cov_inv`, with a prior iff `sigma_mu_df` is set.

    See `bartz.mcmcstep.Forest.sum_trees_prior_cov_inv`; the prior on it is
    the one on the leaf precision rescaled by the number of trees.
    """
    # determine `tau_num` if not specified
    *kshape, n = y_train.shape
    if tau_num is None:
        if n < 2:
            continuous_tau = jnp.ones(kshape)
        elif missing is None:
            continuous_tau = (y_train.max(-1) - y_train.min(-1)) / 2
        else:
            n_valid = n - jnp.count_nonzero(missing, axis=-1)
            ymax = jnp.where(missing, -jnp.inf, y_train).max(-1)
            ymin = jnp.where(missing, jnp.inf, y_train).min(-1)
            continuous_tau = jnp.where(n_valid >= 2, (ymax - ymin) / 2, 1.0)
        tau_num = jnp.where(binary_mask, 3.0, continuous_tau)

    # prior standard deviation of the sum of trees, the leaf one (sigma_mu)
    # times the square root of the number of trees
    sigma_sum = tau_num / k

    # prior precision matrix of the sum of trees
    sigma2_sum = jnp.broadcast_to(jnp.square(sigma_sum), kshape)
    sum_trees_prior_cov_inv = jnp.reciprocal(sigma2_sum)
    if y_train.ndim == 2:
        sum_trees_prior_cov_inv = jnp.diag(sum_trees_prior_cov_inv)

    if sigma_mu_df is None:
        return Wishart(nu=None, rate=None, value=sum_trees_prior_cov_inv)
    else:
        # each marginal variance is inverse-gamma with alpha = sigma_mu_df / 2
        # and beta = rate_ii / 2, so rate_ii = sigma_mu_df * sigma2_sum makes
        # sigma2_sum its harmonic mean for any k
        rate = sigma_mu_df * sigma2_sum
        if y_train.ndim == 2:
            rate = jnp.diag(rate)
        return Wishart.from_inv_wishart_marginal_nu(
            sigma_mu_df, rate, sum_trees_prior_cov_inv
        )


def _process_error_variance_settings(
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    binary_mask: Bool[Array, ''] | Bool[Array, ' k'],
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'] | None,
    *,
    outcome_type: OutcomeType | tuple[OutcomeType, ...],
    sigma_df: FloatLike,
    sigma_scale: FloatLike | Float[ArrayLike, ' k'] | Literal['auto'],
    sigma_init: FloatLike | Float[ArrayLike, ' k'] | Literal['auto'],
    error_scale: Float32[Array, ' n'] | Float32[Array, 'k n'] | None,
) -> Wishart | None:
    """Build the error precision prior from the user settings."""
    if outcome_type is OutcomeType.binary:
        if not isinstance(sigma_scale, str) or not isinstance(sigma_init, str):
            msg = (
                'Do not set `sigma_scale` or `sigma_init` for binary regression, '
                'they are ignored'
            )
            raise ValueError(msg)
        return None

    *kdims, _ = y_train.shape  # () or (k,)
    sigma_df = jnp.asarray(sigma_df, jnp.float32)

    # guarded per-component variance of y_train, computed only when an 'auto'
    # spec needs it (this function is not jitted, so it would not be elided)
    if isinstance(sigma_scale, str) or isinstance(sigma_init, str):
        vary = _guarded_response_variance(y_train, error_scale, missing)
    else:
        vary = None

    # prior rate: each marginal variance is inverse-gamma with alpha =
    # sigma_df / 2 and beta = rate_ii / 2, so rate_ii = sigma_df * var makes var
    # its harmonic mean for any k
    rate_diag = jnp.where(
        binary_mask, 0.0, sigma_df * _resolve_error_variance(sigma_scale, vary, kdims)
    )

    # initial precision = 1 / var per component (1 for binary components)
    init_var = _resolve_error_variance(sigma_init, vary, kdims)
    init_diag = jnp.where(binary_mask, 1.0, jnp.reciprocal(init_var))

    if y_train.ndim == 2:
        rate, init = jnp.diag(rate_diag), jnp.diag(init_diag)
    else:
        rate, init = rate_diag, init_diag
    return make_error_cov_prior(sigma_df, rate, init, outcome_type, missing)


@jit
def _guarded_response_variance(
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    error_scale: Float32[Array, ' n'] | Float32[Array, 'k n'] | None,
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'] | None,
) -> Float32[Array, '*k']:
    """Per-component variance of `y_train`, used by the 'auto' error scale.

    A precision-weighted variance (precision ``1 / error_scale ** 2``) estimates
    ``sigma ** 2`` at unit error scale; `missing` entries are dropped. The
    variance is guarded to 1 when undefined (fewer than 2 valid points) or
    non-positive.
    """
    if error_scale is None and missing is None:
        vary = jnp.var(y_train, axis=-1)
        return jnp.where(vary > 0, vary, 1.0)
    else:
        prec = (
            jnp.ones(())
            if error_scale is None
            else jnp.reciprocal(jnp.square(error_scale))
        )
        if missing is not None:
            prec = jnp.where(missing, 0.0, prec)
            y_train = jnp.where(missing, 0.0, y_train)
        n_valid = jnp.count_nonzero(prec, axis=-1)
        wmean = jnp.sum(prec * y_train, axis=-1) / jnp.sum(prec, axis=-1)
        sqdev = prec * jnp.square(y_train - wmean[..., None])
        vary = jnp.sum(sqdev, axis=-1) / n_valid
        # guard on n_valid too: with a single valid point the variance is 0 in
        # exact arithmetic, but float rounding in wmean can leave a tiny
        # positive vary that would slip past the `vary > 0` guard
        return jnp.where((n_valid > 1) & (vary > 0), vary, 1.0)


def _resolve_error_variance(
    spec: FloatLike | Float[ArrayLike, ' k'] | Literal['auto'],
    vary: Float32[Array, '*k'] | None,
    shape: Sequence[int],
) -> Float32[Array, '*k']:
    """Per-component error variance from a scale spec ('auto' uses var(y))."""
    if isinstance(spec, str):
        if spec != 'auto':
            msg = f"unrecognized value {spec!r}, expected 'auto' or a number"
            raise ValueError(msg)
        assert vary is not None  # computed iff some spec is 'auto'
        return vary
    else:
        return jnp.broadcast_to(jnp.square(jnp.asarray(spec, jnp.float32)), shape)


def make_error_cov_prior(
    marginal_nu: Float32[Array, ''],
    rate: Float32[Array, ''] | Float32[Array, 'k k'],
    value: Float32[Array, ''] | Float32[Array, 'k k'],
    outcome_type: OutcomeType | tuple[OutcomeType, ...],
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'] | None,
) -> Wishart:
    """Build the error precision prior, diagonal-constrained where required.

    Mixed binary-continuous and partial-missing (2-D mask) regression restrict
    the error covariance to diagonal, so they take a `DiagWishart`; the dense
    cases take a `Wishart`. `init` re-checks this choice. `marginal_nu` is the
    degrees of freedom of each marginal variance, `value` the initial value of
    the precision.
    """
    if isinstance(outcome_type, tuple):
        binary = [t is OutcomeType.binary for t in outcome_type]
        is_mixed = any(binary) and not all(binary)
    else:
        is_mixed = False
    # a 2-D missingness mask only occurs with multivariate y (checked in `init`)
    partial_missing = missing is not None and missing.ndim == 2
    cls = DiagWishart if is_mixed or partial_missing else Wishart
    return cls.from_inv_wishart_marginal_nu(marginal_nu, rate, value)


def _setup_mcmc(
    mcmc_key: Key[Array, ''],
    x_train: Real[Array, 'p n'],
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    *,
    outcome_type: OutcomeType | tuple[OutcomeType, ...],
    offset: Float32[Array, ''] | Float32[Array, ' k'],
    error_scale: Float[Array, ' n'] | Float[Array, 'k n'] | None,
    missing: Bool[Array, ' n'] | Bool[Array, 'k n'] | None,
    max_split: UInt[Array, ' p'],
    sum_trees_prior_cov_inv: Wishart,
    error_cov_inv: Wishart | None,
    power: FloatLike,
    base: FloatLike,
    maxdepth: int,
    num_trees: int,
    init_kw: Mapping[str, Any],
    rm_const: bool,
    sparse: SparseConfig,
    varprob: Float[ArrayLike, ' p'] | None,
    num_chains: int | None,
    num_chain_devices: int | None | Literal['auto'],
    num_data_devices: int | None,
    devices: Literal['cpu', 'gpu'] | Device | Sequence[Device] | None,
    n_burn: int,
) -> tuple[State, Key[Array, ''], Device | None, Literal['cpu', 'gpu'] | None]:
    max_split, log_s, filter_splitless_vars = process_varprob(
        varprob, max_split, rm_const=rm_const, sparse=sparse.enabled
    )
    sparse_kw = _process_sparsity_settings(max_split, sparse, n_burn)

    device_kw, device, check_platform = process_device_settings(
        y_train, num_chains, num_chain_devices, num_data_devices, devices
    )

    kw: dict = dict(
        X=x_train,
        y=y_train,
        outcome_type=outcome_type,
        offset=offset,
        error_scale=error_scale,
        missing=missing,
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(maxdepth, base, power),
        sum_trees_prior_cov_inv=sum_trees_prior_cov_inv,
        error_cov_inv=error_cov_inv,
        min_points_per_decision_node=10,
        filter_splitless_vars=filter_splitless_vars,
        log_s=log_s,
        **sparse_kw,
        **device_kw,
    )

    kw = dict(kw, **init_kw)

    state = init(**kw)

    # put state and mcmc key on device if requested explicitly by the user
    if device is not None:
        mcmc_key, state = device_put((mcmc_key, state), device, donate=True)

    return state, mcmc_key, device, check_platform


def _run_mcmc(
    key: Key[Array, ''],
    mcmc_state: State,
    n_save: int,
    *,
    n_burn: int,
    n_skip: int,
    printevery: int | None,
    pbar: bool,
    precompute_predict_train: bool,
    run_mcmc_kw: Mapping,
    check_platform: Literal['cpu', 'gpu'] | None,
) -> RunMCMCResult:
    # fill list of callbacks
    callbacks = ()
    if printevery is not None:
        if pbar:
            callbacks += (TqdmCallback.from_state(mcmc_state, report_every=printevery),)
        else:
            callbacks += (
                PrintCallback.from_state(
                    mcmc_state,
                    dot_every=None if printevery == 1 else 1,
                    report_every=printevery,
                ),
            )
    if check_platform is not None:
        callbacks += (CheckPlatformCallback(check_platform),)

    # prepare arguments
    kw: dict = dict(
        n_burn=n_burn,
        n_skip=n_skip,
        inner_loop_length=printevery,
        callback=CallbackTuple(callbacks),
    )
    if precompute_predict_train:
        kw = dict(**kw, main_trace_type=MainTraceWithTrainPred)
    kw = dict(kw, **run_mcmc_kw)

    return run_mcmc(key, mcmc_state, n_save, **kw)


@jit(static_argnames='p')
# this is jitted such that lax.collapse below does not create a copy
def varcount(p: int, trace: MainTrace) -> Int32[Array, 'ndpost p']:
    """Histogram of predictor usage for decision rules in the trees, squashing chains."""
    varcount: Int32[Array, '*chains samples p']
    varcount = compute_varcount(p, trace)
    return lax.collapse(varcount, 0, -1)


@jit(static_argnames=('has_binary', 'mean'))
def get_error_sdev(
    trace: MainTrace,
    binary_indices: Int32[Array, ' kb'] | None,
    *,
    has_binary: bool,
    mean: bool = False,
) -> (
    Float32[Array, ' ndpost']
    | Float32[Array, 'ndpost k']
    | Float32[Array, '']
    | Float32[Array, ' k']
):
    """Error standard deviation, post-burnin, chains concatenated."""
    prec = trace.error_cov_inv
    if trace.has_chains:
        # shape (chains, samples) or (chains, samples, k, k), concatenate chains
        prec = lax.collapse(prec, 0, 2)
    is_uv = prec.ndim == 1
    if is_uv:
        # univariate case, reshape to 1x1 matrix
        prec = prec[..., None, None]

    # invert precision to covariance, then take diagonal variance
    cov = inv_via_chol_with_gersh(prec)
    var = jnp.diagonal(cov, axis1=-2, axis2=-1)
    if mean:
        var = var.mean(0)
    sdev = jnp.sqrt(var)
    if is_uv:
        sdev = sdev.squeeze(-1)
    if binary_indices is not None:
        sdev = sdev.at[..., binary_indices].set(jnp.nan, unique_indices=True)
    elif has_binary:
        sdev = jnp.full_like(sdev, jnp.nan)
    return sdev


@jit(static_argnames='only_continuous')
def get_latent_prec(
    burnin_trace: BurninTrace,
    main_trace: MainTrace,
    binary_indices: Int32[Array, ' kb'] | None,
    *,
    only_continuous: bool = False,
) -> (
    Float32[Array, ' n_burn_plus_n_save']
    | Float32[Array, 'n_burn_plus_n_save k k']
    | Float32[Array, 'num_chains n_burn_plus_n_save']
    | Float32[Array, 'num_chains n_burn_plus_n_save k k']
):
    """Latent error precision trace, burn-in + main concatenated."""
    burnin = burnin_trace.error_cov_inv
    main = main_trace.error_cov_inv
    sample_axis = trace_sample_axes(main_trace).error_cov_inv
    prec = jnp.concatenate([burnin, main], axis=sample_axis)
    if only_continuous and binary_indices is not None:
        *_, k, _ = prec.shape
        kc = k - binary_indices.size
        mask = (
            jnp.ones(k, dtype=bool).at[binary_indices].set(False, unique_indices=True)
        )
        (cont_indices,) = jnp.nonzero(mask, size=kc)
        prec = prec[..., cont_indices[:, None], cont_indices[None, :]]
    return prec


@jit
def get_accept(
    burnin_trace: BurninTrace, main_trace: MainTrace
) -> (
    Float32[Array, ' n_burn_plus_n_save']
    | Float32[Array, 'num_chains n_burn_plus_n_save']
):
    """Fraction of trees with an accepted move, burn-in + main concatenated."""
    sample_axis = trace_sample_axes(main_trace).grow_acc_count
    acc = jnp.concatenate(
        [
            burnin_trace.grow_acc_count + burnin_trace.prune_acc_count,
            main_trace.grow_acc_count + main_trace.prune_acc_count,
        ],
        axis=sample_axis,
    )
    *_, num_trees, _ = main_trace.split_tree.shape
    return acc / num_trees


@jit
def varprob(forest: Forest, trace: MainTrace) -> Float32[Array, 'ndpost p']:
    """Posterior samples of predictor selection probability, chains concatenated."""
    max_split = forest.max_split
    p = max_split.size
    ndpost = trace.grow_prop_count.size
    varprob = trace.varprob
    if varprob is None:
        p_eff = jnp.count_nonzero(max_split)
        out = jnp.where(max_split, 1 / p_eff, 0)
        return jnp.broadcast_to(out, (ndpost, p))
    elif isinstance(varprob, VarprobInState):
        log_s = forest.sparsity.log_s
        assert log_s is not None
        out = softmax(log_s, where=max_split.astype(bool))
        return jnp.broadcast_to(out, (ndpost, p))
    else:
        return varprob.reshape(-1, p)


@jit
def check_trees(
    trace: MainTrace, max_split: UInt[Array, ' p']
) -> UInt[Array, 'num_chains n_save num_trees']:
    """Apply `bartz.grove.check_trace` to all the tree draws."""
    trees = project(TreesTrace, trace)
    out: UInt[Array, '*chains samples num_trees']
    out = check_trace(trees, max_split)
    if out.ndim < 3:
        out = out[None, :, :]
    return out


@jit
def tree_goes_bad(
    trace: MainTrace, max_split: UInt[Array, ' p']
) -> Bool[Array, 'num_chains n_save num_trees']:
    """Find iterations where a tree becomes invalid."""
    bad = check_trees(trace, max_split).astype(bool)
    bad_before = jnp.pad(bad[:, :-1, :], [(0, 0), (1, 0), (0, 0)])
    return bad & ~bad_before


@jit
def compare_resid(
    state: State,
) -> tuple[
    Float32[Array, '*num_chains n'] | Float32[Array, '*num_chains k n'],
    Float32[Array, '*num_chains n'] | Float32[Array, '*num_chains k n'],
]:
    """Re-compute residuals to compare them with the updated ones."""
    resid1 = state.resid * state.resid_unit[..., None]

    forests = project(TreesTrace, state.forest)
    trees = evaluate_forest(state.X, forests, sum_batch_axis=-1)

    if state.has_chains:
        ref = vmap(outcome_target, in_axes=(chain_vmap_axes(state),))(state)
    else:
        ref = outcome_target(state)
    resid2 = ref - (trees + state.forest.offset[..., None])

    return resid1, resid2


@jit(static_argnames='node_type')
def points_per_node_distr_trace(
    X: UInt[Array, 'p n'], trace: MainTrace, node_type: Literal['leaf', 'leaf-parent']
) -> Int32[Array, '*num_chains n_save n+1']:
    """Histogram of number of points per node, for every tree draw in the trace."""
    out: Int32[Array, '*chains samples n+1']
    out = points_per_node_distr(
        X, trace.var_tree, trace.split_tree, node_type, sum_batch_axis=-1
    )
    if out.ndim < 3:
        out = out[None, :, :]
    return out


class DeviceKwArgs(TypedDict):
    num_chains: int | None
    mesh: Mesh | None
    leaf_dtype: DTypeLike
    prec_scale_dtype: DTypeLike


def process_device_settings(
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    num_chains: int | None,
    num_chain_devices: int | None | Literal['auto'],
    num_data_devices: int | None,
    devices: Literal['cpu', 'gpu'] | Device | Sequence[Device] | None,
) -> tuple[DeviceKwArgs, Device | None, Literal['cpu', 'gpu'] | None]:
    """Return the arguments for `mcmcstep.init` related to devices, an optional device where to put the state, and the platform to check at runtime iff it was deduced."""
    # whether the user pinned a concrete pool of devices (vs. inheriting all of
    # the platform's devices); the auto chain sharding may not exceed that pool
    explicit_devices = devices is not None and not isinstance(devices, str)

    # the platform is deduced (rather than fixed by the user) only when neither a
    # device pool nor a platform string is passed
    platform_deduced = devices is None

    platform, device, devices = _determine_devices(y_train, devices)
    check_platform = platform if platform_deduced else None
    num_chain_devices = _determine_num_chain_devices(
        platform,
        num_chains,
        num_chain_devices,
        num_data_devices=num_data_devices,
        num_devices=len(devices),
        explicit_devices=explicit_devices,
    )
    mesh, device = _determine_mesh(num_chain_devices, num_data_devices, device, devices)

    # prepare arguments to `init`
    dtype = jnp.float16 if platform == 'gpu' else jnp.float32
    settings = DeviceKwArgs(
        num_chains=num_chains, mesh=mesh, leaf_dtype=dtype, prec_scale_dtype=dtype
    )

    return settings, device, check_platform


def _determine_devices(
    y_train: Float32[Array, ' n'] | Float32[Array, 'k n'],
    devices: Literal['cpu', 'gpu'] | Device | Sequence[Device] | None,
) -> tuple[Literal['cpu', 'gpu'], Device | None, Sequence[Device]]:
    """Determine the target platform and set of devices for the MCMC, and possibly a single target device."""
    if isinstance(devices, str):
        platform: Literal['cpu', 'gpu'] = devices  # ty:ignore[invalid-assignment]
        devices = jax.devices(platform)
        return platform, devices[0], devices
    elif devices is not None:
        if not hasattr(devices, '__len__'):
            devices = (devices,)
        device = devices[0]
        return device.platform, device, devices
    elif hasattr(y_train, 'platform'):
        # set device=None because if the devices were not specified explicitly
        # we may be in the case where computation will follow data placement,
        # do not disturb jax as the user may be playing with vmap, jit, reshard...
        platform = cast(Literal['cpu', 'gpu'], y_train.platform())
        return platform, None, jax.devices(platform)
    else:
        msg = 'not possible to infer device from `y_train`, please set `devices`'
        raise ValueError(msg)


def _largest_divisor_at_most(n: int, cap: int) -> int:
    """Return the largest divisor of `n` in [1, cap]."""
    for d in range(cap, 0, -1):
        if n % d == 0:
            return d
    return 1  # unreachable: 1 always divides n


def _determine_num_chain_devices(
    platform: str,
    num_chains: int | None,
    num_chain_devices: int | None | Literal['auto'],
    *,
    num_data_devices: int | None,
    num_devices: int,
    explicit_devices: bool,
) -> int | None:
    """Resolve and validate `num_chain_devices`, returning the chain mesh axis size or `None`."""
    if num_chain_devices == 'auto':
        num_chain_devices = _auto_num_chain_devices(
            platform, num_chains, num_data_devices, num_devices, explicit_devices
        )

    # an explicit value must be a positive divisor of the number of chains
    if num_chain_devices is not None:
        effective_chains = 1 if num_chains is None else num_chains
        if num_chain_devices < 1 or effective_chains % num_chain_devices:
            chains_desc = (
                'a single chain (num_chains=None)'
                if num_chains is None
                else f'num_chains={num_chains}'
            )
            msg = (
                f'num_chain_devices={num_chain_devices} must be a positive '
                f'divisor of the number of chains ({chains_desc})'
            )
            raise ValueError(msg)

    # there is no chain axis to shard when the chains are scalar
    if num_chains is None:
        return None
    return num_chain_devices


def _auto_num_chain_devices(
    platform: str,
    num_chains: int | None,
    num_data_devices: int | None,
    num_devices: int,
    explicit_devices: bool,
) -> int | None:
    """Pick `num_chain_devices` automatically for multi-chain runs.

    `num_data_devices` reserves devices for the data axis, so the chain axis can
    only use a fraction of them; this keeps the ``chains x data`` mesh within the
    `num_devices` available devices.
    """
    if num_chains is None or num_chains == 1:
        return None
    data_devices = num_data_devices or 1

    # the mesh draws from `num_devices` devices, whether those are all the
    # platform's devices or an explicit subset passed by the user
    device_budget = max(1, num_devices // data_devices)

    if platform == 'cpu':
        # cpu devices are virtual, so aim for one per core, and warn if jax is
        # set up with fewer
        core_budget = max(1, get_available_cpu_count() // data_devices)
        num_shards = _largest_divisor_at_most(num_chains, core_budget)
        if num_shards > device_budget:
            new_num_shards = _largest_divisor_at_most(num_chains, device_budget)
            warn(
                _auto_chain_devices_warning(
                    num_chains=num_chains,
                    desired=num_shards,
                    actual=new_num_shards,
                    device_budget=device_budget,
                    num_devices=num_devices,
                    num_data_devices=num_data_devices,
                    explicit_devices=explicit_devices,
                )
            )
            num_shards = new_num_shards
    else:
        # accelerators are physical, so use all of them
        num_shards = _largest_divisor_at_most(num_chains, device_budget)

    return num_shards if num_shards > 1 else None


def _auto_chain_devices_warning(
    *,
    num_chains: int,
    desired: int,
    actual: int,
    device_budget: int,
    num_devices: int,
    num_data_devices: int | None,
    explicit_devices: bool,
) -> str:
    """Compose the warning shown when auto chain sharding is capped by the device count."""
    if explicit_devices:
        pool = f'the {num_devices} devices passed in `devices`'
        few = f'only {num_devices} devices were passed in `devices`'
        advice = ''
    else:
        pool = f'the {num_devices} jax cpu devices'
        few = f'jax is set up with only {num_devices} cpu devices'
        advice = (
            ' To enable more parallelization, increase the limit with '
            '`jax.config.update("jax_num_cpu_devices", <num_devices>)`.'
        )
    if num_data_devices:
        limit = (
            f'only {device_budget} of {pool} are free for chains '
            f'(num_data_devices={num_data_devices} reserves the rest)'
        )
    else:
        limit = few
    return (
        f'`Bart` would like to shard {num_chains} chains across {desired} '
        f'devices, but {limit}, so it will use {actual} devices for chains '
        f'instead.{advice}'
    )


def _determine_mesh(
    num_chain_devices: int | None,
    num_data_devices: int | None,
    device: Device | None,
    devices: Sequence[Device],
) -> tuple[Mesh, None] | tuple[None, Device | None]:
    """Create a jax device mesh for `mcmcstep.init()`."""
    if num_chain_devices is None and num_data_devices is None:
        return None, device
    else:
        mesh = {}
        if num_chain_devices is not None:
            mesh.update(chains=num_chain_devices)
        if num_data_devices is not None:
            mesh.update(data=num_data_devices)
        mesh = make_mesh(
            tuple(mesh.values()),
            tuple(mesh),
            axis_types=(AxisType.Auto,) * len(mesh),
            devices=devices,
        )
        return mesh, None
        # set device=None because `mcmcstep.init` will `device_put` with the
        # mesh already, we don't want to undo its work


def apply_varprob(
    varprob: Float[ArrayLike, ' p'] | None,
    max_split: UInt[Array, ' p'],
    name: str,
    *,
    sparse: bool = False,
) -> tuple[UInt[Array, ' p'], Float32[Array, ' p'] | None]:
    """Block the predictors with zero `varprob` and convert it to `log_s`.

    With `sparse`, `varprob` is only the initial value of the chain, so zero is
    rejected instead of excluding the predictor.
    """
    if varprob is None:
        return max_split, None

    varprob = jnp.asarray(varprob, jnp.float32)
    if varprob.shape != max_split.shape:
        msg = f'`{name}` must have shape {max_split.shape}, got {varprob.shape}'
        raise ValueError(msg)

    if sparse:
        valid = jnp.all(varprob > 0)
        msg = f'`{name}` must be > 0 with sparsity, as it is only the initial value'
    else:
        valid = jnp.all(varprob >= 0) & jnp.any(varprob > 0)
        msg = f'`{name}` must be >= 0, with at least one > 0'

    varprob = error_if(varprob, ~valid, msg)
    blocked = varprob == 0
    log_s = jnp.log(jnp.where(blocked, 1.0, varprob))
    return jnp.where(blocked, 0, max_split), log_s


def process_varprob(
    varprob: Float[ArrayLike, ' p'] | None,
    max_split: UInt[Array, ' p'],
    *,
    rm_const: bool,
    sparse: bool,
) -> tuple[UInt[Array, ' p'], Float32[Array, ' p'] | None, int]:
    """Block the predictors with zero `varprob`, and set `filter_splitless_vars`."""
    blocked_max_split, log_s = apply_varprob(
        varprob, max_split, 'varprob', sparse=sparse
    )
    if rm_const:
        filter_splitless_vars = jnp.sum(blocked_max_split == 0).item()
    elif varprob is None or sparse:
        # nothing is blocked, `init` raises if some predictor has no splits
        filter_splitless_vars = 0
    else:
        # `varprob` may be traced, so allow up to all but one predictor to be
        # blocked, which is cheap with `log_s` set, and check by hand that the
        # predictors without splits are blocked
        unblocked = (max_split == 0) & (jnp.asarray(varprob) != 0)
        blocked_max_split = error_if(
            blocked_max_split,
            jnp.any(unblocked),
            'there are predictors with no splits and nonzero `varprob`, set '
            '`rm_const=True` to ignore them',
        )
        (p,) = max_split.shape
        filter_splitless_vars = p - 1
    return blocked_max_split, log_s, filter_splitless_vars


def check_level(
    level: FloatLike | None, *, used: bool, setting: str
) -> Float[Array, ''] | None:
    """Check `level` is in (0, 1) when `used`, and not specified otherwise."""
    msg = None
    if used and level is None:
        msg = f'{setting} requires `level`'
    elif not used and level is not None:
        msg = f'`level` must be `None` because {setting} does not use it'
    if msg is not None:
        raise ValueError(msg)
    if level is not None:
        level = jnp.asarray(level)
        level = error_if(
            level, ~((level > 0) & (level < 1)), '`level` must be in (0, 1)'
        )
    return level


def allow_nans(nan_filled: bool) -> AbstractContextManager:
    """Disable `jax_debug_nans` if the output is filled with NaN on purpose."""
    # jax checks the outputs of the jitted calls, so this must wrap them
    return debug_nans(False) if nan_filled else nullcontext()


def predict_latent(
    x: UInt[Array, 'p m'],
    trace: MainTrace,
    test_points: Literal['none', 'autobatch', 'shard_and_autobatch'] = 'none',
) -> Float32[Array, 'ndpost m'] | Float32[Array, 'ndpost k m']:
    """Evaluate trees on already quantized `x`, and squash chains."""
    return evaluate_trace(x, trace, flatten_chains=True, test_points=test_points)


@jit(static_argnames=('has_binary', 'kind', 'test_points'))
def predict(
    key: Key[Array, ''] | None,
    trace: MainTrace,
    x_test: UInt[Array, 'p m'],
    *,
    error_scale: Float[Array, ' m'] | Float[Array, 'k m'] | None,
    binary_indices: Int32[Array, ' kb'] | None,
    has_binary: bool,
    kind: PredictKind,
    level: FloatLike | None,
    test_points: Literal['none', 'autobatch', 'shard_and_autobatch'],
) -> Prediction:
    """Implement `Bart.predict` by evaluating the trees on `x_test`."""
    # get latent i.e. bare sum-of-trees predictions
    latent = predict_latent(x_test, trace, test_points)
    return _predict_from_latent(
        key,
        trace,
        latent,
        error_scale=error_scale,
        binary_indices=binary_indices,
        has_binary=has_binary,
        kind=kind,
        level=level,
    )


@jit(static_argnames=('has_binary', 'kind'))
def predict_train(
    key: Key[Array, ''] | None,
    trace: MainTraceWithTrainPred,
    *,
    error_scale: Float[Array, ' n'] | Float[Array, 'k n'] | None,
    binary_indices: Int32[Array, ' kb'] | None,
    has_binary: bool,
    kind: PredictKind,
    level: FloatLike | None,
) -> Prediction:
    """Implement `Bart.predict('train')` from the precomputed predictions."""
    latent = _flatten_chain_sample(trace.train_pred, has_chains=trace.has_chains)
    return _predict_from_latent(
        key,
        trace,
        latent,
        error_scale=error_scale,
        binary_indices=binary_indices,
        has_binary=has_binary,
        kind=kind,
        level=level,
    )


def _predict_from_latent(
    key: Key[Array, ''] | None,
    trace: MainTrace,
    latent: Float32[Array, 'ndpost m'] | Float32[Array, 'ndpost k m'],
    *,
    error_scale: Float[Array, ' m'] | Float[Array, 'k m'] | None,
    binary_indices: Int32[Array, ' kb'] | None,
    has_binary: bool,
    kind: PredictKind,
    level: FloatLike | None,
) -> Prediction:
    """Turn the sum-of-trees `latent` samples into the requested prediction kind."""
    if kind is PredictKind.outcome_samples:
        assert key is not None
        out = sample_outcome(
            key,
            trace,
            latent,
            error_scale=error_scale,
            binary_indices=binary_indices,
            has_binary=has_binary,
        )
    else:
        out = summarize_latent(
            latent,
            trace.error_cov_inv,
            error_scale=error_scale,
            binary_indices=binary_indices,
            has_binary=has_binary,
            kind=kind,
            level=level,
        )
    return shard_test_points(out, trace.mesh)


def shard_test_points(x: Prediction, mesh: Mesh | None) -> Prediction:
    """Shard the last axis of `x`, the test points, over the mesh 'data' axis."""
    if mesh is None or 'data' not in mesh.axis_names:
        return x
    else:
        # XLA carries this sharding over from the inputs, but may drop it from
        # outputs it folds into constants, like the NaN intervals of binary
        # outcomes
        spec = (PartitionSpec.UNCONSTRAINED,) * (x.ndim - 1) + ('data',)
        return lax.with_sharding_constraint(
            x, NamedSharding(mesh, PartitionSpec(*spec))
        )


def summarize_latent(
    latent: Float32[Array, 'ndpost m'] | Float32[Array, 'ndpost k m'],
    error_cov_inv: Float32[Array, '*chains_and_samples']
    | Float32[Array, '*chains_and_samples k k'],
    *,
    error_scale: Float[Array, ' m'] | Float[Array, 'k m'] | None,
    binary_indices: Int32[Array, ' kb'] | None,
    has_binary: bool,
    kind: PredictKind,
    level: FloatLike | None,
) -> Prediction:
    """Compute the prediction kinds that are deterministic given `latent`."""
    # bring the univariate case to the multivariate layout with k = 1
    univariate = latent.ndim == 2
    if univariate:
        latent = latent[:, None, :]
    ndpost, k, m = latent.shape
    w = jnp.broadcast_to(1.0 if error_scale is None else error_scale, (k, m))
    binary = binary_mask(k, binary_indices, has_binary)

    # covariance of the latent error, before scaling it by `w`, with unit
    # variance for binary components
    cov = inv_via_chol_with_gersh(error_cov_inv.reshape(ndpost, k, k))

    sdev = latent_sdev(cov, w)
    mean_samples = conditional_mean(latent, sdev, binary)

    if kind in LATENT_PREDICTIONS:
        out = summarize_samples(kind, latent, level)
    elif kind in MEAN_PREDICTIONS:
        out = summarize_samples(kind, mean_samples, level)
    else:
        out = summarize_outcome(
            kind,
            latent=latent,
            mean_samples=mean_samples,
            cov=cov,
            sdev=sdev,
            w=w,
            binary=binary,
            level=level,
        )

    # remove the k = 1 axes if the outcome is univariate, they are always
    # just before the axis of the test points
    if univariate:
        out = out.squeeze((-3, -2) if kind in COV_PREDICTIONS else -2)

    return out


def summarize_samples(
    kind: PredictKind, samples: Float32[Array, 'ndpost k m'], level: FloatLike | None
) -> MultivariatePrediction:
    """Compute a ``latent_*`` or ``mean*`` kind from the samples of its quantity."""
    match kind:
        case PredictKind.latent_samples | PredictKind.mean_samples:
            out = samples
        case PredictKind.latent_mean | PredictKind.mean:
            out = samples.mean(0)
        case PredictKind.latent_cov | PredictKind.mean_cov:
            out = sample_cov(samples)
        case PredictKind.latent_var | PredictKind.mean_var:
            out = samples.var(0)
        case PredictKind.latent_sdev | PredictKind.mean_sdev:
            out = samples.std(0)
        case PredictKind.latent_interval | PredictKind.mean_interval:
            tail = tail_probability(level)
            out = samples_quantile(samples, jnp.stack([tail, 1 - tail]))
    return out


def summarize_outcome(  # noqa: C901, the match over the kinds
    kind: PredictKind,
    *,
    latent: Float32[Array, 'ndpost k m'],
    mean_samples: Float32[Array, 'ndpost k m'],
    cov: Float32[Array, 'ndpost k k'],
    sdev: Float32[Array, 'ndpost k m'],
    w: Float32[Array, 'k m'],
    binary: Bool[Array, ' k'],
    level: FloatLike | None,
) -> MultivariatePrediction:
    """Compute a ``cond_*`` or ``outcome_*`` kind, other than ``outcome_samples``.

    `cov` is the covariance of the latent error before scaling it by `w`, and
    `sdev` its marginal sdev after.
    """
    # variance of the outcome given the parameters
    var = jnp.where(
        binary[:, None], mean_samples * (1 - mean_samples), jnp.square(sdev)
    )

    match kind:
        case PredictKind.cond_cov_samples:
            out = conditional_cov(cov, w, var, binary)
        case PredictKind.cond_var_samples:
            out = var
        case PredictKind.cond_sdev_samples:
            out = jnp.sqrt(var)
        case PredictKind.cond_cov:
            # the conditional covariance is linear in `cov` and `var`
            out = conditional_cov(cov.mean(0), w, var.mean(0), binary)
        case PredictKind.cond_var:
            out = var.mean(0)
        case PredictKind.cond_sdev:
            out = jnp.sqrt(var.mean(0))
        case PredictKind.outcome_cov:
            cond = conditional_cov(cov.mean(0), w, var.mean(0), binary)
            out = cond + sample_cov(mean_samples)
        case PredictKind.outcome_var:
            out = var.mean(0) + mean_samples.var(0)
        case PredictKind.outcome_sdev:
            out = jnp.sqrt(var.mean(0) + mean_samples.var(0))
        case PredictKind.outcome_interval:
            interval = mixture_interval(latent, sdev, level)
            out = jnp.where(binary[:, None], jnp.nan, interval)
    return out


def binary_mask(
    k: int, binary_indices: Int32[Array, ' kb'] | None, has_binary: bool
) -> Bool[Array, ' k']:
    """Return a mask of the binary outcome components."""
    if not has_binary:
        return jnp.zeros(k, bool)
    elif binary_indices is None:
        return jnp.ones(k, bool)
    else:
        return jnp.zeros(k, bool).at[binary_indices].set(True, unique_indices=True)


def latent_sdev(
    cov: Float32[Array, 'ndpost k k'], w: Float32[Array, 'k m']
) -> Float32[Array, 'ndpost k m']:
    """Marginal sdev of the latent error, given its covariance before scaling by `w`."""
    var = jnp.diagonal(cov, axis1=-2, axis2=-1)
    return jnp.sqrt(var)[:, :, None] * w


def conditional_mean(
    latent: Float32[Array, 'ndpost k m'],
    sdev: Float32[Array, 'ndpost k m'],
    binary: Bool[Array, ' k'],
) -> Float32[Array, 'ndpost k m']:
    """Mean of the outcome given the parameters, P(y=1) on binary components."""
    return jnp.where(binary[:, None], ndtr(latent / sdev), latent)


def conditional_cov(
    cov: Float32[Array, '*batch k k'],
    w: Float32[Array, 'k m'],
    var: Float32[Array, '*batch k m'],
    binary: Bool[Array, ' k'],
) -> Float32[Array, '*batch k k m']:
    """Covariance of the outcome given the parameters.

    `cov` is the covariance of the latent error before scaling it by `w`, and
    `var` the variance of the outcome.
    """
    *_, k, _ = cov.shape
    out = cov[..., :, :, None] * w[:, None, :] * w[None, :, :]
    # binary components are independent of the others, with variance `var`
    continuous = ~binary
    out = jnp.where(continuous[:, None, None] & continuous[None, :, None], out, 0.0)
    diagonal = jnp.eye(k, dtype=bool)[:, :, None]
    return jnp.where(diagonal, var[..., :, None, :], out)


def sample_cov(samples: Float32[Array, 'ndpost k m']) -> Float32[Array, 'k k m']:
    """Covariance across the components of the empirical distribution of `samples`."""
    num_samples, _, _ = samples.shape
    dev = samples - samples.mean(0)
    return jnp.einsum('sim,sjm->ijm', dev, dev) / num_samples


def mixture_interval(
    loc: Float32[Array, 'ndpost k m'],
    scale: Float32[Array, 'ndpost k m'],
    level: FloatLike | None,
) -> Float32[Array, '2 k m']:
    """Equal-tailed interval of an equal-weight mixture of normal distributions."""
    tail = tail_probability(level)
    prob = jnp.stack([tail, 1 - tail])[:, None, None]

    # the quantile of the mixture is between the extreme quantiles of the
    # components, and bisection keeps it inside the bracket
    quantiles = loc + scale * ndtri(prob)[:, None, :, :]
    bracket = quantiles.min(1), quantiles.max(1)

    def bisect(
        _: Int32[Array, ''],
        bracket: tuple[Float32[Array, '2 k m'], Float32[Array, '2 k m']],
    ) -> tuple[Float32[Array, '2 k m'], Float32[Array, '2 k m']]:
        lo, hi = bracket
        mid = (lo + hi) / 2
        cdf = ndtr((mid[:, None, :, :] - loc) / scale).mean(1)
        below = cdf < prob
        return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

    # halve the bracket until it's narrower than the float resolution of its
    # initial width
    num_steps = jnp.finfo(loc.dtype).nmant + 2
    lo, hi = lax.fori_loop(0, num_steps, bisect, bracket)
    return (lo + hi) / 2


def _flatten_chain_sample(
    arr: Float[Array, '*shape'], *, has_chains: bool
) -> Float[Array, '*flat_shape']:
    """Fold the chain axis into the sample axis, matching `predict_latent`'s layout."""
    if has_chains:
        return lax.collapse(arr, 0, 2)
    else:
        return arr


@jit(static_argnames='has_binary')
def sample_outcome(
    key: Key[Array, ''],
    trace: MainTrace,
    latent: Float32[Array, 'ndpost m'] | Float32[Array, 'ndpost k m'],
    *,
    error_scale: Float32[Array, ' m'] | Float32[Array, 'k m'] | None,
    binary_indices: Int32[Array, ' kb'] | None,
    has_binary: bool,
) -> Float32[Array, 'ndpost m'] | Float32[Array, 'ndpost k m']:
    """Sample from the posterior predictive distribution."""
    prec = trace.error_cov_inv

    if latent.ndim > 2:  # multivariate case
        error_cov_inv = lax.collapse(prec, 0, -2)

        # Cholesky of precision: error_cov_inv = L @ L^T
        L = chol_with_gersh(error_cov_inv)  # (ndpost, k, k)

        # Sample z ~ N(0, I) and solve L^T @ error = z
        # so error = L^{-T} z ~ N(0, L^{-T} L^{-1}) = N(0, Sigma)
        z = random.normal(key, latent.shape)  # (ndpost, k, m)
        error = solve_triangular(L, z, trans='T', lower=True)  # (ndpost, k, m)
        if error_scale is not None:
            # error_scale is (m,) or (k, m) so it always broadcasts right
            error *= error_scale
    else:  # univariate
        # pure binary probit has unit-scale latent error; continuous scales it
        # by `sigma`. Either way, optionally rescaled per datapoint by error_scale.
        error = random.normal(key, latent.shape)
        if not has_binary:
            sigma = jnp.sqrt(jnp.reciprocal(prec)).reshape(-1)
            error *= sigma[..., None]
        if error_scale is not None:
            error *= error_scale[None, :]

    outcome = latent + error

    # convert binary outcomes via latent probit thresholding
    if binary_indices is not None:
        idx = jnp.s_[..., binary_indices, :]
        outcome = outcome.at[idx].set(
            jnp.where(outcome[idx] > 0, 1.0, 0.0), unique_indices=True
        )
    elif has_binary:
        outcome = jnp.where(outcome > 0, 1.0, 0.0)

    return outcome


def score_basis(kind: ScoreKind, target: ScoreTarget) -> PredictKind:
    """Return the kind of predictions a score is computed from."""
    match target:
        case ScoreTarget.latent:
            out = PredictKind.latent_samples
        case ScoreTarget.mean:
            out = PredictKind.mean_samples
        case ScoreTarget.outcome if kind in (
            ScoreKind.mse,
            ScoreKind.rmse,
            ScoreKind.r2,
            ScoreKind.brier,
        ):
            # the point prediction of the outcome is its mean
            out = PredictKind.mean
        case ScoreTarget.outcome:
            out = PredictKind.outcome_samples
    return out


@jit(static_argnames=('has_binary', 'kind', 'target'))
def score(
    latent: Float32[Array, 'ndpost m'] | Float32[Array, 'ndpost k m'],
    error_cov_inv: Float32[Array, '*chains_and_samples']
    | Float32[Array, '*chains_and_samples k k'],
    truth: Float32[Array, ' m'] | Float32[Array, 'k m'],
    *,
    error_scale: Float32[Array, ' m'] | Float32[Array, 'k m'] | None,
    binary_indices: Int32[Array, ' kb'] | None,
    has_binary: bool,
    kind: ScoreKind,
    target: ScoreTarget,
    level: FloatLike | None,
) -> (
    Float32[Array, '']
    | Float32[Array, ' k']
    | Float32[Array, ' m']
    | Float32[Array, 'k m']
    | Float32[Array, 'ndpost m']
    | Float32[Array, 'ndpost k m']
):
    """Implement `Bart.score` given the latent samples at the test points."""
    # bring the univariate case to the multivariate layout with k = 1
    univariate = truth.ndim == 1
    if univariate:
        latent = latent[:, None, :]
        truth = truth[None, :]
    ndpost, k, _ = latent.shape
    prec = error_cov_inv.reshape(ndpost, k, k)
    w = jnp.broadcast_to(1.0 if error_scale is None else error_scale, truth.shape)
    binary = binary_mask(k, binary_indices, has_binary)

    # binary outcomes are booleans like `y_train`, the other truths are used as is
    if target is ScoreTarget.outcome:
        truth = jnp.where(binary[:, None], truth != 0, truth)

    # marginal sdev of the latent error, with unit variance for binary components
    sdev = latent_sdev(inv_via_chol_with_gersh(prec), w)

    if kind in DENSITY_KINDS:
        out = density_score(
            kind, latent=latent, prec=prec, y=truth, w=w, sdev=sdev, binary=binary
        )
    else:
        out = component_score(
            kind,
            target,
            latent=latent,
            mean_samples=conditional_mean(latent, sdev, binary),
            sdev=sdev,
            truth=truth,
            binary=binary,
            level=level,
        )

    # remove k=1 axis if the input was scalar
    if univariate and kind not in JOINT_KINDS:
        k_axis = 1 if kind in (ScoreKind.loglik, ScoreKind.loglik_marginal) else 0
        out = out.squeeze(k_axis)

    return out


def density_score(
    kind: ScoreKind,
    *,
    latent: Float32[Array, 'ndpost k m'],
    prec: Float32[Array, 'ndpost k k'],
    y: Float32[Array, 'k m'],
    w: Float32[Array, 'k m'],
    sdev: Float32[Array, 'ndpost k m'],
    binary: Bool[Array, ' k'],
) -> (
    Float32[Array, '']
    | Float32[Array, ' k']
    | Float32[Array, ' m']
    | Float32[Array, 'k m']
    | Float32[Array, 'ndpost m']
    | Float32[Array, 'ndpost k m']
):
    """Compute the scores based on the density of the outcome."""
    # `y` must be an outcome if we arrive here, it's not a mean or a latent

    # binary components: P(y = 1) = Phi(latent / sdev)
    sign = 2 * y - 1
    probit = jnp.where(binary[:, None], log_ndtr(sign * latent / sdev), 0.0)

    if kind in JOINT_KINDS:
        loglik = joint_normal_loglik(latent=latent, prec=prec, y=y, w=w, binary=binary)
        loglik += probit.sum(1)
    else:
        normal = norm.logpdf(y, latent, sdev)
        loglik = jnp.where(binary[:, None], probit, normal)

    lpd = logmeanexp(loglik, axis=0)

    match kind:
        case ScoreKind.loglik | ScoreKind.loglik_joint | ScoreKind.loglik_marginal:
            out = loglik
        case ScoreKind.lpd | ScoreKind.lpd_joint | ScoreKind.lpd_marginal:
            out = lpd
        case ScoreKind.mlpd | ScoreKind.mlpd_joint | ScoreKind.mlpd_marginal:
            out = lpd.mean(-1)
        case ScoreKind.logloss:
            out = -lpd.mean(-1)

    return out


def joint_normal_loglik(
    *,
    latent: Float32[Array, 'ndpost k m'],
    prec: Float32[Array, 'ndpost k k'],
    y: Float32[Array, 'k m'],
    w: Float32[Array, 'k m'],
    binary: Bool[Array, ' k'],
) -> Float32[Array, 'ndpost m']:
    """Compute the log density of the continuous components, joint across them."""
    # the error is normal with covariance D Sigma D, D = diag(w). The latent
    # errors of the binary components are independent of the others with unit
    # variance, so their rows and columns of `prec` are those of the identity,
    # and zeroing their residuals drops them out.
    continuous = ~binary[:, None]
    resid = jnp.where(continuous, (y - latent) / w, 0.0)
    L = chol_with_gersh(prec)  # prec = L L^T
    quad = jnp.square(jnp.einsum('sjl,sjm->slm', L, resid)).sum(1)
    logdet = _logdet_from_chol(L)
    log_w = jnp.where(continuous, jnp.log(w), 0.0).sum(0)
    num_continuous = jnp.count_nonzero(continuous)
    out = 0.5 * (logdet[:, None] - quad - num_continuous * jnp.log(2 * jnp.pi))
    return out - log_w


def component_score(  # noqa: C901, the match over the kinds
    kind: ScoreKind,
    target: ScoreTarget,
    *,
    latent: Float32[Array, 'ndpost k m'],
    mean_samples: Float32[Array, 'ndpost k m'],
    sdev: Float32[Array, 'ndpost k m'],
    truth: Float32[Array, 'k m'],
    binary: Bool[Array, ' k'],
    level: FloatLike | None,
) -> Float32[Array, ' k'] | Float32[Array, 'k m']:
    """Compute the scores which are separate for each component."""
    # the point prediction of the outcome is its mean
    samples = latent if target is ScoreTarget.latent else mean_samples
    sq_err = jnp.square(truth - samples.mean(0))
    mse = sq_err.mean(-1)
    outcome = target is ScoreTarget.outcome

    match kind:
        case ScoreKind.mse:
            out = mse
        case ScoreKind.rmse:
            out = jnp.sqrt(mse)
        case ScoreKind.r2:
            out = 1 - mse / jnp.var(truth, axis=-1)
        case ScoreKind.brier:
            out = jnp.where(binary, mse, jnp.nan)
        case ScoreKind.crps if outcome:
            # the CRPS of a Bernoulli is the squared error of the probability
            crps = crps_normal_mixture(truth, latent, sdev)
            out = jnp.where(binary[:, None], sq_err, crps).mean(-1)
        case ScoreKind.crps:
            out = crps_samples(truth, samples).mean(-1)
        case ScoreKind.pit if outcome:
            pit = ndtr((truth - latent) / sdev).mean(0)
            out = jnp.where(binary[:, None], jnp.nan, pit)
        case ScoreKind.pit:
            out = samples_cdf(samples, truth)
        case ScoreKind.coverage if outcome:
            # the interval is of the mixture, whose cdf is the mean of the cdfs
            cdf = ndtr((truth - latent) / sdev).mean(0)
            tail = tail_probability(level)
            coverage = ((cdf >= tail) & (cdf <= 1 - tail)).mean(-1)
            out = jnp.where(binary, jnp.nan, coverage)
        case ScoreKind.coverage:
            tail = tail_probability(level)
            lo, hi = samples_quantile(samples, jnp.stack([tail, 1 - tail]))
            out = ((lo <= truth) & (truth <= hi)).mean(-1)

    return out


def tail_probability(level: FloatLike | None) -> FloatLike:
    """Probability outside an equal-tailed interval on each side."""
    assert level is not None  # checked by `Bart.score` and `Bart.predict`
    return (1 - level) / 2


def samples_cdf(
    samples: Float32[Array, ' num_samples *shape'], x: Float32[Array, '*shape']
) -> Float32[Array, '*shape']:
    """Cumulative distribution function of `samples`, interpolated, evaluated at `x`.

    The interpolated distribution puts mass 1 / num_samples uniformly on each
    gap between consecutive samples, and 1 / (2 num_samples) on the smallest
    and on the largest sample. Its quantile function is `samples_quantile`.
    """
    num_samples, *_ = samples.shape
    xs = jnp.sort(samples, axis=0)
    left = xs[:-1, ...]
    right = xs[1:, ...]

    # each gap between consecutive samples carries 1 / num_samples uniformly,
    # or as an atom if the samples are tied
    gap = right - left
    positive = gap > 0
    in_gap = jnp.clip((x - left) / jnp.where(positive, gap, 1.0), 0.0, 1.0)
    in_gap = jnp.where(positive, in_gap, x >= left)

    # plus 1 / (2 num_samples) on each of the extreme samples
    ends = 0.5 * (x >= xs[0, ...]) + 0.5 * (x >= xs[-1, ...])
    return (ends + in_gap.sum(0)) / num_samples


def samples_quantile(
    samples: Float32[Array, ' num_samples *shape'], prob: Float32[Array, ' q']
) -> Float32[Array, ' q *shape']:
    """Quantiles of `samples` like ``numpy.quantile(..., method='hazen')``.

    The sorted samples are the quantiles at ``(r + 1/2) / num_samples``, for r
    = 0, ..., num_samples - 1, with linear interpolation in between, and the
    extreme samples beyond.
    """
    num_samples, *_ = samples.shape
    xs = jnp.sort(samples, axis=0)
    pos = jnp.clip(num_samples * prob - 0.5, 0, num_samples - 1)
    below = jnp.floor(pos).astype(jnp.int32)
    above = jnp.minimum(below + 1, num_samples - 1)
    weight = (pos - below).reshape(pos.shape + (1,) * (xs.ndim - 1))
    return xs[below, ...] + weight * (xs[above, ...] - xs[below, ...])


def crps_normal_mixture(
    y: Float32[Array, '*shape'],
    loc: Float32[Array, ' num_samples *shape'],
    scale: Float32[Array, ' num_samples *shape'],
) -> Float32[Array, '*shape']:
    """CRPS of an equal-weight mixture of normal distributions, evaluated at `y`.

    Use ``CRPS(F, y) = E|X - y| - E|X - X'| / 2``, with X, X' ~ F independent
    (Gneiting & Raftery 2007, eq. 21), which is closed-form for normals.
    """
    num_samples, *_ = loc.shape
    to_y = mean_abs_normal(y - loc, scale).mean(0)

    # sum E|X_s - X_t| over the sample pairs (s, t), looping over the offset t - s
    # mod num_samples; the offsets r and num_samples - r give the same terms
    def add_offset(
        r: Int32[Array, ''], acc: Float32[Array, '*shape']
    ) -> Float32[Array, '*shape']:
        loc_r = jnp.roll(loc, r, axis=0)
        scale_r = jnp.roll(scale, r, axis=0)
        pair_scale = jnp.hypot(scale, scale_r)
        terms = mean_abs_normal(loc - loc_r, pair_scale).sum(0)
        return acc + jnp.where(2 * r == num_samples, 1, 2) * terms

    # at offset 0, E|N(0, 2 scale^2)| = 2 scale / sqrt(pi)
    diagonal = 2 * lax.rsqrt(jnp.pi) * scale.sum(0)
    # loop instead of vectorizing to keep the memory linear in num_samples
    pairs = lax.fori_loop(1, num_samples // 2 + 1, add_offset, diagonal)
    # float to avoid overflowing int32
    return to_y - pairs / (2.0 * num_samples * num_samples)


def mean_abs_normal(
    loc: Float32[Array, '*shape'], scale: Float32[Array, '*shape']
) -> Float32[Array, '*shape']:
    """Compute ``E|X|`` with ``X ~ N(loc, scale^2)``."""
    z = loc / scale
    return loc * (2 * ndtr(z) - 1) + 2 * scale * norm.pdf(z)


def crps_samples(
    y: Float32[Array, '*shape'], samples: Float32[Array, ' num_samples *shape']
) -> Float32[Array, '*shape']:
    """CRPS of the empirical distribution of `samples`, evaluated at `y`.

    Use ``CRPS(F, y) = E|X - y| - E|X - X'| / 2`` as `crps_normal_mixture`,
    with the sum over the pairs of samples computed from the sorted samples.
    """
    num_samples, *_ = samples.shape
    # center to reduce the rounding errors in the sum over pairs
    center = samples.mean(0)
    x = jnp.sort(samples - center, axis=0)
    to_y = jnp.abs(x - (y - center)).mean(0)
    # sum_{s,t} |x_s - x_t| = 2 sum_r (2r - S + 1) x_(r), r = 0, ..., S - 1
    weight = 2 * jnp.arange(num_samples) - (num_samples - 1)
    pairs = 2 * jnp.einsum('s,s...->...', weight, x)
    # float to avoid overflowing int32
    return to_y - pairs / (2.0 * num_samples * num_samples)
