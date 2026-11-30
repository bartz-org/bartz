# bartz/src/bartz/stochtree/_bcf.py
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

"""Implement class `BCFModel` that mimics the Python package stochtree."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

# WORKAROUND(python<3.15): use frozendict instead of MappingProxyType
from types import MappingProxyType
from typing import Any, Literal, overload
from warnings import warn

from jax import numpy as jnp
from jax.scipy.special import ndtri
from jaxtyping import Array, Float, Float32, Real

from bartz._interface import Series
from bartz._jaxext import forbid_x64, jit
from bartz.bcf import bcf
from bartz.bcf._bcf import any_not_binary, fold_chains
from bartz.mcmcstep._state import ArrayLike, FloatLike
from bartz.prepcovars import RangeEvenBinner
from bartz.stochtree._preprocess import DataFrame, Preprocessor
from bartz.stochtree._stochtree import (
    BaseForestParams,
    BaseGeneralParams,
    BaseModel,
    Covariates,
    NotSampledError,
    _coerce_response,
    build_dataclass,
    check_interval_scale,
    check_level,
    check_predict_args,
    check_rows,
    fit_covariates,
    fixed_error_init_kw,
    get_leaf_scale_samples,
    join_terms,
    not_sampled_msg,
    pack_terms,
    prediction_interval,
    prepare_x,
    quantile_lines,
    random_keys,
    requested_terms,
    resolve_variance_prior,
    select_covariates,
    summarize_predictions,
    summarize_samples,
    transform_prediction,
    unsupported_sampler_args,
)

PropensityCovariate = Literal['none', 'prognostic', 'treatment_effect', 'both']


@dataclass(frozen=True, kw_only=True)
class BCFGeneralParams(BaseGeneralParams):
    """Mirror of stochtree's ``general_params`` dict of `BCFModel.sample`, with the keys bartz handles."""

    sigma2_global_init: FloatLike | None = None
    """Starting value of the global error variance. If `None` (default), uses ``var(resid_train)`` for continuous and ``1.0`` for probit."""

    propensity_covariate: PropensityCovariate = 'prognostic'
    """The forests that split on the propensity score, which then has splitting weight ``1 / p``, with ``p`` the number of columns of `X_train`. Unless ``'none'``, `propensity_train` is required."""

    adaptive_coding: bool = False
    """Whether to code the treatment as ``b_0 (1 - Z) + b_1 Z``, sampling ``b_0`` and ``b_1`` with independent priors ``N(0, 1/2)``, truncated to ``|b| >= 0.01``. Ignored if `Z_train` is constant."""

    control_coding_init: FloatLike = -0.5
    """Initial value of ``b_0`` with adaptive coding."""

    treated_coding_init: FloatLike = 0.5
    """Initial value of ``b_1`` with adaptive coding."""

    def __post_init__(self) -> None:
        if self.propensity_covariate not in (
            'none',
            'prognostic',
            'treatment_effect',
            'both',
        ):
            msg = (
                "propensity_covariate must be one of 'prognostic',"
                " 'treatment_effect', 'both', or 'none'"
            )
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class PrognosticForestParams(BaseForestParams):
    """Mirror of stochtree's ``prognostic_forest_params`` dict, restricted to the keys bartz handles."""

    num_trees: int = 250
    """Number of trees in the prognostic forest."""

    sigma2_leaf_init: FloatLike | None = None
    """Initial leaf variance. If `None`, matches stochtree's defaults of ``2 * var(resid_train) / num_trees`` for continuous and ``1 / num_trees`` for probit."""

    sigma2_leaf_scale: FloatLike | None = None
    """Twice the scale parameter of the inverse-gamma prior on the leaf variance. If `None`, defaults to ``var(resid_train) / num_trees`` for continuous and ``1 / num_trees`` for probit."""


@dataclass(frozen=True, kw_only=True)
class TreatmentEffectForestParams(BaseForestParams):
    """Mirror of stochtree's ``treatment_effect_forest_params`` dict, restricted to the keys bartz handles."""

    num_trees: int = 100
    """Number of trees in the treatment effect forest."""

    alpha: FloatLike = 0.25
    """Tree split prior base."""

    beta: FloatLike = 3.0
    """Tree split prior decay."""

    max_depth: int = 5
    """Maximum tree depth. Must be a non-negative integer at most ``16``."""

    sample_sigma2_leaf: bool = False
    """Whether to sample the leaf variance with an inverse-gamma prior, or hold it fixed at `sigma2_leaf_init`."""

    sigma2_leaf_init: FloatLike | None = None
    """Initial leaf variance. If `None`, matches stochtree's defaults of ``var(resid_train) / (2 * num_trees)`` for continuous and ``square(delta_max / (q * phi(0))) / num_trees`` for probit, with ``q = Phi^-1(0.84135) ≈ 1``."""

    sigma2_leaf_scale: FloatLike | None = None
    """Twice the scale parameter of the inverse-gamma prior on the leaf variance. If `None`, defaults to ``var(resid_train) / (2 * num_trees)`` for continuous and ``1 / (2 * num_trees)`` for probit."""

    delta_max: FloatLike = 0.9
    """Maximum plausible treatment effect on the probability scale, setting the default `sigma2_leaf_init` for probit."""

    sample_intercept: bool = True
    """Whether to sample a global treatment effect intercept ``tau_0``, included in the treatment effect."""

    tau_0_prior_var: FloatLike | None = None
    """Variance of the normal prior on ``tau_0``. If `None`, ``var(resid_train)``."""


# the terms of `BCFModel.predict` and their keys in its output
BCF_TERMS: Mapping[str, str] = MappingProxyType(
    {
        'y_hat': 'y_hat',
        'mu': 'mu_hat',
        'tau': 'tau_hat',
        'prognostic_function': 'prognostic_function',
        'cate': 'cate',
    }
)

# the terms of `BCFModel.extract_parameter`, their attributes and descriptions
BCF_PARAMETERS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        **dict.fromkeys(
            ('sigma2', 'global_error_scale', 'sigma2_global'),
            ('global_var_samples', 'global variance parameter samples'),
        ),
        **dict.fromkeys(
            ('sigma2_leaf_mu', 'leaf_scale_mu', 'mu_leaf_scale'),
            (
                'leaf_scale_mu_samples',
                'prognostic forest leaf variance parameter samples',
            ),
        ),
        **dict.fromkeys(
            ('sigma2_leaf_tau', 'leaf_scale_tau', 'tau_leaf_scale'),
            (
                'leaf_scale_tau_samples',
                'treatment effect forest leaf variance parameter samples',
            ),
        ),
        'adaptive_coding': ('_coding_samples', 'adaptive coding parameter samples'),
        'y_hat_train': ('y_hat_train', 'in-sample mean function prediction samples'),
        'y_hat_test': ('y_hat_test', 'test set mean function prediction samples'),
        **dict.fromkeys(
            ('tau_hat_train', 'cate_train'),
            ('tau_hat_train', 'in-sample treatment effect forest predictions'),
        ),
        **dict.fromkeys(
            ('tau_hat_test', 'cate_test'),
            ('tau_hat_test', 'test set treatment effect forest predictions'),
        ),
        **dict.fromkeys(
            ('mu_hat_train', 'prognostic_function_train'),
            ('mu_hat_train', 'in-sample prognostic function predictions'),
        ),
        **dict.fromkeys(
            ('mu_hat_test', 'prognostic_function_test'),
            ('mu_hat_test', 'test set prognostic function predictions'),
        ),
        **dict.fromkeys(
            ('tau_0', 'treatment_intercept', 'tau_intercept'),
            ('tau_0_samples', 'treatment effect intercept (tau_0) samples'),
        ),
    }
)

BCFTerm = Literal['y_hat', 'mu', 'tau', 'prognostic_function', 'cate', 'all']


class BCFModel(BaseModel):
    R"""
    Bayesian Causal Forests with a `stochtree`-compatible interface, powered by bartz.

    This class mimics `stochtree.BCFModel` with `bartz.bcf.bcf`. Like for
    `BARTModel`, the `stochtree` defaults of 0 burnin and 100 saved MCMC
    iterations are best changed::

        m = BCFModel()
        m.sample(X, Z, y, pihat, num_gfr=0, num_burnin=1000, num_mcmc=1000)
        cate = m.predict(X_new, Z_new, pihat_new, terms='cate', type='mean')

    See `BCFGeneralParams`, `PrognosticForestParams`, and
    `TreatmentEffectForestParams` for the supported keys in the
    ``general_params``, ``prognostic_forest_params``, and
    ``treatment_effect_forest_params`` dicts.

    Notes
    -----
    The differences from `stochtree` listed in `BARTModel` apply, and in
    addition:

    - The treatment must be binary, coded as 0 / 1.
    - The propensity score is not estimated internally, so ``propensity_train``
      is required unless ``general_params['propensity_covariate']`` is
      ``'none'``.
    - The prior of the adaptive coding weights is truncated to ``|b| >= 0.01``.
    - The output of `predict` contains only the requested terms.
    """

    p_x: int
    """Number of covariates after preprocessing, e.g., after one-hot encoding, excluding the propensity score."""

    treatment_dim: int
    """Number of treatment variables (always ``1``)."""

    multivariate_treatment: bool
    """Whether there are multiple treatment variables (always ``False``)."""

    binary_treatment: bool
    """Whether `Z_train` has both values 0 and 1."""

    adaptive_coding: bool
    """Whether adaptive coding was used."""

    propensity_covariate: PropensityCovariate
    """The forests that split on the propensity score."""

    internal_propensity_model: bool
    """Whether the propensity score was estimated internally (always ``False``)."""

    sample_tau_0: bool
    """Whether the treatment effect intercept is sampled."""

    sample_sigma2_leaf_mu: bool
    """Whether the leaf variance of the prognostic forest is sampled."""

    sample_sigma2_leaf_tau: bool
    """Whether the leaf variance of the treatment effect forest is sampled."""

    leaf_scale_mu_samples: Float32[Array, ' num_samples'] | None
    """Posterior samples of the leaf variance of the prognostic forest, in the standardized outcome scale, or `None` if not sampled."""

    leaf_scale_tau_samples: Float32[Array, ' num_samples'] | None
    """Posterior samples of the leaf variance of the treatment effect forest, in the standardized outcome scale, or `None` if not sampled."""

    tau_0_samples: Float32[Array, '1 num_samples'] | None
    """Posterior samples of the treatment effect intercept, or `None` if not sampled."""

    b0_samples: Float32[Array, ' num_samples'] | None
    """Posterior samples of the coding weight of untreated units, or `None` without adaptive coding."""

    b1_samples: Float32[Array, ' num_samples'] | None
    """Posterior samples of the coding weight of treated units, or `None` without adaptive coding."""

    mu_hat_train: Float32[Array, 'n num_samples']
    """Posterior samples of the prognostic function at the training points."""

    tau_hat_train: Float32[Array, 'n num_samples']
    """Posterior samples of the treatment effect at the training points."""

    mu_hat_test: Float32[Array, 'm num_samples'] | None
    """Posterior samples of the prognostic function at the test points, or `None`."""

    tau_hat_test: Float32[Array, 'm num_samples'] | None
    """Posterior samples of the treatment effect at the test points, or `None`."""

    _bcf: bcf
    _coding_samples: Float32[Array, '2 num_samples'] | None

    @forbid_x64
    def sample(
        self,
        X_train: Real[ArrayLike, 'n p'] | DataFrame,
        Z_train: Real[ArrayLike, ' n'] | Series,
        y_train: Real[ArrayLike, ' n'] | Series,
        propensity_train: Float[ArrayLike, ' n'] | Series | None = None,
        *,
        X_test: Real[ArrayLike, 'm p'] | DataFrame | None = None,
        Z_test: Real[ArrayLike, ' m'] | Series | None = None,
        propensity_test: Float[ArrayLike, ' m'] | Series | None = None,
        observation_weights: Float[ArrayLike, ' n'] | Series | None = None,
        num_gfr: int,
        num_burnin: int = 0,
        num_mcmc: int = 100,
        general_params: Mapping[str, Any] | None = None,
        prognostic_forest_params: Mapping[str, Any] | None = None,
        treatment_effect_forest_params: Mapping[str, Any] | None = None,
        bcf_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        """Fit the model.

        Parameters
        ----------
        X_train
            Training covariates with shape ``(n, p)``, like in
            `BARTModel.sample`.
        Z_train
            Training treatment assignments of length ``n``, 0 or 1.
        y_train
            Training outcomes of length ``n``.
        propensity_train
            Training propensity scores of length ``n``. Required unless
            ``general_params['propensity_covariate']`` is ``'none'``, else
            ignored.
        X_test
            Optional test covariates; if given, predictions are cached on
            them in `mu_hat_test`, `tau_hat_test`, and `y_hat_test`.
        Z_test
            Test treatment assignments, required with `X_test`.
        propensity_test
            Test propensity scores, required with `X_test` if
            `propensity_train` is.
        observation_weights
            Not supported, must be `None`.
        num_gfr
            Number of grow-from-root iterations. Must be set explicitly to ``0``.
        num_burnin
            Number of MCMC burn-in iterations. Recommended to set it to 1000.
        num_mcmc
            Number of retained MCMC iterations per chain. Recommended to set it
            to 1000.
        general_params
            Optional override for the keys of `BCFGeneralParams`.
        prognostic_forest_params
            Optional override for the keys of `PrognosticForestParams`.
        treatment_effect_forest_params
            Optional override for the keys of `TreatmentEffectForestParams`.
        bcf_kwargs
            Additional arguments forwarded to `bartz.bcf.bcf`.

        Raises
        ------
        NotImplementedError
            If ``num_gfr`` is non-zero, `observation_weights` is set,
            `Z_train` is not binary, or `propensity_train` is missing.

        Notes
        -----
        The signature mirrors `stochtree.BCFModel.sample`, restricted to the
        arguments bartz supports. This method invokes `bartz.bcf.bcf` under
        the hood.
        """
        msg = unsupported_sampler_args(num_gfr, observation_weights)
        if msg is not None:
            raise NotImplementedError(msg)

        gp = build_dataclass(BCFGeneralParams, general_params, 'general_params')
        pfp = build_dataclass(
            PrognosticForestParams, prognostic_forest_params, 'prognostic_forest_params'
        )
        tfp = build_dataclass(
            TreatmentEffectForestParams,
            treatment_effect_forest_params,
            'treatment_effect_forest_params',
        )
        is_probit = gp.outcome_model.outcome == 'binary'
        use_propensity = gp.propensity_covariate != 'none'

        cov = fit_covariates(X_train, gp.variable_weights)
        y = _coerce_response(y_train, name='y_train')
        check_rows(cov.X, y, 'y_train')
        Z, binary_treatment = check_treatment(Z_train, cov.X)
        pihat = check_propensity(propensity_train, cov.X, use_propensity)
        if X_test is None:
            test = None
        else:
            test = prepare_inputs(
                X_test,
                Z_test,
                propensity_test,
                preprocessor=cov.preprocessor,
                use_propensity=use_propensity,
                suffix='_test',
            )

        adaptive_coding = gp.adaptive_coding
        if adaptive_coding and not binary_treatment:
            msg = (
                'Adaptive coding is only compatible with binary (univariate)'
                ' treatment and, as a result, will be ignored in sampling this'
                ' model'
            )
            warn(msg)
            adaptive_coding = False

        sample_sigma2_global = gp.sample_sigma2_global and not is_probit
        prior_kw, sigma2_init = resolve_priors(
            gp, pfp, tfp, y, adaptive_coding=adaptive_coding
        )
        keys = random_keys(gp.random_seed)

        kwargs: dict = dict(
            x_train=cov.X,
            y_train=y.astype(jnp.float32),
            z_train=Z,
            pihat_train=pihat,
            include_pihat_in_mu=gp.propensity_covariate in ('prognostic', 'both'),
            include_pihat_in_tau=gp.propensity_covariate
            in ('treatment_effect', 'both'),
            num_trees_mu=pfp.num_trees,
            num_trees_tau=tfp.num_trees,
            ndpost=num_mcmc,
            nskip=num_burnin,
            keepevery=gp.keep_every,
            num_chains=None if gp.num_chains == 1 else gp.num_chains,
            **prior_kw,
            min_points_per_leaf_mu=pfp.min_samples_leaf,
            min_points_per_leaf_tau=tfp.min_samples_leaf,
            maxdepth_mu=pfp.max_depth,
            maxdepth_tau=tfp.max_depth,
            base_mu=pfp.alpha,
            power_mu=pfp.beta,
            base_tau=tfp.alpha,
            power_tau=tfp.beta,
            varprob_mu=forest_varprob(cov, pfp, use_propensity),
            varprob_tau=forest_varprob(cov, tfp, use_propensity),
            sample_intercept=tfp.sample_intercept,
            adaptive_coding=adaptive_coding,
            standardize=gp.standardize,
            outcome_type='binary' if is_probit else 'continuous',
            binner=partial(RangeEvenBinner, max_bins=256),
            printevery=None,
            seed=keys.pop(),
        )
        kwargs = dict(kwargs, **bcf_kwargs)
        # user-supplied init_kw values win on conflicts
        kwargs = dict(
            kwargs, init_kw=dict(prior_kw['init_kw'], **bcf_kwargs.get('init_kw', {}))
        )
        _bcf = bcf(**kwargs)

        # predicting may raise, so do it before modifying the model
        terms_test = None if test is None else predict_terms(_bcf, *test)

        self._bcf = _bcf

        # read the outcome scale back from `bcf`, which applied it
        y_bar = self._bcf.offset if is_probit else self._bcf._y_mean  # noqa: SLF001
        n_train, p_x = cov.X.shape
        self._store_settings(
            preprocessor=cov.preprocessor,
            ppd_key=keys.pop(),
            outcome_model=gp.outcome_model,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            num_chains=gp.num_chains,
            keep_every=gp.keep_every,
            n_train=n_train,
            sample_sigma2_global=sample_sigma2_global,
            sigma2_init=sigma2_init,
            y_bar=y_bar,
            y_std=self._bcf._y_std,  # noqa: SLF001
            standardize=gp.standardize,
        )
        self.p_x = p_x
        self.treatment_dim = 1
        self.multivariate_treatment = False
        self.binary_treatment = binary_treatment
        self.adaptive_coding = adaptive_coding
        self.propensity_covariate = gp.propensity_covariate
        self.internal_propensity_model = False
        self.sample_tau_0 = tfp.sample_intercept
        self.sample_sigma2_leaf_mu = pfp.sample_sigma2_leaf
        self.sample_sigma2_leaf_tau = tfp.sample_sigma2_leaf
        self._store_outputs(cov, Z, pihat, terms_test)

    def _store_outputs(
        self,
        cov: Covariates,
        Z: Real[Array, ' n'],
        pihat: Float[Array, ' n'] | None,
        terms_test: tuple[
            Float32[Array, 'm num_samples'],
            Float32[Array, 'm num_samples'],
            Float32[Array, 'm num_samples'],
        ]
        | None,
    ) -> None:
        """Populate the public attributes with the outputs of the MCMC."""
        self.mu_hat_train, self.tau_hat_train, self.y_hat_train = self._predict_terms(
            cov.X, Z, pihat
        )
        if terms_test is None:
            self.mu_hat_test = self.tau_hat_test = self.y_hat_test = None
            self.n_test = 0
        else:
            self.mu_hat_test, self.tau_hat_test, self.y_hat_test = terms_test
            self.n_test, _ = self.y_hat_test.shape
        self.has_test = terms_test is not None

        trace = self._bcf._main_trace  # noqa: SLF001
        if self.sample_sigma2_global:
            self.global_var_samples = jnp.square(self._bcf.sigma_trace)
        else:
            self.global_var_samples = None
        if self.sample_sigma2_leaf_mu:
            self.leaf_scale_mu_samples = get_leaf_scale_samples(trace.mu)
        else:
            self.leaf_scale_mu_samples = None
        if self.sample_sigma2_leaf_tau:
            self.leaf_scale_tau_samples = get_leaf_scale_samples(trace.tau)
        else:
            self.leaf_scale_tau_samples = None
        if self.sample_tau_0:
            self.tau_0_samples = fold_chains(trace, 'tau_0')[None, :] * self.y_std
        else:
            self.tau_0_samples = None
        if self.adaptive_coding:
            self._coding_samples = fold_chains(trace, 'b').T
            self.b0_samples, self.b1_samples = self._coding_samples
        else:
            self._coding_samples = self.b0_samples = self.b1_samples = None

    def _prepare_inputs(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series | None,
        propensity: Float[ArrayLike, ' m'] | Series | None,
        *,
        suffix: str = '',
    ) -> tuple[Real[Array, 'm p'], Real[Array, ' m'], Float[Array, ' m'] | None]:
        """Validate the prediction inputs, named with `suffix`, and convert them to arrays."""
        return prepare_inputs(
            X,
            Z,
            propensity,
            preprocessor=self._preprocessor,
            use_propensity=self.propensity_covariate != 'none',
            suffix=suffix,
        )

    def _predict_terms(
        self,
        X: Real[Array, 'm p'],
        Z: Real[Array, ' m'],
        pihat: Float[Array, ' m'] | None,
        *,
        scale: Literal['linear', 'probability'] = 'linear',
        type_: Literal['posterior', 'mean'] = 'posterior',
    ) -> tuple[
        Float32[Array, 'm ...'], Float32[Array, 'm ...'], Float32[Array, 'm ...']
    ]:
        """Return the prognostic function, the treatment effect, and the expected outcome, see `transform_prediction`."""
        return predict_terms(self._bcf, X, Z, pihat, scale=scale, type_=type_)

    @overload
    def predict(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        type: Literal['posterior', 'mean'] = 'posterior',
        terms: Literal['y_hat', 'mu', 'tau', 'prognostic_function', 'cate'],
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> Float32[Array, 'm num_samples'] | Float32[Array, ' m']: ...

    @overload
    def predict(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        type: Literal['posterior', 'mean'] = 'posterior',
        terms: Literal['all'] = 'all',
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> (
        dict[str, Float32[Array, 'm num_samples']] | dict[str, Float32[Array, ' m']]
    ): ...

    @overload
    def predict(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        type: Literal['posterior', 'mean'] = 'posterior',
        terms: Sequence[BCFTerm],
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> (
        Float32[Array, 'm num_samples']
        | Float32[Array, ' m']
        | dict[str, Float32[Array, 'm num_samples']]
        | dict[str, Float32[Array, ' m']]
    ): ...

    @forbid_x64
    def predict(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        type: Literal['posterior', 'mean'] = 'posterior',  # noqa: A002
        terms: BCFTerm | Sequence[BCFTerm] = 'all',
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> (
        Float32[Array, 'm num_samples']
        | Float32[Array, ' m']
        | dict[str, Float32[Array, 'm num_samples']]
        | dict[str, Float32[Array, ' m']]
    ):
        """Predict at new covariates and treatments.

        Parameters
        ----------
        X
            New covariates with shape ``(m, p)``.
        Z
            New treatment assignments of length ``m``.
        propensity
            New propensity scores of length ``m``, required if the model uses
            them, else ignored.
        type
            ``'posterior'`` returns one prediction per posterior sample, with
            shape ``(m, num_samples)``. ``'mean'`` averages the posterior
            samples, returning a vector of shape ``(m,)``.
        terms
            One of ``'y_hat'`` for the expected outcome ``mu + Z * tau``,
            ``'mu'`` or ``'prognostic_function'`` for the prognostic
            function, ``'tau'`` or ``'cate'`` for the treatment effect,
            ``'all'``, or a list. With adaptive coding, the prognostic
            function is the expected outcome at ``Z = 0``.
        scale
            ``'linear'``, or, for probit binary regression, ``'probability'``
            to apply ``Phi`` to each term.

        Returns
        -------
        Either a single jax array (for a single requested term) or a dict keyed by ``'y_hat'``, ``'mu_hat'``, ``'tau_hat'``, ``'prognostic_function'``, ``'cate'``.

        Raises
        ------
        NotSampledError
            If `sample` has not been called yet.
        """
        if not self.sampled:
            raise NotSampledError(not_sampled_msg(self))
        check_interval_scale(scale)
        terms_tuple = check_predict_args(
            type, scale, terms, self.probit_outcome_model, (*BCF_TERMS, 'all')
        )
        mu, tau, y_hat = self._predict_terms(
            *self._prepare_inputs(X, Z, propensity), scale=scale, type_=type
        )
        values = {
            'y_hat': y_hat,
            'mu_hat': mu,
            'tau_hat': tau,
            'prognostic_function': mu,
            'cate': tau,
        }
        return pack_terms(
            {k: values[k] for k in requested_terms(terms_tuple, BCF_TERMS)}
        )

    def compute_contrast(  # noqa: PLR0917, positional like in stochtree
        self,
        X_0: Real[ArrayLike, 'm p'] | DataFrame,
        X_1: Real[ArrayLike, 'm p'] | DataFrame,
        Z_0: Real[ArrayLike, ' m'] | Series,
        Z_1: Real[ArrayLike, ' m'] | Series,
        propensity_0: Float[ArrayLike, ' m'] | Series | None = None,
        propensity_1: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        type: Literal['posterior', 'mean'] = 'posterior',  # noqa: A002
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> Float32[Array, 'm num_samples'] | Float32[Array, ' m']:
        """Compute the difference between the predicted outcomes at `X_1`, `Z_1` and at `X_0`, `Z_0`.

        Parameters
        ----------
        X_0
        X_1
            Covariates of the subtracted and of the other predictions, with
            shape ``(m, p)``.
        Z_0
        Z_1
            Treatment assignments of the subtracted and of the other
            predictions, of length ``m``.
        propensity_0
        propensity_1
            Propensity scores of the subtracted and of the other predictions,
            required if the model uses them, else ignored.
        type
            ``'posterior'`` returns one contrast per posterior sample, with
            shape ``(m, num_samples)``. ``'mean'`` averages them, returning a
            vector of shape ``(m,)``.
        scale
            ``'linear'``, or, for probit binary regression, ``'probability'``
            to contrast ``Phi(y_hat)``.

        Returns
        -------
        The contrast ``predict(X_1, Z_1) - predict(X_0, Z_0)`` of ``'y_hat'``.

        Raises
        ------
        NotSampledError
            If `sample` has not been called yet.
        """
        if not self.sampled:
            raise NotSampledError(not_sampled_msg(self))
        check_interval_scale(scale)
        check_predict_args(
            type, scale, 'y_hat', self.probit_outcome_model, (*BCF_TERMS, 'all')
        )
        args_1 = self._prepare_inputs(X_1, Z_1, propensity_1, suffix='_1')
        args_0 = self._prepare_inputs(X_0, Z_0, propensity_0, suffix='_0')
        *_, pred_1 = self._predict_terms(*args_1, scale=scale)
        *_, pred_0 = self._predict_terms(*args_0, scale=scale)
        return transform_prediction(pred_1 - pred_0, 'linear', type)

    @overload
    def compute_posterior_interval(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        terms: Literal['y_hat', 'mu', 'tau', 'prognostic_function', 'cate'],
        level: FloatLike = 0.95,
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> dict[str, Float32[Array, ' m']]: ...

    @overload
    def compute_posterior_interval(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        terms: Literal['all'] = 'all',
        level: FloatLike = 0.95,
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> dict[str, dict[str, Float32[Array, ' m']]]: ...

    @overload
    def compute_posterior_interval(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        terms: Sequence[BCFTerm],
        level: FloatLike = 0.95,
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> (
        dict[str, Float32[Array, ' m']] | dict[str, dict[str, Float32[Array, ' m']]]
    ): ...

    def compute_posterior_interval(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        terms: BCFTerm | Sequence[BCFTerm] = 'all',
        level: FloatLike = 0.95,
        scale: Literal['linear', 'probability'] = 'linear',
    ) -> dict[str, Float32[Array, ' m']] | dict[str, dict[str, Float32[Array, ' m']]]:
        """Compute equal-tailed posterior credible intervals of the predictions.

        Parameters
        ----------
        X
        Z
        propensity
        terms
            Like in `predict`.
        level
            Posterior probability of the interval, between 0 and 1.
        scale
            Like in `predict`.

        Returns
        -------
        A dict with keys ``'lower'`` and ``'upper'``, or, for multiple terms, a dict of such dicts keyed like the output of `predict`.

        Raises
        ------
        NotSampledError
            If `sample` has not been called yet.
        """
        if not self.sampled:
            raise NotSampledError(not_sampled_msg(self))
        level = check_level(level)
        pred = self.predict(X, Z, propensity, terms=terms, scale=scale)
        return prediction_interval(pred, level)

    @forbid_x64
    def sample_posterior_predictive(
        self,
        X: Real[ArrayLike, 'm p'] | DataFrame,
        Z: Real[ArrayLike, ' m'] | Series,
        propensity: Float[ArrayLike, ' m'] | Series | None = None,
        *,
        num_draws_per_sample: int | None = None,
    ) -> (
        Real[Array, 'm num_samples'] | Real[Array, 'm num_samples num_draws_per_sample']
    ):
        """Sample outcomes from the posterior predictive distribution.

        Parameters
        ----------
        X
        Z
        propensity
            Like in `predict`.
        num_draws_per_sample
            Number of draws per posterior sample. If `None`, it is 1 if
            there are at least 1000 posterior samples, else enough to get at
            least 1000 draws per observation.

        Returns
        -------
        The draws, with shape ``(m, num_samples)`` if there is one draw per sample, else ``(m, num_samples, num_draws_per_sample)``.

        Raises
        ------
        NotSampledError
            If `sample` has not been called yet.

        Notes
        -----
        The draws are random, and change at each call. Their sequence is
        determined by ``general_params['random_seed']``.
        """
        if not self.sampled:
            raise NotSampledError(not_sampled_msg(self))
        *_, y_hat = self._predict_terms(*self._prepare_inputs(X, Z, propensity))
        return self._draw_outcomes(y_hat, num_draws_per_sample)

    def has_term(self, term: BCFTerm) -> bool:
        """Return whether the model includes a term.

        Parameters
        ----------
        term
            The term to check.

        Returns
        -------
        `True` for the terms in the signature, else `False`.
        """
        return term in (*BCF_TERMS, 'all')

    def extract_parameter(
        self,
        term: Literal[
            'sigma2',
            'global_error_scale',
            'sigma2_global',
            'sigma2_leaf_mu',
            'leaf_scale_mu',
            'mu_leaf_scale',
            'sigma2_leaf_tau',
            'leaf_scale_tau',
            'tau_leaf_scale',
            'adaptive_coding',
            'y_hat_train',
            'y_hat_test',
            'tau_hat_train',
            'cate_train',
            'tau_hat_test',
            'cate_test',
            'mu_hat_train',
            'prognostic_function_train',
            'mu_hat_test',
            'prognostic_function_test',
            'tau_0',
            'treatment_intercept',
            'tau_intercept',
        ],
    ) -> Float32[Array, ' num_samples'] | Float32[Array, 'k num_samples']:
        """Return the posterior samples of a parameter by name.

        Parameters
        ----------
        term
            The name of the parameter, see stochtree for the aliases. With
            ``'adaptive_coding'``, the coding weights of untreated and treated
            units are stacked along the first axis.

        Returns
        -------
        The samples, indexed by the last axis.

        Raises
        ------
        NotSampledError
            If `sample` has not been called yet.
        ValueError
            If `term` is not valid or the model does not have it.
        """
        if not self.sampled:
            raise NotSampledError(not_sampled_msg(self))
        value, msg = self._extract(term, BCF_PARAMETERS, 'BCF')
        if value is None:
            raise ValueError(msg)
        return value

    def summary(self) -> None:
        """Print a description of the model and summaries of its posterior samples.

        Raises
        ------
        NotSampledError
            If `sample` has not been called yet.
        """
        if not self.sampled:
            raise NotSampledError(not_sampled_msg(self))
        out = f'BCF Model Summary:\n------------------\n{self}\n'
        if self.global_var_samples is not None:
            out += summarize_samples(
                'Summary of sigma^2 posterior: ', 'samples', self.global_var_samples
            )
        if self.leaf_scale_mu_samples is not None:
            out += summarize_samples(
                'Summary of prognostic forest leaf scale posterior: ',
                'samples',
                self.leaf_scale_mu_samples,
            )
        if self.leaf_scale_tau_samples is not None:
            out += summarize_samples(
                'Summary of treatment effect forest leaf scale posterior: ',
                'samples',
                self.leaf_scale_tau_samples,
            )
        if self.b0_samples is not None and self.b1_samples is not None:
            out += (
                'Summary of adaptive coding parameters: \n'
                f'{self.num_samples} samples, mean (control) ='
                f' {self.b0_samples.mean().item():.3f}, mean (treated) ='
                f' {self.b1_samples.mean().item():.3f}, standard deviation'
                f' (control) = {self.b0_samples.std().item():.3f}, standard'
                f' deviation (treated) = {self.b1_samples.std().item():.3f}\n'
                f'quantiles (control):\n{quantile_lines(self.b0_samples)}'
                f'\nquantiles (treated):\n{quantile_lines(self.b1_samples)}'
            )
        if self.tau_0_samples is not None:
            out += summarize_samples(
                'Summary of treatment effect intercept (tau_0) posterior: ',
                'samples',
                self.tau_0_samples.squeeze(0),
            )
        out += summarize_predictions(self.y_hat_train, self.y_hat_test, 'predictions')
        out += summarize_predictions(self.tau_hat_train, self.tau_hat_test, 'CATEs')
        print(out)  # noqa: T201

    def _describe(self) -> str:
        terms = ['prognostic forest', 'treatment effect forest']
        if self.sample_sigma2_global:
            terms.append('global error variance model')
        if self.sample_sigma2_leaf_mu:
            terms.append('prognostic forest leaf scale model')
        if self.sample_sigma2_leaf_tau:
            terms.append('treatment effect forest leaf scale model')
        if self.sample_tau_0:
            terms.append('treatment effect intercept model')
        link = 'with a probit link' if self.probit_outcome_model else 'as gaussian'
        out = f'BCFModel run with {join_terms(terms)}\nOutcome was modeled {link}'
        if self.binary_treatment:
            coding = 'adaptive coding' if self.adaptive_coding else 'default coding'
            out += f'\nTreatment was binary and its effect was estimated with {coding}'
        else:
            out += '\nTreatment was univariate but not binary'
        if self.standardize:
            out += '\nOutcome was standardized'
        if self.propensity_covariate == 'none':
            out += '\nPropensity scores were not used in either forest of the model'
        else:
            out += '\nUser-provided propensity scores were included in the model'
        return f'{out}\n{self._describe_sampler()}'


def prepare_inputs(
    X: Real[ArrayLike, 'm p'] | DataFrame,
    Z: Real[ArrayLike, ' m'] | Series | None,
    propensity: Float[ArrayLike, ' m'] | Series | None,
    *,
    preprocessor: Preprocessor | None,
    use_propensity: bool,
    suffix: str = '',
) -> tuple[Real[Array, 'm p'], Real[Array, ' m'], Float[Array, ' m'] | None]:
    """Validate the prediction inputs, named with `suffix`, and convert them to arrays."""
    X_arr = prepare_x(X, preprocessor, name=f'X{suffix}')
    if Z is None:
        msg = f'Z{suffix} must be provided with X{suffix}'
        raise ValueError(msg)
    Z_arr = _coerce_response(Z, name=f'Z{suffix}')
    check_rows(X_arr, Z_arr, f'Z{suffix}', f'X{suffix}')
    if not use_propensity:
        pihat = None
    elif propensity is None:
        msg = (
            f'propensity{suffix} must be provided, since the model uses'
            ' propensity scores'
        )
        raise ValueError(msg)
    else:
        pihat = _coerce_response(propensity, name=f'propensity{suffix}')
        check_rows(X_arr, pihat, f'propensity{suffix}', f'X{suffix}')
    return X_arr, Z_arr, pihat


def check_treatment(
    Z_train: Real[ArrayLike, ' n'] | Series, X: Real[Array, 'n p']
) -> tuple[Float32[Array, ' n'], bool]:
    """Check the treatment is binary, and return whether it has both values."""
    Z = _coerce_response(Z_train, name='Z_train').astype(jnp.float32)
    check_rows(X, Z, 'Z_train')
    if any_not_binary(Z):
        msg = (
            'Z_train must be a binary treatment with values 0 and 1;'
            ' continuous and multivariate treatments are not supported'
        )
        raise NotImplementedError(msg)
    return Z, jnp.unique(Z).size == 2


def check_propensity(
    propensity_train: Float[ArrayLike, ' n'] | Series | None,
    X: Real[Array, 'n p'],
    use_propensity: bool,
) -> Float[Array, ' n'] | None:
    """Check the training propensity scores, returning them only if used."""
    if not use_propensity:
        return None
    elif propensity_train is None:
        msg = (
            "propensity_train is required unless general_params['propensity_"
            "covariate'] is 'none', because stochtree would estimate it with"
            ' an internal grow-from-root BARTModel, which bartz does not support'
        )
        raise NotImplementedError(msg)
    else:
        pihat = _coerce_response(propensity_train, name='propensity_train')
        check_rows(X, pihat, 'propensity_train')
        return pihat


def resolve_priors(
    gp: BCFGeneralParams,
    pfp: PrognosticForestParams,
    tfp: TreatmentEffectForestParams,
    y: Real[Array, ' n'],
    *,
    adaptive_coding: bool,
) -> tuple[dict[str, Any], FloatLike]:
    """Translate stochtree's prior settings to the arguments of `bartz.bcf.bcf`.

    Return the arguments, and the starting value of the error variance.
    """
    is_probit = gp.outcome_model.outcome == 'binary'

    # variance of stochtree's residual, which sets the default prior scales;
    # with probit, the residual is y - mean(y)
    var_resid = 1.0 if gp.standardize and not is_probit else jnp.var(y)

    if is_probit:
        # stochtree pins σ²=1 for probit, and bartz rejects explicit values
        # of the error variance settings with binary outcomes
        error_kw: dict = {}
        sigma2_init: FloatLike = 1.0
        mu_leaf = 1 / pfp.num_trees, 1 / pfp.num_trees
        q = ndtri((0.6827 + 1) / 2)
        tau_init = jnp.square(tfp.delta_max * jnp.sqrt(2 * jnp.pi) / q)
        tau_leaf = tau_init / tfp.num_trees, 1 / (2 * tfp.num_trees)
    else:
        sigma_df, sigma_scale, sigma_init, sigma2_init = resolve_variance_prior(
            gp.sigma2_global_shape,
            gp.sigma2_global_scale,
            gp.sigma2_global_init,
            var_resid,
        )
        error_kw = dict(
            sigma_df=sigma_df, sigma_scale=sigma_scale, sigma_init=sigma_init
        )
        mu_leaf = 2 * var_resid / pfp.num_trees, var_resid / pfp.num_trees
        tau_leaf = (var_resid / (2 * tfp.num_trees),) * 2

    init_kw = fixed_error_init_kw(gp.sample_sigma2_global or is_probit, sigma2_init)
    if adaptive_coding:
        init_kw = dict(init_kw, b_init=(gp.control_coding_init, gp.treated_coding_init))

    kw = dict(
        **error_kw,
        **leaf_prior_kw(pfp, *mu_leaf, 'mu'),
        **leaf_prior_kw(tfp, *tau_leaf, 'tau'),
        tau_0_prior_var=var_resid
        if tfp.tau_0_prior_var is None
        else tfp.tau_0_prior_var,
        # stochtree centers the prognostic forest at 0 on the internal scale
        # for continuous outcomes, while `bcf` defaults to the mean of the
        # internal response, which is 0 only if standardized
        offset=None if is_probit else 0.0,
        init_kw=init_kw,
    )
    return kw, sigma2_init


def leaf_prior_kw(
    params: BaseForestParams,
    default_init: FloatLike,
    default_scale: FloatLike,
    suffix: Literal['mu', 'tau'],
) -> dict[str, Any]:
    """Translate stochtree's leaf variance settings to the arguments of `bartz.bcf.bcf`."""
    init = default_init if params.sigma2_leaf_init is None else params.sigma2_leaf_init
    scale = (
        default_scale if params.sigma2_leaf_scale is None else params.sigma2_leaf_scale
    )
    # despite the documented IG(shape, scale), stochtree's sampler uses
    # IG(shape / 2, scale / 2), see `resolve_leaf_variance_prior`
    return {
        f'leaf_prior_cov_inv_{suffix}': jnp.reciprocal(init),
        f'sample_sigma2_leaf_{suffix}': params.sample_sigma2_leaf,
        f'sigma2_leaf_shape_{suffix}': params.sigma2_leaf_shape / 2,
        f'sigma2_leaf_scale_{suffix}': scale / 2,
    }


def forest_varprob(
    cov: Covariates, params: BaseForestParams, use_propensity: bool
) -> Float32[Array, ' p'] | Float32[Array, ' p_plus_1'] | None:
    """Return the splitting weights of a forest, with the propensity score last if used."""
    weights = select_covariates(cov, params.keep_vars, params.drop_vars)
    if weights is None or not use_propensity:
        return weights
    else:
        # like stochtree, weigh the propensity score as an original covariate
        # with default weights; `bcf` excludes it from the forests not using it
        return jnp.append(weights, 1.0 / cov.num_original)


def predict_terms(
    model: bcf,
    X: Real[Array, 'm p'],
    Z: Real[Array, ' m'],
    pihat: Float[Array, ' m'] | None,
    *,
    scale: Literal['linear', 'probability'] = 'linear',
    type_: Literal['posterior', 'mean'] = 'posterior',
) -> tuple[Float32[Array, 'm ...'], Float32[Array, 'm ...'], Float32[Array, 'm ...']]:
    """Predict with `model` the terms returned by `combine_terms`."""
    pred = model.predict(X, pihat_test=pihat)
    return combine_terms(pred['mu'], pred['tau'], Z, scale, type_)


@jit(static_argnames=('scale', 'type_'))
def combine_terms(
    mu: Float32[Array, 'num_samples m'],
    tau: Float32[Array, 'num_samples m'],
    Z: Real[Array, ' m'],
    scale: Literal['linear', 'probability'],
    type_: Literal['posterior', 'mean'],
) -> tuple[Float32[Array, 'm ...'], Float32[Array, 'm ...'], Float32[Array, 'm ...']]:
    """Compute ``mu + Z * tau``, and convert the terms to stochtree's layout, see `transform_prediction`."""
    terms = mu, tau, mu + Z * tau
    mu, tau, y_hat = (transform_prediction(t.T, scale, type_) for t in terms)
    return mu, tau, y_hat
