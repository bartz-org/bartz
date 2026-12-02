# bartz/tests/test_bcf.py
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

"""Tests for Bayesian Causal Forests (BCF)."""

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import stochtree
from equinox import Module
from jax import jit, lax, random, tree, vmap
from jax.scipy.special import ndtr
from jax.tree_util import KeyPath, keystr
from jaxtyping import Array, ArrayLike, Float, Float32, Key, Shaped
from pytest import Subtests  # noqa: PT013
from scipy import special, stats
from scipy.stats import ks_1samp

from bartz._jaxext import split
from bartz.bcf import (
    BCFBurninTrace,
    BCFMainTrace,
    BCFPrediction,
    BCFState,
    bcf,
    init_bcf,
    step_bcf,
)
from bartz.bcf._state import swap_mu_tau_forests
from bartz.bcf._step import B_GAP, sample_gapped_normal
from bartz.grove import evaluate_forest, is_leaf_used
from bartz.mcmcloop import run_mcmc
from bartz.mcmcstep import Forest, Wishart
from bartz.mcmcstep._axes import chain_vmap_axes
from bartz.prepcovars import UniqueQuantileBinner
from bartz.testing import gen_data
from tests.test_mcmcloop import assert_trace_close, cat_traces, zero_non_leaves
from tests.util import (
    EQX_RUNTIME_ERRORS,
    assert_allclose,
    assert_array_equal,
    assert_close_matrices,
    assert_different_matrices,
    int_seed,
    jaxtyping_disabled,
    nnone,
    raises_x64_enabled,
    rerun_on_gpu,
    rhat_rank,
    to_64_bit,
)

# sizes of the quick runs that only check the plumbing
N_TRAIN = 100
N_TEST = 15
NUM_TREES_MU = 2
NUM_TREES_TAU = 3
MAX_DEPTH = 4
NDPOST = 3
NSKIP = 2


def prec_tree_from_scratch(
    forest: Forest, prec_scale: Shaped[ArrayLike, ' n']
) -> Shaped[ArrayLike, 'num_trees max_num_leaves']:
    """Sum `prec_scale` over the datapoints at each leaf index of each tree."""
    _, max_num_leaves = forest.leaf_tree.shape

    def scatter(idx: Shaped[ArrayLike, ' n']) -> Shaped[ArrayLike, ' max_num_leaves']:
        return jnp.zeros(max_num_leaves).at[idx].add(prec_scale)

    return vmap(scatter)(forest.leaf_indices)


def check_chains_match(
    multi: BCFState, singles: Sequence[BCFState], err_msg: str
) -> None:
    """Check each chain of `multi` matches the corresponding single-chain state."""

    def check_leaf(
        path: KeyPath,
        chain_axis: int | None,
        m: Shaped[Array, '*shape'] | None,
        *singles: Shaped[Array, '...'] | None,
    ) -> None:
        if m is not None:
            for i, s in enumerate(singles):
                mi = m if chain_axis is None else jnp.take(m, i, axis=chain_axis)
                msg = f'{err_msg}{keystr(path)}, chain {i}: '
                if jnp.issubdtype(m.dtype, jnp.inexact):
                    assert_close_matrices(
                        mi, s, rtol=1e-5, err_msg=msg, reduce_rank=True
                    )
                else:
                    assert_array_equal(mi, s, err_msg=msg)

    tree.map_with_path(
        check_leaf, chain_vmap_axes(multi), multi, *singles, is_leaf=lambda x: x is None
    )


def assert_equal_approx_if_gpu(
    actual: Float32[Array, '*shape'], desired: Float32[Array, '*shape']
) -> None:
    """Check two arrays are equal on cpu, or close on gpu."""
    if actual.platform() == 'cpu':
        assert_array_equal(actual, desired)
    else:  # pragma: no cover, gpu-only
        assert_close_matrices(actual, desired, rtol=1e-4, reduce_rank=True)


def assert_chains_differ(model: bcf) -> None:
    """Check the chains of a two-chain `bcf` differ in all the traced values that vary."""

    def check(
        path: KeyPath, x: Shaped[Array, '*shape'] | None, chain_axis: int | None
    ) -> None:
        if x is not None and chain_axis is not None:
            # chains, samples, ...
            chains = np.moveaxis(np.asarray(x), chain_axis, 0)
            # skip the values held fixed, i.e., equal across chains and samples,
            # e.g., unsampled leaf prior precisions, or the coding weights
            # without adaptive coding
            if not np.all(chains == chains[:1, :1, ...]):
                # flatten to compare with the vector norm, the matrix 2-norm
                # would need an expensive svd on the big tree arrays
                assert_different_matrices(
                    chains[0, ...].reshape(-1),
                    chains[1, ...].reshape(-1),
                    rtol=1e-3,
                    atol=0,
                    err_msg=f'{keystr(path)}: ',
                )

    trace = model._main_trace
    tree.map_with_path(
        check, trace, chain_vmap_axes(trace), is_leaf=lambda x: x is None
    )


class BCFData(Module):
    """Synthetic BCF data with the true prognostic and treatment effect functions."""

    x: Float32[Array, 'n p']
    z: Float32[Array, ' n']
    """Treatment indicator, 0 or 1."""
    pihat: Float32[Array, ' n']
    """True propensity score."""
    y: Float32[Array, ' n']
    mu: Float32[Array, ' n']
    tau: Float32[Array, ' n']


def gen_bcf_data(
    key: Key[Array, ''],
    *,
    n: int,
    p: int = 5,
    mu_loc: float = 0.0,
    mu_scale: float = 1.0,
    tau_loc: float = 1.0,
    tau_scale: float = 1.0,
    noise_scale: float = 0.2,
) -> BCFData:
    """Generate confounded data with heterogeneous treatment effect.

    The prognostic function, the treatment effect and the treatment latent
    are the three components of a `gen_data` DGP with partially shared
    predictors. Each is linear with unit variance (on average over the DGP
    draws) before rescaling.
    """
    dgp = gen_data(
        key,
        n=n,
        p=p,
        k=3,
        q=0,
        lambda_=0.5,
        sigma2_lin=1.0,
        sigma2_quad=0.0,
        # the error sd 2 of the treatment latent keeps the propensity
        # P(z = 1) = Phi(latent mean / 2) away from 0 and 1
        sigma2_eps=4.0,
        outcome_type=('continuous', 'continuous', 'binary'),
    )
    mu = mu_loc + mu_scale * dgp.mu[0, :]
    tau = tau_loc + tau_scale * dgp.mu[1, :]
    z = dgp.y[2, :]
    noise = (dgp.y[0, :] - dgp.mu[0, :]) / 2
    return BCFData(
        x=dgp.x.T,
        z=z,
        pihat=ndtr(dgp.mu[2, :] / 2),
        y=mu + tau * z + noise_scale * noise,
        mu=mu,
        tau=tau,
    )


def split_bcf_data(data: BCFData, n_train: int) -> tuple[BCFData, BCFData]:
    """Split `data` into training and test sets."""
    train = tree.map(lambda a: a[:n_train, ...], data)
    test = tree.map(lambda a: a[n_train:, ...], data)
    return train, test


def init_bcf_state(key: Key[Array, ''], data: BCFData, **kwargs: Any) -> BCFState:
    """Bin `data` and call `init_bcf` with small defaults, overridden by `kwargs`."""
    x = data.x.T
    binner = UniqueQuantileBinner(x, key=key)
    # `init_bcf` may donate its arguments, so copy those used elsewhere
    defaults: dict = dict(
        X_unified=binner.bin(x),
        trt=data.z.astype(bool),
        y=jnp.copy(data.y),
        offset=0.0,
        max_split_mu=binner.max_split,
        max_split_tau=jnp.copy(binner.max_split),
        num_trees_mu=NUM_TREES_MU,
        num_trees_tau=NUM_TREES_TAU,
        p_nonterminal_mu=jnp.full(MAX_DEPTH, 0.95),
        p_nonterminal_tau=jnp.full(MAX_DEPTH, 0.95),
        # unit precisions of the sums of trees, with a prior on the first
        sum_trees_prior_cov_inv_mu=Wishart(nu=6.0, rate=2.0, value=1.0),
        sum_trees_prior_cov_inv_tau=Wishart(nu=None, rate=None, value=1.0),
        min_points_per_leaf_mu=10,
        min_points_per_leaf_tau=10,
        error_cov_inv=Wishart(nu=1.0, rate=1.0, value=1.0),
    )
    return init_bcf(**dict(defaults, **kwargs))


def linear_predictor(state: BCFState) -> Float32[Array, ' n']:
    """Compute the mean of the outcome (latent if binary) from the forests of `state`."""
    mu_fit = evaluate_forest(state.X, state.forest, sum_batch_axis=0)
    tau_fit = evaluate_forest(state.X, state.forest_tau, sum_batch_axis=0)
    b_z = state.b[state.trt.astype(int)]
    return state.forest.offset + mu_fit + b_z * (state.tau_0 + tau_fit)


def resid_from_scratch(
    state: BCFState, y: Float32[Array, ' n']
) -> Float32[Array, ' n']:
    """Compute the residuals of `state` from its forests, in data units."""
    return y - linear_predictor(state)


def resample_data(key: Key[Array, ''], state: BCFState) -> BCFState:
    """Draw new data from the model given the parameters in `state`.

    `resid` is updated incrementally rather than recomputed, such that errors
    in its bookkeeping by `step_bcf` persist.
    """
    eta = linear_predictor(state)
    eps = random.normal(key, eta.shape)
    if state.z is None:
        y = eta + eps * lax.rsqrt(state.error_cov_inv.value)
        resid = state.resid + (y - state.y) / state.resid_unit
        return replace(state, y=y, resid=resid)
    else:
        z = eta + eps
        resid = state.resid + (z - state.z) / state.resid_unit
        return replace(state, y=(z > 0).astype(state.y.dtype), z=z, resid=resid)


def gapped_normal_cdf(
    x: Float[np.ndarray, ' n'], sd: float, gap: float
) -> Float[np.ndarray, ' n']:
    """Compute the cdf of N(0, sd^2) conditional on |x| >= gap."""
    side_mass = stats.norm.cdf(-gap / sd)
    cdf = stats.norm.cdf(x / sd)
    return (np.minimum(cdf, side_mass) + np.maximum(cdf - (1 - side_mass), 0)) / (
        2 * side_mass
    )


def relative_rmse(
    estimate: Float32[ArrayLike, ' n'], truth: Float32[Array, ' n']
) -> Float32[Array, '']:
    """RMSE of `estimate` relative to the one of the best constant predictor."""
    return jnp.sqrt(jnp.mean(jnp.square(estimate - truth)) / jnp.var(truth))


# settings of `TestBcf.test_joint_distribution`
GEWEKE_NUM_CHAINS = 10_000
GEWEKE_NUM_STEPS = 100
GEWEKE_P_NONTERMINAL_MU = (0.6, 0.5)
GEWEKE_P_NONTERMINAL_TAU = (0.5, 0.6)
GEWEKE_TAU_0_PRIOR_VAR = 1.0
GEWEKE_NU = 6.0
GEWEKE_RATE = 6.0


def run_geweke(
    key: Key[Array, ''],
    outcome_type: Literal['continuous', 'binary'],
    adaptive_coding: bool,
) -> BCFState:
    """Alternate `step_bcf` and `resample_data` in many independent chains.

    The model has one predictor with two cutpoints, trees of depth 2, and 4
    datapoints per predictor value, half of them treated.
    """

    def wishart() -> Wishart:
        # a fresh one each time because `init_bcf` may donate it
        return Wishart(nu=GEWEKE_NU, rate=GEWEKE_RATE, value=1.0)

    n = 12
    num_trees = 2
    state = init_bcf(
        X_unified=jnp.repeat(jnp.arange(3, dtype=jnp.uint8), n // 3)[None, :],
        trt=jnp.arange(n) % 2 == 1,
        y=jnp.zeros(n),
        outcome_type=outcome_type,
        offset=0.0,
        max_split_mu=jnp.full(1, 2, jnp.uint8),
        max_split_tau=jnp.full(1, 2, jnp.uint8),
        num_trees_mu=num_trees,
        num_trees_tau=num_trees,
        p_nonterminal_mu=jnp.array(GEWEKE_P_NONTERMINAL_MU),
        p_nonterminal_tau=jnp.array(GEWEKE_P_NONTERMINAL_TAU),
        sum_trees_prior_cov_inv_mu=wishart(),
        sum_trees_prior_cov_inv_tau=wishart(),
        min_points_per_leaf_mu=1,
        min_points_per_leaf_tau=1,
        tau_0_prior_var=GEWEKE_TAU_0_PRIOR_VAR,
        adaptive_coding=adaptive_coding,
        error_cov_inv=wishart() if outcome_type == 'continuous' else None,
    )

    # independent chains, each with its own data
    states = tree.map(
        lambda x: jnp.array(jnp.broadcast_to(x, (GEWEKE_NUM_CHAINS, *x.shape))), state
    )

    def geweke_step(key: Key[Array, ''], state: BCFState) -> BCFState:
        keys = split(key)
        return step_bcf(keys.pop(), resample_data(keys.pop(), state))

    @jit
    def run(key: Key[Array, ''], states: BCFState) -> BCFState:
        def body(i: int, states: BCFState) -> BCFState:
            chain_keys = split(random.fold_in(key, i)).pop(GEWEKE_NUM_CHAINS)
            return vmap(geweke_step)(chain_keys, states)

        return lax.fori_loop(0, GEWEKE_NUM_STEPS, body, states)

    return run(key, states)


class TestBcf:
    """Tests for the BCF wrapper module and its MCMC internals."""

    def test_save_load_npz(self, keys: split, tmp_path: Path) -> None:
        """Tests saving and loading a multichain BCF model via NPZ preserves prediction equality."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)

        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            num_chains=2,
            standardize=False,
            seed=keys.pop(),
        )

        npz_path = tmp_path / 'test_bcf.npz'
        model.save_npz(npz_path)
        loaded_model = bcf.load_npz(npz_path)

        preds_orig = model.predict(train.x, pihat_test=train.pihat)
        preds_loaded = loaded_model.predict(train.x, pihat_test=train.pihat)

        assert_array_equal(preds_loaded['mu'], preds_orig['mu'])
        assert_array_equal(preds_loaded['tau'], preds_orig['tau'])
        assert_array_equal(loaded_model.sigma_trace, model.sigma_trace)

        # no x_test at construction, so no test predictions to restore
        assert loaded_model.mu_test is None
        assert loaded_model.tau_test is None
        assert loaded_model.yhat_test is None

    def test_varprob(self, keys: split) -> None:
        """`varprob_*` weigh the predictors of each forest, zero excluding them."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        _, p = train.x.shape
        # the propensity score is the last predictor
        varprob_mu = jnp.arange(p + 1.0)
        varprob_tau = jnp.ones(p + 1).at[1].set(0.0)
        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            include_pihat_in_tau=True,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            varprob_mu=varprob_mu,
            varprob_tau=varprob_tau,
            seed=keys.pop(),
        )
        state = nnone(model._mcmc_state)
        for forest, varprob in (
            (state.forest, varprob_mu),
            (state.forest_tau, varprob_tau),
        ):
            blocked = varprob == 0
            assert_array_equal(forest.max_split == 0, blocked)
            log_s = nnone(forest.sparsity.log_s)
            assert_close_matrices(
                log_s[~blocked], jnp.log(varprob[~blocked]), rtol=1e-6
            )

        kw: dict = dict(x_train=train.x, y_train=train.y, z_train=train.z, nskip=NSKIP)
        with (
            jaxtyping_disabled(),
            pytest.raises(ValueError, match=r'`varprob_tau` must have shape \(5,\)'),
        ):
            bcf(**kw, varprob_tau=jnp.ones(p + 1))
        with pytest.raises(EQX_RUNTIME_ERRORS, match='with at least one > 0'):
            bcf(**kw, varprob_mu=jnp.zeros(p))

    def test_save_load_npz_standardized(self, keys: split, tmp_path: Path) -> None:
        """Tests that saving and loading an auto-standardized model preserves scale metadata and unscaling."""
        train = gen_bcf_data(
            keys.pop(),
            n=N_TRAIN,
            mu_loc=10.0,
            mu_scale=10.0,
            tau_loc=4.0,
            tau_scale=2.0,
        )

        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            x_test=train.x,
            z_test=train.z,
            pihat_test=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            standardize=True,
            seed=keys.pop(),
        )

        npz_path = tmp_path / 'test_bcf_std.npz'
        model.save_npz(npz_path)
        loaded_model = bcf.load_npz(npz_path)

        preds_orig = model.predict(train.x, pihat_test=train.pihat)
        preds_loaded = loaded_model.predict(train.x, pihat_test=train.pihat)

        assert_array_equal(preds_loaded['mu'], preds_orig['mu'])
        assert_array_equal(preds_loaded['tau'], preds_orig['tau'])

        # the outcome scale carries into the stored test predictions, which
        # round-trip through the archive
        assert_array_equal(model.mu_test, preds_orig['mu'])
        assert_array_equal(
            model.yhat_test, preds_orig['mu'] + train.z * preds_orig['tau']
        )
        assert_array_equal(loaded_model.mu_test, model.mu_test)
        assert_array_equal(loaded_model.tau_test, model.tau_test)
        assert_array_equal(loaded_model.yhat_test, model.yhat_test)
        assert loaded_model.prob_test is None

    def test_standardization_equivalence(self, keys: split) -> None:
        """Tests that automatic standardization is numerically equivalent to manual pre-scaling."""
        train = gen_bcf_data(
            keys.pop(), n=N_TRAIN, mu_loc=5.0, mu_scale=5.0, tau_loc=2.0, tau_scale=1.0
        )

        y_mean = np.mean(train.y)
        y_std = np.std(train.y)
        y_scaled = (train.y - y_mean) / y_std
        key = keys.pop()

        # Model 1: Auto standardization on raw y_train
        model_auto = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            standardize=True,
            seed=key,
        )

        # Model 2: Manual pre-scaling with standardize=False
        model_manual = bcf(
            x_train=train.x,
            y_train=y_scaled,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            standardize=False,
            seed=random.clone(key),
        )

        preds_auto = model_auto.predict(train.x, pihat_test=train.pihat)
        preds_manual = model_manual.predict(train.x, pihat_test=train.pihat)

        # Manual unscaling
        manual_mu_unscaled = preds_manual['mu'] * y_std + y_mean
        manual_tau_unscaled = preds_manual['tau'] * y_std

        assert_close_matrices(preds_auto['mu'], manual_mu_unscaled, rtol=1e-4)
        assert_close_matrices(preds_auto['tau'], manual_tau_unscaled, rtol=1e-4)

    def test_scale_shift(self, keys: split, subtests: Subtests) -> None:
        """Check that an affine map of the inputs maps the outputs accordingly.

        All the default priors are calibrated on the data, so the model is
        equivariant under rescaling `y_train` without standardization, and
        standardization does not change it.
        """
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        kw: dict = dict(
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            adaptive_coding=True,
            sample_sigma2_leaf_mu=True,
            sample_sigma2_leaf_tau=True,
        )
        key = keys.pop()
        model1 = bcf(
            x_train=train.x,
            y_train=train.y,
            standardize=False,
            seed=random.clone(key),
            **kw,
        )
        preds1 = model1.predict(train.x, pihat_test=train.pihat)

        offset = -470.3189
        scale = 529.4714
        x_offset = -0.6184722
        x_scale = 1.8521347
        x2 = x_offset + x_scale * train.x

        for standardize in (False, True):
            with subtests.test(standardize=standardize):
                model2 = bcf(
                    x_train=x2,
                    y_train=offset + scale * train.y,
                    standardize=standardize,
                    seed=random.clone(key),
                    **kw,
                )
                preds2 = model2.predict(x2, pihat_test=train.pihat)
                assert_close_matrices(
                    preds1['mu'], (preds2['mu'] - offset) / scale, rtol=1e-3
                )
                assert_close_matrices(preds1['tau'], preds2['tau'] / scale, rtol=1e-3)
                assert_close_matrices(
                    model1.sigma_trace, model2.sigma_trace / scale, rtol=1e-3
                )

    def test_standardize_hyperparameter_units(self, keys: split) -> None:
        """Check `standardize` sets the units of all the hyperparameters."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        y = -470.3189 + 529.4714 * train.y
        m = jnp.mean(y).item()
        s = jnp.std(y).item()
        kw: dict = dict(
            x_train=train.x,
            y_train=y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            adaptive_coding=True,
            sample_sigma2_leaf_mu=True,
            sample_sigma2_leaf_tau=True,
        )
        # hyperparameters in units of the standardized response
        loc: dict = dict(offset=0.7)
        sdev: dict = dict(sigma_scale=0.3, sigma_init=0.5)
        var: dict = dict(
            tau_0_prior_var=2.0, sigma2_leaf_scale_mu=0.2, sigma2_leaf_scale_tau=0.1
        )
        prec: dict = dict(leaf_prior_cov_inv_mu=4.0, leaf_prior_cov_inv_tau=9.0)
        key = keys.pop()
        model_std = bcf(
            **kw, **loc, **sdev, **var, **prec, standardize=True, seed=random.clone(key)
        )
        model_raw = bcf(
            **kw,
            **{k: m + v * s for k, v in loc.items()},
            **{k: v * s for k, v in sdev.items()},
            **{k: v * s**2 for k, v in var.items()},
            **{k: v / s**2 for k, v in prec.items()},
            standardize=False,
            seed=random.clone(key),
        )
        preds_std = model_std.predict(train.x, pihat_test=train.pihat)
        preds_raw = model_raw.predict(train.x, pihat_test=train.pihat)
        assert_close_matrices(preds_std['mu'], preds_raw['mu'], rtol=1e-3)
        assert_close_matrices(preds_std['tau'], preds_raw['tau'], rtol=1e-3)
        assert_close_matrices(model_std.sigma_trace, model_raw.sigma_trace, rtol=1e-3)
        # the `offset` attribute is on the scale of `y_train` in both cases
        assert_allclose(model_std.offset, m + loc['offset'] * s, rtol=1e-5)
        assert_allclose(model_raw.offset, m + loc['offset'] * s, rtol=1e-5)

    def test_chains_convergence(self, keys: split, subtests: Subtests) -> None:
        """Two chains agree (Rhat near 1) without being identical."""
        n = 100
        train = gen_bcf_data(keys.pop(), n=n)
        y_scaled = (train.y - np.mean(train.y)) / np.std(train.y)

        num_chains = 2
        ndpost = 2500
        model = bcf(
            x_train=train.x,
            y_train=y_scaled,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=50,
            num_trees_tau=20,
            ndpost=ndpost,
            nskip=1500,
            num_chains=num_chains,
            sample_sigma2_leaf_mu=False,
            sample_sigma2_leaf_tau=False,
            seed=keys.pop(),
        )

        with subtests.test('chains agree'):
            preds = model.predict(x_test=train.x, pihat_test=train.pihat)
            # the chains are concatenated along the sample axis
            yhat = preds['mu'] + preds['tau'] * train.z
            rhat_yhat = rhat_rank(yhat.reshape(num_chains, ndpost, n), split=False)
            tau = preds['tau'].reshape(num_chains, ndpost, n)
            rhat_tau = rhat_rank(tau, split=True)
            assert np.max(rhat_yhat) < 1.06
            assert np.percentile(rhat_tau, 95) < 1.10

        with subtests.test('chains differ'):
            assert_chains_differ(model)

    def test_null_treatment_effect(self, keys: split) -> None:
        """Verifies that BCF does not find a treatment effect when tau=0."""
        data = gen_bcf_data(
            keys.pop(), n=220, tau_loc=0.0, tau_scale=0.0, noise_scale=0.5
        )
        train, test = split_bcf_data(data, 200)

        y_mean = np.mean(train.y)
        y_std = np.std(train.y)
        y_scaled = (train.y - y_mean) / y_std

        model = bcf(
            x_train=train.x,
            y_train=y_scaled,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=50,
            num_trees_tau=20,
            ndpost=400,
            nskip=400,
            sample_sigma2_leaf_mu=False,
            sample_sigma2_leaf_tau=False,
            seed=keys.pop(),
        )

        preds = model.predict(x_test=test.x, pihat_test=test.pihat)

        tau_samples = preds['tau'] * y_std
        tau_mean = np.mean(tau_samples, axis=0)
        tau_sd = np.std(tau_samples, axis=0)

        # The estimated effect is nearly constant across units, so the units
        # amount to a single test, and absolute thresholds fail on datasets
        # where the posterior lands ~2 sd away from 0 by chance. Instead check
        # no unit shows an effect beyond 3 posterior sd...
        assert np.max(np.abs(tau_mean / tau_sd)) < 3

        # ...and that the posterior is not trivially wide (sd ~0.1 here)
        assert np.mean(tau_sd) < 0.25

    def test_noise_variance_recovery(self, keys: split) -> None:
        """Verifies that the BCF model recovers the true residual noise variance."""
        noise_scale = 0.5
        train = gen_bcf_data(
            keys.pop(), n=300, tau_loc=1.5, tau_scale=0.5, noise_scale=noise_scale
        )

        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=100,
            num_trees_tau=30,
            ndpost=600,
            nskip=400,
            seed=keys.pop(),
        )

        recovered_sigma2 = jnp.reciprocal(
            model._main_trace.mu.error_cov_inv
        ) * jnp.square(model._y_std)
        posterior_mean_sigma2 = np.mean(recovered_sigma2)

        assert_allclose(posterior_mean_sigma2, np.square(noise_scale), rtol=0.4)

    def test_one_step_residual_invariant(self, keys: split) -> None:
        """Verifies that R == y - offset - mu_fit - b_z * (tau_0 + tau_fit)."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        init_state = init_bcf_state(keys.pop(), train)

        new_state = step_bcf(keys.pop(), init_state)

        # `resid` is stored scaled (``resid_unit * resid = data residual``)
        assert_close_matrices(
            new_state.resid * new_state.resid_unit,
            resid_from_scratch(new_state, train.y),
            rtol=1e-5,
        )

    def test_running_values_accurate_near_b_zero(self, keys: split) -> None:
        """Check `tau_X` and `resid` stay accurate after `b` passes near 0.

        A tight prior on `b` pins it near 0, where the tau forest's working
        residual ``resid / b_z`` is large compared to the tau leaves. Then the
        prior is relaxed, such that `b` moves away and an error in `tau_X`
        leaks into `resid`.
        """
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        state = init_bcf_state(keys.pop(), train, adaptive_coding=True)

        state = replace(state, b_prior_cov_inv=jnp.float32(1e12))
        for _ in range(3):
            state = step_bcf(keys.pop(), state)
        state = replace(state, b_prior_cov_inv=jnp.float32(2.0))
        for _ in range(2):
            state = step_bcf(keys.pop(), state)

        # the error of `tau_X` scales with the residuals, while the tau forest
        # may happen to be close to 0, so compare it to the data scale
        tau_fit = evaluate_forest(state.X, state.forest_tau, sum_batch_axis=0)
        assert state.tau_X is not None
        assert_close_matrices(state.tau_X - tau_fit, train.y, rtol=1e-3, tozero=True)
        assert_close_matrices(
            state.resid * state.resid_unit,
            resid_from_scratch(state, train.y),
            rtol=1e-3,
        )

    @pytest.mark.parametrize(
        ('mean', 'sd'),
        [
            # mass on both sides
            (0.3, 0.5),
            (0.0, 0.02),
            # mean in the gap
            (-0.005, 0.003),
            # far tails, still sampled exactly
            (0.0, 0.0008),
            # the left side is negligible
            (0.02, 0.001),
        ],
    )
    def test_sample_gapped_normal(self, keys: split, mean: float, sd: float) -> None:
        """Check the draws of `b` follow the normal truncated away from 0."""
        gap = 0.01
        n = 10_000
        x = sample_gapped_normal(
            keys.pop(), jnp.full(n, mean), jnp.full(n, 1 / sd**2), gap
        )
        assert np.all(np.abs(x) >= gap * (1 - 1e-6))

        # exact distribution: mixture of the two truncated sides
        lo = (-gap - mean) / sd
        hi = (gap - mean) / sd
        weight_right = 1 / (1 + np.exp(special.log_ndtr(lo) - special.log_ndtr(-hi)))
        left = stats.truncnorm(-np.inf, lo, loc=mean, scale=sd)
        right = stats.truncnorm(hi, np.inf, loc=mean, scale=sd)

        def cdf(t: Float[np.ndarray, ' n']) -> Float[np.ndarray, ' n']:
            return (1 - weight_right) * left.cdf(t) + weight_right * right.cdf(t)

        assert ks_1samp(np.asarray(x, np.float64), cdf).pvalue > 1e-3

    def test_sample_gapped_normal_concentrated(self, keys: split) -> None:
        """Check the draws of `b` stick to the gap edges if the normal is inside it."""
        gap = 0.01
        n = 10_000
        x = sample_gapped_normal(keys.pop(), jnp.zeros(n), jnp.full(n, 1e12), gap)
        assert_close_matrices(jnp.abs(x), jnp.full(n, gap), rtol=1e-5)
        assert_allclose(np.mean(x > 0), 0.5, atol=0.03)

    @pytest.mark.parametrize(
        ('outcome_type', 'adaptive_coding'),
        # the continuous case covers the coding weights, the binary one the
        # probit latent and the untreated units with zero weight on tau
        [('continuous', True), ('binary', False)],
    )
    def test_joint_distribution(
        self,
        keys: split,
        subtests: Subtests,
        outcome_type: Literal['continuous', 'binary'],
        adaptive_coding: bool,
    ) -> None:
        """Check `step_bcf` keeps parameters and data jointly distributed as the model.

        Alternate `step_bcf` with drawing new data given the parameters, in many
        independent chains (Geweke 2004). If `step_bcf` leaves the posterior
        invariant, the parameters stay distributed as their prior, which is
        easy to write down with one predictor with two cutpoints and trees of
        depth 2. The chains start from fixed values, and need some steps to
        reach the prior.
        """
        final = run_geweke(keys.pop(), outcome_type, adaptive_coding)

        # there are about 10 checks, keep their joint false alarm rate low
        threshold = 1e-4
        gamma_cdf = stats.gamma(GEWEKE_NU / 2, scale=2 / GEWEKE_RATE).cdf

        def check_ks(name: str, x: Shaped[ArrayLike, '...'], cdf: Callable) -> None:
            with subtests.test(name):
                x = np.asarray(x, np.float64).ravel()
                assert ks_1samp(x, cdf).pvalue > threshold

        # data and parameters after a step are jointly distributed as in the
        # model, so the standardized errors are iid standard normal
        eta = vmap(linear_predictor)(final)
        if outcome_type == 'binary':
            assert final.z is not None
            errors = final.z - eta
        else:
            errors = (final.y - eta) * jnp.sqrt(final.error_cov_inv.value)[:, None]
            check_ks('error precision', final.error_cov_inv.value, gamma_cdf)
        check_ks('errors', errors, stats.norm.cdf)

        check_ks(
            'tau_0',
            final.tau_0,
            stats.norm(scale=math.sqrt(GEWEKE_TAU_0_PRIOR_VAR)).cdf,
        )
        if adaptive_coding:
            assert final.b_prior_cov_inv is not None
            sd = math.sqrt(1 / final.b_prior_cov_inv[0].item())
            check_ks('b', final.b, partial(gapped_normal_cdf, sd=sd, gap=B_GAP))

        for name, forest, p_nonterminal in (
            ('mu', final.forest, GEWEKE_P_NONTERMINAL_MU),
            ('tau', final.forest_tau, GEWEKE_P_NONTERMINAL_TAU),
        ):
            # each tree has 0 splits, or 1, or 2 if the child with an available
            # cutpoint splits as well
            with subtests.test(f'{name} tree shapes'):
                a0, a1 = p_nonterminal
                prob = np.array([1 - a0, a0 * (1 - a1), a0 * a1])
                num_splits = np.count_nonzero(forest.split_tree, axis=-1).ravel()
                observed = np.bincount(num_splits, minlength=prob.size)
                expected = prob * num_splits.size
                assert stats.chisquare(observed, expected).pvalue > threshold

            sum_prec = forest.sum_trees_prior_cov_inv.value
            check_ks(f'{name} sum of trees precision', sum_prec, gamma_cdf)

            # the leaves are iid N(0, 1 / (num_trees * sum_prec)) given sum_prec
            is_leaf = is_leaf_used(forest.split_tree)
            _, num_trees, _ = forest.split_tree.shape
            scale = forest.leaf_unit * jnp.sqrt(num_trees * sum_prec)
            leaves = forest.leaf_tree * scale[:, None, None]
            check_ks(f'{name} leaves', leaves[is_leaf], stats.norm.cdf)

    @pytest.mark.parametrize(
        ('adaptive_coding', 'prec_count_num_trees'),
        [(False, None), (True, None), (True, 1)],
    )
    def test_step_bcf_tau_prec_tree_cache(
        self, keys: split, adaptive_coding: bool, prec_count_num_trees: int | None
    ) -> None:
        """
        Check `step_bcf` keeps the tau forest's `prec_tree` cache consistent.

        The tau likelihood precision of each datapoint is ``b_z**2``, so after a
        step that resamples the coding weights, the cached per-leaf sums must
        match the new weights. Setting `prec_count_num_trees_tau` exercises the
        batched rebuild of the cache.
        """
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        state = init_bcf_state(
            keys.pop(),
            train,
            min_points_per_leaf_tau=1,
            adaptive_coding=adaptive_coding,
        )
        state = replace(state, prec_count_num_trees_tau=prec_count_num_trees)

        # the config shared with the tau forest must not derive its precisions
        # by difference, since the spread of b_z^2 is not bounded
        assert not state.config.one_bin_prec_reduction

        def check_tau_prec_tree(state: BCFState, err_msg: str) -> None:
            forest = state.forest_tau
            assert forest.prec_tree is not None
            b_z = state.b[state.trt.astype(int)]
            expected = prec_tree_from_scratch(forest, jnp.square(b_z))
            assert_close_matrices(
                forest.prec_tree, expected, rtol=1e-5, err_msg=err_msg
            )

        check_tau_prec_tree(state, 'at init: ')

        for i in range(4):
            state = step_bcf(keys.pop(), state)
            check_tau_prec_tree(state, f'after step {i + 1}: ')

    def test_swap_mu_tau_forests(self, keys: split) -> None:
        """Check the forests are swapped together with their tree batch sizes."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        state = init_bcf_state(keys.pop(), train)
        state = replace(
            state,
            config=replace(state.config, prec_count_num_trees=1),
            prec_count_num_trees_tau=2,
        )

        swapped = swap_mu_tau_forests(state)
        assert swapped.forest is state.forest_tau
        assert swapped.forest_tau is state.forest
        assert swapped.config.prec_count_num_trees == 2
        assert swapped.prec_count_num_trees_tau == 1

        back = swap_mu_tau_forests(swapped)
        assert tree.structure(back) == tree.structure(state)

    def test_multichain(self, keys: split) -> None:
        """Check each chain of a multichain BCF matches a single-chain one."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        binner_key = keys.pop()

        def make_state(num_chains: int | None) -> BCFState:
            # the same key gives the same binning in all the states
            return init_bcf_state(
                random.clone(binner_key),
                train,
                sum_trees_prior_cov_inv_tau=Wishart(nu=6.0, rate=2.0, value=1.0),
                adaptive_coding=True,
                num_chains=num_chains,
            )

        num_chains = 3
        multi = make_state(num_chains)
        assert multi.num_chains() == num_chains

        # the reduction configs depend on `num_chains`, share them to get the
        # same sums
        singles = [
            replace(
                make_state(None),
                config=tree.map(jnp.copy, multi.config),
                prec_count_num_trees_tau=multi.prec_count_num_trees_tau,
            )
            for _ in range(num_chains)
        ]
        assert singles[0].num_chains() is None
        check_chains_match(multi, singles, 'init: ')

        # step the multichain state and the single-chain ones with the same
        # per-chain keys
        for i in range(3):
            key = keys.pop()
            multi = step_bcf(key, multi)
            single_keys = random.split(random.clone(key), num_chains)
            singles = [
                step_bcf(k, s) for k, s in zip(single_keys, singles, strict=True)
            ]
            check_chains_match(multi, singles, f'step {i + 1}: ')

    @pytest.mark.parametrize('num_chains', [None, 2])
    def test_run_mcmc_restartable(
        self, keys: split, subtests: Subtests, num_chains: int | None
    ) -> None:
        """Check splitting a BCF `run_mcmc` run and chunking it do not matter."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        state = init_bcf_state(
            keys.pop(), train, adaptive_coding=True, num_chains=num_chains
        )

        key = keys.pop()
        kw: dict = dict(
            step=step_bcf,
            burnin_trace_type=BCFBurninTrace,
            main_trace_type=BCFMainTrace,
        )

        # one run of 2 burn-in + 3 saved iterations; `run_mcmc` donates the
        # state, so pass a copy
        final_single, burnin_single, main_single, _ = run_mcmc(
            key, tree.map(jnp.copy, state), 3, n_burn=2, **kw
        )
        # the same run split as 2 + 1 and 0 + 2, in inner loops of 2 iterations
        mid, burnin_a, main_a, _ = run_mcmc(
            random.clone(key),
            tree.map(jnp.copy, state),
            1,
            n_burn=2,
            inner_loop_length=2,
            **kw,
        )
        final_split, _, main_b, _ = run_mcmc(
            random.clone(key), mid, 2, n_burn=0, inner_loop_length=2, **kw
        )

        tree.map(assert_trace_close, final_single, final_split)
        tree.map(assert_trace_close, burnin_single, burnin_a)
        tree.map(assert_trace_close, main_single, cat_traces(main_a, main_b))

        # piggyback on the runs above to check the trace layout, and that the
        # last sample is the final state
        final_single = cast(BCFState, final_single)
        burnin_single = cast(BCFBurninTrace, burnin_single)
        main_single = cast(BCFMainTrace, main_single)
        with subtests.test('trace layout'):
            chain_shape = () if num_chains is None else (num_chains,)
            assert burnin_single.tau_0.shape == (*chain_shape, 2)
            assert main_single.tau_0.shape == (*chain_shape, 3)
            assert main_single.b.shape == (*chain_shape, 3, 2)
            assert main_single.mu.var_tree.shape[:-1] == (*chain_shape, 3, NUM_TREES_MU)
            assert main_single.tau.var_tree.shape[:-1] == (
                *chain_shape,
                3,
                NUM_TREES_TAU,
            )
            assert_array_equal(main_single.tau_0[..., -1], final_single.tau_0)
            assert_array_equal(main_single.b[..., -1, :], final_single.b)
            forest_tau = final_single.forest_tau
            assert_array_equal(
                main_single.tau.leaf_tree[..., -1, :, :],
                zero_non_leaves(forest_tau.leaf_tree, forest_tau.split_tree),
            )

    def test_unsplittable_x_reduction(self, keys: split) -> None:
        """Verifies BCF degenerates to Bayesian linear regression when max_split is 0."""
        rng = np.random.default_rng(int_seed(keys.pop()))
        n = 300
        p = 1
        x_train = jnp.ones((n, p))

        pi = 0.5
        z_train = rng.binomial(1, pi, size=n).astype(np.float32)

        mu_true = 5.0
        tau_true = -3.0
        y_train = (mu_true + tau_true * z_train + rng.normal(size=n)).astype(np.float32)

        model = bcf(
            x_train=x_train,
            y_train=y_train,
            z_train=z_train,
            pihat_train=jnp.zeros(n),
            num_trees_mu=1,
            num_trees_tau=1,
            ndpost=1000,
            nskip=1000,
            sigma_df=0.0,
            sigma_scale=0.0,
            sample_sigma2_leaf_mu=False,
            sample_sigma2_leaf_tau=False,
            seed=keys.pop(),
        )

        preds = model.predict(x_test=jnp.ones((1, p)), pihat_test=jnp.zeros(1))
        mu_mcmc = preds['mu'].squeeze(1)
        tau_mcmc = preds['tau'].squeeze(1)

        slope, intercept, _, _, _ = stats.linregress(z_train, y_train)

        assert_allclose(np.mean(mu_mcmc), intercept, rtol=0.03)
        assert_allclose(np.mean(tau_mcmc), slope, rtol=0.03)

    @pytest.mark.parametrize(
        ('adaptive_coding', 'sample_sigma2_leaf_mu'), [(False, False), (True, True)]
    )
    def test_dgp_recovery(
        self, keys: split, adaptive_coding: bool, sample_sigma2_leaf_mu: bool
    ) -> None:
        """Recover the known treatment and prognostic effects out of sample."""
        n = 400
        train, test = split_bcf_data(gen_bcf_data(keys.pop(), n=n + 300), n)

        y_mean = np.mean(train.y)
        y_std = np.std(train.y)
        y_scaled = (train.y - y_mean) / y_std

        model = bcf(
            x_train=train.x,
            y_train=y_scaled,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=50,
            num_trees_tau=20,
            ndpost=1000,
            nskip=500,
            leaf_prior_cov_inv_mu=50.0,
            leaf_prior_cov_inv_tau=40.0,
            sigma_df=0.0,
            sigma_scale=0.0,
            adaptive_coding=adaptive_coding,
            sample_sigma2_leaf_mu=sample_sigma2_leaf_mu,
            seed=keys.pop(),
        )

        preds = model.predict(x_test=test.x, pihat_test=test.pihat)
        tau_hat = np.mean(preds['tau'] * y_std, axis=0)
        mu_hat = np.mean(preds['mu'] * y_std + y_mean, axis=0)
        # RMSE (not correlation) catches magnitude/offset errors; a constant
        # predictor scores 1, so this requires capturing the heterogeneity
        assert relative_rmse(tau_hat, test.tau) < 0.5
        assert relative_rmse(mu_hat, test.mu) < 0.45

    def test_leaf_variance_prior_inactive(self, keys: split) -> None:
        """Verifies that sample_sigma2_leaf=False keeps the prior variance fixed."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)

        y_scaled = (train.y - np.mean(train.y)) / np.std(train.y)

        model = bcf(
            x_train=train.x,
            y_train=y_scaled,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            sample_sigma2_leaf_mu=False,
            sample_sigma2_leaf_tau=False,
            seed=keys.pop(),
        )

        # the leaf prior precisions stay at their initial value
        for trace in (
            model._main_trace.mu.sum_trees_prior_cov_inv,
            model._main_trace.tau.sum_trees_prior_cov_inv,
        ):
            assert_array_equal(trace, jnp.full_like(trace, trace[0]))

        # Compare to active
        model_active = bcf(
            x_train=train.x,
            y_train=y_scaled,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            sample_sigma2_leaf_mu=True,
            sample_sigma2_leaf_tau=True,
            seed=keys.pop(),
        )

        mu_prior_vars_active = model_active._main_trace.mu.sum_trees_prior_cov_inv
        tau_prior_vars_active = model_active._main_trace.tau.sum_trees_prior_cov_inv

        assert np.var(mu_prior_vars_active, axis=0).mean() > 1e-4
        assert np.var(tau_prior_vars_active, axis=0).mean() > 1e-4

    def test_leaf_variance_prior_active_equivalence(self, keys: split) -> None:
        """Sampled leaf variance matches StochTree's scale and recovers the DGP."""
        n = 500
        train, test = split_bcf_data(gen_bcf_data(keys.pop(), n=n + 300), n)

        y_mean = np.mean(train.y)
        y_std = np.std(train.y)
        y_scaled = (train.y - y_mean) / y_std

        ndpost = 1500
        nskip = 1000

        model_jax = bcf(
            x_train=train.x,
            y_train=y_scaled,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=200,
            num_trees_tau=50,
            ndpost=ndpost,
            nskip=nskip,
            sample_sigma2_leaf_mu=True,
            sample_sigma2_leaf_tau=True,
            sigma2_leaf_shape_mu=3.0,
            sigma2_leaf_shape_tau=3.0,
            sigma2_leaf_scale_mu=4.0 / 200.0,
            sigma2_leaf_scale_tau=1.0 / 50.0,
            sigma_df=0.0,
            sigma_scale=0.0,
            adaptive_coding=False,
            min_points_per_leaf_mu=3,
            min_points_per_leaf_tau=3,
            seed=keys.pop(),
        )

        # stochtree's sampler uses IG(shape / 2, scale / 2) instead of the
        # documented IG(shape, scale), so double its parameters to match
        model_st = stochtree.BCFModel()
        model_st.sample(
            X_train=np.asarray(train.x),
            Z_train=np.asarray(train.z),
            y_train=np.asarray(train.y, np.float64),
            propensity_train=np.asarray(train.pihat),
            num_mcmc=ndpost,
            num_gfr=0,
            num_burnin=nskip,
            prognostic_forest_params={
                'num_trees': 200,
                'sample_sigma2_leaf': True,
                'sigma2_leaf_shape': 2 * 3.0,
                'sigma2_leaf_scale': 2 * 4.0 / 200.0,
                'min_samples_leaf': 3,
            },
            treatment_effect_forest_params={
                'num_trees': 50,
                'sample_sigma2_leaf': True,
                'sigma2_leaf_shape': 2 * 3.0,
                'sigma2_leaf_scale': 2 * 1.0 / 50.0,
                'sample_intercept': True,
                'min_samples_leaf': 3,
            },
            general_params={
                'adaptive_coding': False,
                'random_seed': int_seed(keys.pop()),
                'control_coding_init': 0.0,
                'treated_coding_init': 1.0,
            },
        )

        y_var = np.var(train.y)

        # the trace has the precision of the sum of trees
        leaf_var_mu_jax = np.mean(
            np.reciprocal(model_jax._main_trace.mu.sum_trees_prior_cov_inv)
        ) * (y_var / 200)
        leaf_var_mu_st = np.mean(model_st.leaf_scale_mu_samples) * y_var
        # WORKAROUND(stochtree<=0.4.5): its trees are too small (fixed in
        # stochtree#426), overstating the leaf variance by ~10%; lower rtol to 0.3
        assert_allclose(leaf_var_mu_jax, leaf_var_mu_st, rtol=0.4)

        leaf_var_tau_jax = np.mean(
            np.reciprocal(model_jax._main_trace.tau.sum_trees_prior_cov_inv)
        ) * (y_var / 50)
        leaf_var_tau_st = np.mean(model_st.leaf_scale_tau_samples) * y_var
        assert_allclose(leaf_var_tau_jax, leaf_var_tau_st, rtol=0.5)

        preds = model_jax.predict(x_test=test.x, pihat_test=test.pihat)
        tau_hat = np.mean(preds['tau'] * y_std, axis=0)
        mu_hat = np.mean(preds['mu'] * y_std + y_mean, axis=0)
        assert relative_rmse(tau_hat, test.tau) < 0.4
        assert relative_rmse(mu_hat, test.mu) < 0.35

    def test_predict_potential_outcomes(self, keys: split, subtests: Subtests) -> None:
        """Tests posterior predictive potential outcome sampling in BCF."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )

        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            standardize=True,
            seed=keys.pop(),
        )

        with subtests.test('sigma_trace'):
            sigma = model.sigma_trace
            assert sigma.shape == (NDPOST,)
            assert jnp.all(sigma > 0.0)

        with subtests.test('shapes and delta'):
            res = model.predict_potential_outcomes(
                x_test=test.x, pihat_test=test.pihat, rho=0.5, key=keys.pop()
            )
            for name in ('y0', 'y1', 'delta', 'mu', 'tau'):
                assert name in res
                assert res[name].shape == (NDPOST, N_TEST)
            assert_close_matrices(res['delta'], res['y1'] - res['y0'], rtol=1e-5)

        with subtests.test('rho=1'):
            # rank preservation, so delta == tau
            res = model.predict_potential_outcomes(
                x_test=test.x, pihat_test=test.pihat, rho=1.0, key=keys.pop()
            )
            assert_close_matrices(res['delta'], res['tau'], rtol=1e-5)

        with subtests.test('rho=0'):
            # independent shocks, so delta != tau
            res = model.predict_potential_outcomes(
                x_test=test.x, pihat_test=test.pihat, rho=0.0, key=keys.pop()
            )
            assert_different_matrices(res['delta'], res['tau'], rtol=1e-3, atol=0)

        with subtests.test('rho=-1'):
            # antithetic shocks, so they cancel in y0 + y1
            res = model.predict_potential_outcomes(
                x_test=test.x, pihat_test=test.pihat, rho=-1.0, key=keys.pop()
            )
            assert_close_matrices(
                res['y0'] + res['y1'], 2 * res['mu'] + res['tau'], rtol=1e-5
            )

        with subtests.test('integer seed'):
            # equivalent to the key it seeds
            seed = int_seed(keys.pop())
            res_int = model.predict_potential_outcomes(
                x_test=test.x, pihat_test=test.pihat, key=seed
            )
            res_key = model.predict_potential_outcomes(
                x_test=test.x, pihat_test=test.pihat, key=random.key(seed)
            )
            assert_array_equal(res_int['delta'], res_key['delta'])

        with subtests.test('invalid rho'):
            for rho in (-1.5, 1.5, jnp.nan):
                with pytest.raises(EQX_RUNTIME_ERRORS, match='rho must be in'):
                    model.predict_potential_outcomes(
                        x_test=test.x, pihat_test=test.pihat, rho=rho, key=keys.pop()
                    )

    def test_binary_model(
        self, keys: split, subtests: Subtests, tmp_path: Path
    ) -> None:
        """Tests binary BCF end-to-end (initialization, offset, and predictions)."""
        # Generate data with non-trivial positive rate (~70% positive)
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        y_train = (train.y > np.percentile(train.y, 30)).astype(np.float32)

        model = bcf(
            x_train=train.x,
            y_train=y_train,
            z_train=train.z,
            pihat_train=train.pihat,
            x_test=train.x,
            z_test=train.z,
            pihat_test=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            outcome_type='binary',
            delta_max=0.9,
            seed=keys.pop(),
        )

        with subtests.test('offset'):
            assert model._y_std == 1.0
            assert model._y_mean == 0.0
            expected_offset = stats.norm.ppf(np.mean(y_train))
            assert_allclose(model.offset, expected_offset, rtol=1e-4)

        preds = model.predict(train.x, pihat_test=train.pihat)

        with subtests.test('predict'):
            assert 'mu' in preds
            assert 'tau' in preds
            assert 'tau_prob' in preds
            assert 'p1' in preds
            assert 'p0' in preds
            assert np.all((preds['p0'] >= 0.0) & (preds['p0'] <= 1.0))
            assert np.all((preds['p1'] >= 0.0) & (preds['p1'] <= 1.0))

        with subtests.test('test predictions'):
            # on the latent scale, with prob_test carrying the probability
            assert_array_equal(model.mu_test, preds['mu'])
            assert_array_equal(model.tau_test, preds['tau'])
            prob_test = model.prob_test
            assert prob_test is not None
            assert_close_matrices(
                prob_test, np.where(train.z, preds['p1'], preds['p0']), rtol=1e-5
            )
            assert np.all((prob_test >= 0.0) & (prob_test <= 1.0))

            # prob_test survives a save/load round-trip
            npz_path = tmp_path / 'test_bcf_binary.npz'
            model.save_npz(npz_path)
            assert_array_equal(bcf.load_npz(npz_path).prob_test, prob_test)

        with subtests.test('potential outcomes'):
            # 0/1 labels on a binary model
            po = model.predict_potential_outcomes(
                train.x, pihat_test=train.pihat, key=keys.pop()
            )
            assert np.isin(po['y0'], (0.0, 1.0)).all()
            assert np.isin(po['y1'], (0.0, 1.0)).all()

    def test_binary_requires_0_1(self, keys: split) -> None:
        """Binary BCF rejects outcomes that are not 0/1."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        with pytest.raises(ValueError, match='must be 0 or 1'):
            bcf(
                x_train=train.x,
                y_train=jnp.full(N_TRAIN, 2.0),
                z_train=train.z,
                pihat_train=train.pihat,
                outcome_type='binary',
                num_trees_mu=NUM_TREES_MU,
                num_trees_tau=NUM_TREES_TAU,
                ndpost=NDPOST,
                nskip=NSKIP,
                seed=keys.pop(),
            )

    def test_treatment_requires_0_1(self, keys: split) -> None:
        """BCF rejects treatments that are not 0/1."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        with pytest.raises(ValueError, match='must be 0 or 1'):
            bcf(
                x_train=train.x,
                y_train=train.y,
                z_train=jnp.full(N_TRAIN, 0.5),
                pihat_train=train.pihat,
                num_trees_mu=NUM_TREES_MU,
                num_trees_tau=NUM_TREES_TAU,
                ndpost=NDPOST,
                nskip=NSKIP,
                seed=keys.pop(),
            )

    @pytest.mark.parametrize(
        ('sample_intercept', 'num_chains'), [(True, None), (False, 2)]
    )
    def test_constructor_options(
        self, keys: split, sample_intercept: bool, num_chains: int | None
    ) -> None:
        """Constructor x_test/z_test, pihat toggle, tau_0 prior/toggle, chains, sigma_trace, maxdepth."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )
        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            x_test=test.x,
            z_test=test.z,
            pihat_test=test.pihat,
            include_pihat_in_mu=False,
            include_pihat_in_tau=True,
            tau_0_prior_var=0.5,
            sample_intercept=sample_intercept,
            standardize=False,
            maxdepth_mu=4,
            maxdepth_tau=3,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            num_chains=num_chains,
            seed=keys.pop(),
        )
        assert model._mcmc_state is not None
        assert model._mcmc_state.num_chains() == num_chains
        chain_shape = () if num_chains is None else (num_chains,)
        num_samples = math.prod(chain_shape) * NDPOST
        assert model._main_trace.tau_0.shape == (*chain_shape, NDPOST)
        assert model._main_trace.b.shape == (*chain_shape, NDPOST, 2)
        assert model.mu_test is not None
        assert model.mu_test.shape == (num_samples, N_TEST)
        tau_0_is_zero = model._main_trace.tau_0 == 0
        assert_array_equal(
            tau_0_is_zero, jnp.full((*chain_shape, NDPOST), not sample_intercept)
        )

        # the heap size is set by the maximum depth
        assert model._main_trace.mu.split_tree.shape[-1] == 2**4
        assert model._main_trace.tau.split_tree.shape[-1] == 2**3

        # the chains are concatenated one after the other
        error_cov_inv = model._main_trace.mu.error_cov_inv
        assert error_cov_inv.shape == (*chain_shape, NDPOST)
        assert_array_equal(model.sigma_trace, lax.rsqrt(error_cov_inv).reshape(-1))

        # test predictions computed at construction match predict()
        preds = model.predict(test.x, pihat_test=test.pihat)
        assert_array_equal(model.mu_test, preds['mu'])
        assert_array_equal(model.tau_test, preds['tau'])
        assert_array_equal(model.yhat_test, preds['mu'] + test.z * preds['tau'])
        assert model.prob_test is None

    def test_no_test_predictions(self, keys: split) -> None:
        """Without x_test, the test prediction attributes stay None."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            seed=int_seed(keys.pop()),  # covers integer seeds
        )
        assert model.mu_test is None
        assert model.tau_test is None
        assert model.yhat_test is None
        assert model.prob_test is None

    def test_invalid_test_inputs(self, keys: split) -> None:
        """Inconsistent test inputs are rejected before running the MCMC."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )
        kwargs: dict = dict(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            seed=keys.pop(),
        )
        with pytest.raises(ValueError, match='require `x_test`'):
            bcf(**kwargs, z_test=test.z)
        with pytest.raises(ValueError, match='require `x_test`'):
            bcf(**kwargs, pihat_test=test.pihat)
        with pytest.raises(ValueError, match='`pihat_test` is required'):
            bcf(**kwargs, pihat_train=train.pihat, x_test=test.x)
        with pytest.raises(ValueError, match='fit without `pihat_train`'):
            bcf(**kwargs, x_test=test.x, pihat_test=test.pihat)
        with pytest.raises(ValueError, match='`pihat_train` is unused'):
            bcf(**kwargs, pihat_train=train.pihat, include_pihat_in_mu=False)
        # jaxtyping binds `m` across x_test/z_test/pihat_test, so disable it to
        # reach the explicit length checks (users run without the import hook)
        with (
            jaxtyping_disabled(),
            pytest.raises(ValueError, match=r'`z_test` has \d+ datapoints'),
        ):
            bcf(**kwargs, x_test=test.x, z_test=train.z)
        with (
            jaxtyping_disabled(),
            pytest.raises(ValueError, match=r'`pihat_test` has \d+ datapoints'),
        ):
            bcf(
                **kwargs, pihat_train=train.pihat, x_test=test.x, pihat_test=train.pihat
            )
        with pytest.raises(ValueError, match='must be 0 or 1'):
            bcf(**kwargs, x_test=test.x, z_test=jnp.full(N_TEST, 2.0))

    def test_invalid_train_lengths(self, keys: split) -> None:
        """Training inputs with a length different from `x_train` are rejected."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )
        kwargs: dict = dict(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            seed=keys.pop(),
        )
        # jaxtyping binds `n` across the training inputs, so disable it to reach
        # the explicit length checks
        for name, value in (
            ('y_train', test.y),
            ('z_train', test.z),
            ('pihat_train', test.pihat),
        ):
            kw: dict = dict(kwargs, **{name: value})
            with (
                jaxtyping_disabled(),
                pytest.raises(ValueError, match=rf'`{name}` has \d+ datapoints'),
            ):
                bcf(**kw)

    def test_x_test_format_mismatch(self, keys: split) -> None:
        """x_test format must match x_train, at construction and at predict."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        x_test_df = pd.DataFrame(np.asarray(train.x[:15, :]))
        with pytest.raises(ValueError, match='does not match x_train'):
            bcf(
                x_train=train.x,
                y_train=train.y,
                z_train=train.z,
                pihat_train=train.pihat,
                x_test=x_test_df,
                num_trees_mu=NUM_TREES_MU,
                num_trees_tau=NUM_TREES_TAU,
                ndpost=NDPOST,
                nskip=NSKIP,
                seed=keys.pop(),
            )
        model = bcf(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            seed=keys.pop(),
        )
        with pytest.raises(ValueError, match='does not match x_train'):
            model.predict(x_test_df)

    @pytest.mark.flaky(max_runs=5, rerun_filter=rerun_on_gpu)
    # on gpu the mcmc is not deterministic at fixed seed
    def test_seed_types(self, keys: split) -> None:
        """An integer seed is equivalent to its key."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        seed = int_seed(keys.pop())

        def fit(seed: int | Key[Array, '']) -> BCFPrediction:
            model = bcf(
                x_train=train.x,
                y_train=train.y,
                z_train=train.z,
                pihat_train=train.pihat,
                num_trees_mu=NUM_TREES_MU,
                num_trees_tau=NUM_TREES_TAU,
                ndpost=NDPOST,
                nskip=NSKIP,
                seed=seed,
            )
            return model.predict(train.x, pihat_test=train.pihat)

        pred_int = fit(seed)
        pred_key = fit(random.key(seed))
        assert_equal_approx_if_gpu(pred_int['mu'], pred_key['mu'])
        assert_equal_approx_if_gpu(pred_int['tau'], pred_key['tau'])

    def test_predict_invalid_pihat(self, keys: split) -> None:
        """Prediction checks `pihat_test` against how the model was fit."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )
        kwargs: dict = dict(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
        )

        model = bcf(**kwargs, pihat_train=train.pihat, seed=keys.pop())
        with pytest.raises(ValueError, match='`pihat_test` is required'):
            model.predict(test.x)
        with pytest.raises(ValueError, match='`pihat_test` is required'):
            model.predict_potential_outcomes(test.x, key=keys.pop())
        # jaxtyping binds `m` across x_test/pihat_test, so disable it to reach
        # the explicit length check
        with (
            jaxtyping_disabled(),
            pytest.raises(ValueError, match=r'`pihat_test` has \d+ datapoints'),
        ):
            model.predict(test.x, pihat_test=train.pihat)

        model = bcf(**kwargs, seed=keys.pop())
        with pytest.raises(ValueError, match='fit without `pihat_train`'):
            model.predict(test.x, pihat_test=test.pihat)

    def test_nan_inputs(self, keys: split) -> None:
        """NaN in the predictors or in the propensity scores is rejected."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )
        kwargs: dict = dict(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
            seed=keys.pop(),
        )

        with pytest.raises(ValueError, match='`pihat_train` contains NaN'):
            bcf(**kwargs, pihat_train=train.pihat.at[0].set(jnp.nan))

        nan_kwargs: dict = dict(kwargs, x_train=train.x.at[-1, -1].set(jnp.nan))
        with pytest.raises(ValueError, match='predictors contain NaN'):
            bcf(**nan_kwargs, pihat_train=train.pihat)

        model = bcf(**kwargs, pihat_train=train.pihat)
        with pytest.raises(ValueError, match='`pihat_test` contains NaN'):
            model.predict(test.x, pihat_test=test.pihat.at[0].set(jnp.nan))
        with pytest.raises(ValueError, match='predictors contain NaN'):
            model.predict(test.x.at[-1, -1].set(jnp.nan), pihat_test=test.pihat)

    def test_x64(self, keys: split) -> None:
        """`bcf` raises under `jax_enable_x64` or with 64-bit inputs."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )
        kw: dict = dict(
            x_train=train.x,
            y_train=train.y,
            z_train=train.z,
            pihat_train=train.pihat,
            num_trees_mu=NUM_TREES_MU,
            num_trees_tau=NUM_TREES_TAU,
            ndpost=NDPOST,
            nskip=NSKIP,
        )
        with raises_x64_enabled():
            bcf(**kw, seed=keys.pop())
        kw64: dict = dict(kw, pihat_train=to_64_bit(train.pihat))
        with pytest.raises(TypeError, match='`pihat_train` has dtype float64'):
            bcf(**kw64, seed=keys.pop())

        model = bcf(**kw, seed=keys.pop())
        with raises_x64_enabled():
            model.predict(test.x, pihat_test=test.pihat)
        with raises_x64_enabled():
            model.predict_potential_outcomes(
                test.x, key=keys.pop(), pihat_test=test.pihat
            )

    def test_x64_low_level(self, keys: split) -> None:
        """`init_bcf` and `step_bcf` raise under `jax_enable_x64` or with 64-bit inputs."""
        train = gen_bcf_data(keys.pop(), n=N_TRAIN)
        with raises_x64_enabled():
            init_bcf_state(keys.pop(), train)
        with pytest.raises(TypeError, match='`y` has dtype float64'):
            init_bcf_state(keys.pop(), train, y=to_64_bit(train.y))

        state = init_bcf_state(keys.pop(), train)
        with raises_x64_enabled():
            step_bcf(keys.pop(), state)
        with pytest.raises(TypeError, match=r'`state\..+` has dtype float64'):
            step_bcf(keys.pop(), to_64_bit(state))

    @pytest.mark.flaky(max_runs=5, rerun_filter=rerun_on_gpu)
    # on gpu the mcmc is not deterministic at fixed seed
    def test_numpy_input(self, keys: split) -> None:
        """Numpy inputs give the same results as jax arrays."""
        train, test = split_bcf_data(
            gen_bcf_data(keys.pop(), n=N_TRAIN + N_TEST), N_TRAIN
        )
        key = keys.pop()

        def fit(
            convert: Callable[[Array], Array | np.ndarray], seed: Key[Array, '']
        ) -> bcf:
            return bcf(
                x_train=convert(train.x),
                y_train=convert(train.y),
                z_train=convert(train.z),
                pihat_train=convert(train.pihat),
                x_test=convert(test.x),
                z_test=convert(test.z),
                pihat_test=convert(test.pihat),
                num_trees_mu=NUM_TREES_MU,
                num_trees_tau=NUM_TREES_TAU,
                ndpost=NDPOST,
                nskip=NSKIP,
                seed=seed,
            )

        model_jax = fit(jnp.asarray, key)
        model_np = fit(np.asarray, random.clone(key))
        assert_equal_approx_if_gpu(model_np.sigma_trace, model_jax.sigma_trace)
        assert_equal_approx_if_gpu(nnone(model_np.mu_test), nnone(model_jax.mu_test))
        assert_equal_approx_if_gpu(nnone(model_np.tau_test), nnone(model_jax.tau_test))
