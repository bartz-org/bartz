# bartz/tests/test_stochtree.py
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

"""Test `bartz.stochtree`, the shim mimicking the stochtree Python package."""

import re
from collections.abc import Mapping
from importlib.metadata import version
from itertools import permutations
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import jax
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import stochtree
from jax import Array, jit, random
from jax import numpy as jnp
from jax.scipy.special import ndtr
from jaxtyping import Key, Shaped
from numpy.testing import assert_array_less
from numpy.typing import ArrayLike
from packaging.version import Version
from pytest import Subtests  # noqa: PT013
from scipy import stats

import bartz.stochtree as bst
from bartz._interface import varcount
from bartz._jaxext import jaxtyping_disabled, split
from bartz._typing import kwdict
from bartz.stochtree._bcf import resolve_priors as resolve_bcf_priors
from bartz.stochtree._preprocess import Preprocessor, to_narwhals
from bartz.stochtree._stochtree import build_dataclass
from bartz.testing import gen_data
from tests.test_bcf import gen_bcf_data
from tests.util import (
    EQX_RUNTIME_ERRORS,
    assert_allclose,
    assert_array_equal,
    assert_close_matrices,
    assert_different_matrices,
    clipped_logit,
    condf,
    condp,
    int_seed,
    nnone,
    raises_x64_enabled,
    rerun_on_gpu,
    rhat_rank,
    sum_trees_prior_cov_inv_conditional_mean,
    to_64_bit,
)

# Common static settings shared across the module. jax recompiles whenever an
# array shape or a static loop length changes, so every test that has no reason
# to need a specific value uses these, letting jax reuse compiled code.
N_TRAIN = 50
N_TEST = 20
NUM_BURNIN = 20
NUM_MCMC = 40

_GEN_KW: kwdict = dict(p=4, q=2, sigma2_lin=0.5, sigma2_quad=0.5, sigma2_eps=0.5)
# `BARTModel.sample` keyword bundle for the common case: the grow-from-root
# sampler is off and the loop lengths are fixed, so the compiled code is reused
# across tests. Tests that must deviate expand `dict(_SAMPLE_KW, ...)`.
_SAMPLE_KW: Mapping = MappingProxyType(
    dict(num_gfr=0, num_burnin=NUM_BURNIN, num_mcmc=NUM_MCMC)
)
# dataframe libraries exercised by the preprocessing tests
_FLAVORS = ('pandas', 'pandas-arrow', 'polars', 'pyarrow')


class _Data(NamedTuple):
    X_train: Shaped[Array, '...']  # (n, p)
    y_train: Shaped[Array, '...']  # (n,) for continuous, (n,) int for binary
    X_test: Shaped[Array, '...']  # (m, p)


def _make_continuous(keys: split, n: int = N_TRAIN, n_test: int = N_TEST) -> _Data:
    train = gen_data(keys.pop(), n=n, outcome_type='continuous', **_GEN_KW)
    test = gen_data(keys.pop(), n=n_test, outcome_type='continuous', **_GEN_KW)
    return _Data(X_train=train.x.T, y_train=train.y, X_test=test.x.T)


def _make_binary(keys: split, n: int = N_TRAIN, n_test: int = N_TEST) -> _Data:
    train = gen_data(keys.pop(), n=n, outcome_type='binary', **_GEN_KW)
    test = gen_data(keys.pop(), n=n_test, outcome_type='binary', **_GEN_KW)
    return _Data(X_train=train.x.T, y_train=train.y.astype(jnp.int32), X_test=test.x.T)


@pytest.fixture
def continuous_data(keys: split) -> _Data:
    """Continuous train/test data with the module's common shapes."""
    return _make_continuous(keys)


@pytest.fixture
def binary_data(keys: split) -> _Data:
    """Binary train/test data with the module's common shapes."""
    return _make_binary(keys)


def _rhat_two_chains(
    a: Shaped[ArrayLike, '*shape'], b: Shaped[ArrayLike, '*shape']
) -> Shaped[np.ndarray, '...']:
    """Compute rank-normalized Rhat between two ``(n, num_samples)`` matrices.

    Treats each of the two arrays as one MCMC chain of ``num_samples`` draws
    for each of the ``n`` outputs.
    """
    stacked = np.stack(
        [np.asarray(a, dtype=float).T, np.asarray(b, dtype=float).T], axis=0
    )
    return rhat_rank(stacked, split=False)


def test_continuous_smoke(continuous_data: _Data, keys: split) -> None:
    """Sample a small continuous model and check output shapes."""
    data = continuous_data
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        general_params={'random_seed': keys.pop()},
        **_SAMPLE_KW,
    )
    assert m.is_sampled()
    assert m.y_hat_train.shape == (data.X_train.shape[0], m.num_samples)
    assert nnone(m.y_hat_test).shape == (data.X_test.shape[0], m.num_samples)
    assert nnone(m.global_var_samples).shape == (m.num_samples,)
    assert m.outcome_model.outcome == 'continuous'
    n, p = data.X_train.shape
    assert (m.n_train, m.n_test, m.num_covariates) == (n, N_TEST, p)
    assert m.has_test
    assert m.keep_every == 1


def test_x64(continuous_data: _Data, keys: split) -> None:
    """Check `BARTModel` raises under `jax_enable_x64` or with 64-bit inputs."""
    data = continuous_data
    kw: dict = dict(X_train=data.X_train, y_train=data.y_train, **_SAMPLE_KW)
    with raises_x64_enabled():
        bst.BARTModel().sample(**kw)
    kw64: dict = dict(kw, y_train=to_64_bit(data.y_train))
    with pytest.raises(TypeError, match='`y_train` has dtype float64'):
        bst.BARTModel().sample(**kw64)

    m = bst.BARTModel()
    m.sample(**kw, general_params={'random_seed': keys.pop()})
    with raises_x64_enabled():
        m.predict(data.X_test)


def test_predict_shapes(continuous_data: _Data, keys: split) -> None:
    """Check the various combinations of `type`, `terms`, and `scale`."""
    data = continuous_data
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        general_params={'random_seed': keys.pop()},
        **_SAMPLE_KW,
    )
    assert m.predict(data.X_test, terms='y_hat').shape == (
        data.X_test.shape[0],
        m.num_samples,
    )
    assert m.predict(data.X_test, terms='y_hat', type='mean').shape == (
        data.X_test.shape[0],
    )
    full = m.predict(data.X_test, terms='all')
    assert isinstance(full, dict)
    assert full['y_hat'].shape == (data.X_test.shape[0], m.num_samples)
    assert not m.has_test
    assert m.n_test == 0
    with pytest.raises(ValueError, match='does not have test set'):
        m.extract_parameter('y_hat_test')


def test_binary_smoke(binary_data: _Data, keys: split) -> None:
    """Sample a probit model and check probability-scale predictions."""
    data = binary_data
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        general_params={
            'outcome_model': bst.OutcomeModel(outcome='binary', link='probit'),
            'random_seed': keys.pop(),
        },
        **_SAMPLE_KW,
    )
    assert m.outcome_model.outcome == 'binary'
    prob = np.asarray(
        m.predict(data.X_test, terms='y_hat', type='mean', scale='probability')
    )
    assert prob.shape == (data.X_test.shape[0],)
    assert ((prob >= 0) & (prob <= 1)).all()
    # like stochtree, the error variance is fixed for probit
    assert not m.sample_sigma2_global
    assert m.global_var_samples is None
    with pytest.raises(ValueError, match='does not have global variance'):
        m.extract_parameter('sigma2')
    contrast = m.compute_contrast(
        data.X_test, data.X_test[::-1, :], type='mean', scale='probability'
    )
    assert_close_matrices(contrast, prob[::-1] - prob, rtol=1e-5)


@pytest.mark.parametrize('terms', ['mean_forest', 'all', ['y_hat', 'mean_forest']])
def test_class_scale_requires_single_y_hat(
    binary_data: _Data,
    terms: Literal['mean_forest', 'all'] | list[Literal['y_hat', 'mean_forest']],
    keys: split,
) -> None:
    """`scale='class'` matches stochtree: only a single 'y_hat' term is allowed."""
    data = binary_data
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        general_params={
            'outcome_model': bst.OutcomeModel(outcome='binary', link='probit'),
            'random_seed': keys.pop(),
        },
        **_SAMPLE_KW,
    )
    with pytest.raises(ValueError, match="single 'y_hat'"):
        m.predict(data.X_test, terms=terms, scale='class')
    # the single-'y_hat' request works and returns 0/1 labels
    cls = np.asarray(m.predict(data.X_test, terms='y_hat', scale='class'))
    assert np.isin(cls, (0, 1)).all()


def test_multi_chain(continuous_data: _Data, keys: split) -> None:
    """`num_chains > 1` concatenates samples across chains."""
    data = continuous_data
    num_chains = 3
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        general_params={'num_chains': num_chains, 'random_seed': keys.pop()},
        **_SAMPLE_KW,
    )
    assert m.num_samples == num_chains * NUM_MCMC
    assert m.y_hat_train.shape[1] == num_chains * NUM_MCMC


def _sample_model(
    data: _Data, key: Key[Array, ''], *, binary: bool = False
) -> bst.BARTModel:
    """Sample a model with the module's common settings, with `X_test`."""
    general_params: dict = {'random_seed': key}
    if binary:
        general_params['outcome_model'] = bst.OutcomeModel('binary', 'probit')
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        X_test=data.X_test,
        general_params=general_params,
        **_SAMPLE_KW,
    )
    return m


def test_extract_parameter(continuous_data: _Data, keys: split) -> None:
    """`extract_parameter` returns the sample attributes by stochtree's names."""
    m = _sample_model(continuous_data, keys.pop())
    for term in ('sigma2', 'global_error_scale', 'sigma2_global'):
        assert m.extract_parameter(term) is m.global_var_samples
    for term in ('sigma2_leaf', 'leaf_scale'):
        assert m.extract_parameter(term) is m.leaf_scale_samples
    assert m.extract_parameter('y_hat_train') is m.y_hat_train
    assert m.extract_parameter('y_hat_test') is m.y_hat_test
    with jaxtyping_disabled(), pytest.raises(ValueError, match='not a valid'):
        m.extract_parameter('bogus')  # ty: ignore[invalid-argument-type]


def test_compute_contrast(continuous_data: _Data, keys: split) -> None:
    """`compute_contrast` is the difference of two predictions."""
    data = continuous_data
    m = _sample_model(data, keys.pop())
    X_0, X_1 = data.X_test, data.X_test[::-1, :]
    expected = m.predict(X_1, terms='y_hat') - m.predict(X_0, terms='y_hat')
    assert_array_equal(m.compute_contrast(X_0, X_1), expected)
    assert_array_equal(m.compute_contrast(X_0, X_1, type='mean'), expected.mean(axis=1))
    with (
        jaxtyping_disabled(),
        pytest.raises(ValueError, match="'linear' or 'probability'"),
    ):
        m.compute_contrast(
            X_0,
            X_1,
            scale='class',  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="scale must be 'linear'"):
        m.compute_contrast(X_0, X_1, scale='probability')


def test_compute_posterior_interval(continuous_data: _Data, keys: split) -> None:
    """`compute_posterior_interval` computes quantiles of the predictions."""
    data = continuous_data
    m = _sample_model(data, keys.pop())
    pred = np.asarray(m.predict(data.X_test, terms='y_hat'))
    interval = m.compute_posterior_interval(data.X_test, terms='y_hat', level=0.9)
    assert interval.keys() == {'lower', 'upper'}
    assert_close_matrices(interval['lower'], np.quantile(pred, 0.05, axis=1), rtol=1e-6)
    assert_close_matrices(interval['upper'], np.quantile(pred, 0.95, axis=1), rtol=1e-6)
    full = m.compute_posterior_interval(data.X_test)
    assert full.keys() == {'y_hat', 'mean_forest_predictions'}
    with pytest.raises(EQX_RUNTIME_ERRORS, match='level'):
        m.compute_posterior_interval(data.X_test, level=1.0)


def test_sample_posterior_predictive_continuous(
    continuous_data: _Data, keys: split
) -> None:
    """The draws are normal around the predictions, with the sampled variance."""
    data = continuous_data
    key = keys.pop()
    m = _sample_model(data, random.clone(key))
    draws = np.asarray(m.sample_posterior_predictive(data.X_test))
    # with less than 1000 posterior samples, draw at least 1000 per observation
    num_draws = -(-1000 // m.num_samples)
    assert draws.shape == (N_TEST, m.num_samples, num_draws)
    eta = np.asarray(nnone(m.y_hat_test))
    sigma = np.sqrt(nnone(m.global_var_samples))
    z = (draws - eta[:, :, None]) / sigma[:, None]
    assert_allclose(z.mean(), 0, atol=0.05)
    assert_allclose(z.std(), 1, rtol=0.05)

    # each call gives new draws, determined by the seed
    draws1 = m.sample_posterior_predictive(data.X_test, num_draws_per_sample=1)
    assert draws1.shape == (N_TEST, m.num_samples)
    assert_different_matrices(draws1, draws[:, :, 0], rtol=0.1, atol=0)
    m2 = _sample_model(data, key)
    draws2 = m2.sample_posterior_predictive(data.X_test)
    assert_close_matrices(draws2, draws, rtol=condp(draws2, 0, 1e-3), reduce_rank=True)


def test_sample_posterior_predictive_binary(binary_data: _Data, keys: split) -> None:
    """The draws are Bernoulli with the predicted probability."""
    data = binary_data
    m = _sample_model(data, keys.pop(), binary=True)
    draws = np.asarray(m.sample_posterior_predictive(data.X_test))
    num_draws = -(-1000 // m.num_samples)
    assert draws.shape == (N_TEST, m.num_samples, num_draws)
    assert np.isin(draws, (0, 1)).all()
    prob = m.predict(data.X_test, terms='y_hat', type='mean', scale='probability')
    # sd <= sqrt(1/4 / 1000) = 0.016 per observation
    freq = draws.mean(axis=(1, 2)).astype(np.float32)
    assert_close_matrices(freq, prob, atol=0.08, ord=np.inf)


def test_not_sampled_error(continuous_data: _Data) -> None:
    """Using the model before `sample` raises `NotSampledError`."""
    X = continuous_data.X_test
    m = bst.BARTModel()
    assert not m.is_sampled()
    assert str(m) == 'Empty BARTModel() object: not yet sampled'
    calls = (
        lambda: m.predict(X),
        lambda: m.compute_contrast(X, X),
        lambda: m.compute_posterior_interval(X),
        lambda: m.sample_posterior_predictive(X),
        lambda: m.extract_parameter('sigma2'),
        m.summary,
    )
    for call in calls:
        with pytest.raises(bst.NotSampledError):
            call()


def test_failed_sample_keeps_model(continuous_data: _Data, keys: split) -> None:
    """A `sample` call that raises leaves the model as it was."""
    data = continuous_data
    df_train = pd.DataFrame(np.asarray(data.X_train)).add_prefix('x')

    m = bst.BARTModel()
    with pytest.raises(TypeError, match='must also be a DataFrame'):
        m.sample(
            X_train=df_train,
            y_train=data.y_train,
            X_test=data.X_test,
            general_params={'random_seed': keys.pop()},
            **_SAMPLE_KW,
        )
    assert not m.is_sampled()

    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        general_params={'random_seed': keys.pop()},
        **_SAMPLE_KW,
    )
    pred = m.predict(data.X_test, terms='y_hat')
    with pytest.raises(ValueError, match='length mismatch'):
        m.sample(
            X_train=df_train,
            y_train=data.y_train[:-1],
            general_params={'random_seed': keys.pop()},
            **_SAMPLE_KW,
        )
    assert_array_equal(m.predict(data.X_test, terms='y_hat'), pred)

    # this one fails after the MCMC
    with jaxtyping_disabled(), pytest.raises(ValueError, match='Input format mismatch'):
        m.sample(
            X_train=data.X_train,
            y_train=data.y_train,
            X_test=data.X_test[:, :-1],
            general_params={'random_seed': keys.pop()},
            **_SAMPLE_KW,
        )
    assert_array_equal(m.predict(data.X_test, terms='y_hat'), pred)


def test_missing_num_gfr_raises(continuous_data: _Data, keys: split) -> None:
    """`num_gfr` is keyword-only with no default; omitting it is a TypeError."""
    data = continuous_data
    m = bst.BARTModel()
    with pytest.raises(TypeError, match='num_gfr'):
        m.sample(  # ty: ignore[missing-argument]
            X_train=data.X_train,
            y_train=data.y_train,
            num_burnin=NUM_BURNIN,
            num_mcmc=NUM_MCMC,
            general_params={'random_seed': keys.pop()},
        )


def test_positional_x_test_raises(continuous_data: _Data) -> None:
    """`X_test` is keyword-only, stochtree's third positional argument is a leaf basis."""
    data = continuous_data
    m = bst.BARTModel()
    with pytest.raises(TypeError, match='positional'):
        m.sample(
            data.X_train,
            data.y_train,
            data.X_test,  # ty: ignore[too-many-positional-arguments]
            **_SAMPLE_KW,
        )


def test_num_gfr_nonzero_raises(continuous_data: _Data, keys: split) -> None:
    """The grow-from-root sampler is not supported."""
    data = continuous_data
    m = bst.BARTModel()
    sample_kw: kwdict = dict(_SAMPLE_KW, num_gfr=1)
    with pytest.raises(NotImplementedError, match='grow-from-root'):
        m.sample(
            X_train=data.X_train,
            y_train=data.y_train,
            general_params={'random_seed': keys.pop()},
            **sample_kw,
        )


@pytest.mark.parametrize('num_chains', [1, 2])
@pytest.mark.parametrize('outcome', ['continuous', 'binary'])
def test_sample_sigma2_leaf(
    outcome: Literal['continuous', 'binary'],
    num_chains: int,
    keys: split,
    subtests: Subtests,
) -> None:
    """Stochtree's default `sample_sigma2_leaf=True` samples the leaf variance."""
    is_probit = outcome == 'binary'
    data = _make_binary(keys) if is_probit else _make_continuous(keys)
    num_trees = 20
    shape = 5.0
    scale = 0.3
    sigma2_leaf_init = 0.7
    m = bst.BARTModel()
    # `sample_sigma2_leaf` is intentionally omitted so the stochtree default kicks in.
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        num_gfr=0,
        num_burnin=NUM_BURNIN,
        num_mcmc=NUM_MCMC,
        general_params={
            'random_seed': keys.pop(),
            'num_chains': num_chains,
            'outcome_model': bst.OutcomeModel(outcome),
        },
        mean_forest_params={
            'num_trees': num_trees,
            'sigma2_leaf_shape': shape,
            'sigma2_leaf_scale': scale,
            'sigma2_leaf_init': sigma2_leaf_init,
        },
    )

    with subtests.test('prior'):
        # stochtree's IG(shape / 2, scale / 2) is Wishart(nu=shape, rate=scale)
        # on the leaf precision; bartz has the precision of the sum of trees,
        # whose variance is `num_trees` times larger
        prior = m._bart._mcmc_state.forest.sum_trees_prior_cov_inv
        assert_allclose(nnone(prior.nu), shape, rtol=1e-6)
        assert_allclose(nnone(prior.rate), num_trees * scale, rtol=1e-6)
        # the trace starts after the first step, so check the start value
        # on the helper that builds the prior
        prior = bst._stochtree.resolve_leaf_variance_prior(
            shape,
            scale,
            sigma2_leaf_init,
            num_trees=num_trees,
            is_probit=is_probit,
            var_resid_train=1.0,
        )
        assert_allclose(prior.value, 1 / (num_trees * sigma2_leaf_init), rtol=1e-6)

    with subtests.test('samples'):
        assert m.sample_sigma2_leaf
        samples = nnone(m.leaf_scale_samples)
        assert samples.shape == (m.num_samples,)
        assert_array_less(0, samples)
        assert samples.std() > 0

    with subtests.test('default_scale'):
        # default scale is var(resid) / num_trees (continuous) or 1 / num_trees,
        # times `num_trees` for the sum of trees
        m.sample(
            X_train=data.X_train,
            y_train=data.y_train,
            num_gfr=0,
            num_burnin=NUM_BURNIN,
            num_mcmc=NUM_MCMC,
            general_params={
                'random_seed': keys.pop(),
                'num_chains': num_chains,
                'outcome_model': bst.OutcomeModel(outcome),
            },
            mean_forest_params={'num_trees': num_trees},
        )
        prior = m._bart._mcmc_state.forest.sum_trees_prior_cov_inv
        assert_allclose(nnone(prior.nu), 3.0, rtol=1e-6)
        assert_allclose(nnone(prior.rate), 1.0, rtol=1e-6)


def test_sample_sigma2_leaf_false(continuous_data: _Data, keys: split) -> None:
    """With `sample_sigma2_leaf=False` the leaf variance stays fixed."""
    data = continuous_data
    m = bst.BARTModel()
    sample_kw: dict = dict(_SAMPLE_KW, mean_forest_params={'sample_sigma2_leaf': False})
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        general_params={'random_seed': keys.pop()},
        **sample_kw,
    )
    assert not m.sample_sigma2_leaf
    assert m.leaf_scale_samples is None
    with pytest.raises(ValueError, match='does not have leaf variance'):
        m.extract_parameter('sigma2_leaf')
    prior = m._bart._mcmc_state.forest.sum_trees_prior_cov_inv
    assert prior.nu is None
    prec = m._bart._main_trace.sum_trees_prior_cov_inv
    assert_array_equal(prec, jnp.full(prec.shape, prec[0]))


def test_sample_sigma2_global_false(continuous_data: _Data, keys: split) -> None:
    """With `sample_sigma2_global=False` the error variance stays at `sigma2_init`."""
    # scale y to check the predictive draws use the original outcome scale
    y = 100 * continuous_data.y_train

    gp: dict = {'sample_sigma2_global': False, 'sigma2_init': 0.25}
    m = bst.BARTModel()
    with pytest.warns(UserWarning, match='`error_cov_inv` has no prior'):
        m.sample(
            X_train=continuous_data.X_train,
            y_train=y,
            general_params=dict(gp, random_seed=keys.pop()),
            **_SAMPLE_KW,
        )

    assert not m.sample_sigma2_global
    assert m.global_var_samples is None

    with pytest.raises(ValueError, match='does not have global variance'):
        m.extract_parameter('sigma2')

    sdev = m._bart.get_error_sdev()
    assert_close_matrices(sdev, jnp.full(sdev.shape, 0.5), rtol=1e-6)

    draws = m.sample_posterior_predictive(continuous_data.X_train)
    residuals = np.asarray(draws) - np.asarray(m.y_hat_train)[:, :, None]
    assert_allclose(residuals.std(), 0.5 * m.y_std, rtol=0.05)

    st_model = stochtree.BARTModel()
    st_model.sample(
        # WORKAROUND(stochtree<0.4.3): pre-0.4.3 stochtree rejects float32 input
        X_train=np.asarray(continuous_data.X_train, np.float64),
        y_train=np.asarray(y, np.float64),
        general_params=gp,
        **_SAMPLE_KW,
    )
    assert str(m) == str(st_model)


def _sample_with_prior(
    data: _Data, shape: float, scale: float, keys: split
) -> bst.BARTModel:
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        general_params={
            'sigma2_global_shape': shape,
            'sigma2_global_scale': scale,
            'random_seed': keys.pop(),
        },
        **_SAMPLE_KW,
    )
    return m


def test_one_sided_zero_scale_prior(continuous_data: _Data, keys: split) -> None:
    """IG(shape>0, 0) maps to a positive-df, zero-rate prior and stays finite."""
    m = _sample_with_prior(continuous_data, shape=1.5, scale=0.0, keys=keys)
    assert np.all(np.isfinite(m.global_var_samples))


def test_one_sided_zero_shape_prior_yields_nan(
    continuous_data: _Data, keys: split
) -> None:
    """IG(0, scale>0) is unrepresentable (positive rate, zero df) and yields NaN.

    bartz's rate is ``sigma_df * square(sigma_scale)``, so a zero-df prior cannot
    carry a positive rate; the wrapper surfaces this visibly as NaN samples
    rather than silently dropping the scale.
    """
    m = _sample_with_prior(continuous_data, shape=0.0, scale=0.5, keys=keys)
    assert np.all(np.isnan(m.global_var_samples))


def test_unknown_dict_keys_rejected(continuous_data: _Data, keys: split) -> None:
    """Unknown keys in `general_params` / `mean_forest_params` raise."""
    data = continuous_data
    m = bst.BARTModel()
    with pytest.raises(ValueError, match='general_params contains unsupported key'):
        m.sample(
            X_train=data.X_train,
            y_train=data.y_train,
            general_params={'bogus': 1, 'random_seed': keys.pop()},
            **_SAMPLE_KW,
        )
    m = bst.BARTModel()
    sample_kw: kwdict = dict(_SAMPLE_KW, mean_forest_params={'bogus': 1})
    with pytest.raises(ValueError, match='mean_forest_params contains unsupported key'):
        m.sample(
            X_train=data.X_train,
            y_train=data.y_train,
            general_params={'random_seed': keys.pop()},
            **sample_kw,
        )


def test_unsupported_outcome_model_raises(binary_data: _Data, keys: split) -> None:
    """Cloglog and other unsupported link functions are rejected."""
    data = binary_data
    m = bst.BARTModel()
    # `link='cloglog'` is deliberately unsupported; disable jaxtyping so the
    # import-hook Literal check doesn't pre-empt the `NotImplementedError`
    # raised by `OutcomeModel.__post_init__` for the unsupported combination.
    with (
        jaxtyping_disabled(),
        pytest.raises(NotImplementedError, match='unsupported outcome_model'),
    ):
        m.sample(
            X_train=data.X_train,
            y_train=data.y_train,
            general_params={
                'outcome_model': bst.OutcomeModel(
                    outcome='binary',
                    link='cloglog',  # ty: ignore[invalid-argument-type]
                ),
                'random_seed': keys.pop(),
            },
            **_SAMPLE_KW,
        )


def test_observation_weights_raises(continuous_data: _Data) -> None:
    """`observation_weights` are rejected, since stochtree's are broken."""
    data = continuous_data
    m = bst.BARTModel()
    with pytest.raises(NotImplementedError, match='observation_weights'):
        m.sample(
            X_train=data.X_train,
            y_train=data.y_train,
            observation_weights=np.ones(data.X_train.shape[0]),
            **_SAMPLE_KW,
        )


def test_variable_weights_validation(continuous_data: _Data, keys: split) -> None:
    """`variable_weights` must be non-negative, and not all zero."""
    data = continuous_data
    p = data.X_train.shape[1]
    for weights in (np.full(p, -1.0), np.full(p, np.nan), np.zeros(p)):
        m = bst.BARTModel()
        with pytest.raises(EQX_RUNTIME_ERRORS, match='with at least one > 0'):
            m.sample(
                X_train=data.X_train,
                y_train=data.y_train,
                general_params={'variable_weights': weights, 'random_seed': keys.pop()},
                **_SAMPLE_KW,
            )


def _sample_blocked(
    data: _Data,
    key: Key[Array, ''],
    *,
    general_params: Mapping[str, Any] = MappingProxyType({}),
    mean_forest_params: Mapping[str, Any] = MappingProxyType({}),
    bart_kwargs: Mapping[str, Any] = MappingProxyType({}),
) -> bst.BARTModel:
    m = bst.BARTModel()
    m.sample(
        X_train=data.X_train,
        y_train=data.y_train,
        general_params=dict(general_params, random_seed=key),
        mean_forest_params=mean_forest_params,
        bart_kwargs=bart_kwargs,
        **_SAMPLE_KW,
    )
    return m


@pytest.mark.parametrize(
    ('params', 'blocked'),
    [
        ({'variable_weights': np.array([1.0, 0.0, 2.0, 0.0])}, (1, 3)),
        ({'keep_vars': [0, 2]}, (1, 3)),
        ({'keep_vars': np.array([0, 2])}, (1, 3)),
        ({'keep_vars': [0, 2, 0]}, (1, 3)),
        ({'drop_vars': [1]}, (1,)),
        ({'drop_vars': np.array([1])}, (1,)),
        ({'keep_vars': jnp.array([0, 2])}, (1, 3)),
        (
            {'drop_vars': [1], 'variable_weights': np.array([1.0, 1.0, 0.0, 1.0])},
            (1, 2),
        ),
        ({'keep_vars': [0, 2], 'drop_vars': [0]}, (1, 3)),
        ({'drop_vars': [1], 'rm_const': False}, (1,)),
        ({'keep_vars': jnp.array([0, 2]), 'rm_const': False}, (1, 3)),
        (
            {'variable_weights': np.array([1.0, 0.0, 2.0, 0.0]), 'rm_const': False},
            (1, 3),
        ),
    ],
)
def test_blocked_covariates(
    continuous_data: _Data, keys: split, params: dict, blocked: tuple[int, ...]
) -> None:
    """Covariates with zero weight, or excluded by keep/drop_vars, are never split on."""
    gp = {k: v for k, v in params.items() if k == 'variable_weights'}
    mfp = {k: v for k, v in params.items() if k in ('keep_vars', 'drop_vars')}
    bkw = {k: v for k, v in params.items() if k == 'rm_const'}
    m = _sample_blocked(
        continuous_data,
        keys.pop(),
        general_params=gp,
        mean_forest_params=mfp,
        bart_kwargs=bkw,
    )
    varcount = np.asarray(m._bart.varcount.sum(axis=0))
    is_blocked = np.isin(np.arange(varcount.size), blocked)
    assert_array_equal(varcount[is_blocked], np.zeros(len(blocked), varcount.dtype))
    assert np.all(varcount[~is_blocked] > 0)


@pytest.mark.parametrize(
    ('mfp', 'match'),
    [
        ({'keep_vars': ['a']}, 'names only if X_train is a dataframe'),
        ({'keep_vars': [[0, 1]]}, 'must be a list or 1d array'),
        ({'keep_vars': [0.5]}, 'must contain covariate names or indices'),
        ({'keep_vars': np.array(['x0', 1], object)}, 'names or indices, got object'),
    ],
)
def test_keep_drop_vars_validation(
    continuous_data: _Data, keys: split, mfp: dict, match: str
) -> None:
    """Invalid `keep_vars` and `drop_vars` raise."""
    with jaxtyping_disabled(), pytest.raises(ValueError, match=match):
        _sample_blocked(continuous_data, keys.pop(), mean_forest_params=mfp)


@pytest.mark.parametrize(
    ('mfp', 'match'),
    [
        ({'drop_vars': [4]}, r'indices outside \[0, 4\)'),
        ({'drop_vars': jnp.array([-1])}, r'indices outside \[0, 4\)'),
        ({'keep_vars': []}, 'with at least one > 0'),
    ],
)
def test_keep_drop_vars_runtime_validation(
    continuous_data: _Data, keys: split, mfp: dict, match: str
) -> None:
    """Invalid values of `keep_vars` and `drop_vars` raise when checked by jax."""
    with pytest.raises(EQX_RUNTIME_ERRORS, match=match):
        _sample_blocked(continuous_data, keys.pop(), mean_forest_params=mfp)


def test_standardization_matches(continuous_data: _Data, keys: split) -> None:
    """``y_bar`` / ``y_std`` are computed identically to stochtree (modulo float32)."""
    data = continuous_data
    # Shift the outcome away from a near-zero mean: y_bar is compared at
    # rtol=1e-6, and the float32-vs-float64 relative error on the mean blows up
    # when |mean(y_train)| is tiny (the raw DGP mean is ~-0.05). std is
    # shift-invariant, so this only hardens the y_bar comparison.
    y_train = data.y_train + 1.0
    st_model = stochtree.BARTModel()
    # WORKAROUND(stochtree<0.4.3): pre-0.4.3 stochtree rejects float32 input; cast
    # X_train/y_train to float64. Drop dtype=np.float64 once the floor reaches 0.4.3.
    st_model.sample(
        X_train=np.asarray(data.X_train, dtype=np.float64),
        y_train=np.asarray(y_train, dtype=np.float64),
        num_gfr=0,
        num_burnin=NUM_BURNIN,
        num_mcmc=NUM_MCMC,
        mean_forest_params={'sample_sigma2_leaf': False},
        general_params={'random_seed': int_seed(keys.pop())},
    )
    bz_model = bst.BARTModel()
    bz_model.sample(
        X_train=data.X_train,
        y_train=y_train,
        general_params={'random_seed': keys.pop()},
        **_SAMPLE_KW,
    )
    # bartz computes the standardization in float32; stochtree in float64.
    assert_allclose(bz_model.y_bar, st_model.y_bar, rtol=1e-6)
    assert_allclose(bz_model.y_std, st_model.y_std, rtol=1e-6)


def test_no_standardize_prior_centered_at_zero(
    continuous_data: _Data, keys: split
) -> None:
    """Without standardization, the forest prior is centered at 0 like in stochtree."""
    data = continuous_data
    num_trees = bst.MeanForestParams().num_trees
    kwargs: dict = dict(
        # WORKAROUND(stochtree<0.4.3): pre-0.4.3 stochtree rejects float32; cast
        # X_train/y_train to float64. Drop dtype=np.float64 at 0.4.3.
        X_train=np.asarray(data.X_train, dtype=np.float64),
        y_train=np.asarray(data.y_train, dtype=np.float64) + 10.0,
        general_params={
            'standardize': False,
            'sample_sigma2_global': False,
            'sigma2_init': 1.0,
            'random_seed': int_seed(keys.pop()),
        },
        # a prior variance of sigma^2 / n on the sum of trees shrinks the fit
        # halfway to the center of the prior
        mean_forest_params={
            'sample_sigma2_leaf': False,
            'sigma2_leaf_init': 1 / (N_TRAIN * num_trees),
        },
        **_SAMPLE_KW,
    )
    st_model = stochtree.BARTModel()
    st_model.sample(**kwargs)
    bz_model = bst.BARTModel()
    bz_model.sample(**kwargs)
    assert_allclose(bz_model.y_hat_train.mean(), st_model.y_hat_train.mean(), rtol=0.1)


class _Comparison(NamedTuple):
    outcome: Literal['continuous', 'binary']
    st_model: stochtree.BARTModel
    bz_model: bst.BARTModel
    X_test: Shaped[np.ndarray, 'm p']


@pytest.fixture
def comparison(request: pytest.FixtureRequest, keys: split) -> _Comparison:
    """Sample matching models from stochtree and bartz.stochtree.

    Parametrized indirectly on the outcome type ('continuous' or 'binary'),
    with 'continuous-leaf' also sampling the leaf variance. Returns the
    outcome type alongside the two fitted models and the test covariates.

    The *same* keyword-argument dict is fed to both `stochtree.BARTModel` and
    `bartz.stochtree.BARTModel`, exercising the interface compatibility: the
    inputs are float64 (which bartz silently downcasts); `num_gfr=0` is set
    explicitly because bartz rejects the stochtree default while stochtree
    happily accepts the override; and a single `OutcomeModel` instance is
    duck-typed identically by both packages.
    """
    outcome, _, leaf = request.param.partition('-')
    sample_leaf = leaf == 'leaf'
    num_burnin = 1000
    num_mcmc = 1000

    if outcome == 'continuous':
        data = _make_continuous(keys, n=50, n_test=80)
        # WORKAROUND(stochtree<0.4.3): pre-0.4.3 stochtree rejects float32; cast to
        # float64 (bartz downcasts). Drop dtype=np.float64 when the floor hits 0.4.3.
        y = np.asarray(data.y_train, dtype=np.float64)
        extra: dict = {}
    else:
        data = _make_binary(keys, n=50, n_test=80)
        y = np.asarray(data.y_train, dtype=np.int64)
        extra = {'outcome_model': bst.OutcomeModel(outcome='binary', link='probit')}

    # The same integer seed is shared by both packages; their unrelated RNGs
    # turn it into two effectively independent chains, which is what the Rhat
    # comparison wants. The OG stochtree requires a plain int seed.
    seed = int_seed(keys.pop())

    kwargs: dict = dict(
        # WORKAROUND(stochtree<0.4.3): pre-0.4.3 stochtree rejects float32; cast
        # X_train/X_test to float64 (bartz downcasts). Drop dtype=np.float64 at 0.4.3.
        X_train=np.asarray(data.X_train, dtype=np.float64),
        y_train=y,
        X_test=np.asarray(data.X_test, dtype=np.float64),
        num_gfr=0,
        num_burnin=num_burnin,
        num_mcmc=num_mcmc,
        general_params={'random_seed': seed, 'num_chains': 2, **extra},
        mean_forest_params={'sample_sigma2_leaf': sample_leaf, 'num_trees': 50},
    )

    st_model = stochtree.BARTModel()
    st_model.sample(**kwargs)
    bz_model = bst.BARTModel()
    bz_model.sample(**kwargs)
    return _Comparison(
        outcome=outcome, st_model=st_model, bz_model=bz_model, X_test=kwargs['X_test']
    )


@pytest.mark.parametrize(
    'comparison', ['continuous', 'binary', 'continuous-leaf'], indirect=True
)
def test_compare_with_stochtree(
    comparison: _Comparison, subtests: Subtests, capsys: pytest.CaptureFixture[str]
) -> None:
    """bartz.stochtree mixes with stochtree; per-output Rhat stays near 1.

    bartz reproduces stochtree's MCMC, so the two target the same posterior and
    differ only by Monte Carlo noise. The fixture picks an easy-to-converge
    regime (small ``n``, ``num_trees >= max(n, p)``) so that noise stays small;
    a single threshold just above 1 bounds both outcome types.
    """
    outcome = comparison.outcome
    st_model = comparison.st_model
    bz_model = comparison.bz_model

    # y_bar is deterministic and must match modulo float32 precision; for
    # binary it is ndtri(mean(y)).
    with subtests.test('y_bar'):
        assert_allclose(bz_model.y_bar, st_model.y_bar, rtol=1e-5)

    if outcome == 'continuous':
        with subtests.test('y_std'):
            assert_allclose(bz_model.y_std, st_model.y_std, rtol=1e-6)

    with subtests.test('rhat_y_hat_train'):
        rhat = _rhat_two_chains(bz_model.y_hat_train, st_model.y_hat_train)
        assert_array_less(rhat, 1.03)

    with subtests.test('rhat_y_hat_test'):
        rhat = _rhat_two_chains(nnone(bz_model.y_hat_test), nnone(st_model.y_hat_test))
        assert_array_less(rhat, 1.03)

    if outcome == 'continuous':
        with subtests.test('rhat_sigma'):
            bz_sigma = np.sqrt(np.asarray(bz_model.global_var_samples))
            st_sigma = np.sqrt(np.asarray(st_model.global_var_samples))
            # shape (1, num_samples) so rhat collapses to a scalar
            rhat = _rhat_two_chains(bz_sigma[None, :], st_sigma[None, :])
            assert_array_less(rhat, 1.05)

        if bz_model.sample_sigma2_leaf:
            with subtests.test('rhat_sigma2_leaf'):
                bz_leaf = np.asarray(bz_model.leaf_scale_samples)
                st_leaf = np.asarray(st_model.leaf_scale_samples)
                rhat = _rhat_two_chains(bz_leaf[None, :], st_leaf[None, :])
                # 1.15 is a bit high. The leaf variance is autocorrelated
                # (lag-1 ~0.94), and there are known systematic bartz/stochtree
                # discrepancies in setup/mcmc outputs (split grid vs data
                # points, a few % more leaves in bartz) not investigated further.
                assert_array_less(rhat, 1.15)

            with subtests.test('sum_trees_prec_conditional_mean'):
                prec, cond_mean = sum_trees_prior_cov_inv_conditional_mean(
                    bz_model._bart
                )
                assert_allclose(prec.mean(), cond_mean.mean(), rtol=0.02)
    else:
        with subtests.test('rhat_prob_train'):
            bz_prob = np.asarray(ndtr(bz_model.y_hat_train))
            st_prob = np.asarray(ndtr(st_model.y_hat_train))
            # logit-transform to spread the tails before computing Rhat
            bz_l = np.asarray(clipped_logit(bz_prob, 1e-5))
            st_l = np.asarray(clipped_logit(st_prob, 1e-5))
            rhat = _rhat_two_chains(bz_l, st_l)
            assert_array_less(rhat, 1.03)

    _check_interface_matches(comparison, subtests=subtests, capsys=capsys)


def _check_interface_matches(
    comparison: _Comparison, *, subtests: Subtests, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check the descriptive outputs and the output shapes match stochtree."""
    outcome = comparison.outcome
    st_model = comparison.st_model
    bz_model = comparison.bz_model
    X_test = comparison.X_test
    with subtests.test('attributes'):
        for attr in ('n_train', 'n_test', 'num_covariates', 'has_test', 'keep_every'):
            assert getattr(bz_model, attr) == getattr(st_model, attr), attr

    with subtests.test('has_term'):
        for term in ('mean_forest', 'y_hat', 'all'):
            assert bz_model.has_term(term) == st_model.has_term(term), term

    def st_description(text: str) -> str:
        # stochtree leaves `probit_outcome_model` False when probit is set with
        # `outcome_model`, so it describes the outcome as gaussian
        if outcome == 'binary':
            text = text.replace('as gaussian', 'with a probit link')
        return text

    with subtests.test('str'):
        assert str(bz_model) == st_description(str(st_model))
        assert repr(bz_model) == st_description(repr(st_model))

    with subtests.test('summary'):
        bz_model.summary()
        bz_out = capsys.readouterr().out
        st_model.summary()
        st_out = st_description(capsys.readouterr().out)
        # same text, up to the numerical values
        number = r'-?\d+\.\d+'
        assert re.sub(number, '#', bz_out) == re.sub(number, '#', st_out)

    with subtests.test('sample_posterior_predictive'):
        bz_draws = bz_model.sample_posterior_predictive(X_test)
        st_draws = st_model.sample_posterior_predictive(X=X_test)
        assert bz_draws.shape == st_draws.shape

    with subtests.test('compute_posterior_interval'):
        bz_interval = bz_model.compute_posterior_interval(X_test)
        st_interval = st_model.compute_posterior_interval(X=X_test)
        assert bz_interval.keys() == st_interval.keys()
        for term, bounds in bz_interval.items():
            assert bounds.keys() == st_interval[term].keys()
            for bound, value in bounds.items():
                assert value.shape == st_interval[term][bound].shape

    with subtests.test('compute_contrast'):
        X_1 = X_test[::-1, :]
        bz_contrast = bz_model.compute_contrast(X_test, X_1)
        st_contrast = st_model.compute_contrast(X_0=X_test, X_1=X_1)
        assert bz_contrast.shape == np.shape(st_contrast)


def test_jit(continuous_data: _Data, keys: split) -> None:
    """Test that jitting around BARTModel.sample and the prediction methods works.

    All values that aren't used for shape / Python-level control flow are
    passed as jit arguments, so any accidentally non-traceable use of them
    surfaces as a ConcretizationTypeError.
    """
    data = continuous_data
    p = data.X_train.shape[1]
    args: dict = {
        'key': keys.pop(),
        'X': data.X_train,
        'y': data.y_train,
        'X_test': data.X_test,
        'X_predict': data.X_test[:5],
        'sigma2_init': 1.0,
        'alpha': 0.95,
        'beta': 2.0,
        'sigma2_leaf_init': 1.0 / 200,
        'variable_weights': jnp.ones(p),
        'keep_vars': jnp.arange(1, p),
        'level': 0.9,
    }
    # devices can't be inferred from a jit tracer, so pre-determine the platform;
    # rm_const requires concrete max_split values, so disable it for tracing.
    bart_kwargs: dict = {
        'devices': jax.devices(args['y'].platform()),
        'rm_const': False,
    }

    def task(
        *,
        key: Shaped[Array, '...'],
        X: Shaped[Array, '...'],
        y: Shaped[Array, '...'],
        X_test: Shaped[Array, '...'],
        X_predict: Shaped[Array, '...'],
        sigma2_init: float,
        alpha: float,
        beta: float,
        sigma2_leaf_init: float,
        variable_weights: Shaped[Array, '...'],
        keep_vars: Shaped[Array, '...'],
        level: float,
    ) -> tuple[Array, ...]:
        m = bst.BARTModel()
        m.sample(
            X_train=X,
            y_train=y,
            X_test=X_test,
            num_gfr=0,
            num_burnin=NUM_BURNIN,
            num_mcmc=NUM_MCMC,
            general_params={
                'random_seed': key,
                'sigma2_init': sigma2_init,
                'variable_weights': variable_weights,
            },
            mean_forest_params={
                'alpha': alpha,
                'beta': beta,
                'sigma2_leaf_init': sigma2_leaf_init,
                'keep_vars': keep_vars,
            },
            bart_kwargs=bart_kwargs,
        )
        pred_mean = m.predict(X_predict, type='mean', terms='y_hat')
        pred_post = m.predict(X_predict, type='posterior', terms='y_hat')
        interval = m.compute_posterior_interval(X_predict, terms='y_hat', level=level)
        contrast = m.compute_contrast(X_predict, X_predict[::-1, :])
        ppd = m.sample_posterior_predictive(X_predict, num_draws_per_sample=1)
        return (
            m.y_hat_train,
            nnone(m.y_hat_test),
            nnone(m.global_var_samples),
            m.y_bar,
            m.y_std,
            pred_mean,
            pred_post,
            interval['lower'],
            interval['upper'],
            contrast,
            ppd,
            # trailing element: the stored leaves, used only to detect the leaf
            # storage precision (not compared); see the loop below
            m._bart._mcmc_state.forest.leaf_tree,
        )

    args_cloned = dict(args, key=random.clone(args['key']))

    *out1, leaf_tree = task(**args)
    *out2, _ = jit(task)(**args_cloned)

    # predictions come from the stored leaves; with reduced leaf precision jit vs
    # eager differ at the rounding floor
    rtol = condf(leaf_tree, 1e-5, 1e-3)
    for a, b in zip(out1, out2, strict=True):
        assert_close_matrices(a, b, rtol=rtol)


@pytest.mark.filterwarnings('ignore:column .* is a polars Enum:UserWarning')
class TestPreprocessing:
    """Tests for the dataframe auto-preprocessing pipeline.

    Each test is parametrized on ``flavor in _FLAVORS`` to exercise several
    dataframe libraries. Helpers at the top build identically-structured frames
    in each library from a shared "spec" so the test body stays library-agnostic.
    """

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _make_pandas_column(spec: dict) -> object:
        vals = spec['values']
        k = spec['kind']
        if k == 'numeric':
            return pd.array(vals, dtype='Float64')
        if k == 'bool':
            return pd.array(vals, dtype='boolean')
        if k == 'ordered_cat':
            return pd.Categorical(vals, categories=spec['categories'], ordered=True)
        if k == 'unordered_cat':
            return pd.Categorical(vals, categories=spec['categories'], ordered=False)
        if k == 'string':
            return pd.array(vals, dtype='string')
        if k == 'datetime':
            return pd.to_datetime(vals)
        msg = f'unknown kind {k!r}'  # pragma: no cover
        raise ValueError(msg)  # pragma: no cover

    @staticmethod
    def _make_polars_column(name: str, spec: dict) -> pl.Series:
        vals = spec['values']
        k = spec['kind']
        if k == 'numeric':
            return pl.Series(name, vals, dtype=pl.Float64)
        if k == 'bool':
            return pl.Series(name, vals, dtype=pl.Boolean)
        if k == 'ordered_cat':
            return pl.Series(name, vals, dtype=pl.Enum(spec['categories']))
        if k == 'unordered_cat':
            # a polars Categorical has no declared categories
            return pl.Series(name, vals, dtype=pl.Categorical)
        if k == 'string':
            return pl.Series(name, vals, dtype=pl.String)
        if k == 'datetime':
            return pl.Series(name, vals).str.strptime(pl.Datetime)
        msg = f'unknown or polars-incompatible kind {k!r}'  # pragma: no cover
        raise ValueError(msg)  # pragma: no cover

    @staticmethod
    def _make_pyarrow_column(spec: dict) -> pa.Array:
        vals = spec['values']
        k = spec['kind']
        if k == 'numeric':
            return pa.array(vals, pa.float64())
        if k == 'bool':
            return pa.array(vals, pa.bool_())
        if k in ('ordered_cat', 'unordered_cat'):
            # dictionary-encode against the declared categories, so unobserved
            # ones are kept in the dictionary like in a pandas Categorical
            cats = spec['categories']
            indices = pa.array(
                [None if v is None else cats.index(v) for v in vals], pa.int32()
            )
            return pa.DictionaryArray.from_arrays(
                indices, pa.array(cats), ordered=k == 'ordered_cat'
            )
        if k == 'string':
            return pa.array(vals, pa.string())
        if k == 'datetime':
            return pa.array(np.array(vals, 'datetime64[us]'))
        msg = f'unknown kind {k!r}'  # pragma: no cover
        raise ValueError(msg)  # pragma: no cover

    @classmethod
    def _make_df(
        cls, flavor: str, columns: dict[str, dict]
    ) -> pd.DataFrame | pl.DataFrame | pa.Table:
        """Build a DataFrame from a spec.

        Each entry of `columns` maps a column name to a dict with a 'kind' key
        plus a 'values' key (and 'categories' for the categorical kinds). Kinds:
        'numeric', 'bool', 'ordered_cat', 'unordered_cat', 'string', 'datetime'
        work in all flavors; polars ignores the categories of 'unordered_cat'.
        """
        if flavor == 'pandas':
            return pd.DataFrame(
                {n: cls._make_pandas_column(s) for n, s in columns.items()}
            )
        if flavor == 'polars':
            return pl.DataFrame(
                {n: cls._make_polars_column(n, s) for n, s in columns.items()}
            )
        if flavor == 'pyarrow':
            return pa.table(
                {n: cls._make_pyarrow_column(s) for n, s in columns.items()}
            )
        if flavor == 'pandas-arrow':
            return cls._make_df('pyarrow', columns).to_pandas(
                types_mapper=pd.ArrowDtype
            )
        msg = f'unknown flavor {flavor!r}'  # pragma: no cover
        raise ValueError(msg)  # pragma: no cover

    @classmethod
    def _make_nw_df(cls, flavor: str, columns: dict[str, dict]) -> nw.DataFrame[Any]:
        """Build a DataFrame from a spec with `_make_df` and wrap it with narwhals."""
        return nw.from_native(cls._make_df(flavor, columns), eager_only=True)

    @staticmethod
    def _sample(
        X_train: Shaped[Array, '...']
        | Shaped[np.ndarray, '...']
        | pd.DataFrame
        | pl.DataFrame
        | pa.Table,
        y: Shaped[Array, '...'] | Shaped[np.ndarray, '...'],
        key: Shaped[Array, '...'],
        *,
        X_test: Shaped[Array, '...']
        | Shaped[np.ndarray, '...']
        | pd.DataFrame
        | pl.DataFrame
        | pa.Table
        | None = None,
        general_params: Mapping[str, Any] | None = None,
        mean_forest_params: Mapping[str, Any] | None = None,
        bart_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ) -> bst.BARTModel:
        m = bst.BARTModel()
        m.sample(
            X_train=X_train,
            y_train=y,
            X_test=X_test,
            general_params=dict(general_params or {}, random_seed=key),
            mean_forest_params=mean_forest_params,
            bart_kwargs=bart_kwargs,
            **_SAMPLE_KW,
        )
        return m

    @staticmethod
    def _assert_same_fit(m1: bst.BARTModel, m2: bst.BARTModel) -> None:
        """Check two models fit at the same seed on equivalent data agree.

        On gpu, the fits may round differently, and their chains may diverge,
        so mark the test flaky on gpu.
        """
        rtol = condp(m1.y_hat_train, 0, 1e-3)
        assert_close_matrices(m1.y_hat_train, m2.y_hat_train, rtol=rtol)
        assert_close_matrices(nnone(m1.y_hat_test), nnone(m2.y_hat_test), rtol=rtol)

    def _make_mixed_df(
        self, flavor: str, data: _Data, keys: split
    ) -> pd.DataFrame | pl.DataFrame | pa.Table:
        """Make a frame with numeric columns 'x0', 'x1' and a 2-level categorical 'c'."""
        X_arr = np.asarray(data.X_train)
        rng = np.random.default_rng(int_seed(keys.pop()))
        cats = ['a', 'b']
        return self._make_df(
            flavor,
            {
                'x0': {'kind': 'numeric', 'values': X_arr[:, 0].tolist()},
                'x1': {'kind': 'numeric', 'values': X_arr[:, 1].tolist()},
                'c': {
                    'kind': 'unordered_cat',
                    'values': rng.choice(cats, size=X_arr.shape[0]).tolist(),
                    'categories': cats,
                },
            },
        )

    @pytest.mark.parametrize('flavor', _FLAVORS)
    @pytest.mark.parametrize(
        ('gp', 'mfp', 'bkw', 'blocked'),
        [
            ({}, {'drop_vars': ['c']}, {}, (2, 3)),
            ({}, {'keep_vars': np.array(['x1', 'c'])}, {}, (0,)),
            ({}, {'drop_vars': pd.Index(['x0', 'x1'])}, {}, (0, 1)),
            (
                {'variable_weights': np.array([1.0, 0.0, 1.0])},
                {'drop_vars': [0]},
                {},
                (0, 1),
            ),
            ({}, {'keep_vars': jnp.array([0])}, {'rm_const': False}, (1, 2, 3)),
        ],
    )
    def test_blocked_covariates(
        self,
        continuous_data: _Data,
        keys: split,
        *,
        flavor: str,
        gp: dict,
        mfp: dict,
        bkw: dict,
        blocked: tuple[int, ...],
    ) -> None:
        """`keep_vars`, `drop_vars` and zero weights block all the one-hot columns of a covariate."""
        df = self._make_mixed_df(flavor, continuous_data, keys)
        m = self._sample(
            df,
            continuous_data.y_train,
            keys.pop(),
            general_params=gp,
            mean_forest_params=mfp,
            bart_kwargs=bkw,
        )
        varcount = np.asarray(m._bart.varcount.sum(axis=0))
        is_blocked = np.isin(np.arange(varcount.size), blocked)
        assert_array_equal(varcount[is_blocked], np.zeros(len(blocked), varcount.dtype))
        assert np.all(varcount[~is_blocked] > 0)

    def test_keep_vars_unknown_name(self, continuous_data: _Data, keys: split) -> None:
        """A name not among the dataframe columns raises."""
        df = self._make_mixed_df('pandas', continuous_data, keys)
        with pytest.raises(ValueError, match=r"names not in X_train: \['z'\]"):
            self._sample(
                df,
                continuous_data.y_train,
                keys.pop(),
                mean_forest_params={'keep_vars': ['x0', 'z']},
            )

    # --------------------------------------------------- preprocessor unit tests

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_numeric_passthrough(self, flavor: str) -> None:
        """Pure-numeric columns are cast to float and forwarded unchanged."""
        df = self._make_nw_df(
            flavor,
            {
                'a': {'kind': 'numeric', 'values': [0.1, 0.2, 0.3]},
                'b': {'kind': 'numeric', 'values': [1.0, 2.0, 3.0]},
            },
        )
        pp = Preprocessor()
        w = pp.fit(df)
        X = pp.transform(df)
        assert_array_equal(
            X, np.array([[0.1, 1.0], [0.2, 2.0], [0.3, 3.0]], np.float32)
        )
        assert w is None
        assert pp.n_processed_columns == 2
        assert pp.original_var_indices == (0, 1)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_bool_passthrough(self, flavor: str) -> None:
        """Boolean columns become a single 0/1 column."""
        df = self._make_nw_df(
            flavor, {'b': {'kind': 'bool', 'values': [True, False, True, False]}}
        )
        pp = Preprocessor()
        pp.fit(df)
        X = pp.transform(df)
        assert_array_equal(X, np.array([[1.0], [0.0], [1.0], [0.0]], np.float32))

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_unordered_categorical_one_hot(self, flavor: str) -> None:
        """Unordered cat with k levels becomes a (n, k) binary matrix."""
        df = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'unordered_cat',
                    'values': ['a', 'b', 'a', 'c'],
                    'categories': ['a', 'b', 'c'],
                }
            },
        )
        pp = Preprocessor()
        pp.fit(df)
        X = pp.transform(df)
        # Each row has exactly one 1; mass conserved
        assert X.shape == (4, 3)
        assert_array_equal(X.sum(axis=1), np.ones(4, np.float32))
        # The row values 'a','b','a','c' map to columns in the categories' order
        cats = pp._specs[0].categories
        for i, v in enumerate(['a', 'b', 'a', 'c']):
            assert X[i, cats.index(v)] == 1.0

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_ordered_categorical_ordinal(self, flavor: str) -> None:
        """Ordered cat becomes a single integer-coded column honoring the declared order."""
        df = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'ordered_cat',
                    'values': ['low', 'hi', 'mid', 'low'],
                    'categories': ['low', 'mid', 'hi'],
                }
            },
        )
        pp = Preprocessor()
        pp.fit(df)
        X = pp.transform(df)
        assert_array_equal(X, np.array([[0.0], [2.0], [1.0], [0.0]], np.float32))

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_string_column_raises(self, flavor: str) -> None:
        """String/object columns are unsupported and raise at fit time."""
        df = self._make_nw_df(
            flavor,
            {
                'a': {'kind': 'numeric', 'values': [0.1, 0.2, 0.3, 0.4]},
                's': {'kind': 'string', 'values': ['y', 'x', 'y', 'z']},
            },
        )
        pp = Preprocessor()
        with pytest.raises(ValueError, match='unsupported dtype'):
            pp.fit(df)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_datetime_column_raises(self, flavor: str) -> None:
        """Datetime columns are unsupported and raise at fit time."""
        df = self._make_nw_df(
            flavor,
            {
                'a': {'kind': 'numeric', 'values': [0.1, 0.2]},
                'dt': {'kind': 'datetime', 'values': ['2024-01-01', '2024-01-02']},
            },
        )
        pp = Preprocessor()
        with pytest.raises(ValueError, match='unsupported dtype'):
            pp.fit(df)

    def test_polars_categorical_observed_categories(self) -> None:
        """A polars `Categorical` is one-hot encoded over its sorted observed values."""
        pp = Preprocessor()
        df = self._make_nw_df(
            'polars', {'c': {'kind': 'unordered_cat', 'values': ['c', 'a', 'c']}}
        )
        pp.fit(df)
        assert pp._specs[0].categories == ('a', 'c')
        assert_array_equal(pp.transform(df), np.eye(2, dtype=np.float32)[[1, 0, 1]])
        pp_other = Preprocessor()
        pp_other.fit(
            self._make_nw_df(
                'polars', {'c': {'kind': 'unordered_cat', 'values': ['a', 'c', 'c']}}
            )
        )
        assert pp_other._specs == pp._specs

    def test_polars_categorical_unobserved_raises(self) -> None:
        """A level not observed in a polars `Categorical` at fit raises at transform."""
        pp = Preprocessor()
        pp.fit(
            self._make_nw_df(
                'polars', {'c': {'kind': 'unordered_cat', 'values': ['a', 'b']}}
            )
        )
        df = self._make_nw_df(
            'pandas',
            {
                'c': {
                    'kind': 'unordered_cat',
                    'values': ['c'],
                    'categories': ['a', 'b', 'c'],
                }
            },
        )
        with pytest.raises(ValueError, match='not in the fitted category list'):
            pp.transform(df)

    def test_polars_enum_warns(self) -> None:
        """Fitting a polars `Enum` warns that it is encoded as ordinal."""
        df = self._make_nw_df(
            'polars',
            {'c': {'kind': 'ordered_cat', 'values': ['a'], 'categories': ['a', 'b']}},
        )
        with pytest.warns(UserWarning, match='bartz <= 0.14') as record:
            Preprocessor().fit(df)
        # WORKAROUND(polars<2): drop this check
        old_polars = int(pl.__version__.split('.')[0]) < 2
        assert ('to_pandas()' in str(record[0].message)) == old_polars

    # polars Enum categories are strings
    @pytest.mark.parametrize('flavor', ['pandas', 'pandas-arrow', 'pyarrow'])
    @pytest.mark.parametrize('ordered', [False, True])
    def test_integer_categories(self, flavor: str, ordered: bool) -> None:
        """Non-string categories keep their type and declared order, unobserved ones included."""
        df = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'ordered_cat' if ordered else 'unordered_cat',
                    'values': [1, 3, 2, 1],
                    'categories': [3, 2, 1, 7],
                }
            },
        )
        pp = Preprocessor()
        pp.fit(df)
        X = pp.transform(df)
        codes = [2, 0, 1, 2]
        if ordered:
            expected = np.array(codes, np.float32)[:, None]
        else:
            expected = np.eye(4, dtype=np.float32)[codes]
        assert_array_equal(X, expected)

    def test_lazy_frame_raises(self) -> None:
        """Lazy frames are rejected with a hint to collect them."""
        lf = pl.DataFrame({'a': [1.0, 2.0]}).lazy()
        with pytest.raises(TypeError, match='collect'):
            to_narwhals(lf)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    @pytest.mark.parametrize('kind', ['ordered_cat', 'unordered_cat'])
    def test_null_in_categorical_raises(self, flavor: str, kind: str) -> None:
        """Null values in a categorical column raise at transform time."""
        df = self._make_nw_df(
            flavor,
            {'c': {'kind': kind, 'values': ['a', None, 'b'], 'categories': ['a', 'b']}},
        )
        pp = Preprocessor()
        pp.fit(df)
        with pytest.raises(ValueError, match='null values'):
            pp.transform(df)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_transform_with_other_declared_categories(self, flavor: str) -> None:
        """Transform encodes by the fitted categories, whatever the new column declares."""

        def spec(values: list[str], categories: list[str]) -> dict:
            return {
                'c': {'kind': 'ordered_cat', 'values': values, 'categories': categories}
            }

        pp = Preprocessor()
        pp.fit(self._make_nw_df(flavor, spec(['a', 'b'], ['a', 'b', 'c'])))
        X = pp.transform(self._make_nw_df(flavor, spec(['c', 'a', 'c'], ['c', 'a'])))
        assert_array_equal(X, np.array([[2.0], [0.0], [2.0]], np.float32))

    @pytest.mark.parametrize('flavor', ['pandas-arrow', 'pyarrow'])
    def test_pyarrow_chunked_dictionaries(self, flavor: str) -> None:
        """A pyarrow column whose chunks have different dictionaries uses their union."""
        values = ['x', 'y', 'x', 'z', 'x']
        col = pa.chunked_array(
            [
                pa.array(values[:3]).dictionary_encode(),
                pa.array(values[3:]).dictionary_encode(),
            ]
        )
        table = pa.table({'c': col})
        if flavor == 'pandas-arrow':
            table = table.to_pandas(types_mapper=pd.ArrowDtype)
        df = nw.from_native(table, eager_only=True)
        pp = Preprocessor()
        pp.fit(df)
        X = pp.transform(df)
        cats = pp._specs[0].categories
        assert sorted(cats) == ['x', 'y', 'z']
        assert_array_equal(
            X, np.eye(3, dtype=np.float32)[[cats.index(v) for v in values]]
        )

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_variable_weights_split_across_one_hot(self, flavor: str) -> None:
        """`variable_weights[i]` is divided evenly across an expanded column's k outputs."""
        df = self._make_nw_df(
            flavor,
            {
                'a': {'kind': 'numeric', 'values': [0.1, 0.2, 0.3, 0.4]},
                'c': {
                    'kind': 'unordered_cat',
                    'values': ['a', 'b', 'a', 'c'],
                    'categories': ['a', 'b', 'c', 'd'],
                },
            },
        )
        pp = Preprocessor()
        weights_in = np.array([2.0, 6.0])
        w_out = pp.fit(df, variable_weights=weights_in)
        # numeric stays at 2.0; the cat splits its budget evenly across its
        # k one-hot columns (4 declared categories, 3 observed ones in polars)
        k_cat = pp.n_processed_columns - 1
        expected = np.concatenate([[2.0], np.full(k_cat, 6.0 / k_cat)]).astype(
            np.float32
        )
        assert_close_matrices(w_out, expected)
        # Per-original-variable total preserved
        per_orig_sum = np.zeros(2)
        for j, w in zip(pp.original_var_indices, w_out, strict=True):
            per_orig_sum[j] += w
        assert_close_matrices(per_orig_sum, weights_in)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_variable_weights_shape_mismatch_raises(self, flavor: str) -> None:
        """A mis-shaped `variable_weights` is caught up front."""
        df = self._make_nw_df(flavor, {'a': {'kind': 'numeric', 'values': [0.1, 0.2]}})
        pp = Preprocessor()
        with pytest.raises(ValueError, match='variable_weights must have shape'):
            pp.fit(df, variable_weights=np.array([1.0, 2.0]))

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_unseen_category_at_transform_raises(self, flavor: str) -> None:
        """A category absent from the fit-time data raises at transform time."""
        df_train = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'ordered_cat',
                    'values': ['a', 'b', 'a'],
                    'categories': ['a', 'b'],
                }
            },
        )
        df_test = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'ordered_cat',
                    'values': ['a', 'b', 'a'],
                    'categories': ['a', 'b'],
                }
            },
        )
        pp = Preprocessor()
        pp.fit(df_train)
        # Sanity: equivalent test frame transforms fine
        pp.transform(df_test)
        # Now introduce an unseen value
        df_bad = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'ordered_cat',
                    'values': ['a', 'z'],
                    'categories': ['a', 'z'],
                }
            },
        )
        with pytest.raises(ValueError, match='not in the fitted category list'):
            pp.transform(df_bad)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_disjoint_train_predict_categories_raises(self, flavor: str) -> None:
        """Completely disjoint training / prediction category sets raise at predict."""
        df_train = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'ordered_cat',
                    'values': ['a', 'b', 'a', 'b'],
                    'categories': ['a', 'b'],
                }
            },
        )
        df_predict = self._make_nw_df(
            flavor,
            {
                'c': {
                    'kind': 'ordered_cat',
                    'values': ['x', 'y', 'z', 'x'],
                    'categories': ['x', 'y', 'z'],
                }
            },
        )
        pp = Preprocessor()
        pp.fit(df_train)
        with pytest.raises(ValueError, match='not in the fitted category list'):
            pp.transform(df_predict)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_n_columns_mismatch_at_transform_raises(self, flavor: str) -> None:
        """Transforming a frame with a different column count is rejected."""
        df_train = self._make_nw_df(
            flavor,
            {
                'a': {'kind': 'numeric', 'values': [0.1, 0.2]},
                'b': {'kind': 'numeric', 'values': [1.0, 2.0]},
            },
        )
        df_test = self._make_nw_df(
            flavor, {'a': {'kind': 'numeric', 'values': [0.1, 0.2]}}
        )
        pp = Preprocessor()
        pp.fit(df_train)
        with pytest.raises(ValueError, match='preprocessor was fitted on 2 columns'):
            pp.transform(df_test)

    @pytest.mark.parametrize(
        ('fit_flavor', 'transform_flavor'), tuple(permutations(_FLAVORS, 2))
    )
    def test_transform_other_library(
        self, fit_flavor: str, transform_flavor: str
    ) -> None:
        """Transform gives the same result whatever the library of the new dataframe."""

        def make(flavor: str, x: list, b: list, c: list, o: list) -> nw.DataFrame[Any]:
            columns = {
                'x': {'kind': 'numeric', 'values': x},
                'b': {'kind': 'bool', 'values': b},
                'c': {
                    'kind': 'unordered_cat',
                    'values': c,
                    'categories': ['a', 'b', 'c'],
                },
                'o': {
                    'kind': 'ordered_cat',
                    'values': o,
                    'categories': ['lo', 'mid', 'hi'],
                },
            }
            return self._make_nw_df(flavor, columns)

        pp = Preprocessor()
        pp.fit(
            make(
                fit_flavor,
                [0.1, 0.2, 0.3],
                [True, False, True],
                ['a', 'b', 'c'],
                ['lo', 'hi', 'mid'],
            )
        )
        test_values = ([0.5, 0.4], [False, True], ['c', 'a'], ['mid', 'lo'])
        X_same = pp.transform(make(fit_flavor, *test_values))
        X_other = pp.transform(make(transform_flavor, *test_values))
        assert_array_equal(X_other, X_same)

    # ----------------------------------------------------- end-to-end integration

    @pytest.mark.flaky(max_runs=5, rerun_filter=rerun_on_gpu)
    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_end_to_end_numeric_matches_array(
        self, continuous_data: _Data, flavor: str, keys: split
    ) -> None:
        """A numeric DataFrame produces the same posteriors as the equivalent array."""
        data = continuous_data
        X_arr = np.asarray(data.X_train)
        Xte_arr = np.asarray(data.X_test)
        names = [f'x{i}' for i in range(X_arr.shape[1])]
        df_train = self._make_df(
            flavor,
            {
                n: {'kind': 'numeric', 'values': X_arr[:, j].tolist()}
                for j, n in enumerate(names)
            },
        )
        df_test = self._make_df(
            flavor,
            {
                n: {'kind': 'numeric', 'values': Xte_arr[:, j].tolist()}
                for j, n in enumerate(names)
            },
        )
        key = keys.pop()
        m_arr = self._sample(X_arr, data.y_train, X_test=Xte_arr, key=key)
        m_df = self._sample(df_train, data.y_train, X_test=df_test, key=key)

        # the DataFrame branch must feed the mcmc the same binned predictors
        state_arr = m_arr._bart._mcmc_state
        state_df = m_df._bart._mcmc_state
        assert_array_equal(state_arr.X, state_df.X)
        assert state_arr.forest.sparsity.log_s is None
        assert state_df.forest.sparsity.log_s is None

        self._assert_same_fit(m_arr, m_df)

    @pytest.mark.flaky(max_runs=5, rerun_filter=rerun_on_gpu)
    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_end_to_end_one_hot_matches_manual(
        self, continuous_data: _Data, flavor: str, keys: split
    ) -> None:
        """A DataFrame with an unordered cat matches a manually-one-hot-encoded array."""
        data = continuous_data
        X_arr = np.asarray(data.X_train)
        Xte_arr = np.asarray(data.X_test)
        rng = np.random.default_rng(int_seed(keys.pop()))
        cat_train = rng.choice(['a', 'b', 'c'], size=X_arr.shape[0])
        cat_test = rng.choice(['a', 'b', 'c'], size=Xte_arr.shape[0])
        # Manual one-hot via numpy (categories order ['a','b','c'])
        cats = ['a', 'b', 'c']
        one_hot_train = np.eye(3)[[cats.index(v) for v in cat_train]]
        one_hot_test = np.eye(3)[[cats.index(v) for v in cat_test]]
        X_manual = np.concatenate([X_arr, one_hot_train], axis=1)
        Xte_manual = np.concatenate([Xte_arr, one_hot_test], axis=1)
        # DataFrame with the cat column
        names = [f'x{i}' for i in range(X_arr.shape[1])]
        df_train = self._make_df(
            flavor,
            {
                **{
                    n: {'kind': 'numeric', 'values': X_arr[:, j].tolist()}
                    for j, n in enumerate(names)
                },
                'c': {
                    'kind': 'unordered_cat',
                    'values': cat_train.tolist(),
                    'categories': cats,
                },
            },
        )
        df_test = self._make_df(
            flavor,
            {
                **{
                    n: {'kind': 'numeric', 'values': Xte_arr[:, j].tolist()}
                    for j, n in enumerate(names)
                },
                'c': {
                    'kind': 'unordered_cat',
                    'values': cat_test.tolist(),
                    'categories': cats,
                },
            },
        )
        # Use matching, exactly-representable weights on both sides so the test
        # isolates the *encoding*: the DataFrame's cat budget (k) splits evenly
        # to 1.0 per one-hot column, matching the manual array's per-column 1.0.
        p_num = X_arr.shape[1]
        k = len(cats)
        w_manual = np.ones(p_num + k)
        w_df = np.array([1.0] * p_num + [float(k)])
        key = keys.pop()
        m_manual = self._sample(
            X_manual,
            data.y_train,
            X_test=Xte_manual,
            key=key,
            general_params={'variable_weights': w_manual},
        )
        m_df = self._sample(
            df_train,
            data.y_train,
            X_test=df_test,
            key=key,
            general_params={'variable_weights': w_df},
        )

        # the one-hot encoding and the weight split must reach the mcmc
        # bit-for-bit equal to the manual versions
        state_manual = m_manual._bart._mcmc_state
        state_df = m_df._bart._mcmc_state
        assert_array_equal(state_manual.X, state_df.X)
        assert_array_equal(
            nnone(state_manual.forest.sparsity.log_s),
            nnone(state_df.forest.sparsity.log_s),
        )

        self._assert_same_fit(m_manual, m_df)

    @pytest.mark.flaky(max_runs=5, rerun_filter=rerun_on_gpu)
    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_end_to_end_default_weights_split_like_stochtree(
        self, continuous_data: _Data, flavor: str, keys: split
    ) -> None:
        """Default weights follow stochtree's split, not uniform-over-columns.

        The categorical's budget is split evenly across its one-hot columns
        (stochtree semantics), not shared uniformly with the numeric columns.
        Sizes are chosen so every weight is exactly representable in float32
        (3 numeric cols -> 1/4 each; a 2-level cat -> 1/4/2 = 1/8 each), letting
        us compare the default weights reaching the mcmc bit-for-bit against a
        manual one-hot array fed the equivalent expanded weights. If the default
        reverted to uniform-over-expanded-columns (1/5 each) this would fail.
        """
        data = continuous_data
        X_arr = np.asarray(data.X_train)[:, :3]
        Xte_arr = np.asarray(data.X_test)[:, :3]
        rng = np.random.default_rng(int_seed(keys.pop()))
        cats = ['a', 'b']
        cat_train = rng.choice(cats, size=X_arr.shape[0])
        cat_test = rng.choice(cats, size=Xte_arr.shape[0])
        one_hot_train = np.eye(2)[[cats.index(v) for v in cat_train]]
        one_hot_test = np.eye(2)[[cats.index(v) for v in cat_test]]
        X_manual = np.concatenate([X_arr, one_hot_train], axis=1)
        Xte_manual = np.concatenate([Xte_arr, one_hot_test], axis=1)
        names = [f'x{i}' for i in range(X_arr.shape[1])]

        def _spec(
            arr: Shaped[np.ndarray, '...'], cat: Shaped[np.ndarray, '...']
        ) -> dict:
            return {
                **{
                    n: {'kind': 'numeric', 'values': arr[:, j].tolist()}
                    for j, n in enumerate(names)
                },
                'c': {
                    'kind': 'unordered_cat',
                    'values': cat.tolist(),
                    'categories': cats,
                },
            }

        df_train = self._make_df(flavor, _spec(X_arr, cat_train))
        df_test = self._make_df(flavor, _spec(Xte_arr, cat_test))
        # stochtree's default split: each original variable keeps budget 1/4.
        w_split = np.array([0.25, 0.25, 0.25, 0.125, 0.125])
        key = keys.pop()
        m_df = self._sample(df_train, data.y_train, X_test=df_test, key=key)
        m_manual = self._sample(
            X_manual,
            data.y_train,
            X_test=Xte_manual,
            key=key,
            general_params={'variable_weights': w_split},
        )

        # the default weights and the one-hot encoding must reach the mcmc
        # bit-for-bit equal to the manual expanded versions
        state_manual = m_manual._bart._mcmc_state
        state_df = m_df._bart._mcmc_state
        assert_array_equal(state_manual.X, state_df.X)
        assert_array_equal(
            nnone(state_manual.forest.sparsity.log_s),
            nnone(state_df.forest.sparsity.log_s),
        )

        self._assert_same_fit(m_manual, m_df)

    def test_predict_other_library(self, continuous_data: _Data, keys: split) -> None:
        """A model fit on a pandas dataframe predicts on dataframes of other libraries."""
        data = continuous_data
        X_arr = np.asarray(data.X_train)
        Xte_arr = np.asarray(data.X_test)
        names = [f'x{i}' for i in range(X_arr.shape[1])]
        rng = np.random.default_rng(int_seed(keys.pop()))
        cats = ['a', 'b', 'c']

        def spec(arr: Shaped[np.ndarray, 'n p']) -> dict:
            return {
                **{
                    n: {'kind': 'numeric', 'values': arr[:, j].tolist()}
                    for j, n in enumerate(names)
                },
                'o': {
                    'kind': 'ordered_cat',
                    'values': rng.choice(cats, size=len(arr)).tolist(),
                    'categories': cats,
                },
                'u': {
                    'kind': 'unordered_cat',
                    'values': rng.choice(cats, size=len(arr)).tolist(),
                    'categories': cats,
                },
            }

        m = self._sample(
            self._make_df('pandas', spec(X_arr)), data.y_train, key=keys.pop()
        )
        test_spec = spec(Xte_arr)
        expected = m.predict(self._make_df('pandas', test_spec), terms='y_hat')
        for flavor in ('pandas-arrow', 'polars', 'pyarrow'):
            pred = m.predict(self._make_df(flavor, test_spec), terms='y_hat')
            assert_array_equal(pred, expected)

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_predict_with_array_after_dataframe_fit_raises(
        self, continuous_data: _Data, flavor: str, keys: split
    ) -> None:
        """Predicting on a raw array after a DataFrame fit raises a clear error."""
        data = continuous_data
        X_arr = np.asarray(data.X_train)
        names = [f'x{i}' for i in range(X_arr.shape[1])]
        df_train = self._make_df(
            flavor,
            {
                n: {'kind': 'numeric', 'values': X_arr[:, j].tolist()}
                for j, n in enumerate(names)
            },
        )
        m = self._sample(df_train, data.y_train, key=keys.pop())
        with pytest.raises(TypeError, match='must also be a DataFrame'):
            m.predict(np.asarray(data.X_test), terms='y_hat')

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_end_to_end_unseen_category_in_predict_raises(
        self, continuous_data: _Data, flavor: str, keys: split
    ) -> None:
        """`predict()` with a brand-new category value raises a clear error."""
        data = continuous_data
        X_arr = np.asarray(data.X_train)
        names = [f'x{i}' for i in range(X_arr.shape[1])]
        cat_train = ['a', 'b'] * (X_arr.shape[0] // 2)
        df_train = self._make_df(
            flavor,
            {
                **{
                    n: {'kind': 'numeric', 'values': X_arr[:, j].tolist()}
                    for j, n in enumerate(names)
                },
                'c': {
                    'kind': 'ordered_cat',
                    'values': cat_train,
                    'categories': ['a', 'b'],
                },
            },
        )
        m = self._sample(df_train, data.y_train, key=keys.pop())
        # X to predict at: completely disjoint category set
        df_predict = self._make_df(
            flavor,
            {
                **{n: {'kind': 'numeric', 'values': [0.0, 0.0]} for n in names},
                'c': {
                    'kind': 'ordered_cat',
                    'values': ['x', 'y'],
                    'categories': ['x', 'y'],
                },
            },
        )
        with pytest.raises(ValueError, match='not in the fitted category list'):
            m.predict(df_predict, terms='y_hat')

    @pytest.mark.parametrize('flavor', _FLAVORS)
    def test_end_to_end_unsupported_column_raises(
        self, flavor: str, keys: split
    ) -> None:
        """An unsupported column dtype makes the model refuse to fit."""
        df = self._make_df(
            flavor, {'dt': {'kind': 'datetime', 'values': ['2024-01-01'] * 10}}
        )
        y = np.zeros(10, dtype=np.float32)
        m = bst.BARTModel()
        with pytest.raises(ValueError, match='unsupported dtype'):
            m.sample(
                X_train=df,
                y_train=y,
                general_params={'random_seed': keys.pop()},
                **_SAMPLE_KW,
            )


class _BCFData(NamedTuple):
    X_train: Shaped[np.ndarray, 'n p']
    Z_train: Shaped[np.ndarray, ' n']
    y_train: Shaped[np.ndarray, ' n']
    pihat_train: Shaped[np.ndarray, ' n']
    X_test: Shaped[np.ndarray, 'm p']
    Z_test: Shaped[np.ndarray, ' m']
    pihat_test: Shaped[np.ndarray, ' m']


def _make_bcf(
    keys: split, *, binary: bool = False, n: int = N_TRAIN, n_test: int = N_TEST
) -> _BCFData:
    """Generate BCF data as float64 numpy arrays, which both packages accept."""
    data = gen_bcf_data(keys.pop(), n=n + n_test, noise_scale=1.0)
    y = np.asarray(data.y, np.float64)
    if binary:
        y = (y > np.median(y)).astype(np.int64)
    x, z, pihat = (np.asarray(a, np.float64) for a in (data.x, data.z, data.pihat))
    return _BCFData(
        X_train=x[:n, :],
        Z_train=z[:n],
        y_train=y[:n],
        pihat_train=pihat[:n],
        X_test=x[n:, :],
        Z_test=z[n:],
        pihat_test=pihat[n:],
    )


@pytest.fixture
def bcf_data(keys: split) -> _BCFData:
    """Continuous BCF train/test data with the module's common shapes."""
    return _make_bcf(keys)


def _sample_bcf(
    data: _BCFData,
    key: Key[Array, ''],
    *,
    general_params: Mapping[str, Any] = MappingProxyType({}),
    test: bool = True,
    **kwargs: Any,
) -> bst.BCFModel:
    """Sample a `BCFModel` with the module's common settings."""
    m = bst.BCFModel()
    test_kw: dict = (
        dict(X_test=data.X_test, Z_test=data.Z_test, propensity_test=data.pihat_test)
        if test
        else {}
    )
    m.sample(
        data.X_train,
        data.Z_train,
        data.y_train,
        data.pihat_train,
        **test_kw,
        general_params=dict(general_params, random_seed=key),
        **dict(_SAMPLE_KW, **kwargs),
    )
    return m


def test_bcf_smoke(bcf_data: _BCFData, keys: split, subtests: Subtests) -> None:
    """Sample a continuous BCF model and check the cached outputs."""
    data = bcf_data
    m = _sample_bcf(data, keys.pop())
    n, p = data.X_train.shape
    shape = (n, NUM_MCMC)
    test_shape = (N_TEST, NUM_MCMC)

    with subtests.test('attributes'):
        assert m.is_sampled()
        assert (m.n_train, m.n_test, m.p_x, m.num_samples) == (n, N_TEST, p, NUM_MCMC)
        assert m.has_test
        assert m.binary_treatment
        assert not m.adaptive_coding
        assert m.propensity_covariate == 'prognostic'

    with subtests.test('samples'):
        assert nnone(m.global_var_samples).shape == (NUM_MCMC,)
        assert nnone(m.leaf_scale_mu_samples).shape == (NUM_MCMC,)
        assert m.leaf_scale_tau_samples is None
        assert nnone(m.tau_0_samples).shape == (1, NUM_MCMC)
        assert m.b0_samples is None
        assert m.b1_samples is None

    with subtests.test('train'):
        assert m.mu_hat_train.shape == m.tau_hat_train.shape == shape
        expected = m.mu_hat_train + data.Z_train[:, None] * m.tau_hat_train
        assert_close_matrices(m.y_hat_train, expected, rtol=1e-6)

    with subtests.test('test'):
        pred = m.predict(data.X_test, data.Z_test, data.pihat_test)
        assert nnone(m.mu_hat_test).shape == test_shape
        assert_close_matrices(pred['mu_hat'], nnone(m.mu_hat_test), rtol=1e-6)
        assert_close_matrices(pred['tau_hat'], nnone(m.tau_hat_test), rtol=1e-6)
        assert_close_matrices(pred['y_hat'], nnone(m.y_hat_test), rtol=1e-6)


def test_bcf_predict(bcf_data: _BCFData, keys: split, subtests: Subtests) -> None:
    """Check `predict`'s terms, types and scales, and the methods built on it."""
    data = bcf_data
    m = _sample_bcf(data, keys.pop(), test=False)
    X, Z, pihat = data.X_test, data.Z_test, data.pihat_test

    with subtests.test('terms'):
        full = m.predict(X, Z, pihat)
        assert list(full) == [
            'y_hat',
            'mu_hat',
            'tau_hat',
            'prognostic_function',
            'cate',
        ]
        assert_array_equal(full['prognostic_function'], full['mu_hat'])
        assert_array_equal(full['cate'], full['tau_hat'])
        assert_array_equal(m.predict(X, Z, pihat, terms='cate'), full['cate'])
        two = m.predict(X, Z, pihat, terms=['mu', 'y_hat'])
        assert list(two) == ['y_hat', 'mu_hat']

    with subtests.test('type'):
        mean = m.predict(X, Z, pihat, type='mean', terms='tau')
        assert_close_matrices(mean, full['tau_hat'].mean(axis=1), rtol=1e-6)

    with subtests.test('linear in Z'):
        ones, zeros = np.ones_like(Z), np.zeros_like(Z)
        y1 = m.predict(X, ones, pihat, terms='y_hat')
        y0 = m.predict(X, zeros, pihat, terms='y_hat')
        assert_close_matrices(y1 - y0, full['tau_hat'], rtol=1e-5)
        assert_close_matrices(y0, full['mu_hat'], rtol=1e-6)
        contrast = m.compute_contrast(X, X, zeros, ones, pihat, pihat, type='mean')
        assert_close_matrices(contrast, full['tau_hat'].mean(axis=1), rtol=1e-5)

    with subtests.test('errors'), jaxtyping_disabled():
        with pytest.raises(ValueError, match="scale must be 'linear'"):
            m.predict(X, Z, pihat, scale='probability')
        with pytest.raises(ValueError, match="'linear' or 'probability'"):
            m.predict(X, Z, pihat, scale='class')  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match='unknown term'):
            m.predict(X, Z, pihat, terms='rfx')  # ty: ignore[no-matching-overload]
        with pytest.raises(ValueError, match='propensity must be provided'):
            m.predict(X, Z)
        with pytest.raises(ValueError, match='propensity_1 must be provided'):
            m.compute_contrast(X, X, Z, Z, pihat)
        with pytest.raises(ValueError, match='X and Z length mismatch'):
            m.predict(X, Z[1:], pihat)


def test_bcf_interval_and_predictive(
    bcf_data: _BCFData, keys: split, subtests: Subtests
) -> None:
    """Check the posterior intervals and the posterior predictive draws."""
    data = bcf_data
    m = _sample_bcf(data, keys.pop(), test=False)
    X, Z, pihat = data.X_test, data.Z_test, data.pihat_test
    full = m.predict(X, Z, pihat)

    with subtests.test('interval'):
        interval = m.compute_posterior_interval(X, Z, pihat, terms='cate', level=0.9)
        cate = np.asarray(full['cate'])
        assert_close_matrices(
            interval['lower'], np.quantile(cate, 0.05, axis=1), rtol=1e-6
        )
        assert_close_matrices(
            interval['upper'], np.quantile(cate, 0.95, axis=1), rtol=1e-6
        )
        assert m.compute_posterior_interval(X, Z, pihat).keys() == full.keys()
        with pytest.raises(EQX_RUNTIME_ERRORS, match='level'):
            m.compute_posterior_interval(X, Z, pihat, level=0.0)

    with subtests.test('posterior predictive'):
        draws = np.asarray(m.sample_posterior_predictive(X, Z, pihat))
        num_draws = -(-1000 // m.num_samples)
        assert draws.shape == (N_TEST, m.num_samples, num_draws)
        sigma = np.sqrt(nnone(m.global_var_samples))
        z = (draws - np.asarray(full['y_hat'])[:, :, None]) / sigma[:, None]
        assert_allclose(z.mean(), 0, atol=0.05)
        assert_allclose(z.std(), 1, rtol=0.05)

        # each call gives new draws
        draws1 = m.sample_posterior_predictive(X, Z, pihat, num_draws_per_sample=1)
        assert draws1.shape == (N_TEST, m.num_samples)
        assert_different_matrices(draws1, draws[:, :, 0], rtol=0.1, atol=0)


def test_bcf_extract_parameter(bcf_data: _BCFData, keys: split) -> None:
    """`extract_parameter` returns the sample attributes by stochtree's names."""
    m = _sample_bcf(
        bcf_data, keys.pop(), general_params={'adaptive_coding': True}, test=False
    )
    aliases = {
        'global_var_samples': ('sigma2', 'global_error_scale', 'sigma2_global'),
        'leaf_scale_mu_samples': ('sigma2_leaf_mu', 'leaf_scale_mu', 'mu_leaf_scale'),
        'tau_0_samples': ('tau_0', 'treatment_intercept', 'tau_intercept'),
        'y_hat_train': ('y_hat_train',),
        'tau_hat_train': ('tau_hat_train', 'cate_train'),
        'mu_hat_train': ('mu_hat_train', 'prognostic_function_train'),
    }
    for attr, terms in aliases.items():
        for term in terms:
            value = m.extract_parameter(term)  # ty: ignore[invalid-argument-type]
            assert value is getattr(m, attr), term
    coding = m.extract_parameter('adaptive_coding')
    assert_array_equal(coding, jnp.stack([nnone(m.b0_samples), nnone(m.b1_samples)]))
    for term, what in (
        ('sigma2_leaf_tau', 'treatment effect forest leaf variance'),
        ('y_hat_test', 'test set mean function'),
        ('cate_test', 'test set treatment effect'),
        ('mu_hat_test', 'test set prognostic'),
    ):
        with pytest.raises(ValueError, match=f'does not have {what}'):
            m.extract_parameter(term)
    with jaxtyping_disabled(), pytest.raises(ValueError, match='not a valid BCF'):
        m.extract_parameter('sigma2_leaf')  # ty: ignore[invalid-argument-type]


def test_bcf_binary(keys: split) -> None:
    """Sample a probit BCF model and check the probability-scale outputs."""
    data = _make_bcf(keys, binary=True)
    m = _sample_bcf(
        data,
        keys.pop(),
        general_params={'outcome_model': bst.OutcomeModel('binary', 'probit')},
    )
    X, Z, pihat = data.X_test, data.Z_test, data.pihat_test
    assert m.probit_outcome_model
    assert not m.sample_sigma2_global
    assert m.global_var_samples is None

    prob = np.asarray(m.predict(X, Z, pihat, terms='y_hat', scale='probability'))
    assert_array_less(0, prob)
    assert_array_less(prob, 1)
    assert_close_matrices(prob, ndtr(nnone(m.y_hat_test)), rtol=1e-6)

    ones, zeros = np.ones_like(Z), np.zeros_like(Z)
    contrast = m.compute_contrast(X, X, zeros, ones, pihat, pihat, scale='probability')
    p1 = m.predict(X, ones, pihat, terms='y_hat', scale='probability')
    p0 = m.predict(X, zeros, pihat, terms='y_hat', scale='probability')
    assert_close_matrices(contrast, p1 - p0, rtol=1e-6)

    draws = np.asarray(m.sample_posterior_predictive(X, Z, pihat))
    assert np.isin(draws, (0, 1)).all()
    freq = draws.mean(axis=(1, 2)).astype(np.float32)
    assert_close_matrices(freq, prob.mean(axis=1), atol=0.08, ord=np.inf)


@pytest.mark.parametrize('outcome', ['continuous', 'binary'])
def test_bcf_priors(
    outcome: Literal['continuous', 'binary'], keys: split, subtests: Subtests
) -> None:
    """The priors of `bcf` follow stochtree's settings and defaults."""
    is_probit = outcome == 'binary'
    data = _make_bcf(keys, binary=is_probit)
    gp: dict = {'outcome_model': bst.OutcomeModel(outcome)}
    pfp = {'num_trees': 30, 'sigma2_leaf_shape': 5.0, 'sigma2_leaf_scale': 0.3}
    tfp = {'num_trees': 10, 'sigma2_leaf_init': 0.7, 'tau_0_prior_var': 2.0}
    m = _sample_bcf(
        data,
        keys.pop(),
        general_params=gp,
        prognostic_forest_params=pfp,
        treatment_effect_forest_params=tfp,
        test=False,
    )
    state = m._bcf._mcmc_state
    assert state is not None

    with subtests.test('explicit'):
        # stochtree's IG(shape / 2, scale / 2) is Wishart(nu=shape, rate=scale)
        # on the leaf precision; the sum of trees has `num_trees` times the
        # variance of a leaf
        prior = state.forest.sum_trees_prior_cov_inv
        assert_allclose(nnone(prior.nu), 5.0, rtol=1e-6)
        assert_allclose(nnone(prior.rate), 30 * 0.3, rtol=1e-6)
        # the leaf variance of the tau forest is fixed by default
        prior = state.forest_tau.sum_trees_prior_cov_inv
        assert prior.nu is None
        assert_allclose(prior.value, 1 / (10 * 0.7), rtol=1e-6)
        assert_allclose(state.tau_0_prior_cov_inv, 1 / 2.0, rtol=1e-6)

    with subtests.test('defaults'):
        m = _sample_bcf(data, keys.pop(), general_params=gp, test=False)
        state = m._bcf._mcmc_state
        assert state is not None
        # the variance of stochtree's residual, which is y - mean(y) for probit
        var_resid = np.var(data.y_train) if is_probit else 1.0
        prior = state.forest.sum_trees_prior_cov_inv
        assert_allclose(nnone(prior.nu), 3.0, rtol=1e-6)
        assert_allclose(nnone(prior.rate), 1.0, rtol=1e-6)
        if is_probit:
            # stochtree's prior sd of the treatment effect
            q = stats.norm.ppf((0.6827 + 1) / 2)
            tau_var = np.square(0.9 / (q * stats.norm.pdf(0)))
        else:
            tau_var = 0.5
        prior = state.forest_tau.sum_trees_prior_cov_inv
        assert_allclose(prior.value, 1 / tau_var, rtol=1e-5)
        assert_allclose(state.tau_0_prior_cov_inv, 1 / var_resid, rtol=1e-6)

    with subtests.test('initial values'):
        prior_kw, sigma2_init = resolve_bcf_priors(
            build_dataclass(bst.BCFGeneralParams, gp, ''),
            bst.PrognosticForestParams(),
            bst.TreatmentEffectForestParams(),
            jnp.asarray(data.y_train),
            adaptive_coding=False,
        )
        # stochtree starts the prognostic leaf variance at 2 var / num_trees
        mu_init = 1 / 250 if is_probit else 2 / 250
        assert_allclose(prior_kw['leaf_prior_cov_inv_mu'], 1 / mu_init, rtol=1e-6)
        assert sigma2_init == 1.0


@pytest.mark.parametrize(
    'propensity_covariate', ['none', 'prognostic', 'treatment_effect', 'both']
)
def test_bcf_propensity_covariate(
    bcf_data: _BCFData, keys: split, propensity_covariate: str
) -> None:
    """The propensity score is a covariate only of the forests selected."""
    m = _sample_bcf(
        bcf_data,
        keys.pop(),
        general_params={'propensity_covariate': propensity_covariate},
    )
    assert m.propensity_covariate == propensity_covariate
    state = m._bcf._mcmc_state
    assert state is not None
    _, p = bcf_data.X_train.shape
    in_mu = propensity_covariate in ('prognostic', 'both')
    in_tau = propensity_covariate in ('treatment_effect', 'both')
    num_vars = p if propensity_covariate == 'none' else p + 1
    for forest, used in ((state.forest, in_mu), (state.forest_tau, in_tau)):
        assert forest.max_split.shape == (num_vars,)
        if num_vars > p:
            assert (forest.max_split[-1] > 0) == used
    if propensity_covariate == 'none':
        assert 'not used in either forest' in str(m)
        # the propensity score is ignored
        pred = m.predict(bcf_data.X_test, bcf_data.Z_test)
        assert_array_equal(pred['y_hat'], nnone(m.y_hat_test))


@pytest.mark.parametrize(
    ('params', 'blocked'),
    [
        ({'prognostic_forest_params': {'keep_vars': [0, 2]}}, ((1, 3, 4), ())),
        ({'treatment_effect_forest_params': {'drop_vars': np.array([1])}}, ((), (1,))),
        (
            {
                'prognostic_forest_params': {'drop_vars': [0]},
                'treatment_effect_forest_params': {'keep_vars': [0]},
            },
            ((0,), (1, 2, 3, 4)),
        ),
        (
            {
                'general_params': {
                    'variable_weights': np.array([1.0, 0.0, 2.0, 1.0, 1.0])
                },
                'treatment_effect_forest_params': {'drop_vars': [4]},
            },
            ((1,), (1, 4)),
        ),
    ],
)
def test_bcf_blocked_covariates(
    bcf_data: _BCFData,
    keys: split,
    params: dict,
    blocked: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    """Each forest splits only on its covariates, with stochtree's weights."""
    m = _sample_bcf(bcf_data, keys.pop(), **params, test=False)
    gp = params.get('general_params', {})
    blocked_mu, blocked_tau = blocked
    state = m._bcf._mcmc_state
    assert state is not None
    _, p = bcf_data.X_train.shape
    weights = np.ones(p) / p if 'variable_weights' not in gp else gp['variable_weights']
    for forest, trace, forest_blocked, has_pihat in (
        (state.forest, m._bcf._main_trace.mu, blocked_mu, True),
        (state.forest_tau, m._bcf._main_trace.tau, blocked_tau, False),
    ):
        is_blocked = np.isin(np.arange(p + 1), forest_blocked)
        counts = np.asarray(varcount(p + 1, trace).sum(axis=0))
        assert_array_equal(
            counts[is_blocked], np.zeros(len(forest_blocked), counts.dtype)
        )
        blocked_split = np.asarray(forest.max_split[is_blocked])
        assert_array_equal(blocked_split, np.zeros_like(blocked_split))
        assert (forest.max_split[-1] > 0) == has_pihat
        # the propensity score weighs as an original covariate with the
        # default weights, before normalization
        expected = np.append(np.where(is_blocked[:p], 0.0, weights), 1 / p)
        expected = expected.astype(np.float32)
        log_s = forest.sparsity.log_s
        if log_s is None:
            assert not forest_blocked
            assert 'variable_weights' not in gp
        else:
            varprob = np.exp(np.asarray(log_s))
            used = expected > 0
            assert_close_matrices(
                varprob[used] / varprob[used].sum(),
                expected[used] / expected[used].sum(),
                rtol=1e-6,
            )


def test_bcf_adaptive_coding(bcf_data: _BCFData, keys: split) -> None:
    """Adaptive coding samples the coding weights, unless the treatment is constant."""
    data = bcf_data
    gp = {
        'adaptive_coding': True,
        'control_coding_init': -0.3,
        'treated_coding_init': 0.7,
    }
    m = _sample_bcf(data, keys.pop(), general_params=gp, test=False)
    assert m.adaptive_coding
    assert 'estimated with adaptive coding' in str(m)
    b0, b1 = nnone(m.b0_samples), nnone(m.b1_samples)
    assert b0.shape == b1.shape == (NUM_MCMC,)
    assert b0.std() > 0
    assert b1.std() > 0
    # with adaptive coding, the prognostic function is the outcome at Z=0
    zeros = np.zeros_like(data.Z_train)
    y0 = m.predict(data.X_train, zeros, data.pihat_train, terms='y_hat')
    assert_close_matrices(y0, m.mu_hat_train, rtol=1e-6)

    prior_kw, _ = resolve_bcf_priors(
        build_dataclass(bst.BCFGeneralParams, gp, ''),
        bst.PrognosticForestParams(),
        bst.TreatmentEffectForestParams(),
        jnp.asarray(data.y_train),
        adaptive_coding=True,
    )
    assert prior_kw['init_kw']['b_init'] == (-0.3, 0.7)

    m = bst.BCFModel()
    with pytest.warns(UserWarning, match='Adaptive coding is only compatible'):
        m.sample(
            data.X_train,
            np.zeros_like(data.Z_train),
            data.y_train,
            data.pihat_train,
            general_params=dict(gp, random_seed=keys.pop()),
            **_SAMPLE_KW,
        )
    assert not m.adaptive_coding
    assert not m.binary_treatment
    assert m.b0_samples is None
    assert 'Treatment was univariate but not binary' in str(m)


def test_bcf_sample_sigma2_global_false(bcf_data: _BCFData, keys: split) -> None:
    """With `sample_sigma2_global=False` the error variance stays at its start."""
    data = bcf_data._replace(y_train=100 * bcf_data.y_train)
    gp = {'sample_sigma2_global': False, 'sigma2_global_init': 0.25}
    with pytest.warns(UserWarning, match='`error_cov_inv` has no prior'):
        m = _sample_bcf(data, keys.pop(), general_params=gp, test=False)
    assert not m.sample_sigma2_global
    assert m.global_var_samples is None
    assert 'global error variance model' not in str(m)
    with pytest.raises(ValueError, match='does not have global variance'):
        m.extract_parameter('sigma2')
    sigma = m._bcf.sigma_trace
    assert_close_matrices(sigma, jnp.full(sigma.shape, 0.5 * m.y_std), rtol=1e-6)
    draws = m.sample_posterior_predictive(data.X_train, data.Z_train, data.pihat_train)
    residuals = np.asarray(draws) - np.asarray(m.y_hat_train)[:, :, None]
    assert_allclose(residuals.std(), 0.5 * m.y_std, rtol=0.05)


def test_bcf_outcome_scale_from_bcf(bcf_data: _BCFData, keys: split) -> None:
    """The outcome scale is the one applied by `bcf`, even if `bcf_kwargs` changes it."""
    m = _sample_bcf(bcf_data, keys.pop(), bcf_kwargs={'standardize': False})
    assert_array_equal(m.y_bar, jnp.float32(0.0))
    assert_array_equal(m.y_std, jnp.float32(1.0))


def test_bcf_no_standardize_prior_centered_at_zero(
    bcf_data: _BCFData, keys: split, subtests: Subtests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without standardization, the prognostic forest prior is centered at 0 like in stochtree."""
    # Patch a stochtree bug. Without standardization, stochtree 0.4.5 starts
    # the prognostic forest at the mean of the outcome, but then its fit misses
    # that mean, as if the outcome were centered. We patch it to start the
    # forest at 0 instead, which changes only the starting point of the MCMC,
    # not the posterior.
    prepare_for_sampler_original = stochtree.ForestSampler.prepare_for_sampler

    def prepare_for_sampler_patched(*args: Any) -> None:
        """Patch to start any forest at zero."""
        *rest, initial_values = args
        prepare_for_sampler_original(*rest, np.zeros_like(initial_values))

    monkeypatch.setattr(
        stochtree.ForestSampler, 'prepare_for_sampler', prepare_for_sampler_patched
    )

    data = bcf_data
    num_trees = bst.PrognosticForestParams().num_trees
    kwargs: dict = dict(
        X_train=data.X_train,
        Z_train=data.Z_train,
        y_train=data.y_train + 10.0,
        propensity_train=data.pihat_train,
        general_params={
            'standardize': False,
            # adaptive coding makes the prognostic function mix slowly
            'adaptive_coding': False,
            'sample_sigma2_global': False,
            'sigma2_global_init': 1.0,
            'random_seed': int_seed(keys.pop()),
        },
        # a prior variance of sigma^2 / n on the sum of trees shrinks the fit
        # halfway to the center of the prior
        prognostic_forest_params={
            'sample_sigma2_leaf': False,
            'sigma2_leaf_init': 1 / (N_TRAIN * num_trees),
        },
        **_SAMPLE_KW,
    )
    st_model = stochtree.BCFModel()
    st_model.sample(**kwargs)
    bz_model = bst.BCFModel()
    bz_model.sample(**kwargs)
    for name in ('y_hat_train', 'mu_hat_train'):
        with subtests.test(name):
            assert_allclose(
                getattr(bz_model, name).mean(), getattr(st_model, name).mean(), rtol=0.1
            )


def test_bcf_chains_and_thinning(bcf_data: _BCFData, keys: split) -> None:
    """The samples of all chains are concatenated, after thinning."""
    m = _sample_bcf(
        bcf_data, keys.pop(), general_params={'num_chains': 2, 'keep_every': 2}
    )
    assert (m.num_chains, m.keep_every, m.num_samples) == (2, 2, 2 * NUM_MCMC)
    assert m.y_hat_train.shape == (N_TRAIN, 2 * NUM_MCMC)
    assert nnone(m.tau_0_samples).shape == (1, 2 * NUM_MCMC)
    assert 'with 2 chains' in str(m)
    assert 'retaining every 2th iteration' in str(m)


def test_bcf_dataframe(keys: split) -> None:
    """Dataframes are preprocessed, and covariates can be selected by name."""
    data = _make_bcf(keys)
    rng = np.random.default_rng(int_seed(keys.pop()))

    def make_df(x: Shaped[np.ndarray, 'n p']) -> pd.DataFrame:
        (n,) = x[:, 0].shape
        cat = pd.Categorical(rng.choice(['a', 'b', 'c'], n), categories=['a', 'b', 'c'])
        return pd.DataFrame({'x0': x[:, 0], 'x1': x[:, 1], 'cat': cat})

    df_train = make_df(data.X_train)
    m = bst.BCFModel()
    m.sample(
        df_train,
        data.Z_train,
        data.y_train,
        data.pihat_train,
        general_params={'random_seed': keys.pop()},
        treatment_effect_forest_params={'drop_vars': ['cat']},
        **_SAMPLE_KW,
    )
    assert m.p_x == 5
    state = m._bcf._mcmc_state
    assert state is not None
    cat_split = np.asarray(state.forest_tau.max_split[2:5])
    assert_array_equal(cat_split, np.zeros_like(cat_split))
    assert np.all(np.asarray(state.forest.max_split) > 0)
    df_test = make_df(data.X_test)
    pred = m.predict(df_test, data.Z_test, data.pihat_test, terms='y_hat')
    assert pred.shape == (N_TEST, NUM_MCMC)
    with pytest.raises(TypeError, match='must also be a DataFrame'):
        m.predict(data.X_test, data.Z_test, data.pihat_test)


def test_bcf_failed_sample_keeps_model(bcf_data: _BCFData, keys: split) -> None:
    """A `sample` call that raises leaves the model as it was."""
    data = bcf_data
    df_train = pd.DataFrame(data.X_train).add_prefix('x')

    m = bst.BCFModel()
    with pytest.raises(TypeError, match='must also be a DataFrame'):
        m.sample(
            df_train,
            data.Z_train,
            data.y_train,
            data.pihat_train,
            X_test=data.X_test,
            Z_test=data.Z_test,
            propensity_test=data.pihat_test,
            general_params={'random_seed': keys.pop()},
            **_SAMPLE_KW,
        )
    assert not m.is_sampled()

    m = _sample_bcf(data, keys.pop(), test=False)
    test_args = data.X_test, data.Z_test, data.pihat_test
    pred = m.predict(*test_args, terms='y_hat')
    with pytest.raises(NotImplementedError, match='binary treatment'):
        m.sample(
            df_train,
            data.pihat_train,
            data.y_train,
            data.pihat_train,
            general_params={'random_seed': keys.pop()},
            **_SAMPLE_KW,
        )
    assert_array_equal(m.predict(*test_args, terms='y_hat'), pred)

    # this one fails after the MCMC
    with (
        jaxtyping_disabled(),
        pytest.raises(ValueError, match='does not match x_train'),
    ):
        m.sample(
            data.X_train,
            data.Z_train,
            data.y_train,
            data.pihat_train,
            X_test=data.X_test[:, :-1],
            Z_test=data.Z_test,
            propensity_test=data.pihat_test,
            general_params={'random_seed': keys.pop()},
            **_SAMPLE_KW,
        )
    assert_array_equal(m.predict(*test_args, terms='y_hat'), pred)


def test_bcf_x64(bcf_data: _BCFData) -> None:
    """Check `BCFModel` raises under `jax_enable_x64` or with 64-bit jax inputs."""
    data = bcf_data
    args = data.X_train, data.Z_train, data.y_train, data.pihat_train
    with raises_x64_enabled():
        bst.BCFModel().sample(*args, **_SAMPLE_KW)
    args64 = (*args[:2], to_64_bit(jnp.asarray(data.y_train)), args[3])
    with pytest.raises(TypeError, match='`y_train` has dtype float64'):
        bst.BCFModel().sample(*args64, **_SAMPLE_KW)


def test_bcf_input_errors(bcf_data: _BCFData, subtests: Subtests) -> None:
    """Unsupported or inconsistent inputs raise before running the MCMC."""
    data = bcf_data
    args = data.X_train, data.Z_train, data.y_train, data.pihat_train
    m = bst.BCFModel()

    with subtests.test('num_gfr'):
        with pytest.raises(TypeError, match='num_gfr'):
            m.sample(*args)  # ty: ignore[missing-argument]
        kw: dict = dict(_SAMPLE_KW, num_gfr=1)
        with pytest.raises(NotImplementedError, match='grow-from-root'):
            m.sample(*args, **kw)

    with subtests.test('positional'), pytest.raises(TypeError, match='positional'):
        m.sample(
            *args,
            data.X_test,  # ty: ignore[too-many-positional-arguments]
            **_SAMPLE_KW,
        )

    with (
        subtests.test('observation_weights'),
        pytest.raises(NotImplementedError, match='observation_weights'),
    ):
        m.sample(*args, observation_weights=np.ones(N_TRAIN), **_SAMPLE_KW)

    with (
        subtests.test('continuous treatment'),
        pytest.raises(NotImplementedError, match='binary treatment'),
    ):
        m.sample(data.X_train, data.pihat_train, data.y_train, **_SAMPLE_KW)

    with subtests.test('propensity'):
        with pytest.raises(NotImplementedError, match='propensity_train is required'):
            m.sample(*args[:3], **_SAMPLE_KW)
        with (
            jaxtyping_disabled(),
            pytest.raises(ValueError, match='propensity_train length mismatch'),
        ):
            m.sample(*args[:3], data.pihat_test, **_SAMPLE_KW)

    with subtests.test('test inputs'):
        with pytest.raises(ValueError, match='Z_test must be provided'):
            m.sample(*args, X_test=data.X_test, **_SAMPLE_KW)
        with pytest.raises(ValueError, match='propensity_test must be provided'):
            m.sample(*args, X_test=data.X_test, Z_test=data.Z_test, **_SAMPLE_KW)

    with subtests.test('dict keys'):
        for name in (
            'general_params',
            'prognostic_forest_params',
            'treatment_effect_forest_params',
        ):
            kw = {name: {'num_threads': 1}, **_SAMPLE_KW}
            with pytest.raises(ValueError, match=f'{name} contains unsupported key'):
                m.sample(*args, **kw)

    with (
        subtests.test('propensity_covariate'),
        jaxtyping_disabled(),
        pytest.raises(ValueError, match='propensity_covariate must be one of'),
    ):
        m.sample(*args, general_params={'propensity_covariate': 'mu'}, **_SAMPLE_KW)

    with subtests.test('not sampled'):
        assert not m.is_sampled()
        assert str(m) == 'Empty BCFModel() object: not yet sampled'
        X, Z, pihat = data.X_test, data.Z_test, data.pihat_test
        calls = (
            lambda: m.predict(X, Z, pihat),
            lambda: m.compute_contrast(X, X, Z, Z, pihat, pihat),
            lambda: m.compute_posterior_interval(X, Z, pihat),
            lambda: m.sample_posterior_predictive(X, Z, pihat),
            lambda: m.extract_parameter('sigma2'),
            m.summary,
        )
        for call in calls:
            with pytest.raises(bst.NotSampledError, match='BCFModel instance'):
                call()


class _BCFComparison(NamedTuple):
    outcome: Literal['continuous', 'binary']
    st_model: stochtree.BCFModel
    bz_model: bst.BCFModel
    data: _BCFData


@pytest.fixture
def bcf_comparison(request: pytest.FixtureRequest, keys: split) -> _BCFComparison:
    """Sample matching models from stochtree and bartz.stochtree.

    Parametrized indirectly on the outcome type ('continuous' or 'binary'),
    with '-adaptive' to enable adaptive coding. Like in `comparison`, the
    *same* keyword arguments are fed to both packages.
    """
    outcome, _, coding = request.param.partition('-')
    is_probit = outcome == 'binary'
    data = _make_bcf(keys, binary=is_probit, n=50, n_test=80)
    extra: dict = {'outcome_model': bst.OutcomeModel(outcome)} if is_probit else {}
    kwargs: dict = dict(
        X_train=data.X_train,
        Z_train=data.Z_train,
        y_train=data.y_train,
        propensity_train=data.pihat_train,
        X_test=data.X_test,
        Z_test=data.Z_test,
        propensity_test=data.pihat_test,
        num_gfr=0,
        num_burnin=1000,
        num_mcmc=1000,
        general_params={
            'random_seed': int_seed(keys.pop()),
            'num_chains': 2,
            'adaptive_coding': coding == 'adaptive',
            **extra,
        },
        prognostic_forest_params={'num_trees': 50},
        treatment_effect_forest_params={'num_trees': 25},
    )
    st_model = stochtree.BCFModel()
    st_model.sample(**kwargs)

    # WORKAROUND(stochtree<0.4.3): add the intercept to tau_hat like 0.4.3 does
    if Version(version('stochtree')) < Version('0.4.3'):
        coding = (
            st_model.b1_samples - st_model.b0_samples
            if st_model.adaptive_coding
            else 1.0
        )
        tau_0 = coding * st_model.tau_0_samples.squeeze(0)
        st_model.tau_hat_train += tau_0
        st_model.tau_hat_test += tau_0

    bz_model = bst.BCFModel()
    bz_model.sample(**kwargs)
    return _BCFComparison(outcome, st_model, bz_model, data)


@pytest.mark.parametrize(
    'bcf_comparison', ['continuous', 'binary', 'continuous-adaptive'], indirect=True
)
def test_bcf_compare_with_stochtree(
    bcf_comparison: _BCFComparison,
    subtests: Subtests,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """bartz.stochtree.BCFModel mixes with stochtree; per-output Rhat stays near 1.

    The data are noisy enough for both MCMCs to mix. The treatment effect
    intercept is not checked because it is weakly identified against the
    treatment effect forest, which makes it sensitive to the known
    discrepancies in the tree sizes.
    """
    st_model = bcf_comparison.st_model
    bz_model = bcf_comparison.bz_model
    # stochtree mixes slowly with probit or adaptive coding: with other
    # seeds, its Rhat against itself reaches 1.07 and 1.1 respectively
    if bz_model.adaptive_coding:
        threshold = 1.2
    elif bcf_comparison.outcome == 'binary':
        threshold = 1.1
    else:
        threshold = 1.05

    with subtests.test('y_bar'):
        assert_allclose(bz_model.y_bar, st_model.y_bar, rtol=1e-5)

    for name in ('y_hat_train', 'mu_hat_test', 'tau_hat_test'):
        with subtests.test(f'rhat_{name}'):
            rhat = _rhat_two_chains(getattr(bz_model, name), getattr(st_model, name))
            assert_array_less(rhat, threshold)

    if bcf_comparison.outcome == 'continuous':
        with subtests.test('rhat_sigma'):
            bz_sigma = np.sqrt(np.asarray(bz_model.global_var_samples))
            st_sigma = np.sqrt(np.asarray(st_model.global_var_samples))
            rhat = _rhat_two_chains(bz_sigma[None, :], st_sigma[None, :])
            assert_array_less(rhat, 1.05)

    _check_bcf_description_matches(bcf_comparison, subtests=subtests, capsys=capsys)
    _check_bcf_shapes_match(bcf_comparison, subtests=subtests)


def _check_bcf_description_matches(
    comparison: _BCFComparison,
    *,
    subtests: Subtests,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check the attributes and the descriptive outputs match stochtree."""
    st_model = comparison.st_model
    bz_model = comparison.bz_model

    with subtests.test('attributes'):
        for attr in (
            'n_train',
            'n_test',
            'p_x',
            'has_test',
            'keep_every',
            'num_samples',
            'standardize',
            'sample_sigma2_global',
            'sample_sigma2_leaf_mu',
            'sample_sigma2_leaf_tau',
            'sample_tau_0',
            'adaptive_coding',
            'binary_treatment',
            'multivariate_treatment',
            'treatment_dim',
            'propensity_covariate',
            'internal_propensity_model',
            'has_rfx',
            'include_variance_forest',
        ):
            assert getattr(bz_model, attr) == getattr(st_model, attr), attr

    with subtests.test('has_term'):
        for term in ('prognostic_function', 'mu', 'cate', 'tau', 'y_hat', 'all'):
            assert bz_model.has_term(term) == st_model.has_term(term), term

    def st_description(text: str) -> str:
        # stochtree leaves `probit_outcome_model` False when probit is set with
        # `outcome_model`, so it describes the outcome as gaussian
        if comparison.outcome == 'binary':
            text = text.replace('as gaussian', 'with a probit link')
        return text

    with subtests.test('str'):
        assert str(bz_model) == st_description(str(st_model))
        assert repr(bz_model) == st_description(repr(st_model))

    with subtests.test('summary'):
        bz_model.summary()
        bz_out = capsys.readouterr().out
        st_model.summary()
        st_out = st_description(capsys.readouterr().out)
        number = r'-?\d+\.\d+'
        assert re.sub(number, '#', bz_out) == re.sub(number, '#', st_out)


def _check_bcf_shapes_match(comparison: _BCFComparison, *, subtests: Subtests) -> None:
    """Check the outputs of the methods have the same shapes as in stochtree."""
    st_model = comparison.st_model
    bz_model = comparison.bz_model
    data = comparison.data
    X, Z, pihat = data.X_test, data.Z_test, data.pihat_test

    with subtests.test('extract_parameter'):
        terms = ['y_hat_train', 'tau_hat_test', 'mu_hat_train', 'tau_0']
        if bz_model.sample_sigma2_global:
            terms.append('sigma2')
        if bz_model.adaptive_coding:
            terms.append('adaptive_coding')
        for term in terms:
            bz_value = bz_model.extract_parameter(term)  # ty: ignore[invalid-argument-type]
            st_value = st_model.extract_parameter(term)
            assert bz_value.shape == st_value.shape, term

    with subtests.test('predict'):
        bz_pred = bz_model.predict(X, Z, pihat)
        st_pred = st_model.predict(X=X, Z=Z, propensity=pihat)
        assert bz_pred.keys() == {k for k, v in st_pred.items() if v is not None}
        for key, value in bz_pred.items():
            assert value.shape == st_pred[key].shape, key

    with subtests.test('compute_posterior_interval'):
        bz_interval = bz_model.compute_posterior_interval(X, Z, pihat)
        st_interval = st_model.compute_posterior_interval(X=X, Z=Z, propensity=pihat)
        assert bz_interval.keys() == st_interval.keys()
        for term, bounds in bz_interval.items():
            assert bounds.keys() == st_interval[term].keys()
            for bound, value in bounds.items():
                assert value.shape == st_interval[term][bound].shape

    with subtests.test('compute_contrast'):
        ones, zeros = np.ones_like(Z), np.zeros_like(Z)
        bz_contrast = bz_model.compute_contrast(X, X, zeros, ones, pihat, pihat)
        st_contrast = st_model.compute_contrast(
            X_0=X, X_1=X, Z_0=zeros, Z_1=ones, propensity_0=pihat, propensity_1=pihat
        )
        assert bz_contrast.shape == np.shape(st_contrast)

    with subtests.test('sample_posterior_predictive'):
        bz_draws = bz_model.sample_posterior_predictive(X, Z, pihat)
        st_draws = st_model.sample_posterior_predictive(X=X, Z=Z, propensity=pihat)
        assert bz_draws.shape == st_draws.shape
