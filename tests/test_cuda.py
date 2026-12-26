# bartz/tests/test_cuda.py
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

"""Test the CUDA kernels of `bartz.mcmcstep` against the jax implementation."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, Literal
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
from jax import device_count, random, tree, vmap
from jax import numpy as jnp
from jaxtyping import Array, Key

from bartz import Bart, SparseConfig
from bartz._jaxext import get_default_device, jaxtyping_disabled, split
from bartz.bcf import bcf, step_bcf
from bartz.mcmcstep import Forest, State, step
from bartz.mcmcstep._cuda import _wrappers
from bartz.mcmcstep._state import parse_use_custom_kernels
from bartz.prepcovars import GivenSplitsBinner
from config.compile_cuda import up_to_date
from tests.util import assert_allclose, assert_array_equal

N = 1003
LARGE_N = 50_021
P = 8
NUM_STEPS = 4

UseCustomKernels = Literal['auto', 'always', 'no']

KERNELS_AVAILABLE = _wrappers.executor is not None and _wrappers.PTX_DIR.is_dir()

# how to use the kernels, if available. It is not 'auto' because that would not
# even trace them on cpu.
KERNELS: UseCustomKernels = 'always' if KERNELS_AVAILABLE else 'auto'

UNSUPPORTED_CASES = {
    'float16_resid',
    'float32_leaves',
    'quantization',
    'too_many_components',
}

CASES: dict[str, dict[str, Any]] = dict(
    plain=dict(),
    chains=dict(chains=3),
    chains_across_devices=dict(chains=4, chain_devices=True),
    no_chains=dict(chains=0),
    random_scan=dict(init_kw=dict(random_tree_scan=True, save_ratios=True)),
    quantization=dict(k=2, init_kw=dict(leaf_quantization=8)),
    binary=dict(binary=True),
    weights=dict(error_scale=True, chains=2),
    missing=dict(missing=True, error_scale=True),
    used_trees=dict(init_kw=dict(used_trees=17, check_num_trees=False)),
    float32_leaves=dict(init_kw=dict(leaf_dtype='float32')),
    float32_weights=dict(error_scale=True, init_kw=dict(prec_scale_dtype='float32')),
    float16_weights=dict(error_scale=True, init_kw=dict(prec_scale_dtype='float16')),
    float16_resid=dict(init_kw=dict(resid_dtype='float16')),
    multivariate=dict(k=2),
    multivariate_weights=dict(k=3, missing=True, error_scale=True, chains=2),
    max_components=dict(k=4, error_scale=True),
    too_many_components=dict(k=5),
    mixed=dict(k=3, mixed=(True, False, True)),
    sparse=dict(sparse=True),
    sparse_multivariate=dict(sparse=True, k=2, error_scale=True),
    varprob=dict(varprob=True),
    sharded=dict(data_devices=True),
    sharded_weights=dict(data_devices=True, k=2, error_scale=True, chains=2),
    # enough datapoints for the kernels to split them in many blocks
    large=dict(n=LARGE_N, chains=2),
    large_weights=dict(n=LARGE_N, k=2, missing=True, error_scale=True),
)


def make_state(
    key: Key[Array, ''],
    *,
    n: int = N,
    chains: int = 1,
    k: int = 1,
    binary: bool = False,
    mixed: tuple[bool, ...] | None = None,
    error_scale: bool = False,
    missing: bool = False,
    sparse: bool = False,
    varprob: bool = False,
    chain_devices: bool = False,
    data_devices: bool = False,
    init_kw: dict[str, Any] | None = None,
) -> State:
    """Run a short MCMC without the kernels and return its final state."""
    keys = split(key, 8)
    n -= n % device_count() if data_devices else 0
    x = random.normal(keys.pop(), (P, n))
    y = jnp.sin(2 * x[0]) + x[1] * x[2] + 0.5 * random.normal(keys.pop(), (n,))
    kw: dict[str, Any] = {}
    # the kernels need float16 leaves, which are the default only on gpu
    init_kw = dict(dict(leaf_dtype='float16'), **(init_kw or {}))
    if k > 1:
        mix = random.normal(keys.pop(), (k, 1))
        y = mix * y + 0.3 * random.normal(keys.pop(), (k, n))
    if binary:
        y = (y > 0).astype(jnp.float32)
        kw.update(outcome_type='binary')
    if mixed is not None:
        y = jnp.where(jnp.array(mixed)[:, None], y > 0, y)
        kw.update(outcome_type=['binary' if b else 'continuous' for b in mixed])
    if error_scale:
        kw.update(error_scale=jnp.exp(0.5 * random.normal(keys.pop(), (n,))))
    if missing:
        kw.update(missing=random.bernoulli(keys.pop(), 0.2, y.shape))
    if sparse:
        kw.update(sparse=SparseConfig())
    if varprob:
        kw.update(varprob=random.dirichlet(keys.pop(), jnp.ones(P)))
    if data_devices:
        kw.update(num_data_devices=device_count())
    bart = Bart(
        x,
        y,
        num_trees=20,
        num_chains=chains,
        num_chain_devices=min(2, device_count()) if chain_devices else None,
        maxdepth=6,
        # the sparsity updates start midway through the burn-in
        n_burn=2 if sparse else 20,
        n_save=1,
        printevery=None,
        pbar=False,
        seed=keys.pop(),
        init_kw=dict(init_kw, use_custom_kernels='no'),
        **kw,
    )
    return bart._mcmc_state


def run_steps(
    key: Key[Array, ''],
    state: State,
    use_custom_kernels: UseCustomKernels,
    step: Callable[[Key[Array, ''], Any], Any] = step,
) -> State:
    """Do `NUM_STEPS` MCMC steps with or without the kernels."""
    state = tree.map(jnp.copy, state)
    state = replace(
        state, config=replace(state.config, use_custom_kernels=use_custom_kernels)
    )
    for subkey in random.split(key, NUM_STEPS):
        state = step(subkey, state)
    return state


def assert_same_state(actual: State, desired: State) -> None:
    """Check two states are equal up to the float error of the reductions."""
    actual_dict = {k: v for k, v in vars(actual).items() if k != 'config'}
    desired_dict = {k: v for k, v in vars(desired).items() if k != 'config'}
    leaves = tree.leaves_with_path(actual_dict)
    for (path, a), d in zip(leaves, tree.leaves(desired_dict), strict=True):
        if jnp.issubdtype(a.dtype, jnp.floating):
            a32, d32 = np.asarray(a, np.float32), np.asarray(d, np.float32)
            assert_allclose(
                a32,
                d32,
                rtol=1e-2,
                atol=0.1,
                allow_non_scalar=True,
                err_msg=str(path),
                equal_nan=True,
            )
        else:
            assert_array_equal(a, d, err_msg=str(path))


@pytest.mark.parametrize('case', list(CASES))
def test_step_matches_jax(case: str, keys: split) -> None:
    """Check the step with the kernels makes the same moves as the jax one."""
    state = make_state(keys.pop(), **CASES[case])
    key = keys.pop()
    desired = run_steps(key, state, 'no')
    actual = run_steps(key, state, 'auto' if case in UNSUPPORTED_CASES else KERNELS)
    assert_same_state(actual, desired)

    # check the kernels are used where expected
    num_kernels = 2
    num_kernels -= case.startswith('sharded')
    num_kernels *= case not in {'no_chains', *UNSUPPORTED_CASES}
    num_kernels *= get_default_device().platform == 'gpu'
    assert step.lower(key, actual).as_text().count('inline_module') == num_kernels


def test_vmap_over_data(keys: split) -> None:
    """Check the kernels under a vmap that batches the data."""
    cases: dict = dict(k=3, mixed=(False, True, False), missing=True, error_scale=True)
    states = [make_state(keys.pop(), **cases) for _ in range(3)]
    key = keys.pop()
    desired = [run_steps(key, state, 'no') for state in states]
    desired = tree.map(lambda *x: jnp.stack(x), *desired)
    stacked = tree.map(lambda *x: jnp.stack(x), *states)
    actual = vmap(lambda state: run_steps(key, state, KERNELS))(stacked)
    assert_same_state(actual, desired)


def test_vmap_over_keys(keys: split) -> None:
    """Check the kernels under a vmap that does not batch the state."""
    state = make_state(keys.pop(), chains=3)
    step_keys = keys.pop(2)
    desired = [run_steps(key, state, 'no') for key in step_keys]
    desired = tree.map(lambda *x: jnp.stack(x), *desired)
    actual = vmap(lambda key: run_steps(key, state, KERNELS))(step_keys)
    assert_same_state(actual, desired)


def test_empty_data(keys: split) -> None:
    """Check the kernels step aside without datapoints."""
    kw: dict = dict(num_trees=5, n_burn=2, n_save=2, printevery=None, pbar=False)
    kw.update(x_train=jnp.empty((P, 0)), y_train=jnp.empty(0), seed=keys.pop())
    xinfo = jnp.broadcast_to(jnp.arange(10.0), (P, 10))
    kw.update(binner=partial(GivenSplitsBinner, xinfo=xinfo))
    desired = Bart(**kw, init_kw=dict(use_custom_kernels='no'))
    actual = Bart(**kw, init_kw=dict(use_custom_kernels='auto'))
    assert_array_equal(
        actual._mcmc_state.forest.split_tree, desired._mcmc_state.forest.split_tree
    )


def half_leaves(forest: Forest) -> Forest:
    """Convert the leaves to float16."""
    return replace(forest, leaf_tree=forest.leaf_tree.astype(jnp.float16))


def test_bcf_matches_jax(keys: split) -> None:
    """Check the step of `bcf`, which updates two forests, with the kernels."""
    x = random.normal(keys.pop(), (N, P))
    z = random.bernoulli(keys.pop(), 0.5, (N,)).astype(jnp.float32)
    y = jnp.sin(2 * x[:, 0]) + z * x[:, 1] + 0.5 * random.normal(keys.pop(), (N,))
    kw: dict = dict(num_trees_mu=10, num_trees_tau=5, ndpost=1, nskip=20, num_chains=2)
    model = bcf(x, y, z, **kw, adaptive_coding=True, seed=keys.pop())
    state = model._mcmc_state
    assert state is not None
    # the kernels need float16 leaves, that `bcf` does not provide
    state = replace(
        state,
        forest=half_leaves(state.forest),
        forest_tau=half_leaves(state.forest_tau),
    )
    key = keys.pop()
    desired = run_steps(key, state, 'no', step_bcf)
    actual = run_steps(key, state, KERNELS, step_bcf)
    assert_same_state(actual, desired)


@pytest.fixture
def small_state(keys: split) -> State:
    """Make a state supported by the kernels."""
    return make_state(keys.pop())


def configure_kernels(state: State, use_custom_kernels: UseCustomKernels) -> State:
    """Change `StepConfig.use_custom_kernels`."""
    return replace(
        state, config=replace(state.config, use_custom_kernels=use_custom_kernels)
    )


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason='kernels not available')
@pytest.mark.parametrize('has_gpu', [True, False])
def test_use_custom_kernels(
    has_gpu: bool, small_state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check `use_custom_kernels` determines whether the kernels are used."""
    backends = {'cuda': None} if has_gpu else {}
    monkeypatch.setattr(_wrappers, 'backends', lambda: backends)
    assert not _wrappers.use_kernels(configure_kernels(small_state, 'no'))
    assert _wrappers.use_kernels(configure_kernels(small_state, 'auto')) == has_gpu
    assert _wrappers.use_kernels(configure_kernels(small_state, 'always'))

    resid = small_state.resid.astype(jnp.float16)
    unsupported = replace(small_state, resid=resid)
    assert not _wrappers.use_kernels(configure_kernels(unsupported, 'auto'))
    with pytest.raises(ValueError, match='do not support `resid` in float16'):
        _wrappers.use_kernels(configure_kernels(unsupported, 'always'))


def test_invalid_use_custom_kernels() -> None:
    """Check `init` refuses unknown values of `use_custom_kernels`."""
    match = "use_custom_kernels='gpu' is not"
    with pytest.raises(ValueError, match=match), jaxtyping_disabled():
        parse_use_custom_kernels('gpu')  # ty: ignore[invalid-argument-type]


def test_not_compiled(small_state: State, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check what happens if the kernels were not compiled."""
    monkeypatch.setattr(_wrappers, 'executor', object())  # missing with old jax
    monkeypatch.setattr(_wrappers, 'PTX_DIR', _wrappers.PTX_DIR / 'missing')
    with pytest.raises(ValueError, match='run `make ptx`'):
        _wrappers.use_kernels(configure_kernels(small_state, 'always'))

    # warn only if there's a gpu to use them on
    state = configure_kernels(small_state, 'auto')
    monkeypatch.setattr(_wrappers, 'backends', lambda: {'cuda': None})
    with pytest.warns(UserWarning, match='run `make ptx`'):
        assert not _wrappers.use_kernels(state)
    monkeypatch.setattr(_wrappers, 'backends', dict)
    with catch_warnings():
        simplefilter('error')
        assert not _wrappers.use_kernels(state)


@pytest.mark.skipif(not _wrappers.PTX_DIR.is_dir(), reason='kernels not compiled')
def test_ptx_up_to_date() -> None:
    """Check that installing bartz compiled the current version of the kernels."""
    assert up_to_date()
