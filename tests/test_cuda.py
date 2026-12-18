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

from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import pytest
from jax import device_count, random, tree, vmap
from jax import numpy as jnp
from jaxtyping import Array, Key

from bartz import Bart, SparseConfig
from bartz._jaxext import get_default_device, split
from bartz.mcmcstep import CudaReduction, State, step
from bartz.mcmcstep._cuda import _kernels
from bartz.prepcovars import GivenSplitsBinner
from tests.util import assert_allclose, assert_array_equal

N = 1003
P = 8
NUM_STEPS = 4

CONFIGS = dict(
    default=CudaReduction(),
    fused=CudaReduction(fused=True),
    general=CudaReduction(general=True),
    parts=CudaReduction(trees=False),
    sweep=CudaReduction(trees=False, data=False, propose=False, grow=False),
)

CASES: dict[str, dict[str, Any]] = dict(
    plain=dict(),
    chains=dict(chains=3),
    random_scan=dict(init_kw=dict(random_tree_scan=True, save_ratios=True)),
    no_quantization=dict(init_kw=dict(leaf_quantization=None)),
    binary=dict(binary=True),
    weights=dict(error_scale=True, chains=2),
    missing=dict(missing=True, error_scale=True),
    used_trees=dict(init_kw=dict(used_trees=17, check_num_trees=False)),
    float16=dict(init_kw=dict(leaf_dtype='float16', resid_dtype='float16')),
    multivariate=dict(k=2),
    multivariate_weights=dict(k=3, missing=True, error_scale=True, chains=2),
    mixed=dict(k=3, mixed=(True, False, True)),
    sparse=dict(sparse=True),
    sparse_multivariate=dict(sparse=True, k=2, error_scale=True),
    varprob=dict(varprob=True),
    sharded=dict(data_devices=True),
    sharded_weights=dict(data_devices=True, k=2, error_scale=True, chains=2),
)


def make_state(
    key: Key[Array, ''],
    *,
    chains: int = 1,
    k: int = 1,
    binary: bool = False,
    mixed: tuple[bool, ...] | None = None,
    error_scale: bool = False,
    missing: bool = False,
    sparse: bool = False,
    varprob: bool = False,
    data_devices: bool = False,
    init_kw: dict[str, Any] | None = None,
) -> State:
    """Run a short MCMC and return its final state."""
    keys = split(key, 8)
    n = N - N % device_count() if data_devices else N
    x = random.normal(keys.pop(), (P, n))
    y = jnp.sin(2 * x[0]) + x[1] * x[2] + 0.5 * random.normal(keys.pop(), (n,))
    kw: dict[str, Any] = {}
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
        maxdepth=6,
        # the sparsity updates start midway through the burn-in
        n_burn=2 if sparse else 20,
        n_save=1,
        printevery=None,
        pbar=False,
        seed=keys.pop(),
        init_kw=init_kw or {},
        **kw,
    )
    return bart._mcmc_state


def run_steps(key: Key[Array, ''], state: State, config: dict[str, Any]) -> State:
    """Do `NUM_STEPS` MCMC steps with a modified config."""
    state = tree.map(jnp.copy, state)
    state = replace(state, config=replace(state.config, **config))
    for subkey in random.split(key, NUM_STEPS):
        state = step(subkey, state)
    return state


def assert_same_state(actual: State, desired: State) -> None:
    """Check two states are equal up to the float error of the reductions."""
    actual_dict = {k: v for k, v in vars(actual).items() if k != 'config'}
    desired_dict = {k: v for k, v in vars(desired).items() if k != 'config'}
    leaves = tree.leaves_with_path(actual_dict)
    for (path, a), d in zip(leaves, tree.leaves(desired_dict), strict=True):
        if not hasattr(a, 'dtype'):
            assert a == d
        elif jnp.issubdtype(a.dtype, jnp.floating):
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


@pytest.fixture(params=list(CASES))
def state_and_case(request: pytest.FixtureRequest, keys: split) -> tuple[State, str]:
    """Return an MCMC state for each case in `CASES`."""
    return make_state(keys.pop(), **CASES[request.param]), request.param


@pytest.mark.parametrize('name', list(CONFIGS))
def test_step_matches_jax(
    state_and_case: tuple[State, str], name: str, keys: split
) -> None:
    """Check the step with the kernels makes the same moves as the jax one."""
    state, case = state_and_case
    if case.startswith('sharded') and name in ('parts', 'sweep'):
        pytest.skip('the kernels for sharded data do the whole update of the trees')
    key = keys.pop()
    desired = run_steps(key, state, {})
    before = dict(_kernels.TRACES)
    actual = run_steps(
        key,
        state,
        dict(
            resid_reduction_config=CONFIGS[name], count_reduction_config=CONFIGS[name]
        ),
    )
    assert_same_state(actual, desired)
    on_gpu = get_default_device().platform == 'gpu'
    fallbacks = {
        k: v - before.get(k, 0)
        for k, v in _kernels.TRACES.items()
        if k.startswith('fallback') and v != before.get(k, 0)
    }
    assert not fallbacks
    if not on_gpu:
        assert before == _kernels.TRACES


def test_vmap_over_data(keys: split) -> None:
    """Check the kernels under a vmap that batches the data."""
    cases: dict = dict(k=3, mixed=(False, True, False), missing=True, error_scale=True)
    states = [make_state(keys.pop(), **cases) for _ in range(3)]
    key = keys.pop()
    desired = [run_steps(key, state, {}) for state in states]
    desired = tree.map(lambda *x: jnp.stack(x), *desired)
    stacked = tree.map(lambda *x: jnp.stack(x), *states)
    config = dict(
        resid_reduction_config=CudaReduction(), count_reduction_config=CudaReduction()
    )
    actual = vmap(lambda state: run_steps(key, state, config))(stacked)
    assert_same_state(actual, desired)


def test_empty_data(keys: split) -> None:
    """Check the kernels step aside without datapoints."""
    kw: dict = dict(num_trees=5, n_burn=2, n_save=2, printevery=None, pbar=False)
    kw.update(x_train=jnp.empty((P, 0)), y_train=jnp.empty(0), seed=keys.pop())
    xinfo = jnp.broadcast_to(jnp.arange(10.0), (P, 10))
    kw.update(binner=partial(GivenSplitsBinner, xinfo=xinfo))
    desired = Bart(**kw)
    actual = Bart(**kw, init_kw=dict(resid_reduction_config=CudaReduction()))
    assert_array_equal(
        actual._mcmc_state.forest.split_tree, desired._mcmc_state.forest.split_tree
    )
