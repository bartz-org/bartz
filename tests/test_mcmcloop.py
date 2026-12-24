# bartz/tests/test_mcmcloop.py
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

"""Test `bartz.mcmcloop`."""

import io
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

import pytest
from equinox import filter_jit, tree_at
from jax import (
    NamedSharding,
    block_until_ready,
    debug_key_reuse,
    debug_nans,
    device_put,
    effects_barrier,
    jit,
    make_mesh,
    random,
    tree,
)
from jax import numpy as jnp
from jax.nn import softmax
from jax.scipy.special import entr
from jax.sharding import AxisType, Mesh, PartitionSpec
from jax.tree_util import KeyPath
from jaxtyping import Array, Float, Float32, Int32, Key, Shaped, UInt, UInt8
from pytest import FixtureRequest  # noqa: PT013

from bartz._jaxext import (
    get_default_device,
    get_default_devices,
    get_device_count,
    split,
)
from bartz.grove import is_leaf_used
from bartz.mcmcloop import (
    BurninTrace,
    Callback,
    CallbackTuple,
    CheckNumTreesCallback,
    CheckPlatformCallback,
    MainTrace,
    PrintCallback,
    StatsAccumulator,
    TqdmCallback,
    _callback,
    compute_varcount,
    evaluate_trace,
    run_mcmc,
)
from bartz.mcmcloop._callback import _TQDM_REGISTRY, _tqdm_advance, _warn_if_few_trees
from bartz.mcmcloop._trace import Trace
from bartz.mcmcstep import State, Wishart, init, make_p_nonterminal, step
from bartz.mcmcstep._axes import trace_sample_axes
from bartz.npz._npz import load_npz, save_npz
from bartz.testing import QuantizedData, gen_data
from tests.util import (
    assert_array_equal,
    assert_close_matrices,
    nnone,
    raises_x64_enabled,
    to_64_bit,
)

# shared data dimensions for `simple_init`/`simple_data`, reused across tests to
# hit the jax compilation cache
P, N, NTREE = 10, 100, 20


def simple_data(p: int, n: int, k: int | None = None) -> QuantizedData:
    """Generate quantized data for `simple_init`."""
    data = gen_data(
        random.key(2025_07_14),
        n=n,
        p=p,
        # gen_data does not support k=0: generate one component and drop it
        k=1 if k == 0 else k,
        q=0,
        lambda_=None if k is None else 0.5,
        sigma2_lin=1.0,
        sigma2_quad=1.0,
        sigma2_eps=1.0,
    ).quantize()
    if k == 0:
        data = replace(data, y=data.y[:0, :])
    return data


@filter_jit
def simple_init(
    p: int = P, n: int = N, ntree: int = NTREE, k: int | None = None, **kwargs: Any
) -> State:
    """Simplified version of `bartz.mcmcstep.init` with data pre-filled."""
    data = simple_data(p, n, k)
    eye = 1.0 if k is None else jnp.eye(k)
    return init(
        X=data.x,
        y=data.y,
        offset=0.0 if k is None else jnp.zeros(k),
        max_split=data.max_split,
        num_trees=ntree,
        p_nonterminal=make_p_nonterminal(5),
        sum_trees_prior_cov_inv=Wishart(nu=None, rate=None, value=eye),
        error_cov_inv=Wishart(nu=2.0, rate=2 * eye, value=eye),
        min_points_per_decision_node=10,
        **kwargs,
    )


def cat_traces(trace_a: Trace, trace_b: Trace) -> Trace:
    """Concatenate two traces along their per-leaf sample axis."""
    sample_axes = trace_sample_axes(trace_a)

    def cat(
        a: Shaped[Array, '...'], b: Shaped[Array, '...'], axis: int | None
    ) -> Shaped[Array, '...']:
        if axis is None:
            assert_array_equal(a, b)
            return a
        return jnp.concatenate([a, b], axis=axis)

    return tree.map(cat, trace_a, trace_b, sample_axes)


def assert_trace_close(
    actual: Shaped[Array, '*shape'], desired: Shaped[Array, '*shape']
) -> None:
    """Compare state/trace leaves, tolerating GPU floating-point rounding.

    Integer and boolean leaves must match exactly; floating-point leaves are
    compared up to a relative tolerance, because the order of floating-point
    reductions on GPU is not bit-reproducible across different iteration
    chunkings.
    """
    if jnp.issubdtype(actual.dtype, jnp.floating):
        assert_close_matrices(actual, desired, rtol=1e-4, reduce_rank=True)
    else:
        assert_array_equal(actual, desired)


def zero_non_leaves(
    leaf_tree: Float[Array, '...'], split_tree: UInt[Array, '...']
) -> Float[Array, '...']:
    """Zero the leaf values not in use, as `MainTrace` does."""
    is_leaf = is_leaf_used(split_tree)
    if leaf_tree.ndim > is_leaf.ndim:  # multivariate
        is_leaf = is_leaf[..., None, :]
    return jnp.where(is_leaf, leaf_tree, 0)


class TestRunMcmc:
    """Test `mcmcloop.run_mcmc`."""

    @pytest.fixture(params=[None, 0, 1, 4], scope='class')
    def num_chains(self, request: FixtureRequest) -> int | None:
        """Return number of chains."""
        return request.param

    @pytest.fixture(params=[None, 0, 1, 4], scope='class')
    def k(self, request: FixtureRequest) -> int | None:
        """Return number of outcomes."""
        return request.param

    @pytest.fixture(scope='class')
    def initial_state(self, num_chains: int | None, k: int | None) -> State:
        """Prepare state for tests."""
        return simple_init(k=k, num_chains=num_chains)

    def test_final_state_overflow(self, keys: split, initial_state: State) -> None:
        """Check that the final state is the one in the trace even if there's overflow."""
        initial_state_copy = tree.map(jnp.copy, initial_state)  # donated
        with debug_key_reuse(False):
            final_state, _, main_trace, _ = run_mcmc(
                keys.pop(), initial_state_copy, 10, inner_loop_length=9
            )

        sample_axes = trace_sample_axes(main_trace)

        def last_sample(arr: Shaped[Array, '...'], axis: int) -> Shaped[Array, '...']:
            return jnp.take(arr, -1, axis=axis)

        assert_array_equal(
            zero_non_leaves(
                final_state.forest.leaf_tree, final_state.forest.split_tree
            ),
            last_sample(main_trace.leaf_tree, sample_axes.leaf_tree),
        )
        assert_array_equal(
            final_state.forest.var_tree,
            last_sample(main_trace.var_tree, sample_axes.var_tree),
        )
        assert_array_equal(
            final_state.forest.split_tree,
            last_sample(main_trace.split_tree, sample_axes.split_tree),
        )
        assert_array_equal(
            final_state.error_cov_inv.value,
            last_sample(main_trace.error_cov_inv, sample_axes.error_cov_inv),
        )
        assert_array_equal(
            final_state.forest.sum_trees_prior_cov_inv.value,
            last_sample(
                main_trace.sum_trees_prior_cov_inv, sample_axes.sum_trees_prior_cov_inv
            ),
        )

    def test_zero_iterations(self, keys: split, initial_state: State) -> None:
        """Check 0 iterations produces a noop."""
        initial_state_copy = tree.map(jnp.copy, initial_state)  # donated
        with debug_key_reuse(False):
            final_state, burnin_trace, main_trace, _ = run_mcmc(
                keys.pop(), initial_state_copy, 0, n_burn=0
            )

        tree.map(partial(assert_array_equal, strict=True), initial_state, final_state)

        def assert_empty_trace(
            _path: KeyPath, x: Shaped[Array, '...'] | None, sample_axis: int | None
        ) -> None:
            if x is not None and sample_axis is not None:
                assert x.shape[sample_axis] == 0

        def check_trace(trace: MainTrace | BurninTrace) -> None:
            tree.map_with_path(
                assert_empty_trace,
                trace,
                trace_sample_axes(trace),
                is_leaf=lambda x: x is None,
            )

        check_trace(burnin_trace)
        check_trace(main_trace)

    @pytest.mark.parametrize('average', [True, False])
    def test_tqdm_callback(self, keys: split, average: bool) -> None:
        """Check the tqdm progress bar runs to completion and is cleaned up.

        Parametrized over ``average`` to also exercise the stats-accumulator
        path where the running sums are absent (``average=False``), so each
        report shows the latest iteration only. `test_pbar` in `test_interface`
        covers the other state configurations.
        """
        state = simple_init()
        buf = io.StringIO()
        callback = TqdmCallback.from_state(
            state, report_every=2, file=buf, mininterval=0, average=average
        )
        bar_id = callback.bar_id.item()
        with debug_key_reuse(False):
            # block so the (unordered, async) progress callbacks have all fired
            block_until_ready(
                run_mcmc(keys.pop(), state, 4, n_burn=2, callback=callback)
            )

        out = buf.getvalue()
        assert '100%' in out  # the bar reached the end
        assert '6/6' in out  # n_burn + n_save * n_skip iterations
        assert bar_id not in _TQDM_REGISTRY  # the bar was closed and removed
        # the label survives the reports, which redraw the bar
        frames = [f for f in out.split('\r') if f.strip()]
        assert all(f.startswith('train ') for f in frames)
        # the bar ends showing the stats of the last iteration
        assert frames[-1].rstrip().endswith('/6]')

    def test_tqdm_callback_custom_desc(self) -> None:
        """A user-supplied ``desc`` overrides the default ``train`` label."""
        state = simple_init()
        buf = io.StringIO()
        callback = TqdmCallback.from_state(
            state, file=buf, mininterval=0, desc='custom '
        )
        _tqdm_advance(callback.bar_id.item(), 1, 10)
        assert buf.getvalue().lstrip('\r').startswith('custom ')

    def test_tqdm_callback_cleans_up_interrupted_bar(self) -> None:
        """A new tqdm callback closes a bar left open by an interrupted run."""
        state = simple_init()
        buf = io.StringIO()
        callback = TqdmCallback.from_state(state, file=buf, mininterval=0)
        bar_id = callback.bar_id.item()
        # simulate an interrupted run: advance the bar partway, never finishing
        _tqdm_advance(bar_id, 3, 10)
        assert not nnone(_TQDM_REGISTRY[bar_id].bar).disable  # still open

        TqdmCallback.from_state(state, file=io.StringIO())  # triggers cleanup
        assert bar_id not in _TQDM_REGISTRY  # the stale bar was closed and dropped
        assert buf.getvalue().endswith('\n')  # closed cleanly, not left mid-line

    def test_tqdm_callback_prepared_in_advance(self) -> None:
        """A new tqdm callback does not disable those not run yet."""
        state = simple_init()
        buf = io.StringIO()
        callback = TqdmCallback.from_state(state, file=buf, mininterval=0)
        TqdmCallback.from_state(state, file=io.StringIO())
        _tqdm_advance(callback.bar_id.item(), 10, 10)
        assert '10/10' in buf.getvalue()

    def test_tqdm_callback_spares_other_threads(self) -> None:
        """A new tqdm callback leaves open the bars of runs in other threads."""
        state = simple_init()
        buf = io.StringIO()
        with ThreadPoolExecutor(1) as pool:
            callback = pool.submit(
                TqdmCallback.from_state, state, file=buf, mininterval=0
            ).result()
        bar_id = callback.bar_id.item()
        _tqdm_advance(bar_id, 3, 10)  # the run in the other thread is in progress
        TqdmCallback.from_state(state, file=io.StringIO())
        _tqdm_advance(bar_id, 10, 10)
        assert '10/10' in buf.getvalue()

    def test_predicted_double_compilation(self, keys: split) -> None:
        """Check that an error is raised under jit if the configuration would lead to double compilation."""
        initial_state = simple_init()

        compiled_run_mcmc = jit(
            run_mcmc, static_argnames=('n_save', 'inner_loop_length')
        )

        msg = r'there are more than 1 outer loops'
        with pytest.raises(RuntimeError, match=msg):
            compiled_run_mcmc(keys.pop(), initial_state, 2, inner_loop_length=1)

    def test_detected_double_compilation(self, keys: split) -> None:
        """Check that double compilation is detected."""
        state = simple_init()

        mesh = make_mesh(
            (1,), ('a',), axis_types=(AxisType.Auto,), devices=get_default_devices()
        )
        sharding = NamedSharding(mesh, PartitionSpec())
        resid = device_put(state.resid, sharding)
        state = replace(state, resid=resid)

        with pytest.raises(
            RuntimeError, match='The inner loop of `run_mcmc` was traced more than once'
        ):
            run_mcmc(keys.pop(), state, 2, inner_loop_length=1)

    def test_steps_done_increments(self, keys: split, initial_state: State) -> None:
        """Check the global step counter advances by the number of MCMC updates."""
        n_burn, n_skip, n_save = 3, 2, 4
        with debug_key_reuse(False):
            final_state, *_ = run_mcmc(
                keys.pop(),
                tree.map(jnp.copy, initial_state),  # donated
                n_save,
                n_burn=n_burn,
                n_skip=n_skip,
            )
        expected = initial_state.config.steps_done + n_burn + n_skip * n_save
        assert_array_equal(final_state.config.steps_done, expected)

    def test_restartable(self, keys: split, initial_state: State) -> None:
        """Check chaining `run_mcmc` with the same key reproduces a single run.

        The key is folded with the state's persistent step counter, so resuming
        from the output state with the same key continues the exact same key
        sequence, no matter how the total number of iterations is split.
        """
        key = keys.pop()
        with debug_key_reuse(False):
            # one run of 5 iterations
            final_single, _, main_single, _ = run_mcmc(
                key, tree.map(jnp.copy, initial_state), 5, n_burn=0, n_skip=1
            )
            # the same 5 iterations split as 2 + 3, resuming from the output state
            mid, _, main_a, _ = run_mcmc(
                key, tree.map(jnp.copy, initial_state), 2, n_burn=0, n_skip=1
            )
            final_split, _, main_b, _ = run_mcmc(key, mid, 3, n_burn=0, n_skip=1)

        tree.map(assert_trace_close, final_single, final_split)
        tree.map(assert_trace_close, main_single, cat_traces(main_a, main_b))

    def test_inner_loop_length_invariance(
        self, keys: split, initial_state: State
    ) -> None:
        """Check the inner loop chunking does not affect the results."""
        key = keys.pop()
        with debug_key_reuse(False):
            final_whole, burnin_whole, main_whole, _ = run_mcmc(
                key, tree.map(jnp.copy, initial_state), 4, n_burn=2, n_skip=1
            )
            final_chunked, burnin_chunked, main_chunked, _ = run_mcmc(
                key,
                tree.map(jnp.copy, initial_state),
                4,
                n_burn=2,
                n_skip=1,
                inner_loop_length=1,
            )

        tree.map(assert_trace_close, final_whole, final_chunked)
        tree.map(assert_trace_close, main_whole, main_chunked)
        tree.map(assert_trace_close, burnin_whole, burnin_chunked)


def test_custom_step(keys: split) -> None:
    """Check `run_mcmc` drives a user-provided step function."""
    marker = 0.125

    def marking_double_counting_step(key: Key[Array, ''], state: State) -> State:
        state = step(key, state)
        # the marker is a value the default `step` would not produce, to detect
        # which step ran
        return tree_at(
            lambda s: (s.error_cov_inv.value, s.config.steps_done),
            state,
            (
                jnp.full_like(state.error_cov_inv.value, marker),
                state.config.steps_done + 1,
            ),
        )

    n_burn, n_save = 2, 3
    with debug_key_reuse(False):
        final_state, burnin_trace, main_trace, _ = run_mcmc(
            keys.pop(),
            simple_init(),
            n_save,
            n_burn=n_burn,
            step=marking_double_counting_step,
        )
    assert_array_equal(final_state.error_cov_inv.value, jnp.float32(marker))
    assert_array_equal(nnone(burnin_trace.error_cov_inv), jnp.full(n_burn, marker))
    assert_array_equal(nnone(main_trace.error_cov_inv), jnp.full(n_save, marker))
    # `run_mcmc` owns `steps_done`, so the extra increment is discarded
    assert_array_equal(final_state.config.steps_done, jnp.int32(n_burn + n_save))


def test_x64(keys: split) -> None:
    """Check the low-level API raises under `jax_enable_x64` or with 64-bit inputs."""
    with raises_x64_enabled():
        simple_init()
    with raises_x64_enabled():
        make_p_nonterminal(5)

    state = simple_init()
    with pytest.raises(TypeError, match=r'`state\..+` has dtype float64'):
        run_mcmc(keys.pop(), to_64_bit(state), 4, n_burn=1)
    final_state, _, main_trace, _ = run_mcmc(keys.pop(), state, 4, n_burn=1)
    calls = dict(
        print_callback=lambda: PrintCallback.from_state(state),
        tqdm_callback=lambda: TqdmCallback.from_state(state),
        run_mcmc=lambda: run_mcmc(keys.pop(), state, 4, n_burn=1),
        step=lambda: step(keys.pop(), final_state),
        evaluate_trace=lambda: evaluate_trace(simple_data(P, N).x, main_trace),
        compute_varcount=lambda: compute_varcount(P, main_trace),
    )
    for call in calls.values():
        with raises_x64_enabled():
            call()


def frozen_step(key: Key[Array, ''], state: State) -> State:
    """Like `step`, but leaves `State.config.steps_done` in place."""
    new_state = step(key, state)
    return tree_at(lambda s: s.config.steps_done, new_state, state.config.steps_done)


def test_step_need_not_advance_steps_done(keys: split) -> None:
    """Check the loop seeds itself even if `step` does not touch the counter."""
    key = keys.pop()

    default_state, _, default_main, _ = run_mcmc(key, simple_init(), 4, n_burn=1)
    frozen_state, _, frozen_main, _ = run_mcmc(
        random.clone(key), simple_init(), 4, n_burn=1, step=frozen_step
    )

    tree.map(assert_trace_close, default_main, frozen_main)
    tree.map(assert_trace_close, default_state, frozen_state)


def test_restartable_with_frozen_step(keys: split) -> None:
    """Check the loop does not seed itself from a call-local counter.

    Splitting a run must stay exact even if `step` leaves `steps_done` in
    place.
    """
    key = keys.pop()
    kw: dict = dict(n_burn=0, n_skip=1, step=frozen_step)

    final_single, _, main_single, _ = run_mcmc(key, simple_init(), 5, **kw)
    mid, _, main_a, _ = run_mcmc(random.clone(key), simple_init(), 2, **kw)
    final_split, _, main_b, _ = run_mcmc(random.clone(key), mid, 3, **kw)

    tree.map(assert_trace_close, final_single, final_split)
    tree.map(assert_trace_close, main_single, cat_traces(main_a, main_b))


class RecordStepsDoneCallback(Callback):
    """Store ``steps_done - i_total`` in the state, to check it in the trace."""

    def __call__(
        self, *, state: State, i_total: Int32[Array, ''], **_: Any
    ) -> tuple[State, Callback]:
        """Overwrite the error covariance with the counter offset."""
        delta = state.config.steps_done - i_total
        state = tree_at(
            lambda s: s.error_cov_inv.value,
            state,
            jnp.full_like(state.error_cov_inv.value, delta),
        )
        return state, self


def test_callback_sees_advanced_steps_done(keys: split) -> None:
    """Check the counter the callback sees does not depend on `step`."""
    n_burn, n_save = 2, 3
    kw: dict = dict(n_burn=n_burn, callback=RecordStepsDoneCallback())

    for step_func in (step, frozen_step):
        _, burnin_trace, main_trace, _ = run_mcmc(
            keys.pop(), simple_init(), n_save, step=step_func, **kw
        )
        assert_array_equal(nnone(burnin_trace.error_cov_inv), jnp.ones(n_burn))
        assert_array_equal(nnone(main_trace.error_cov_inv), jnp.ones(n_save))


class SumErrorCovInvCallback(Callback):
    """Sum the error precision over the iterations."""

    total: Float32[Array, '']

    def __call__(self, *, state: State, **_: Any) -> tuple[State, Callback]:
        """Add the current error precision to the total."""
        total = self.total + state.error_cov_inv.value.sum()
        return state, replace(self, total=total)


def test_resume_callback(keys: split) -> None:
    """Check resuming with the returned callback continues it exactly."""
    key = keys.pop()
    kw: dict = dict(n_burn=0, n_skip=1)

    def callback() -> SumErrorCovInvCallback:
        return SumErrorCovInvCallback(jnp.float32(0))

    single = run_mcmc(key, simple_init(), 5, callback=callback(), **kw)
    mid = run_mcmc(random.clone(key), simple_init(), 2, callback=callback(), **kw)
    split_run = run_mcmc(
        random.clone(key), mid.final_state, 3, callback=mid.final_callback, **kw
    )

    assert isinstance(single.final_callback, SumErrorCovInvCallback)
    assert isinstance(split_run.final_callback, SumErrorCovInvCallback)
    assert_trace_close(split_run.final_callback.total, single.final_callback.total)


def test_callbacks_npz_roundtrip(tmp_path: Path) -> None:
    """Check the callbacks survive saving and loading."""
    state = simple_init()
    callback = CallbackTuple(
        (
            PrintCallback.from_state(state),
            TqdmCallback.from_state(state, file=io.StringIO()),
            CheckPlatformCallback('cpu'),
            CheckNumTreesCallback(),
        )
    )
    path = tmp_path / 'callback.npz'
    save_npz(path, callback)
    loaded = load_npz(path)
    assert tree.structure(loaded) == tree.structure(callback)
    tree.map(assert_array_equal, loaded, callback)


@pytest.mark.parametrize('splitless', [2, 5], ids=['some', 'all'])
def test_stats_report_ignores_splitless(keys: split, splitless: int) -> None:
    """The variable selection diagnostics ignore predictors with ``max_split == 0``."""
    p, n = 5, 3
    max_split = jnp.full(p, 3, jnp.uint8).at[:splitless].set(0)
    log_s = random.normal(keys.pop(), (p,))
    state = init(
        X=jnp.zeros((p, n), jnp.uint8),
        y=jnp.zeros(n),
        offset=0.0,
        max_split=max_split,
        num_trees=2,
        p_nonterminal=make_p_nonterminal(2),
        sum_trees_prior_cov_inv=Wishart(None, None, 0.5),
        error_cov_inv=Wishart(4.0, 4.0, 1.0),
        log_s=log_s,
        theta=1.0,
        sparse_on_at=0,
        filter_splitless_vars=splitless,
    )
    report = StatsAccumulator.initial(state, enabled=False).report(state)
    assert report.p_eff == p - splitless
    if splitless < p:
        expected = jnp.exp(jnp.sum(entr(softmax(log_s[splitless:]))))
    else:
        expected = jnp.zeros(())
    assert_close_matrices(report.var_perplexity, expected, rtol=1e-6)


def test_tree_life(keys: split) -> None:
    """The tree life resets when a tree is pruned to a lone root, across runs."""
    first = run_mcmc(keys.pop(), simple_init(), 50)
    second = run_mcmc(keys.pop(), first.final_state, 50)
    trace = cat_traces(first.main_trace, second.main_trace)
    assert isinstance(trace, MainTrace)

    # recompute the tree life from the trees in the trace, which start as roots
    is_root = trace.split_tree[:, :, 1] == 0
    was_root = jnp.concatenate([jnp.ones_like(is_root[:1, :]), is_root[:-1, :]])
    pruned_to_root = is_root & ~was_root
    assert jnp.any(pruned_to_root)
    tree_life = jnp.zeros_like(pruned_to_root[0, :], jnp.int32)
    mean_tree_life = []
    for pruned in pruned_to_root:
        tree_life = jnp.where(pruned, 0, tree_life + 1)
        mean_tree_life.append(tree_life.mean())

    assert_array_equal(second.final_state.forest.tree_life, tree_life)
    assert_close_matrices(trace.mean_tree_life, jnp.stack(mean_tree_life), rtol=1e-6)


@pytest.mark.parametrize('num_chains', [None, 2])
def test_stats_ignore_trees_not_in_use(keys: split, num_chains: int | None) -> None:
    """The diagnostics of a forest are those of its trees in use alone.

    The trees in use evolve like a forest without the others, which stay lone
    roots, as checked in `tests.test_mcmcstep.TestUsedTrees`.
    """
    key = keys.pop()
    alone = run_mcmc(random.clone(key), simple_init(num_chains=num_chains), 10)
    extended = run_mcmc(
        key, simple_init(ntree=NTREE + 4, used_trees=NTREE, num_chains=num_chains), 10
    )

    assert_close_matrices(
        alone.main_trace.mean_tree_life, extended.main_trace.mean_tree_life, rtol=1e-6
    )

    alone_report, extended_report = [
        StatsAccumulator.initial(state, enabled=False).report(state)
        for state in (alone.final_state, extended.final_state)
    ]

    # check the statistics are non-trivial, i.e., that they would be different
    # if the code under testing did not skip unused trees
    assert alone_report.move_acc > 0
    assert alone_report.mean_leaves > 1
    assert alone_report.mean_tree_life < alone_report.steps_done

    for name in 'move_acc', 'mean_leaves', 'mean_tree_life':
        assert_close_matrices(
            getattr(alone_report, name),
            getattr(extended_report, name),
            rtol=1e-6,
            err_msg=name,
        )


@pytest.mark.parametrize('num_chains', [None, 2])
def test_no_trees_in_use(keys: split, num_chains: int | None) -> None:
    """The MCMC runs with no trees in use, and the diagnostics of the forest are NaN."""
    # run the mcmc, with the sizes of the test above to reuse its compiled code
    state = simple_init(ntree=NTREE + 4, used_trees=0, num_chains=num_chains)
    with debug_nans(False):
        result = run_mcmc(keys.pop(), state, 10)
        final = result.final_state
        report = StatsAccumulator.initial(final, enabled=False).report(final)
    trace = result.main_trace

    # check all trees are roots in the final state
    assert not jnp.any(final.forest.split_tree)

    # check the statistics of the trees are nan
    assert jnp.all(jnp.isnan(trace.mean_tree_life))
    for name in 'move_acc', 'mean_leaves', 'mean_tree_life':
        assert jnp.isnan(getattr(report, name)), name

    # check there are no inf/nan in the rest of the output
    trace = replace(trace, mean_tree_life=jnp.zeros_like(trace.mean_tree_life))
    for leaf in tree.leaves((final, trace)):
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            assert jnp.all(jnp.isfinite(leaf))


def test_check_platform_callback_mismatch(keys: split) -> None:
    """`CheckPlatformCallback` raises if the run platform is not the expected one.

    The matching case runs in every `Bart` fit with the default `devices`.
    """
    run_platform = get_default_device().platform
    other_platform = 'gpu' if run_platform == 'cpu' else 'cpu'
    callback = CheckPlatformCallback(other_platform)
    with pytest.raises(Exception, match='deduced the platform'):
        block_until_ready(run_mcmc(keys.pop(), simple_init(), 1, callback=callback))


FEW_TREES_MESSAGE = r'fewer trees .times chains. than cpu threads'


@pytest.fixture
def eight_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `CheckNumTreesCallback` see a cpu with 8 threads."""
    monkeypatch.setattr(_callback, 'get_cpu_thread_count', lambda: 8)


@pytest.mark.usefixtures('eight_threads')
@pytest.mark.parametrize(
    ('leaf_indices_shape', 'slow'),
    [
        # fewer trees than threads
        ((7, 10_000), True),
        ((2, 3, 10_000), True),
        # enough trees, also counting the chains
        ((8, 10_000), False),
        ((2, 4, 10_000), False),
        # a single tree, or few datapoints
        ((1, 10_000), False),
        ((7, 1000), False),
    ],
)
def test_warn_if_few_trees(leaf_indices_shape: tuple[int, ...], slow: bool) -> None:
    """Check which trees `CheckNumTreesCallback` takes as slow on cpu."""
    if slow:
        with pytest.warns(UserWarning, match=FEW_TREES_MESSAGE):
            _warn_if_few_trees(leaf_indices_shape)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _warn_if_few_trees(leaf_indices_shape)


@pytest.mark.usefixtures('eight_threads')
def test_check_num_trees_callback(keys: split) -> None:
    """`CheckNumTreesCallback` warns once, and only if the MCMC runs on cpu."""
    state = simple_init(n=2**11, ntree=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        run_mcmc(keys.pop(), state, 3, callback=CheckNumTreesCallback())
        effects_barrier()
    count = sum(bool(re.search(FEW_TREES_MESSAGE, str(w.message))) for w in caught)
    assert count == (get_default_device().platform == 'cpu')


# shared test-point count, reused across cases to hit the jax compilation cache
_N_TEST = 60


def _eval_test_points(n_test: int = _N_TEST) -> UInt8[Array, 'p {n_test}']:
    """Generate quantized test points compatible with `simple_init`'s data."""
    return simple_data(P, n_test).x


def _make_mesh(axes: dict[str, int]) -> Mesh:
    """Build an auto-mode mesh from an ``{axis_name: size}`` mapping."""
    return make_mesh(
        tuple(axes.values()),
        tuple(axes),
        axis_types=(AxisType.Auto,) * len(axes),
        devices=get_default_devices(),
    )


class TestEvaluateTrace:
    """Test test-point batching and sharding in `mcmcloop.evaluate_trace`."""

    @pytest.fixture(params=[None, 4], scope='class')
    def num_chains(self, request: FixtureRequest) -> int | None:
        """Return number of chains."""
        return request.param

    @pytest.fixture(params=[None, 3], scope='class')
    def k(self, request: FixtureRequest) -> int | None:
        """Return number of outcomes."""
        return request.param

    def _trace(
        self, keys: split, num_chains: int | None, k: int | None, mesh: Mesh | None
    ) -> MainTrace:
        state = simple_init(k=k, num_chains=num_chains, mesh=mesh)
        with debug_key_reuse(False):
            return run_mcmc(keys.pop(), state, 5, n_burn=2).main_trace

    def _assert_modes_match(
        self, keys: split, num_chains: int | None, k: int | None, mesh: Mesh | None
    ) -> None:
        """Check the three `test_points` modes agree, and check output sharding."""
        trace = self._trace(keys, num_chains, k, mesh)
        X = _eval_test_points()

        base = evaluate_trace(X, trace, test_points='none')
        auto = evaluate_trace(X, trace, test_points='autobatch')
        assert_close_matrices(auto, base, rtol=1e-5, reduce_rank=True)

        if mesh is not None and 'data' in mesh.axis_names:
            X = device_put(X, NamedSharding(mesh, PartitionSpec(None, 'data')))
        shrd = evaluate_trace(X, trace, test_points='shard_and_autobatch')
        assert_close_matrices(shrd, base, rtol=1e-5, reduce_rank=True)

        # the output `n` axis must be sharded over 'data' when there is one;
        # this assumes the chain axis is leading, so `n` is the last axis
        if mesh is not None and 'data' in mesh.axis_names:
            shard_shape = shrd.sharding.shard_shape(shrd.shape)
            assert shard_shape[-1] == _N_TEST // mesh.shape['data']

    def test_no_mesh(self, keys: split, num_chains: int | None, k: int | None) -> None:
        """Modes agree with no mesh (autobatch with no sharding)."""
        self._assert_modes_match(keys, num_chains, k, None)

    def test_data_mesh(
        self, keys: split, num_chains: int | None, k: int | None
    ) -> None:
        """Modes agree with a data-sharding mesh."""
        if get_device_count() < 2:  # pragma: no cover, too few devices
            pytest.skip('need at least 2 devices')
        self._assert_modes_match(keys, num_chains, k, _make_mesh({'data': 2}))

    def test_chains_and_data_mesh(
        self, keys: split, num_chains: int | None, k: int | None
    ) -> None:
        """Modes agree with a mesh sharding both chains and data."""
        if num_chains is None:
            pytest.skip('no chains to shard')
        if get_device_count() < 4:  # pragma: no cover, too few devices
            pytest.skip('need at least 4 devices')
        mesh = _make_mesh({'chains': 2, 'data': 2})
        self._assert_modes_match(keys, num_chains, k, mesh)

    def test_shard_fallback_without_data_axis(self, keys: split) -> None:
        """`shard_and_autobatch` without a 'data' mesh axis falls back to batching."""
        if get_device_count() < 2:  # pragma: no cover, too few devices
            pytest.skip('need at least 2 devices')
        mesh = _make_mesh({'chains': 2})
        trace = self._trace(keys, 4, None, mesh)
        X = _eval_test_points()
        base = evaluate_trace(X, trace, test_points='none')
        shrd = evaluate_trace(X, trace, test_points='shard_and_autobatch')
        assert_close_matrices(shrd, base, rtol=1e-5, reduce_rank=True)

    @pytest.mark.parametrize('mode', ['autobatch', 'shard_and_autobatch'])
    def test_low_budget_loops_and_warns(
        self, keys: split, mode: Literal['autobatch', 'shard_and_autobatch']
    ) -> None:
        """An absurdly low budget forces every loop to run and stays correct.

        The test points cannot be reduced below one element, so the innermost
        tree autobatch can't honor the limit and warns; catching that warning
        checks the whole batching stack end-to-end.
        """
        sharded = mode == 'shard_and_autobatch'
        if sharded and get_device_count() < 2:  # pragma: no cover, too few devices
            pytest.skip('need at least 2 devices')
        mesh = _make_mesh({'data': 2}) if sharded else None

        trace = self._trace(keys, None, None, mesh)
        X = _eval_test_points()
        base = evaluate_trace(X, trace, test_points='none')

        if mesh is not None:
            X = device_put(X, NamedSharding(mesh, PartitionSpec(None, 'data')))
        with pytest.warns(UserWarning, match='max_io_nbytes'):
            looped = evaluate_trace(X, trace, test_points=mode, max_io_nbytes=1)
        assert_close_matrices(looped, base, rtol=1e-5)

    def test_feasible_budget_does_not_warn(self, keys: split) -> None:
        """A budget that requires all the loops, but can be respected, is silent."""
        trace = self._trace(keys, 4, None, None)
        X = _eval_test_points()
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            evaluate_trace(X, trace, test_points='autobatch', max_io_nbytes=1000)
