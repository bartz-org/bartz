# bartz/tests/util.py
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

"""Functions intended to be shared across the test suite."""

import math
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from functools import partial
from importlib.metadata import version
from operator import ge, le
from os import getpid, kill
from signal import SIGINT, signal
from threading import Event, Thread
from time import monotonic
from types import FrameType
from typing import Any, Generic, TypeVar

import jax
import numpy as np
import pytest
from equinox import EquinoxRuntimeError
from jax import jit, lax, random, tree
from jax import numpy as jnp
from jax.scipy.special import logit
from jaxtyping import Array, Float, Float32, Shaped, UInt
from jaxtyping import ArrayLike as JaxArrayLike
from numpy.testing import assert_allclose as _np_assert_allclose  # noqa: TID251
from numpy.testing import assert_array_equal as _np_assert_array_equal  # noqa: TID251
from numpy.typing import ArrayLike
from packaging.version import Version
from scipy import linalg, stats

from bartz import Bart
from bartz._jaxext import get_default_device, jaxtyping_disabled, minimal_unsigned_dtype  # noqa: F401
from bartz.debug._traceconv import compress_leaf_tree
from bartz.grove import TreesTrace, check_trace, describe_error, is_leaf_used

_T = TypeVar('_T')

# WORKAROUND(equinox<0.13.3): with jax>=0.8, an `error_if` failing on jax's
# fast dispatch path (any call after the first) raises a bare `ValueError`
if Version(version('equinox')) < Version('0.13.3'):
    EQX_RUNTIME_ERRORS = (EquinoxRuntimeError, ValueError)
else:
    EQX_RUNTIME_ERRORS = (EquinoxRuntimeError,)


def nnone(x: _T | None) -> _T:
    """Return `x`, asserting it is not None, narrowing away the `None` for typing."""
    assert x is not None
    return x


def skip_empty_shard_map_bug(condition: object) -> None:
    """Skip if `condition`, which means a zero-size input reaches a `shard_map`."""
    # WORKAROUND(jax<=0.11.2): jax 0.11.2 segfaults compiling a shard_map with
    # a zero-size input
    if jax.__version_info__ == (0, 11, 2) and condition:
        pytest.skip('jax 0.11.2 segfaults on shard_map with zero-size inputs')


def manual_tree(
    leaf: list[list[float]],
    var: list[list[int]],
    split: list[list[int]],
    /,
    *,
    ignore_errors: Sequence[str] = (),
) -> TreesTrace:
    """Facilitate the hardcoded definition of tree heaps."""
    assert len(leaf) == len(var) + 1 == len(split) + 1

    def check_powers_of_2(seq: list[list]) -> bool:
        """Check if the lengths of the lists in `seq` are powers of 2."""
        return all(len(x) == 2**i for i, x in enumerate(seq))

    check_powers_of_2(leaf)
    check_powers_of_2(var)
    check_powers_of_2(split)

    leaf_tree = jnp.concatenate([jnp.zeros(1), *map(jnp.array, leaf)])
    var_tree = jnp.concatenate([jnp.zeros(1, int), *map(jnp.array, var)])
    split_tree = jnp.concatenate([jnp.zeros(1, int), *map(jnp.array, split)])

    # cast the heaps to the unsigned dtypes the annotations require before
    # building the `TreesTrace` (its `__init__` is runtime type-checked)
    p = jnp.max(var_tree).item() + 1
    var_type = minimal_unsigned_dtype(p - 1)
    split_type = minimal_unsigned_dtype(jnp.max(split_tree).item())
    max_split = jnp.full(p, jnp.max(split_tree), split_type)
    split_tree = split_tree.astype(split_type)
    tree = TreesTrace(
        leaf_tree=compress_leaf_tree(split_tree, leaf_tree),
        var_tree=var_tree.astype(var_type),
        split_tree=split_tree,
    )

    error = check_trace(tree, max_split)
    descr = describe_error(error)
    bad = any(d not in ignore_errors for d in descr)
    assert not bad, descr

    return tree


def condf(array: Shaped[ArrayLike, '...'], on_f32_or_int: _T, on_f16: _T) -> _T:
    """Select `on_f16` if `array` is float16, else `on_f32_or_int`.

    Pass the array whose precision governs the comparison: usually a leaf tree,
    or---for a float32 quantity that carries reduced precision because it derives
    from the leaves (e.g. a prediction)---the leaf tree itself rather than the
    derived array. This avoids baking float16-specific tolerances into the
    tests: when the leaf storage dtype reverts to float32, `on_f32_or_int` is
    selected. Bool counts as integer; other dtypes are rejected.
    """
    dtype = jnp.asarray(array).dtype
    assert dtype in (jnp.float16, jnp.float32, jnp.bool_) or jnp.issubdtype(
        dtype, jnp.integer
    ), dtype
    return on_f16 if dtype == jnp.float16 else on_f32_or_int


def condp(array: Shaped[Array, '...'], on_cpu: _T, on_gpu: _T) -> _T:
    """Select `on_cpu` if `array` is on cpu, else `on_gpu`.

    Compose with `condf` for tolerances that depend on both platform and leaf
    precision, e.g., ``condp(x, 0, condf(leaf_tree, 1e-5, 1e-3))``.
    """
    return on_cpu if array.platform() == 'cpu' else on_gpu


def rerun_on_gpu(*_: object) -> bool:
    """Rerun filter for `pytest.mark.flaky` that retries a test only on gpu.

    Use it for tests made flaky by gpu nondeterminism; on cpu they are
    reproducible, so retrying there would only hide intermittent failures.
    """
    return get_default_device().platform == 'gpu'


class RerunFresh(Generic[_T]):
    """Share a costly fixture value across tests, but rebuild it when a test is rerun.

    Reruns of flaky tests set up the function-scoped fixtures again, but reuse
    the wider-scoped ones, so a shared value that caused the failure would make
    every rerun fail the same way. Return this from a wide-scoped fixture, and
    serve the value from a function-scoped fixture with `get`.

    Parameters
    ----------
    make
        Build the value given the attempt number, see the `attempt` fixture: 0
        for the shared value, and the number of the rerun otherwise, to draw an
        independent value on each rerun.
    """

    def __init__(self, make: Callable[[int], _T]) -> None:
        self._make = make
        self._shared = make(0)

    def get(self, attempt: int) -> _T:
        """Return the shared value on a test's first attempt, a new one on reruns."""
        if attempt == 0:
            return self._shared
        else:
            return self._make(attempt)


@partial(jit, static_argnums=1)
def chain_deviation_norms(
    x: Shaped[Array, '*shape'], chain_axis: int
) -> tuple[Float32[Array, ''], Float32[Array, '']]:
    """Return the norms needed to check that the chains in `x` differ.

    The comparison term is the mean over the chains, broadcast back to the shape
    of `x`. The norms are computed on device and without materializing the
    broadcast because the trace leaves reach ~1 GB, and copying them around to
    reduce them to two scalars costs several times as much.

    Parameters
    ----------
    x
        An array with a chain axis.
    chain_axis
        The index of the chain axis.

    Returns
    -------
    dev_norm : Float32[Array, '']
        The norm of the deviation of `x` from its mean over the chains.
    ref_norm : Float32[Array, '']
        The norm of the broadcast mean.
    """
    # widen so a reduced-precision leaf (e.g. float16 leaf_tree) and its mean
    # share a dtype
    x = x.astype(jnp.float32)
    mean = x.mean(chain_axis, keepdims=True)
    dev_norm = jnp.linalg.norm(x - mean)
    # broadcasting the mean over the chain axis repeats it, which multiplies the
    # sum of squares by the number of chains
    ref_norm = math.sqrt(x.shape[chain_axis]) * jnp.linalg.norm(mean)
    return dev_norm, ref_norm


ONES_NORMS = {
    None: lambda n, m: math.sqrt(n * m),
    2: lambda n, m: math.sqrt(n * m),
    'fro': lambda n, m: math.sqrt(n * m),
    'nuc': lambda n, m: math.sqrt(n * m),
    1: lambda n, _: n,
    math.inf: lambda _, m: m,
}


def ones_norm(shape: tuple[int, ...], ord: int | float | str | None) -> float:  # noqa: A002
    """Compute the norm of an all-ones matrix, treating vectors as columns."""
    n, m, *_ = (*shape, 1, 1)
    assert len(shape) <= 2
    return ONES_NORMS[ord](n, m)


def assert_close_matrices(
    actual: Shaped[ArrayLike, '*shape'],
    desired: Shaped[ArrayLike, '*shape'],
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    tozero: bool = False,
    negate: bool = False,
    ord: int | float | str | None = 2,  # noqa: A002
    err_msg: str = '',
    reduce_rank: bool = False,
) -> None:
    """
    Check if two matrices are similar.

    Parameters
    ----------
    actual
    desired
        The two matrices to be compared. Must be scalars, vectors, or 2d arrays.
        Scalars and vectors are intepreted as 1x1 and Nx1 matrices, but the two
        arrays must have the same shape and dtype beforehand.
    rtol
    atol
        Relative and absolute tolerances for the comparison. The closeness
        condition is:

            ||actual - desired|| <= atol * ||1|| + rtol * ||desired||,

        where the norm is the matrix 2-norm, i.e., the maximum (in absolute
        value) singular value, and 1 is the all-ones matrix. So a constant
        error is at the threshold when it is equal to `atol`.
    tozero
        If True, use the following codition instead:

            ||actual|| <= atol * ||1|| + rtol * ||desired||

        So `actual` is compared to zero, and `desired` is only used as a
        reference to set the threshold.
    negate
        If True, invert the inequality, replacing <= with >=. This makes the
        function check the two matrices are different instead of similar.
    ord
        Passed to `numpy.linalg.norm` to specify the matrix norm to use, the
        default is 2 which differs from numpy.
    err_msg
        Prefix prepended to the error message (without adding newlines).
    reduce_rank
        If True, reduce the input arrays to 2d by collapsing leading dimensions.

    Notes
    -----
    Inputs are upcast to float64 before computing the norm, so reduced-precision
    dtypes (e.g. float16, which the norm rejects) and booleans are supported.
    """
    actual = np.asarray(actual)
    desired = np.asarray(desired)

    assert actual.shape == desired.shape
    assert actual.dtype == desired.dtype

    actual = np.asarray(actual, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)

    if actual.size > 0:
        actual = np.atleast_1d(actual)
        desired = np.atleast_1d(desired)

        if actual.ndim > 2 and reduce_rank:
            n = actual.shape[-1]
            actual = actual.reshape(-1, n)
            desired = desired.reshape(-1, n)

        expr = 'actual' if tozero else 'actual - desired'
        dnorm = linalg.norm(desired, ord)
        adnorm = linalg.norm(eval(expr), ord)  # noqa: S307, expr is a literal

        assert_close_matrices_given_norms(
            adnorm,
            dnorm,
            shape=desired.shape,
            rtol=rtol,
            atol=atol,
            tozero=tozero,
            negate=negate,
            ord=ord,
            err_msg=err_msg,
        )


def assert_close_matrices_given_norms(
    adnorm: float,
    dnorm: float,
    *,
    shape: tuple[int, ...],
    rtol: float = 0.0,
    atol: float = 0.0,
    tozero: bool = False,
    negate: bool = False,
    ord: int | float | str | None = 2,  # noqa: A002
    err_msg: str = '',
) -> None:
    """
    Check the norms of two matrices satisfy the `assert_close_matrices` condition.

    Use this instead of `assert_close_matrices` when computing the norms as it
    does would use too much memory, e.g., on multi-GB arrays, where materializing
    the difference and upcasting it to float64 costs many times the input.

    Parameters
    ----------
    adnorm
        The norm of ``actual - desired``, or of ``actual`` if `tozero`.
    dnorm
        The norm of ``desired``.
    shape
        The shape of the compared matrices, used to scale `atol`.
    rtol
    atol
    tozero
    negate
    ord
    err_msg
        See `assert_close_matrices`.
    """
    if tozero:
        expr = 'actual'
        ref = 'zero'
    else:
        expr = 'actual - desired'
        ref = 'desired'

    if negate:
        cond = 'different'
        op = ge
    else:
        cond = 'close'
        op = le

    ratio = adnorm / dnorm if dnorm else np.nan
    onorm = ones_norm(shape, ord)

    msg = f"""{err_msg}\
matrices actual and {ref} are not {cond} enough in {ord}-norm
matrix shape: {shape}
norm(desired) = {dnorm:.2g}
norm({expr}) = {adnorm:.2g}
norm({expr}) / norm(1) = {adnorm / onorm if onorm else np.nan:.2g}  (atol = {atol:.2g})
ratio = {ratio:.2g}  (rtol = {rtol:.2g})"""

    assert op(adnorm, atol * onorm + rtol * dnorm), msg


def assert_different_matrices(
    *args: Shaped[ArrayLike, '*shape'], **kwargs: Any
) -> None:
    """Invoke `assert_close_matrices` with negate=True and default inf tolerance."""
    default_kwargs: dict = dict(rtol=np.inf, atol=np.inf)
    default_kwargs.update(kwargs)
    assert_close_matrices(*args, negate=True, **default_kwargs)


def assert_allclose(
    actual: Shaped[ArrayLike, '*shape'],
    desired: Shaped[ArrayLike, '*shape'],
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    allow_non_scalar: bool = False,
    **kwargs: Any,
) -> None:
    """Wrap `numpy.testing.assert_allclose` with zero default tolerances.

    By default, both `actual` and `desired` must be scalars or 0-d arrays;
    use `assert_close_matrices` for vectors/matrices/tensors. Pass
    ``allow_non_scalar=True`` to bypass this restriction.
    """
    actual_arr = np.asarray(actual)
    desired_arr = np.asarray(desired)
    if not allow_non_scalar and (actual_arr.size != 1 or desired_arr.size != 1):
        msg = (
            'assert_allclose requires scalar inputs; got shapes '
            f'{actual_arr.shape} and {desired_arr.shape}. Use '
            'assert_close_matrices for vectors/matrices/tensors, or '
            'pass allow_non_scalar=True to bypass.'
        )
        raise AssertionError(msg)
    _np_assert_allclose(actual_arr, desired_arr, rtol=rtol, atol=atol, **kwargs)


def assert_array_equal(
    actual: Shaped[ArrayLike, '*shape'],
    desired: Shaped[ArrayLike, '*shape'],
    *,
    strict: bool = True,
    **kwargs: Any,
) -> None:
    """Wrap `numpy.testing.assert_array_equal` with `strict=True` default."""
    _np_assert_array_equal(actual, desired, strict=strict, **kwargs)


_WIDEN = {jnp.dtype(jnp.float32): jnp.float64, jnp.dtype(jnp.int32): jnp.int64}


def to_64_bit(x: _T) -> _T:
    """Cast the float32/int32 jax arrays in a pytree to float64/int64."""

    def widen(a: object) -> object:
        if isinstance(a, Array) and a.dtype in _WIDEN:
            return a.astype(_WIDEN[a.dtype])
        else:
            return a

    with jax.enable_x64(True):
        return tree.map(widen, x)


@contextmanager
def raises_x64_enabled() -> Generator[None, None, None]:
    """Enable x64 and check bartz raises about it within the block."""
    with (
        jax.enable_x64(True),
        pytest.raises(RuntimeError, match='`jax_enable_x64` is set'),
    ):
        yield


class PeriodicSigintTimer:
    """Periodically send SIGINT (^C) to the main thread.

    Parameters
    ----------
    first_after
        Time in seconds to wait before sending the first SIGINT.
    interval
        Time in seconds between subsequent SIGINTs.
    """

    def __init__(self, *, first_after: float, interval: float) -> None:
        self.first_after = max(0.0, float(first_after))
        self.interval = max(0.001, float(interval))
        self.pid = getpid()
        self._stop = Event()
        self._thread: Thread | None = None
        self.sent = 0

    def _run(self) -> None:
        """Run the main loop of the timer."""
        t0 = monotonic()

        # Wait initial delay (cancellable)
        self._stop.wait(self.first_after)

        # Periodically send SIGINT until stopped
        while not self._stop.is_set():  # pragma: no branch
            kill(self.pid, SIGINT)
            self.sent += 1
            elapsed = monotonic() - t0
            print(f'[PeriodicSigintTimer] sent SIGINT #{self.sent} at t={elapsed:.2f}s')
            self._stop.wait(self.interval)

    def start(self) -> None:
        """Start the timer."""
        assert self._thread is None, 'Timer already started'
        self._thread = Thread(target=self._run, name='PeriodicSigintTimer', daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        """Stop the timer."""
        assert self._thread is not None, 'Timer not started'
        self._stop.set()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():  # pragma: no cover
            msg = '[PeriodicSigintTimer] failed to stop timer'
            raise RuntimeError(msg)
        print(f'[PeriodicSigintTimer] stopped after {self.sent} SIGINT(s)')


def call_with_periodic_sigint(
    func: Callable[[], object], *, first_after: float, interval: float
) -> None:
    """Call `func` while periodically sending SIGINT to the main thread.

    SIGINT raises `KeyboardInterrupt` only while `func` is running. Afterwards
    it is ignored, so a late ^C can not skip stopping the timer.
    """

    def body() -> None:
        func()

    def handler(_signum: int, frame: FrameType | None) -> None:
        while frame is not None:  # pragma: no branch
            if frame.f_code is body.__code__:
                raise KeyboardInterrupt
            frame = frame.f_back

    timer = PeriodicSigintTimer(first_after=first_after, interval=interval)
    prev_handler = signal(SIGINT, handler)
    try:
        timer.start()
        body()
    finally:
        if timer._thread is not None:
            timer.cancel()
        signal(SIGINT, prev_handler)


def clipped_logit(
    x: Shaped[JaxArrayLike, '*shape'], eps: float
) -> Shaped[Array, '*shape']:
    """Compute the logit of x, clipping x to [eps, 1-eps] to avoid infinities."""
    return logit(jnp.clip(x, eps, 1 - eps))


def int_seed(key: Shaped[Array, '...']) -> int:
    """Draw an integer random seed from a JAX random key."""
    return random.randint(key, (), 0, 2**31 - 1).item()


def rhat_rank(
    data: Shaped[ArrayLike, '...'],
    *,
    split: bool,
    chain_axis: int = 0,
    draw_axis: int = 1,
) -> Float[np.ndarray, ' *leading']:
    """Elementwise rank-normalized (split-)Rhat.

    Port of ``arviz_stats.rhat`` with ``method='rank'``, the rank-normalized
    folded split-Rhat of Vehtari et al. (2021),
    https://arxiv.org/abs/1903.08008. Vectorized over the leading shape.

    Parameters
    ----------
    data
        Array of MCMC draws with chains along ``chain_axis`` and draws along
        ``draw_axis``.
    split
        If True, split each chain in half along the draw axis before computing
        Rhat (the standard rank-normalized split-Rhat). If False, skip the
        split step and compute the rank-normalized Rhat on the chains as
        given.
    chain_axis
    draw_axis
        Axes of ``data`` indexing chains and draws. Default to the arviz
        ``(chain, draw, ...)`` layout.

    Returns
    -------
    Array with ``chain_axis`` and ``draw_axis`` of ``data`` removed; each entry is the rank-normalized (split-)Rhat over the corresponding (chain, draw) slice. NaNs in a slice propagate to ``nan`` in its Rhat.

    Raises
    ------
    ValueError
        If the chain dimension has fewer than 2 entries, or the draw dimension
        has fewer than 4 (with ``split=True``) or 2 (with ``split=False``).
    """
    ary = np.asarray(data, float)
    ary = np.moveaxis(ary, (chain_axis, draw_axis), (-2, -1))
    *_, n_chain, n_draw = ary.shape
    min_draw = 4 if split else 2
    if n_chain < 2 or n_draw < min_draw:
        msg = (
            f'need at least 2 chains and {min_draw} draws, got {n_chain} '
            f'chains and {n_draw} draws'
        )
        raise ValueError(msg)

    prepared = _split_chains_v(ary) if split else ary
    rhat_bulk = _rhat_v(_z_scale_v(prepared))
    folded = np.abs(prepared - np.median(prepared, axis=(-2, -1), keepdims=True))
    rhat_tail = _rhat_v(_z_scale_v(folded))
    return np.maximum(rhat_bulk, rhat_tail)


def _split_chains_v(
    ary: Float[np.ndarray, '*leading chain draw'],
) -> Float[np.ndarray, '*leading two_chain half_draw']:
    """Split each chain in half along the draw axis; stack along chain axis."""
    half = ary.shape[-1] // 2
    return np.concatenate([ary[..., :half], ary[..., -half:]], axis=-2)


def _z_scale_v(
    ary: Float[np.ndarray, '*leading chain draw'],
) -> Float[np.ndarray, '*leading chain draw']:
    """Rank-normalize jointly over the last two axes (chain, draw)."""
    flat = ary.reshape(*ary.shape[:-2], -1)
    rank = stats.rankdata(flat, method='average', axis=-1)
    z = stats.norm.ppf((rank - 3 / 8) / (rank.shape[-1] + 1 / 4))
    return z.reshape(ary.shape)


def _rhat_v(
    ary: Float[np.ndarray, '*leading chain draw'],
) -> Float[np.ndarray, ' *leading']:
    """Classic Gelman-Rubin Rhat reducing the last two ``(chain, draw)`` axes."""
    n = ary.shape[-1]
    chain_mean = ary.mean(axis=-1)
    chain_var = ary.var(axis=-1, ddof=1)
    between = n * chain_mean.var(axis=-1, ddof=1)
    within = chain_var.mean(axis=-1)
    return np.sqrt((between / within + n - 1) / n)


def sum_trees_prior_cov_inv_conditional_mean(
    bart: Bart,
) -> tuple[
    Float32[Array, ' samples'] | Float32[Array, 'samples k k'],
    Float32[Array, ' samples'] | Float32[Array, 'samples k k'],
]:
    """Return the sampled sum of trees prior precision and the mean of its full conditional.

    Each saved precision is drawn from ``Wishart(nu + L, (R + m S)^-1)``, with
    ``L`` and ``S`` the count and scatter of the leaves saved with it, whose
    precision is the one of the sum times the number of trees ``m``, so its
    conditional mean is ``(nu + L) (R + m S)^-1``. Chains and samples are
    flattened into a single axis.
    """
    forest = bart._mcmc_state.forest
    prior = forest.sum_trees_prior_cov_inv
    kshape = forest.leaf_unit.shape

    trace = bart._main_trace
    prec = trace.sum_trees_prior_cov_inv
    split_tree = trace.split_tree
    leaf_tree = trace.leaf_tree
    *_, num_trees, half = split_tree.shape

    def conditional_mean(
        split_tree: UInt[Array, 'num_trees max_num_leaves'],
        leaf_tree: Float[Array, 'num_trees k max_num_leaves'],
    ) -> Float32[Array, 'k k']:
        is_leaf = is_leaf_used(split_tree)
        leaves = forest.leaf_unit.reshape(-1, 1) * leaf_tree
        scatter = num_trees * jnp.einsum('tan,tbn,tn->ab', leaves, leaves, is_leaf)
        rate = nnone(prior.rate).reshape(scatter.shape)
        return (nnone(prior.nu) + is_leaf.sum()) * jnp.linalg.inv(rate + scatter)

    # batched to avoid materializing the float32 leaves of the whole trace
    cond_mean = lax.map(
        lambda args: conditional_mean(*args),
        (
            split_tree.reshape(-1, num_trees, half),
            leaf_tree.reshape(-1, num_trees, math.prod(kshape), half),
        ),
        batch_size=100,
    )

    shape = (-1, *kshape, *kshape)
    return prec.reshape(shape), cond_mean.reshape(shape)
