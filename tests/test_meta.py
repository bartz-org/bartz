# bartz/tests/test_meta.py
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

"""Test properties of pytest itself or other utilities."""

from functools import partial
from types import SimpleNamespace

import numpy
import pytest
from jax import debug_nans, default_backend, device_get, device_put, jit, random
from jax import numpy as jnp
from jaxtyping import Array, Key, Shaped
from numpy.testing import assert_array_less

from bartz._jaxext import split
from tests import util
from tests.util import (
    assert_allclose,
    assert_array_equal,
    assert_close_matrices,
    condf,
    condp,
    rerun_on_gpu,
    rhat_rank,
)


def test_assert_allclose_rejects_non_scalars() -> None:
    """Check `assert_allclose` rejects non-scalar inputs by default."""
    with pytest.raises(AssertionError, match='requires scalar inputs'):
        assert_allclose(jnp.zeros(2), jnp.zeros(2))


@pytest.mark.parametrize(('platform', 'expected'), [('cpu', False), ('gpu', True)])
def test_rerun_on_gpu(
    platform: str, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the flaky rerun filter asks for a retry only on gpu."""
    monkeypatch.setattr(
        util, 'get_default_device', lambda: SimpleNamespace(platform=platform)
    )
    assert rerun_on_gpu(None, None, None, None) is expected


@pytest.mark.parametrize(
    ('dtype', 'expected'),
    [(jnp.float32, 32), (jnp.float16, 16), (jnp.uint8, 32), (jnp.bool_, 32)],
)
def test_condf(dtype: type, expected: int) -> None:
    """Check `condf` selects the float16 value only for float16."""
    assert condf(jnp.zeros((), dtype), 32, 16) == expected


def test_condf_rejects_other_floats() -> None:
    """Check `condf` rejects floats other than float16 and float32."""
    with pytest.raises(AssertionError, match='bfloat16'):
        condf(jnp.zeros((), jnp.bfloat16), 32, 16)


@pytest.mark.parametrize(('platform', 'expected'), [('cpu', 'c'), ('gpu', 'g')])
def test_condp(platform: str, expected: str) -> None:
    """Check `condp` selects the value by the platform of the array."""
    array = SimpleNamespace(platform=lambda: platform)
    assert condp(array, 'c', 'g') == expected  # ty: ignore[invalid-argument-type]


@pytest.fixture
def keys1(keys: split) -> split:
    """Pass-through the `keys` fixture."""
    return keys


@pytest.fixture
def keys2(keys: split) -> split:
    """Pass-through the `keys` fixture."""
    return keys


def test_random_keys_do_not_depend_on_fixture(keys1: split, keys2: split) -> None:
    """Check that the `keys` fixture is per-test-case, not per-fixture."""
    assert keys1 is keys2


def test_number_of_random_keys(keys: split) -> None:
    """Check the fixed number of available keys.

    This is here just as reference for the `test_random_keys_are_consumed` test
    below.
    """
    assert len(keys) == 128


@pytest.fixture
def consume_one_key(keys: split) -> Key[Array, '']:  # noqa: D103
    return keys.pop()


@pytest.fixture
def consume_another_key(keys: split) -> Key[Array, '']:  # noqa: D103
    return keys.pop()


def test_random_keys_are_consumed(
    consume_one_key: Key[Array, ''],  # noqa: ARG001
    consume_another_key: Key[Array, ''],  # noqa: ARG001
    keys: split,
) -> None:
    """Check that the random keys in `keys` can't be used more than once."""
    assert len(keys) == 126


class ForcedRerun(Exception):
    """Failure raised on purpose to make a flaky test rerun."""


def is_forced_rerun(err: tuple[type[BaseException], ...], *_: object) -> bool:
    """Rerun filter for `pytest.mark.flaky` that retries only `ForcedRerun`."""
    return issubclass(err[0], ForcedRerun)


ATTEMPT_KEYS: list[tuple[int, Shaped[Array, '...'], Shaped[Array, '...']]] = []


@pytest.mark.flaky(max_runs=3, rerun_filter=is_forced_rerun)
def test_keys_per_attempt(keys_per_attempt: split, keys: split, attempt: int) -> None:
    """Check `keys_per_attempt` changes on each rerun, while `keys` does not.

    The test fails on purpose on its first two attempts to get rerun.
    """
    ATTEMPT_KEYS.append(
        (attempt, random.key_data(keys.pop()), random.key_data(keys_per_attempt.pop()))
    )
    if attempt < 2:
        raise ForcedRerun

    attempts, same, different = zip(*ATTEMPT_KEYS, strict=True)
    assert attempts == (0, 1, 2)
    for k in same[1:]:
        assert_array_equal(k, same[0])
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert not numpy.array_equal(different[i], different[j])


class TestJaxNoCopyBehavior:
    """Check whether jax makes actual copies of arrays in various conditions."""

    def test_unconditional_buffer_donation(self) -> None:
        """Test jax donates buffers even if they are small."""
        # donation disabled under debug_nans, see jax/issues/#33949
        with debug_nans(False):
            # check buffer donation works unconditionally
            x = jnp.arange(100)
            xp = x.unsafe_buffer_pointer()

            @partial(jit, donate_argnums=(0,))
            def noop(x: Shaped[Array, '*shape']) -> Shaped[Array, '*shape']:
                return x

            y = noop(x)
            yp = y.unsafe_buffer_pointer()

            assert xp == yp
            with pytest.raises(RuntimeError, match=r'delete'):
                x[0]

    def test_jnp_array_copy_no_jit(self) -> None:
        """Test jnp.array makes copies outside jitted functions."""
        y = jnp.arange(100)
        yp = y.unsafe_buffer_pointer()

        z = jnp.array(y)
        zp = z.unsafe_buffer_pointer()

        assert zp != yp

    def test_jnp_array_no_copy_jit(self) -> None:
        """Check jnp.array does not make copies within jit."""
        # donation disabled under debug_nans, see jax/issues/#33949
        with debug_nans(False):
            y = jnp.arange(100)
            yp = y.unsafe_buffer_pointer()

            @partial(jit, donate_argnums=(0,))
            def array(x: Shaped[Array, '*shape']) -> Shaped[Array, '*shape']:
                return jnp.array(x)

            q = array(y)
            qp = q.unsafe_buffer_pointer()

            assert qp == yp

    def test_numpy_conversion_no_copy(self) -> None:
        """Check `numpy.asanyarray` views the buffer of a jax array on cpu."""
        x = jnp.arange(100)
        if x.platform() != 'cpu':  # pragma: no cover, gpu-only
            pytest.skip('a non-cpu array must be copied to host memory')
        y = numpy.asanyarray(x)
        assert y.ctypes.data == x.unsafe_buffer_pointer()

    def test_device_get_no_copy(self) -> None:
        """Check `jax.device_get` views the buffers of a tree of jax arrays on cpu."""
        x = jnp.arange(100)
        if x.platform() != 'cpu':  # pragma: no cover, gpu-only
            pytest.skip('a non-cpu array must be copied to host memory')
        y = device_get(dict(x=x))['x']
        assert y.ctypes.data == x.unsafe_buffer_pointer()

    def test_device_put_no_copy(self) -> None:
        """Check `jax.device_put` wraps a 64-byte aligned numpy array on cpu."""
        if default_backend() != 'cpu':  # pragma: no cover, gpu-only
            pytest.skip('a non-cpu array must be copied to device memory')
        buffer = numpy.empty(100 + 64, numpy.uint8)
        offset = -buffer.ctypes.data % 64
        x = buffer[offset : offset + 100]
        y = device_put(x)
        assert y.unsafe_buffer_pointer() == x.ctypes.data


@pytest.mark.parametrize('dt_exp', [jnp.float16, jnp.float32, jnp.int32])
@pytest.mark.parametrize('dt_base', [float, int])
def test_exact_power_of_2(dt_exp: jnp.dtype, dt_base: type[int] | type[float]) -> None:
    """Check that `2 ** jax_array` is exact."""
    x = dt_base(2) ** jnp.arange(100, dtype=dt_exp)
    assert_array_equal(x, jnp.round(x))


@pytest.mark.parametrize('split', [True, False])
def test_rhat_rank(keys: split, split: bool) -> None:
    """Test the rank-normalized (split-)Rhat port from arviz_stats."""
    chains, divergent_chains = random.normal(keys.pop(), (2, 2, 1000, 10))
    mean_offset = 10 * jnp.arange(len(chains))
    divergent_chains += mean_offset[:, None, None]
    rhat = rhat_rank(chains, split=split)
    rhat_divergent = rhat_rank(divergent_chains, split=split)
    assert rhat.shape == (10,)
    assert rhat_divergent.shape == (10,)
    assert_array_less(rhat, 1.01)
    assert_array_less(1.3, rhat_divergent)


@pytest.mark.parametrize('split', [True, False])
def test_rhat_rank_axes(keys: split, split: bool) -> None:
    """Test ``rhat_rank`` honors ``chain_axis`` and ``draw_axis``."""
    chains = random.normal(keys.pop(), (2, 1000, 5))
    reference = rhat_rank(chains, split=split)
    transposed = jnp.moveaxis(chains, (0, 1), (2, 0))
    relocated = rhat_rank(transposed, split=split, chain_axis=2, draw_axis=0)
    assert_close_matrices(relocated, reference, rtol=1e-12)


def test_rhat_rank_shape_errors() -> None:
    """Test ``rhat_rank`` rejects undersized chain/draw dimensions."""
    with pytest.raises(ValueError, match='2 chains'):
        rhat_rank(jnp.zeros((1, 200)), split=True)
    with pytest.raises(ValueError, match='4 draws'):
        rhat_rank(jnp.zeros((2, 3)), split=True)
    with pytest.raises(ValueError, match='2 chains'):
        rhat_rank(jnp.zeros((1, 200)), split=False)
    with pytest.raises(ValueError, match='2 draws'):
        rhat_rank(jnp.zeros((2, 1)), split=False)
