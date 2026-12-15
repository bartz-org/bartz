# bartz/tests/conftest.py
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

"""Pytest configuration."""

import os
import sys
from collections import Counter
from contextlib import nullcontext
from datetime import UTC, datetime
from importlib.metadata import version
from importlib.util import cache_from_source
from pathlib import Path
from re import fullmatch
from types import CodeType

import jax
import numpy as np
import pytest
from jax import config, random
from jaxtyping import install_import_hook
from packaging.version import Version


def patch_jaxtyping_import_hook() -> None:
    """Adapt the jaxtyping import hook to Python 3.15 importlib signatures."""
    from jaxtyping import _import_hook  # noqa: PLC0415  # private, import only if patching

    def compat_cache_from_source(
        path: str, _debug_override: bool | None = None, *, optimization: str
    ) -> str:
        return cache_from_source(path, optimization=optimization)

    loader = _import_hook._JaxtypingLoader
    source_to_code = loader.source_to_code

    def compat_source_to_code(
        self: _import_hook._JaxtypingLoader,
        data: bytes,
        path: str,
        _fullname: str | None = None,
        *,
        _optimize: int = -1,
    ) -> CodeType:
        return source_to_code(self, data, path, _optimize=_optimize)

    _import_hook.cache_from_source = compat_cache_from_source  # ty: ignore[invalid-assignment]
    loader.source_to_code = compat_source_to_code


# WORKAROUND(jaxtyping<=0.3.11): Python 3.15 dropped the `debug_override`
# argument of `cache_from_source` and passes `fullname` to `source_to_code`,
# which the jaxtyping import hook does not expect
if sys.version_info >= (3, 15) and Version(version('jaxtyping')) <= Version('0.3.11'):
    patch_jaxtyping_import_hook()

# Turn on runtime type checking of the whole library for the test suite. This is
# done here, before the first `bartz` import, rather than via the jaxtyping
# pytest plugin's `--jaxtyping-packages` option, because that option is not
# honored when set through `addopts` in `pyproject.toml` (the plugin reads it
# too early to see the ini config). The hook stays installed for the session.
install_import_hook('bartz', 'beartype.beartype')

from bartz._jaxext import get_default_device, get_device_count, split

INVASIVE_DEBUG_CHECKS = False
if INVASIVE_DEBUG_CHECKS:  # pragma: no cover, opt-in debug checks
    # these make the tests 10% slower, disable buffer donation, and yield some
    # false positive, so we don't keep them on by default
    config.update('jax_debug_key_reuse', True)
    config.update('jax_debug_nans', True)
    config.update('jax_debug_infs', True)

    # enable logging arrays destroyed by the gc, generates a LOT of noise because type
    # checking creates reference loops
    config.update('jax_array_garbage_collection_guard', 'log')

config.update('jax_legacy_prng_key', 'error')

config.update('jax_explicit_x64_dtypes', 'error')

# WORKAROUND(jax<0.8.2): jax_check_static_indices config option added in 0.8.2
if jax.__version_info__ >= (0, 8, 2):
    config.update('jax_check_static_indices', True)

# WORKAROUND(jax<0.9.1): jax_allow_f16_reductions config option added in 0.9.1
if jax.__version_info__ >= (0, 9, 1):
    config.update('jax_allow_f16_reductions', False)

# enable compilation cache, in a directory specific to the python and jax
# versions because jax chokes on a cache written by a different version
major, minor, *_ = sys.version_info
cache_dir = Path(f'config/jax_cache/py{major}.{minor}-jax{jax.__version__}')
config.update('jax_compilation_cache_dir', str(cache_dir))
config.update('jax_persistent_cache_min_entry_size_bytes', -1)
config.update('jax_persistent_cache_min_compile_time_secs', 0)

# timestamp the use of the cache for `prune_cache` in config/modal_tests.py,
# through a rename so the file is never seen half-written
cache_dir.mkdir(parents=True, exist_ok=True)
partial = cache_dir / f'last-used.{os.getpid()}'
partial.write_text(datetime.now(UTC).isoformat())
partial.replace(cache_dir / 'last-used')

_ATTEMPTS: Counter[str] = Counter()


@pytest.fixture
def attempt(request: pytest.FixtureRequest) -> int:
    """
    Return 0 on the first run of the test case, and 1, 2, ... on its reruns.

    Reruns of flaky tests set up the function-scoped fixtures again, so this
    counts the runs of each test case. Use it to draw a new case on a rerun.
    """
    nodeid = request.node.nodeid
    count = _ATTEMPTS[nodeid]
    _ATTEMPTS[nodeid] += 1
    return count


@pytest.fixture
def keys(request: pytest.FixtureRequest) -> split:
    """
    Return a deterministic per-test-case list of jax random keys.

    To use a key, do `keys.pop()`. If consumed this way, this list of keys can
    be safely used by multiple fixtures involved in the test case.
    """
    nodeid = request.node.nodeid
    # exclude xdist_group suffixes because they are active only under xdist
    match = fullmatch(r'(.+?\.py::.+?(\[.+?\])?)(@.+)?', nodeid)
    assert match is not None
    nodeid = match.group(1)
    seed = np.array([nodeid], np.bytes_).view(np.uint8)
    rng = np.random.default_rng(seed)
    seed = np.array(rng.bytes(4)).view(np.uint32)
    key = random.key(seed)
    return split(key, 128)


@pytest.fixture
def keys_per_attempt(keys: split, attempt: int) -> split:
    """Like `keys`, but different on each rerun of a flaky test, see `attempt`."""
    return split(random.fold_in(keys.pop(), attempt), 128)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add custom command line options."""
    parser.addoption(
        '--platform',
        choices=['cpu', 'gpu', 'auto'],
        default='auto',
        help='JAX platform to use: cpu, gpu, or auto (default: auto)',
    )
    parser.addoption(
        '--num-cpu-devices',
        type=int,
        default=10,
        help='Number of virtual jax cpu devices to create (default: 10)',
    )
    parser.addoption(
        '--clear-caches-every',
        type=int,
        default=50,
        help='Number of tests between calls to `jax.clear_caches()`, 0 to never '
        'call it (default: 50)',
    )


class CacheClearer:
    """Drop jax's compilation caches every `period` tests.

    Each compiled program jax keeps cached holds on to its xla metadata, about
    1.4 MB, and the suite compiles tens of thousands of them, so without this
    the session accumulates more than 10 GB. If the on-disk compilation cache
    is active, resetting the in-memory cache costs little in running time.
    """

    def __init__(self, period: int) -> None:
        self.period = period
        self.count = 0

    @pytest.hookimpl(trylast=True)  # after the fixtures have been finalized
    def pytest_runtest_teardown(self) -> None:
        """Count the test and clear the caches when the period has elapsed."""
        self.count += 1
        if self.count >= self.period:
            self.count = 0
            jax.clear_caches()


def pytest_configure(config: pytest.Config) -> None:
    """Set up the periodic clearing of the jax caches."""
    period = config.getoption('--clear-caches-every')
    if period:
        config.pluginmanager.register(CacheClearer(period))


def pytest_sessionstart(session: pytest.Session) -> None:
    """Customizable jax setup."""
    setup_jax_num_cpu_devices(session)
    setup_jax_platform(session)


def setup_jax_num_cpu_devices(session: pytest.Session) -> None:
    """Configure the number of virtual jax cpu devices."""
    num_cpu_devices = session.config.getoption('--num-cpu-devices')
    config.update('jax_num_cpu_devices', num_cpu_devices)


def setup_jax_platform(session: pytest.Session) -> None:
    """Configure, check, and log the default jax platform."""
    # Get the platform option
    platform = session.config.getoption('--platform')

    # Set the default JAX device if not auto
    if platform != 'auto':
        current_platform = get_default_device().platform
        if current_platform != platform:
            config.update('jax_default_device', jax.devices(platform)[0])
        assert get_default_device().platform == platform

    # Get the capture manager plugin
    capman = session.config.pluginmanager.get_plugin('capturemanager')

    # Suspend capturing temporarily
    if capman:
        ctx = capman.global_and_fixture_disabled()
    else:
        ctx = nullcontext()

    with ctx:
        dd = get_default_device()
        num_devices = get_device_count()
        print(f'jax default device: {dd.device_kind}, num devices: {num_devices}')
