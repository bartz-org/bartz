# bartz/benchmarks/speed.py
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

"""Measure the speed of the MCMC and its interfaces."""

import math
import sys
from collections.abc import Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import partial
from importlib import metadata  # not `version`: asv would read it as an attribute
from inspect import signature
from io import StringIO
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, TypeAlias

from equinox import Module, error_if, field
from jax import (
    Device,
    ShapeDtypeStruct,
    block_until_ready,
    clear_caches,
    debug,
    ensure_compile_time_eval,
    eval_shape,
    random,
    tree,
)
from jax import numpy as jnp
from jax.errors import JaxRuntimeError
from jax.sharding import Mesh
from jax.stages import Compiled
from jaxtyping import Array, Integer, Key, PyTree, Shaped
from packaging.version import Version

from bartz import mcmcloop, mcmcstep
from bartz.mcmcloop import run_mcmc
from benchmarks.latest_bartz._jaxext import get_device_count, jit, split

if TYPE_CHECKING:
    from bartz.mcmcstep import State
else:
    try:
        from bartz.mcmcstep import State
    except ImportError:
        # WORKAROUND(bartz<0.6.0): old versions use a dictionary for the mcmc state
        State = dict

if TYPE_CHECKING:
    from bartz.mcmcstep import Wishart
else:
    try:
        from bartz.mcmcstep import Wishart
    except ImportError:
        # WORKAROUND(bartz<0.11.0): the Wishart wrapper bundling the error
        # covariance prior was added in 0.11.0. A dict carries the parameters
        # until simple_init unpacks them by item access for older versions;
        # unlike a typed stand-in it errors loudly if passed to bartz by mistake.
        Wishart = dict

# WORKAROUND(bartz<0.12.0): the `Callback` Module base class was added in
# 0.12.0; before, `Callback` was missing (<0.7.0) or a `typing.Protocol`
# (0.7.0-0.11.x) that can't be used as a concrete base. Those versions accept
# any callable, so a `Module` subclass defining `__call__` works with them.
try:
    from bartz.mcmcloop import Callback
except ImportError:
    Callback: TypeAlias = Module
else:
    if not issubclass(Callback, Module):
        Callback: TypeAlias = Module

try:
    from bartz.BART import mc_gbart as gbart
except ImportError:
    # WORKAROUND(bartz<0.8.0): mc_gbart was introduced in 0.8.0; fall back to gbart
    from bartz.BART import gbart


def patch_make_mesh() -> None:
    """Let bartz 0.8.0-0.12.0 call `jax.make_mesh` with jax >= 0.11.1."""
    # WORKAROUND(bartz<0.12.1): these versions call `make_mesh(axis_shapes=...)`
    # in `bartz._interface`, but jax 0.11.1 renamed `axis_shapes` to
    # `axis_sizes`. The bound excludes the 0.12.1 dev builds, as some already
    # pass it positionally.
    bartz_version = Version(metadata.version('bartz'))
    old_bartz = Version('0.8.0') <= bartz_version < Version('0.12.1.dev0')
    new_jax = Version(metadata.version('jax')) >= Version('0.11.1')
    if old_bartz and new_jax:
        from bartz import _interface  # noqa: PLC0415

        make_mesh = _interface.make_mesh

        def make_mesh_compat(
            *args: Any, axis_shapes: tuple[int, ...], **kwargs: Any
        ) -> Mesh:
            return make_mesh(axis_shapes, *args, **kwargs)

        _interface.make_mesh = make_mesh_compat  # ty:ignore[invalid-assignment]


patch_make_mesh()

if TYPE_CHECKING:
    from bartz import Bart
else:
    try:
        from bartz import Bart
    except ImportError:
        Bart = None
    if Bart is None or 'n_save' not in signature(Bart).parameters:
        # WORKAROUND(bartz<0.10.0): `Bart` was added in 0.8.0 and took
        # ndpost/nskip until 0.10.0; emulate the subset used here with gbart,
        # which in 0.8.0-0.9.x just forwards to `Bart`.
        class Bart:
            """Emulate `Bart` with `gbart`."""

            def __init__(
                self,
                x_train: Shaped[Array, 'p n'],
                y_train: Shaped[Array, ' n'],
                *,
                rm_const: bool = True,
                num_trees: int = 200,
                n_save: int = 1000,
                n_burn: int = 1000,
                printevery: int | None = 100,
                num_chains: int | None = 4,
                num_chain_devices: int | None | Literal['auto'] = 'auto',
                devices: Sequence[Device] | None = None,
                seed: int | Key[Array, ''] = 0,
            ) -> None:
                bartz_version = Version(metadata.version('bartz'))
                if printevery is None and bartz_version < Version('0.6.0'):
                    # WORKAROUND(bartz<0.6.0): gbart can't disable logging
                    printevery = n_burn + n_save + 1
                params = signature(gbart).parameters
                kw: dict = dict(
                    ntree=num_trees,
                    ndpost=n_save * (num_chains or 1),
                    nskip=n_burn,
                    # the default binning of `Bart`
                    usequants=True,
                    numcut=255,
                    printevery=printevery,
                    seed=seed,
                )
                if 'rm_const' in params:
                    # WORKAROUND(bartz<0.8.0): in 0.7.0, the check of
                    # rm_const=False can't be traced, None skips it
                    kw = dict(kw, rm_const=rm_const or None)
                if 'mc_cores' in params:
                    bart_kwargs = {}
                    if num_chain_devices != 'auto':
                        bart_kwargs = dict(num_chain_devices=num_chain_devices)
                    if devices is not None:
                        bart_kwargs = dict(bart_kwargs, devices=devices)
                    kw = dict(kw, mc_cores=num_chains or 1, bart_kwargs=bart_kwargs)
                elif num_chains is not None:
                    # WORKAROUND(bartz<0.8.0): single chain on the default device
                    msg = 'multichain not supported'
                    raise NotImplementedError(msg)
                self.gbart = gbart(x_train, y_train, **kw)

            def predict(
                self,
                x_test: Shaped[Array, 'p m'],
                *,
                kind: Literal['mean', 'mean_samples'] = 'mean',
            ) -> Shaped[Array, ' m'] | Shaped[Array, 'ndpost m']:
                """Predict the latent mean at `x_test`."""
                samples = self.gbart.predict(x_test)
                match kind:
                    case 'mean':
                        return samples.mean(axis=0)
                    case 'mean_samples':
                        return samples
                    case _:
                        raise KeyError(kind)

            def block_until_ready(self) -> None:
                """Wait for the MCMC to finish."""
                if isinstance(self.gbart, Module):
                    block_until_ready(self.gbart)
                else:
                    # WORKAROUND(bartz<0.7.0): gbart was not an equinox Module
                    block_until_ready((self.gbart._mcmc_state, self.gbart._main_trace))


from bartz.mcmcstep import init, step
from benchmarks.latest_bartz.mcmcstep import make_p_nonterminal
from benchmarks.latest_bartz.testing import gen_data

# asv config
timeout = 120.0

# config
P = 100
N = 10000
NTREE = 50
NITERS = 10


Kind = Literal['plain', 'weights', 'binary', 'sparse', 'multivariate', 'variable_trees']


def get_default_platform() -> str:
    """Get the default JAX platform (cpu, gpu)."""
    with ensure_compile_time_eval():
        return jnp.zeros(0).platform()


def simple_init(  # noqa: C901, PLR0915
    p: int,
    n: int,
    num_trees: int,
    kind: Kind = 'plain',
    *,
    num_chains: int | None = None,
    mesh: dict[str, int] | Mesh | None = None,
    **kwargs: Any,
) -> State:
    """Glue code to support `mcmcstep.init` across API changes."""
    # generate data
    if kind == 'multivariate':
        k = 2
    else:
        k = None
    # q must be even and < p (< p // k for multivariate); the step timing does
    # not depend on the DGP, so clamp to a valid value for small p
    q = min(2, (p - 1 if k is None else p // k - 1))
    q -= q % 2
    data = gen_data(
        random.key(2026_06_07),
        n=n,
        p=p,
        k=k,
        q=q,
        lambda_=None if k is None else 0.5,
        sigma2_lin=1.0,
        sigma2_quad=1.0,
        sigma2_eps=1.0,
    ).quantize()

    # unit prior variance of the sum of trees
    sum_trees_prior_cov_inv = jnp.float32(1.0) * (1.0 if k is None else jnp.eye(k))
    kw: dict = dict(
        X=data.x,
        y=data.y,
        offset=0.0 if k is None else jnp.zeros(k),
        max_split=data.max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(5, 0.95, 2),
        sum_trees_prior_cov_inv=Wishart(
            nu=None, rate=None, value=sum_trees_prior_cov_inv
        ),
        error_cov_inv=Wishart(
            nu=2.0,
            rate=2.0 * (1.0 if k is None else jnp.eye(k)),
            # the value is the prior mean ``nu * rate^-1`` for these settings
            value=1.0 if k is None else jnp.eye(k),
        ),
        min_points_per_decision_node=10,
        num_chains=num_chains,
        mesh=mesh,
    )

    # adapt arguments for old versions
    sig = signature(init)
    if 'offset' not in sig.parameters:
        # WORKAROUND(bartz<0.6.0): offset was added to init in 0.6.0
        kw.pop('offset')
    if 'error_cov_inv' not in sig.parameters:
        # WORKAROUND(bartz<0.11.0): 0.11.0 folded error_cov_df/error_cov_scale
        # into a single error_cov_inv Wishart; older versions take them directly.
        wishart = kw.pop('error_cov_inv')
        kw['error_cov_df'] = wishart['nu']
        kw['error_cov_scale'] = wishart['rate']
    if 'sigma2_alpha' in sig.parameters:
        # WORKAROUND(bartz<0.8.0): pre-0.8.0 used sigma2_alpha/beta instead of
        # error_cov_df/scale. Inverse gamma prior: alpha = df/2, beta = scale/2.
        kw['sigma2_alpha'] = kw.pop('error_cov_df') / 2
        kw['sigma2_beta'] = kw.pop('error_cov_scale') / 2
    if 'sum_trees_prior_cov_inv' not in sig.parameters:
        # WORKAROUND(bartz<0.15.0): older versions take the precision of a leaf
        # as leaf_prior_cov_inv, instead of the one of the sum of the trees in
        # use.
        kw.pop('sum_trees_prior_cov_inv')
        used_trees = kwargs.get('used_trees', num_trees)
        leaf_prior_cov_inv = used_trees * sum_trees_prior_cov_inv
        kw['leaf_prior_cov_inv'] = Wishart(nu=None, rate=None, value=leaf_prior_cov_inv)
        leaf_param = sig.parameters.get('leaf_prior_cov_inv')
        if leaf_param is None or leaf_param.annotation is not Wishart:
            # WORKAROUND(bartz<0.13.0): 0.13.0 made leaf_prior_cov_inv a Wishart
            # with nu = rate = None for a fixed value; older versions take the
            # array.
            kw['leaf_prior_cov_inv'] = leaf_prior_cov_inv
        if leaf_param is None:
            # WORKAROUND(bartz<0.8.0): pre-0.8.0 used sigma_mu2 (0.6.0-0.7.0) or
            # had no equivalent (0.4.1-0.5.0)
            if 'sigma_mu2' in sig.parameters:
                kw['sigma_mu2'] = 1 / kw.pop('leaf_prior_cov_inv')
            else:
                kw.pop('leaf_prior_cov_inv')
    if 'min_points_per_decision_node' not in sig.parameters:
        # WORKAROUND(bartz<0.7.0): use min_points_per_leaf instead
        kw.pop('min_points_per_decision_node')
        kw.update(min_points_per_leaf=5)
    if 'mesh' not in sig.parameters:
        # WORKAROUND(bartz<0.8.0): no device sharding
        if mesh is None:
            kw.pop('mesh')
        else:
            msg = 'mesh not supported.'
            raise NotImplementedError(msg)
    if 'num_chains' not in sig.parameters:
        # WORKAROUND(bartz<0.8.0): no built-in multichain support
        if num_chains is None:
            kw.pop('num_chains')
        else:
            msg = 'multichain not supported'
            raise NotImplementedError(msg)

    match kind:
        case 'weights':
            kw['error_scale'] = jnp.ones(n)

        case 'binary':
            sig = signature(gbart)
            if 'type' not in sig.parameters:
                # WORKAROUND(bartz<0.6.0): no probit-link binary regression
                msg = 'binary not supported'
                raise NotImplementedError(msg)
            kw['y'] = data.y > 0
            kw.pop('error_cov_inv', None)
            kw.pop('error_cov_df', None)
            kw.pop('error_cov_scale', None)
            kw.pop('sigma2_alpha', None)
            kw.pop('sigma2_beta', None)

            sig = signature(init)
            if 'outcome_type' in sig.parameters:
                # WORKAROUND(bartz<0.9.0): from 0.9.0 binary y is float and the
                # outcome type is passed separately via outcome_type=
                kw['outcome_type'] = 'binary'
                kw['y'] = kw['y'].astype(jnp.float32)

        case 'sparse':
            if (
                not hasattr(mcmcstep, 'step_sparse')
                and 'sparse_on_at' not in sig.parameters
            ):
                # WORKAROUND(bartz<0.7.0): variable selection added in 0.7.0
                msg = 'sparse not supported'
                raise NotImplementedError(msg)
            kw.update(a=0.5, b=1.0, rho=float(p), sparse_on_at=999999)
            if 'sparse_on_at' not in sig.parameters:
                # WORKAROUND(bartz<0.8.0): pre-0.8.0 sparse step was external
                kw.pop('sparse_on_at')

        case 'multivariate':
            if not kw.keys() & {'sum_trees_prior_cov_inv', 'leaf_prior_cov_inv'}:
                # WORKAROUND(bartz<0.8.0): multivariate outcomes added in 0.8.0
                msg = 'multivariate not supported'
                raise NotImplementedError(msg)

        case 'variable_trees':
            if 'used_trees' not in sig.parameters:
                # WORKAROUND(bartz<0.15.0): variable number of trees added in 0.15.0
                msg = 'variable number of trees not supported'
                raise NotImplementedError(msg)
            # all the trees in use, to compare with 'plain'; no check because
            # the number of trees need not divide into blocks
            kw = dict(kw, used_trees=num_trees, check_num_trees=False)

    kw.update(kwargs)

    return init(**kw)


Mode = Literal['compile', 'run']
Cache = Literal['cold', 'warm']


class AutoParamNames:
    """Superclass that automatically sets `param_names` on subclasses."""

    param_names: ClassVar[tuple[str, ...]]

    def setup(self, *args: Any, **kwargs: Any) -> None:
        """Set up the benchmark, introspected to set `param_names`; must be overridden."""

    def __init_subclass__(cls, **_: Any) -> None:
        method = cls.setup
        # the base signature would yield bogus `param_names`
        if method is AutoParamNames.setup:
            msg = f'{cls.__name__} must define `setup`'
            raise TypeError(msg)
        sig = signature(method)
        params = [
            name
            for name, param in sig.parameters.items()
            if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
        ]
        assert params[0] == 'self'
        cls.param_names = tuple(params[1:])


def dealias_for_donation(state: State) -> State:
    """Copy any state leaf that is the same array as an earlier leaf.

    When two pytree leaves are the same array, donating the whole pytree to a
    jitted function fails on GPU, because that buffer would be donated twice.
    Abstract leaves (from `eval_shape`) are left untouched: they hold no buffer
    and the function built from them is compiled but never run.
    """
    seen: set[int] = set()

    def copy_if_shared(leaf: Shaped[Array, '...']) -> Shaped[Array, '...']:
        if not isinstance(leaf, Array):
            return leaf
        if id(leaf) in seen:
            return jnp.copy(leaf)
        seen.add(id(leaf))
        return leaf

    return tree.map(copy_if_shared, state)


class StepBase(AutoParamNames):
    """Shared setup for benchmarks of `mcmcstep.step`."""

    compiler_options: ClassVar[Mapping[str, Any]] = MappingProxyType({})
    """XLA options used to compile `step` in `setup`."""

    def make_state(self, **kwargs: Any) -> State:
        """Build the initial MCMC state, allocated on device.

        Subclasses that only compile (never run) `step` may override this to
        return an abstract state.
        """
        return simple_init(**kwargs)

    def setup(self, mode: Mode, kind: Kind, chains: int | None, **kwargs: Any) -> None:
        """Create an initial MCMC state and random seed, compile & warm-up."""
        key = random.key(2025_06_24_12_07)

        kw: dict = dict(p=P, n=N, num_trees=NTREE, kind=kind, num_chains=chains)
        kw.update(kwargs)
        state = self.make_state(**kw)

        # WORKAROUND(bartz<0.6.0): init aliased `resid` to `y` (same buffer),
        # which can not be donated twice when the whole state is donated below.
        state = dealias_for_donation(state)

        # WORKAROUND(bartz<0.9.0): from 0.9.0, `step` is itself jitted with
        # state donation and handles variable selection internally, so it can
        # be benchmarked directly, exercising its own compilation setup. Wrap
        # older versions to emulate that setup: jit with state donation, plus
        # the separate sparse step or config adjustment where needed.
        step_handles_sparse = 'sparse_on_at' in signature(init).parameters
        step_is_jitted = all(hasattr(step, attr) for attr in ('clear_cache', 'lower'))
        if step_handles_sparse and step_is_jitted:
            if kind == 'sparse':
                # turn variable selection on from the first iteration; int32 to
                # match the dtype set by init in the lowered signature
                config = replace(state.config, sparse_on_at=jnp.int32(0))
                state = replace(state, config=config)
            self.args = (key, state)
            self.jitted_func = step
        else:
            keys = list(random.split(key))
            self.args = (keys, state)

            def func(keys: list[Key[Array, '']], bart: State) -> State:
                # WORKAROUND(bartz<0.8.0): pre-0.8.0 sparse step is done by a
                # separate `mcmcstep.step_sparse` call; from 0.8.0 it's inside
                # `step` via `bart.config.sparse_on_at`.
                sparse_inside_step = not hasattr(mcmcloop, 'sparse_callback')
                if kind == 'sparse' and sparse_inside_step:
                    bart = replace(bart, config=replace(bart.config, sparse_on_at=0))
                bart = step(keys.pop(), bart)
                if kind == 'sparse' and not sparse_inside_step:
                    bart = mcmcstep.step_sparse(keys.pop(), bart)  # ty:ignore[missing-attribute]
                return bart

            self.jitted_func = jit(func, donate_argnums=(1,))

        # the two dispatch branches produce different (jitted_func, args)
        # signatures, which ty can not match up across attributes
        lowered = self.jitted_func.lower(*self.args)  # ty:ignore[invalid-argument-type]
        self.compiled_func = lowered.compile(dict(self.compiler_options))
        if mode == 'run':
            self.run_step()
        self.mode = mode

    def run_step(self) -> None:
        """Run the compiled step, swapping the donated state for its output."""
        key, state = self.args
        state = block_until_ready(self.compiled_func(key, state))
        self.args = (key, state)


class StepGeneric(StepBase):
    """Time compiling or running `mcmcstep.step`."""

    params: tuple[tuple[Mode, ...], tuple[Kind, ...], tuple[int | None, ...]] = (
        ('compile', 'run'),
        ('plain', 'binary', 'weights', 'sparse', 'multivariate', 'variable_trees'),
        (None, 2),
    )

    def time_step(self, *_: Any) -> None:
        """Time compiling `step` or running it."""
        match self.mode:
            case 'compile':
                self.jitted_func.clear_cache()
                self.jitted_func.lower(*self.args).compile()  # ty:ignore[invalid-argument-type]
            case 'run':
                self.run_step()
            case _:
                raise KeyError(self.mode)


class StepSharded(StepGeneric):
    """Benchmark `mcmcstep.step` with sharded data."""

    params = ((False, True),)  # ty:ignore[invalid-assignment]

    def setup(self, sharded: bool) -> None:  # ty:ignore[incompatible-method-override]
        """Set up with settings that make the effect of sharding salient."""
        sig = signature(init)
        if 'mesh' not in sig.parameters:
            msg = 'data sharding not supported'
            raise NotImplementedError(msg)

        if get_device_count() < 2:
            msg = 'Only one device, can not shard'
            raise NotImplementedError(msg)

        super().setup(
            'run',
            'plain',
            None,
            p=1,
            n=2000_000,
            num_trees=1,
            mesh=dict(data=2) if sharded else None,
        )


class StepUsedTrees(StepGeneric):
    """Time running `mcmcstep.step` against the number of trees in use.

    `used_trees` is how many of the `num_trees` trees are in use; `None` is a
    fixed number of trees, as reference.
    """

    num_trees: ClassVar[int] = 128

    params = ((None, num_trees, num_trees // 8, num_trees // 32),)  # ty:ignore[invalid-assignment]

    def setup(self, used_trees: int | None) -> None:  # ty:ignore[incompatible-method-override]
        """Set up with enough datapoints that `step` updates the trees in blocks."""
        kw: dict = dict(p=10, n=2**20, num_trees=self.num_trees)
        if used_trees is None:
            super().setup('run', 'plain', None, **kw)
        else:
            super().setup('run', 'variable_trees', None, used_trees=used_trees, **kw)


MemStat = Literal['state', 'peak']


class CompiledMemoryStats(Protocol):
    """The fields of jax's `memory_analysis()` result used here."""

    argument_size_in_bytes: int
    output_size_in_bytes: int
    alias_size_in_bytes: int
    temp_size_in_bytes: int
    peak_memory_in_bytes: int


def standardize_memory_analysis(analysis: CompiledMemoryStats) -> dict[MemStat, int]:
    """Map a compiled function's memory analysis to backend-independent bytes.

    The raw fields of `jax.stages.Compiled.memory_analysis()` carry
    backend-dependent meanings. Determined empirically with jax and jaxlib
    0.10.1 on the cpu and cuda sm_86 (RTX 3060) backends:

    - `argument`, `output`, `alias` and `temp` mean the same on both backends:
      persistent inputs, outputs, donated-in-place buffers, and the
      peak-simultaneous scratch arena. `temp` reuses freed space, so it is a
      high-water mark, not a sum over the run.
    - `peak_memory_in_bytes` differs: on cpu it approximately equals `argument
      + output - alias` and *excludes* `temp`; on gpu it is the true high-water
      mark, the same quantity *plus* `temp` (minus small liveness overlaps).

    We report `state = argument + output - alias` (persistent footprint) and
    `peak = state + temp` (high-water mark, the gpu meaning), reading the raw
    peak directly on gpu and reconstructing it on cpu.
    """
    state = (
        analysis.argument_size_in_bytes
        + analysis.output_size_in_bytes
        - analysis.alias_size_in_bytes
    )
    if get_default_platform() == 'cpu':
        # the cpu peak field omits temp, so reconstruct the high-water mark
        peak = state + analysis.temp_size_in_bytes
    else:
        # gpu (and presumably tpu) already report the liveness-aware peak
        peak = analysis.peak_memory_in_bytes
    return {'state': state, 'peak': peak}


def nbytes(args: PyTree[Array | ShapeDtypeStruct]) -> int:
    """Return the total size of the arrays in `args`."""
    return sum(math.prod(x.shape) * x.dtype.itemsize for x in tree.leaves(args))


def device_nbytes(compiled: Compiled, args: PyTree[Array | ShapeDtypeStruct]) -> int:
    """Return the size of the arguments of `compiled` on each device."""
    shardings, _ = compiled.input_shardings

    # `None` marks the nodes of `args` without arrays, and in `shardings` also
    # the arguments pruned by the compiler
    def is_none(x: object) -> bool:
        return x is None

    total = 0
    for x, sharding in zip(
        tree.leaves(args, is_leaf=is_none),
        tree.leaves(shardings, is_leaf=is_none),
        strict=True,
    ):
        if x is not None:
            shape = x.shape if sharding is None else sharding.shard_shape(x.shape)
            total += math.prod(shape) * x.dtype.itemsize
    return total


class StepMemory(StepBase):
    """Peak device memory of the compiled `mcmcstep.step`, relative to the state.

    Reports the `peak` high-water mark (normalized to a backend-independent
    meaning by `standardize_memory_analysis`) over the total size of the arrays
    in the state, and checks that the persistent buffers of `step` are just
    those arrays. The state is built abstractly, so `step` is compiled and
    analyzed but never allocated nor run.

    Most of the state is `X` and `leaf_indices`, of size ``n p`` and ``n
    num_trees``. With ``n = p = num_trees``, any temporary proportional to the
    product of two of them, for example one value per variable per tree, is
    comparable to the state. The scale is large enough that `step` processes
    the trees in batches, and small enough that the temporaries of a batch are
    not negligible next to the state.
    """

    params: tuple[tuple[Kind, ...], tuple[int | None, ...]] = (
        ('plain', 'binary', 'weights', 'sparse', 'multivariate', 'variable_trees'),
        (None, 2),
    )

    # the gpu autotuner allocates the inputs of the kernels it profiles, which
    # do not fit in device memory at this scale
    compiler_options = MappingProxyType({'xla_gpu_autotune_level': 0})

    def make_state(self, **kwargs: Any) -> State:
        """Build the state abstractly, to analyze a scale too large to allocate."""
        # Abstract eval hides the device and the data from `init`; older versions
        # that probe either need a nudge to stay traceable.
        sig = signature(init)
        if 'target_platform' in sig.parameters and not kwargs.get('mesh'):
            # WORKAROUND(bartz<0.11.0): 0.8.0-0.10.0 infer the device from `y`,
            # which has no platform under abstract eval; name it explicitly. A
            # mesh already pins the platform and is mutually exclusive with it.
            kwargs.setdefault('target_platform', get_default_platform())
        param = sig.parameters.get('filter_splitless_vars')
        if param is not None and param.default:
            # WORKAROUND(bartz<0.8.0): 0.7.0 defaulted filter_splitless_vars on,
            # triggering a data-dependent jnp.nonzero that abstract eval rejects;
            # disable it (newer versions already default it off).
            kwargs.setdefault('filter_splitless_vars', 0)
        if 'one_bin_prec_reduction' in sig.parameters:
            # 'auto' needs the values of `error_scale`; they are all 1, so it
            # would turn it on
            kwargs.setdefault('one_bin_prec_reduction', True)
        return eval_shape(lambda: simple_init(**kwargs))

    def setup(  # ty:ignore[incompatible-method-override]
        self, kind: Kind, chains: int | None, **kwargs: Any
    ) -> None:
        """Compile `step` and compare its memory analysis with the state."""
        m = 2**15
        super().setup('compile', kind, chains, n=m, num_trees=m, p=m, **kwargs)
        analysis = self.compiled_func.memory_analysis()
        if analysis is None:
            # the active backend does not expose a memory analysis
            msg = 'memory analysis not available'
            raise NotImplementedError(msg)
        memory = standardize_memory_analysis(analysis)

        # the outputs reuse the donated arguments; xla adds a few bytes per
        # buffer
        expected = device_nbytes(self.compiled_func, self.args)
        assert math.isclose(memory['state'], expected, rel_tol=1e-6), (
            f'the persistent buffers of step take {memory["state"]} bytes per '
            f'device, its arguments {expected}'
        )
        self.peak_ratio = memory['peak'] / nbytes(self.args)

    def track_peak(self, *_: Any) -> float:
        """Report the peak memory of `step` over the size of the state."""
        return self.peak_ratio

    track_peak.unit = 'peak / state'  # ty: ignore[missing-attribute]


Shards = int | None


class StepMemorySharded(StepMemory):
    """Peak memory of `mcmcstep.step` on a sharded state, relative to the state.

    Same analysis as `StepMemory`, on a state sharded over a device mesh.
    `data_shards` and `chain_shards` set the sizes of the 'data' and 'chains'
    mesh axes; `None` leaves an axis out of the mesh. The state is single-chain
    when `chain_shards` is None and 2 chains otherwise, so a size-1 mesh axis
    isolates the overhead of the sharding machinery from the memory scaling,
    and the no-mesh corner matches `StepMemory`. The per-device peak is
    rescaled by the mesh size to the total over all devices: ideally sharding
    leaves it unchanged, and replicated buffers show up as excess over the
    unsharded case.
    """

    params: tuple[  # ty:ignore[incompatible-attribute-override]
        tuple[Shards, ...], tuple[Shards, ...]
    ] = ((None, 1, 2), (None, 1, 2))

    def setup(  # ty:ignore[incompatible-method-override]
        self, data_shards: Shards, chain_shards: Shards
    ) -> None:
        """Compile `step` on a sharded state and compare its memory with the state."""
        mesh = {}
        if chain_shards is not None:
            mesh['chains'] = chain_shards
        if data_shards is not None:
            mesh['data'] = data_shards

        num_devices = math.prod(mesh.values())
        if get_device_count() < num_devices:
            msg = (
                f'{num_devices} devices needed to shard, {get_device_count()} available'
            )
            raise NotImplementedError(msg)

        chains = None if chain_shards is None else 2
        super().setup('plain', chains, mesh=mesh or None)
        self.peak_ratio *= num_devices


class BaseBart(AutoParamNames):
    """Base class to benchmark `Bart`."""

    # asv config
    # the param list is empty in this class, this makes asv skip this class
    # instead of considering it a benchmark to run
    params = ((),)
    warmup_time = 0.0
    number = 1

    def setup(
        self,
        niters: int = NITERS,
        nchains: int = 1,
        cache: Cache = 'warm',
        predict: bool = False,
        kwargs: Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        """Prepare the arguments and run once to warm-up."""
        if nchains != 1 and 'num_chains' not in signature(init).parameters:
            # WORKAROUND(bartz<0.8.0): no built-in multichain support
            msg = 'multichain not supported'
            raise NotImplementedError(msg)

        # random seed
        keys = split(random.key(2025_06_24_14_55))

        # generate simulated data
        dgp = gen_data(
            keys.pop(),
            n=2 * N,
            p=P,
            k=1,
            q=2,
            lambda_=0,
            sigma2_lin=0.4,
            sigma2_quad=0.4,
            sigma2_eps=0.2,
        )
        train, test = dgp.split()
        block_until_ready((train, test))

        # arguments
        self.kw: dict = dict(
            x_train=train.x,
            y_train=train.y.squeeze(0),
            num_trees=NTREE,
            n_burn=niters // 2,
            n_save=niters - niters // 2,
            num_chains=None if nchains == 1 else nchains,
            seed=keys.pop(),
            **kwargs,
        )
        block_until_ready(self.kw)

        # save information used to run predictions
        self.predict = predict
        if predict:
            self.test = test
            self.bart = Bart(**self.kw)
            block_until_ready(self.bart)

        # decide how much to cold-start
        match cache:
            case 'cold':
                clear_caches()
            case 'warm':
                self.time_bart()
            case _:
                raise KeyError(cache)

    def time_bart(self, *_: Any) -> None:
        """Time instantiating the class."""
        with redirect_stdout(StringIO()):
            if self.predict:
                ypred = self.bart.predict(self.test.x, kind='mean_samples')
                block_until_ready(ypred)
            else:
                bart = Bart(**self.kw)
                block_until_ready(bart)


class BartIters(BaseBart):
    """Time `Bart` vs. the number of iterations.

    This is useful to distinguish the startup time from the time per iteration.
    """

    params = ((0, NITERS, 5 * NITERS),)


class BartChains(BaseBart):
    """Time `Bart` vs. the number of chains."""

    params = ((1, 4, 16, 32), (False, True))

    def setup(self, nchains: int, shard: bool) -> None:  # ty:ignore[incompatible-method-override]
        """Set up to use or not multiple cpus."""
        # check there is support for multichain
        if 'num_chains' not in signature(init).parameters:
            # WORKAROUND(bartz<0.8.0): no built-in multichain support
            msg = 'multichain not supported'
            raise NotImplementedError(msg)

        # check there are enough devices to shard
        if shard and get_device_count() < 2:
            msg = 'Only one device, can not shard'
            raise NotImplementedError(msg)

        # determine the arguments to set up sharding
        if not shard:
            # disable sharding unconditionally
            kwargs = dict(num_chain_devices=None)
        elif get_default_platform() == 'cpu':
            # on cpu sharding is automatical, no arguments needed
            kwargs = {}
        else:
            # on gpu shard explicitly
            kwargs = dict(num_chain_devices=min(nchains, get_device_count()))

        super().setup(NITERS, nchains, 'warm', False, kwargs)


class BartGeneric(BaseBart):
    """General timing of `Bart` with many settings."""

    params = ((1, 6), ('warm', 'cold'), (False, True))

    def setup(self, nchains: int, cache: Cache, predict: bool) -> None:  # ty:ignore[incompatible-method-override]
        """Set up to run `NITERS` iterations."""
        super().setup(NITERS, nchains, cache, predict)


Regime = Literal['large_n', 'large_p']


class BartInit(AutoParamNames):
    """Time `Bart` without MCMC iterations, i.e., preprocessing and setup.

    'large_n' has more datapoints than the default subsampling threshold of
    the binner, 'large_p' has many predictors.
    """

    # asv config
    params = (('large_n', 'large_p'),)
    warmup_time = 0.0
    number = 1

    # other config
    shapes: ClassVar[Mapping[Regime, tuple[int, int]]] = MappingProxyType(
        dict(large_n=(50, 150_000), large_p=(1000, 10_000))
    )

    def setup(self, regime: Regime) -> None:
        """Generate the data and run once to warm-up."""
        p, n = self.shapes[regime]
        keys = split(random.key(2026_10_27_17_42), 3)
        self.kw: dict = dict(
            x_train=random.normal(keys.pop(), (p, n)),
            y_train=random.normal(keys.pop(), (n,)),
            num_trees=NTREE,
            n_save=0,
            n_burn=0,
            num_chains=None,
            seed=keys.pop(),
        )
        block_until_ready(self.kw)
        self.time_init()

    def time_init(self, *_: Any) -> None:
        """Time instantiating `Bart`."""
        with redirect_stdout(StringIO()):
            bart = Bart(**self.kw)
        block_until_ready(bart)


class BaseRunMcmc(AutoParamNames):
    """Base class to benchmark `run_mcmc`."""

    # asv config
    params = ((),)  # empty to make asv skip this class
    warmup_time = 0.0
    number = 1

    # other config
    kill_canary = 'kill-canary happy-chinese-voiceover'

    def setup(
        self,
        kill_niters: int | None = None,
        mode: Mode = 'run',
        cache: Cache = 'warm',
        kwargs: Mapping[str, Any] = MappingProxyType({}),
        n: int = N,
    ) -> None:
        """Prepare the arguments, compile the function, and run to warm-up."""
        kw: dict = dict(
            key=random.key(2025_04_25_15_57),
            bart=simple_init(P, n, NTREE),
            n_save=NITERS,
            n_burn=0,
            n_skip=1,
            callback=KillCallback(self.kill_canary, kill_niters),
        )
        kw.update(kwargs)

        # WORKAROUND(bartz<0.7.0): v0.6.0 used `inner_callback` instead of `callback`
        params = signature(run_mcmc).parameters
        if 'callback' not in params:
            kw['inner_callback'] = kw.pop('callback')

        # WORKAROUND(bartz<0.11.0): `run_mcmc`'s `bart` argument was renamed `state`
        state_arg = 'bart' if 'bart' in params else 'state'
        if state_arg != 'bart':
            kw[state_arg] = kw.pop('bart')

        # catch bug and skip if found
        detect_zero_division_error_bug(kw)

        # prepare task to run in benchmark
        match mode:
            case 'compile':
                static_argnames = ('n_save', 'n_skip', 'n_burn')
                if 'callback' in params:
                    static_argnames += ('callback',)
                else:
                    static_argnames += ('inner_callback',)
                f = jit(run_mcmc, static_argnames=static_argnames)

                def task() -> None:
                    f.clear_cache()
                    f.lower(**kw).compile()
            case 'run':

                def task() -> None:
                    block_until_ready(run_mcmc(**kw))
            case _:
                raise KeyError(mode)
        self.task = task
        self.kill_niters = kill_niters

        # decide how much to cold-start
        match cache:
            case 'cold':
                clear_caches()
            case 'warm':
                # prepare copies of the args because of buffer donation
                key = jnp.copy(kw['key'])
                bart = tree.map(jnp.copy, kw[state_arg])
                self.time_run_mcmc()
                # put copies in place of donated buffers
                kw.update({'key': key, state_arg: bart})
            case _:
                raise KeyError(cache)

    def time_run_mcmc(self, *_: Any) -> None:
        """Time running or compiling the function."""
        # capture stderr to suppress equinox's noisy traceback when the
        # kill-canary error is raised as expected
        captured = StringIO()
        try:
            with redirect_stderr(captured):
                self.task()
        except JaxRuntimeError as e:
            is_expected = self.kill_canary in str(e)
            if not is_expected:
                sys.stderr.write(captured.getvalue())
                raise
        else:
            sys.stderr.write(captured.getvalue())
            if self.kill_niters is not None:
                msg = 'expected JaxRuntimeError with canary not raised'
                raise RuntimeError(msg)


# the base is a cross-version union for ty (see the WORKAROUND at the import)
class KillCallback(Callback):  # ty: ignore[unsupported-base]
    """Throw error `canary` after `kill_niters` in `run_mcmc`."""

    canary: str = field(static=True)
    kill_niters: int | None = field(static=True)

    def __call__(
        self,
        *,
        i_total: Integer[Array, ''],
        bart: State | None = None,
        state: State | None = None,
        **_: Any,
    ) -> None:
        """Inject the error into the MCMC iteration."""
        if self.kill_niters is None:
            return
        # WORKAROUND(bartz<0.11.0): the callback's `bart` argument was renamed `state`
        state = bart if state is None else state
        assert state is not None  # run_mcmc always passes one of bart/state
        # error_cov_inv is one of the last things modified in the mcmc loop, so
        # using it as token ensures ordering; also it does not have n in the
        # dimensionality.
        if isinstance(state, dict):
            # WORKAROUND(bartz<0.6.0): pre-0.6.0 state was a dict keyed by 'sigma2'
            token = state['sigma2']
        elif hasattr(state, 'sigma2'):
            # WORKAROUND(bartz<0.8.0): State.sigma2 was renamed to error_cov_inv in 0.8.0
            token = state.sigma2
        else:
            token = state.error_cov_inv
            # WORKAROUND(bartz<0.11.0): error_cov_inv became a Wishart wrapper in
            # 0.11.0; the sampled precision moved to its `.value` attribute
            token = getattr(token, 'value', token)
        stop = i_total + 1 == self.kill_niters  # i_total is updated after callback
        token = error_if(token, stop, self.canary)
        debug.callback(lambda _token: None, token)  # to avoid DCE


def detect_zero_division_error_bug(kw: dict) -> None:
    """Detect a division by zero error with 0 iterations in v0.6.0.

    WORKAROUND(bartz<0.7.0): the bug only exists in v0.6.0.
    """
    try:
        array_kw = {k: v for k, v in kw.items() if isinstance(v, jnp.ndarray)}
        nonarray_kw = {k: v for k, v in kw.items() if not isinstance(v, jnp.ndarray)}
        partial_run_mcmc = partial(run_mcmc, **nonarray_kw)
        eval_shape(partial_run_mcmc, **array_kw)

    except ZeroDivisionError:
        if kw['n_save'] + kw['n_burn']:
            raise
        else:
            msg = 'skipping due to division by zero bug with zero iterations'
            raise NotImplementedError(msg) from None


class RunMcmcVsTraceLength(BaseRunMcmc):
    """Timings of `run_mcmc` parametrized by length of the trace to save.

    This benchmark is intended to pin a bug where the whole trace is duplicated
    on every mcmc iteration.
    """

    # asv config
    params = ((2**6, 2**12, 2**16),)

    def setup(self, n_save: int) -> None:  # ty:ignore[incompatible-method-override]
        """Set up to kill after a certain number of iterations."""
        kill_niters = min(self.params[0])
        super().setup(kill_niters, kwargs=dict(n_save=n_save), n=0)


class RunMcmc(BaseRunMcmc):
    """Timings of `run_mcmc`, compiling from cold caches or running warm."""

    # asv config
    params = (('compile', 'run'), (0, NITERS))

    def setup(self, mode: Mode, niters: int) -> None:  # ty:ignore[incompatible-method-override]
        """Prepare the arguments, compile the function, and run to warm-up."""
        cache: Cache = 'cold' if mode == 'compile' else 'warm'
        super().setup(
            None, mode, cache, dict(n_save=niters // 2, n_burn=(niters - niters // 2))
        )
