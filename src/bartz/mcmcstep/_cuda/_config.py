# bartz/src/bartz/mcmcstep/_cuda/_config.py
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

"""Configuration of the CUDA kernels of the MCMC step."""

from functools import partial
from types import ModuleType
from typing import Any

import jax
from equinox import field
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array, DTypeLike, Key, Shaped

from bartz.mcmcstep._moves import Moves
from bartz.mcmcstep._reduction import AutoBatchedReduction, ReductionConfig, check_dtype
from bartz.mcmcstep._state import Forest, State
from bartz.npz import serializable


def kernels() -> ModuleType:
    """Return the module with the kernels, which depends on the MCMC step."""
    from bartz.mcmcstep._cuda import _kernels  # noqa: PLC0415, circular

    return _kernels


@serializable
class CudaReduction(ReductionConfig):
    """Run the MCMC step with custom CUDA kernels.

    To be used as `resid_reduction_config`. On gpu, the kernels do the whole
    MCMC step; the options select how. The kernels are compiled the first
    time they are used, see `build_library`. On cpu, and for empty data, the
    step is the usual one, with `fallback` as reduction.
    """

    trees: bool = field(static=True, default=True)
    """Whether the kernels do the whole update of the trees. If not, `propose`,
    `grow`, `sweep` and `fused` pick the parts of it they do."""

    data: bool = field(static=True, default=True)
    """Whether the kernels do the updates outside of the one of the trees."""

    propose: bool = field(static=True, default=True)
    """Whether the kernels propose the moves."""

    grow: bool = field(static=True, default=True)
    """Whether a kernel updates the leaf indices and the counts in the
    parallel stage. This also works as `count_reduction_config`."""

    sweep: bool = field(static=True, default=True)
    """Whether a kernel runs the whole loop over trees."""

    fused: bool = field(static=True, default=False)
    """Whether to accept the moves and sample the leaves with a single pass
    over the data per tree, in one kernel, when the model is univariate and
    without error scales. Faster with many datapoints. Implies `sweep` and
    `grow`, and takes precedence over `trees`."""

    general: bool = field(static=True, default=False)
    """Whether `sweep` uses the kernel for multivariate and weighted models
    even where the specialized univariate one applies."""

    mode: int = field(static=True, default=0)
    """Strategy of the reductions not covered by the other kernels, 0 auto,
    1 shared-memory atomics, 2 thread-private shared memory, 3 single-probe
    cache with spill."""

    items_per_thread: int = field(static=True, default=0)
    """Datapoints per thread in a block for those reductions, 0 for auto."""

    sweep_mode: int = field(static=True, default=0)
    """Histogram strategy of the loop over trees, 0 auto, 1 warp-shared
    atomics, 2 thread-private."""

    sweep_items_per_thread: int = field(static=True, default=0)
    """Target datapoints per thread in the loop over trees, 0 for auto."""

    sweep_threads: int = field(static=True, default=0)
    """Threads per block in the loop over trees, 0 for auto."""

    grow_items_per_thread: int = field(static=True, default=0)
    """Datapoints per thread in the update of the leaf indices, 0 for auto."""

    fallback: ReductionConfig = AutoBatchedReduction()
    """The reduction used where the kernels do not apply."""

    def __post_init__(self) -> None:
        # the one-pass kernel covers part of the models; the others take the
        # grow and sweep kernels
        if self.fused:
            object.__setattr__(self, 'sweep', True)
            object.__setattr__(self, 'grow', True)

    def _error_cov(self, key: Key[Array, '...'], state: State, full: bool) -> State:
        return kernels().error_cov_step(key, state, full)

    def _can_tree_prior(self, forest: Forest) -> bool:
        return kernels().noted('tree_prior', kernels().can_tree_prior(forest), forest)

    def _tree_prior(self, key: Key[Array, '...'], state: State) -> State:
        return kernels().tree_prior_step(key, state)

    def _can_sparse(self, state: State) -> bool:
        can = kernels().can_sparse(state)
        sparsity = state.forest.sparsity
        if sparsity.log_s is None or sparsity.theta is None:
            return can  # nothing to do
        else:
            return kernels().noted('sparse', can, state)

    def _sparse(self, key: Key[Array, '...'], state: State) -> State:
        return kernels().sparse_step(key, state)

    def _can_step_trees(self, state: State) -> bool:
        if self._can_fuse(state):
            return False
        else:
            return kernels().noted('step_trees', kernels().can_step_trees(state), state)

    def _step_trees(self, key: Key[Array, '...'], state: State) -> State:
        return kernels().step_trees(
            key,
            state,
            grow_items_per_thread=self.grow_items_per_thread,
            sweep_mode=self.sweep_mode,
            sweep_items_per_thread=self.sweep_items_per_thread,
            sweep_threads=self.sweep_threads,
        )

    def _can_propose(self, forest: Forest) -> bool:
        return kernels().noted('propose', kernels().can_propose(forest), forest)

    def _propose(self, key: Key[Array, '...'], forest: Forest) -> Moves:
        return kernels().propose(key, forest)

    def _can_data(self, state: State) -> bool:
        return kernels().noted('data', kernels().can_data(state), state)

    def _pre(self, key: Key[Array, '...'], state: State) -> State:
        return kernels().pre_step(key, state)

    def _moments(self, state: State, full: bool) -> tuple:
        return kernels().resid_moments(state, full)

    def _can_grow(self, state: State) -> bool:
        return kernels().noted('grow', kernels().can_grow(state), state)

    def _grow(self, state: State, moves: Moves) -> dict:
        return kernels().grow_caches(
            state, moves, items_per_thread=self.grow_items_per_thread
        )

    def _can_fuse(self, state: State) -> bool:
        return self.fused and kernels().can_fuse(state)

    def _accept_moves(
        self,
        key_leaves: Key[Array, '...'],
        key_order: Key[Array, '...'],
        state: State,
        moves: Moves,
    ) -> tuple[State, Moves]:
        return kernels().accept_moves(
            key_leaves,
            key_order,
            state,
            moves,
            mode=self.sweep_mode,
            items_per_thread=self.sweep_items_per_thread,
            threads=self.sweep_threads,
        )

    def _can_sweep(self, pso: object, at: object) -> bool:
        return kernels().noted('sweep', kernels().can_sweep(pso, at), pso)

    def _sweep(
        self,
        resid: Shaped[Array, '...'],
        at: Any,  # noqa: ANN401
        pts: Any,  # noqa: ANN401
        used_trees: Shaped[Array, '...'] | None = None,
    ) -> tuple:
        kw = dict(
            items_per_thread=self.sweep_items_per_thread, threads=self.sweep_threads
        )
        if (
            used_trees is None
            and resid.ndim == 1
            and resid.dtype == jnp.float32
            and at.prec_scale is None
            and at.error_cov_inv is None
            and not self.general
        ):
            return kernels().sweep(resid, at, pts, mode=self.sweep_mode, **kw)
        else:
            return kernels().gsweep(resid, at, pts, used_trees, **kw)

    def _reduce(
        self,
        values: Any,  # noqa: ANN401
        indices: Shaped[Array, '...'],
        /,
        *,
        size: int,
        subset: Shaped[Array, '...'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '...']:
        check_dtype(jnp.asarray(values), dtype)
        is_count = jnp.ndim(values) == 0
        supported = (
            indices.size > 0
            and indices.dtype in kernels().INDEX_DTYPES
            and (is_count or values.dtype == jnp.float32)
        )
        fallback = partial(
            self.fallback._reduce,  # noqa: SLF001
            values,
            indices,
            size=size,
            subset=subset,
            dtype=dtype,
            data_sharded=data_sharded,
        )
        if not supported:
            kernels().noted('reduce', False, (values, indices))
            return fallback()

        kw = dict(mode=self.mode, items_per_thread=self.items_per_thread)

        def cuda() -> Shaped[Array, '...']:
            if is_count:
                out = kernels().count(indices, size, **kw).astype(dtype) * jnp.asarray(
                    values, dtype
                )
            else:
                idx = jnp.broadcast_to(indices, values.shape)
                out = kernels().sum_by_index(values, idx, size, **kw).astype(dtype)
            if subset is not None:
                out = jnp.take(out, subset, axis=-1, mode='fill', fill_value=0)
            if data_sharded:
                out = lax.psum(out, 'data')
            return out

        # resolved at trace time: `lax.platform_dependent` inside the vmapped
        # loop over trees costs a host round trip per call
        return cuda() if jax.default_backend() == 'gpu' else fallback()
