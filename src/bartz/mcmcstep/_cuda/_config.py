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

from types import ModuleType
from typing import Any

from jaxtyping import Array, DTypeLike, Shaped

from bartz.mcmcstep._moves import Moves
from bartz.mcmcstep._reduction import AutoBatchedReduction, ReductionConfig
from bartz.mcmcstep._state import State
from bartz.npz import serializable


def kernels() -> ModuleType:
    """Return the module with the kernels, which depends on the MCMC step."""
    from bartz.mcmcstep._cuda import _kernels  # noqa: PLC0415, circular

    return _kernels


@serializable
class CudaReduction(ReductionConfig):
    """Run the heaviest parts of the MCMC step with custom CUDA kernels.

    To be used as `resid_reduction_config`. On gpu, a kernel runs the whole
    loop over trees that accepts the moves and samples the leaves, unless the
    datapoints are sharded across devices, and another updates the leaf indices
    and the related caches. The kernels are compiled the first time they are
    used, see `build_library`. Where they do not apply, the residuals are summed
    with `fallback`.
    """

    fallback: ReductionConfig = AutoBatchedReduction()
    """How to sum the residuals in each leaf where the kernels do not apply."""

    def _can_grow(self, state: State) -> bool:
        return kernels().can_grow(state)

    def _grow(self, state: State, moves: Moves) -> dict:
        return kernels().grow_caches(state, moves)

    def _can_sweep(self, pso: object, at: object) -> bool:
        return kernels().can_sweep(pso, at)

    def _sweep(
        self,
        resid: Shaped[Array, '...'],
        at: Any,  # noqa: ANN401
        pts: Any,  # noqa: ANN401
        used_trees: Shaped[Array, '...'] | None,
    ) -> tuple:
        return kernels().sweep(resid, at, pts, used_trees)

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
        return self.fallback._reduce(  # noqa: SLF001
            values,
            indices,
            size=size,
            subset=subset,
            dtype=dtype,
            data_sharded=data_sharded,
        )
