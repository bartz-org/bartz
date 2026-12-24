# bartz/src/bartz/mcmcstep/_reduction.py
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

"""Indexed-reduce (scatter-add) configs, one per algorithm, and the core ops."""

import math
from abc import abstractmethod
from functools import partial
from typing import Literal

import jax
from equinox import Module, field
from jax import lax, vmap
from jax import numpy as jnp
from jax.extend.backend import backends
from jax.typing import DTypeLike
from jaxtyping import Array, Float, Integer, Shaped, UInt, UInt32

from bartz.npz import serializable

# target number of datapoint batches on cpu, and minimum datapoints per batch,
# when batching is resolved automatically; unlike the gpu heuristic these are
# flat (the cpu has no SM-count analog to scale with)
_AUTO_CPU_TARGET = 16
_AUTO_CPU_MIN_BATCH = 32

# SM count used to trace `AutoBatchedReduction`'s gpu branch when no cuda backend
# is visible. `lax.platform_dependent` traces that branch even with no gpu, only
# to discard it at lowering, so this value never sizes a real gpu's batch grid;
# it just keeps the dead trace valid (a present cuda backend reports its own).
_MOOT_GPU_SM = 1

# words per chunk in the two-stage sum of `popcount_equal`: chunk sums longer
# than this are split by xla:cpu into reduce-windows that do not fuse the bit
# arithmetic, which then gets materialized
_POPCOUNT_CHUNK = 32

# datapoints per chunk in the 'chunked' method of `OneHotReduction`: with more
# additions per chunk, xla:cpu stops fusing them with the comparison
ONEHOT_CHUNK = 8


class ReductionConfig(Module):
    """Select and configure an indexed-reduce (scatter-add) implementation.

    Each concrete subclass identifies a reduction algorithm and carries its
    options. Pass instances to `init` to control how the residuals, counts and
    likelihood precisions are summed over the datapoints in each leaf.
    """

    @abstractmethod
    def _reduce(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
        # the output's trailing axis is the number of reduced bins: the length
        # of the subset, or `size` without one. jaxtyping evals the `{...}` dim
        # against the arguments but forbids spaces, hence the `getattr`.
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        """Indexed reduce along the last axis of `values`.

        Parameters
        ----------
        values
            The values to sum into bins, or a scalar `int` weighting every
            datapoint equally (used to count the datapoints in each bin).
        indices
            The bin index each datapoint falls into.
        size
            The static excluded upper bound on the values of `indices`, and
            the number of output bins when no subset is given.
        subset
            If given, reduce only into these bins, in this order, ignoring
            datapoints whose index is not amongst them. The bins shall be
            distinct, but for those past `size`, which reduce to zero.
        dtype
            The dtype of the output and of the accumulation, which the values'
            dtype shall promote to; the values are kept in their own, possibly
            narrower, dtype until accumulated.
        data_sharded
            Whether the data axis is sharded; if true, the result is
            psum-reduced across the ``'data'`` axis of the enclosing
            `shard_map`.

        Returns
        -------
        The per-bin sums, with the same leading dimensions as `values` and the bins on the trailing axis.

        Raises
        ------
        TypeError
            If `values` is not a scalar and its dtype does not promote to
            `dtype`.
        """
        ...


def check_dtype(values: Shaped[Array, '*shape'], dtype: DTypeLike) -> None:
    """Forbid accumulating non-scalar `values` in a dtype they don't promote to."""
    target = jnp.dtype(dtype)
    promoted = jnp.promote_types(values.dtype, target)
    if values.ndim and promoted != target:
        msg = (
            f'cannot accumulate {values.dtype} into {target}: '
            f'their promotion is {promoted} != {target}'
        )
        raise TypeError(msg)


def resolve_subset(
    indices: UInt[Array, ' n'], size: int, subset: Integer[Array, ' subset_size'] | None
) -> tuple[int, UInt[Array, ' n']]:
    """Reduce the bin-subset case to the full one for scatter algorithms.

    Parameters
    ----------
    indices
        The bin index each datapoint falls into, in ``[0, size)``.
    size
        The number of bins.
    subset
        The bins to reduce into, or `None` for all bins.

    Returns
    -------
    out_size : int
        The number of output bins: the length of `subset`, or `size` without it.
    indices : UInt[Array, ' n']
        The scatter indices into the output bins: unchanged without a subset,
        else the position in `subset` of the bin of each datapoint, out of
        bounds if absent, where the scatter drops it.
    """
    if subset is None:
        return size, indices
    else:
        (subset_size,) = subset.shape
        positions = jnp.full_like(indices, subset_size)
        for i in reversed(range(subset_size)):
            # the comparison is in the wider dtype of the two, so bins past
            # `size` do not wrap and alias a real bin
            positions = jnp.where(indices == subset[i], i, positions)
        return subset_size, positions


@serializable
class BatchedReduction(ReductionConfig):
    """Segment-sum with optional batching along the datapoints.

    Fastest at the usual tree sizes. See `AutoBatchedReduction` to resolve
    `num_batches` automatically per platform.
    """

    num_batches: int | None = field(static=True, default=None)
    """The number of datapoint batches, or `None` (the default) for an unbatched
    reduce."""

    batches_inner: bool = field(static=True, default=True)
    """Whether the batch axis sits on the scatter buffer's inner, contiguous axis
    (``size``-by-``num_batches``) or its outer axis (``num_batches``-by-``size``);
    the two layouts give the backend different memory access patterns. `True` (the
    default) matches the historical layout. No effect when `num_batches` is `None`."""

    contiguous: bool = field(static=True, default=False)
    """How datapoints are assigned to batches. `False` (the default) strides them,
    sending datapoint ``i`` to batch ``i % num_batches``; `True` splits them into
    contiguous chunks, sending ``i`` to batch ``i // batch_size``. No effect when
    `num_batches` is `None`."""

    def _reduce(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        values = jnp.asarray(values)
        assert values.ndim == 0 or values.shape[-1:] == indices.shape
        check_dtype(values, dtype)
        size, indices = resolve_subset(indices, size, subset)
        batch_shape = values.shape[:-1]

        # Cast `values` explicitly to the dtype of the scatter buffer. When
        # `values.dtype` is narrower, this formally creates a larger
        # intermediate array, but under jit either it was already materialized
        # anyway or the cast is fused into the reduction.
        values = values.astype(dtype)

        if self.num_batches is None:
            out = jnp.zeros((*batch_shape, size), dtype).at[..., indices].add(values)
        else:
            # in the sharded case, n is the size of the local shard, not the full size
            (n,) = indices.shape
            # unsigned avoids a negative-index normalization select in the scatter
            iota = jnp.arange(n, dtype=jnp.uint32)
            if self.contiguous:
                batch_size = -(-n // self.num_batches)  # ceil: last batch is partial
                batch_indices = iota // batch_size
            else:
                batch_indices = iota % self.num_batches
            if self.batches_inner:
                out = (
                    jnp.zeros((*batch_shape, size, self.num_batches), dtype)
                    .at[..., indices, batch_indices]
                    .add(values)
                    .sum(axis=-1)
                )
            else:
                out = (
                    jnp.zeros((*batch_shape, self.num_batches, size), dtype)
                    .at[..., batch_indices, indices]
                    .add(values)
                    .sum(axis=-2)
                )

        if data_sharded:
            out = lax.psum(out, 'data')
        return out


@serializable
class AutoBatchedReduction(ReductionConfig):
    """`BatchedReduction` that picks `num_batches` automatically per platform.

    A flat target on cpu, and on gpu a count scaling with the SM count and the
    multivariate outcome size. Only cpu and cuda are supported; any other
    platform raises at lowering.
    """

    min_batch_size: float = field(static=True, default=128.0)
    """Minimum datapoints per batch on gpu; caps the batch count at
    ``n / min_batch_size``."""

    beta_sm: float = field(static=True, default=48.0)
    """Batches per streaming multiprocessor on gpu; the batch count saturates at
    ``beta_sm * n_sms * m ** -gamma``, with `n_sms` the gpu's SM count and ``m``
    the multivariate work per datapoint."""

    gamma: float = field(static=True, default=0.4)
    """Exponent by which multivariate outcomes (``m`` values per datapoint) shrink
    the saturation batch count on gpu."""

    batches_inner: bool = field(static=True, default=True)
    """Same as `BatchedReduction`."""

    contiguous: bool = field(static=True, default=False)
    """Same as `BatchedReduction`."""

    def _reduce(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        # defer the cpu/gpu choice to XLA: both branches are traced, but only the
        # one for the run platform is lowered. With no `default`, an untested
        # platform (rocm, tpu) errors at lowering instead of silently falling back.
        kwargs = dict(size=size, subset=subset, dtype=dtype, data_sharded=data_sharded)
        return lax.platform_dependent(
            cpu=partial(self._reduce_cpu, values, indices, **kwargs),
            cuda=partial(self._reduce_gpu, values, indices, **kwargs),
        )

    def _reduce_cpu(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        # flat target: the cpu has no SM-count analog to scale the batch count with
        (n,) = indices.shape
        num_batches = _final_round(n, _AUTO_CPU_TARGET, _AUTO_CPU_MIN_BATCH)
        return self._delegate(num_batches)._reduce(  # noqa: SLF001
            values,
            indices,
            size=size,
            subset=subset,
            dtype=dtype,
            data_sharded=data_sharded,
        )

    def _reduce_gpu(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        # `n` is the local shard size when data-sharded, which is exactly what the
        # heuristic wants. `m` is the multivariate batch size: the product of the
        # values' leading (non-datapoint) axes (1 for the scalar count case), i.e.
        # how much vector work rides on each scatter slot; clamped to >=1 so a
        # zero-size leading axis (e.g. k=0 outcome components) leaves a moot, empty
        # reduce with the m=1 baseline cap.
        (n,) = indices.shape
        m = max(1, math.prod(jnp.shape(values)[:-1]))
        # the gpu cap scales up with the SM count and down, sublinearly, with the
        # multivariate work per slot
        sm_cap = self.beta_sm * _gpu_sm_count() * m ** (-self.gamma)
        num_batches = _final_round(n, sm_cap, self.min_batch_size)
        return self._delegate(num_batches)._reduce(  # noqa: SLF001
            values,
            indices,
            size=size,
            subset=subset,
            dtype=dtype,
            data_sharded=data_sharded,
        )

    def _delegate(self, num_batches: int | None) -> BatchedReduction:
        """Build a `BatchedReduction` with the resolved count and this config's layout."""
        return BatchedReduction(
            num_batches=num_batches,
            batches_inner=self.batches_inner,
            contiguous=self.contiguous,
        )


def _final_round(
    n: int, target: float | int, min_batch_size: float | int
) -> int | None:
    """Cap batches to keep them above `min_batch_size`, round to a power of 2, and disable batching if there's only 1 batch."""
    # at least `min_batch_size` elements per batch
    num = min(n / min_batch_size, target)

    # round to the nearest power of 2 because I guess XLA and the hardware
    # will like that (not sure about this, maybe just multiple of 32?)
    num = 2 ** round(math.log2(num)) if num > 0 else 0

    # disable batching if the batch is as large as the whole dataset
    return num if num > 1 else None


def _gpu_sm_count() -> int:
    """Streaming-multiprocessor count shared by the visible cuda gpus.

    Read by `AutoBatchedReduction` to size the gpu batch grid. Since
    `lax.platform_dependent` only runs the gpu branch on cuda, this trusts
    `jax.devices('cuda')` and each device's `core_count` rather than guessing,
    and raises if the gpus report differing counts (a mixed gpu set is
    unsupported).
    """
    if 'cuda' not in backends():
        # no cuda backend: lax.platform_dependent still traces the gpu branch
        # here, only to discard it at lowering, so the count is never used
        return _MOOT_GPU_SM
    counts = {device.core_count for device in jax.devices('cuda')}
    if len(counts) > 1:
        msg = (
            f'visible cuda gpus report differing SM counts {sorted(counts)}; '
            'AutoBatchedReduction assumes a single gpu model'
        )
        raise ValueError(msg)
    (count,) = counts
    return count


@serializable
class OneHotReduction(ReductionConfig):
    """Dense one-hot reduction.

    Materializes the membership of each datapoint in its leaf as a one-hot
    matrix over the output bins and contracts it against the values. Beats
    `BatchedReduction` only when the number of bins is very small (e.g. a
    single leaf pair), or on gpu for multivariate residuals.
    """

    method: Literal['matmul', 'multiply', 'chunked', 'scatter_set'] = field(
        static=True, default='matmul'
    )
    """How to contract the values against the one-hot leaf-membership matrix:

    'matmul'
        Contract the values with the one-hot matrix via a dot. Faster on gpu,
        especially for multivariate residuals.
    'multiply'
        Elementwise-multiply by the one-hot matrix and reduce over the
        datapoints; whether the ``n``-by-``size`` product is fused into the
        reduction or materialized is left to the backend.
    'chunked'
        Like 'multiply', but sum the product over short chunks of datapoints
        first, which xla:cpu fuses with the comparison, while it materializes
        the whole product before a long reduction. Faster on cpu.
    'scatter_set'
        Scatter the values into a dense buffer with unique (non-atomic) writes,
        then sum over the datapoints.
    """

    n_inner: bool = field(static=True, default=True)
    """Whether the datapoints sit on the one-hot's inner, contiguous axis
    (``size``-by-``n``) or its outer axis (``n``-by-``size``); the two layouts
    give the backend different memory access patterns. `True` (the default)
    fuses better on gpu. 'chunked' supports only `True`."""

    def _reduce(  # noqa: C901, the match over the methods
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        values = jnp.asarray(values)
        assert values.ndim == 0 or values.shape[-1:] == indices.shape
        check_dtype(values, dtype)

        # a scalar value is the count case, weighting each datapoint by `values`;
        # it broadcasts in the scatter/multiply paths, only matmul needs a vector
        scalar = values.ndim == 0
        (n,) = indices.shape
        batch_shape = values.shape[:-1]
        size, bins, indices = resolve_subset_bins(
            indices, size, subset, remap=self.method == 'scatter_set'
        )
        # unsigned avoids a negative-index normalization select in the scatter
        iota = jnp.arange(n, dtype=jnp.uint32)

        # one-hots and scatter buffers hold the values, so they are built in
        # the values' dtype; only the reduction accumulates in `dtype`. The
        # scalar count case has no input precision to preserve and uses `dtype`.
        values_dtype = dtype if scalar else values.dtype

        match self.method, self.n_inner:
            case 'scatter_set', True:
                out = (
                    jnp.zeros((*batch_shape, size, n), values_dtype)
                    .at[..., indices, iota]
                    .set(values, unique_indices=True)
                    .sum(axis=-1, dtype=dtype)
                )
            case 'scatter_set', False:
                out = (
                    jnp.zeros((*batch_shape, n, size), values_dtype)
                    .at[..., iota, indices]
                    .set(values, unique_indices=True)
                    .sum(axis=-2, dtype=dtype)
                )
            case 'matmul', True:
                onehot = (bins[:, None] == indices).astype(values_dtype)  # (size, n)
                vec = jnp.broadcast_to(values.astype(dtype), (n,)) if scalar else values
                out = jnp.einsum(
                    '...n,sn->...s', vec, onehot, preferred_element_type=dtype
                )
            case 'matmul', False:
                onehot = (indices[:, None] == bins).astype(values_dtype)  # (n, size)
                vec = jnp.broadcast_to(values.astype(dtype), (n,)) if scalar else values
                out = jnp.einsum(
                    '...n,ns->...s', vec, onehot, preferred_element_type=dtype
                )
            case 'multiply', True:
                onehot = bins[:, None] == indices  # (size, n)
                if scalar:
                    out = values * onehot.sum(axis=-1, dtype=dtype)
                else:
                    out = (values[..., None, :] * onehot).sum(axis=-1, dtype=dtype)
            case 'multiply', False:
                onehot = indices[:, None] == bins  # (n, size)
                if scalar:
                    out = values * onehot.sum(axis=-2, dtype=dtype)
                else:
                    out = (values[..., :, None] * onehot).sum(axis=-2, dtype=dtype)
            case 'chunked', True:
                out = chunked_onehot_sum(values, indices, bins, dtype)
            case 'chunked', False:
                msg = "OneHotReduction(method='chunked') supports only n_inner=True"
                raise NotImplementedError(msg)

        if data_sharded:
            out = lax.psum(out, 'data')
        return out


def chunked_onehot_sum(
    values: Float[Array, '*batch_shape n'] | Integer[Array, ''],
    indices: UInt[Array, ' n'],
    bins: UInt[Array, ' size'],
    dtype: DTypeLike,
) -> Shaped[Array, '*batch_shape size']:
    """Implement the 'chunked' method of `OneHotReduction`."""
    (n,) = indices.shape
    even_n = n - n % ONEHOT_CHUNK
    num_chunks = even_n // ONEHOT_CHUNK

    # whole chunks: the one-hot product is (*batch_shape, size, chunks, chunk)
    onehot = bins[:, None, None] == indices[:even_n].reshape(num_chunks, ONEHOT_CHUNK)
    if values.ndim == 0:
        product = onehot
    else:
        *batch_shape, _ = values.shape
        head = values[..., :even_n].reshape(*batch_shape, num_chunks, ONEHOT_CHUNK)
        product = head[..., None, :, :] * onehot

    # sum within each chunk with explicit additions rather than a reduction,
    # which xla:cpu would hand to a library call that needs the product
    # materialized; the barrier stops xla from turning the additions into one.
    # The accumulators are at least as wide as `dtype`.
    partial_sums = product[..., 0].astype(dtype)
    for i in range(1, ONEHOT_CHUNK):
        partial_sums += product[..., i]
    out = lax.optimization_barrier(partial_sums).sum(axis=-1, dtype=dtype)

    # the datapoints left over
    rem_onehot = bins[:, None] == indices[even_n:]  # (size, n % chunk)
    if values.ndim == 0:
        out += rem_onehot.sum(axis=-1, dtype=dtype)
        return values * out
    else:
        out += (values[..., None, even_n:] * rem_onehot).sum(axis=-1, dtype=dtype)
        return out


def resolve_subset_bins(
    indices: UInt[Array, ' n'],
    size: int,
    subset: Integer[Array, ' subset_size'] | None,
    *,
    remap: bool,
) -> tuple[int, UInt[Array, ' out_size'], UInt[Array, ' n']]:
    """Resolve the bin subset into output size, comparison bins, and scatter indices.

    The comparison methods of `OneHotReduction` reduce against the bins of the
    subset directly, while its scatter method (`remap`) indexes bins by
    position, so the indices are converted like in `resolve_subset`.
    """
    if subset is None:
        return size, jnp.arange(size, dtype=indices.dtype), indices
    else:
        # uint32, not the possibly narrow `indices.dtype`, so bins past `size`
        # do not wrap and alias a real bin in the comparison
        bins = subset.astype(jnp.uint32)
        if remap:
            _, indices = resolve_subset(indices, size, subset)
        return bins.size, bins, indices


@serializable
class AutoOneHotReduction(ReductionConfig):
    """`OneHotReduction` that picks `method` and `n_inner` automatically.

    Resolves both knobs from trace-time information per site and platform, then
    delegates to a plain `OneHotReduction`. Uses `matmul` only for wide-bin
    multivariate reductions and `multiply` otherwise, or `chunked` in its place
    on cpu; lays the datapoints on the inner axis with `chunked` and for the
    cuda count, on the outer axis otherwise. The count and precision sites
    support only cpu and cuda, raising at lowering elsewhere.

    The site is recovered from the value: scalar is the count, a wide output the
    residual, a narrow non-scalar output the precision.

    Known limitation: the wide-bin univariate residual on cpu past ~10^6
    datapoints prefers a layout this picks against (up to ~2x slower).
    """

    min_matmul_bins: int = field(static=True, default=8)
    """Minimum output bins for `matmul`; below it `multiply` is always used."""

    def _reduce(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        out_size = size if subset is None else subset.size
        m = max(1, math.prod(jnp.shape(values)[:-1]))
        gpu_method = (
            'matmul' if m >= 2 and out_size >= self.min_matmul_bins else 'multiply'
        )
        cpu_method = 'chunked' if gpu_method == 'multiply' else gpu_method

        if jnp.ndim(values) == 0:  # count
            cpu_inner, cuda_inner = False, True
        elif out_size <= 2:  # precision
            cpu_inner, cuda_inner = True, False
        else:  # residual
            cpu_inner, cuda_inner = False, False

        args = (values, indices)
        kwargs: dict = dict(
            size=size, subset=subset, dtype=dtype, data_sharded=data_sharded
        )
        # 'chunked' has its own layout, the datapoints on the inner axis
        cpu = OneHotReduction(
            method=cpu_method, n_inner=cpu_inner or cpu_method == 'chunked'
        )
        cuda = OneHotReduction(method=gpu_method, n_inner=cuda_inner)

        if cpu == cuda:
            # the choice matches on every platform, so no platform split is
            # needed and the reduction also runs on untested platforms (tpu/rocm)
            return cuda._reduce(*args, **kwargs)  # noqa: SLF001
        else:
            # defer the cpu/gpu choice to XLA: both branches are traced, but only
            # the run platform's is lowered. If the layouts differ, there is no
            # `default`, so an untested platform errors at lowering instead of
            # silently falling back; otherwise it takes the cuda branch.
            other = 'default' if cpu_inner == cuda_inner else 'cuda'
            branches = {
                'cpu': partial(cpu._reduce, *args, **kwargs),  # noqa: SLF001
                other: partial(cuda._reduce, *args, **kwargs),  # noqa: SLF001
            }
            return lax.platform_dependent(**branches)


@serializable
class PopcountReduction(ReductionConfig):
    """Count reduction by SWAR popcount on the packed bin indices.

    Reinterprets the unsigned indices as 32-bit words holding one or more
    indices each, flags the lanes equal to a bin with bit arithmetic, and
    counts the flags with a popcount. Supports only counting (unit values)
    into a subset of bins, so it can be used only as ``count_reduction_config``.
    """

    def _reduce(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        del size  # the subset alone sets the output
        assert isinstance(values, int)
        assert values == 1
        assert subset is not None
        bins = subset.astype(jnp.uint32)
        out = vmap(partial(popcount_equal, indices))(bins).astype(dtype)
        if data_sharded:
            out = lax.psum(out, 'data')
        return out


@serializable
class AutoOneHotOrPopcountReduction(ReductionConfig):
    """`PopcountReduction` on cpu, `AutoOneHotReduction` on other platforms.

    On gpu the one-hot count fuses with the computation of the indices, which
    the popcount does not. Like `PopcountReduction`, it supports only counting
    into a subset of bins, so it can be used only as ``count_reduction_config``.
    """

    def _reduce(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        # the arguments are bound rather than passed through, so `values` stays
        # a python int for the popcount checks
        kwargs: dict = dict(
            size=size, subset=subset, dtype=dtype, data_sharded=data_sharded
        )
        return lax.platform_dependent(
            cpu=partial(PopcountReduction()._reduce, values, indices, **kwargs),  # noqa: SLF001
            default=partial(AutoOneHotReduction()._reduce, values, indices, **kwargs),  # noqa: SLF001
        )


def popcount_equal(
    indices: UInt[Array, ' n'], bin_index: UInt32[Array, '']
) -> UInt32[Array, '']:
    """Count the `indices` equal to `bin_index`, processing several at a time."""
    (n,) = indices.shape
    bits = jnp.iinfo(indices.dtype).bits
    lanes = 32 // bits
    head = n - n % lanes

    # values that do not fit in a lane never match
    fits = bin_index >> bits == 0
    bin_index = bin_index.astype(indices.dtype)

    # pack `lanes` indices per 32-bit word (the reshape drops the lane axis
    # that the bitcast keeps when an index is already 32-bit)
    num_words = head // lanes
    words = lax.bitcast_convert_type(
        indices[:head].reshape(num_words, lanes), jnp.uint32
    ).reshape(num_words)
    full = num_words - num_words % _POPCOUNT_CHUNK

    # sum the matches per chunk of words, then sum the chunks. The barrier
    # stops xla from merging the two sums into a single long reduction, which
    # xla:cpu splits into reduce-windows that do not fuse the bit arithmetic
    chunks = count_equal_lanes(
        words[:full].reshape(full // _POPCOUNT_CHUNK, _POPCOUNT_CHUNK), bin_index
    ).sum(axis=-1, dtype=jnp.uint32)
    count = lax.optimization_barrier(chunks).sum(dtype=jnp.uint32)
    count += count_equal_lanes(words[full:], bin_index).sum(dtype=jnp.uint32)

    # count the indices left over from the packing one by one
    count += (indices[head:] == bin_index).sum(dtype=jnp.uint32)

    return jnp.where(fits, count, 0)


def count_equal_lanes(
    words: UInt32[Array, '*shape'], bin_index: UInt[Array, '']
) -> UInt32[Array, '*shape']:
    """Count the lanes equal to `bin_index` in each word of packed `bin_index`-typed lanes."""
    bits = jnp.iinfo(bin_index.dtype).bits
    lanes = 32 // bits
    one = sum(1 << (bits * i) for i in range(lanes))  # 0x01..01 per lane
    low = one * ((1 << (bits - 1)) - 1)  # 0x7f..7f per lane
    diff = words ^ (bin_index.astype(jnp.uint32) * one)
    # exact per-lane zero test: the lane's top bit is set iff the lane is zero
    flags = ~(((diff & low) + low) | diff | low)
    return lax.population_count(flags)


@serializable
class CudaReduction(ReductionConfig):
    """Replace the heaviest parts of the MCMC step with CUDA kernels.

    If set as ``resid_reduction_config`` in `init`, on NVIDIA GPUs one kernel
    does all the iterations of the loop over trees, and another updates the leaf
    indices and the sums per leaf in advance of the loop. The moves and leaves
    sampled are the same, up to numerical error.

    The kernels require jax >= 0.12.1, and support `State.resid` in float32,
    `State.prec_scale` and `Forest.leaf_tree` in float16 or float32, `State.X`
    and `Forest.leaf_indices` in uint8, and up to 4 outcome components. The one
    for the loop does not support sharding the datapoints across devices. Where
    a kernel is not supported, the usual implementation is used, summing the
    residuals with `fallback`. This is also the case if bartz was installed from
    source without compiling the kernels, with a warning.

    Do not use the kernels on a gpu shared between processes with NVIDIA's
    Multi-Process Service (MPS), they could hang.
    """

    fallback: ReductionConfig = AutoBatchedReduction()
    """How to sum the residuals in each leaf without the kernels."""

    def _reduce(
        self,
        values: Float[Array, '*batch_shape n'] | int,
        indices: UInt[Array, ' n'],
        /,
        *,
        size: int,
        subset: Integer[Array, ' subset_size'] | None = None,
        dtype: DTypeLike,
        data_sharded: bool,
    ) -> Shaped[Array, '*batch_shape {getattr(subset,"size",size)}']:
        return self.fallback._reduce(  # noqa: SLF001
            values,
            indices,
            size=size,
            subset=subset,
            dtype=dtype,
            data_sharded=data_sharded,
        )
