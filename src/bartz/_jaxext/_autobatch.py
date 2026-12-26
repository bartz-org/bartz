# bartz/src/bartz/_jaxext/_autobatch.py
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

"""Implementation of `autobatch`."""

import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from typing import Any, Protocol, runtime_checkable
from warnings import warn

from jax import ShapeDtypeStruct, eval_shape, lax, tree, typeof
from jax import numpy as jnp
from jax.typing import ArrayLike, DTypeLike
from jaxtyping import Array, PyTree, Shaped
from numpy.lib.array_utils import normalize_axis_index

from bartz._jaxext._jit import jit


@runtime_checkable
class BinaryUfunc(Protocol):
    """Duck type of binary `jax.numpy.ufunc`s like `jnp.add`.

    Mirrors the stub-only protocol `jax.numpy.BinaryUfunc`, which does not
    exist at runtime.
    """

    @property
    def identity(self) -> bool | int | float: ...

    def __call__(
        self, x: Shaped[ArrayLike, '...'], y: Shaped[ArrayLike, '...'], /
    ) -> Shaped[Array, '...']: ...

    def reduce(
        self, a: Shaped[ArrayLike, '...'], /, *, axis: int | None = 0
    ) -> Shaped[Array, '...']: ...


def expand_axes(
    axes: PyTree[int | None], tree_arg: PyTree, *, none_is_leaf: bool = True
) -> PyTree[int | None]:
    """Expand `axes` such that they match the pytreedef of `tree_arg`."""

    def expand_axis(axis: int | None, subtree: PyTree) -> PyTree[int | None]:
        return tree.map(lambda _: axis, subtree)

    is_leaf = (lambda x: x is None) if none_is_leaf else None
    return tree.map(expand_axis, axes, tree_arg, is_leaf=is_leaf)


def normalize_axes(
    axes: PyTree[int | None, ' T'],
    tree_arg: PyTree[Array | ShapeDtypeStruct | None, ' T'],
) -> PyTree[int | None, ' T']:
    """Normalize axes to be non-negative and valid for the corresponding arrays in the tree_arg."""

    def normalize_axis(
        axis: int | None, x: Shaped[Array, '...'] | ShapeDtypeStruct | None
    ) -> int | None:
        if axis is None:
            return None
        else:
            assert x is not None
            return normalize_axis_index(axis, len(x.shape))

    return tree.map(normalize_axis, axes, tree_arg, is_leaf=lambda x: x is None)


def remove_axis(
    x: PyTree[ShapeDtypeStruct, ' T'], axis: PyTree[int, ' T'], ufunc: BinaryUfunc
) -> PyTree[ShapeDtypeStruct, ' T']:
    """Remove an axis from dummy arrays and change the type to reduction type."""

    def remove_axis(x: ShapeDtypeStruct, axis: int) -> ShapeDtypeStruct:
        new_shape = x.shape[:axis] + x.shape[axis + 1 :]
        new_dtype = reduction_dtype(ufunc, x.dtype)
        return ShapeDtypeStruct(new_shape, new_dtype)

    return tree.map(remove_axis, x, axis)


def extract_size(axes: PyTree[int | None], tree_arg: PyTree) -> int:
    """Get the size of each array in tree_arg at the axis in axes, check they are equal and return it."""

    def get_size(
        x: Shaped[Array, '...'] | ShapeDtypeStruct, axis: int | None
    ) -> int | None:
        if axis is None:
            return None
        else:
            return x.shape[axis]

    sizes = tree.map(get_size, tree_arg, axes)
    sizes, _ = tree.flatten(sizes)
    assert all(s == sizes[0] for s in sizes)
    return sizes[0]


def sum_nbytes(tree_arg: PyTree[Array | ShapeDtypeStruct]) -> int:
    def nbytes(x: Shaped[Array, '...'] | ShapeDtypeStruct) -> int:
        return math.prod(x.shape) * x.dtype.itemsize

    return tree.reduce(lambda size, x: size + nbytes(x), tree_arg, 0)


def next_divisor_small(dividend: int, min_divisor: int) -> int:
    for divisor in range(min_divisor, int(math.sqrt(dividend)) + 1):
        if dividend % divisor == 0:
            return divisor
    return dividend


def next_divisor_large(dividend: int, min_divisor: int) -> int:
    max_inv_divisor = dividend // min_divisor
    for inv_divisor in range(max_inv_divisor, 0, -1):
        if dividend % inv_divisor == 0:
            return dividend // inv_divisor
    return dividend


def next_divisor(dividend: int, min_divisor: int) -> int:
    """Return divisor >= min_divisor such that dividend % divisor == 0."""
    if dividend == 0:
        return min_divisor
    if min_divisor * min_divisor <= dividend:
        return next_divisor_small(dividend, min_divisor)
    return next_divisor_large(dividend, min_divisor)


def pull_nonbatched(
    axes: PyTree[int | None], tree_arg: PyTree
) -> tuple[PyTree, PyTree]:
    def pull_nonbatched(x: object, axis: int | None) -> object:
        if axis is None:
            return None
        else:
            return x

    return tree.map(pull_nonbatched, tree_arg, axes), tree_arg


def push_nonbatched(
    axes: PyTree[int | None], tree_arg: PyTree, original_tree: PyTree
) -> PyTree[Any]:
    def push_nonbatched(original_x: object, x: object, axis: int | None) -> object:
        if axis is None:
            return original_x
        else:
            return x

    return tree.map(push_nonbatched, original_tree, tree_arg, axes)


def move_axes_out(axes: PyTree[int], tree_arg: PyTree[Array]) -> PyTree[Array]:
    def move_axis_out(x: Shaped[Array, '...'], axis: int) -> Shaped[Array, '...']:
        return jnp.moveaxis(x, axis, 0)

    return tree.map(move_axis_out, tree_arg, axes)


def move_axes_in(axes: PyTree[int], tree_arg: PyTree[Array]) -> PyTree[Array]:
    def move_axis_in(x: Shaped[Array, '...'], axis: int) -> Shaped[Array, '...']:
        return jnp.moveaxis(x, 0, axis)

    return tree.map(move_axis_in, tree_arg, axes)


def batch(tree_arg: PyTree[Array, ' T'], nbatches: int) -> PyTree[Array, ' T']:
    """Split the first axis into two axes, the first of size `nbatches`."""

    def batch(x: Shaped[Array, '...']) -> Shaped[Array, '...']:
        return x.reshape(nbatches, x.shape[0] // nbatches, *x.shape[1:])

    return tree.map(batch, tree_arg)


def unbatch(tree_arg: PyTree[Array, ' T']) -> PyTree[Array, ' T']:
    """Merge the first two axes into a single axis."""

    def unbatch(x: Shaped[Array, '...']) -> Shaped[Array, '...']:
        return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])

    return tree.map(unbatch, tree_arg)


def reduce(
    ufunc: BinaryUfunc,
    x: PyTree[Array, ' T'],
    axes: PyTree[int, ' T'],
    initial: PyTree[Array, ' T'] | None,
) -> PyTree[Array, ' T']:
    """Reduce each array in `x` along the axes in `axes` starting from `initial` using `ufunc.reduce`."""
    if initial is None:

        def reduce(x: Shaped[Array, '...'], axis: int) -> Shaped[Array, '...']:
            return ufunc.reduce(x, axis=axis)

        return tree.map(reduce, x, axes)

    else:

        def reduce(
            x: Shaped[Array, '...'], initial: Shaped[Array, '...'], axis: int
        ) -> Shaped[Array, '...']:
            reduced = ufunc.reduce(x, axis=axis)
            return ufunc(initial, reduced)

        return tree.map(reduce, x, initial, axes)


def identity(
    ufunc: BinaryUfunc, x: PyTree[ShapeDtypeStruct, ' T']
) -> PyTree[Array, ' T']:
    """Get the identity element for `ufunc` and each array in `x`."""

    def identity(x: ShapeDtypeStruct) -> Shaped[Array, '...']:
        identity = identity_for(ufunc, x.dtype)
        return jnp.broadcast_to(identity, x.shape)

    return tree.map(identity, x)


def reduction_dtype(ufunc: BinaryUfunc, input_dtype: DTypeLike) -> DTypeLike:
    """Return the output dtype for a reduction with `ufunc` on inputs of type `dtype`."""
    return ufunc.reduce(jnp.empty(1, input_dtype)).dtype


def identity_for(ufunc: BinaryUfunc, input_dtype: DTypeLike) -> Shaped[Array, '']:
    """Return the identity for ufunc as an array scalar with the right dtype."""
    # get output type from input type, e.g., int8 is accumulated to int32
    dtype = reduction_dtype(ufunc, input_dtype)

    # return as explicitly typed array
    return jnp.array(ufunc.identity, dtype)


def vary(x: Shaped[Array, '*shape'], axes: tuple[str, ...]) -> Shaped[Array, '*shape']:
    """Mark `x` as varying over the manual `shard_map` mesh `axes`."""
    # WORKAROUND(jax<0.8.2): pcast is absent, use its predecessor pvary; once
    # unsupported, delete this function and call `lax.pcast(..., to='varying')`
    if hasattr(lax, 'pcast'):
        return lax.pcast(x, axes, to='varying')
    else:
        return lax.pvary(x, axes)


def varying_axes(x: Shaped[Array, '*shape'] | ShapeDtypeStruct) -> frozenset[str]:
    """Return the manual `shard_map` mesh axes over which `x` varies."""
    aval = typeof(x)
    # WORKAROUND(jax<0.10.0): the axes are in `vma`; once unsupported, delete
    # this function and use `typeof(x).manual_axis_type.varying`
    if hasattr(aval, 'manual_axis_type'):
        return aval.manual_axis_type.varying
    else:
        return aval.vma


def check_same(tree1: PyTree, tree2: PyTree) -> None:
    def check_same(
        x1: Shaped[Array, '*shape'] | ShapeDtypeStruct,
        x2: Shaped[Array, '*shape'] | ShapeDtypeStruct,
    ) -> None:
        assert x1.shape == x2.shape
        assert x1.dtype == x2.dtype

    tree.map(check_same, tree1, tree2)


class NotDefined:
    pass


OVERFLOW_WARNING_ENABLED = ContextVar('OVERFLOW_WARNING_ENABLED', default=True)


@contextmanager
def disable_overflow_warning() -> Generator[None]:
    """Disable the warning `autobatch` emits if it can't respect the memory limit."""
    token = OVERFLOW_WARNING_ENABLED.set(False)
    try:
        yield
    finally:
        OVERFLOW_WARNING_ENABLED.reset(token)


def autobatch(
    func: Callable,
    max_io_nbytes: int,
    in_axes: PyTree[int | None] = 0,
    out_axes: PyTree[int] = 0,
    *,
    return_nbatches: bool = False,
    reduce_ufunc: BinaryUfunc | None = None,
    reduce_vary_axes: tuple[str, ...] = (),
    warn_on_overflow: bool = True,
    result_shape_dtype: PyTree[ShapeDtypeStruct] | type[NotDefined] = NotDefined,
) -> Callable:
    """
    Batch a function such that each batch is smaller than a threshold.

    Parameters
    ----------
    func
        A jittable function with positional arguments only, with inputs and
        outputs pytrees of arrays.
    max_io_nbytes
        The maximum number of input + output bytes in each batch (excluding
        unbatched arguments.)
    in_axes
        A tree matching (a prefix of) the structure of the function input,
        indicating along which axes each array should be batched. A `None` axis
        indicates to not batch an argument.
    out_axes
        The same for outputs (but non-batching is not allowed).
    return_nbatches
        If True, the number of batches is returned as a second output.
    reduce_ufunc
        Function used to reduce the output along the batched axis (e.g.,
        `jax.numpy.add`).
    reduce_vary_axes
        Manual `jax.shard_map` mesh axes over which the reduction accumulator
        varies. Under a `shard_map`, the reduction seed is cast to vary over
        these axes so its type matches the shard-varying loop body, satisfying
        the VMA checker. Ignored unless `reduce_ufunc` is set.
    warn_on_overflow
        If True, a warning is raised if the memory limit could not be
        respected. If nesting, set it only on the innermost `autobatch`, since
        the outer ones don't know how much the inner ones reduce the size.
    result_shape_dtype
        A pytree of dummy arrays matching the expected output. If not provided,
        the function is traced an additional time to determine the output
        structure.

    Returns
    -------
    A function with the same signature as `func`, save for the return value if `return_nbatches`.

    Notes
    -----
    Unless `return_nbatches` or `reduce_ufunc` are set, `autobatch` at given
    arguments is idempotent. Furthermore, `autobatch` can be applied multiple
    times over multiple axes with the same `max_io_nbytes` limit to work on
    multiple axes; in this case it won't unnecessarily loop over additional axes
    if one or more outer `autobatch` are already sufficient.

    To handle memory used in intermediate values: assuming all intermediate
    values have size that scales linearly with the axis batched over, say the
    batched input/output total size is ``batched_size * core_io_size``, and the
    intermediate values have size ``batched_size * core_int_size``, then to take
    them into account divide `max_io_nbytes` by ``(1 + core_int_size /
    core_io_size)``.
    """

    @partial(jit, static_argnames='warning_enabled')
    def jitted_batched_func(*args: PyTree, warning_enabled: bool) -> PyTree:
        return batched_func(
            func,
            args,
            max_io_nbytes=max_io_nbytes,
            in_axes=in_axes,
            out_axes=out_axes,
            return_nbatches=return_nbatches,
            reduce_ufunc=reduce_ufunc,
            reduce_vary_axes=reduce_vary_axes,
            warn_on_overflow=warn_on_overflow and warning_enabled,
            result_shape_dtype=result_shape_dtype,
        )

    @wraps(func)
    def autobatch_wrapper(*args: PyTree) -> PyTree:
        # read the context outside of jit and pass it as static argument, or jax
        # could reuse a trace made with the warning disabled; do so even if
        # `warn_on_overflow=False`, for the sake of any `autobatch` in `func`
        enabled = OVERFLOW_WARNING_ENABLED.get()
        return jitted_batched_func(*args, warning_enabled=enabled)

    return autobatch_wrapper


def output_structure(
    func: Callable, args: tuple[PyTree[Array], ...]
) -> PyTree[ShapeDtypeStruct]:
    """Determine the output structure of `func` without running it."""
    # if `func` uses `autobatch`, here it sees the size before batching
    with disable_overflow_warning():
        return eval_shape(func, *args)


def batched_func(
    func: Callable,
    args: tuple[PyTree[Array], ...],
    *,
    max_io_nbytes: int,
    in_axes: PyTree[int | None],
    out_axes: PyTree[int],
    return_nbatches: bool,
    reduce_ufunc: BinaryUfunc | None,
    reduce_vary_axes: tuple[str, ...],
    warn_on_overflow: bool,
    result_shape_dtype: PyTree[ShapeDtypeStruct] | type[NotDefined],
) -> PyTree[Array] | tuple[PyTree[Array], int]:
    """Implement the wrapper used in `autobatch`."""
    # determine the output structure of the function
    if result_shape_dtype is NotDefined:
        example_result = output_structure(func, args)
    else:
        example_result = result_shape_dtype

    # expand the axes pytrees if they are prefixes
    in_axes = expand_axes(in_axes, args)
    out_axes = expand_axes(out_axes, example_result, none_is_leaf=False)

    # check the axes are valid
    in_axes = normalize_axes(in_axes, args)
    out_axes = normalize_axes(out_axes, example_result)

    # get the size of the batched axis
    size = extract_size((in_axes, out_axes), (args, example_result))

    # split arguments in batched and not batched
    original_args = args
    args, nonbatched_args = pull_nonbatched(in_axes, args)

    # determine the number of batches to respect the memory limit
    total_nbytes = sum_nbytes((args, example_result))
    min_nbatches = total_nbytes // max_io_nbytes + bool(total_nbytes % max_io_nbytes)
    min_nbatches = max(1, min_nbatches)
    nbatches = next_divisor(size, min_nbatches)
    assert 1 <= nbatches <= max(1, size)
    assert size % nbatches == 0
    assert total_nbytes % nbatches == 0

    # warn if the memory limit could not be respected
    batch_nbytes = total_nbytes // nbatches
    if batch_nbytes > max_io_nbytes and warn_on_overflow:
        assert size == nbatches
        msg = f'batch_nbytes = {batch_nbytes:_} > max_io_nbytes = {max_io_nbytes:_}'
        warn(msg)

    # squeeze out the output dims that will be reduced
    if reduce_ufunc is not None:
        example_result = remove_axis(example_result, out_axes, reduce_ufunc)

    if nbatches > 1:
        # prepare arguments for looping
        args = move_axes_out(in_axes, args)
        args = batch(args, nbatches)

        # prepare carry for reduction
        if reduce_ufunc is None:
            initial = None
        else:
            initial = identity(reduce_ufunc, example_result)
            # under a `shard_map`, the loop body output varies over the manual
            # axes while this seed is replicated; mark it varying so the scan's
            # carry types match and the VMA checker is satisfied
            if reduce_vary_axes:
                initial = tree.map(partial(vary, axes=reduce_vary_axes), initial)

        # loop and invoke the function in batches
        loop = partial(
            batching_loop,
            func=func,
            nonbatched_args=nonbatched_args,
            in_axes=in_axes,
            out_axes=out_axes,
            reduce_ufunc=reduce_ufunc,
        )
        reduced_result, result = lax.scan(loop, initial, args)

        # remove auxiliary batching axis and reverse transposition
        if reduce_ufunc is None:
            assert reduced_result is None
            result = unbatch(result)
            result = move_axes_in(out_axes, result)
        else:
            assert result is None
            result = reduced_result

    # trivial case: no batching needed
    else:
        result = func(*original_args)
        if reduce_ufunc is not None:
            result = reduce(reduce_ufunc, result, out_axes, None)

    check_same(example_result, result)

    if return_nbatches:
        return result, nbatches
    return result


def batching_loop(
    initial: PyTree[Array] | None,
    args: PyTree[Array],
    *,
    func: Callable,
    nonbatched_args: PyTree,
    in_axes: PyTree[int | None],
    out_axes: PyTree[int],
    reduce_ufunc: BinaryUfunc | None,
) -> tuple[PyTree[Array], None] | tuple[None, PyTree[Array]]:
    """Implement the batching loop in `autobatch`."""
    # evaluate the function
    args = move_axes_in(in_axes, args)
    args = push_nonbatched(in_axes, args, nonbatched_args)
    result = func(*args)

    # unreduced case: transpose for concatenation and return
    if reduce_ufunc is None:
        result = move_axes_out(out_axes, result)
        return None, result

    # reduced case: reduce starting from initial
    else:
        reduced_result = reduce(reduce_ufunc, result, out_axes, initial)
        return reduced_result, None
