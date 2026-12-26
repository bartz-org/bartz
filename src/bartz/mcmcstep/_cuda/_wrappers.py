# bartz/src/bartz/mcmcstep/_cuda/_wrappers.py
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

"""Python wrappers of the CUDA kernels.

To be used from outside, through `bartz.mcmcstep._cuda`:

- `use_kernels` decides whether to use the kernels
- `update_leaf_indices_and_related_caches` and `loop_over_trees` launch each a
  kernel, in place of the functions with the same names in `bartz.mcmcstep._step`

The kernels are launched as PTX, compiled from the ``.cu`` files when building the
package, see ``config/compile_cuda.py``.
"""

from collections.abc import Callable, Sequence
from functools import cache, partial
from pathlib import Path
from typing import Any, TypeVar
from warnings import warn

import jax
from jax import eval_shape, lax, tree, vmap
from jax import numpy as jnp
from jax.custom_batching import custom_vmap
from jax.extend.backend import backends
from jaxtyping import Array, DTypeLike, Float, Float32, Int32, Shaped, UInt8, UInt32

from bartz._jaxext import jit
from bartz.grove import node_to_leaf_index
from bartz.mcmcstep import _step
from bartz.mcmcstep._moves import Moves
from bartz.mcmcstep._reduction import _gpu_sm_count
from bartz.mcmcstep._state import State, used_trees_mask

executor: Any
try:
    from jax import executor  # ty: ignore[missing-module-member]
except ImportError:
    # WORKAROUND(jax<0.12.2): `jax.executor` was called `jax.experimental.thunky`
    try:
        from jax.experimental import thunky as executor
    except ImportError:
        # WORKAROUND(jax<0.12.1): jax can't launch PTX kernels, do without
        executor = None

# variants of the kernels available as PTX
MAX_COMPONENTS = 4

# threads per block
BLOCK_SIZE = 256

PTX_DIR = Path(__file__).parent / 'ptx'


def use_kernels(state: State) -> bool:
    """Decide whether to use the kernels, following `StepConfig.use_custom_kernels`."""
    setting = state.config.use_custom_kernels
    # the kernels are not worth it without a gpu to run them, because `jax.jit`
    # is slower at calling functions that contain them, even if they are not run
    if setting == 'no' or (setting == 'auto' and 'cuda' not in backends()):
        return False
    problem = find_problem(state)
    if problem is None:
        return True
    elif setting == 'always':
        raise ValueError(problem)
    else:
        if problem == NOT_COMPILED:
            warn(problem)
        return False


NOT_COMPILED = 'the CUDA kernels are not compiled, run `make ptx`'


def find_problem(state: State) -> str | None:
    """Return why the kernels can not be used, `None` if they can."""
    if executor is None:
        return 'the CUDA kernels need jax 0.12.1 or later'
    elif not PTX_DIR.is_dir():
        return NOT_COMPILED

    k = 1 if state.resid.ndim == 1 else state.resid.shape[0]
    if k > MAX_COMPONENTS:
        return f'the CUDA kernels support up to {MAX_COMPONENTS} outcomes, not {k}'

    floats = (jnp.float16, jnp.float32)
    arrays_dtypes = dict(
        X=(state.X, (jnp.uint8,)),
        resid=(state.resid, (jnp.float32,)),
        prec_scale=(state.prec_scale, floats),
        leaf_indices=(state.forest.leaf_indices, (jnp.uint8,)),
        leaf_tree=(state.forest.leaf_tree, floats),
    )
    for name, (array, dtypes) in arrays_dtypes.items():
        if array is not None and array.dtype not in dtypes:
            return f'the CUDA kernels do not support `{name}` in {array.dtype}'
        elif array is not None and array.size == 0:
            return f'the CUDA kernels do not support empty `{name}`'
    return None


@cache
def load_ptx(kernel: str, *variant: int) -> str:
    """Read the PTX of a kernel."""
    name = '_'.join((kernel, *map(str, variant)))
    return (PTX_DIR / f'{name}.ptx').read_text()


def batch_rows(
    func: Callable[..., tuple[Shaped[Array, '...'], ...]],
) -> Callable[..., tuple[Shaped[Array, '...'], ...]]:
    """Make a function that takes and returns batches of rows work under vmap.

    All the arguments and outputs of `func` have a leading axis for the rows,
    which vmap makes longer. The arguments may have fewer rows, each to be used
    for as many consecutive rows of the others.
    """
    func = custom_vmap(func)

    @func.def_vmap
    def rule(
        size: int, in_batched: Sequence[bool], *args: Shaped[Array, '...']
    ) -> tuple[tuple[Shaped[Array, '...'], ...], tuple[bool, ...]]:
        def merge_axes(x: Shaped[Array, '...'], batched: bool) -> Shaped[Array, '...']:
            if batched:
                return x.reshape(size * x.shape[1], *x.shape[2:])
            elif x.shape[0] == 1:
                return x
            else:
                return jnp.tile(x, (size, *[1] * (x.ndim - 1)))

        if size:
            out = func(*map(merge_axes, args, in_batched))
            out = tuple(x.reshape(size, x.shape[0] // size, *x.shape[1:]) for x in out)
        else:
            # jax can't launch kernels on empty arrays
            rows = (
                jnp.empty(x.shape[batched:], x.dtype)
                for x, batched in zip(args, in_batched, strict=True)
            )
            shapes = eval_shape(func, *rows)
            out = tuple(jnp.empty((0, *x.shape), x.dtype) for x in shapes)
        return out, (True,) * len(out)

    return func


def repeat_rows(
    rows: int, *args: Shaped[Array, '...']
) -> tuple[Shaped[Array, '...'], ...]:
    """Repeat the rows of arguments of `batch_rows` that have less than `rows`."""
    return tuple(
        x if x.shape[0] == rows else jnp.repeat(x, rows // x.shape[0], axis=0)
        for x in args
    )


def new_output(shape: tuple[int, ...], dtype: DTypeLike) -> jax.Ref:
    """Make a ref for an output of a kernel."""
    return jax.new_ref(jnp.empty(shape, dtype))


Outputs = TypeVar('Outputs', bound=tuple[Shaped[Array, '...'], ...])


def mark_varying(outputs: Outputs, *inputs: Shaped[Array, '...']) -> Outputs:
    """Mark the outputs of a kernel as varying across devices like the inputs.

    `jax.shard_map` keeps track of this to check the code, but the kernels lose it.
    """
    axes = frozenset[str]().union(*map(varying_axes, inputs))
    outputs = tree.map(
        lambda x: lax.pcast(x, tuple(axes - varying_axes(x)), to='varying'), outputs
    )
    # If a kernel writes in place on a ref marked as varying, its value looks
    # marked here, but it is not anymore when jax later removes the refs. The
    # outputs of a jitted function instead keep the mark.
    return jit(lambda x: x)(outputs)


def varying_axes(x: Shaped[Array, '...']) -> frozenset[str]:
    """Return the axes of the device mesh along which an array varies."""
    return jax.typeof(x).manual_axis_type.varying


@batch_rows
def launch_update_leaf_indices(
    leaf_indices: UInt8[Array, '_rows num_trees n'],
    terms: Int32[Array, '_rows num_trees 7'],
    X: UInt8[Array, '_rows p n'],
    weights: Float[Array, '_rows c n'],
) -> tuple[
    UInt8[Array, 'rows num_trees n'],
    UInt32[Array, 'rows num_trees 2'],
    Float32[Array, 'rows num_trees c 2'],
]:
    """Launch the kernel in ``update_leaf_indices.cu``."""
    rows = max(x.shape[0] for x in (leaf_indices, terms, X, weights))
    leaf_indices, terms = repeat_rows(rows, leaf_indices, terms)
    _, num_trees, n = leaf_indices.shape
    x_rows, p, _ = X.shape
    w_rows, c, _ = weights.shape

    block_items = BLOCK_SIZE * 128
    tree_blocks = -(-n // block_items)
    half_weights = weights.dtype == jnp.float16
    sizes = (n, rows, num_trees, p, x_rows, w_rows)
    sizes += (tree_blocks, block_items, half_weights)

    @executor.jit
    def launch(*refs: jax.Ref) -> None:
        *_, counts, sums, _ = refs
        executor.memzero(counts)
        executor.memzero(sums)
        executor.ptx_kernel(
            *refs,
            written=(True, False, False, False, True, True, False),
            kernel_name='update_leaf_indices',
            ptx=load_ptx('update_leaf_indices', c),
            grid_dim=(rows * num_trees * tree_blocks, 1, 1),
            block_dim=(BLOCK_SIZE, 1, 1),
        )

    # the buffers can't be empty
    if c == 0:
        weights = jnp.empty((1, 1, 1))
    out = jax.new_ref(leaf_indices)
    counts = new_output((rows, num_trees, 2), jnp.uint32)
    sums = new_output((rows, num_trees, max(c, 1), 2), jnp.float32)
    launch(out, X, terms, weights, counts, sums, jnp.array(sizes))
    outputs = out[...], counts[...], sums[...][:, :, :c, :]
    return mark_varying(outputs, leaf_indices, X, terms, weights)


@vmap
def set_move_sums(
    tree: Shaped[Array, '*k_k max_num_leaves'],
    moves: Moves,
    grown: Shaped[Array, '*k_k 2'],
) -> tuple[Shaped[Array, '*k_k max_num_leaves'], Shaped[Array, '*k_k 3']]:
    """Set per-leaf sums in the children of a grow move, and get them for any move."""
    cached = tree.at[..., moves.lr_leaves].get(mode='fill', fill_value=0)
    lr = jnp.where(moves.grow, grown, cached)
    return tree.at[..., moves.lr_leaves].set(lr), _step.append_total(lr)


def update_leaf_indices_and_related_caches(
    state: State, moves: Moves
) -> _step.LeafIndicesAndRelatedCaches:
    """Implement the function in `bartz.mcmcstep._step` with a kernel."""
    forest = state.forest
    num_trees, n = forest.leaf_indices.shape

    flags = forest.to_prune + 2 * moves.grow
    used = used_trees_mask(forest)
    if used is not None:
        flags *= used
    terms = (
        flags,
        forest.move_node,
        node_to_leaf_index(forest.move_node),
        *moves.lr_leaves.T,
        moves.grow_var,
        moves.grow_split,
    )
    if state.prec_scale is None:
        weights = jnp.empty((0, n))
    else:
        weights = state.prec_scale.reshape(-1, n)
    leaf_indices, counts, sums = launch_update_leaf_indices(
        forest.leaf_indices[None],
        jnp.stack(terms, axis=-1).astype(jnp.int32)[None],
        state.X[None],
        weights[None],
    )
    counts, sums = counts.squeeze(0), sums.squeeze(0)
    if state.config.data_sharded:
        counts, sums = lax.psum((counts, sums), 'data')

    count_tree, move_counts = forest.count_tree, None
    if count_tree is not None:
        count_tree = _step.apply_moves_to_leaf_sums(
            count_tree, forest.to_prune, forest.move_node
        )
        count_tree, lrt = set_move_sums(count_tree, moves, counts)
        move_counts = _step.Counts(lrt=lrt)

    prec_tree, move_prec = forest.prec_tree, None
    if state.prec_scale is not None:
        assert prec_tree is not None
        prec_tree = _step.apply_moves_to_leaf_sums(
            prec_tree, forest.to_prune, forest.move_node
        )
        *kk, _ = state.prec_scale.shape
        prec_tree, lrt = set_move_sums(
            prec_tree, moves, sums.reshape(num_trees, *kk, 2)
        )
        move_prec = lrt[..., 2]

    return _step.LeafIndicesAndRelatedCaches(
        leaf_indices=leaf_indices.squeeze(0),
        count_tree=count_tree,
        move_counts=move_counts,
        prec_tree=prec_tree,
        move_prec=move_prec,
    )


def row_blocks(n: int, rows: int) -> tuple[int, int, int]:
    """Divide the datapoints of each row between blocks of threads.

    All the blocks of a row must be running at the same time, because they wait
    for each other. The limits on the registers and memory of the kernel imply
    that at least two blocks of `BLOCK_SIZE` threads fit in a multiprocessor, or
    one of twice as many.

    Parameters
    ----------
    n
        The number of datapoints in a row.
    rows
        The number of rows.

    Returns
    -------
    row_blocks : int
        The number of blocks per row.
    block_items : int
        The number of datapoints per block.
    block_size : int
        The number of threads per block.
    """
    thread_items = 8  # loaded at once by a thread
    if n <= 2 * BLOCK_SIZE * thread_items:
        # small enough for one large block, which does not need to wait
        return 1, 2 * BLOCK_SIZE * thread_items, 2 * BLOCK_SIZE
    else:
        quantum = BLOCK_SIZE * thread_items
        max_blocks = max(1, 2 * _gpu_sm_count() // rows)
        row_blocks = min(-(-n // quantum), max_blocks)
        block_items = -(-n // (row_blocks * quantum)) * quantum
        return -(-n // block_items), block_items, BLOCK_SIZE


# Limit on the shared memory of a block. The multiprocessors with the least memory
# have 64 KiB, that should fit two blocks.
MAX_SHARED_BYTES = 30 << 10


def loop_shared_memory(num_leaves: int, k: int) -> tuple[int, int]:
    """Set the size of the histogram in shared memory of `loop_over_trees`.

    Parameters
    ----------
    num_leaves
        The maximum number of leaves in a tree.
    k
        The number of components of the outcome.

    Returns
    -------
    column_shift : int
        The logarithm in base 2 of the number of columns of the histogram.
    shared_bytes : int
        The size of the shared memory.
    """
    for column_shift in reversed(range(6)):
        # the histogram, two arrays like its columns, and a few terms
        num_floats = num_leaves * k * (2**column_shift + 2) + k * k + 7 * k + 1
        if 4 * num_floats <= MAX_SHARED_BYTES:
            break
    return column_shift, 4 * num_floats


def launch_loop_over_trees(  # noqa: PLR0917, because of `custom_vmap`
    resid: Float32[Array, '_rows k n'],
    leaf_indices: UInt8[Array, '_rows num_trees n'],
    order: UInt32[Array, '_rows num_trees'],
    used_trees: Int32[Array, ' _rows'],
    tree_terms: Float32[Array, '_rows num_trees num_tree_terms'],
    leaf_terms: Float32[Array, '_rows num_trees max_num_leaves num_leaf_terms'],
    units: Float32[Array, '_rows num_units'],
    weights: Float[Array, '_rows 1']
    | Float[Array, '_rows 1 n']
    | Float[Array, '_rows k k n'],
    *,
    half_leaves: bool,
) -> tuple[
    Float32[Array, 'rows k n'],
    Float32[Array, 'rows num_trees k max_num_leaves'],
    Float32[Array, 'rows num_trees 3'],
]:
    """Launch the kernel in ``loop_over_trees.cu``, wrap with `batch_rows`."""
    args = (resid, leaf_indices, order, used_trees, tree_terms, leaf_terms, units)
    w_rows, *_ = weights.shape
    rows = max(w_rows, *(x.shape[0] for x in args))
    resid, *inputs = repeat_rows(rows, *args)
    _, k, n = resid.shape
    _, num_trees, num_leaves, _ = leaf_terms.shape
    weights_kind = weights.ndim - 2

    blocks, block_items, block_size = row_blocks(n, rows)
    column_shift, shared_bytes = loop_shared_memory(num_leaves, k)
    half_weights = weights.dtype == jnp.float16
    sizes = (n, rows, num_trees, num_leaves, w_rows, blocks, block_items)
    sizes += (column_shift, half_leaves, half_weights)
    scratch_shapes = (
        jax.ShapeDtypeStruct((rows, num_trees, num_leaves, k), jnp.float32),
        jax.ShapeDtypeStruct((rows, num_trees), jnp.int32),
    )

    @executor.jit(scratch_shapes=scratch_shapes)
    def launch(*refs: jax.Ref) -> None:
        resid, *inputs, sizes, leaf_tree, moves, sums, arrived = refs
        for ref in (leaf_tree, moves, sums, arrived):
            executor.memzero(ref)
        executor.ptx_kernel(
            *(resid, *inputs, leaf_tree, moves, sums, arrived, sizes),
            written=(True, *[False] * len(inputs), *[True] * 4, False),
            kernel_name='loop_over_trees',
            ptx=load_ptx('loop_over_trees', k, weights_kind),
            grid_dim=(rows * blocks, 1, 1),
            block_dim=(block_size, 1, 1),
            shmem_bytes=shared_bytes,
        )

    out = jax.new_ref(resid)
    leaf_tree = new_output((rows, num_trees, k, num_leaves), jnp.float32)
    moves = new_output((rows, num_trees, 3), jnp.float32)
    launch(out, *inputs, weights, jnp.array(sizes), leaf_tree, moves)
    outputs = out[...], leaf_tree[...], moves[...]
    return mark_varying(outputs, resid, *inputs, weights)


def loop_over_trees(
    resid: Float32[Array, ' n'] | Float32[Array, 'k n'],
    at: _step.SeqStageInAllTrees,
    pts: _step.SeqStageInPerTree,
    used_trees: Int32[Array, ''] | None,
) -> tuple[Float32[Array, ' n'] | Float32[Array, 'k n'], _step.SeqStageOutPerTree]:
    """Implement the function in `bartz.mcmcstep._step` with a kernel."""
    num_trees, *_, num_leaves = pts.leaf_tree.shape
    *_, n = resid.shape
    k = resid.size // n
    move = pts.move

    # bring the terms of all models to the shape of the multivariate one, with
    # the leaves right after the trees; the last leaf is the parent node
    centered = pts.prelf.centered_leaves.reshape(num_trees, k, -1).mT
    factor = pts.prelf.mean_factor.reshape(num_trees, k, k, -1)
    factor = jnp.moveaxis(factor, -1, 1)
    leaf_tree = at.leaf_unit[..., None] * pts.leaf_tree
    leaf_tree = leaf_tree.reshape(num_trees, k, num_leaves).mT
    if at.error_cov_inv is None:
        factor = factor.mT
        offset = pts.prec_tree[:, :, None] * leaf_tree
        error_cov_inv = jnp.zeros((k, k))
    else:
        offset = jnp.einsum(
            'ab,tabl,tlb->tla', at.error_cov_inv, pts.prec_tree, leaf_tree
        )
        error_cov_inv = at.error_cov_inv

    lr_leaves = jnp.minimum(move.lr_leaves, num_leaves - 1)
    assert move.log_trans_prior_ratio is not None
    scalars = (
        pts.prelkv.log_sqrt_term,
        move.log_trans_prior_ratio,
        move.logu,
        move.grow,
        move.allowed,
        *move.lr_leaves.T,
    )
    tree_terms = (
        jnp.stack([x.astype(jnp.float32) for x in scalars], axis=-1),
        pts.prelkv.lrt,
        jnp.take_along_axis(offset, lr_leaves[:, :, None], axis=1),
        factor[:, -1, :, :],
        centered[:, -1, :],
    )
    leaf_terms = (
        offset,
        factor[:, :-1, :, :].reshape(num_trees, num_leaves, k * k),
        centered[:, :-1, :],
        leaf_tree,
    )

    if at.leaf_quantization is None:
        quantum = jnp.zeros(())
    else:
        # see `bartz.mcmcstep._step.accept_move_and_sample_leaves`
        nmant = jnp.finfo(resid.dtype).nmant
        quantum = (at.resid_eff_scale / at.leaf_unit) * 2.0 ** (
            at.leaf_quantization - nmant
        )
    units = [jnp.broadcast_to(x, k) for x in (at.resid_unit, at.leaf_unit, quantum)]

    if at.prec_scale is None:
        weights = jnp.empty(1)
    elif at.prec_scale.ndim == 1:
        weights = at.prec_scale[None, :]
    else:
        weights = at.prec_scale
    if used_trees is None:
        used_trees = jnp.array(num_trees)

    half_leaves = pts.leaf_tree.dtype == jnp.float16
    launch = batch_rows(partial(launch_loop_over_trees, half_leaves=half_leaves))
    resid_rows, new_leaf_tree, moves = launch(
        resid.reshape(1, k, n),
        at.leaf_indices[None],
        pts.tree_index.astype(jnp.uint32)[None],
        used_trees[None],
        jnp.concatenate([x.reshape(num_trees, -1) for x in tree_terms], axis=-1)[None],
        jnp.concatenate(leaf_terms, axis=-1)[None],
        jnp.concatenate([*units, error_cov_inv.reshape(-1)])[None],
        weights[None],
    )
    acc, to_prune, log_lk_ratio = moves.squeeze(0).T
    return resid_rows.reshape(resid.shape), _step.SeqStageOutPerTree(
        acc=acc.astype(bool),
        to_prune=to_prune.astype(bool),
        leaf_tree=new_leaf_tree.reshape(pts.leaf_tree.shape).astype(
            pts.leaf_tree.dtype
        ),
        log_lk_ratio=log_lk_ratio if at.save_ratios else None,
    )
