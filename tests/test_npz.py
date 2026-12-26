# bartz/tests/test_npz.py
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

"""Test the npz archives written by `Bart.save_npz` and `bcf.save_npz`.

``tests/npz/`` holds an archive per model and format version, written by
``python -m tests.test_npz [bart] [bcf]`` for the current format, together
with the predictions of the model that wrote it. See
`test_schema_matches_archive`.
"""

import json
import re
import sys
from argparse import ArgumentParser
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any, NotRequired, TypedDict
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd
import pytest
from jax import numpy as jnp
from jax import random, vmap
from jaxtyping import Array, Float, Float32, Real, UInt

from bartz import Bart
from bartz._jaxext import Module, minimal_unsigned_dtype, split
from bartz.bcf import bcf
from bartz.debug._prior import sample_forest_structure
from bartz.debug._traceconv import compress_leaf_tree
from bartz.grove import node_to_leaf_index
from bartz.npz import serializable
from bartz.npz._npz import (
    FORMAT_VERSION,
    META_KEY,
    Json,
    decode,
    encode,
    load_npz,
    save_npz,
)
from bartz.npz._npz_upgrades import (
    compress_leaf_indices,
    upgrade_bartz_0_14,
    upgrade_bartz_0_15,
    z_test,
)
from bartz.npz._npz_upgrades import compress_leaf_tree as upgrade_compress_leaf_tree
from bartz.prepcovars import RangeEvenBinner
from tests.util import assert_array_equal, assert_close_matrices

ARCHIVE_DIR = Path(__file__).parent / 'npz'

# sha256 of the archives of released formats, which must not change
FROZEN = {
    'bcf_v0.npz': '57b3ade0791bf13dde38b65d41cc1bdec34bda33a132a9196b5c9466bd6e1123',
    'bcf_v0.outputs.npz': 'db73ea736b194edb8d499e394b8a60d75a14b544c002d47e9d1e5dbd1165e25e',
    'bart_v1.npz': '9eebaaf988cd9abda66c936815c935143b21747f280bf2869f5fac51e78d1ca9',
    'bart_v1.outputs.npz': '2a579e63d8f3d6fe1756db0345016435149fdbf212256af57928be71360982c3',
    'bcf_v1.npz': 'be685f1157cdb0d8c1badbaa1f5de1d29d4c1678661c065271933045c01562bb',
    'bcf_v1.outputs.npz': 'b980cdc25f22cbc53533ebb2713f991fcd31bd6d538bd9b8ab467b17c42e3a16',
    'bart_v2.npz': 'f835dd74d7bcb31fab509edcc496b7f6d3db4ca21465c9ebb370c6fe6ac9e2a6',
    'bart_v2.outputs.npz': 'a9dca9a92ee7284a35eee0f655f05d42b366d99b82c878d1a2983017727ff8e5',
    'bcf_v2.npz': 'dca9b782c3ba9df9ec234919e56961610ecbc7b5be0f0d4b5da10c4c03633ede',
    'bcf_v2.outputs.npz': '11b0134086547e2b6a527f04d587e81bdddd9cf45db60b835a3e3e758128c094',
}


class Inputs(TypedDict):
    """The test points of the predictions saved next to an archive."""

    x: Float32[np.ndarray, 'n p']
    pihat: NotRequired[Float32[np.ndarray, ' n']]


def make_bart() -> tuple[Bart, Inputs]:
    """Fit a small `Bart` on a dataframe, deterministically."""
    keys = split(random.key(0), 3)
    n, p = 20, 2
    x = random.normal(keys.pop(), (n, p))
    y = x[:, 0] + random.normal(keys.pop(), (n,))
    x_train = pd.DataFrame(np.asarray(x), columns=['a', 'b'])
    model = Bart(
        x_train,
        y,
        num_trees=3,
        maxdepth=2,
        n_save=2,
        n_burn=2,
        num_chains=2,
        pbar=False,  # the tqdm callback has a random bar id
        init_kw=dict(leaf_dtype=jnp.float32),  # the default depends on the platform
        seed=keys.pop(),
    )
    return model, Inputs(x=np.asarray(x))


def predict_bart(model: Bart, inputs: Inputs) -> dict[str, Array]:
    """Compute the predictions saved next to an archive to check loading it."""
    x = pd.DataFrame(inputs['x'], columns=['a', 'b'])
    return dict(yhat=model.predict(x, kind='mean_samples'))


def make_bcf() -> tuple[bcf, Inputs]:
    """Fit a small `bcf` with test predictions, deterministically."""
    keys = split(random.key(0), 5)
    n, p = 20, 2
    x = random.normal(keys.pop(), (n, p))
    z = random.bernoulli(keys.pop(), 0.5, (n,)).astype(float)
    pihat = random.uniform(keys.pop(), (n,), minval=0.2, maxval=0.8)
    y = x[:, 0] + z + random.normal(keys.pop(), (n,))
    model = bcf(
        x,
        y,
        z,
        pihat_train=pihat,
        x_test=x,
        z_test=z,
        pihat_test=pihat,
        num_trees_mu=2,
        num_trees_tau=2,
        ndpost=2,
        nskip=2,
        num_chains=2,
        seed=keys.pop(),
    )
    return model, Inputs(x=np.asarray(x), pihat=np.asarray(pihat))


def predict_bcf(model: bcf, inputs: Inputs) -> dict[str, Array]:
    """Compute the predictions saved next to an archive to check loading it."""
    pred = model.predict(inputs['x'], pihat_test=inputs['pihat'])
    return dict(mu=pred['mu'], tau=pred['tau'], sigma=model.sigma_trace)


@dataclass(frozen=True)
class ModelSpec:
    """How to make and check a model type in the archive tests."""

    cls: type[Bart] | type[bcf]
    make: Callable[[], tuple[Any, Inputs]]
    predict: Callable[[Any, Inputs], dict[str, Array]]


MODELS = dict(
    bart=ModelSpec(Bart, make_bart, predict_bart),
    bcf=ModelSpec(bcf, make_bcf, predict_bcf),
)

ARCHIVE_NAME = re.compile(r'(?P<model>\w+)_v(?P<version>\d+)\.npz')

ARCHIVES = sorted(
    path.name for path in ARCHIVE_DIR.iterdir() if ARCHIVE_NAME.fullmatch(path.name)
)


def archive_path(name: str) -> Path:
    """Return the path of the committed archive of model `name` in the current format."""
    return ARCHIVE_DIR / f'{name}_v{FORMAT_VERSION}.npz'


def outputs_path(archive: Path) -> Path:
    """Return the path of the outputs saved together with `archive`."""
    return archive.with_suffix('.outputs.npz')


def read_archive(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read the metadata, without the bartz version, and the arrays of an archive."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data[META_KEY])
        arrays = {k: data[k] for k in data.files if k != META_KEY}
    del meta['bartz_version']
    return meta, arrays


def schema(node: Json, arrays: dict[str, np.ndarray]) -> Json:
    """Replace the arrays with their dtype and shape, and the scalars with their type."""
    if type(node) is list:
        return [schema(v, arrays) for v in node]
    elif type(node) is dict and node.get('type') == 'array':
        array = arrays[node['key']]
        return dict(type='array', dtype=str(array.dtype), shape=list(array.shape))
    elif type(node) is dict:
        return {k: schema(v, arrays) for k, v in node.items()}
    else:
        return type(node).__name__


@pytest.mark.parametrize('name', MODELS)
def test_schema_matches_archive(name: str, tmp_path: Path) -> None:
    """Check a freshly saved model has the same schema as the committed archive.

    If this fails, the file format changed:

    - if the current archives are not in `FROZEN` (format unreleased),
      regenerate them with ``python -m tests.test_npz <model>``
    - else add a step to `bartz.npz._npz_upgrades.UPGRADES` (this bumps the format
      version) and regenerate

    In both cases, update the last step so the older archives still pass. A
    field changing meaning is a format change even if this test passes.
    """
    path = tmp_path / 'model.npz'
    model, _ = MODELS[name].make()
    model.save_npz(path)
    meta, arrays = read_archive(path)
    committed_meta, committed_arrays = read_archive(archive_path(name))
    assert schema(meta, arrays) == schema(committed_meta, committed_arrays)


@pytest.mark.parametrize('name', MODELS)
def test_resave_archive(name: str, tmp_path: Path) -> None:
    """Check loading and saving again the committed archive reproduces it."""
    path = tmp_path / 'model.npz'
    MODELS[name].cls.load_npz(archive_path(name)).save_npz(path)
    meta, arrays = read_archive(path)
    committed_meta, committed_arrays = read_archive(archive_path(name))
    assert meta == committed_meta
    assert arrays.keys() == committed_arrays.keys()
    for key, array in arrays.items():
        assert_array_equal(array, committed_arrays[key], err_msg=key)


@pytest.mark.parametrize('archive', ARCHIVES)
def test_archive_outputs(archive: str, tmp_path: Path) -> None:
    """Check the archives of all formats predict as the model that wrote them.

    Also check after saving again in the current format.
    """
    path = ARCHIVE_DIR / archive
    match = ARCHIVE_NAME.fullmatch(archive)
    assert match is not None
    spec = MODELS[match['model']]
    model = spec.cls.load_npz(path)
    resaved = tmp_path / 'model.npz'
    model.save_npz(resaved)
    with np.load(outputs_path(path), allow_pickle=False) as data:
        expected = dict(data)
    inputs = Inputs(x=expected.pop('x'))
    if 'pihat' in expected:
        inputs['pihat'] = expected.pop('pihat')
    for loaded in model, spec.cls.load_npz(resaved):
        outputs = spec.predict(loaded, inputs)
        assert outputs.keys() == expected.keys()
        for key, value in outputs.items():
            assert_close_matrices(
                value,
                expected[key],
                rtol=1e-6,
                err_msg=f'{key}, if the format changed see test_schema_matches_archive',
            )


@pytest.mark.parametrize(
    ('archive', 'forests'),
    [('bart_v1.npz', ('forest',)), ('bcf_v1.npz', ('forest', 'forest_tau'))],
)
def test_upgrade_used_trees(archive: str, forests: tuple[str, ...]) -> None:
    """Check the archives older than `Forest.used_trees` load with all the trees in use."""
    match = ARCHIVE_NAME.fullmatch(archive)
    assert match is not None
    model = MODELS[match['model']].cls.load_npz(ARCHIVE_DIR / archive)
    state = model._mcmc_state
    assert state is not None
    for name in forests:
        assert getattr(state, name).used_trees is None, name
    assert state.config.random_tree_scan is False
    assert state.config.sequential_block_size is None
    assert state.config.parallel_block_size is None


@pytest.mark.parametrize('archive', ['bart_v2.npz', 'bcf_v2.npz'])
def test_upgrade_use_custom_kernels(archive: str) -> None:
    """Check the archives older than the CUDA kernels load with the kernels off."""
    match = ARCHIVE_NAME.fullmatch(archive)
    assert match is not None
    model = MODELS[match['model']].cls.load_npz(ARCHIVE_DIR / archive)
    state = model._mcmc_state
    assert state is not None
    assert state.config.use_custom_kernels == 'no'


@pytest.mark.parametrize(
    ('archive', 'forests'),
    [
        ('bart_v1.npz', {'forest': ''}),
        ('bcf_v1.npz', {'forest': '/mu', 'forest_tau': '/tau'}),
    ],
)
def test_upgrade_sum_trees_prior(archive: str, forests: dict[str, str]) -> None:
    """Check the leaf precisions of older archives load as those of the sums of trees.

    `forests` maps each forest in the MCMC state to the suffix of the keys of
    its traces.
    """
    match = ARCHIVE_NAME.fullmatch(archive)
    assert match is not None
    path = ARCHIVE_DIR / archive
    model = MODELS[match['model']].cls.load_npz(path)
    _, old = read_archive(path)

    def get(obj: object, key: str) -> Any:  # noqa: ANN401
        """Get the object the key of an array of the old archive refers to."""
        key = key.replace('leaf_prior_cov_inv', 'sum_trees_prior_cov_inv')
        for name in key.split('/'):
            obj = getattr(obj, name)
        return obj

    for name, suffix in forests.items():
        prior_key = f'_mcmc_state/{name}/leaf_prior_cov_inv'
        prior = get(model, prior_key)
        *_, num_trees, _ = get(model, f'_mcmc_state/{name}').split_tree.shape

        # the precision of a leaf is the one of the sum times the trees
        old_keys = (
            f'{prior_key}/value',
            f'_main_trace{suffix}/leaf_prior_cov_inv',
            f'_burnin_trace{suffix}/leaf_prior_cov_inv',
        )
        for key in old_keys:
            assert_close_matrices(
                get(model, key) * num_trees, old[key], rtol=1e-6, err_msg=key
            )

        # so the rate of its prior is smaller by the same factor
        if prior.rate is not None:
            key = f'{prior_key}/rate'
            assert_close_matrices(prior.rate / num_trees, old[key], rtol=1e-6)


def test_upgrade_sum_trees_prior_anywhere() -> None:
    """Check the leaf precisions are converted wherever they are in an archive.

    But for a burn-in trace away from its main trace, which can not be.
    """
    # the archive with a prior on the leaf precision
    meta, old = read_archive(ARCHIVE_DIR / 'bcf_v1.npz')
    fields = meta['root']['fields']

    # e.g., what a custom callback could hold on to
    nested = dict(
        type='dict',
        items=dict(
            states=dict(type='tuple', items=[fields['_mcmc_state']]),
            traces=[fields['_main_trace']],
        ),
    )
    upgraded = upgrade_bartz_0_15(*upgrade_bartz_0_14(nested, old))
    obj: Any = decode(*upgraded, set())

    (state,) = obj['states']
    (main,) = obj['traces']
    *_, num_trees, _ = state.forest.split_tree.shape

    prior = state.forest.sum_trees_prior_cov_inv
    key = '_mcmc_state/forest/leaf_prior_cov_inv'
    assert_close_matrices(prior.value * num_trees, old[f'{key}/value'], rtol=1e-6)
    assert_close_matrices(prior.rate / num_trees, old[f'{key}/rate'], rtol=1e-6)

    assert_close_matrices(
        main.mu.sum_trees_prior_cov_inv * num_trees,
        old['_main_trace/mu/leaf_prior_cov_inv'],
        rtol=1e-6,
    )

    traces = [fields['_main_trace'], fields['_burnin_trace']]
    with pytest.raises(ValueError, match='cannot load a BurninTrace'):
        upgrade_bartz_0_14(traces, old)


def test_upgrade_sum_trees_prior_custom_class() -> None:
    """Check a custom class is refused if it has a leaf precision, else left alone.

    Like a subclass of a trace, and a callback, respectively. The classes of
    bartz within a custom class are converted.
    """
    meta, old = read_archive(ARCHIVE_DIR / 'bcf_v1.npz')
    forest = meta['root']['fields']['_mcmc_state']['fields']['forest']

    subclass = dict(forest, cls='Subclass')
    with pytest.raises(ValueError, match="cannot load the custom class 'Subclass'"):
        upgrade_bartz_0_14(subclass, old)

    holder = dict(type='module', cls='Holder', fields=dict(forest=forest, note='a'))
    root, _ = upgrade_bartz_0_14(holder, old)
    assert root['cls'] == 'Holder'
    assert root['fields']['note'] == 'a'
    assert 'sum_trees_prior_cov_inv' in root['fields']['forest']['fields']


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('_binary_mask', dict(type='array', key='_binary_mask')),
        ('sums', dict(type='dict', items=dict(peff=dict(type='array', key='peff')))),
    ],
)
def test_upgrade_peff_binary_mask_custom_class(field: str, value: Json) -> None:
    """Check a custom class is refused if it has a field that changes, else left alone.

    Like a subclass of `Bart` or `StatsAccumulator`.
    """
    subclass = dict(type='module', cls='Subclass', fields={field: value})
    match = f"cannot load the custom class 'Subclass'.+`{field}`"
    with pytest.raises(ValueError, match=match):
        upgrade_bartz_0_14(subclass, {})

    other = dict(type='module', cls='Other', fields=dict(sums=None, note='a'))
    root, _ = upgrade_bartz_0_14(other, {})
    assert root == other


def compress_vector_leaves(
    split_tree: UInt[Array, '*trees max_num_leaves'], leaf_tree: Float[Array, '...']
) -> Float[Array, '...']:
    """Apply `compress_leaf_tree` to each component of the leaves."""
    func = partial(compress_leaf_tree, split_tree)
    for _ in range(leaf_tree.ndim - split_tree.ndim):
        func = vmap(func, in_axes=-2, out_axes=-2)
    return func(leaf_tree)


@pytest.mark.parametrize(
    ('archive', 'traces'),
    [
        ('bart_v1.npz', ('_main_trace',)),
        ('bcf_v1.npz', ('_main_trace/mu', '_main_trace/tau')),
    ],
)
def test_upgrade_leaf_layout_traces(archive: str, traces: tuple[str, ...]) -> None:
    """Check the leaves in the traces of older archives load in the current layout."""
    match = ARCHIVE_NAME.fullmatch(archive)
    assert match is not None
    path = ARCHIVE_DIR / archive
    model = MODELS[match['model']].cls.load_npz(path)
    _, old = read_archive(path)
    for key in traces:
        trace: Any = model
        for name in key.split('/'):
            trace = getattr(trace, name)
        leaf_tree = jnp.asarray(old[f'{key}/leaf_tree'])
        assert trace.leaf_tree.shape[-1] == leaf_tree.shape[-1] // 2
        assert_array_equal(
            trace.leaf_tree,
            compress_vector_leaves(trace.split_tree, leaf_tree),
            err_msg=key,
        )


@pytest.mark.parametrize(
    ('archive', 'forests'),
    [('bart_v1.npz', ('forest',)), ('bcf_v1.npz', ('forest', 'forest_tau'))],
)
def test_upgrade_leaf_layout_state(archive: str, forests: tuple[str, ...]) -> None:
    """Check the forests of older archives load consistent in the current layout."""
    match = ARCHIVE_NAME.fullmatch(archive)
    assert match is not None
    path = ARCHIVE_DIR / archive
    state = MODELS[match['model']].cls.load_npz(path)._mcmc_state
    assert state is not None
    _, old = read_archive(path)
    num_pending = 0
    for name in forests:
        forest = getattr(state, name)
        *_, max_num_leaves = forest.split_tree.shape
        num_pending += forest.to_prune.sum()

        # the leaf indices get to the same leaf values
        assert forest.leaf_indices.dtype == jnp.uint8
        old_values = jnp.take_along_axis(
            old[f'_mcmc_state/{name}/leaf_tree'],
            old[f'_mcmc_state/{name}/leaf_indices'],
            axis=-1,
        )
        values = jnp.take_along_axis(forest.leaf_tree, forest.leaf_indices, axis=-1)
        assert_array_equal(values, old_values, err_msg=name)

        # the caches match the leaf indices
        count = jnp.vectorize(
            partial(jnp.bincount, length=max_num_leaves), signature='(n)->(h)'
        )
        if forest.count_tree is not None:
            assert_array_equal(
                forest.count_tree,
                count(forest.leaf_indices).astype(jnp.uint32),
                err_msg=name,
            )
        if forest.prec_tree is not None:
            old_prec = jnp.take_along_axis(
                old[f'_mcmc_state/{name}/prec_tree'],
                old[f'_mcmc_state/{name}/leaf_indices'],
                axis=-1,
            )
            prec = jnp.take_along_axis(forest.prec_tree, forest.leaf_indices, axis=-1)
            assert_array_equal(prec, old_prec, err_msg=name)
            empty = count(forest.leaf_indices) == 0
            assert not jnp.any(forest.prec_tree[empty]), name

    # the check covers trees with a prune yet to be applied to the leaf indices
    assert num_pending > 0


def test_upgrade_leaf_layout_custom_class() -> None:
    """Check a custom class with leaves is refused, e.g., a trace of trees only."""
    meta, old = read_archive(ARCHIVE_DIR / 'bart_v1.npz')
    trace = meta['root']['fields']['_main_trace']
    names = ('leaf_tree', 'var_tree', 'split_tree')
    custom = dict(trace, cls='Custom', fields={k: trace['fields'][k] for k in names})
    with pytest.raises(ValueError, match=r"'Custom'.+`leaf_tree` needs a conversion"):
        upgrade_bartz_0_14(custom, old)


@pytest.mark.parametrize('kshape', [(), (2,), (2, 2)])
def test_upgrade_compress_leaf_tree(keys: split, kshape: tuple[int, ...]) -> None:
    """Check the conversion of the leaves on trees deeper than the archives'."""
    maxdepth = 5
    shape = (3, 50)
    split_tree = sample_forest_structure(
        keys.pop(),
        shape,
        max_split=jnp.full(3, 10, jnp.uint8),
        p_nonterminal=jnp.full(maxdepth, 0.8),
    ).split_tree
    leaf_tree = random.normal(
        keys.pop(), (*shape, *kshape, 2 ** (maxdepth + 1)), jnp.float16
    )
    assert_array_equal(
        upgrade_compress_leaf_tree(np.asarray(split_tree), np.asarray(leaf_tree)),
        compress_vector_leaves(split_tree, leaf_tree),
    )


@pytest.mark.parametrize(
    ('max_num_leaves', 'dtype'), [(32, np.uint8), (256, np.uint16), (512, np.uint16)]
)
def test_upgrade_compress_leaf_indices(max_num_leaves: int, dtype: type) -> None:
    """Check the conversion of the leaf indices, and their type."""
    nodes = np.arange(1, 2 * max_num_leaves, dtype=dtype)
    indices = compress_leaf_indices(nodes, max_num_leaves)
    assert indices.dtype == minimal_unsigned_dtype(max_num_leaves - 1)
    assert_array_equal(indices, node_to_leaf_index(jnp.asarray(nodes)), strict=False)


def range_even_archive(
    x: Real[Array, 'p n'], max_bins: int
) -> tuple[Json, dict[str, np.ndarray]]:
    """Make the archive of a `RangeEvenBinner` as saved by bartz 0.14.

    That is, with cutpoints also on the constant predictors.
    """
    arrays: dict[str, Array] = {}
    root = encode(RangeEvenBinner(x, max_bins=max_bins), '', arrays)
    old = {k: np.asarray(v) for k, v in arrays.items()}
    old = dict(old, max_split=np.full_like(old['max_split'], max_bins - 1))
    return root, old


@pytest.mark.parametrize(
    ('dtype', 'c'),
    [
        (np.float32, 5.0),
        (np.float32, -3.7),
        (np.float32, 1e-20),
        (np.float32, 0.0),
        (np.int32, 7),
    ],
)
def test_upgrade_range_even_constant(dtype: type, c: float) -> None:
    """Check a `RangeEvenBinner` of bartz 0.14 bins its constant predictors as it did.

    That is, the values up to the constant in the first bin, the others in the
    last. The other predictors are left alone.
    """
    max_bins = 256
    c = dtype(c)
    x = jnp.array([[c, c, c], [0, 1, 2]], dtype)
    root, old = range_even_archive(x, max_bins)
    binner: Any = decode(*upgrade_bartz_0_14(root, old), set())

    if np.issubdtype(dtype, np.integer):
        points = (-(10**9), c - 1, c, c + 1, 10**9)
    else:
        # the conversion is approximate within ~1e-35 above a constant near zero
        below = min(np.nextafter(c, -np.inf), c - 1e-30)
        above = max(np.nextafter(c, np.inf), c + 1e-30)
        points = (-np.inf, -1e30, below, c, above, 1e30, np.inf)
    x_test = jnp.array([points, points], dtype)
    expected = np.where(np.array(points, dtype) > c, max_bins - 1, 0)
    assert_array_equal(binner.bin(x_test)[0, :], expected, strict=False)

    assert_array_equal(binner._low, old['_low'])
    assert_array_equal(binner._high[1:], old['_high'][1:])
    assert_array_equal(binner.max_split, old['max_split'])


def test_upgrade_range_even_constant_custom_class() -> None:
    """Check a custom class like `RangeEvenBinner` is refused if it has a range to widen, else left alone."""
    x = jnp.array([[5.0, 5.0], [0.0, 1.0]])
    root, old = range_even_archive(x, 4)
    subclass = dict(root, cls='Subclass')
    with pytest.raises(ValueError, match=r"'Subclass'.+`_high` needs a conversion"):
        upgrade_bartz_0_14(subclass, old)

    # the current format, without cutpoints on the constant predictor
    old = dict(old, max_split=np.array([0, 3], old['max_split'].dtype))
    upgraded, arrays = upgrade_bartz_0_14(subclass, old)
    assert upgraded == subclass
    assert_array_equal(arrays['_high'], old['_high'])


def test_bartz_0_13_stored_values() -> None:
    """Check the `bcf` archive of bartz 0.13 keeps the values it stores directly."""
    path = ARCHIVE_DIR / 'bcf_v0.npz'
    model = bcf.load_npz(path)
    with np.load(path, allow_pickle=False) as data:
        for name in 'mu_test', 'tau_test', 'yhat_test':
            assert_close_matrices(
                getattr(model, name), data[f'_{name}'], rtol=1e-6, err_msg=name
            )
        offset = data['_offset'] * data['_y_std'] + data['_y_mean']
        assert_close_matrices(model.offset, offset, rtol=1e-6)


def unfrozen_archives() -> Iterator[str]:
    """Yield the committed archives and outputs that are not in `FROZEN`."""
    for archive in ARCHIVES:
        for name in archive, outputs_path(Path(archive)).name:
            if name not in FROZEN:
                yield name


def test_frozen() -> None:
    """Check the archives of released formats are unchanged and still there.

    The archives of formats older than the current one must be frozen.
    """
    for name, digest in FROZEN.items():
        content = (ARCHIVE_DIR / name).read_bytes()
        assert sha256(content).hexdigest() == digest, (
            f'{name} is released and must not change: to change the format, '
            'add a step to bartz.npz._npz_upgrades.UPGRADES instead'
        )
    for name in unfrozen_archives():
        match = ARCHIVE_NAME.fullmatch(name.replace('.outputs', ''))
        assert match is not None
        assert int(match['version']) == FORMAT_VERSION, f'{name} is not in FROZEN'


def test_bartz_0_13_without_test_points(tmp_path: Path) -> None:
    """Check a `bcf` archive of bartz 0.13 fit without `x_test` loads."""
    test_keys = '_mu_test', '_tau_test', '_yhat_test'
    with np.load(ARCHIVE_DIR / 'bcf_v0.npz', allow_pickle=False) as data:
        arrays: dict = {k: data[k] for k in data.files if k not in test_keys}
    path = tmp_path / 'old.npz'
    np.savez(path, **arrays)
    model = bcf.load_npz(path)
    assert model.mu_test is None
    assert model.tau_test is None
    assert model.yhat_test is None


@serializable
class Box(Module):
    """Holder for test values."""

    value: Any


def test_roundtrip(tmp_path: Path) -> None:
    """Check all supported value types survive saving and loading."""
    value: dict = dict(
        scalars=[None, True, 1, 1.5, 'a'],
        tuple=(1, jnp.zeros(2)),
        nested=dict(box=Box(jnp.arange(3, dtype=jnp.uint8))),
        array=jnp.ones((2, 3)),
    )
    path = tmp_path / 'box.npz'
    save_npz(path, Box(value))
    box = load_npz(path)
    assert isinstance(box, Box)
    loaded = box.value
    assert loaded['scalars'] == value['scalars']
    for key in 'scalars', 'tuple', 'nested', 'array':
        assert type(loaded[key]) is type(value[key])
    assert loaded['tuple'][0] == value['tuple'][0]
    assert_array_equal(loaded['tuple'][1], value['tuple'][1])
    assert_array_equal(loaded['nested']['box'].value, value['nested']['box'].value)
    assert_array_equal(loaded['array'], value['array'])


def test_no_timestamps(tmp_path: Path) -> None:
    """Check the archive does not record the time it was written."""
    path = tmp_path / 'box.npz'
    save_npz(path, Box(jnp.zeros(2)))
    with ZipFile(path) as zf:
        for info in zf.infolist():
            assert info.date_time == ZipInfo('').date_time, info.filename


def test_path_as_given(tmp_path: Path) -> None:
    """Check the path is used as given, without appending `.npz`."""
    path = tmp_path / 'box'
    save_npz(path, Box(None))
    assert path.exists()
    assert load_npz(path) == Box(None)


def test_failed_save_keeps_file(tmp_path: Path) -> None:
    """Check a save failing midway leaves an existing archive untouched."""
    path = tmp_path / 'box.npz'
    save_npz(path, Box(1))
    deleted = jnp.zeros(3)
    deleted.delete()
    with pytest.raises(RuntimeError, match='deleted'):
        save_npz(path, Box(deleted))
    assert load_npz(path) == Box(1)
    assert list(tmp_path.iterdir()) == [path]


def make_reloadable() -> type[Module]:
    """Define a new class each time with the same name, like a module reload."""

    @serializable
    class Reloadable(Module):
        value: Any

    return Reloadable


def test_reregister(tmp_path: Path) -> None:
    """Check registering again a class replaces it, and a homonym raises.

    Homonyms of the classes of bartz raise too.
    """
    old = make_reloadable()
    new = make_reloadable()
    assert old is not new
    path = tmp_path / 'reloadable.npz'
    save_npz(path, old(1))  # ty: ignore[too-many-positional-arguments]
    assert type(load_npz(path)) is new

    with pytest.raises(ValueError, match="'Box' already registered by"):

        @serializable
        class Box(Module):
            pass

    with pytest.raises(ValueError, match="'State' already registered by bartz"):

        @serializable
        class State(Module):
            pass


class Unregistered(Module):
    """Module not registered for npz archives."""


@pytest.mark.parametrize(
    ('value', 'match'),
    [
        ({1, 2}, 'unsupported type set'),
        (np.zeros(3), 'unsupported type ndarray'),
        (Unregistered(), 'unsupported type Unregistered'),
        ({1: 2}, 'dict key 1'),
        ({'a/b': 2}, "dict key 'a/b'"),
        (jnp.asarray(1.0), 'weakly typed'),
    ],
)
def test_unsupported(value: Any, match: str, tmp_path: Path) -> None:  # noqa: ANN401
    """Check unsupported values are rejected at save time."""
    with pytest.raises(TypeError, match=match):
        save_npz(tmp_path / 'box.npz', Box(dict(x=value)))


def edit_meta(path: Path, edit: Callable[[dict], None]) -> None:
    """Modify in place the metadata of an archive."""
    with ZipFile(path) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    meta = json.loads(members[META_KEY])
    edit(meta)
    members[META_KEY] = json.dumps(meta).encode()
    with ZipFile(path, 'w') as zf:
        for name, content in members.items():
            zf.writestr(name, content)


@pytest.mark.parametrize(
    ('edit', 'match'),
    [
        (lambda meta: meta.update(format_version=FORMAT_VERSION + 1), 'upgrade bartz'),
        (
            lambda meta: meta['root'].update(cls='Nonexistent'),
            "unknown class 'Nonexistent'",
        ),
        (
            lambda meta: meta['root']['fields'].update(extra=None),
            r"unexpected \['extra'\]",
        ),
        (
            lambda meta: meta['root']['fields'].pop('value'),
            r"missing in the archive \['value'\]",
        ),
        (
            lambda meta: meta['root']['fields'].update(value=dict(type='foo')),
            "unknown node type 'foo'",
        ),
        (
            lambda meta: meta['root']['fields'].update(value=None),
            "unused arrays \\['value'\\]",
        ),
    ],
)
def test_invalid_archive(
    edit: Callable[[dict], None], match: str, tmp_path: Path
) -> None:
    """Check malformed or mismatched archives are rejected at load time."""
    path = tmp_path / 'box.npz'
    save_npz(path, Box(jnp.zeros(3)))
    edit_meta(path, edit)
    with pytest.raises(ValueError, match=match):
        load_npz(path)


@pytest.mark.parametrize(
    ('tau', 'z', 'recovered'),
    [
        # tau is absorbed by mu = 1 in all samples but the first
        ([6.0e-8, 5.9e-8, 5.9e-8], True, True),
        # tau is absorbed in all samples, z can not be recovered
        ([5.9e-8, 5.9e-8, 5.9e-8], True, False),
        # 0 * nan and 0 * inf are nan
        ([1.0, np.nan, 2.0], False, False),
        ([1.0, np.inf, 2.0], False, False),
        ([1.0, np.nan, 2.0], True, True),
        ([1.0, -np.inf, 2.0], True, True),
    ],
)
def test_bartz_0_13_z_test(tau: list[float], z: bool, recovered: bool) -> None:
    """Check the treatment at the test points is recovered from `_yhat_test`.

    Where it can not be recovered, check it reproduces `_yhat_test` anyway.
    """
    mu = np.ones((3, 1), np.float32)
    tau_array = np.array(tau, np.float32)[:, None]
    with np.errstate(invalid='ignore'):  # 0 * inf
        yhat = mu + z * tau_array
        z_recovered = z_test(dict(_mu_test=mu, _tau_test=tau_array, _yhat_test=yhat))
        assert z_recovered is not None
        assert_array_equal(z_recovered, [recovered])
        assert_array_equal(mu + z_recovered * tau_array, yhat)


@pytest.mark.parametrize(('cls', 'other'), [(Bart, 'bcf'), (bcf, 'bart')])
def test_wrong_class(cls: type[Bart] | type[bcf], other: str) -> None:
    """Check loading an archive of a different model fails."""
    match = f'contains a {MODELS[other].cls.__name__}, not a {cls.__name__}'
    with pytest.raises(TypeError, match=match):
        cls.load_npz(archive_path(other))


def test_not_bartz_archive(tmp_path: Path) -> None:
    """Check loading an npz archive not written by bartz fails."""
    path = tmp_path / 'other.npz'
    np.savez(path, x=1)
    with pytest.raises(ValueError, match='not an archive written by bartz'):
        load_npz(path)


def write_archives(models: Iterable[str]) -> None:  # pragma: no cover
    """Write the archives of the current format of `models`, if not frozen."""
    for name in models:
        spec = MODELS[name]
        path = archive_path(name)
        if path.name in FROZEN:
            msg = f'{path.name} is frozen, see test_schema_matches_archive'
            raise RuntimeError(msg)
        model, inputs = spec.make()
        model.save_npz(path)
        arrays: dict = dict(**inputs, **spec.predict(model, inputs))
        np.savez(outputs_path(path), **arrays)


def check_frozen() -> None:  # pragma: no cover, release script
    """Exit with an error if some archive is not frozen, printing its hash."""
    unfrozen = list(unfrozen_archives())
    if unfrozen:
        print(
            'Release the current file format by adding to FROZEN in tests/test_npz.py:'
        )
        for name in unfrozen:
            digest = sha256((ARCHIVE_DIR / name).read_bytes()).hexdigest()
            print(f'    {name!r}: {digest!r},')
        sys.exit(1)


if __name__ == '__main__':  # pragma: no cover, regeneration script
    parser = ArgumentParser(description='Write the archives of the current format.')
    # WORKAROUND(python<3.12): use `choices=MODELS`, which rejects an empty list
    # before 3.12
    parser.add_argument(
        'models',
        nargs='*',
        metavar='model',
        help=f'any of {", ".join(MODELS)}, default all',
    )
    parser.add_argument(
        '--check-frozen',
        action='store_true',
        help='instead, check all archives are frozen, before a release',
    )
    args = parser.parse_args()
    if unknown := set(args.models) - set(MODELS):
        parser.error(f'unknown models {unknown}')
    if args.check_frozen:
        check_frozen()
    else:
        write_archives(args.models or MODELS)
