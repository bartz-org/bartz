# bartz/contrib/histobart/tests/check_step.py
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

"""Check the kernels against stock bartz in the MCMC step and in whole fits."""

import itertools
import json
import sys
from dataclasses import replace

import jax
import numpy as np
from bartz import Bart, SparseConfig
from bartz.mcmcstep import step
from jax import numpy as jnp
from jax import random

from histobart import HistocacheReduction

VARIANTS = dict(
    trees=dict(
        resid_reduction_config=HistocacheReduction(
            sweep=True, general=True, data=True, trees=True
        ),
        count_reduction_config=HistocacheReduction(grow=True),
    ),
    sweep=dict(resid_reduction_config=HistocacheReduction(sweep=True)),
    full=dict(
        resid_reduction_config=HistocacheReduction(sweep=True),
        count_reduction_config=HistocacheReduction(grow=True),
    ),
    fused=dict(resid_reduction_config=HistocacheReduction(fused=True)),
    fused_wide=dict(resid_reduction_config=HistocacheReduction(fused=True, sweep_mode=2)),
    fused_scalar=dict(resid_reduction_config=HistocacheReduction(fused=True, sweep_mode=1)),
    fused_blocks=dict(
        resid_reduction_config=HistocacheReduction(
            fused=True, sweep_mode=2, sweep_threads=64, sweep_items_per_thread=8
        )
    ),
)


GENERAL = dict(
    trees=dict(
        resid_reduction_config=HistocacheReduction(
            sweep=True, general=True, data=True, trees=True
        ),
        count_reduction_config=HistocacheReduction(grow=True),
    ),
    data=dict(
        resid_reduction_config=HistocacheReduction(sweep=True, general=True, data=True, propose=True),
        count_reduction_config=HistocacheReduction(grow=True),
    ),
)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def gen(n, p, seed, binary=False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((p, n)).astype(np.float32)
    f = np.sin(2 * x[0]) + x[1] * x[2] + 0.5 * (x[3] > 0)
    y = f + 0.5 * rng.standard_normal(n)
    if binary:
        y = (y > 0).astype(np.float32)
    return x, y.astype(np.float32), f.astype(np.float32)


def float_fields(a, b):
    """Largest absolute difference and magnitude of each floating field."""
    out = {}
    pa, pb = jax.tree.leaves_with_path(a), jax.tree.leaves(b)
    for (path, u), v in zip(pa, pb, strict=True):
        if hasattr(u, 'dtype') and jnp.issubdtype(u.dtype, jnp.floating) and u.size:
            d = jnp.abs(u.astype(jnp.float32) - v.astype(jnp.float32))
            d = jnp.where(jnp.isnan(u) & jnp.isnan(v), 0.0, d)
            mag = jnp.nanmax(jnp.abs(jnp.where(jnp.isfinite(u), u, 0.0).astype(jnp.float32)))
            if float(d.max()) > 1e-3:
                out[jax.tree_util.keystr(path)] = (float(d.max()), float(mag))
    return out


def compare(a, b):
    """Count mismatching discrete entries and the largest float difference."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb), (len(la), len(lb))
    discrete, fdiff = 0, 0.0
    for u, v in zip(la, lb, strict=True):
        if not hasattr(u, 'dtype'):
            continue
        assert u.shape == v.shape and u.dtype == v.dtype, (u.shape, v.shape, u.dtype, v.dtype)
        if jnp.issubdtype(u.dtype, jnp.floating):
            if u.size:
                d = jnp.abs(u.astype(jnp.float32) - v.astype(jnp.float32))
                d = jnp.where(jnp.isnan(u) & jnp.isnan(v), 0.0, d)
                fdiff = max(fdiff, float(d.max()))
        elif jnp.issubdtype(u.dtype, jnp.integer) or u.dtype == jnp.bool_:
            discrete += int(jnp.sum(u != v))
    return discrete, fdiff


def strip(state):
    """Drop the config, which differs by construction."""
    return {k: v for k, v in vars(state).items() if k != 'config'}


def step_cases():
    base = dict(n=10_007, chains=1, maxdepth=6, kw={}, binary=False, bins=None)
    yield dict(base)
    yield dict(base, n=1_003, chains=3)
    yield dict(base, n=8, chains=2)
    yield dict(base, n=300_001, chains=2)
    yield dict(base, n=1_200_000)
    yield dict(base, maxdepth=10)
    yield dict(base, bins=1000)
    yield dict(base, maxdepth=10, bins=1000, chains=2)
    yield dict(base, kw=dict(random_tree_scan=True, save_ratios=True))
    yield dict(base, kw=dict(min_points_per_leaf=None, min_points_per_decision_node=None))
    yield dict(base, kw=dict(min_points_per_leaf=50, min_points_per_decision_node=200), chains=2)
    yield dict(base, kw=dict(leaf_quantization=None))
    yield dict(base, binary=True)


def general_cases():
    """Models only the general kernels support."""
    base = dict(n=10_007, chains=1, maxdepth=6, kw={}, binary=False, bins=None, k=1, extra=())
    yield dict(base, extra=('error_scale',))
    yield dict(base, extra=('error_scale',), chains=3, n=1_003)
    yield dict(base, extra=('error_scale',), n=300_001, kw=dict(random_tree_scan=True, save_ratios=True))
    yield dict(base, extra=('error_scale',), kw=dict(one_bin_prec_reduction=False))
    yield dict(base, extra=('error_scale',), kw=dict(min_points_per_leaf=None, min_points_per_decision_node=None))
    yield dict(base, extra=('missing',))
    yield dict(base, extra=('missing', 'error_scale'), chains=2)
    yield dict(base, extra=('error_scale',), binary=True)
    yield dict(base, kw=dict(used_trees=17, check_num_trees=False))
    yield dict(base, kw=dict(used_trees=17, check_num_trees=False, random_tree_scan=True), chains=2)
    yield dict(base, kw=dict(used_trees=17, check_num_trees=False), extra=('error_scale',))
    yield dict(base, kw=dict(resid_dtype='float16'))
    yield dict(base, kw=dict(leaf_dtype='float16', resid_dtype='float16'), chains=2)
    yield dict(base, kw=dict(resid_dtype='float16', prec_scale_dtype='float16'), extra=('error_scale',))
    yield dict(base, k=2)
    yield dict(base, k=3, chains=2, n=100_003)
    yield dict(base, k=2, extra=('error_scale',))
    yield dict(base, k=2, extra=('missing',))
    yield dict(base, k=3, extra=('missing_k',), chains=2)
    yield dict(base, k=3, extra=('missing_k', 'error_scale'), kw=dict(random_tree_scan=True, save_ratios=True))
    yield dict(base, k=2, extra=('missing_k',), kw=dict(used_trees=17, check_num_trees=False, resid_dtype='float16'))
    yield dict(base, k=5, extra=('missing_k',), n=50_001)
    yield dict(base, k=6)
    yield dict(base, k=2, maxdepth=10, bins=1000)
    yield dict(base, binary=True, chains=2)
    yield dict(base, binary=True, extra=('missing',))
    yield dict(base, binary=True, extra=('missing', 'error_scale'), n=100_003)
    yield dict(base, k=3, mixed=(True, False, True))
    yield dict(base, k=3, mixed=(False, True, False), extra=('missing_k', 'error_scale'), chains=2)
    yield dict(base, k=2, mixed=(True, True), extra=('error_scale',))
    yield dict(base, k=2, kw=dict(leaf_quantization=None))


def sparse_cases():
    """Variable selection: weighted proposals, step_s, augmentation, step_theta."""
    base = dict(n=10_007, chains=1, maxdepth=6, kw={}, binary=False, bins=None, k=1, extra=())
    yield dict(base, sparse={})
    yield dict(base, sparse={}, chains=3, n=1_003)
    yield dict(base, sparse=dict(augment=False))
    yield dict(base, sparse=dict(theta=2.0), chains=2)
    yield dict(base, sparse=dict(theta=2.0, augment=False))
    yield dict(base, sparse={}, p=50, chains=2)
    yield dict(base, sparse={}, p=300, n=3_001)
    yield dict(base, sparse={}, p=4, maxdepth=4)
    yield dict(base, sparse={}, maxdepth=10, bins=1000)
    yield dict(base, sparse={}, bins=3, p=20, maxdepth=8)
    yield dict(base, sparse={}, binary=True)
    yield dict(base, sparse={}, k=2, extra=('error_scale',))
    yield dict(base, sparse={}, kw=dict(random_tree_scan=True, save_ratios=True))
    yield dict(base, varprob=True)
    yield dict(base, varprob=True, p=50, chains=2)


def shard_cases():
    """Models with the data, or the chains, sharded across the devices."""
    d = jax.device_count()
    base = dict(
        n=10_008, chains=1, maxdepth=6, kw={}, binary=False, bins=None, k=1, extra=(),
        data_devices=d,
    )  # fmt: skip
    yield dict(base)
    yield dict(base, chains=2)
    yield dict(base, binary=True)
    yield dict(base, extra=('error_scale',))
    yield dict(base, extra=('missing', 'error_scale'), chains=2)
    yield dict(base, k=2)
    yield dict(base, k=3, extra=('missing_k', 'error_scale'), chains=2)
    yield dict(base, k=3, mixed=(True, False, True))
    yield dict(base, sparse={})
    yield dict(base, kw=dict(random_tree_scan=True, save_ratios=True))
    yield dict(base, maxdepth=10, bins=1000, n=300_000)
    yield dict(base, kw=dict(min_points_per_leaf=5))
    if d > 1:
        yield dict(base, data_devices=None, chain_devices=d, chains=d)
        yield dict(base, data_devices=None, chain_devices=d, chains=2 * d, binary=True)


def vmap_cases():
    """Models to step under a vmap over the data, which batches every operand."""
    base = dict(n=2_003, chains=1, maxdepth=6, kw={}, binary=False, bins=None, k=1, extra=())
    yield dict(base)
    yield dict(base, chains=2)
    yield dict(base, binary=True)
    yield dict(base, extra=('error_scale',))
    yield dict(base, extra=('missing', 'error_scale'), chains=2)
    yield dict(base, binary=True, extra=('missing', 'error_scale'))
    yield dict(base, k=2)
    yield dict(base, k=3, extra=('missing_k', 'error_scale'))
    yield dict(base, k=3, mixed=(True, False, True))
    yield dict(base, k=3, mixed=(False, True, False), extra=('missing_k', 'error_scale'), chains=2)
    yield dict(base, kw=dict(used_trees=17, check_num_trees=False, random_tree_scan=True))
    yield dict(base, sparse={})
    yield dict(base, sparse=dict(theta=2.0), chains=2, p=20)
    yield dict(base, varprob=True)


def check_vmap(variants, nrep=3, nsteps=3):
    """Step stacked states of different datasets at once; compare with stock one by one."""
    from histobart import _reduction

    out = []
    for case in vmap_cases():
        row = dict(case, kw=str(case['kw']))
        try:
            states = []
            for r in range(nrep):
                x, y, _ = gen(case['n'], case.get('p', 8), 100 + r, case['binary'])
                nb = 2 + 2 * r if 'sparse' in case else 20 + r
                bart = make_bart(case, {}, x, y, n_burn=nb, n_save=1, data_seed=50 + r)
                states.append(bart._mcmc_state)  # noqa: SLF001
            keys = random.split(random.key(13), nsteps)

            def loop(s):
                for i in range(nsteps):
                    s = step(keys[i], s)
                return strip(s)

            ref = [loop(jax.tree.map(jnp.copy, s)) for s in states]
            ref = jax.tree.map(lambda *a: jnp.stack(a), *ref)
            for name, cfg in dict(stock=dict(), **variants).items():
                before = dict(_reduction.TRACES)
                stacked = jax.tree.map(lambda *a: jnp.stack(a), *states)
                stacked = replace(stacked, config=replace(stacked.config, **cfg))
                got = jax.jit(jax.vmap(loop))(stacked)
                d, f = compare(ref, got)
                row[name] = dict(step1_discrete=d, step1_float=f, step4_discrete=d, step4_float=f)
                row[name]['traces'] = {
                    k: v - before.get(k, 0) for k, v in _reduction.TRACES.items() if v != before.get(k, 0)
                }
        except Exception as e:  # noqa: BLE001
            import traceback

            row['error'] = repr(e)[-300:] + ' @ ' + traceback.format_exc()[-900:]
        log('vmap', json.dumps(row, default=str))
        out.append(row)
    return out


def make_bart(case, cfg, x, y, **kw):
    bkw = {}
    if case['bins'] is not None:
        from bartz.prepcovars import UniqueQuantileBinner
        from functools import partial

        bkw['binner'] = partial(UniqueQuantileBinner, max_bins=case['bins'])
    if case['binary']:
        bkw['outcome_type'] = 'binary'
    rng = np.random.default_rng(kw.pop('data_seed', 5))
    n = x.shape[1]
    k = case.get('k', 1)
    extra = case.get('extra', ())
    if k > 1:
        mix = rng.standard_normal((k, 1)).astype(np.float32)
        y = mix * y + 0.3 * rng.standard_normal((k, n)).astype(np.float32)
    if 'error_scale' in extra:
        bkw['error_scale'] = np.exp(0.5 * rng.standard_normal(n)).astype(np.float32)
    if 'missing' in extra:
        bkw['missing'] = rng.random(n) < 0.2
    if 'missing_k' in extra:
        bkw['missing'] = rng.random((k, n)) < 0.2
    mixed = case.get('mixed')
    if mixed:
        y = np.where(np.asarray(mixed)[:, None], y > 0, y).astype(np.float32)
        bkw['outcome_type'] = ['binary' if b else 'continuous' for b in mixed]
    if case.get('data_devices'):
        bkw['num_data_devices'] = case['data_devices']
    if case.get('chain_devices'):
        bkw['num_chain_devices'] = case['chain_devices']
    if case.get('sparse') is not None:
        bkw['sparse'] = SparseConfig(**case['sparse'])
    if case.get('varprob'):
        bkw['varprob'] = rng.dirichlet(np.ones(x.shape[0])).astype(np.float32)
    return Bart(
        x,
        y,
        num_trees=kw.pop('num_trees', 50),
        num_chains=case['chains'],
        maxdepth=case['maxdepth'],
        printevery=None,
        pbar=False,
        init_kw=dict(case['kw'], **cfg),
        **bkw,
        **kw,
    )


def check_steps(cases=None, variants=None, tag='steps'):
    from histobart import _reduction

    out = []
    variants = VARIANTS if variants is None else variants
    for case in step_cases() if cases is None else cases:
        x, y, _ = gen(case['n'], case.get('p', 8), 1, case['binary'])
        try:
            bart = make_bart(case, {}, x, y, n_burn=2 if 'sparse' in case else 30, n_save=1)
        except Exception as e:  # noqa: BLE001
            log(tag, json.dumps(dict(case, error=str(e)[-300:]), default=str))
            continue
        state0 = bart._mcmc_state  # noqa: SLF001
        row = dict(case, kw=str(case['kw']))
        row['idx_dtype'] = str(state0.forest.leaf_indices.dtype)
        row['x_dtype'] = str(state0.X.dtype)
        row['leaf_dtype'] = str(state0.forest.leaf_tree.dtype)

        def run(cfg, nsteps):
            s = jax.tree.map(jnp.copy, state0)
            s = replace(s, config=replace(s.config, **cfg))
            res = []
            for k in random.split(random.key(11), nsteps):
                s = step(k, s)
                res.append(strip(jax.tree.map(jnp.copy, s)))
            return res

        ps = state0.prec_scale
        row['resid'] = f'{state0.resid.dtype}{list(state0.resid.shape)}'
        row['prec_scale'] = None if ps is None else f'{ps.dtype}{list(ps.shape)}'
        ref = run({}, 4)
        if 'sparse' in case:
            sp0, sp4 = state0.forest.sparsity, ref[-1]['forest'].sparsity
            row['log_s_moved'] = float(jnp.abs(sp4.log_s - sp0.log_s).max())
            row['theta_moved'] = float(jnp.abs(sp4.theta - sp0.theta).max())
        for name, cfg in dict(stock=dict(), **variants).items():
            before = dict(_reduction.TRACES)
            try:
                got = run(cfg, 4)
                d1, f1 = compare(ref[0], got[0])
                d4, f4 = compare(ref[-1], got[-1])
            except Exception as e:  # noqa: BLE001
                row[name] = dict(error=str(e)[-200:])
                continue
            row[name] = dict(step1_discrete=d1, step1_float=f1, step4_discrete=d4, step4_float=f4)
            row[name]['float_fields'] = float_fields(ref[-1], got[-1])
            row[name]['traces'] = {
                k: v - before.get(k, 0) for k, v in _reduction.TRACES.items() if v != before.get(k, 0)
            }
        log(tag, json.dumps(row, default=str))
        out.append(row)
    return out


def check_fits():
    """Whole fits: the posterior must agree with stock bartz statistically."""
    out = []
    cases = [
        dict(n=5_000, chains=4, maxdepth=6, kw={}, binary=False, bins=None),
        dict(n=5_000, chains=4, maxdepth=6, kw=dict(random_tree_scan=True), binary=False, bins=None),
        dict(n=50_000, chains=2, maxdepth=6, kw={}, binary=False, bins=None),
        dict(n=5_000, chains=4, maxdepth=6, kw={}, binary=True, bins=None),
    ]
    for case in cases:
        x, y, f = gen(case['n'], case.get('p', 8), 2, case['binary'])
        xt, _, ft = gen(2_000, 8, 3, case['binary'])
        row = dict(case, kw=str(case['kw']))
        for name in ('stock', 'full', 'fused'):
            cfg = dict(stock=dict(), **VARIANTS)[name]
            bart = make_bart(case, cfg, x, y, n_burn=300, n_save=300, num_trees=100)
            pred = np.asarray(bart.predict(xt, kind='latent_samples'))
            mean = pred.reshape(-1, pred.shape[-1]).mean(axis=0)
            res = dict(pred_mean=float(mean.mean()), pred_sd=float(mean.std()))
            if not case['binary']:
                res['rmse'] = float(np.sqrt(np.mean(np.square(mean - ft))))
                res['post_sd'] = float(pred.reshape(-1, pred.shape[-1]).std(axis=0).mean())
            else:
                res['corr'] = float(np.corrcoef(mean, ft)[0, 1])
            row[name] = res
            row[name + '_mean'] = mean
        for name in ('full', 'fused'):
            row[name]['maxdiff_vs_stock'] = float(np.abs(row[name + '_mean'] - row['stock_mean']).max())
            row[name]['rmsdiff_vs_stock'] = float(
                np.sqrt(np.mean(np.square(row[name + '_mean'] - row['stock_mean'])))
            )
        for name in ('stock', 'full', 'fused'):
            del row[name + '_mean']
        log('fit', json.dumps(row))
        out.append(row)
    return out


def main():
    return dict(steps=check_steps(), fits=check_fits())


def main_general():
    return dict(
        steps=check_vmap(GENERAL) + check_steps(general_cases(), GENERAL, 'general'), fits=[]
    )


def main_shard():
    return dict(steps=check_steps(shard_cases(), GENERAL, 'shard'), fits=[])


def main_sparse():
    return dict(
        steps=check_steps(sparse_cases(), GENERAL, 'sparse')
        + [r for r in check_vmap(GENERAL) if 'sparse' in r or 'varprob' in r],
        fits=[],
    )
