# bartz/contrib/histobart/bench.py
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

"""Correctness checks and benchmarks of histobart against stock bartz (runs on a GPU)."""

import json
import subprocess
import sys
import time
from dataclasses import replace

import jax
import numpy as np
from jax import lax, random
from jax import numpy as jnp

import histobart
import probe
from bartz.mcmcstep import AutoBatchedReduction, step
from histobart import HistocacheReduction


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def timeit(f, *args, reps=5):
    jax.block_until_ready(f(*args))
    best = float('inf')
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        best = min(best, time.perf_counter() - t)
    return best


def check():
    rng = np.random.default_rng(0)
    results = []
    for n, nbins, dt, rows in [
        (1000, 16, np.uint8, 1),
        (100_003, 32, np.uint8, 3),
        (100_003, 200, np.uint8, 2),
        (300_001, 1000, np.uint16, 2),
        (300_001, 50_000, np.uint32, 2),
    ]:
        idx = rng.integers(0, nbins, (rows, n)).astype(dt)
        prev = rng.integers(0, nbins, (rows, n)).astype(dt)
        vals = rng.standard_normal((rows, n)).astype(np.float32)
        delta = rng.standard_normal((rows, nbins)).astype(np.float32)
        ref = np.stack([np.bincount(i, v.astype(np.float64), nbins) for i, v in zip(idx, vals)])
        cref = np.stack([np.bincount(i, minlength=nbins) for i in idx])
        upd = vals + np.take_along_axis(delta, prev.astype(np.int64), 1)
        uref = np.stack([np.bincount(i, v.astype(np.float64), nbins) for i, v in zip(idx, upd)])
        scale = np.sqrt(n / nbins) + 1
        for mode in (0, 1, 2, 3):
            s = np.asarray(histobart.sum_by_index(jnp.asarray(vals), jnp.asarray(idx), nbins, mode=mode))
            c = np.asarray(histobart.count(jnp.asarray(idx), nbins, mode=mode))
            both = jnp.asarray(np.stack([prev, idx], 1))
            r, u = histobart.update_and_sum(
                jnp.asarray(vals), both, jnp.ones(rows, jnp.uint8), jnp.zeros(rows, jnp.uint8),
                jnp.asarray(delta), mode=mode,
            )
            errs = dict(
                sum=float(np.abs(s - ref).max() / scale),
                update=float(np.abs(np.asarray(r) - upd).max()),
                update_sum=float(np.abs(np.asarray(u) - uref).max() / scale),
            )
            ok = np.array_equal(c, cref) and all(e < 1e-4 for e in errs.values())
            results.append(dict(n=n, nbins=nbins, rows=rows, mode=mode, ok=bool(ok), **errs))
            log('check', results[-1])
            assert ok, results[-1]

    # the bartz config, vmapped, with subset
    cfg, ref_cfg = HistocacheReduction(), AutoBatchedReduction()
    idx = jnp.asarray(rng.integers(0, 32, (4, 5000)).astype(np.uint8))
    vals = jnp.asarray(rng.standard_normal((4, 5000)).astype(np.float32))
    subset = jnp.array([3, 31, 40, 0])
    for sub in (None, subset):
        kw = dict(size=32, subset=sub, data_sharded=False)
        f = lambda c, v, i, dtype: c._reduce(v, i, dtype=dtype, **kw)  # noqa: E731
        a = jax.jit(jax.vmap(lambda v, i: f(cfg, v, i, jnp.float32)))(vals, idx)
        b = jax.jit(jax.vmap(lambda v, i: f(ref_cfg, v, i, jnp.float32)))(vals, idx)
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-3)
        a = jax.jit(jax.vmap(lambda i: f(cfg, 1, i, jnp.uint32)))(idx)
        b = jax.jit(jax.vmap(lambda i: f(ref_cfg, 1, i, jnp.uint32)))(idx)
        np.testing.assert_array_equal(a, b)
    log('check: bartz config ok')
    return results


def make_sweeps(nbins, n):
    """One pass over all trees: per tree, reduce residuals by leaf, then update them."""
    mf = 0.5 * nbins / n

    def unfused(reduce):
        def run(resid, idx_all):
            def body(resid, t):
                idx = idx_all[t, :]
                sums = reduce(resid, idx)
                delta = -mf * sums
                return resid + delta[idx], sums[0]

            return lax.scan(body, resid, jnp.arange(idx_all.shape[0]))

        return run

    def fused(resid, idx_all):
        def body(carry, t):
            resid, delta = carry
            resid, sums = histobart.update_and_sum(resid, idx_all, t[0], t[1], delta)
            return (resid, -mf * sums), sums[0]

        num_trees = idx_all.shape[0]
        ts = jnp.arange(num_trees, dtype=jnp.uint32)
        (resid, delta), out = lax.scan(
            body, (resid, jnp.zeros(nbins)), jnp.stack([ts, jnp.maximum(ts, 1) - 1], 1)
        )
        return resid + delta[idx_all[num_trees - 1, :]], out

    stock = AutoBatchedReduction()
    return dict(
        bartz=unfused(
            lambda v, i: stock._reduce(v, i, size=nbins, dtype=jnp.float32, data_sharded=False)
        ),
        hb_atomic=unfused(lambda v, i: histobart.sum_by_index(v, i, nbins, mode=1)),
        hb_private=unfused(lambda v, i: histobart.sum_by_index(v, i, nbins, mode=2)),
        hb_fused=fused,
    )


def bench_sweep(quick):
    out = []
    grid = [
        (n, nbins, chains)
        for n in ([100_000] if quick else [10_000, 100_000, 1_000_000, 10_000_000])
        for nbins in ([32] if quick else [16, 32, 256])
        for chains in ([1] if quick else [1, 4])
    ]
    for n, nbins, chains in grid:
        num_trees = 200 if n * chains <= 4_000_000 else 50
        key = random.key(0)
        idx = random.randint(key, (chains, num_trees, n), 0, nbins, jnp.uint8 if nbins <= 256 else jnp.uint16)
        resid = random.normal(key, (chains, n))
        row = dict(n=n, nbins=nbins, chains=chains, num_trees=num_trees)
        ref = None
        for name, f in make_sweeps(nbins, n).items():
            g = jax.jit(jax.vmap(f))
            t = timeit(g, resid, idx)
            r, _ = g(resid, idx)
            if ref is None:
                ref = r
            err = float(jnp.abs(r - ref).max())
            assert err < 1e-2, (name, err)
            row[name + '_us_per_tree'] = 1e6 * t / num_trees
        row['speedup_fused'] = row['bartz_us_per_tree'] / row['hb_fused_us_per_tree']
        log('sweep', json.dumps(row))
        out.append(row)
    return out


def bench_step(quick, sweep_patch):
    """Time the full bartz MCMC step with stock and histobart reductions."""
    from bartz import Bart

    out = []
    grid = [
        (n, chains)
        for n in ([100_000] if quick else [10_000, 100_000, 1_000_000])
        for chains in ([1] if quick else [1, 4])
    ]
    p, num_trees = 20, 200
    for n, chains in grid:
        rng = np.random.default_rng(1)
        x = rng.standard_normal((p, n)).astype(np.float32)
        y = (np.sin(x[0]) + x[1] * x[2] + rng.standard_normal(n)).astype(np.float32)
        bart = Bart(
            x, y, num_trees=num_trees, n_burn=20, n_save=1, num_chains=chains,
            maxdepth=6, printevery=None, pbar=False,
        )
        state0 = bart._mcmc_state  # noqa: SLF001
        row = dict(n=n, chains=chains, num_trees=num_trees, p=p)
        hb = HistocacheReduction()
        variants = dict(
            bartz=dict(),
            hb_resid=dict(resid_reduction_config=hb),
            hb_all=dict(resid_reduction_config=hb, count_reduction_config=hb),
        )
        if sweep_patch:
            variants['hb_sweep'] = dict(
                resid_reduction_config=HistocacheReduction(sweep=True)
            )
            variants['hb_sweep_all'] = dict(
                resid_reduction_config=HistocacheReduction(sweep=True),
                count_reduction_config=hb,
            )

        def with_config(cfg):
            state = jax.tree.map(jnp.copy, state0)
            return replace(state, config=replace(state.config, **cfg))

        if sweep_patch:
            # one step from the same state and key: the sweep kernel against stock
            a = step(random.key(3), with_config(variants['bartz']))
            b = step(random.key(3), with_config(variants['hb_sweep']))
            row['check_resid_maxdiff'] = float(jnp.abs(a.resid - b.resid).max())
            row['check_leaf_maxdiff'] = float(
                jnp.abs(a.forest.leaf_tree.astype(jnp.float32) - b.forest.leaf_tree.astype(jnp.float32)).max()
            )
            row['check_split_mismatch'] = int(jnp.sum(a.forest.split_tree != b.forest.split_tree))
            row['check_resid_rms'] = float(jnp.sqrt(jnp.mean(jnp.square(a.resid))))
            log('check', json.dumps(row))
        reps = 20
        for name, cfg in variants.items():
            state = with_config(cfg)
            keys = random.split(random.key(7), reps + 3)
            for k in keys[:3]:
                state = step(k, state)
            jax.block_until_ready(state)
            t = time.perf_counter()
            for k in keys[3:]:
                state = step(k, state)
            jax.block_until_ready(state)
            row[name + '_ms_per_step'] = 1e3 * (time.perf_counter() - t) / reps
            row[name + '_resid_rms'] = float(jnp.sqrt(jnp.mean(jnp.square(state.resid))))
        for name in list(variants)[1:]:
            row['speedup_' + name] = row['bartz_ms_per_step'] / row[name + '_ms_per_step']
        log('step', json.dumps(row))
        out.append(row)
    return out


def main(quick=False):
    gpu = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    log('GPU:', gpu, '| jax', jax.__version__)
    import bartz

    sweep_patch = hasattr(bartz.mcmcstep._step, 'can_sweep')
    return dict(
        gpu=gpu,
        jax=jax.__version__,
        bartz=bartz.__version__,
        check=check(),
        probe=probe.main(quick),
        sweep=bench_sweep(quick),
        step=bench_step(quick, sweep_patch),
    )


if __name__ == '__main__':
    print(json.dumps(main(quick='--quick' in sys.argv), indent=1))
