# bartz/contrib/histobart/e2e.py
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

"""End-to-end benchmark: whole `Bart` fits, stock bartz against the kernels."""

import json
import sys
import time

import jax
import numpy as np
from bartz import Bart

from histobart import HistocacheReduction

VARIANTS = dict(
    bartz=dict(),
    sweep_grow=dict(
        resid_reduction_config=HistocacheReduction(sweep=True),
        count_reduction_config=HistocacheReduction(grow=True),
    ),
    fused=dict(resid_reduction_config=HistocacheReduction(fused=True)),
    trees=dict(
        resid_reduction_config=HistocacheReduction(
            sweep=True, general=True, data=True, trees=True
        ),
        count_reduction_config=HistocacheReduction(grow=True),
    ),
)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def truth(x):
    """Friedman's function on the first five predictors."""
    return (
        10 * np.sin(np.pi * x[0] * x[1])
        + 20 * np.square(x[2] - 0.5)
        + 10 * x[3]
        + 5 * x[4]
    )


def gen(n, p, seed, sigma=1.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(p, n)).astype(np.float32)
    f = truth(x)
    y = f + sigma * rng.standard_normal(n)
    return x, y.astype(np.float32), f.astype(np.float32)


def fit(x, y, cfg, *, chains, n_burn, n_save, num_trees, seed=0, **kw):
    start = time.perf_counter()
    bart = Bart(
        x,
        y,
        num_trees=num_trees,
        num_chains=chains,
        n_burn=n_burn,
        n_save=n_save,
        printevery=None,
        pbar=False,
        seed=seed,
        init_kw=cfg,
        **kw,
    )
    jax.block_until_ready(bart._mcmc_state)  # noqa: SLF001
    return bart, time.perf_counter() - start


def main(
    grid=((10_000, 4), (100_000, 4), (1_000_000, 1), (1_000_000, 4), (4_000_000, 1)),
    p=20,
    num_trees=200,
    n_burn=500,
    n_save=500,
    n_test=10_000,
    sigma=1.0,
    variants=None,
    data_devices=None,
):
    out = []
    variants = {k: VARIANTS[k] for k in variants or VARIANTS}
    bkw = dict(num_data_devices=data_devices) if data_devices else {}
    xt, _, ft = gen(n_test, p, 99, sigma)
    for n, chains in grid:
        x, y, _ = gen(n, p, 1, sigma)
        row = dict(n=n, chains=chains, p=p, num_trees=num_trees, n_burn=n_burn, n_save=n_save, **bkw)
        means = {}
        for name, cfg in variants.items():
            # the first fit pays for compilation; the second, with the same
            # shapes, reuses it and is the steady-state cost
            _, cold = fit(x, y, cfg, chains=chains, n_burn=n_burn, n_save=n_save, num_trees=num_trees, **bkw)
            bart, warm = fit(x, y, cfg, chains=chains, n_burn=n_burn, n_save=n_save, num_trees=num_trees, seed=1, **bkw)
            start = time.perf_counter()
            samples = np.asarray(bart.predict(xt, kind='latent_samples'))
            predict = time.perf_counter() - start
            samples = samples.reshape(-1, n_test)
            mean = samples.mean(axis=0)
            lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
            sigma_hat = np.asarray(bart.sigma_).reshape(-1) if hasattr(bart, 'sigma_') else None
            means[name] = mean
            res = dict(
                fit_cold_s=round(cold, 3),
                fit_warm_s=round(warm, 3),
                ms_per_iter=round(1e3 * warm / (n_burn + n_save), 4),
                predict_s=round(predict, 3),
                rmse=float(np.sqrt(np.mean(np.square(mean - ft)))),
                coverage95=float(np.mean((lo <= ft) & (ft <= hi))),
                interval_width=float(np.mean(hi - lo)),
            )
            if sigma_hat is not None:
                res['sigma_mean'] = float(sigma_hat[-n_save * chains :].mean())
            row[name] = res
            log(json.dumps(dict(n=n, chains=chains, variant=name, **res)))
        for name in variants:
            if name != 'bartz':
                row[name]['speedup_warm'] = round(row['bartz']['fit_warm_s'] / row[name]['fit_warm_s'], 2)
                row[name]['rms_diff_vs_bartz'] = float(
                    np.sqrt(np.mean(np.square(means[name] - means['bartz'])))
                )
        out.append(row)
    return out


def seed_baseline(grid=((10_000, 4), (100_000, 4), (1_000_000, 1), (1_000_000, 4), (4_000_000, 1)), p=20, num_trees=200, n_burn=500, n_save=500, n_test=10_000):
    """RMS difference of the posterior means of two stock fits with different seeds."""
    out = []
    xt, _, _ = gen(n_test, p, 99)
    for n, chains in grid:
        x, y, _ = gen(n, p, 1)
        means = []
        for seed in (1, 2):
            bart, _ = fit(x, y, {}, chains=chains, n_burn=n_burn, n_save=n_save, num_trees=num_trees, seed=seed)
            s = np.asarray(bart.predict(xt, kind='latent_samples')).reshape(-1, n_test)
            means.append(s.mean(axis=0))
        out.append(dict(n=n, chains=chains, rms_diff_seeds=float(np.sqrt(np.mean(np.square(means[0] - means[1]))))))
        log(json.dumps(out[-1]))
    return out
