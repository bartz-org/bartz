# bartz/contrib/histobart/shardprobe.py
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

"""Time the MCMC step with the data sharded across devices."""

import json
import os
import sys
import time
from dataclasses import replace

import jax
import numpy as np
from bartz import Bart
from bartz.mcmcstep import step
from jax import numpy as jnp
from jax import random

from histobart import HistocacheReduction

TREES = dict(
    resid_reduction_config=HistocacheReduction(sweep=True, general=True, data=True, trees=True),
    count_reduction_config=HistocacheReduction(grow=True),
)


def main(grid=((100_000, 1), (1_000_000, 1), (4_000_000, 1), (1_000_000, 4)), num_trees=200, p=20, flags=('',), models=('',), devices=True, profile=False):
    out = []
    if profile:
        os.environ['HISTOBART_PROFILE'] = '1'
    devs = sorted({1, jax.device_count()}) if devices else ()
    for n, chains, model in ((n, c, m) for n, c in grid for m in models):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((p, n)).astype(np.float32)
        y = (np.sin(x[0]) + x[1] * x[2] + rng.standard_normal(n)).astype(np.float32)
        mkw = {}
        if model == 'w':
            mkw = dict(error_scale=rng.uniform(0.5, 2.0, n).astype(np.float32))
        elif model.startswith('k'):
            k = int(model[1:])
            y = np.stack([y + i * x[3 + i] for i in range(k)])
        elif model.startswith('wk'):
            k = int(model[2:])
            y = np.stack([y + i * x[3 + i] for i in range(k)])
            mkw = dict(error_scale=rng.uniform(0.5, 2.0, (k, n)).astype(np.float32))
        for d in (None, *devs):
            row = dict(n=n, chains=chains, model=model, data_devices=d)
            for name, cfg, flag in (('bartz', {}, ''), *(('trees' + f, TREES, f) for f in flags)):
                jax.clear_caches()
                kw = {} if d is None else dict(num_data_devices=d)
                bart = Bart(x, y, num_trees=num_trees, n_burn=3, n_save=1, num_chains=chains,
                            maxdepth=6, printevery=None, pbar=False, init_kw=cfg, **kw, **mkw)
                s = bart._mcmc_state  # noqa: SLF001
                keys = random.split(random.key(3), 43)
                for i in range(3):
                    s = step(keys[i], s)
                jax.block_until_ready(s)
                start = time.perf_counter()
                for i in range(3, 43):
                    s = step(keys[i], s)
                jax.block_until_ready(s)
                row[name] = round(1e3 * (time.perf_counter() - start) / 40, 3)
                if os.environ.get('HISTOBART_PROFILE') and cfg:
                    import ctypes
                    from pathlib import Path

                    import histobart

                    print('HBPROF --', json.dumps(row), file=sys.stderr, flush=True)
                    lib = ctypes.cdll.LoadLibrary(str(Path(histobart.__file__).parent / 'libhistobart.so'))
                    lib.histobart_profile_dump(1)
                del bart, s
            print('SHARDPROBE', json.dumps(row), file=sys.stderr, flush=True)
            out.append(row)
    return out
