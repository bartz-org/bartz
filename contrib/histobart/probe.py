# bartz/contrib/histobart/probe.py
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

"""Per-call cost of the kernels inside an XLA loop, in microseconds.

`noop` is the floor of one loop iteration. `bartz`/`sum`/`count` reduce n
values into nbins bins with stock bartz and histobart; `upd_bartz`/`upd_sum`
also apply a per-leaf update to the residuals first (one tree of the BART
sweep), stock versus the fused single-pass kernel.
"""

import json
import sys
import time

import jax
from jax import lax, random
from jax import numpy as jnp

import histobart
from bartz.mcmcstep import AutoBatchedReduction


def main(quick=False):
    out = []
    K = 2000
    stock = AutoBatchedReduction()
    for n in ((100_000,) if quick else (1000, 100_000, 1_000_000, 10_000_000)):
        for nbins in (16, 64):
            idx = random.randint(random.key(0), (n,), 0, nbins, jnp.uint8)
            vals = random.normal(random.key(1), (n,))
            variants = dict(
                noop=lambda v, i: v[:nbins] * 2,
                bartz=lambda v, i: stock._reduce(v, i, size=nbins, dtype=jnp.float32, data_sharded=False),
            )
            variants['sum'] = lambda v, i: histobart.sum_by_index(v, i, nbins)
            variants['count'] = lambda v, i: histobart.count(i, nbins).astype(jnp.float32)
            row = dict(n=n, nbins=nbins)
            for name, f in variants.items():
                @jax.jit
                def loop(vals, idx, f=f):
                    return lax.fori_loop(0, K, lambda _, s: f(vals, idx) + 0 * s, jnp.zeros(nbins))
                jax.block_until_ready(loop(vals, idx))
                t = time.perf_counter()
                jax.block_until_ready(loop(vals, idx))
                row[name] = round(1e6 * (time.perf_counter() - t) / K, 2)
            # fused update+sum against the same work in stock ops
            idx2 = random.randint(random.key(2), (2, n), 0, nbins, jnp.uint8)
            delta = 1e-6 * random.normal(random.key(3), (nbins,))
            t0, t1 = jnp.uint8(0), jnp.uint8(1)

            def stock_step(r):
                r = r + delta[idx2[0]]
                return r, stock._reduce(r, idx2[1], size=nbins, dtype=jnp.float32, data_sharded=False)

            fs = dict(upd_bartz=stock_step)
            fs['upd_sum'] = lambda r: histobart.update_and_sum(r, idx2, t1, t0, delta)
            for name, f in fs.items():
                @jax.jit
                def loop(vals, f=f):
                    def body(_, c):
                        r, s = f(c[0])
                        return r, s
                    return lax.fori_loop(0, K, body, (vals, jnp.zeros(nbins)))
                jax.block_until_ready(loop(vals))
                t = time.perf_counter()
                jax.block_until_ready(loop(vals))
                row[name] = round(1e6 * (time.perf_counter() - t) / K, 2)
            print('probe', json.dumps(row), file=sys.stderr, flush=True)
            out.append(row)
    return out
