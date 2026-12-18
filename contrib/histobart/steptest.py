# bartz/contrib/histobart/steptest.py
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

"""Check and time the bartz MCMC step with the sweep kernel."""

import json
import os
import sys
import time
from dataclasses import replace

import jax
import numpy as np
from jax import numpy as jnp
from jax import random

import histobart
from bartz import Bart
from bartz.mcmcstep import step
from histobart import HistocacheReduction

TRACES = []
_sweep = histobart._reduction.sweep


def counting_sweep(*a, **k):
    TRACES.append(k.get('mode'))
    return _sweep(*a, **k)


histobart._reduction.sweep = counting_sweep


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def main(grid=((10_000, 1), (10_000, 4), (100_000, 1), (100_000, 4), (1_000_000, 1), (1_000_000, 4), (4_000_000, 1), (4_000_000, 4)), num_trees=200, p=20):
    out = []
    for n, chains in grid:
        rng = np.random.default_rng(1)
        x = rng.standard_normal((p, n)).astype(np.float32)
        y = (np.sin(x[0]) + x[1] * x[2] + rng.standard_normal(n)).astype(np.float32)
        bart = Bart(x, y, num_trees=num_trees, n_burn=20, n_save=1, num_chains=chains,
                    maxdepth=6, printevery=None, pbar=False)
        state0 = bart._mcmc_state  # noqa: SLF001
        variants = dict(
            bartz=dict(),
            sweep=dict(resid_reduction_config=HistocacheReduction(sweep=True)),
            full=dict(resid_reduction_config=HistocacheReduction(sweep=True),
                      count_reduction_config=HistocacheReduction(grow=True)),
            fused=dict(resid_reduction_config=HistocacheReduction(fused=True)),
            trees=dict(resid_reduction_config=HistocacheReduction(sweep=True, general=True, data=True, trees=True),
                       count_reduction_config=HistocacheReduction(grow=True)),
            noop=dict(resid_reduction_config=HistocacheReduction(sweep=True, sweep_mode=9)),
            noop_full=dict(resid_reduction_config=HistocacheReduction(sweep=True, sweep_mode=9),
                           count_reduction_config=HistocacheReduction(grow=True)),
        )

        def with_config(cfg):
            state = jax.tree.map(jnp.copy, state0)
            return replace(state, config=replace(state.config, **cfg))

        row = dict(n=n, chains=chains, num_trees=num_trees)
        # correctness: same state, same key
        ref = {}
        one = {}
        for name in ('bartz', 'bartz2', 'sweep', 'full', 'fused'):
            nt = len(TRACES)
            s = with_config(variants[name.rstrip('2')])
            for j, k in enumerate(random.split(random.key(3), 5)):
                s = step(k, s)
                if j == 0:
                    one[name] = jax.tree.map(jnp.copy, s)
            ref[name] = s
            row[f'traced_{name}'] = len(TRACES) - nt
        f32 = lambda z: z.astype(jnp.float32)
        for name in ('bartz2', 'sweep', 'full', 'fused'):
            a, b = one['bartz'], one[name]
            row[f'{name}_step1_mismatch'] = sum(
                int(jnp.sum(getattr(a.forest, f) != getattr(b.forest, f)))
                for f in ('split_tree', 'var_tree', 'leaf_indices', 'count_tree',
                          'to_prune', 'move_node', 'affluence_tree', 'tree_life')
            ) + sum(
                int(getattr(a.forest, f) != getattr(b.forest, f)) if getattr(a.forest, f).ndim == 0
                else int(jnp.sum(getattr(a.forest, f) != getattr(b.forest, f)))
                for f in ('grow_prop_count', 'prune_prop_count', 'grow_acc_count', 'prune_acc_count')
            )
            row[f'{name}_step1_resid_maxdiff'] = float(jnp.abs(a.resid - b.resid).max())
            row[f'{name}_step1_leaf_maxdiff'] = float(jnp.abs(f32(a.forest.leaf_tree) - f32(b.forest.leaf_tree)).max())
            a, b = ref['bartz'], ref[name]
            row[f'{name}_resid_maxdiff'] = float(jnp.abs(a.resid - b.resid).max())
            row[f'{name}_leaf_maxdiff'] = float(jnp.abs(f32(a.forest.leaf_tree) - f32(b.forest.leaf_tree)).max())
            row[f'{name}_split_mismatch'] = int(jnp.sum(a.forest.split_tree != b.forest.split_tree))
            row[f'{name}_index_mismatch'] = int(jnp.sum(a.forest.leaf_indices != b.forest.leaf_indices))
            row[f'{name}_count_mismatch'] = int(jnp.sum(a.forest.count_tree != b.forest.count_tree))
        row['resid_rms'] = float(jnp.sqrt(jnp.mean(jnp.square(a.resid))))
        row['leaf_rms'] = float(jnp.sqrt(jnp.mean(jnp.square(f32(a.forest.leaf_tree)))))
        log('check', json.dumps(row))

        # timing: interleaved rounds, best of
        reps, rounds = 30, 6
        states = {}
        for name, cfg in variants.items():
            s = with_config(cfg)
            for k in random.split(random.key(5), 3):
                s = step(k, s)
            states[name] = jax.block_until_ready(s)
        best = dict.fromkeys(variants, float('inf'))
        for r in range(rounds):
            keys = random.split(random.key(100 + r), reps)
            for name in variants:
                s = states[name]
                t = time.perf_counter()
                for k in keys:
                    s = step(k, s)
                jax.block_until_ready(s)
                best[name] = min(best[name], 1e3 * (time.perf_counter() - t) / reps)
                states[name] = s
        for name in variants:
            row[name + '_ms'] = round(best[name], 3)
            if not name.startswith('noop'):
                row[name + '_rms'] = float(jnp.sqrt(jnp.mean(jnp.square(states[name].resid))))
        if os.environ.get('HISTOBART_PROFILE'):
            for name in ('full', 'fused'):
                histobart._reduction.profile()
                s = states[name]
                for k in random.split(random.key(7), 20):
                    s = step(k, s)
                jax.block_until_ready(s)
                states[name] = s
                for k, v in histobart._reduction.profile().items():
                    row[f'{name}_kernel_{k}_ms'] = round(v, 3)
        log('step', json.dumps(row))
        out.append(row)
    return out
