# histobart

Single-pass CUDA kernels for the BART MCMC step of [bartz](https://github.com/bartz-org/bartz),
built on the ideas of [histocache](https://github.com/brycelelbach/histocache)
(shared-memory privatized histograms, one column per warp lane, combined once
per pass).

One CUDA op per MCMC step runs the whole loop over trees. For each tree it
makes a single pass over the data that

1. applies the pending prune and the proposed grow move to the leaf indices
   and counts the points in the new right child (`fused=True`),
2. subtracts the previous tree's leaf change from the residuals,
3. accumulates the per-leaf residual sums in a privatized shared-memory
   histogram,

then evaluates the Metropolis-Hastings ratio, accepts or rejects, and draws
the leaves, all on the device. Blocks of a chain synchronize between trees
with a global-memory barrier.

## Use

    cd contrib/histobart
    bash cuda/build.sh        # needs nvcc and jax
    pip install -e .

```python
from histobart import HistocacheReduction
Bart(x, y, init_kw=dict(
    resid_reduction_config=HistocacheReduction(sweep=True),
    count_reduction_config=HistocacheReduction(grow=True),
))
# or everything in one kernel:
Bart(x, y, init_kw=dict(resid_reduction_config=HistocacheReduction(fused=True)))
# or every part of the step as CUDA kernels, for all models:
Bart(x, y, init_kw=dict(
    resid_reduction_config=HistocacheReduction(sweep=True, general=True, data=True, trees=True),
    count_reduction_config=HistocacheReduction(grow=True),
))
```

`HistocacheReduction(trees=True)` runs every GPU case through CUDA kernels:
weighted, missing-data, multivariate and sparse models, and data sharded
across GPUs. Only CPU runs and empty data use stock bartz.

## Results

Time of a full `bartz.mcmcstep.step`, 200 trees, p=20, ms per step per call
(`modal run modal_bench.py::run_steptest --gpus RTX-PRO-6000,B200`).
`sweep+grow` uses two kernels per step, `fused` one.

| n x chains | GPU | bartz | sweep+grow | fused | best speedup |
|---|---|---|---|---|---|
| 10k x 1 | RTX PRO 6000 | 1.73 | 0.94 | 1.12 | 1.9x |
| 10k x 4 | RTX PRO 6000 | 1.74 | 0.94 | 1.13 | 1.8x |
| 100k x 1 | RTX PRO 6000 | 1.95 | 0.93 | 1.14 | 2.1x |
| 100k x 4 | RTX PRO 6000 | 2.67 | 1.08 | 1.23 | 2.5x |
| 1M x 1 | RTX PRO 6000 | 3.70 | 1.78 | 1.83 | 2.1x |
| 1M x 4 | RTX PRO 6000 | 9.38 | 3.71 | 3.47 | 2.7x |
| 4M x 1 | RTX PRO 6000 | 8.00 | 3.87 | 3.60 | 2.2x |
| 4M x 4 | RTX PRO 6000 | 27.68 | 13.75 | 13.29 | 2.1x |
| 10k x 1 | B200 | 2.15 | 1.12 | 1.35 | 1.9x |
| 10k x 4 | B200 | 2.31 | 1.15 | 1.39 | 2.0x |
| 100k x 1 | B200 | 2.39 | 1.18 | 1.41 | 2.0x |
| 100k x 4 | B200 | 3.28 | 1.42 | 1.63 | 2.3x |
| 1M x 1 | B200 | 3.74 | 2.03 | 2.12 | 1.8x |
| 1M x 4 | B200 | 8.72 | 4.61 | 4.51 | 1.9x |
| 4M x 1 | B200 | 7.63 | 4.65 | 4.54 | 1.7x |
| 4M x 4 | B200 | 27.78 | 14.85 | 13.93 | 2.0x |

The `run_*` entry points write their raw output to `results/`.

## End to end

`modal run modal_bench.py::run_e2e` fits `Bart` on Friedman data (p=20, 200
trees, 500 burn-in + 500 saved iterations per chain), then predicts 10,000
held-out points. Warm = second fit with compilation cached; cold includes
compilation. RMSE and 95% interval coverage are against the true function.

| n x chains | GPU | variant | warm fit s | speedup | cold fit s | RMSE | coverage | interval width |
|---|---|---|---|---|---|---|---|---|
| 10k x 4 | RTX-PRO-6000 | stock | 2.01 |  | 9.9 | 0.2506 | 0.972 | 1.217 |
| 10k x 4 | RTX-PRO-6000 | two kernels | 0.93 | 2.15x | 4.1 | 0.2556 | 0.967 | 1.190 |
| 10k x 4 | RTX-PRO-6000 | one kernel | 1.11 | 1.81x | 4.1 | 0.2607 | 0.968 | 1.211 |
| 100k x 4 | RTX-PRO-6000 | stock | 2.91 |  | 6.8 | 0.1143 | 0.963 | 0.548 |
| 100k x 4 | RTX-PRO-6000 | two kernels | 1.18 | 2.46x | 4.2 | 0.1147 | 0.964 | 0.559 |
| 100k x 4 | RTX-PRO-6000 | one kernel | 1.32 | 2.20x | 4.3 | 0.1126 | 0.966 | 0.550 |
| 1M x 1 | RTX-PRO-6000 | stock | 4.26 |  | 8.4 | 0.1142 | 0.535 | 0.167 |
| 1M x 1 | RTX-PRO-6000 | two kernels | 1.89 | 2.26x | 5.1 | 0.1104 | 0.519 | 0.155 |
| 1M x 1 | RTX-PRO-6000 | one kernel | 1.93 | 2.21x | 4.8 | 0.1159 | 0.523 | 0.164 |
| 1M x 4 | RTX-PRO-6000 | stock | 10.09 |  | 12.7 | 0.0659 | 0.960 | 0.331 |
| 1M x 4 | RTX-PRO-6000 | two kernels | 3.77 | 2.67x | 6.5 | 0.0670 | 0.964 | 0.333 |
| 1M x 4 | RTX-PRO-6000 | one kernel | 3.54 | 2.85x | 6.5 | 0.0654 | 0.966 | 0.335 |
| 4M x 1 | RTX-PRO-6000 | stock | 9.89 |  | 13.7 | 0.1003 | 0.475 | 0.131 |
| 4M x 1 | RTX-PRO-6000 | two kernels | 4.00 | 2.48x | 6.9 | 0.1005 | 0.483 | 0.133 |
| 4M x 1 | RTX-PRO-6000 | one kernel | 3.69 | 2.68x | 6.6 | 0.1036 | 0.462 | 0.131 |
| 10k x 4 | B200 | stock | 2.66 |  | 19.7 | 0.2514 | 0.973 | 1.211 |
| 10k x 4 | B200 | two kernels | 1.22 | 2.19x | 8.8 | 0.2614 | 0.968 | 1.203 |
| 10k x 4 | B200 | one kernel | 1.58 | 1.69x | 8.3 | 0.2554 | 0.971 | 1.199 |
| 100k x 4 | B200 | stock | 4.15 |  | 12.3 | 0.1139 | 0.963 | 0.558 |
| 100k x 4 | B200 | two kernels | 1.62 | 2.56x | 7.9 | 0.1149 | 0.964 | 0.557 |
| 100k x 4 | B200 | one kernel | 1.79 | 2.32x | 7.7 | 0.1108 | 0.971 | 0.556 |
| 1M x 1 | B200 | stock | 4.34 |  | 12.9 | 0.1132 | 0.514 | 0.161 |
| 1M x 1 | B200 | two kernels | 2.35 | 1.85x | 9.4 | 0.1173 | 0.505 | 0.162 |
| 1M x 1 | B200 | one kernel | 2.36 | 1.84x | 9.2 | 0.1153 | 0.483 | 0.153 |
| 1M x 4 | B200 | stock | 9.04 |  | 15.4 | 0.0668 | 0.966 | 0.336 |
| 1M x 4 | B200 | two kernels | 4.87 | 1.86x | 11.5 | 0.0670 | 0.962 | 0.335 |
| 1M x 4 | B200 | one kernel | 4.88 | 1.85x | 11.3 | 0.0660 | 0.965 | 0.334 |
| 4M x 1 | B200 | stock | 8.47 |  | 17.7 | 0.0990 | 0.475 | 0.129 |
| 4M x 1 | B200 | two kernels | 4.99 | 1.70x | 11.5 | 0.1035 | 0.464 | 0.131 |
| 4M x 1 | B200 | one kernel | 4.82 | 1.76x | 11.5 | 0.1046 | 0.477 | 0.136 |

The posterior means of the kernel fits differ from stock by 0.06-0.18 RMS,
within the 0.08-0.20 between two stock fits with different seeds
(`run_e2e_baseline`). The single-chain rows undercover for stock and kernels
alike, presumably because one chain of 1,000 iterations has not mixed.

`modal run modal_bench.py::run_bartz_tests` runs the test suite of bartz on
the GPU with the kernels as the default reductions of `mcmcstep.init`
(`tests/hb_plugin.py`).
The only failures are `test_npz.py::test_schema_matches_archive[bart|bcf]`,
which compare the saved config against an archive saved with the stock
default.

## Correctness

`modal run modal_bench.py::run_checks --gpus RTX-PRO-6000,B200` compares
against stock bartz from the same state and keys, over odd sizes, 1-3
chains, u8/u16 indices and predictors, random tree scan, min-points
constraints, probit, and all launch geometries: after 1 and 4 steps every
integer and boolean field of the state (trees, leaf indices, counts,
acceptances) is identical, floats differ by rounding. Whole fits give the
same test RMSE and posterior spread as stock.

On a GPU the reductions are not bitwise reproducible, so a Metropolis
decision that sits on the threshold can occasionally flip; stock bartz does
the same against itself.

## Data split across two GPUs

Devices exchange each tree's per-leaf sums inside the kernel: through peer
device memory where the GPUs support it (B200), otherwise through mapped
host memory. ms per step, 200 trees, p=20
(`modal run modal_bench.py::run_shardprobe --gpus B200:2 --models ,w,k2,wk2`).

| model | n x chains | 2x B200 bartz | kernels | 2x RTX PRO 6000 bartz | kernels |
|---|---|---|---|---|---|
| scalar | 100k x 1 | 3.88 | 3.12 | 6.40 | 2.83 |
| scalar | 1M x 1 | 4.75 | 3.64 | 6.31 | 3.28 |
| scalar | 4M x 1 | 6.78 | 5.37 | 7.45 | 4.74 |
| scalar | 1M x 4 | 7.53 | 5.31 | 8.77 | 4.50 |
| weighted | 100k x 1 | 3.72 | 3.28 | 7.12 | 3.16 |
| weighted | 1M x 1 | 4.64 | 3.60 | 6.93 | 3.58 |
| weighted | 4M x 1 | 6.85 | 5.31 | 7.85 | 5.13 |
| weighted | 1M x 4 | 7.54 | 5.18 | 9.30 | 4.81 |
| 2 outcomes | 100k x 1 | 4.31 | 3.67 | 5.44 | 3.67 |
| 2 outcomes | 1M x 1 | 5.50 | 4.33 | 6.65 | 4.29 |
| 2 outcomes | 4M x 1 | 8.55 | 6.68 | 11.34 | 6.22 |
| 2 outcomes | 1M x 4 | 11.17 | 6.74 | 13.72 | 6.03 |
| weighted, 2 outcomes | 100k x 1 | 4.93 | 4.40 | 8.98 | 4.09 |
| weighted, 2 outcomes | 1M x 1 | 8.13 | 4.84 | 9.69 | 4.96 |
| weighted, 2 outcomes | 4M x 1 | 13.03 | 7.78 | 18.69 | 7.39 |
| weighted, 2 outcomes | 1M x 4 | 15.26 | 7.89 | 20.64 | 6.74 |

The 100k rows on B200 vary by run: over six runs the weighted two-outcome
case ranged from 1% slower to 28% faster than bartz.
