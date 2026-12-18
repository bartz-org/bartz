# bartz/contrib/histobart/modal_bench.py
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

"""Build histobart and benchmark it on Modal GPUs.

    modal run modal_bench.py [--gpus RTX-PRO-6000,B200] [--quick]
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).parent
REPO = ROOT.parent.parent
BARTZ_IGNORE = ['.git', '.venv', '.asv', '_site', 'contrib', 'config/*_cache', '**/__pycache__']

image = (
    modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04', add_python='3.12')
    .apt_install('git', 'build-essential')
    .pip_install('jax[cuda12]==0.12.1')
    .add_local_dir(REPO, '/src/bartz', copy=True, ignore=BARTZ_IGNORE)
    .run_commands('cd /src/bartz && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 pip install .')
    .add_local_dir(ROOT / 'cuda', '/src/histobart/cuda', copy=True)
    .add_local_dir(ROOT / 'histobart', '/src/histobart/histobart', copy=True, ignore=['*.so', '__pycache__'])
    .add_local_file(ROOT / 'pyproject.toml', '/src/histobart/pyproject.toml', copy=True)
    .run_commands('cd /src/histobart && bash cuda/build.sh && pip install -e .')
    .add_local_file(ROOT / 'bench.py', '/src/histobart/bench.py')
    .add_local_file(ROOT / 'probe.py', '/src/histobart/probe.py')
    .add_local_file(ROOT / 'shardprobe.py', '/src/histobart/shardprobe.py')
    .add_local_file(ROOT / 'steptest.py', '/src/histobart/steptest.py')
    .add_local_file(ROOT / 'e2e.py', '/src/histobart/e2e.py')
    .add_local_dir(ROOT / 'tests', '/src/histobart/tests', ignore=['__pycache__'])
)

app = modal.App('histobart-bench', image=image)

# the bartz test suite needs its dev dependencies
test_image = (
    modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04', add_python='3.12')
    .apt_install('git', 'build-essential', 'curl')
    .pip_install('uv')
    .add_local_dir(REPO, '/src/bartz', copy=True, ignore=BARTZ_IGNORE)
    .run_commands('cd /src/bartz && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 uv sync --dev --extra=cuda12 --frozen')
    .add_local_dir(ROOT / 'cuda', '/src/histobart/cuda', copy=True)
    .add_local_dir(ROOT / 'histobart', '/src/histobart/histobart', copy=True, ignore=['*.so', '__pycache__'])
    .add_local_file(ROOT / 'pyproject.toml', '/src/histobart/pyproject.toml', copy=True)
    .run_commands(
        'cd /src/histobart && PYTHON=/src/bartz/.venv/bin/python bash cuda/build.sh'
        ' && uv pip install --python /src/bartz/.venv/bin/python --no-deps -e .'
    )
    .add_local_dir(ROOT / 'tests', '/src/histobart/tests', ignore=['__pycache__'])
)


@app.function(timeout=6 * 3600, image=test_image, cpu=16, memory=65536)
def bartz_tests(variant: str = '', args: str = '', nproc: int = 4) -> dict:
    """Run the test suite of bartz on the GPU, optionally with the kernels as defaults."""
    import os
    import shlex
    import subprocess
    import xml.etree.ElementTree as ET
    from pathlib import Path

    env = dict(
        os.environ,
        HISTOBART_DEFAULT=variant,
        HISTOBART_COUNTS_DIR='/tmp/hb_counts',
        PYTHONPATH='/src/histobart/tests',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',
        XLA_FLAGS='--xla_gpu_enable_command_buffer=',
    )
    cmd = [
        '/src/bartz/.venv/bin/python', '-m', 'pytest', '-p', 'hb_plugin', '--platform=gpu',
        f'--numprocesses={nproc}', '--dist=worksteal', '--junitxml=/tmp/junit.xml',
        '-q', '-p', 'no:cacheprovider', *shlex.split(args),
    ]
    proc = subprocess.run(cmd, cwd='/src/bartz', env=env, capture_output=True, text=True, check=False)
    tests, counts = {}, {}
    if Path('/tmp/junit.xml').exists():
        for case in ET.parse('/tmp/junit.xml').getroot().iter('testcase'):
            outcome = 'passed'
            for child in case:
                if child.tag in ('failure', 'error', 'skipped'):
                    outcome = child.tag
                    detail = (child.get('message') or '')[:300] + '\n' + (child.text or '')[-5000:]
                    tests[f"{case.get('classname')}::{case.get('name')}"] = [outcome, detail]
                    break
            else:
                tests[f"{case.get('classname')}::{case.get('name')}"] = [outcome, '']
    for f in Path('/tmp/hb_counts').glob('*.json'):
        for k, v in json.loads(f.read_text()).items():
            counts[k] = counts.get(k, 0) + v
    return dict(
        variant=variant, returncode=proc.returncode, tests=tests, kernel_traces=counts,
        tail=proc.stdout[-6000:], err=proc.stderr[-3000:],
    )


@app.local_entrypoint()
def run_bartz_tests(gpus: str = 'RTX-PRO-6000,B200', variants: str = 'stock,full,fused', args: str = '', nproc: int = 4):
    outdir = ROOT / 'results'
    outdir.mkdir(exist_ok=True)
    calls = {
        (g, v): bartz_tests.with_options(gpu=g).spawn('' if v == 'stock' else v, args, nproc)
        for g in gpus.split(',')
        for v in variants.split(',')
    }
    for (g, v), c in calls.items():
        try:
            res = c.get()
        except Exception as e:  # noqa: BLE001
            print('TESTS', g, v, 'ERROR', repr(e)[:500])
            continue
        (outdir / f'bartz-tests-{g}-{v}.json').write_text(json.dumps(res, indent=1))
        tally = {}
        for outcome, _ in res['tests'].values():
            tally[outcome] = tally.get(outcome, 0) + 1
        print('TESTS', g, v, res['returncode'], tally, res['kernel_traces'])


@app.function(timeout=6 * 3600)
def e2e(kw: dict | None = None) -> list:
    import sys

    sys.path.insert(0, '/src/histobart')
    import e2e as m

    return m.main(**(kw or {}))


@app.local_entrypoint()
def run_e2e(gpus: str = 'RTX-PRO-6000,B200', quick: bool = False, data_devices: int = 0):
    outdir = ROOT / 'results'
    outdir.mkdir(exist_ok=True)
    kw = dict(grid=((10_000, 2),), n_burn=20, n_save=20) if quick else None
    if data_devices:
        kw = dict(
            kw or {},
            data_devices=data_devices,
            variants=('bartz', 'trees'),
            grid=((100_000, 1), (1_000_000, 1), (1_000_000, 4), (4_000_000, 1), (4_000_000, 4), (16_000_000, 1)),
        )
    tag = f'shard{data_devices}-' if data_devices else ''
    calls = {g: e2e.with_options(gpu=g).spawn(kw) for g in gpus.split(',')}
    for g, c in calls.items():
        res = c.get()
        if not quick:
            (outdir / f'e2e-{tag}{g}.json').write_text(json.dumps(res, indent=1))
        for row in res:
            print('E2E', g, json.dumps(row))


@app.function(timeout=3600)
def bench(quick: bool = False) -> dict:
    import sys

    sys.path.insert(0, '/src/histobart')
    import bench as b

    return b.main(quick=quick)


@app.function(timeout=1800)
def probe() -> list:
    import sys

    sys.path.insert(0, '/src/histobart')
    import probe as p

    return p.main()


@app.function(timeout=3600)
def steptest(profile: bool = False) -> list:
    import os
    import sys

    if profile:
        os.environ['HISTOBART_PROFILE'] = '1'

    sys.path.insert(0, '/src/histobart')
    import steptest as p

    return p.main()


@app.function(timeout=3600)
def checks(general: bool = False, sparse: bool = False, shard: bool = False, no_peer: bool = False) -> dict:
    import os
    import sys

    if no_peer:
        os.environ['HISTOBART_NO_PEER'] = '1'

    sys.path.insert(0, '/src/histobart/tests')
    import check_step

    if shard:
        return check_step.main_shard()
    if sparse:
        return check_step.main_sparse()
    return check_step.main_general() if general else check_step.main()


@app.local_entrypoint()
def run_checks(
    gpus: str = 'RTX-PRO-6000', general: bool = False, sparse: bool = False, shard: bool = False, no_peer: bool = False
):
    outdir = ROOT / 'results'
    outdir.mkdir(exist_ok=True)
    calls = {g: checks.with_options(gpu=g).spawn(general, sparse, shard, no_peer) for g in gpus.split(',')}
    for g, c in calls.items():
        res = c.get()
        (outdir / f"checks-{'nopeer-' if no_peer else ''}{'shard-' if shard else 'sparse-' if sparse else 'general-' if general else ''}{g}.json").write_text(json.dumps(res, indent=1))
        print(g)
        for row in res['steps'] + res['fits']:
            print(json.dumps(row))


@app.function(timeout=1800)
def hostvar() -> dict:
    """Time one configuration, with the identity of the GPU it ran on."""
    import os
    import subprocess
    import sys

    os.environ['HISTOBART_VERBOSE'] = '1'

    sys.path.insert(0, '/src/histobart')
    import steptest as p

    q = 'uuid,serial,name,clocks.max.sm,power.limit,temperature.gpu,pstate'
    smi = subprocess.run(
        ['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader'],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    rows = p.main(grid=((4_000_000, 1),))
    return dict(smi=smi, rows=rows)


@app.local_entrypoint()
def run_hostvar(gpu: str = 'B200', copies: int = 4):
    calls = [hostvar.with_options(gpu=gpu).spawn() for _ in range(copies)]
    for c in calls:
        r = c.get()
        print('HOST', r['smi'])
        for row in r['rows']:
            print('HOST', json.dumps({k: v for k, v in row.items() if k.endswith('_ms')}))


@app.local_entrypoint()
def run_steptest(gpus: str = 'RTX-PRO-6000', profile: bool = False):
    calls = {g: steptest.with_options(gpu=g).spawn(profile) for g in gpus.split(',')}
    for g, c in calls.items():
        print(g)
        for row in c.get():
            print(json.dumps(row))


@app.function(timeout=3600)
def kernel_bench(leaves: int = 64) -> str:
    import subprocess

    return subprocess.run(
        ['/src/histobart/cuda/sweep_bench', str(leaves)], capture_output=True, text=True, check=False
    ).stdout


@app.local_entrypoint()
def run_kernel_bench(gpus: str = 'RTX-PRO-6000', leaves: int = 64):
    calls = {g: kernel_bench.with_options(gpu=g).spawn(leaves) for g in gpus.split(',')}
    for g, c in calls.items():
        Path(ROOT / 'results').mkdir(exist_ok=True)
        (ROOT / 'results' / f'kernel_{g}_{leaves}.txt').write_text(c.get())


@app.local_entrypoint()
def run_probe(gpu: str = 'RTX-PRO-6000'):
    for row in probe.with_options(gpu=gpu).remote():
        print(json.dumps(row))


@app.local_entrypoint()
def main(gpus: str = 'RTX-PRO-6000,B200', quick: bool = False):
    calls = {g: bench.with_options(gpu=g).spawn(quick) for g in gpus.split(',')}
    outdir = ROOT / 'results'
    outdir.mkdir(exist_ok=True)
    for gpu, call in calls.items():
        try:
            res = call.get()
        except Exception as e:  # noqa: BLE001
            print(f'{gpu}: FAILED: {e!r}')
            continue
        suffix = '-quick' if quick else ''
        (outdir / f'{gpu}{suffix}.json').write_text(json.dumps(res, indent=1))
        print(gpu, '->', res['gpu'])
        for row in res['probe'] + res['sweep'] + res['step']:
            print(json.dumps(row))


@app.function(timeout=3 * 3600)
def e2e_baseline() -> list:
    import sys

    sys.path.insert(0, '/src/histobart')
    import e2e as m

    return m.seed_baseline()


@app.local_entrypoint()
def run_e2e_baseline(gpus: str = 'RTX-PRO-6000,B200'):
    calls = {g: e2e_baseline.with_options(gpu=g).spawn() for g in gpus.split(',')}
    for g, c in calls.items():
        res = c.get()
        (ROOT / 'results' / f'e2e-baseline-{g}.json').write_text(json.dumps(res, indent=1))
        for row in res:
            print('E2E', g, json.dumps(row))


@app.function(timeout=3600)
def shardprobe(kw: dict | None = None) -> list:
    import os
    import sys

    kw = dict(kw or {})
    if kw.pop('no_peer', False):
        os.environ['HISTOBART_NO_PEER'] = '1'

    sys.path.insert(0, '/src/histobart')
    import shardprobe as m

    return m.main(**(kw or {}))


@app.local_entrypoint()
def run_shardprobe(gpus: str = 'RTX-PRO-6000:2', flags: str = '', models: str = '', devices: bool = True, profile: bool = False, grid: str = '', no_peer: bool = False):
    kw = dict(no_peer=no_peer, flags=tuple(flags.split(',')), models=tuple(models.split(',')), devices=devices)
    if profile:
        kw['profile'] = True
    if grid:
        kw['grid'] = tuple(tuple(int(v) for v in g.split('x')) for g in grid.split(','))
    calls = {g: shardprobe.with_options(gpu=g).spawn(kw) for g in gpus.split(',')}
    for g, c in calls.items():
        for row in c.get():
            print('SHARDPROBE', g, json.dumps(row))


@app.function(timeout=3600, image=test_image, cpu=8, memory=32768)
def script(name: str) -> str:
    """Run a script of tests/ in the environment of the bartz test suite."""
    import os
    import subprocess

    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_FLAGS='--xla_gpu_enable_command_buffer=')
    proc = subprocess.run(
        ['/src/bartz/.venv/bin/python', f'/src/histobart/tests/{name}'],
        cwd='/src/bartz', env=env, capture_output=True, text=True, check=False,
    )
    return proc.stdout[-20000:] + '\n--\n' + proc.stderr[-5000:]


@app.local_entrypoint()
def run_script(name: str, gpus: str = 'RTX-PRO-6000:2'):
    calls = {g: script.with_options(gpu=g).spawn(name) for g in gpus.split(',')}
    for g, c in calls.items():
        print(g)
        print(c.get())
