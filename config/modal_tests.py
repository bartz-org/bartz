# bartz/config/modal_tests.py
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

"""
Run `make tests-gpu` on a cloud GPU with Modal, see `make tests-modal`.

The image holds the locked dependencies, so it's rebuilt only when they change;
the files git doesn't ignore are uploaded at each run. The jax compilation
cache persists in a Modal volume, which keeps a folder per python and jax
version until it goes unused for 15 days.

Many Modal machines with several T4s corrupt copies between their GPUs, at
times, so CI uses L4s, which have all been sound so far. In case, the tests
first run `config/check_p2p.py`, and move to another machine if it fails.
"""

import argparse
import os
import random
import re
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from datetime import datetime
from functools import cache
from pathlib import Path

import modal
from modal.types import FileEntry, FileEntryType

ROOT = '/root/bartz'
P2P_CORRUPTED = 2  # exit status of config/check_p2p.py
MAX_MACHINES = 10


def uv_version() -> str:
    """Read the uv version pinned for all the workflows, see `setup-uv`."""
    if modal.is_local():
        config = Path('prek.toml').read_text()
        match = re.search(
            r'astral-sh/uv-pre-commit"\n.*# *frozen: *v?(\S+)', config, re.MULTILINE
        )
        assert match, 'no frozen uv-pre-commit rev in prek.toml'
        return match.group(1)
    else:  # the container imports this file too
        return ''


def bartz_version() -> str:
    """Version the checkout like hatch-vcs, which can't without `.git`."""
    from setuptools_scm import get_version  # noqa: PLC0415, not in the container

    return get_version()


@cache
def checkout() -> frozenset[Path]:
    """List the files git doesn't ignore, the ones to upload."""
    files = subprocess.run(
        ('git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'),  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return frozenset(Path(f) for f in files.split('\0') if f)


image = (
    modal.Image.debian_slim()
    .apt_install('git', 'make')  # git for GitPython in tests/test_config.py
    # `Image.uv_sync` would do this, but its toml parser chokes on pyproject.toml
    .dockerfile_commands(
        f'COPY --from=ghcr.io/astral-sh/uv:{uv_version()} /uv /usr/local/bin/uv',
        'COPY /pyproject.toml /uv.lock /.python-version /deps/',
        'RUN uv sync --project=/deps --frozen --no-install-workspace --extra=cuda13',
        context_files={
            f'/{f}': f for f in ('pyproject.toml', 'uv.lock', '.python-version')
        },
    )
    # `uv run` in the Makefile installs bartz into this environment
    .env({'UV_PROJECT_ENVIRONMENT': '/deps/.venv'})
    .add_local_dir('.', ROOT, ignore=lambda path: path not in checkout())
)

app = modal.App('bartz-tests', image=image)
jax_cache = modal.Volume.from_name('bartz-jax-cache', create_if_missing=True, version=2)


def last_used(volume: modal.Volume, folder: FileEntry) -> float:
    """Read when the tests last used a cache folder, see `tests/conftest.py`."""
    try:
        stamp = b''.join(volume.read_file(f'{folder.path}/last-used'))
    except FileNotFoundError:  # older than the stamp, or just being made
        return folder.mtime
    else:
        return datetime.fromisoformat(stamp.decode()).timestamp()


def prune_cache(volume: modal.Volume, max_idle: float) -> None:
    """Delete the folders of `volume` the tests didn't use for `max_idle` seconds."""
    now = time.time()
    entries = volume.listdir('/')
    folders = (e for e in entries if e.type == FileEntryType.DIRECTORY)
    for folder in folders:
        # parallel runs prune too, so the folder may vanish meanwhile
        with suppress(FileNotFoundError):
            if now - last_used(volume, folder) > max_idle:
                print(f'Deleting {folder.path} from the jax cache, unused')
                volume.remove_file(folder.path, recursive=True)


@app.function(
    gpu='T4',
    cpu=4,
    timeout=3600,
    volumes={'/jax_cache': jax_cache},
    # a new container for each call, so a retry gets another machine
    max_inputs=1,  # WORKAROUND(modal<1.3.0): single_use_containers=True
)
def tests(group: str, args: str, version: str) -> int | None:
    """Run the tests, or return `None` if the GPUs corrupt copies."""
    check = (sys.executable, 'config/check_p2p.py')
    p2p = subprocess.run(check, cwd=ROOT, check=False)  # noqa: S603
    if p2p.returncode == P2P_CORRUPTED:
        return None
    p2p.check_returncode()

    Path(ROOT, 'config', 'jax_cache').symlink_to('/jax_cache')
    command = ('make', 'tests-gpu', f'GROUP={group}', f'ARGS={args}')
    env = dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION=version)
    # the arguments come from the developer or CI running this
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode  # noqa: S603


def main() -> None:
    parser = argparse.ArgumentParser(description='Run `make tests-gpu` on Modal.')
    parser.add_argument('--group', default='', help='GROUP of `make tests-gpu`')
    parser.add_argument('--args', default='', help='ARGS of `make tests-gpu`')
    parser.add_argument('--gpu', default='T4', help='Modal GPU type')
    cli = parser.parse_args()
    version = bartz_version()
    prune_cache(jax_cache, max_idle=15 * 24 * 3600)
    with modal.enable_output(), ExitStack() as stack:
        # Modal rate-limits creating apps, e.g. by parallel CI jobs, and its
        # client soon gives up: retry with random backoff
        for wait in (30, 60, 120, 240, None):
            try:
                stack.enter_context(app.run())
            except modal.exception.ResourceExhaustedError:
                if wait is None:
                    raise
                time.sleep(random.uniform(wait / 2, wait))  # noqa: S311
            else:
                break
        remote = tests.with_options(gpu=cli.gpu).remote
        for _ in range(MAX_MACHINES):
            returncode = remote(cli.group, cli.args, version)
            if returncode is not None:
                break
            print('The GPUs corrupt copies, moving to another machine', flush=True)
        else:
            returncode = f'The GPUs corrupted copies on {MAX_MACHINES} machines'
    sys.exit(returncode)


if __name__ == '__main__':
    main()
