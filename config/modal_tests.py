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
the files in the git index are uploaded at each run, so `git add` a new file to
upload it. The jax compilation cache persists in a Modal volume, which keeps a
folder per python and jax version until it goes unused for 15 days.

Use T4s only one at a time: on many Modal machines with several T4s, copies
between the GPUs come out as zeros or stale data in some processes and not in
others, so arrays jax moves between GPUs are silently wrong. For several GPUs,
use L4s, which have all been sound.
"""

import argparse
import os
import random
import re
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from functools import cache
from pathlib import Path

import modal
from modal.types import FileEntry, FileEntryType

ROOT = '/root/bartz'
EXTRAS = '--extra=cuda13'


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
    """List the files in the git index, the ones to upload."""
    files = subprocess.run(
        ('git', 'ls-files', '--cached', '-z'),  # noqa: S607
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
        f'RUN uv sync --project=/deps --frozen --no-install-workspace {EXTRAS}',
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
        # use its date because its content may be seen half-written
        (stamp,) = volume.listdir(f'{folder.path}/last-used')
    except modal.exception.NotFoundError:  # older than the stamp, or just being made
        return folder.mtime
    else:
        return stamp.mtime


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


@app.function(gpu='T4', cpu=4, timeout=3600, volumes={'/jax_cache': jax_cache})
def tests(group: str, args: str, version: str) -> int:
    Path(ROOT, 'config', 'jax_cache').symlink_to('/jax_cache')
    # the image's extra, not the one the Makefile infers from the driver
    command = (
        'make',
        'tests-gpu',
        f'GROUP={group}',
        f'ARGS={args}',
        f'EXTRAS={EXTRAS}',
    )
    env = dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION=version)
    # Start MPS to let the pytest workers use the GPUs at the same time. Without
    # it they take turns, and tests that communicate between GPUs get ~20x slower
    # if two run together.
    subprocess.run(('nvidia-cuda-mps-control', '-d'), check=True)  # noqa: S607
    # the arguments come from the developer or CI running this
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode  # noqa: S603


def main() -> None:
    parser = argparse.ArgumentParser(description='Run `make tests-gpu` on Modal.')
    parser.add_argument('--group', default='', help='GROUP of `make tests-gpu`')
    parser.add_argument('--args', default='', help='ARGS of `make tests-gpu`')
    parser.add_argument(
        '--gpu', default='T4', help="Modal GPU type. Don't use T4:<N>, it's broken"
    )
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
        returncode = remote(cli.group, cli.args, version)
    sys.exit(returncode)


if __name__ == '__main__':
    main()
