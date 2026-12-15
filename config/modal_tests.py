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
the working tree, minus `.git`, is uploaded at each run. The jax compilation
cache persists in a Modal volume.
"""

import argparse
import os
import random
import re
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import modal

ROOT = '/root/bartz'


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
    """Version the checkout with `git describe`, for hatch-vcs without `.git`."""
    describe = subprocess.run(
        ('git', 'describe', '--tags', '--match=v*', '--long', '--dirty'),  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    match = re.fullmatch(r'v(.+)-(\d+)-g(\w+)(-dirty)?\n', describe)
    assert match, f'unexpected `git describe` output {describe!r}'
    tag, distance, commit, dirty = match.groups()
    return f'{tag}.post{distance}+g{commit}' + ('.dirty' if dirty else '')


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
    .add_local_dir(
        '.',
        ROOT,
        ignore=['.git', '.venv', '**/__pycache__', 'config/jax_cache', '_site'],
    )
)

app = modal.App('bartz-tests', image=image)
jax_cache = modal.Volume.from_name('bartz-jax-cache', create_if_missing=True, version=2)


@app.function(gpu='T4', cpu=4, timeout=3600, volumes={'/jax_cache': jax_cache})
def tests(group: str, args: str, version: str) -> int:
    Path(ROOT, 'config', 'jax_cache').symlink_to('/jax_cache')
    command = ['make', 'tests-gpu', f'GROUP={group}', f'ARGS={args}']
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
