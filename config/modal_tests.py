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
the working tree is uploaded at each run. The jax compilation cache persists in
a Modal volume.
"""

import re
import subprocess
import sys
from pathlib import Path

import modal

ROOT = '/root/bartz'


def uv_version() -> str:
    """Read the uv version pinned for all the workflows, see `setup-uv`."""
    if not modal.is_local():  # the container imports this file too
        return ''
    config = Path('prek.toml').read_text()
    match = re.search(
        r'astral-sh/uv-pre-commit"\n.*# *frozen: *v?(\S+)', config, re.MULTILINE
    )
    assert match, 'no frozen uv-pre-commit rev in prek.toml'
    return match.group(1)


image = (
    modal.Image.debian_slim()
    .apt_install('git', 'make')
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
        '.', ROOT, ignore=['.venv', '**/__pycache__', 'config/jax_cache', '_site']
    )
)

app = modal.App('bartz-tests', image=image)
jax_cache = modal.Volume.from_name('bartz-jax-cache', create_if_missing=True, version=2)


@app.function(gpu='T4', cpu=4, timeout=3600, volumes={'/jax_cache': jax_cache})
def tests(group: str, args: str) -> int:
    Path(ROOT, 'config', 'jax_cache').symlink_to('/jax_cache')
    command = ['make', 'tests-gpu', f'GROUP={group}', f'ARGS={args}']
    # the arguments come from the developer or CI running this
    return subprocess.run(command, cwd=ROOT, check=False).returncode  # noqa: S603


@app.local_entrypoint()
def main(group: str = '', args: str = '', gpu: str = 'T4') -> None:
    returncode = tests.with_options(gpu=gpu).remote(group, args)
    if returncode:
        sys.exit(returncode)
