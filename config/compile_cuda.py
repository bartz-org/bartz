# bartz/config/compile_cuda.py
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

"""Compile the CUDA kernels of `bartz.mcmcstep` to PTX, the intermediate language of the driver.

As a build hook of the package, this compiles the kernels if that's possible and
they changed. As a script, it always compiles them, or fails.

The compiler is clang, gotten with pixi (https://pixi.prefix.dev). There's no
need for a gpu or the CUDA toolkit.
"""

import re
import subprocess
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
from shutil import rmtree, which
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

CUDA_DIR = Path(__file__).parents[1] / 'src' / 'bartz' / 'mcmcstep' / '_cuda'
PTX_DIR = CUDA_DIR / 'ptx'

# Fixed, to get the same PTX everywhere. The speed of the kernels depends on what
# clang does with the loops, so benchmark them when changing version.
CLANG_VERSION = '23.1.7'
CLANG_PACKAGE = f'clang-{CLANG_VERSION.partition(".")[0]}'
CLANG = (
    *('pixi', 'exec', '--channel=conda-forge'),
    *(f'--spec={CLANG_PACKAGE}=={CLANG_VERSION}', CLANG_PACKAGE),
)

CLANG_OPTIONS = (
    *('-x', 'cuda', '-std=c++17', '-O3', '-S'),
    # the kernels do not depend on the host, but fix it to be sure
    '--target=x86_64-unknown-linux-gnu',
    # only the kernels, without the CUDA toolkit
    *('--cuda-device-only', '-nocudainc', '-nocudalib', '-nostdinc'),
    # oldest architecture supported by jax with CUDA 13 (Turing); the driver
    # compiles the PTX for the architecture of the gpu at hand if it's newer
    '--offload-arch=sm_75',
    # PTX version, supported by all the drivers for CUDA >= 12.0
    '--cuda-feature=+ptx80',
)

# Max registers per thread. A cap is needed for two blocks of 256 threads of
# `loop_over_trees` to always fit together in a multiprocessor.
MAX_REGISTERS = 128

# preprocessor macros of the variants of each kernel, that go in the file name
VARIANTS: dict[str, tuple[dict[str, int], ...]] = dict(
    loop_over_trees=tuple(
        dict(K=k, WEIGHTS=w) for k, w in product((1, 2, 3, 4), (0, 1, 2))
    ),
    update_leaf_indices=tuple(dict(C=c) for c in (0, 1, 4, 9, 16)),
)


def ptx_name(kernel: str, macros: dict[str, int]) -> str:
    """Return the name of the file with the PTX of a variant of a kernel."""
    return '_'.join((kernel, *map(str, macros.values()))) + '.ptx'


def header() -> str:
    """Return the first line of the PTX files, that identifies their source."""
    sources = (Path(__file__), *sorted(CUDA_DIR.glob('*.cu')), CUDA_DIR / 'builtins.h')
    content = b''.join(path.read_bytes() for path in sources)
    return f'// compiled from {sha256(content).hexdigest()}'


def up_to_date() -> bool:
    """Check if the PTX files are the ones `write_ptx` would write."""
    expected = {
        ptx_name(kernel, macros): header()
        for kernel, variants in VARIANTS.items()
        for macros in variants
    }
    actual = {
        path.name: path.read_text().partition('\n')[0] for path in PTX_DIR.glob('*')
    }
    return actual == expected


def clang_available() -> bool:
    """Check if clang works, downloading it if needed."""
    if which('pixi') is None:
        return False
    else:
        return subprocess.run((*CLANG, '--version'), check=False).returncode == 0  # noqa: S603, fixed command


def compile_to_ptx(kernel: str, macros: dict[str, int]) -> str:
    """Compile a variant of a kernel."""
    defines = (f'-D{name}={value}' for name, value in macros.items())
    command = (*CLANG, *CLANG_OPTIONS, *defines, f'{CUDA_DIR / kernel}.cu', '-o', '-')
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout  # noqa: S603, fixed command


def finalize(ptx: str) -> str:
    """Cap the registers, mark the source, and drop what's useless."""
    ptx, count = re.subn(
        r'(\.entry [^{]*)\{', rf'\1.maxnreg {MAX_REGISTERS}\n{{', ptx, count=1
    )
    assert count == 1
    lines = (re.sub(r'\s*//.*', '', line).rstrip() for line in ptx.splitlines())
    return '\n'.join((header(), *filter(None, lines), ''))


def write_ptx() -> None:
    """Write the PTX of all the variants of the kernels."""
    files = {
        ptx_name(kernel, macros): finalize(compile_to_ptx(kernel, macros))
        for kernel, variants in VARIANTS.items()
        for macros in variants
    }
    rmtree(PTX_DIR, ignore_errors=True)
    PTX_DIR.mkdir()
    for name, ptx in files.items():
        (PTX_DIR / name).write_text(ptx)


class CudaBuildHook(BuildHookInterface):
    """Put the PTX files in the package, compiling them if needed and possible."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:  # noqa: ARG002
        if up_to_date():
            pass
        elif clang_available():
            write_ptx()
        else:
            # outdated kernels could be launched with the wrong arguments
            rmtree(PTX_DIR, ignore_errors=True)
            self.app.display_warning(
                'building without the CUDA kernels, could not run clang with pixi'
            )
        # include them although git ignores them
        path = PTX_DIR.relative_to(self.root).as_posix()
        build_data['artifacts'].append(f'/{path}/*.ptx')


def main() -> None:
    parser = ArgumentParser(description='Compile the CUDA kernels to PTX.')
    parser.parse_args()
    if not clang_available():
        parser.error('could not run clang with pixi, see https://pixi.prefix.dev')
    write_ptx()
    print(f'Written {PTX_DIR}')


if __name__ == '__main__':
    main()
