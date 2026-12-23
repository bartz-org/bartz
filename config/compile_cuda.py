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

Requires NVIDIA's runtime compiler as python package ``nvidia-cuda-nvrtc-cu12``,
available for Linux and Windows. No gpu or host compiler is needed.
"""

import re
from argparse import ArgumentParser
from ctypes import CDLL, byref, c_char_p, c_size_t, c_void_p, create_string_buffer
from hashlib import sha256
from importlib.util import find_spec
from itertools import product
from pathlib import Path

CUDA_DIR = Path(__file__).parents[1] / 'src' / 'bartz' / 'mcmcstep' / '_cuda'

# oldest architecture supported by jax with CUDA 13 (Turing); the driver compiles
# the PTX for the architecture of the gpu at hand if the latter is newer
ARCH = 'compute_75'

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


def digest(source: str) -> str:
    """Return the first line of the PTX, that identifies what it was compiled from."""
    content = f'{ARCH} {MAX_REGISTERS} {source}'
    return f'// compiled from {sha256(content.encode()).hexdigest()}'


def load_compiler() -> CDLL:
    """Load the library with the CUDA runtime compiler."""
    spec = find_spec('nvidia')
    assert spec is not None, 'nvidia-cuda-nvrtc-cu12 not installed'
    dirs = map(Path, spec.submodule_search_locations or ())
    paths = [p for d in dirs for p in d.rglob('*nvrtc*') if is_compiler(p)]
    (path,) = paths
    return CDLL(str(path))


def is_compiler(path: Path) -> bool:
    """Tell apart the compiler from the other files of its package."""
    return bool(re.fullmatch(r'libnvrtc\.so\.\d+|nvrtc64_\d+_\d+\.dll', path.name))


def compile_to_ptx(nvrtc: CDLL, source: str, macros: dict[str, int]) -> str:
    """Compile CUDA source code to PTX."""

    def check(status: int) -> None:
        if status:
            size = c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, byref(size))
            log = create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())

    program = c_void_p()
    code = source.encode()
    check(nvrtc.nvrtcCreateProgram(byref(program), code, None, 0, None, None))
    options = ['-std=c++17', f'-arch={ARCH}']
    options += [f'-D{name}={value}' for name, value in macros.items()]
    array = (c_char_p * len(options))(*map(str.encode, options))
    check(nvrtc.nvrtcCompileProgram(program, len(options), array))
    size = c_size_t()
    check(nvrtc.nvrtcGetPTXSize(program, byref(size)))
    ptx = create_string_buffer(size.value)
    check(nvrtc.nvrtcGetPTX(program, ptx))
    nvrtc.nvrtcDestroyProgram(byref(program))
    return ptx.value.decode()


def finalize(ptx: str, source: str) -> str:
    """Cap the registers, mark the source, and drop what's useless."""
    ptx, count = re.subn(
        r'(\.entry [^{]*)\{', rf'\1.maxnreg {MAX_REGISTERS}\n{{', ptx, count=1
    )
    assert count == 1
    lines = (re.sub(r'\s*//.*', '', line).rstrip() for line in ptx.splitlines())
    # the kernels have no global variables, only unused constants
    lines = (line for line in lines if line and not line.startswith('.global'))
    return '\n'.join((digest(source), *lines, ''))


def main() -> None:
    """Write the PTX of all the variants of the kernels."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out', type=Path, default=CUDA_DIR / 'ptx', help='output directory'
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    nvrtc = load_compiler()
    for kernel, variants in VARIANTS.items():
        source = (CUDA_DIR / f'{kernel}.cu').read_text()
        for macros in variants:
            path = args.out / ptx_name(kernel, macros)
            path.write_text(finalize(compile_to_ptx(nvrtc, source, macros), source))
            print(path)


if __name__ == '__main__':
    main()
