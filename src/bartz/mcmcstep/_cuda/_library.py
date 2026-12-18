# bartz/src/bartz/mcmcstep/_cuda/_library.py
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

"""Build and load the shared library with the CUDA kernels."""

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

from jax import ffi

SOURCES = Path(__file__).parent / 'src'

TARGETS = (
    'BartzSum',
    'BartzCount',
    'BartzUpdateSum',
    'BartzSweep',
    'BartzGrow',
    'BartzStep',
    'BartzGrowW',
    'BartzGSweep',
    'BartzMs',
    'BartzZ',
    'BartzCov',
    'BartzPropose',
    'BartzTerms',
    'BartzFinish',
    'BartzWishart',
    'BartzScatter',
    'BartzSparse',
    'BartzGSweepShard',
    'BartzSweepShard',
)


def toolkit_dirs() -> tuple[Path, ...]:
    """List the roots of the CUDA toolkits installed as python packages by jax."""
    spec = find_spec('nvidia')
    if spec is None or not spec.submodule_search_locations:
        return ()
    else:
        roots = map(Path, spec.submodule_search_locations)
        subdirs = ('cu13', 'cu12', 'cuda_nvcc', 'cuda_runtime')
        return tuple(r / s for r in roots for s in subdirs if (r / s).is_dir())


def find_nvcc() -> Path:
    """Find the CUDA compiler, see `build_library`."""
    candidates = (
        os.environ.get('BARTZ_NVCC'),
        shutil.which('nvcc'),
        *(d / 'bin' / 'nvcc' for d in toolkit_dirs()),
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    msg = (
        'bartz needs the CUDA compiler nvcc to build its kernels: install the'
        ' cuda13 extra, or the CUDA toolkit, or set the environment variable'
        ' BARTZ_NVCC'
    )
    raise RuntimeError(msg)


def device_archs() -> tuple[str, ...]:
    """List the compute capabilities of the gpus, e.g., `('89',)`, if known."""
    try:
        out = subprocess.run(
            ('nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'),  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return ()
    else:
        return tuple(sorted({line.strip().replace('.', '') for line in out.split()}))


def cache_dir() -> Path:
    """Return the directory where the built libraries are kept."""
    default = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'), 'bartz')
    return Path(os.environ.get('BARTZ_CACHE_DIR', default))


def build_library(archs: tuple[str, ...] | None = None) -> Path:
    """Compile the CUDA kernels into a shared library, unless already done.

    The compiler is the first found of: the path in the environment variable
    ``BARTZ_NVCC``, ``nvcc`` on the path, the one jax's cuda extra installs. The
    host compiler is ``$CXX``, by default ``g++``. The library is kept in
    ``$BARTZ_CACHE_DIR``, by default ``~/.cache/bartz``; building it takes a
    few minutes.

    Parameters
    ----------
    archs
        The compute capabilities to compile for, e.g., ``('80', '100')``. By
        default the ones of the gpus of this machine. If empty, the library
        contains portable code that the CUDA driver compiles when loading it.

    Returns
    -------
    The path of the library.
    """
    nvcc = find_nvcc()
    if archs is None:
        archs = device_archs()
    files = sorted(SOURCES.iterdir())
    digest = sha256()
    for item in (*archs, str(nvcc), ffi.include_dir(), sys.version):
        digest.update(item.encode())
    for file in files:
        digest.update(file.read_bytes())
    lib = cache_dir() / f'libbartz_cuda-{digest.hexdigest()[:16]}.so'
    if not lib.exists():
        lib.parent.mkdir(parents=True, exist_ok=True)
        includes = [f'-I{d / "include"}' for d in toolkit_dirs()]
        gencode = [f'-gencode=arch=compute_{a},code=sm_{a}' for a in archs]
        gencode = gencode or ['-gencode=arch=compute_80,code=compute_80']
        cxx = os.environ.get('CXX', 'g++')
        with tempfile.TemporaryDirectory(dir=lib.parent) as tmp:
            kernels, handlers, out = (
                Path(tmp, name) for name in ('kernels.o', 'ffi.o', 'lib.so')
            )
            # the register cap keeps at least two 256-thread blocks per SM
            compile_flags = ('-maxrregcount=128', *gencode, *includes)
            commands = (
                (
                    nvcc,
                    '-O3',
                    '-std=c++17',
                    '-Xcompiler',
                    '-fPIC',
                    *compile_flags,
                    '-c',
                    SOURCES / 'kernels.cu',
                    '-o',
                    kernels,
                ),
                (
                    cxx,
                    '-O2',
                    '-std=c++17',
                    '-fPIC',
                    f'-I{ffi.include_dir()}',
                    *includes,
                    '-c',
                    SOURCES / 'ffi.cc',
                    '-o',
                    handlers,
                ),
                (nvcc, '-shared', kernels, handlers, '-o', out),
            )
            for command in commands:
                # the commands are made of our files and the user's compilers
                subprocess.run(command, check=True)  # noqa: S603
            out.replace(lib)  # atomic, processes may build concurrently
    return lib


@cache
def load_library() -> ctypes.CDLL:
    """Build and load the library, and register its handlers with XLA."""
    lib = ctypes.cdll.LoadLibrary(str(build_library()))
    for name in TARGETS:
        ffi.register_ffi_target(
            name, ffi.pycapsule(getattr(lib, name)), platform='CUDA'
        )
    return lib
