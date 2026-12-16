# bartz/config/check_p2p.py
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
Check that copies between GPUs deliver the data, see `config/modal_tests.py`.

On some multi-GPU cloud machines CUDA reports that the GPUs can access each
other's memory, but direct copies between them leave the destination as it
was. jax enables this peer access, so arrays moved between GPUs silently come
out as zeros or stale data. This copies random bytes from each GPU to each
other one, with peer access off (the driver goes through the host) and on, and
compares. On some machines the corruption comes and goes from one process to
the next, so passing doesn't prove a machine sound; failing proves it broken.
It uses only the driver's `libcuda.so.1`, so it runs on any machine with GPUs
and Python.

Exits with status 0 if all copies are correct, 2 if some are corrupted.
"""

import ctypes
import itertools
import os
import sys

CORRUPTED = 2
SIZES = (1 << 10, 4 << 20)  # bytes; some machines corrupt only large copies
REPS = 2

cuda = ctypes.CDLL('libcuda.so.1')
pointer = ctypes.c_uint64  # CUdeviceptr
cuda.cuMemAlloc_v2.argtypes = (ctypes.POINTER(pointer), ctypes.c_size_t)
cuda.cuMemcpyHtoD_v2.argtypes = (pointer, ctypes.c_char_p, ctypes.c_size_t)
cuda.cuMemcpyDtoH_v2.argtypes = (ctypes.c_char_p, pointer, ctypes.c_size_t)
cuda.cuMemcpyPeer.argtypes = (
    pointer,
    ctypes.c_void_p,
    pointer,
    ctypes.c_void_p,
    ctypes.c_size_t,
)
cuda.cuCtxSetCurrent.argtypes = (ctypes.c_void_p,)
cuda.cuCtxEnablePeerAccess.argtypes = (ctypes.c_void_p, ctypes.c_uint)


def check(status: int, call: str) -> None:
    """Raise if a CUDA driver call returned an error."""
    if status:
        name = ctypes.c_char_p()
        cuda.cuGetErrorName(status, ctypes.byref(name))
        msg = f'{call} failed with {(name.value or b"?").decode()}'
        raise RuntimeError(msg)


def copy_ok(
    contexts: tuple[ctypes.c_void_p, ...],
    buffers: tuple[pointer, ...],
    src: int,
    dst: int,
    size: int,
) -> bool:
    """Copy random bytes from GPU `src` to GPU `dst` and check they arrived."""
    data = os.urandom(size)
    check(cuda.cuCtxSetCurrent(contexts[src]), 'cuCtxSetCurrent')
    check(cuda.cuMemcpyHtoD_v2(buffers[src], data, size), 'cuMemcpyHtoD')
    check(cuda.cuCtxSetCurrent(contexts[dst]), 'cuCtxSetCurrent')
    check(
        cuda.cuMemcpyPeer(
            buffers[dst], contexts[dst], buffers[src], contexts[src], size
        ),
        'cuMemcpyPeer',
    )
    for context in (contexts[src], contexts[dst]):
        check(cuda.cuCtxSetCurrent(context), 'cuCtxSetCurrent')
        check(cuda.cuCtxSynchronize(), 'cuCtxSynchronize')
    out = ctypes.create_string_buffer(size)
    check(cuda.cuMemcpyDtoH_v2(out, buffers[dst], size), 'cuMemcpyDtoH')
    return out.raw == data


def main() -> int:
    check(cuda.cuInit(0), 'cuInit')
    count = ctypes.c_int()
    check(cuda.cuDeviceGetCount(ctypes.byref(count)), 'cuDeviceGetCount')
    gpus = range(count.value)
    devices = tuple(ctypes.c_int() for _ in gpus)
    contexts = tuple(ctypes.c_void_p() for _ in gpus)
    buffers = tuple(pointer() for _ in gpus)
    for gpu in gpus:
        check(cuda.cuDeviceGet(ctypes.byref(devices[gpu]), gpu), 'cuDeviceGet')
        context = ctypes.byref(contexts[gpu])
        check(cuda.cuDevicePrimaryCtxRetain(context, devices[gpu]), 'retain')
        check(cuda.cuCtxSetCurrent(contexts[gpu]), 'cuCtxSetCurrent')
        check(cuda.cuMemAlloc_v2(ctypes.byref(buffers[gpu]), max(SIZES)), 'alloc')

    pairs = tuple(itertools.permutations(gpus, 2))
    can_access = {}
    for src, dst in pairs:
        flag = ctypes.c_int()
        access = cuda.cuDeviceCanAccessPeer(
            ctypes.byref(flag), devices[dst], devices[src]
        )
        check(access, 'cuDeviceCanAccessPeer')
        can_access[src, dst] = bool(flag.value)

    corrupted = False
    for peer_access in (False, True):
        if peer_access:
            for src, dst in pairs:
                if can_access[src, dst]:
                    check(cuda.cuCtxSetCurrent(contexts[dst]), 'cuCtxSetCurrent')
                    check(cuda.cuCtxEnablePeerAccess(contexts[src], 0), 'enable peer')
        for src, dst in pairs:
            label = f'GPU {src} -> {dst}, peer access {"on " if peer_access else "off"}'
            if peer_access and not can_access[src, dst]:
                print(f'{label}: unsupported, skipped')
                continue
            failed = sum(
                not copy_ok(contexts, buffers, src, dst, size)
                for size in SIZES
                for _ in range(REPS)
            )
            print(f'{label}: {failed}/{len(SIZES) * REPS} copies corrupted')
            corrupted |= bool(failed)

    print('copies between GPUs CORRUPTED' if corrupted else 'copies between GPUs ok')
    return CORRUPTED if corrupted else 0


if __name__ == '__main__':
    sys.exit(main())
