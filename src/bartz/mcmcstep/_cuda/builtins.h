/* bartz/src/bartz/mcmcstep/_cuda/builtins.h
 *
 * Copyright (c) 2026, The Bartz Contributors
 *
 * This file is part of bartz.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// The parts of the CUDA language used by the kernels that clang leaves to the
// headers of the CUDA toolkit, to not require it.
//
// Clang fully unrolls only some of the short loops of the kernels, and arrays
// indexed in the others end up in slow memory; `#pragma unroll` marks the loops
// that need it.

#pragma once

#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))

// A native vector, because clang splits the loads and stores of structs.
typedef float float4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) {
  return {x, y, z, w};
}

#define SPECIAL_REGISTER(name, reg)                               \
  extern const __device__ __attribute__((weak)) struct name##_t { \
    __declspec(property(get = get)) unsigned x;                   \
    static __device__ __forceinline__ unsigned get() {            \
      return __nvvm_read_ptx_sreg_##reg##_x();                    \
    }                                                             \
  } name
SPECIAL_REGISTER(threadIdx, tid);
SPECIAL_REGISTER(blockIdx, ctaid);
SPECIAL_REGISTER(blockDim, ntid);
#undef SPECIAL_REGISTER

template <class A, class B>
__device__ __forceinline__ auto min(A a, B b) -> decltype(a + b) {
  return a < b ? a : b;
}

template <class A, class B>
__device__ __forceinline__ auto max(A a, B b) -> decltype(a + b) {
  return a > b ? a : b;
}

__device__ __forceinline__ float rintf(float x) { return __builtin_rintf(x); }

__device__ __forceinline__ void __threadfence() { __nvvm_membar_gl(); }

template <class T>
__device__ __forceinline__ T atomicAdd(T* p, T v) {
  return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ int __shfl_xor_sync(unsigned mask, int v, int offset) {
  return __nvvm_shfl_sync_bfly_i32(mask, v, offset, 31);
}

__device__ __forceinline__ unsigned __shfl_xor_sync(
    unsigned mask, unsigned v, int offset) {
  return __nvvm_shfl_sync_bfly_i32(mask, v, offset, 31);
}

__device__ __forceinline__ float __shfl_xor_sync(unsigned mask, float v, int offset) {
  return __nvvm_shfl_sync_bfly_f32(mask, v, offset, 31);
}
