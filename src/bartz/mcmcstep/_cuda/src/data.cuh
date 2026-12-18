/* bartz/src/bartz/mcmcstep/_cuda/src/data.cuh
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

// The passes over the datapoints of a BART MCMC step outside the
// tree loop. `pre_kernel` accumulates the mean square of the residuals and
// samples the latent variable of binary regression; `cov_kernel` reduces the
// scaled residuals to their second moments for the error covariance update.
#pragma once
#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels.h"
#include "rng.cuh"

namespace bartz {

using DataArgs = ::BartzDataArgs;
using CovArgs = ::BartzCovArgs;

__device__ __forceinline__ float dload(const float* p, int64_t i) { return p[i]; }
__device__ __forceinline__ float dload(const __half* p, int64_t i) {
  return __half2float(p[i]);
}
__device__ __forceinline__ void dstore(float* p, int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void dstore(__half* p, int64_t i, float v) {
  p[i] = __float2half(v);
}
__device__ __forceinline__ float dload_any(const void* p, int bytes, int64_t i) {
  return bytes == 2 ? __half2float(static_cast<const __half*>(p)[i])
                    : static_cast<const float*>(p)[i];
}

// The sum over the block of one value per thread, returned to thread 0.
__device__ __forceinline__ float block_sum(float v, float* warp_sums) {
  for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.f;
  if (threadIdx.x == 0)
    for (unsigned w = 0; w < (blockDim.x + 31) / 32; ++w) total += warp_sums[w];
  return total;
}

__device__ __forceinline__ float ndtr(float x) {
  return 0.5f * erfcf(-x * 0.70710678118654752440f);
}

__device__ __forceinline__ float ndtri(float p) {
  const float s = 1.41421356237309504880f;
  return p > 0.5f ? s * erfcinvf(2.f * (1.f - p)) : -s * erfcinvf(2.f * p);
}

// bartz's truncated_normal_onesided: a standard normal restricted to
// (-inf, bound] if `upper`, else to [bound, inf).
__device__ __forceinline__ float truncated_normal(float u, bool upper, float bound) {
  const bool bound_pos = bound > 0.f;
  const float nb = ndtr(bound), nnb = ndtr(-bound);
  const float scale = upper ? nb : nnb, shift = upper ? nnb : nb;
  float tu = (upper != bound_pos) ? scale * (1.f - u) : shift + scale * u;
  tu = fminf(fmaxf(tu, FLT_MIN), 0.99999994f);
  const float tn = ndtri(tu);
  const float sample = bound_pos ? -tn : tn;
  return upper ? fminf(sample, bound) : fmaxf(sample, bound);
}

template <class RT>
__global__ void pre_kernel(DataArgs a) {
  __shared__ float warp_sums[32];
  const int64_t n = a.n;
  const int K = a.k;
  const int row = blockIdx.x / a.blocks_per_row;
  const int64_t begin = int64_t(blockIdx.x % a.blocks_per_row) * a.items_per_block;
  const int64_t end = begin + a.items_per_block < n ? begin + a.items_per_block : n;
  const float* par = a.par + int64_t(row) * 3 * K;
  const Key key = a.do_z ? Key{a.key[2 * row], a.key[2 * row + 1]} : Key{0u, 0u};
  for (int c = 0; c < K; ++c) {
    const RT* rin = static_cast<const RT*>(a.resid_in) + (int64_t(row) * K + c) * n;
    RT* rout = static_cast<RT*>(a.resid) + (int64_t(row) * K + c) * n;
    const float thr = par[c], ru = par[K + c], iu = par[2 * K + c];
    int b = -1;
    if (a.do_z)
      for (int j = 0; j < a.kb; ++j)
        if (a.bidx[j] == c) b = j;
    const void* inv = nullptr;
    if (a.inv_bytes)
      inv = static_cast<const char*>(a.inv) +
            (int64_t(row / (a.rows / a.inv_rows)) * a.inv_comps +
             (a.inv_comps > 1 ? c : 0)) * n * a.inv_bytes;
    const float* err = a.err ? a.err + (int64_t(row / (a.rows / a.err_rows)) * a.err_comps +
                                        (a.err_comps > 1 ? c : 0)) * n
                             : nullptr;
    const float* y = a.do_z ? a.y + (int64_t(row / (a.rows / a.y_rows)) * K + c) * n : nullptr;
    const float* zin = b >= 0 ? a.z_in + (int64_t(row) * a.kb + b) * n : nullptr;
    float* zout = b >= 0 ? a.z + (int64_t(row) * a.kb + b) * n : nullptr;
    const bool copy = a.do_z && b < 0 && static_cast<const void*>(rin) != rout;
    float acc = 0.f;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
      const float r = dload(rin, i);
      const float iv = inv ? dload_any(inv, a.inv_bytes, i) : 1.f;
      if (fabsf(r) >= thr && iv != 0.f) acc += r * r;
      if (b >= 0) {
        const float tpo = zin[i] - r * ru;
        const float u = bits_to_uniform(random_bits(key, uint64_t(b) * n + i));
        const bool upper = !(y[i] != 0.f);
        float e;
        if (err)
          e = err[i] * truncated_normal(u, upper, -tpo * iv * iu);
        else
          e = truncated_normal(u, upper, -tpo);
        zout[i] = tpo + e;
        dstore(rout, i, e / ru);
      } else if (copy) {
        dstore(rout, i, r);
      }
    }
    const float total = block_sum(acc, warp_sums);
    if (threadIdx.x == 0) atomicAdd(a.ms + int64_t(row) * K + c, total);
  }
}

constexpr int kCovMaxK = 8;

// One scaled residual, with the product rounded like in JAX.
template <class RT>
__device__ __forceinline__ float cov_value(const CovArgs& a, const RT* r,
                                           const void* inv, int64_t i) {
  float v = dload(r, i);
  if (inv) {
    v *= dload_any(inv, a.inv_bytes, i);
    if (sizeof(RT) == 2 && a.inv_bytes == 2) v = __half2float(__float2half(v));
  }
  return v;
}

template <class RT>
__global__ void cov_kernel(CovArgs a) {
  __shared__ float warp_sums[32];
  const int64_t n = a.n;
  const int K = a.k;
  const int row = blockIdx.x / a.blocks_per_row;
  const int64_t begin = int64_t(blockIdx.x % a.blocks_per_row) * a.items_per_block;
  const int64_t end = begin + a.items_per_block < n ? begin + a.items_per_block : n;
  const RT* r0 = static_cast<const RT*>(a.resid) + int64_t(row) * K * n;
  auto inv_of = [&](int c) -> const void* {
    if (!a.inv_bytes) return nullptr;
    return static_cast<const char*>(a.inv) +
           (int64_t(row / (a.rows / a.inv_rows)) * a.inv_comps +
            (a.inv_comps > 1 ? c : 0)) * n * a.inv_bytes;
  };
  if (!a.full) {
    for (int c = 0; c < K; ++c) {
      const RT* r = r0 + int64_t(c) * n;
      const void* inv = inv_of(c);
      float acc = 0.f;
      for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float v = cov_value(a, r, inv, i);
        acc += v * v;
      }
      const float total = block_sum(acc, warp_sums);
      if (threadIdx.x == 0) atomicAdd(a.out + int64_t(row) * K + c, total);
    }
  } else if (K <= kCovMaxK) {
    float acc[kCovMaxK * (kCovMaxK + 1) / 2];
    const void* inv[kCovMaxK];
    for (int c = 0; c < K; ++c) inv[c] = inv_of(c);
    for (int p = 0; p < K * (K + 1) / 2; ++p) acc[p] = 0.f;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
      float v[kCovMaxK];
      for (int c = 0; c < K; ++c) v[c] = cov_value(a, r0 + int64_t(c) * n, inv[c], i);
      for (int c = 0, p = 0; c < K; ++c)
        for (int d = c; d < K; ++d, ++p) acc[p] += v[c] * v[d];
    }
    for (int c = 0, p = 0; c < K; ++c)
      for (int d = c; d < K; ++d, ++p) {
        const float total = block_sum(acc[p], warp_sums);
        if (threadIdx.x == 0) {
          float* out = a.out + int64_t(row) * K * K;
          atomicAdd(out + c * K + d, total);
          if (c != d) atomicAdd(out + d * K + c, total);
        }
      }
  } else {
    for (int c = 0; c < K; ++c)
      for (int d = c; d < K; ++d) {
        const RT *rc = r0 + int64_t(c) * n, *rd = r0 + int64_t(d) * n;
        const void *ic = inv_of(c), *id = inv_of(d);
        float acc = 0.f;
        for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x)
          acc += cov_value(a, rc, ic, i) * cov_value(a, rd, id, i);
        const float total = block_sum(acc, warp_sums);
        if (threadIdx.x == 0) {
          float* out = a.out + int64_t(row) * K * K;
          atomicAdd(out + c * K + d, total);
          if (c != d) atomicAdd(out + d * K + c, total);
        }
      }
  }
}

}  // namespace bartz
