/* bartz/src/bartz/mcmcstep/_cuda/src/rng.cuh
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

// Jax's threefry2x32 random generator ("partitionable" flavor) on
// the device, bit for bit.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace bartz {

struct Key {
  uint32_t a, b;
};

// The threefry2x32 block cipher applied to the counter (hi, lo).
__device__ __forceinline__ Key threefry(Key k, uint32_t hi, uint32_t lo) {
  const uint32_t ks[3] = {k.a, k.b, k.a ^ k.b ^ 0x1BD11BDAu};
  uint32_t x0 = hi + ks[0], x1 = lo + ks[1];
#define HB_ROUND(r) x0 += x1, x1 = (x1 << r) | (x1 >> (32 - r)), x1 ^= x0
#define HB_ROUNDS_A HB_ROUND(13), HB_ROUND(15), HB_ROUND(26), HB_ROUND(6)
#define HB_ROUNDS_B HB_ROUND(17), HB_ROUND(29), HB_ROUND(16), HB_ROUND(24)
  HB_ROUNDS_A; x0 += ks[1], x1 += ks[2] + 1u;
  HB_ROUNDS_B; x0 += ks[2], x1 += ks[0] + 2u;
  HB_ROUNDS_A; x0 += ks[0], x1 += ks[1] + 3u;
  HB_ROUNDS_B; x0 += ks[1], x1 += ks[2] + 4u;
  HB_ROUNDS_A; x0 += ks[2], x1 += ks[0] + 5u;
#undef HB_ROUNDS_B
#undef HB_ROUNDS_A
#undef HB_ROUND
  return {x0, x1};
}

// jax.random.split(key, num)[i].
__device__ __forceinline__ Key split_key(Key k, uint64_t i) {
  return threefry(k, uint32_t(i >> 32), uint32_t(i));
}

// jax.random.bits(key, shape, uint32) at flat position i.
__device__ __forceinline__ uint32_t random_bits(Key k, uint64_t i) {
  const Key x = threefry(k, uint32_t(i >> 32), uint32_t(i));
  return x.a ^ x.b;
}

// jax.random.uniform in [0, 1) from 32 random bits.
__device__ __forceinline__ float bits_to_uniform(uint32_t bits) {
  return __uint_as_float((bits >> 9) | 0x3f800000u) - 1.f;
}

// jax.random.randint(key, (), lo, hi) with int32.
__device__ __forceinline__ int random_int(Key k, int lo, int hi) {
  const uint32_t high = random_bits(split_key(k, 0), 0);
  const uint32_t low = random_bits(split_key(k, 1), 0);
  uint32_t span = uint32_t(hi - lo);
  if (hi <= lo) span = 1u;
  uint32_t mult = 65536u % span;
  mult = (mult * mult) % span;
  const uint32_t off = ((high % span) * mult + low % span) % span;
  return lo + int(off);
}

}  // namespace bartz
