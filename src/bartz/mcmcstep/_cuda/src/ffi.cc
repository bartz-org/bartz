/* bartz/src/bartz/mcmcstep/_cuda/src/ffi.cc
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

// XLA FFI handlers exposing the bartz CUDA kernels to JAX.
#include <cstdint>
#include <string>

#include "kernels.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Stream = void*;

namespace {

int IndexBytes(ffi::DataType t) {
  switch (t) {
    case ffi::U8: return 1;
    case ffi::U16: return 2;
    case ffi::U32: return 4;
    default: return 0;
  }
}

ffi::Error Check(int status, int idx_bytes) {
  if (!idx_bytes)
    return ffi::Error::InvalidArgument("bartz: indices must be u8/u16/u32");
  if (status)
    return ffi::Error::Internal("bartz: CUDA error " + std::to_string(status));
  return ffi::Error::Success();
}

int FloatBytes(ffi::DataType t) {
  switch (t) {
    case ffi::F16: return 2;
    case ffi::F32: return 4;
    default: return 0;
  }
}

template <class Dims>
int64_t LeadingRows(const Dims& dims, size_t trailing) {
  int64_t rows = 1;
  for (size_t i = 0; i + trailing < dims.size(); ++i) rows *= dims[i];
  return rows;
}

// idx is [..., trees, n] and x [..., p, n], with the leading axes of x of
// length 1 if it is common to all rows.
ffi::Error GrowImpl(Stream stream, ffi::AnyBuffer idx,
                    ffi::AnyBuffer x, ffi::Buffer<ffi::S32> terms,
                    ffi::Result<ffi::AnyBuffer> idx_out,
                    ffi::ResultBuffer<ffi::U32> count) {
  const auto id = idx.dimensions();
  const auto xd = x.dimensions();
  const int ib = IndexBytes(idx.element_type());
  const int xb = IndexBytes(x.element_type());
  if (!ib || !xb || id.size() < 2 || xd.size() < 2) return Check(0, 0);
  BartzGrowArgs a = {};
  a.n = id[id.size() - 1];
  a.trees = int(id[id.size() - 2]);
  a.rows = int(LeadingRows(id, 2));
  a.x_rows = int(LeadingRows(xd, 2));
  a.p = int(xd[xd.size() - 2]);
  a.idx = idx_out->untyped_data();
  a.x = x.untyped_data();
  a.terms = terms.typed_data();
  a.count = count->typed_data();
  const size_t bytes = size_t(a.rows) * a.trees * a.n * ib;
  if (int e = bartz_copy(stream, a.idx, idx.untyped_data(), bytes))
    return Check(e, ib);
  return Check(bartz_grow(stream, &a, ib, xb), ib);
}

// Like GrowImpl, with weights w [..., wcomps, n] summed over the children of
// the grow moves into psum [..., trees, 2, wcomps].
ffi::Error GrowWImpl(Stream stream, ffi::AnyBuffer idx,
                     ffi::AnyBuffer x, ffi::Buffer<ffi::S32> terms,
                     ffi::AnyBuffer w, ffi::Result<ffi::AnyBuffer> idx_out,
                     ffi::ResultBuffer<ffi::U32> count,
                     ffi::ResultBuffer<ffi::F32> psum) {
  const auto id = idx.dimensions();
  const auto xd = x.dimensions();
  const auto wd = w.dimensions();
  const int ib = IndexBytes(idx.element_type());
  const int xb = IndexBytes(x.element_type());
  const int wb = FloatBytes(w.element_type());
  if (!ib || !xb || !wb || id.size() < 2 || xd.size() < 2 || wd.size() < 2)
    return Check(0, 0);
  BartzGrowArgs a = {};
  a.n = id[id.size() - 1];
  a.trees = int(id[id.size() - 2]);
  a.rows = int(LeadingRows(id, 2));
  a.x_rows = int(LeadingRows(xd, 2));
  a.p = int(xd[xd.size() - 2]);
  a.idx = idx_out->untyped_data();
  a.x = x.untyped_data();
  a.terms = terms.typed_data();
  a.count = count->typed_data();
  a.w = w.untyped_data();
  a.wcomps = int(wd[wd.size() - 2]);
  a.w_rows = int(LeadingRows(wd, 2));
  a.w_f16 = wb == 2;
  a.psum = psum->typed_data();
  const size_t bytes = size_t(a.rows) * a.trees * a.n * ib;
  if (int e = bartz_copy(stream, a.idx, idx.untyped_data(), bytes))
    return Check(e, ib);
  return Check(bartz_grow(stream, &a, ib, xb), ib);
}

// The general sweep: resid is [..., n] or (mv) [..., k, n], idx [..., trees,
// n], w [..., n] or [..., k, k, n] with leading axes of length 1 if common to
// all rows.
ffi::Error GSweepImpl(Stream stream, int32_t k,
                      int32_t mv, int32_t wmode, int32_t het, int32_t leaf_f16,
                      ffi::AnyBuffer resid, ffi::AnyBuffer idx, ffi::AnyBuffer w,
                      ffi::Buffer<ffi::U32> tree_index,
                      ffi::Buffer<ffi::S32> used,
                      ffi::Buffer<ffi::F32> tree_terms,
                      ffi::Buffer<ffi::F32> leaf_terms,
                      ffi::Buffer<ffi::F32> units,
                      ffi::Result<ffi::AnyBuffer> resid_out,
                      ffi::ResultBuffer<ffi::F32> leaf_out,
                      ffi::ResultBuffer<ffi::F32> flags_out,
                      ffi::ResultBuffer<ffi::F32> sums,
                      ffi::ResultBuffer<ffi::S32> arrive) {
  const auto rd = resid.dimensions();
  const auto ld = leaf_terms.dimensions();
  const auto wd = w.dimensions();
  const int ib = IndexBytes(idx.element_type());
  const int rb = FloatBytes(resid.element_type());
  const int wb = FloatBytes(w.element_type());
  const size_t rtrail = mv ? 2 : 1, wtrail = wmode == 2 ? 3 : 1;
  if (!ib || !rb || !wb || ld.size() < 3 || rd.size() < rtrail ||
      wd.size() < wtrail || resid_out->element_type() != resid.element_type())
    return Check(0, 0);
  BartzGSweepArgs a = {};
  a.n = rd[rd.size() - 1];
  a.rows = int(LeadingRows(ld, 3));
  a.trees = int(ld[ld.size() - 3]);
  a.leaves = int(ld[ld.size() - 2]);
  a.k = k;
  a.wmode = wmode;
  a.w_rows = int(LeadingRows(wd, wtrail));
  a.het = het;
  a.leaf_f16 = leaf_f16;
  a.resid_in = resid.untyped_data();
  a.resid = resid_out->untyped_data();
  a.idx = idx.untyped_data();
  a.w = w.untyped_data();
  a.tree_index = tree_index.typed_data();
  a.used = used.typed_data();
  a.tree_terms = tree_terms.typed_data();
  a.leaf_terms = leaf_terms.typed_data();
  a.units = units.typed_data();
  a.leaf_out = leaf_out->typed_data();
  a.flags_out = flags_out->typed_data();
  a.sums = sums->typed_data();
  a.arrive = arrive->typed_data();
  if (LeadingRows(rd, rtrail) != a.rows) return Check(-3, ib);
  return Check(bartz_gsweep(stream, &a, ib, rb, wb), ib);
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzGrowW, GrowWImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzGSweep, GSweepImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Attr<int32_t>("mv")
        .Attr<int32_t>("wmode")
        .Attr<int32_t>("het")
        .Attr<int32_t>("leaf_f16")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzGrow, GrowImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::U32>>());
