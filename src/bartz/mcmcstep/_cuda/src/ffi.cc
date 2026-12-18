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

template <class Dims>
void SplitDims(const Dims& dims, int64_t* rows, int64_t* n) {
  *rows = 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) *rows *= dims[i];
  *n = dims.size() ? dims.back() : 1;
}

ffi::Error Check(int status, int idx_bytes) {
  if (!idx_bytes)
    return ffi::Error::InvalidArgument("bartz: indices must be u8/u16/u32");
  if (status)
    return ffi::Error::Internal("bartz: CUDA error " + std::to_string(status));
  return ffi::Error::Success();
}

ffi::Error SumImpl(Stream stream, int32_t mode, int32_t ipt,
                   ffi::Buffer<ffi::F32> vals, ffi::AnyBuffer idx,
                   ffi::ResultBuffer<ffi::F32> out) {
  int64_t rows, n;
  SplitDims(vals.dimensions(), &rows, &n);
  const int nbins = int(out->dimensions().back());
  const int ib = IndexBytes(idx.element_type());
  if (!ib) return Check(0, ib);
  return Check(bartz_sum(stream, vals.typed_data(), idx.untyped_data(), ib,
                             out->typed_data(), rows, n, nbins, mode, ipt), ib);
}

ffi::Error CountImpl(Stream stream, int32_t mode, int32_t ipt,
                     ffi::AnyBuffer idx, ffi::ResultBuffer<ffi::U32> out) {
  int64_t rows, n;
  SplitDims(idx.dimensions(), &rows, &n);
  const int nbins = int(out->dimensions().back());
  const int ib = IndexBytes(idx.element_type());
  if (!ib) return Check(0, ib);
  return Check(bartz_count(stream, idx.untyped_data(), ib,
                               out->typed_data(), rows, n, nbins, mode, ipt), ib);
}

// idx is [..., trees, n]; t_cur and t_prev are [...] and select the slabs.
ffi::Error UpdateSumImpl(Stream stream, int32_t mode, int32_t ipt,
                         ffi::Buffer<ffi::F32> resid, ffi::AnyBuffer idx,
                         ffi::AnyBuffer t_cur, ffi::AnyBuffer t_prev,
                         ffi::Buffer<ffi::F32> delta_prev,
                         ffi::ResultBuffer<ffi::F32> resid_out,
                         ffi::ResultBuffer<ffi::F32> out) {
  int64_t rows, n;
  SplitDims(resid.dimensions(), &rows, &n);
  const int nbins = int(out->dimensions().back());
  const int ib = IndexBytes(idx.element_type());
  const int tb = IndexBytes(t_cur.element_type());
  const auto idims = idx.dimensions();
  if (!ib || !tb || t_prev.element_type() != t_cur.element_type() ||
      idims.size() < 2)
    return Check(0, 0);
  const int64_t trees = idims[idims.size() - 2];
  return Check(bartz_update_sum(stream, resid.typed_data(),
                                    idx.untyped_data(), idx.untyped_data(),
                                    delta_prev.typed_data(), ib,
                                    resid_out->typed_data(), out->typed_data(),
                                    rows, n, nbins, mode, ipt, trees,
                                    t_cur.untyped_data(), t_prev.untyped_data(),
                                    tb), ib);
}

ffi::Error SweepImpl(Stream stream, int32_t mode, int32_t ipt,
                     int32_t threads, int32_t leaf_f16,
                     ffi::Buffer<ffi::F32> resid, ffi::AnyBuffer idx,
                     ffi::Buffer<ffi::U32> tree_index,
                     ffi::Buffer<ffi::F32> tree_terms,
                     ffi::Buffer<ffi::F32> leaf_terms,
                     ffi::Buffer<ffi::F32> units,
                     ffi::ResultBuffer<ffi::F32> resid_out,
                     ffi::ResultBuffer<ffi::F32> leaf_out,
                     ffi::ResultBuffer<ffi::F32> flags_out,
                     ffi::ResultBuffer<ffi::F32> sums,
                     ffi::ResultBuffer<ffi::S32> arrive) {
  int64_t rows, n;
  SplitDims(resid.dimensions(), &rows, &n);
  const auto ld = leaf_terms.dimensions();
  const int ib = IndexBytes(idx.element_type());
  if (!ib || ld.size() < 3) return Check(0, 0);
  BartzSweepArgs a = {};
  a.n = n;
  a.rows = int(rows);
  a.trees = int(ld[ld.size() - 3]);
  a.leaves = int(ld[ld.size() - 2]);
  a.leaf_f16 = leaf_f16;
  a.resid_in = resid.typed_data();
  a.resid = resid_out->typed_data();
  a.idx = const_cast<void*>(idx.untyped_data());
  a.tree_index = tree_index.typed_data();
  a.tree_terms = tree_terms.typed_data();
  a.leaf_terms = leaf_terms.typed_data();
  a.units = units.typed_data();
  a.leaf_out = leaf_out->typed_data();
  a.flags_out = flags_out->typed_data();
  a.sums = sums->typed_data();
  a.arrive = arrive->typed_data();
  return Check(bartz_sweep(stream, &a, ib, 1, mode, ipt, threads), ib);
}

// SweepImpl on one of the `ndev` devices the data is sharded across, see
// GSweepShardImpl.
ffi::Error SweepShardImpl(Stream stream, int32_t mode, int32_t ipt,
                          int32_t threads, int32_t leaf_f16, int32_t ndev,
                          ffi::Buffer<ffi::F32> resid, ffi::AnyBuffer idx,
                          ffi::Buffer<ffi::U32> tree_index,
                          ffi::Buffer<ffi::F32> tree_terms,
                          ffi::Buffer<ffi::F32> leaf_terms,
                          ffi::Buffer<ffi::F32> units,
                          ffi::Buffer<ffi::S32> dev, ffi::Buffer<ffi::U32> key,
                          ffi::ResultBuffer<ffi::F32> resid_out,
                          ffi::ResultBuffer<ffi::F32> leaf_out,
                          ffi::ResultBuffer<ffi::F32> flags_out,
                          ffi::ResultBuffer<ffi::F32> sums,
                          ffi::ResultBuffer<ffi::S32> arrive) {
  int64_t rows, n;
  SplitDims(resid.dimensions(), &rows, &n);
  const auto ld = leaf_terms.dimensions();
  const int ib = IndexBytes(idx.element_type());
  if (!ib || ld.size() < 3 || key.element_count() < 2 || dev.element_count() < 1)
    return Check(0, 0);
  BartzSweepArgs a = {};
  a.n = n;
  a.rows = int(rows);
  a.trees = int(ld[ld.size() - 3]);
  a.leaves = int(ld[ld.size() - 2]);
  a.leaf_f16 = leaf_f16;
  a.resid_in = resid.typed_data();
  a.resid = resid_out->typed_data();
  a.idx = const_cast<void*>(idx.untyped_data());
  a.tree_index = tree_index.typed_data();
  a.tree_terms = tree_terms.typed_data();
  a.leaf_terms = leaf_terms.typed_data();
  a.units = units.typed_data();
  a.leaf_out = leaf_out->typed_data();
  a.flags_out = flags_out->typed_data();
  a.sums = sums->typed_data();
  a.arrive = arrive->typed_data();
  return Check(bartz_sweep_shard(stream, &a, ib, mode, ipt, threads, ndev,
                                     dev.typed_data(), key.typed_data()),
               ib);
}

// idx is [..., trees, n] and x [..., p, n], with the leading axes of x of
// length 1 if it is common to all rows.
ffi::Error GrowImpl(Stream stream, int32_t ipt, ffi::AnyBuffer idx,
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
  a.rows = 1;
  for (size_t i = 0; i + 2 < id.size(); ++i) a.rows *= int(id[i]);
  a.x_rows = 1;
  for (size_t i = 0; i + 2 < xd.size(); ++i) a.x_rows *= int(xd[i]);
  a.p = int(xd[xd.size() - 2]);
  a.idx = idx_out->untyped_data();
  a.x = x.untyped_data();
  a.terms = terms.typed_data();
  a.count = count->typed_data();
  const size_t bytes = size_t(a.rows) * a.trees * a.n * ib;
  if (int e = bartz_copy(stream, a.idx, idx.untyped_data(), bytes))
    return Check(e, ib);
  return Check(bartz_grow(stream, &a, ib, xb, ipt), ib);
}

// The fused step: idx [..., trees, n] is updated in place, x is [..., p, n]
// with leading axes of length 1 if common to all rows.
ffi::Error StepImpl(Stream stream, int32_t mode, int32_t ipt, int32_t threads,
                    int32_t leaf_f16, ffi::Buffer<ffi::F32> resid,
                    ffi::AnyBuffer idx, ffi::AnyBuffer x,
                    ffi::Buffer<ffi::U32> tree_index,
                    ffi::Buffer<ffi::F32> tree_terms,
                    ffi::Buffer<ffi::F32> leaf_terms,
                    ffi::Buffer<ffi::S32> move_terms,
                    ffi::Buffer<ffi::F32> units,
                    ffi::ResultBuffer<ffi::F32> resid_out,
                    ffi::Result<ffi::AnyBuffer> idx_out,
                    ffi::ResultBuffer<ffi::F32> leaf_out,
                    ffi::ResultBuffer<ffi::F32> flags_out,
                    ffi::ResultBuffer<ffi::U32> counts_out,
                    ffi::ResultBuffer<ffi::F32> sums,
                    ffi::ResultBuffer<ffi::S32> arrive,
                    ffi::ResultBuffer<ffi::U32> gcount) {
  int64_t rows, n;
  SplitDims(resid.dimensions(), &rows, &n);
  const auto ld = leaf_terms.dimensions();
  const auto xd = x.dimensions();
  const int ib = IndexBytes(idx.element_type());
  const int xb = IndexBytes(x.element_type());
  if (!ib || !xb || ld.size() < 3 || xd.size() < 2) return Check(0, 0);
  BartzSweepArgs a = {};
  a.n = n;
  a.rows = int(rows);
  a.trees = int(ld[ld.size() - 3]);
  a.leaves = int(ld[ld.size() - 2]);
  a.leaf_f16 = leaf_f16;
  a.fused = 1;
  a.x_rows = 1;
  for (size_t i = 0; i + 2 < xd.size(); ++i) a.x_rows *= int(xd[i]);
  a.p = int(xd[xd.size() - 2]);
  a.resid_in = resid.typed_data();
  a.resid = resid_out->typed_data();
  a.idx = idx_out->untyped_data();
  a.x = x.untyped_data();
  a.tree_index = tree_index.typed_data();
  a.tree_terms = tree_terms.typed_data();
  a.leaf_terms = leaf_terms.typed_data();
  a.move_terms = move_terms.typed_data();
  a.units = units.typed_data();
  a.leaf_out = leaf_out->typed_data();
  a.flags_out = flags_out->typed_data();
  a.counts_out = counts_out->typed_data();
  a.sums = sums->typed_data();
  a.arrive = arrive->typed_data();
  a.gcount = gcount->typed_data();
  const size_t bytes = size_t(rows) * a.trees * n * ib;
  if (int e = bartz_copy(stream, a.idx, idx.untyped_data(), bytes))
    return Check(e, ib);
  return Check(bartz_sweep(stream, &a, ib, xb, mode, ipt, threads), ib);
}

int FloatBytes(ffi::DataType t) {
  switch (t) {
    case ffi::F16: return 2;
    case ffi::F32: return 4;
    default: return 0;
  }
}

size_t Elements(ffi::Span<const int64_t> dims) {
  size_t n = 1;
  for (auto d : dims) n *= size_t(d);
  return n;
}

template <class Dims>
int64_t LeadingRows(const Dims& dims, size_t trailing) {
  int64_t rows = 1;
  for (size_t i = 0; i + trailing < dims.size(); ++i) rows *= dims[i];
  return rows;
}

// Like GrowImpl, with weights w [..., wcomps, n] summed over the children of
// the grow moves into psum [..., trees, 2, wcomps].
ffi::Error GrowWImpl(Stream stream, int32_t ipt, ffi::AnyBuffer idx,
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
  return Check(bartz_grow(stream, &a, ib, xb, ipt), ib);
}

// The general sweep: resid is [..., n] or (mv) [..., k, n], idx [..., trees,
// n], w [..., n] or [..., k, k, n] with leading axes of length 1 if common to
// all rows.
ffi::Error GSweepImpl(Stream stream, int32_t ipt, int32_t threads, int32_t k,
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
  return Check(bartz_gsweep(stream, &a, ib, rb, wb, ipt, threads), ib);
}

// GSweepImpl on one of the `ndev` devices the data is sharded across; dev is
// the index of the device, key any words equal across the devices and
// specific to the call.
ffi::Error GSweepShardImpl(Stream stream, int32_t ipt, int32_t threads,
                           int32_t k, int32_t mv, int32_t wmode, int32_t het,
                           int32_t leaf_f16, int32_t ndev, ffi::AnyBuffer resid,
                           ffi::AnyBuffer idx, ffi::AnyBuffer w,
                           ffi::Buffer<ffi::U32> tree_index,
                           ffi::Buffer<ffi::S32> used,
                           ffi::Buffer<ffi::F32> tree_terms,
                           ffi::Buffer<ffi::F32> leaf_terms,
                           ffi::Buffer<ffi::F32> units,
                           ffi::Buffer<ffi::S32> dev, ffi::Buffer<ffi::U32> key,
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
      wd.size() < wtrail || resid_out->element_type() != resid.element_type() ||
      key.element_count() < 2 || dev.element_count() < 1)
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
  return Check(bartz_gsweep_shard(stream, &a, ib, rb, wb, ipt, threads, ndev,
                                      dev.typed_data(), key.typed_data()),
               ib);
}

// resid [..., k, n] (or [..., n] if not mv), par [..., 3 k]; inv [.., comps, n].
ffi::Error MsImpl(Stream stream, int32_t k, int32_t inv_comps,
                  ffi::AnyBuffer resid, ffi::AnyBuffer inv,
                  ffi::Buffer<ffi::F32> par, ffi::ResultBuffer<ffi::F32> ms) {
  const auto rd = resid.dimensions();
  const int rb = FloatBytes(resid.element_type());
  const int vb = FloatBytes(inv.element_type());
  if (!rb || !vb || rd.size() < 1) return Check(0, 0);
  BartzDataArgs a = {};
  a.n = rd[rd.size() - 1];
  a.rows = int(LeadingRows(par.dimensions(), 1));
  a.k = k;
  a.inv_bytes = inv_comps ? vb : 0;
  a.inv_comps = inv_comps;
  a.resid_in = resid.untyped_data();
  a.resid = const_cast<void*>(resid.untyped_data());
  a.inv = inv.untyped_data();
  a.inv_rows = inv_comps ? int(Elements(inv.dimensions()) / (size_t(inv_comps) * a.n)) : 1;
  a.par = par.typed_data();
  a.ms = ms->typed_data();
  return Check(bartz_pre(stream, &a, rb), 1);
}

ffi::Error ZImpl(Stream stream, int32_t k, int32_t inv_comps, int32_t err_comps,
                 ffi::AnyBuffer resid, ffi::Buffer<ffi::F32> z,
                 ffi::Buffer<ffi::F32> y, ffi::AnyBuffer inv,
                 ffi::Buffer<ffi::F32> err, ffi::Buffer<ffi::S32> bidx,
                 ffi::Buffer<ffi::F32> par, ffi::Buffer<ffi::U32> key,
                 ffi::Result<ffi::AnyBuffer> resid_out,
                 ffi::ResultBuffer<ffi::F32> z_out,
                 ffi::ResultBuffer<ffi::F32> ms) {
  const auto rd = resid.dimensions();
  const int rb = FloatBytes(resid.element_type());
  const int vb = FloatBytes(inv.element_type());
  if (!rb || !vb || rd.size() < 1 ||
      resid_out->element_type() != resid.element_type())
    return Check(0, 0);
  BartzDataArgs a = {};
  a.n = rd[rd.size() - 1];
  a.rows = int(LeadingRows(par.dimensions(), 1));
  a.k = k;
  a.kb = int(bidx.dimensions().back());
  a.do_z = 1;
  a.inv_bytes = inv_comps ? vb : 0;
  a.inv_comps = inv_comps;
  a.err_comps = err_comps;
  a.resid_in = resid.untyped_data();
  a.resid = resid_out->untyped_data();
  a.z_in = z.typed_data();
  a.z = z_out->typed_data();
  a.y = y.typed_data();
  a.y_rows = int(Elements(y.dimensions()) / (size_t(k) * a.n));
  a.err_rows = err_comps ? int(Elements(err.dimensions()) / (size_t(err_comps) * a.n)) : 1;
  a.inv_rows = inv_comps ? int(Elements(inv.dimensions()) / (size_t(inv_comps) * a.n)) : 1;
  a.inv = inv.untyped_data();
  a.err = err_comps ? err.typed_data() : nullptr;
  a.bidx = bidx.typed_data();
  a.par = par.typed_data();
  a.key = key.typed_data();
  a.ms = ms->typed_data();
  return Check(bartz_pre(stream, &a, rb), 1);
}

ffi::Error CovImpl(Stream stream, int32_t k, int32_t full, int32_t inv_comps,
                   ffi::AnyBuffer resid, ffi::AnyBuffer inv,
                   ffi::ResultBuffer<ffi::F32> out) {
  const auto rd = resid.dimensions();
  const int rb = FloatBytes(resid.element_type());
  const int vb = FloatBytes(inv.element_type());
  if (!rb || !vb || rd.size() < 1) return Check(0, 0);
  BartzCovArgs a = {};
  a.n = rd[rd.size() - 1];
  int64_t total = 1;
  for (auto d : rd) total *= d;
  a.rows = a.n ? int(total / a.n / k) : 0;
  a.k = k;
  a.full = full;
  a.inv_bytes = inv_comps ? vb : 0;
  a.inv_comps = inv_comps;
  a.resid = resid.untyped_data();
  a.inv = inv.untyped_data();
  a.inv_rows = inv_comps ? int(Elements(inv.dimensions()) / (size_t(inv_comps) * a.n)) : 1;
  a.out = out->typed_data();
  return Check(bartz_cov(stream, &a, rb), 1);
}

// var_tree, split_tree, affluence [..., trees, leaves]; used [...]; key [..., 2].
ffi::Error ProposeImpl(Stream stream, int32_t q, int32_t whole_key, int32_t sparse,
                       ffi::AnyBuffer var_tree,
                       ffi::AnyBuffer split_tree, ffi::AnyBuffer affluence,
                       ffi::AnyBuffer max_split, ffi::AnyBuffer blocked,
                       ffi::Buffer<ffi::F32> ppg, ffi::Buffer<ffi::S32> used,
                       ffi::Buffer<ffi::U32> key, ffi::AnyBuffer to_prune,
                       ffi::Buffer<ffi::S32> move_node,
                       ffi::Result<ffi::AnyBuffer> var_out,
                       ffi::ResultBuffer<ffi::S32> imoves,
                       ffi::ResultBuffer<ffi::F32> fmoves,
                       ffi::ResultBuffer<ffi::S32> gterms,
                       ffi::Buffer<ffi::F32> log_s,
                       ffi::ResultBuffer<ffi::F32> table) {
  const auto vd = var_tree.dimensions();
  BartzProposeArgs a = {};
  if (sparse) {
    a.log_s = log_s.typed_data();
    a.table = table->typed_data();
    a.ls_rows = int(LeadingRows(log_s.dimensions(), 1));
    const int k = int(log_s.dimensions().back());
    int bits = 0;
    while (k >> bits) ++bits;
    a.cols = 1 << (bits / 2);
    a.trows = k / a.cols + 1;
    if (int64_t(table->dimensions().back()) != int64_t(a.trows) * (a.cols + 2) ||
        k != int(max_split.dimensions().back()))
      return Check(-3, 1);
  }
  a.var_bytes = IndexBytes(var_tree.element_type());
  a.split_bytes = IndexBytes(split_tree.element_type());
  a.max_split_bytes = IndexBytes(max_split.element_type());
  a.blocked_bytes = IndexBytes(blocked.element_type());
  if (!a.var_bytes || !a.split_bytes || !a.max_split_bytes || !a.blocked_bytes ||
      vd.size() < 2 || affluence.element_type() != ffi::PRED ||
      var_out->element_type() != var_tree.element_type())
    return Check(0, 0);
  a.rows = int(LeadingRows(vd, 2));
  a.trees = int(vd[vd.size() - 2]);
  a.leaves = int(vd[vd.size() - 1]);
  a.p = int(max_split.dimensions().back());
  a.q = q;
  a.var_tree = var_tree.untyped_data();
  a.var_out = var_out->untyped_data();
  a.split_tree = split_tree.untyped_data();
  a.affluence = static_cast<const uint8_t*>(affluence.untyped_data());
  a.max_split = max_split.untyped_data();
  a.blocked = blocked.untyped_data();
  a.ppg = ppg.typed_data();
  a.ms_rows = int(LeadingRows(max_split.dimensions(), 1));
  a.bl_rows = int(LeadingRows(blocked.dimensions(), 1));
  a.ppg_rows = int(LeadingRows(ppg.dimensions(), 1));
  a.ppg_size = int(ppg.dimensions().back());
  a.used = used.typed_data();
  a.key = key.typed_data();
  a.imoves = imoves->typed_data();
  a.fmoves = fmoves->typed_data();
  a.whole_key = whole_key;
  a.to_prune = static_cast<const uint8_t*>(to_prune.untyped_data());
  a.move_node = move_node.typed_data();
  a.gterms = gterms->typed_data();
  if (to_prune.element_type() != ffi::PRED) return Check(0, 0);
  return Check(bartz_propose(stream, &a), 1);
}

// var_tree, split_tree [..., trees, leaves]; see BartzSparseArgs.
ffi::Error SparseImpl(Stream stream, int32_t augment, int32_t has_theta,
                      int32_t num_grid, ffi::AnyBuffer var_tree,
                      ffi::AnyBuffer split_tree, ffi::AnyBuffer max_split,
                      ffi::Buffer<ffi::F32> log_s, ffi::Buffer<ffi::F32> theta,
                      ffi::Buffer<ffi::F32> par, ffi::Buffer<ffi::S32> on,
                      ffi::Buffer<ffi::U32> key,
                      ffi::ResultBuffer<ffi::F32> log_s_out,
                      ffi::ResultBuffer<ffi::F32> theta_out,
                      ffi::ResultBuffer<ffi::F32> vwork,
                      ffi::ResultBuffer<ffi::U32> uwork,
                      ffi::ResultBuffer<ffi::F32> swork,
                      ffi::ResultBuffer<ffi::F32> twork,
                      ffi::ResultBuffer<ffi::F32> gwork) {
  const auto vd = var_tree.dimensions();
  BartzSparseArgs a = {};
  a.var_bytes = IndexBytes(var_tree.element_type());
  a.split_bytes = IndexBytes(split_tree.element_type());
  a.max_split_bytes = IndexBytes(max_split.element_type());
  if (!a.var_bytes || !a.split_bytes || !a.max_split_bytes || vd.size() < 2)
    return Check(0, 0);
  a.rows = int(LeadingRows(vd, 2));
  a.trees = int(vd[vd.size() - 2]);
  a.leaves = int(vd[vd.size() - 1]);
  a.p = int(max_split.dimensions().back());
  a.ms_rows = int(LeadingRows(max_split.dimensions(), 1));
  a.ls_rows = int(LeadingRows(log_s.dimensions(), 1));
  a.th_rows = int(LeadingRows(theta.dimensions(), 0));
  a.par_rows = int(LeadingRows(par.dimensions(), 1));
  a.on_rows = int(LeadingRows(on.dimensions(), 0));
  a.augment = augment;
  a.has_theta = has_theta;
  a.num_grid = num_grid;
  int depth = 0;
  while ((a.leaves >> depth) > 1) ++depth;
  a.num_top = 2 * depth < a.p ? 2 * depth : a.p;
  a.var_tree = var_tree.untyped_data();
  a.split_tree = split_tree.untyped_data();
  a.max_split = max_split.untyped_data();
  a.log_s = log_s.typed_data();
  a.theta = theta.typed_data();
  a.par = par.typed_data();
  a.on = on.typed_data();
  a.key = key.typed_data();
  a.log_s_out = log_s_out->typed_data();
  a.theta_out = theta_out->typed_data();
  a.vwork = vwork->typed_data();
  a.uwork = uwork->typed_data();
  a.swork = swork->typed_data();
  a.twork = twork->typed_data();
  a.gwork = gwork->typed_data();
  if (int(log_s.dimensions().back()) != a.p ||
      int64_t(gwork->dimensions().back()) != int64_t(num_grid) + 1 ||
      int(swork->dimensions().back()) != 34 || int(par.dimensions().back()) != 4 ||
      int64_t(LeadingRows(key.dimensions(), 1)) != a.rows)
    return Check(-3, 1);
  return Check(bartz_sparse(stream, &a), 1);
}

// imoves [..., trees, 13] and leaf_terms [..., trees, leaves, lt] give the
// sizes; see BartzTermsArgs for the operands.
ffi::Error TermsImpl(
    Stream stream, int32_t k, int32_t mv, int32_t het, int32_t has_w,
    int32_t comps, int32_t has_count, int32_t one_bin, int32_t has_mdn,
    int32_t has_mpl, int32_t random_scan, int32_t has_quant, int32_t nmant,
    int32_t scalar,
    ffi::Buffer<ffi::S32> imoves, ffi::Buffer<ffi::F32> fmoves,
    ffi::AnyBuffer to_prune, ffi::Buffer<ffi::S32> move_node,
    ffi::Buffer<ffi::U32> count, ffi::Buffer<ffi::U32> right_count,
    ffi::Buffer<ffi::F32> prec, ffi::Buffer<ffi::F32> psum,
    ffi::AnyBuffer leaf_tree, ffi::Buffer<ffi::F32> p_nonterminal,
    ffi::Buffer<ffi::S32> mdn, ffi::Buffer<ffi::S32> mpl,
    ffi::Buffer<ffi::F32> eci, ffi::Buffer<ffi::F32> sdev_unit,
    ffi::Buffer<ffi::F32> lp, ffi::Buffer<ffi::S32> used,
    ffi::Buffer<ffi::F32> leaf_unit, ffi::Buffer<ffi::F32> resid_unit,
    ffi::Buffer<ffi::F32> resid_eff_scale, ffi::Buffer<ffi::S32> quant,
    ffi::Buffer<ffi::U32> key, ffi::ResultBuffer<ffi::U32> count_out,
    ffi::ResultBuffer<ffi::F32> prec_out, ffi::ResultBuffer<ffi::F32> tree_terms,
    ffi::ResultBuffer<ffi::F32> leaf_terms, ffi::ResultBuffer<ffi::F32> units,
    ffi::ResultBuffer<ffi::U32> order, ffi::ResultBuffer<ffi::S32> aux,
    ffi::ResultBuffer<ffi::F32> mprec, ffi::ResultBuffer<ffi::F32> work,
    ffi::ResultBuffer<ffi::U32> scratch) {
  const auto md = imoves.dimensions();
  const auto ld = leaf_terms->dimensions();
  const int lb = FloatBytes(leaf_tree.element_type());
  if (!lb || md.size() < 2 || ld.size() < 3 || to_prune.element_type() != ffi::PRED)
    return Check(0, 0);
  BartzTermsArgs a = {};
  a.rows = int(LeadingRows(md, 2));
  a.trees = int(md[md.size() - 2]);
  a.leaves = int(ld[ld.size() - 2]);
  a.k = k;
  a.mv = mv;
  a.het = het;
  a.has_w = has_w;
  a.comps = comps;
  a.has_count = has_count;
  a.one_bin = one_bin;
  a.has_mdn = has_mdn;
  a.has_mpl = has_mpl;
  a.random_scan = random_scan;
  a.has_quant = has_quant;
  a.nmant = nmant;
  a.scalar = scalar;
  a.leaf_bytes = lb;
  a.su_size = int(Elements(sdev_unit.dimensions()) / a.rows);
  a.pn_size = int(Elements(p_nonterminal.dimensions()) / a.rows);
  a.lu_size = int(Elements(leaf_unit.dimensions()) / a.rows);
  a.ru_size = int(Elements(resid_unit.dimensions()) / a.rows);
  a.res_size = int(Elements(resid_eff_scale.dimensions()) / a.rows);
  a.imoves = imoves.typed_data();
  a.fmoves = fmoves.typed_data();
  a.to_prune = static_cast<const uint8_t*>(to_prune.untyped_data());
  a.move_node = move_node.typed_data();
  a.count = count_out->typed_data();
  a.right_count = right_count.typed_data();
  a.prec = prec_out->typed_data();
  a.psum = psum.typed_data();
  a.leaf_tree = leaf_tree.untyped_data();
  a.p_nonterminal = p_nonterminal.typed_data();
  a.mdn = mdn.typed_data();
  a.mpl = mpl.typed_data();
  a.eci = eci.typed_data();
  a.sdev_unit = sdev_unit.typed_data();
  a.lp = lp.typed_data();
  a.used = used.typed_data();
  a.leaf_unit = leaf_unit.typed_data();
  a.resid_unit = resid_unit.typed_data();
  a.resid_eff_scale = resid_eff_scale.typed_data();
  a.quant = quant.typed_data();
  a.key = key.typed_data();
  a.tree_terms = tree_terms->typed_data();
  a.leaf_terms = leaf_terms->typed_data();
  a.units = units->typed_data();
  a.order = order->typed_data();
  a.aux = aux->typed_data();
  a.mprec = mprec->typed_data();
  a.work = work->typed_data();
  a.scratch = scratch->typed_data();
  if (Elements(count.dimensions()) != Elements(count_out->dimensions()) ||
      Elements(prec.dimensions()) != Elements(prec_out->dimensions()))
    return Check(-3, 1);
  if (int e = bartz_copy(stream, a.count, count.typed_data(),
                             4 * Elements(count.dimensions())))
    return Check(e, 1);
  if (int e = bartz_copy(stream, a.prec, prec.typed_data(),
                             4 * Elements(prec.dimensions())))
    return Check(e, 1);
  return Check(bartz_terms(stream, &a), 1);
}

ffi::Error FinishImpl(
    Stream stream, int32_t k, ffi::Buffer<ffi::S32> imoves,
    ffi::Buffer<ffi::S32> aux, ffi::Buffer<ffi::F32> tree_terms,
    ffi::Buffer<ffi::F32> flags, ffi::Buffer<ffi::F32> leaf_out,
    ffi::Buffer<ffi::U32> pos, ffi::Buffer<ffi::S32> used,
    ffi::AnyBuffer leaf_in, ffi::AnyBuffer split_in, ffi::AnyBuffer affluence_in,
    ffi::Buffer<ffi::S32> tree_life_in, ffi::Result<ffi::AnyBuffer> leaf_tree,
    ffi::Result<ffi::AnyBuffer> split_tree, ffi::Result<ffi::AnyBuffer> affluence,
    ffi::ResultBuffer<ffi::S32> tree_life, ffi::Result<ffi::AnyBuffer> to_prune,
    ffi::ResultBuffer<ffi::S32> move_node, ffi::ResultBuffer<ffi::F32> log_lik,
    ffi::ResultBuffer<ffi::F32> log_trans_prior,
    ffi::ResultBuffer<ffi::S32> counts) {
  const auto md = imoves.dimensions();
  const auto sd = split_in.dimensions();
  const auto td = tree_terms.dimensions();
  const int lb = FloatBytes(leaf_in.element_type());
  const int sb = IndexBytes(split_in.element_type());
  if (!lb || !sb || md.size() < 2 || sd.size() < 2 || td.size() < 2 ||
      leaf_tree->element_type() != leaf_in.element_type() ||
      split_tree->element_type() != split_in.element_type() ||
      affluence_in.element_type() != ffi::PRED ||
      affluence->element_type() != ffi::PRED ||
      to_prune->element_type() != ffi::PRED)
    return Check(0, 0);
  BartzFinishArgs a = {};
  a.rows = int(LeadingRows(md, 2));
  a.trees = int(md[md.size() - 2]);
  a.leaves = int(sd[sd.size() - 1]);
  a.k = k;
  a.tt = int(td[td.size() - 1]);
  a.leaf_bytes = lb;
  a.split_bytes = sb;
  a.imoves = imoves.typed_data();
  a.aux = aux.typed_data();
  a.tree_terms = tree_terms.typed_data();
  a.flags = flags.typed_data();
  a.leaf_out = leaf_out.typed_data();
  a.pos = pos.typed_data();
  a.used = used.typed_data();
  a.leaf_in = leaf_in.untyped_data();
  a.tree_life_in = tree_life_in.typed_data();
  a.leaf_tree = leaf_tree->untyped_data();
  a.split_tree = split_tree->untyped_data();
  a.affluence = static_cast<uint8_t*>(affluence->untyped_data());
  a.tree_life = tree_life->typed_data();
  a.to_prune = static_cast<uint8_t*>(to_prune->untyped_data());
  a.move_node = move_node->typed_data();
  a.log_lik = log_lik->typed_data();
  a.log_trans_prior = log_trans_prior->typed_data();
  a.counts = counts->typed_data();
  const size_t nodes = size_t(a.rows) * a.trees * a.leaves;
  if (int e = bartz_copy(stream, a.split_tree, split_in.untyped_data(), nodes * sb))
    return Check(e, 1);
  if (int e = bartz_copy(stream, a.affluence, affluence_in.untyped_data(), nodes))
    return Check(e, 1);
  return Check(bartz_finish(stream, &a), 1);
}

// key [..., 2] gives the rows; see BartzWishartArgs.
ffi::Error WishartImpl(
    Stream stream, int32_t k, int32_t mode, int32_t has_mult, int32_t has_fixed,
    int32_t do_eff, ffi::Buffer<ffi::U32> key, ffi::Buffer<ffi::F32> scal,
    ffi::Buffer<ffi::F32> rate, ffi::Buffer<ffi::S32> count,
    ffi::Buffer<ffi::F32> scatter, ffi::Buffer<ffi::F32> unit,
    ffi::Buffer<ffi::S32> mult, ffi::Buffer<ffi::S32> fixed,
    ffi::Buffer<ffi::F32> prec_sum, ffi::Buffer<ffi::F32> eff_in,
    ffi::ResultBuffer<ffi::F32> value, ffi::ResultBuffer<ffi::F32> eff_out,
    ffi::ResultBuffer<ffi::F32> work) {
  BartzWishartArgs a = {};
  a.rows = int(LeadingRows(key.dimensions(), 1));
  if (a.rows == 0) return Check(0, 1);
  a.k = k;
  a.mode = mode;
  a.kc = int(Elements(count.dimensions()) / a.rows);
  a.unit_size = int(Elements(unit.dimensions()) / a.rows);
  a.ps_size = int(Elements(prec_sum.dimensions()) / a.rows);
  a.eff_size = do_eff ? int(Elements(eff_in.dimensions()) / a.rows) : 0;
  a.key = key.typed_data();
  a.scal = scal.typed_data();
  a.rate = rate.typed_data();
  a.count = count.typed_data();
  a.scatter = scatter.typed_data();
  a.unit = unit.typed_data();
  a.mult = has_mult ? mult.typed_data() : nullptr;
  a.fixed = has_fixed ? fixed.typed_data() : nullptr;
  a.prec_sum = prec_sum.typed_data();
  a.eff_in = eff_in.typed_data();
  a.value = value->typed_data();
  a.eff_out = eff_out->typed_data();
  a.work = work->typed_data();
  if (Elements(scatter.dimensions()) != size_t(a.rows) * (mode == 2 ? k * k : k) ||
      Elements(value->dimensions()) != size_t(a.rows) * (mode ? k * k : 1) ||
      a.kc < 1 || a.unit_size < 1 || a.ps_size < 1)
    return Check(-3, 1);
  return Check(bartz_wishart(stream, &a), 1);
}

// leaf_tree [..., trees, k, leaves], split_tree [..., trees, leaves], used [...].
ffi::Error ScatterImpl(Stream stream, int32_t k, ffi::AnyBuffer leaf_tree,
                       ffi::AnyBuffer split_tree, ffi::Buffer<ffi::S32> used,
                       ffi::ResultBuffer<ffi::S32> count,
                       ffi::ResultBuffer<ffi::F32> scatter) {
  const auto sd = split_tree.dimensions();
  BartzScatterArgs a = {};
  a.leaf_bytes = FloatBytes(leaf_tree.element_type());
  a.split_bytes = IndexBytes(split_tree.element_type());
  if (!a.leaf_bytes || !a.split_bytes || sd.size() < 2) return Check(0, 0);
  a.rows = int(LeadingRows(sd, 2));
  a.trees = int(sd[sd.size() - 2]);
  a.leaves = int(sd[sd.size() - 1]);
  a.k = k;
  a.leaf_tree = leaf_tree.untyped_data();
  a.split_tree = split_tree.untyped_data();
  a.used = used.typed_data();
  a.count = count->typed_data();
  a.scatter = scatter->typed_data();
  if (Elements(leaf_tree.dimensions()) != Elements(sd) * size_t(k))
    return Check(-3, 1);
  return Check(bartz_scatter(stream, &a), 1);
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzWishart, WishartImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Attr<int32_t>("mode")
        .Attr<int32_t>("has_mult")
        .Attr<int32_t>("has_fixed")
        .Attr<int32_t>("do_eff")
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzScatter, ScatterImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

namespace {

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzTerms, TermsImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Attr<int32_t>("mv")
        .Attr<int32_t>("het")
        .Attr<int32_t>("has_w")
        .Attr<int32_t>("comps")
        .Attr<int32_t>("has_count")
        .Attr<int32_t>("one_bin")
        .Attr<int32_t>("has_mdn")
        .Attr<int32_t>("has_mpl")
        .Attr<int32_t>("random_scan")
        .Attr<int32_t>("has_quant")
        .Attr<int32_t>("nmant")
        .Attr<int32_t>("scalar")
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzFinish, FinishImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzPropose, ProposeImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("q")
        .Attr<int32_t>("whole_key")
        .Attr<int32_t>("sparse")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzSparse, SparseImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("augment")
        .Attr<int32_t>("has_theta")
        .Attr<int32_t>("num_grid")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzMs, MsImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Attr<int32_t>("inv_comps")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzZ, ZImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Attr<int32_t>("inv_comps")
        .Attr<int32_t>("err_comps")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzCov, CovImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("k")
        .Attr<int32_t>("full")
        .Attr<int32_t>("inv_comps")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzGrowW, GrowWImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("ipt")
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
        .Attr<int32_t>("ipt")
        .Attr<int32_t>("threads")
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
    BartzGSweepShard, GSweepShardImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("ipt")
        .Attr<int32_t>("threads")
        .Attr<int32_t>("k")
        .Attr<int32_t>("mv")
        .Attr<int32_t>("wmode")
        .Attr<int32_t>("het")
        .Attr<int32_t>("leaf_f16")
        .Attr<int32_t>("ndev")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzSum, SumImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("mode")
        .Attr<int32_t>("ipt")
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzCount, CountImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("mode")
        .Attr<int32_t>("ipt")
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::U32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzUpdateSum, UpdateSumImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("mode")
        .Attr<int32_t>("ipt")
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzSweep, SweepImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("mode")
        .Attr<int32_t>("ipt")
        .Attr<int32_t>("threads")
        .Attr<int32_t>("leaf_f16")
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzSweepShard, SweepShardImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("mode")
        .Attr<int32_t>("ipt")
        .Attr<int32_t>("threads")
        .Attr<int32_t>("leaf_f16")
        .Attr<int32_t>("ndev")
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzGrow, GrowImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("ipt")
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::U32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    BartzStep, StepImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<Stream>>()
        .Attr<int32_t>("mode")
        .Attr<int32_t>("ipt")
        .Attr<int32_t>("threads")
        .Attr<int32_t>("leaf_f16")
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::AnyBuffer>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::U32>>());
