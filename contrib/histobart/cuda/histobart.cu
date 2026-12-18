#include "histobart.cuh"
#include "histobart_sweep.cuh"
#include "histobart_gsweep.cuh"
#include "histobart_data.cuh"
#include "histobart_forest.cuh"
#include "histobart_terms.cuh"
#include "histobart_draws.cuh"
#include "histobart_sparse.cuh"
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <tuple>
#include <utility>

#include "histobart.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace histobart {
namespace {

constexpr int kThreads = 256;
constexpr size_t kSmemBudget = 40 * 1024;
constexpr int64_t kSweepSingleBlockItems = 2048;
constexpr size_t kSweepSmemBytes = 40 << 10;  // without opting in to more
constexpr int kSweepScalar = 1, kSweepWide = 2;
constexpr int64_t kSweepWideItems = 500000;
constexpr int64_t kSweepSmallBlockItems = 8000000;

// With HISTOBART_PROFILE set, the sweep and grow launchers wait for their
// kernel and accumulate its wall time, see histobart_profile.
double g_seconds[2] = {0.0, 0.0};
int64_t g_calls[2] = {0, 0};

bool profiling() {
  static const bool on = std::getenv("HISTOBART_PROFILE") != nullptr;
  return on;
}

template <class F>
int timed(int which, cudaStream_t stream, F&& launch) {
  if (!profiling()) return launch();
  cudaStreamSynchronize(stream);
  const auto t0 = std::chrono::steady_clock::now();
  const int err = launch();
  cudaStreamSynchronize(stream);
  g_seconds[which] +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  ++g_calls[which];
  return err;
}

// With HISTOBART_PROFILE set, every launcher waits for its kernels and
// accumulates their wall time by name, see histobart_profile_dump.
struct ProfEntry { double seconds = 0.0; int64_t calls = 0; };
std::map<std::string, ProfEntry>& prof_table() {
  static std::map<std::string, ProfEntry> t;
  return t;
}
std::mutex g_prof_mutex;

struct ProfScope {
  const char* name;
  cudaStream_t stream;
  std::chrono::steady_clock::time_point t0;
  ProfScope(const char* name, void* stream)
      : name(name), stream(static_cast<cudaStream_t>(stream)) {
    if (!profiling()) return;
    cudaStreamSynchronize(this->stream);
    t0 = std::chrono::steady_clock::now();
  }
  ~ProfScope() {
    if (!profiling()) return;
    cudaStreamSynchronize(stream);
    const double dt =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lock(g_prof_mutex);
    ProfEntry& e = prof_table()[name];
    e.seconds += dt;
    ++e.calls;
  }
};

int sm_count() {
  static int cached = 0;
  if (!cached) {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    cached = n > 0 ? n : 64;
  }
  return cached;
}

template <class IdxT, class AccT>
int launch(cudaStream_t stream, const float* vals, const IdxT* idx, AccT* out,
           const IdxT* idx_prev, const float* delta_prev, float* vals_out,
           int64_t rows, int64_t n, int nbins, int mode, int items_per_thread,
           int64_t trees = 1, const void* t_cur = nullptr,
           const void* t_prev = nullptr, int t_bytes = 0) {
  cudaError_t err =
      cudaMemsetAsync(out, 0, sizeof(AccT) * rows * nbins, stream);
  if (err != cudaSuccess) return int(err);
  if (rows == 0 || n == 0 || nbins == 0) return 0;

  const size_t delta_bytes = idx_prev ? sizeof(float) * nbins : 0;
  const size_t private_bytes = sizeof(AccT) * nbins * kThreads + delta_bytes;
  const size_t atomic_bytes = sizeof(AccT) * nbins + delta_bytes;
  if (mode == kAuto) {
    mode = private_bytes <= kSmemBudget ? kSmemPrivate
           : atomic_bytes <= kSmemBudget ? kSmemAtomic : kCacheSpill;
  }
  if (mode == kSmemPrivate && private_bytes > kSmemBudget) mode = kSmemAtomic;
  if (mode == kSmemAtomic && atomic_bytes > kSmemBudget) mode = kCacheSpill;

  Params p{};
  p.n = n;
  p.nbins = nbins;
  p.slots = 16;
  p.trees = trees;
  p.t_cur = t_cur;
  p.t_prev = t_prev;
  p.t_bytes = t_bytes;
  // Short per-thread chains: the kernel is bound by load latency, so spread
  // the datapoints over many blocks instead of looping long in few.
  if (items_per_thread <= 0)
    items_per_thread = int(std::clamp<int64_t>(n / (kThreads * 512), 4, 16));
  const int64_t ipb = int64_t(kThreads) * items_per_thread;
  p.items_per_block = int(ipb);
  p.blocks_per_row = int((n + ipb - 1) / ipb);
  const unsigned grid = unsigned(rows * p.blocks_per_row);

  switch (mode) {
    case kSmemPrivate:
      reduce_kernel<IdxT, AccT, kSmemPrivate><<<grid, kThreads, private_bytes, stream>>>(
          vals, idx, out, idx_prev, delta_prev, vals_out, p);
      break;
    case kSmemAtomic:
      reduce_kernel<IdxT, AccT, kSmemAtomic><<<grid, kThreads, atomic_bytes, stream>>>(
          vals, idx, out, idx_prev, delta_prev, vals_out, p);
      break;
    default:
      reduce_kernel<IdxT, AccT, kCacheSpill><<<grid, kThreads,
          (sizeof(int) + sizeof(AccT)) * kThreads * p.slots, stream>>>(
          vals, idx, out, idx_prev, delta_prev, vals_out, p);
  }
  return int(cudaGetLastError());
}

template <class AccT>
int dispatch(cudaStream_t stream, const float* vals, const void* idx,
             int idx_bytes, AccT* out, const void* idx_prev,
             const float* delta_prev, float* vals_out, int64_t rows, int64_t n,
             int nbins, int mode, int ipt, int64_t trees = 1,
             const void* t_cur = nullptr, const void* t_prev = nullptr,
             int t_bytes = 0) {
#define HB_CASE(T)                                                         \
  return launch<T, AccT>(stream, vals, static_cast<const T*>(idx), out,    \
                         static_cast<const T*>(idx_prev), delta_prev,      \
                         vals_out, rows, n, nbins, mode, ipt, trees, t_cur,   \
                         t_prev, t_bytes)
  switch (idx_bytes) {
    case 1: HB_CASE(uint8_t);
    case 2: HB_CASE(uint16_t);
    case 4: HB_CASE(uint32_t);
  }
#undef HB_CASE
  return -1;
}

template <class IdxT, class XT, bool Narrow>
int launch_sweep(cudaStream_t stream, SweepArgs a, int mode, int ipt,
                 int threads) {
  const size_t tl = size_t(a.rows) * a.trees;
  cudaError_t err =
      cudaMemsetAsync(a.sums, 0, sizeof(float) * tl * a.leaves, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemsetAsync(a.arrive, 0, sizeof(int) * tl, stream);
  if (err != cudaSuccess) return int(err);
  if (a.fused) {
    err = cudaMemsetAsync(a.gcount, 0, sizeof(uint32_t) * tl, stream);
    if (err != cudaSuccess) return int(err);
  }
  if (a.rows == 0 || a.n == 0) return 0;
  if (mode == kNoop) {
    // timing aid: the cost of everything but the kernel
    cudaMemcpyAsync(a.resid, a.resid_in, sizeof(float) * a.rows * a.n,
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemsetAsync(a.leaf_out, 0, sizeof(float) * tl * a.leaves, stream);
    return int(cudaMemsetAsync(a.flags_out, 0, sizeof(float) * tl * kSweepFlags, stream));
  }

  // One block per row needs no barrier between trees, so small rows get a
  // single large block; larger rows are split in blocks of few items per
  // thread (the pass is bound by load latency), as far as they can all be
  // resident at once, since they spin on each other at the barrier.
  const bool single = threads <= 0 && ipt <= 0 && a.n <= kSweepSingleBlockItems;
  const int64_t total = a.n * a.rows;
  if (threads <= 0)
    threads = single ? 512 : total >= kSweepSmallBlockItems ? 128 : 256;
  threads = (threads + 31) / 32 * 32;
  // a histogram column per warp lane, fewer with many leaves to fit in the
  // shared memory
  auto smem_of = [&](int shift) {
    return sizeof(float) * (size_t(a.leaves) * ((1 << shift) + 2) + 8);
  };
  a.col_shift = 5;
  while (Narrow && a.col_shift > 0 && smem_of(a.col_shift) > kSweepSmemBytes)
    --a.col_shift;
  const size_t smem = smem_of(a.col_shift);
  if (smem > kSweepSmemBytes) {
    err = cudaFuncSetAttribute(sweep_kernel<IdxT, XT, Narrow>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               int(smem));
    if (err != cudaSuccess) return int(err);
  }

  // a block of many threads may not fit in the registers of a multiprocessor
  int per_sm = 0;
  for (;; threads /= 2) {
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, sweep_kernel<IdxT, XT, Narrow>, threads, smem);
    if (err != cudaSuccess) return int(err);
    if (per_sm > 0 || threads <= 32) break;
  }
  const int64_t max_blocks = int64_t(per_sm) * sm_count();
  int64_t max_blocks_used = max_blocks;
  if (per_sm <= 0) return -2;
  // rows of one block don't wait on each other and need not be all resident
  if (ipt >= (1 << 20) || max_blocks < a.rows) max_blocks_used = a.rows;
  // but the rows wait on the same rows of the other devices
  if (a.ndev > 1 && max_blocks < a.rows) return -4;
  // Vector loads pay off once the pass is bound by bandwidth rather than
  // latency; modes 1 and 2 force scalar and vector loads.
  a.wide = sizeof(IdxT) == 1 &&
           (mode == kSweepWide ||
            (mode != kSweepScalar && total >= kSweepWideItems));
  if (ipt <= 0) ipt = a.wide ? 8 : 4;
  const int64_t quantum = int64_t(threads) * (a.wide ? 8 : 1);
  int64_t bpr = single ? 1 : (a.n + int64_t(threads) * ipt - 1) / (int64_t(threads) * ipt);
  bpr = std::clamp<int64_t>(bpr, 1, max_blocks_used / a.rows);
  int64_t ipb = (a.n + bpr - 1) / bpr;
  ipb = (ipb + quantum - 1) / quantum * quantum;
  a.items_per_block = int(ipb);
  a.blocks_per_row = int((a.n + ipb - 1) / ipb);

  static const bool verbose = std::getenv("HISTOBART_VERBOSE") != nullptr;
  if (verbose) {
    static int64_t last = -1;
    if (last != total) {
      last = total;
      std::fprintf(stderr,
                   "histobart sweep: n=%lld rows=%d trees=%d leaves=%d fused=%d "
                   "wide=%d threads=%d smem=%zu per_sm=%d sms=%d blocks/row=%d "
                   "items/block=%d\n",
                   (long long)a.n, a.rows, a.trees, a.leaves, a.fused, a.wide,
                   threads, smem, per_sm, sm_count(), a.blocks_per_row,
                   a.items_per_block);
    }
  }
  sweep_kernel<IdxT, XT, Narrow><<<unsigned(a.rows) * a.blocks_per_row, threads, smem,
                       stream>>>(a);
  return int(cudaGetLastError());
}

template <class IdxT, class XT, class WT, int WC>
int launch_grow_w(cudaStream_t stream, GrowArgs a, int ipt) {
  const size_t tl = size_t(a.rows) * a.trees;
  cudaError_t err = cudaMemsetAsync(a.count, 0, sizeof(uint32_t) * tl, stream);
  if (err != cudaSuccess) return int(err);
  const size_t smem = a.w ? sizeof(float) * 2 * a.wcomps * 32 : 0;
  if (a.w) {
    err = cudaMemsetAsync(a.psum, 0, sizeof(float) * tl * 2 * a.wcomps, stream);
    if (err != cudaSuccess) return int(err);
    if (smem > kSweepSmemBytes) {
      err = cudaFuncSetAttribute(grow_kernel<IdxT, XT, WT, WC>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(smem));
      if (err != cudaSuccess) return int(err);
    }
  }
  if (tl == 0 || a.n == 0) return 0;
  const int threads = 256;
  if (ipt <= 0) ipt = 128;
  const int64_t quantum = int64_t(threads) * 32;
  int64_t ipb = int64_t(threads) * ipt;
  ipb = (ipb + quantum - 1) / quantum * quantum;
  a.items_per_block = int(ipb);
  a.blocks_per_tree = int((a.n + 7 + ipb - 1) / ipb);
  grow_kernel<IdxT, XT, WT, WC><<<unsigned(tl) * a.blocks_per_tree, threads, smem,
                          stream>>>(a);
  return int(cudaGetLastError());
}

template <class IdxT, class XT, class WT>
int launch_grow_t(cudaStream_t s, const GrowArgs& a, int ipt) {
  switch (a.wcomps) {
    case 1: return launch_grow_w<IdxT, XT, WT, 1>(s, a, ipt);
    case 2: return launch_grow_w<IdxT, XT, WT, 2>(s, a, ipt);
    case 3: return launch_grow_w<IdxT, XT, WT, 3>(s, a, ipt);
    case 4: return launch_grow_w<IdxT, XT, WT, 4>(s, a, ipt);
    default: return launch_grow_w<IdxT, XT, float, 0>(s, a, ipt);
  }
}

template <class IdxT, class XT>
int launch_grow(cudaStream_t s, const GrowArgs& a, int ipt) {
  if (!a.w) return launch_grow_w<IdxT, XT, float, 0>(s, a, ipt);
  if (a.w_f16) return launch_grow_t<IdxT, XT, __half>(s, a, ipt);
  return launch_grow_t<IdxT, XT, float>(s, a, ipt);
}

template <class IdxT>
int launch_grow_x(cudaStream_t s, const GrowArgs& a, int x_bytes, int ipt) {
  switch (x_bytes) {
    case 1: return launch_grow<IdxT, uint8_t>(s, a, ipt);
    case 2: return launch_grow<IdxT, uint16_t>(s, a, ipt);
    case 4: return launch_grow<IdxT, uint32_t>(s, a, ipt);
    default: return -1;
  }
}

}  // namespace
}  // namespace histobart

extern "C" {

int histobart_sum(void* stream, const float* vals, const void* idx,
                  int idx_bytes, float* out, int64_t rows, int64_t n,
                  int nbins, int mode, int ipt) {
  histobart::ProfScope prof_scope("sum", stream);
  return histobart::dispatch<float>(static_cast<cudaStream_t>(stream), vals,
                                    idx, idx_bytes, out, nullptr, nullptr,
                                    nullptr, rows, n, nbins, mode, ipt);
}

int histobart_count(void* stream, const void* idx, int idx_bytes,
                    uint32_t* out, int64_t rows, int64_t n, int nbins,
                    int mode, int ipt) {
  histobart::ProfScope prof_scope("count", stream);
  return histobart::dispatch<uint32_t>(static_cast<cudaStream_t>(stream),
                                       nullptr, idx, idx_bytes, out, nullptr,
                                       nullptr, nullptr, rows, n, nbins, mode,
                                       ipt);
}

int histobart_update_sum(void* stream, const float* resid, const void* idx,
                         const void* idx_prev, const float* delta_prev,
                         int idx_bytes, float* resid_out, float* out,
                         int64_t rows, int64_t n, int nbins, int mode,
                         int ipt, int64_t trees, const void* t_cur,
                         const void* t_prev, int t_bytes) {
  histobart::ProfScope prof_scope("update_sum", stream);
  return histobart::dispatch<float>(static_cast<cudaStream_t>(stream), resid,
                                    idx, idx_bytes, out, idx_prev, delta_prev,
                                    resid_out, rows, n, nbins, mode, ipt,
                                    trees, t_cur, t_prev, t_bytes);
}

}  // extern "C"

namespace histobart {
namespace {
template <class XT>
int launch_sweep_idx(cudaStream_t s, const SweepArgs& a, int idx_bytes,
                     int mode, int ipt, int threads) {
  const bool narrow =
      sizeof(float) * (size_t(a.leaves) * (kSweepCols + 2) + 8) > kSweepSmemBytes;
  switch (idx_bytes) {
    case 1: return narrow ? launch_sweep<uint8_t, XT, true>(s, a, mode, ipt, threads)
                           : launch_sweep<uint8_t, XT, false>(s, a, mode, ipt, threads);
    case 2: return narrow ? launch_sweep<uint16_t, XT, true>(s, a, mode, ipt, threads)
                           : launch_sweep<uint16_t, XT, false>(s, a, mode, ipt, threads);
    case 4: return narrow ? launch_sweep<uint32_t, XT, true>(s, a, mode, ipt, threads)
                           : launch_sweep<uint32_t, XT, false>(s, a, mode, ipt, threads);
    default: return -1;
  }
}
}  // namespace
}  // namespace histobart

extern "C" int histobart_sweep(void* stream, const HistobartSweepArgs* args,
                               int idx_bytes, int x_bytes, int mode, int ipt,
                               int threads) {
  histobart::ProfScope prof_scope("sweep", stream);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return histobart::timed(0, s, [&] {
    using namespace histobart;
    switch (args->fused ? x_bytes : 1) {
      case 1: return launch_sweep_idx<uint8_t>(s, *args, idx_bytes, mode, ipt, threads);
      case 2: return launch_sweep_idx<uint16_t>(s, *args, idx_bytes, mode, ipt, threads);
      case 4: return launch_sweep_idx<uint32_t>(s, *args, idx_bytes, mode, ipt, threads);
      default: return -1;
    }
  });
}

namespace histobart {
namespace {

template <class IdxT, class RT, class WT, int KC, int WM>
int launch_gsweep_k(cudaStream_t stream, GSweepArgs a, int ipt, int threads) {
  const size_t tl = size_t(a.rows) * a.trees;
  const size_t lk = size_t(a.leaves) * a.k;
  cudaError_t err = cudaMemsetAsync(a.sums, 0, sizeof(float) * tl * lk, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemsetAsync(a.arrive, 0, sizeof(int) * tl, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemsetAsync(a.leaf_out, 0, sizeof(float) * tl * lk, stream);
  if (err != cudaSuccess) return int(err);
  err = cudaMemsetAsync(a.flags_out, 0, sizeof(float) * tl * 8, stream);
  if (err != cudaSuccess) return int(err);
  if (a.rows == 0 || a.n == 0) return 0;

  const bool single = threads <= 0 && ipt <= 0 && a.n <= kSweepSingleBlockItems;
  const int64_t total = a.n * a.rows;
  if (threads <= 0)
    threads = single ? 512 : 256;
  threads = (threads + 31) / 32 * 32;
  auto smem_of = [&](int shift) {
    return sizeof(float) *
           (lk * ((size_t(1) << shift) + 2) + 7 * a.k + a.k * a.k + 8);
  };
  a.col_shift = 5;
  while (a.col_shift > 0 && smem_of(a.col_shift) > kSweepSmemBytes) --a.col_shift;
  const size_t smem = smem_of(a.col_shift);
  if (smem > kSweepSmemBytes) {
    err = cudaFuncSetAttribute(gsweep_kernel<IdxT, RT, WT, KC, WM>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               int(smem));
    if (err != cudaSuccess) return int(err);
  }
  int per_sm = 0;
  for (;; threads /= 2) {
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, gsweep_kernel<IdxT, RT, WT, KC, WM>, threads, smem);
    if (err != cudaSuccess) return int(err);
    if (per_sm > 0 || threads <= 32) break;
  }
  if (per_sm <= 0) return -2;
  const int64_t max_blocks = int64_t(per_sm) * sm_count();
  // rows of one block don't wait on each other and need not be all resident
  const int64_t max_bpr = max_blocks < a.rows ? 1 : max_blocks / a.rows;
  // but the rows wait on the same rows of the other devices
  if (a.ndev > 1 && max_blocks < a.rows) return -4;
  if (ipt <= 0) ipt = KC ? 8 : 4;
  int64_t bpr = single ? 1 : (a.n + int64_t(threads) * ipt - 1) / (int64_t(threads) * ipt);
  bpr = std::clamp<int64_t>(bpr, 1, max_bpr);
  int64_t ipb = (a.n + bpr - 1) / bpr;
  const int64_t quantum = int64_t(threads) * (KC ? 8 : 1);
  ipb = (ipb + quantum - 1) / quantum * quantum;
  a.items_per_block = int(ipb);
  a.blocks_per_row = int((a.n + ipb - 1) / ipb);
  gsweep_kernel<IdxT, RT, WT, KC, WM><<<unsigned(a.rows) * a.blocks_per_row, threads,
                                smem, stream>>>(a);
  return int(cudaGetLastError());
}

template <class IdxT, class RT, class WT, int WM>
int launch_gsweep_w(cudaStream_t s, const GSweepArgs& a, int ipt, int threads) {
  switch (a.k) {
    case 1: return launch_gsweep_k<IdxT, RT, WT, 1, WM>(s, a, ipt, threads);
    case 2: return launch_gsweep_k<IdxT, RT, WT, 2, WM>(s, a, ipt, threads);
    case 3: return launch_gsweep_k<IdxT, RT, WT, 3, WM>(s, a, ipt, threads);
    case 4: return launch_gsweep_k<IdxT, RT, WT, 4, WM>(s, a, ipt, threads);
    default: return -1;
  }
}

template <class IdxT, class RT, class WT>
int launch_gsweep(cudaStream_t s, const GSweepArgs& a, int ipt, int threads) {
  if (a.k > kGCache) return launch_gsweep_k<IdxT, RT, WT, 0, -1>(s, a, ipt, threads);
  if (a.wmode == 1) return launch_gsweep_w<IdxT, RT, WT, 1>(s, a, ipt, threads);
  if (a.wmode == 2) return launch_gsweep_w<IdxT, RT, WT, 2>(s, a, ipt, threads);
  return -1;
}

template <class IdxT>
int launch_gsweep_idx(cudaStream_t s, const GSweepArgs& a, int rb, int wb,
                      int ipt, int threads) {
  // without weights their type does not matter
  if (a.wmode == 0 && a.k <= kGCache) {
    if (rb == 4) return launch_gsweep_w<IdxT, float, float, 0>(s, a, ipt, threads);
    if (rb == 2) return launch_gsweep_w<IdxT, __half, float, 0>(s, a, ipt, threads);
    return -1;
  }
  if (rb == 4 && wb == 4) return launch_gsweep<IdxT, float, float>(s, a, ipt, threads);
  if (rb == 4 && wb == 2) return launch_gsweep<IdxT, float, __half>(s, a, ipt, threads);
  if (rb == 2 && wb == 4) return launch_gsweep<IdxT, __half, float>(s, a, ipt, threads);
  if (rb == 2 && wb == 2) return launch_gsweep<IdxT, __half, __half>(s, a, ipt, threads);
  return -1;
}

}  // namespace
}  // namespace histobart

extern "C" int histobart_gsweep(void* stream, const HistobartGSweepArgs* args,
                                int idx_bytes, int resid_bytes, int w_bytes,
                                int ipt, int threads) {
  histobart::ProfScope prof_scope("gsweep", stream);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (!args->wmode) w_bytes = 4;
  return histobart::timed(0, s, [&] {
    using namespace histobart;
    switch (idx_bytes) {
      case 1: return launch_gsweep_idx<uint8_t>(s, *args, resid_bytes, w_bytes, ipt, threads);
      case 2: return launch_gsweep_idx<uint16_t>(s, *args, resid_bytes, w_bytes, ipt, threads);
      case 4: return launch_gsweep_idx<uint32_t>(s, *args, resid_bytes, w_bytes, ipt, threads);
      default: return -1;
    }
  });
}

namespace histobart {
namespace {

// What the kernels of a sharded sweep talk through, see histobart_box.cuh.
struct Box {
  float* mem = nullptr;  // host: the flags, then the inbox shared without peer access
  size_t bytes = 0, flag_bytes = 0;
  int arrived = 0, done = 0, peer = -1;
  int ord[kBoxHeader];           // device ordinals
  uint64_t* inbox[kBoxHeader];   // device memory, lazily allocated
  size_t inbox_bytes[kBoxHeader];
  std::condition_variable ready;
  Box() {
    for (int i = 0; i < kBoxHeader; ++i) ord[i] = -1, inbox[i] = nullptr, inbox_bytes[i] = 0;
  }
};
using BoxKey = std::tuple<uint32_t, uint32_t, int, size_t>;
std::mutex box_mutex;
std::map<BoxKey, Box*> box_pending;         // waiting for devices to arrive
std::multimap<size_t, Box*> box_pool;       // free

// Whether the devices can write to the memory of each other; else, or with
// HISTOBART_NO_PEER set (for testing), they talk through host memory.
bool box_peers(const Box* box, int ndev) {
  if (std::getenv("HISTOBART_NO_PEER")) return false;
  for (int i = 0; i < ndev; ++i)
    for (int j = 0; j < ndev; ++j) {
      int can = 0;
      if (i != j && (cudaDeviceCanAccessPeer(&can, box->ord[i], box->ord[j]) !=
                         cudaSuccess || !can))
        return false;
    }
  return true;
}

// Join the box of the sweep `key` as device `dev`, with the inbox of
// `inbox_bytes` cleared on stream `s`, and wait for the other devices.
Box* box_acquire(const BoxKey& key, int ndev, int dev, size_t flag_bytes,
                 size_t inbox_bytes, cudaStream_t s) {
  int ord = 0;
  if (cudaGetDevice(&ord) != cudaSuccess) return nullptr;
  std::unique_lock<std::mutex> lock(box_mutex);
  Box* box = nullptr;
  auto it = box_pending.find(key);
  if (it != box_pending.end()) {
    box = it->second;
  } else {
    const size_t bytes = std::get<3>(key);
    auto free_it = box_pool.find(bytes);
    if (free_it != box_pool.end()) {
      box = free_it->second;
      box_pool.erase(free_it);
    } else {
      void* p = nullptr;
      if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) !=
          cudaSuccess)
        return nullptr;
      box = new Box;
      box->mem = static_cast<float*>(p);
      box->bytes = bytes;
    }
    std::memset(box->mem, 0, bytes);
    box->arrived = box->done = 0;
    box->peer = -1;
    box->flag_bytes = flag_bytes;
    box_pending.emplace(key, box);
  }
  if (box->ord[dev] != ord || box->inbox_bytes[dev] != inbox_bytes) {
    if (box->inbox[dev]) {
      cudaSetDevice(box->ord[dev]);
      cudaFree(box->inbox[dev]);
      cudaSetDevice(ord);
      box->inbox[dev] = nullptr;
    }
    box->ord[dev] = ord;
  }
  if (!box->inbox[dev]) {
    void* p = nullptr;
    if (cudaMalloc(&p, inbox_bytes) == cudaSuccess) {
      box->inbox[dev] = static_cast<uint64_t*>(p);
      box->inbox_bytes[dev] = inbox_bytes;
    }
  }
  bool ok = box->inbox[dev] != nullptr;
  if (ok) {
    lock.unlock();
    ok = cudaMemsetAsync(box->inbox[dev], 0, inbox_bytes, s) == cudaSuccess &&
         cudaStreamSynchronize(s) == cudaSuccess;
    lock.lock();
  }
  if (!ok) box->peer = 0;
  if (++box->arrived == ndev) {
    box_pending.erase(key);
    if (box->peer < 0) box->peer = box_peers(box, ndev);
    box->ready.notify_all();
  } else if (!box->ready.wait_for(lock, std::chrono::seconds(600),
                                  [&] { return box->arrived >= ndev; })) {
    return nullptr;
  }
  if (box->peer) {
    lock.unlock();
    for (int e = 0; e < ndev; ++e) {
      if (e == dev) continue;
      const cudaError_t err = cudaDeviceEnablePeerAccess(box->ord[e], 0);
      if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return nullptr;
      }
    }
    cudaGetLastError();
  }
  return box;
}

void box_release(Box* box, int ndev) {
  std::lock_guard<std::mutex> lock(box_mutex);
  if (++box->done == ndev) box_pool.emplace(box->bytes, box);
}

}  // namespace
}  // namespace histobart

namespace histobart {
namespace {

// Run `launch(args)` on one of the devices of a sharded sweep, see
// histobart_gsweep_shard.
template <class Args, class Launch>
int run_sharded(cudaStream_t s, const Args& args, int size, int ndev,
                const int32_t* dev, const uint32_t* key, Launch launch) {
  if (ndev <= 1) return launch(args);
  if (ndev >= kBoxHeader) return -5;
  uint32_t hkey[2];
  int32_t hdev;
  cudaError_t err = cudaMemcpyAsync(hkey, key, sizeof(hkey), cudaMemcpyDeviceToHost, s);
  if (err != cudaSuccess) return int(err);
  err = cudaMemcpyAsync(&hdev, dev, sizeof(hdev), cudaMemcpyDeviceToHost, s);
  if (err != cudaSuccess) return int(err);
  err = cudaStreamSynchronize(s);
  if (err != cudaSuccess) return int(err);
  if (hdev < 0 || hdev >= ndev) return -5;

  Args a = args;
  a.ndev = ndev;
  a.dev = hdev;
  a.box_stride = kBoxHeader;
  const size_t rows = size_t(std::max(a.rows, 1));
  const size_t flag_bytes = sizeof(float) * rows * kBoxHeader;
  const size_t inbox_bytes = sizeof(uint64_t) * rows * 2 * ndev * size;
  Box* box = box_acquire(BoxKey(hkey[0], hkey[1], ndev, flag_bytes + inbox_bytes),
                         ndev, hdev, flag_bytes, inbox_bytes, s);
  if (!box) return -6;
  a.box = box->mem;
  for (int e = 0; e < ndev; ++e)
    a.inbox[e] = box->peer ? box->inbox[e]
                           : reinterpret_cast<uint64_t*>(
                                 reinterpret_cast<char*>(box->mem) + flag_bytes);
  a.relay = box->peer ? nullptr : box->inbox[hdev];
  if (!box->peer && !a.relay) {
    box_release(box, ndev);
    return -6;
  }
  auto flag = [&](int row) {
    return reinterpret_cast<volatile uint32_t*>(box->mem + size_t(row) * a.box_stride);
  };
  int status = launch(a);
  if (status)  // release the other devices
    for (int row = 0; row < a.rows; ++row) flag(row)[ndev] = 1;
  err = cudaStreamSynchronize(s);
  if (!status && err != cudaSuccess) status = int(err);
  for (int row = 0; row < a.rows && !status; ++row)
    if (flag(row)[ndev]) status = -7;
  box_release(box, ndev);
  return status;
}

}  // namespace
}  // namespace histobart

extern "C" int histobart_gsweep_shard(void* stream, const HistobartGSweepArgs* args,
                                      int idx_bytes, int resid_bytes, int w_bytes,
                                      int ipt, int threads, int ndev,
                                      const int32_t* dev, const uint32_t* key) {
  histobart::ProfScope prof_scope("gsweep_shard", stream);
  return histobart::run_sharded(
      static_cast<cudaStream_t>(stream), *args, args->leaves * args->k, ndev, dev, key,
      [&](const HistobartGSweepArgs& a) {
        return histobart_gsweep(stream, &a, idx_bytes, resid_bytes, w_bytes, ipt, threads);
      });
}

extern "C" int histobart_sweep_shard(void* stream, const HistobartSweepArgs* args,
                                     int idx_bytes, int mode, int ipt, int threads,
                                     int ndev, const int32_t* dev,
                                     const uint32_t* key) {
  histobart::ProfScope prof_scope("sweep_shard", stream);
  if (args->fused) return -5;
  return histobart::run_sharded(
      static_cast<cudaStream_t>(stream), *args, args->leaves, ndev, dev, key,
      [&](const HistobartSweepArgs& a) {
        return histobart_sweep(stream, &a, idx_bytes, 1, mode, ipt, threads);
      });
}

namespace histobart {
namespace {

constexpr int kDataThreads = 256;
constexpr int kDataItemsPerThread = 64;

template <class A>
void data_grid(A& a) {
  const int64_t ipb = int64_t(kDataThreads) * kDataItemsPerThread;
  a.items_per_block = int(ipb);
  a.blocks_per_row = int((a.n + ipb - 1) / ipb);
}

}  // namespace
}  // namespace histobart

extern "C" int histobart_pre(void* stream, const HistobartDataArgs* args,
                             int resid_bytes) {
  histobart::ProfScope prof_scope("pre", stream);
  using namespace histobart;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  DataArgs a = *args;
  cudaError_t err =
      cudaMemsetAsync(a.ms, 0, sizeof(float) * size_t(a.rows) * a.k, s);
  if (err != cudaSuccess) return int(err);
  if (a.rows == 0 || a.n == 0) return 0;
  data_grid(a);
  const unsigned grid = unsigned(a.rows) * a.blocks_per_row;
  if (resid_bytes == 4)
    pre_kernel<float><<<grid, kDataThreads, 0, s>>>(a);
  else if (resid_bytes == 2)
    pre_kernel<__half><<<grid, kDataThreads, 0, s>>>(a);
  else
    return -1;
  return int(cudaGetLastError());
}

extern "C" int histobart_cov(void* stream, const HistobartCovArgs* args,
                             int resid_bytes) {
  histobart::ProfScope prof_scope("cov", stream);
  using namespace histobart;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  CovArgs a = *args;
  const size_t size = size_t(a.rows) * a.k * (a.full ? a.k : 1);
  cudaError_t err = cudaMemsetAsync(a.out, 0, sizeof(float) * size, s);
  if (err != cudaSuccess) return int(err);
  if (a.rows == 0 || a.n == 0) return 0;
  data_grid(a);
  const unsigned grid = unsigned(a.rows) * a.blocks_per_row;
  if (resid_bytes == 4)
    cov_kernel<float><<<grid, kDataThreads, 0, s>>>(a);
  else if (resid_bytes == 2)
    cov_kernel<__half><<<grid, kDataThreads, 0, s>>>(a);
  else
    return -1;
  return int(cudaGetLastError());
}

extern "C" int histobart_propose(void* stream, const HistobartProposeArgs* args) {
  histobart::ProfScope prof_scope("propose", stream);
  using namespace histobart;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const int64_t total = int64_t(args->rows) * args->trees;
  if (total == 0) return 0;
  if (args->leaves > (int64_t(1) << (kMaxDepth - 1))) return -4;
  const size_t bytes = size_t(total) * args->leaves * args->var_bytes;
  if (int e = histobart_copy(stream, args->var_out, args->var_tree, bytes)) return e;
  const int threads = 128;
  if (args->log_s) {
    const int64_t items = int64_t(args->rows) * args->trows;
    table_kernel<<<unsigned((items + threads - 1) / threads), threads, 0, s>>>(*args);
  }
  propose_kernel<<<unsigned((total + threads - 1) / threads), threads, 0, s>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int histobart_terms(void* stream, const HistobartTermsArgs* args) {
  histobart::ProfScope prof_scope("terms", stream);
  using namespace histobart;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const HistobartTermsArgs& a = *args;
  const int64_t total = int64_t(a.rows) * a.trees;
  if (total == 0) return 0;
  const int threads = 128;
  const unsigned blocks = unsigned((total + threads - 1) / threads);

  // scan order: jax's shuffle, then the trees in use first
  uint32_t* cur = a.order;
  uint32_t* other = a.scratch;
  order_init_kernel<<<blocks, threads, 0, s>>>(cur, a.rows, a.trees);
  if (a.random_scan) {
    const double ln32 = std::log(4294967295.0);
    const int rounds = int(std::ceil(3 * std::log(double(a.trees > 1 ? a.trees : 1)) / ln32));
    for (int r = 0; r <= rounds; ++r) {
      order_sort_kernel<<<blocks, threads, 0, s>>>(cur, other, a.key, a.used, a.rows,
                                                    a.trees, r < rounds ? r : -1);
      std::swap(cur, other);
    }
    if (cur != a.order) {
      if (int e = histobart_copy(stream, a.order, cur, sizeof(uint32_t) * total)) return e;
    }
  }
  order_pos_kernel<<<blocks, threads, 0, s>>>(a.order, a.scratch, a.rows, a.trees);

  terms_tree_kernel<<<blocks, threads, 0, s>>>(a);
  const int64_t items = total * (a.leaves + 2);
  terms_leaf_kernel<<<unsigned((items + threads - 1) / threads), threads, 0, s>>>(a);
  terms_like_kernel<<<blocks, threads, 0, s>>>(a);
  return int(cudaGetLastError());
}

extern "C" int histobart_finish(void* stream, const HistobartFinishArgs* args) {
  histobart::ProfScope prof_scope("finish", stream);
  using namespace histobart;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const int64_t total = int64_t(args->rows) * args->trees;
  if (total == 0) return 0;
  const int threads = 128;
  finish_kernel<<<unsigned((total + threads - 1) / threads), threads, 0, s>>>(*args);
  finish_count_kernel<<<unsigned((args->rows + threads - 1) / threads), threads, 0, s>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int histobart_wishart(void* stream, const HistobartWishartArgs* args) {
  histobart::ProfScope prof_scope("wishart", stream);
  using namespace histobart;
  if (args->rows == 0) return 0;
  const int threads = 32;
  wishart_kernel<<<unsigned((args->rows + threads - 1) / threads), threads, 0,
                   static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int histobart_sparse(void* stream, const HistobartSparseArgs* args) {
  histobart::ProfScope prof_scope("sparse", stream);
  using namespace histobart;
  const HistobartSparseArgs& a = *args;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (a.rows == 0 || a.p == 0) return 0;
  if (a.num_top > 32) return -4;
  const int threads = 128;
  auto blocks = [&](int64_t items) { return unsigned((items + threads - 1) / threads); };
  const int64_t chains = a.rows, trees = chains * a.trees;
  sparse_init_kernel<<<blocks(chains * a.p), threads, 0, s>>>(a);
  if (trees) sparse_hist_kernel<<<blocks(trees * a.leaves), threads, 0, s>>>(a);
  sparse_prep_kernel<<<unsigned(chains), kSparseThreads, 0, s>>>(a);
  if (a.augment && trees) {
    sparse_tree_kernel<<<blocks(trees), threads, 0, s>>>(a);
    sparse_mass_kernel<<<blocks(trees * (a.leaves / 2)), threads, 0, s>>>(a);
  }
  sparse_s_kernel<<<blocks(chains * a.p), threads, 0, s>>>(a);
  if (a.has_theta) sparse_theta_kernel<<<unsigned(chains), kSparseThreads, 0, s>>>(a);
  return int(cudaGetLastError());
}

extern "C" int histobart_scatter(void* stream, const HistobartScatterArgs* args) {
  histobart::ProfScope prof_scope("scatter", stream);
  using namespace histobart;
  const int64_t items = int64_t(args->rows) * (args->k * args->k + 1);
  if (items == 0) return 0;
  const int threads = 32;
  scatter_kernel<<<unsigned((items + threads - 1) / threads), threads, 0,
                   static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}

extern "C" void histobart_profile(double* seconds, int64_t* calls, int reset) {
  for (int k = 0; k < 2; ++k) {
    seconds[k] = histobart::g_seconds[k];
    calls[k] = histobart::g_calls[k];
    if (reset) histobart::g_seconds[k] = 0.0, histobart::g_calls[k] = 0;
  }
}

extern "C" int histobart_grow(void* stream, const HistobartGrowArgs* args, int idx_bytes,
                   int x_bytes, int ipt) {
  histobart::ProfScope prof_scope("grow", stream);
  auto s = static_cast<cudaStream_t>(stream);
  return histobart::timed(1, s, [&] {
    switch (idx_bytes) {
      case 1: return histobart::launch_grow_x<uint8_t>(s, *args, x_bytes, ipt);
      case 2: return histobart::launch_grow_x<uint16_t>(s, *args, x_bytes, ipt);
      case 4: return histobart::launch_grow_x<uint32_t>(s, *args, x_bytes, ipt);
    }
    return -1;
  });
}

extern "C" int histobart_copy(void* stream, void* dst, const void* src, size_t bytes) {
  histobart::ProfScope prof_scope("copy", stream);
  if (dst == src || !bytes) return 0;
  return int(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                             static_cast<cudaStream_t>(stream)));
}

// Print to stderr the time per launcher accumulated under HISTOBART_PROFILE.
extern "C" void histobart_profile_dump(int reset) {
  std::lock_guard<std::mutex> lock(histobart::g_prof_mutex);
  for (const auto& [name, e] : histobart::prof_table())
    std::fprintf(stderr, "HBPROF %s calls=%lld ms_per_call=%.4f\n", name.c_str(),
                 (long long)e.calls, e.calls ? 1e3 * e.seconds / e.calls : 0.0);
  if (reset) histobart::prof_table().clear();
}
