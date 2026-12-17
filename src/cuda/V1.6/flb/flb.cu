// FLB host-side API: workspace, parameter derivation, kernel launches.
#include "flb.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "flb_kernels.cuh"

struct flb_workspace {
  uint32_t* d_loc = nullptr;  // per-warp byte counts
  uint32_t* d_glob = nullptr; // per-warp inclusive prefix
  int* d_flag = nullptr;      // per-warp state, epoch-tagged
  float* d_mm = nullptr;      // min/max partial results
  void* h_pin = nullptr;      // pinned host scratch (size readback, min/max partials)
  uint64_t* h_total = nullptr; // host-mapped word the kernel writes the stream size into (zero-copy readback)
  uint64_t* d_total = nullptr; // device view of h_total; null if mapped host memory is unavailable
  const uint8_t* last_stream = nullptr; // stream buffer of the most recent launch: the one h_total describes
  size_t max_warps = 0;
  int epoch = 0;
};

static const int kMinMaxBlocks = 512;

static size_t num_blocks(size_t ny, size_t nx) { return ((ny + 7) / 8) * ((nx + 7) / 8); }

flb_workspace* flb_create(size_t max_ny, size_t max_nx) {
  flb_workspace* ws = new flb_workspace();
  ws->max_warps = (num_blocks(max_ny, max_nx) + 31) / 32 + 1; // enough for bpt = 1
  const size_t n = ws->max_warps;
  bool ok = cudaMalloc(&ws->d_loc, n * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(&ws->d_glob, n * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(&ws->d_flag, n * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&ws->d_mm, 2 * kMinMaxBlocks * sizeof(float)) == cudaSuccess &&
            cudaMallocHost(&ws->h_pin, 2 * kMinMaxBlocks * sizeof(float)) == cudaSuccess;
  if (ok) ok = cudaMemset(ws->d_flag, 0, n * sizeof(int)) == cudaSuccess;
  if (ok) {
    // Optional: one page of mapped pinned memory so that reading the size back is a plain host load.
    void* hp = nullptr;
    void* dp = nullptr;
    if (cudaHostAlloc(&hp, 64, cudaHostAllocMapped) == cudaSuccess) {
      if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp) {
        ws->h_total = (uint64_t*)hp;
        ws->d_total = (uint64_t*)dp;
      } else {
        cudaFreeHost(hp);
      }
    }
    cudaGetLastError(); // a failed optional allocation must not poison later error checks
  }
  if (!ok) {
    flb_destroy(ws);
    return nullptr;
  }
  return ws;
}

void flb_destroy(flb_workspace* ws) {
  if (!ws) return;
  cudaFree(ws->d_loc);
  cudaFree(ws->d_glob);
  cudaFree(ws->d_flag);
  cudaFree(ws->d_mm);
  if (ws->h_pin) cudaFreeHost(ws->h_pin);
  if (ws->h_total) cudaFreeHost(ws->h_total);
  delete ws;
}

size_t flb_max_stream_bytes(size_t ny, size_t nx) {
  const size_t nblk = num_blocks(ny, nx);
  return FLB_HEADER_BYTES + ((nblk + 3) & ~(size_t)3) + 256 * nblk + 32;
}

// With s = step, r = fl(1/s), q = rint(fl(x*r)), y = fl(q*s):
//   |y - x| <= s/2 + |x| * (2^-23 + 2^-24) (+ lower-order terms)  =  s/2 + 3 * |x| * 2^-24.
// So the half step is the requested bound minus that margin (evaluated at max|x|), and the kernel
// re-checks every element anyway: a wrong max_abs can cost compression ratio, never correctness.
flb_quant flb_make_quant(double eb, double max_abs) {
  // All zero = lossless mode: a block of zeros (of either sign; -0.0f comes back as +0.0f) stays an all-zero
  // block, every other block is stored verbatim. The FaCTz-B level path never uses this mode.
  flb_quant p = {0.0f, 0.0f, 0.0f};
  if (!(eb > 0.0) || !std::isfinite(eb)) return p;
  const double margin = (max_abs >= 0.0 && std::isfinite(max_abs)) ? 3.0 * max_abs * 0x1p-24 : 0.0;
  double half = eb * (1.0 - 0x1p-20) - 1.001 * margin;
  if (half < 0.125 * eb) half = 0.125 * eb; // bound too tight for float32 at this magnitude: the check decides per block
  float step = (float)(2.0 * half);
  if ((double)step > 2.0 * half) step = std::nextafterf(step, 0.0f);
  const double ebd = eb * (1.0 - 0x1p-22); // float evaluation of |y - x| is within 2^-23 relative of the true value
  float ebf = (float)ebd;
  if ((double)ebf > ebd) ebf = std::nextafterf(ebf, 0.0f);
  if (!(step > 0.0f) || !std::isfinite(1.0f / step)) return p;
  p.step = step;
  p.recip = 1.0f / step;
  p.ebf = ebf;
  return p;
}

// Host-side twin of flbk::level_quant.
flb_quant flb_level_quant(uint32_t level) {
  const int e = 2 * (int)(level < FLB_MAX_LEVEL ? level : FLB_MAX_LEVEL) - 19;
  flb_quant p;
  p.step = std::ldexp(1.0f, e);
  p.recip = std::ldexp(1.0f, -e);
  p.ebf = std::ldexp(1.0f, e - 1);
  return p;
}

static const flb_levels kNoLevels = {nullptr, 0u, 0u};

static int next_epoch(flb_workspace* ws) {
  if (ws->epoch > 0x3fffff00) { // wrap long before overflow
    cudaMemset(ws->d_flag, 0, ws->max_warps * sizeof(int));
    ws->epoch = 0;
  }
  const int ep = ws->epoch;
  ws->epoch += 2;
  return ep;
}

static bool vec_ok(const void* p, size_t nx) { return (nx % 4 == 0) && (((uintptr_t)p) % 16 == 0); }

template <int BPT>
static void launch_c(bool vec, int grid, cudaStream_t s, const float* d_in, uint8_t* d_out, flb_workspace* ws, int ep,
                     const flb_header& h, const flb_quant& qp, const flb_quant* pb, const flb_levels& lv) {
  if (vec)
    flbk::compress_kernel<BPT, true><<<grid, 32 * FLB_WPB, 0, s>>>(d_in, d_out, ws->d_loc, ws->d_glob, ws->d_flag, ep, h, qp, pb, lv, ws->d_total);
  else
    flbk::compress_kernel<BPT, false><<<grid, 32 * FLB_WPB, 0, s>>>(d_in, d_out, ws->d_loc, ws->d_glob, ws->d_flag, ep, h, qp, pb, lv, ws->d_total);
}

template <int BPT>
static void launch_d(bool vec, int grid, cudaStream_t s, float* d_out, const uint8_t* d_in, flb_workspace* ws, int ep,
                     const flb_header& h, const flb_quant* pb, const flb_levels& lv) {
  if (vec)
    flbk::decompress_kernel<BPT, true><<<grid, 32 * FLB_WPB, 0, s>>>(d_out, d_in, ws->d_loc, ws->d_glob, ws->d_flag, ep, h.nx,
                                                          h.ny, h.step, pb, lv);
  else
    flbk::decompress_kernel<BPT, false><<<grid, 32 * FLB_WPB, 0, s>>>(d_out, d_in, ws->d_loc, ws->d_glob, ws->d_flag, ep, h.nx,
                                                           h.ny, h.step, pb, lv);
}

// CUDA blocks needed: each holds FLB_WPB warps, each warp 32 threads, each thread bpt data blocks.
static int grid_size(size_t nblk, int bpt) {
  const size_t per = 32 * (size_t)bpt * FLB_WPB;
  return (int)((nblk + per - 1) / per);
}

static bool valid_bpt(int bpt) { return bpt == 1 || bpt == 2 || bpt == 4 || bpt == 8 || bpt == 16; }

// The tile grid of `levels` must cover the field: tiles of (8 << tile_shift)^2 values, tiles_x per row.
static bool levels_ok(const flb_levels* lv, size_t nx) {
  if (!lv) return true;
  if (!lv->d_level || lv->tile_shift > 2u) return false;
  const size_t tile = (size_t)8 << lv->tile_shift;
  return lv->tiles_x == (nx + tile - 1) / tile;
}

int flb_compress_launch(flb_workspace* ws, const float* d_in, size_t ny, size_t nx, double eb, double max_abs,
                        uint8_t* d_stream, int bpt, cudaStream_t stream, const flb_quant* d_per_block,
                        const flb_levels* levels) {
  if (!ws || !d_in || !d_stream || ny == 0 || nx == 0) return 1;
  if ((levels && d_per_block) || !levels_ok(levels, nx)) return 6;
  if (bpt == 0) bpt = FLB_DEFAULT_BPT;
  if (!valid_bpt(bpt)) return 2;
  const size_t nblk = num_blocks(ny, nx);
  if (flb_max_stream_bytes(ny, nx) > 0xffffffffull) return 3; // offsets are 32-bit
  const int grid = grid_size(nblk, bpt);
  if ((size_t)grid > ws->max_warps) return 4;

  flb_header h;
  memset(&h, 0, sizeof(h));
  h.magic = FLB_MAGIC;
  h.version = FLB_VERSION;
  h.block_log2 = 3;
  h.bpt = (uint8_t)bpt;
  h.nx = (uint32_t)nx;
  h.ny = (uint32_t)ny;
  h.eb = eb;
  h.flags = d_per_block ? FLB_FLAG_PER_BLOCK : (levels ? FLB_FLAG_LEVELS : 0u);
  const flb_levels lv = levels ? *levels : kNoLevels;
  const flb_quant qp = flb_make_quant(eb, max_abs);
  h.step = qp.step;

  const int ep = next_epoch(ws);
  const bool vec = vec_ok(d_in, nx);
  ws->last_stream = d_stream;
  switch (bpt) {
    case 1: launch_c<1>(vec, grid, stream, d_in, d_stream, ws, ep, h, qp, d_per_block, lv); break;
    case 2: launch_c<2>(vec, grid, stream, d_in, d_stream, ws, ep, h, qp, d_per_block, lv); break;
    case 4: launch_c<4>(vec, grid, stream, d_in, d_stream, ws, ep, h, qp, d_per_block, lv); break;
    case 8: launch_c<8>(vec, grid, stream, d_in, d_stream, ws, ep, h, qp, d_per_block, lv); break;
    default: launch_c<16>(vec, grid, stream, d_in, d_stream, ws, ep, h, qp, d_per_block, lv); break;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

// The only CPU round trip of a compression: 8 bytes holding the stream size. With mapped host memory the
// kernel has already written them where the host can read them, so this is just a stream synchronize.
// The mapped word belongs to the most recent launch on this workspace; for any other stream buffer
// (two launches before the first finish) the size is copied from that stream's own header.
size_t flb_compress_finish(flb_workspace* ws, const uint8_t* d_stream, cudaStream_t stream) {
  if (!ws || !d_stream) return 0;
  if (ws->d_total && d_stream == ws->last_stream) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) return 0;
    return (size_t)*ws->h_total;
  }
  if (cudaMemcpyAsync(ws->h_pin, d_stream + 32, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return 0;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return 0;
  uint64_t total;
  memcpy(&total, ws->h_pin, sizeof(total));
  return (size_t)total;
}

size_t flb_compress(flb_workspace* ws, const float* d_in, size_t ny, size_t nx, double eb, double max_abs,
                    uint8_t* d_stream, int bpt, cudaStream_t stream, const flb_quant* d_per_block,
                    const flb_levels* levels) {
  if (flb_compress_launch(ws, d_in, ny, nx, eb, max_abs, d_stream, bpt, stream, d_per_block, levels) != 0) return 0;
  return flb_compress_finish(ws, d_stream, stream);
}

int flb_read_header(const uint8_t* d_stream, flb_header* h) {
  if (cudaMemcpy(h, d_stream, sizeof(flb_header), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  if (h->magic != FLB_MAGIC || h->version != FLB_VERSION || h->block_log2 != 3 || !valid_bpt(h->bpt)) return 2;
  if (h->nx == 0 || h->ny == 0) return 3;
  return 0;
}

int flb_decompress(flb_workspace* ws, const uint8_t* d_stream, const flb_header& h, float* d_out, cudaStream_t stream,
                   const flb_quant* d_per_block, const flb_levels* levels) {
  if (!ws || !d_stream || !d_out) return 1;
  if (h.magic != FLB_MAGIC || !valid_bpt(h.bpt)) return 2;
  if (((h.flags & FLB_FLAG_PER_BLOCK) != 0u) != (d_per_block != nullptr)) return 4;
  if (((h.flags & FLB_FLAG_LEVELS) != 0u) != (levels != nullptr) || !levels_ok(levels, h.nx)) return 6;
  const flb_levels lv = levels ? *levels : kNoLevels;
  const size_t nblk = num_blocks(h.ny, h.nx);
  const int grid = grid_size(nblk, h.bpt);
  if ((size_t)grid > ws->max_warps) return 3;
  const int ep = next_epoch(ws);
  const bool vec = vec_ok(d_out, h.nx);
  switch (h.bpt) {
    case 1: launch_d<1>(vec, grid, stream, d_out, d_stream, ws, ep, h, d_per_block, lv); break;
    case 2: launch_d<2>(vec, grid, stream, d_out, d_stream, ws, ep, h, d_per_block, lv); break;
    case 4: launch_d<4>(vec, grid, stream, d_out, d_stream, ws, ep, h, d_per_block, lv); break;
    case 8: launch_d<8>(vec, grid, stream, d_out, d_stream, ws, ep, h, d_per_block, lv); break;
    default: launch_d<16>(vec, grid, stream, d_out, d_stream, ws, ep, h, d_per_block, lv); break;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

void flb_minmax(flb_workspace* ws, const float* d_in, size_t n, float* mn, float* mx, cudaStream_t stream) {
  flbk::minmax_kernel<<<kMinMaxBlocks, 256, 0, stream>>>(d_in, n, ws->d_mm);
  cudaMemcpyAsync(ws->h_pin, ws->d_mm, 2 * kMinMaxBlocks * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  const float* p = (const float*)ws->h_pin;
  float a = INFINITY, b = -INFINITY;
  for (int i = 0; i < kMinMaxBlocks; ++i) {
    a = fminf(a, p[2 * i]);
    b = fmaxf(b, p[2 * i + 1]);
  }
  *mn = a;
  *mx = b;
}

int flb_stream_stats(const uint8_t* d_stream, const flb_header& h, flb_stats* st) {
  const size_t nblk = num_blocks(h.ny, h.nx);
  std::vector<uint8_t> rates(nblk);
  if (cudaMemcpy(rates.data(), d_stream + FLB_HEADER_BYTES, nblk, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  memset(st, 0, sizeof(*st));
  st->blocks = nblk;
  uint64_t wsum = 0, wcnt = 0;
  for (size_t i = 0; i < nblk; ++i) {
    const uint32_t r = rates[i], w = r & 31u;
    if (w == FLB_RAW) { st->raw_blocks++; continue; }
    if (r == 0) st->zero_blocks++;
    if (r & 0x80u) { st->anchor_blocks++; if (w == 0) st->anchor_only_blocks++; }
    wsum += w;
    wcnt++;
  }
  st->mean_width = wcnt ? (double)wsum / (double)wcnt : 0.0;
  return 0;
}
