// FLB: single-kernel, error-bounded, fixed-length compressor for 2D float32 fields on the GPU.
// Public API. Every pointer named d_* is a device pointer; nothing here touches files.
//
// Vendored into FaCTz-B V1.6 from the stand-alone FLB compressor. The only functional addition is the
// `flb_levels` entry point: the bound of a block comes from FaCTz-B's one-byte error-bound level of the
// tile that contains it, so the encoder needs no table besides the tile levels that V1.5 already stores.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include "flb_format.h"

#ifndef FLB_DEFAULT_BPT
#define FLB_DEFAULT_BPT 1 /* data blocks per GPU thread; one of 1, 2, 4, 8, 16 */
#endif

struct flb_workspace; // opaque: three small device arrays for the in-kernel prefix sum + a pinned readback buffer

// Quantization parameters of one block. The uniform path uses one value for the whole field;
// a device array of these (one per 8x8 block, raster block order) is the per-block entry point.
struct flb_quant {
  float step;  // y = q * step
  float recip; // q = round_to_nearest_even(x * recip)
  float ebf;   // a block is accepted only if |y - x| <= ebf for all of its elements (float arithmetic)
};

// Error-bound levels of FaCTz-B: one byte per tile of (8 << tile_shift) x (8 << tile_shift) values, raster
// tile order. A block inside a tile with level L is coded with the absolute bound 4^L * 2^-20 = 2^(2L - 20):
// the step is 2^(2L - 19), so step, reciprocal and bound are exact powers of two (L is clamped to 72).
struct flb_levels {
  const uint8_t* d_level; // device array: tiles_y * tiles_x bytes
  uint32_t tile_shift;    // log2(tile size / 8): 0 = 8x8 tiles, 1 = 16x16, 2 = 32x32
  uint32_t tiles_x;       // tiles per row = ceil(nx / tile size)
};

// Quantization parameters of bound level L (the host-side twin of the expression the kernels use).
flb_quant flb_level_quant(uint32_t level);

// Create / destroy the workspace. It is sized for fields up to max_ny x max_nx and reused by every call.
flb_workspace* flb_create(size_t max_ny, size_t max_nx);
void flb_destroy(flb_workspace* ws);

// Upper bound of the stream size for an ny x nx field (every block verbatim), plus read slack.
size_t flb_max_stream_bytes(size_t ny, size_t nx);

// Quantization parameters that keep the true error within `eb` for values up to `max_abs`
// (pass max_abs < 0 if unknown: the bound still holds, more blocks may be stored verbatim).
flb_quant flb_make_quant(double eb, double max_abs);

// Compress ny x nx floats at d_in into d_stream (capacity >= flb_max_stream_bytes(ny, nx), 16-byte aligned).
// Launches one kernel and reads the 8-byte size back; no allocation. Returns the stream size in bytes, 0 on error.
// bpt = 0 selects FLB_DEFAULT_BPT. d_per_block (optional): one flb_quant per block; `eb`/`max_abs` are then
// only recorded in the header and the decoder must be given the same table. levels (optional, instead of
// d_per_block): per-tile bound levels, see flb_levels; the decoder must be given the same levels.
size_t flb_compress(flb_workspace* ws, const float* d_in, size_t ny, size_t nx, double eb, double max_abs,
                    uint8_t* d_stream, int bpt = 0, cudaStream_t stream = 0, const flb_quant* d_per_block = nullptr,
                    const flb_levels* levels = nullptr);

// The two halves of flb_compress, for callers that want to time the kernel alone:
// flb_compress_launch returns right after launching the kernel, flb_compress_finish reads the size back.
// A workspace must not be used by two kernels that can run at the same time (launches on different CUDA
// streams need different workspaces). Several launches on one CUDA stream may share a workspace; each
// flb_compress_finish must then be given the stream buffer of the launch it belongs to.
int flb_compress_launch(flb_workspace* ws, const float* d_in, size_t ny, size_t nx, double eb, double max_abs,
                        uint8_t* d_stream, int bpt = 0, cudaStream_t stream = 0, const flb_quant* d_per_block = nullptr,
                        const flb_levels* levels = nullptr);
size_t flb_compress_finish(flb_workspace* ws, const uint8_t* d_stream, cudaStream_t stream = 0);

// Copy the 48-byte header to the host and validate it. Returns 0 on success.
int flb_read_header(const uint8_t* d_stream, flb_header* h);

// Decompress into d_out (h.ny * h.nx floats). Asynchronous: returns after launching one kernel on `stream`.
// The stream buffer must be readable 16 bytes past h.total_bytes. Returns 0 on success.
int flb_decompress(flb_workspace* ws, const uint8_t* d_stream, const flb_header& h, float* d_out,
                   cudaStream_t stream = 0, const flb_quant* d_per_block = nullptr, const flb_levels* levels = nullptr);

// Min and max of n floats on the GPU (NaNs are ignored). Synchronous.
void flb_minmax(flb_workspace* ws, const float* d_in, size_t n, float* mn, float* mx, cudaStream_t stream = 0);

// Block statistics of a stream (copies the rate bytes to the host; not part of any timed path).
struct flb_stats {
  uint64_t blocks, zero_blocks, anchor_only_blocks, anchor_blocks, raw_blocks;
  double mean_width; // mean W over blocks that are not verbatim
};
int flb_stream_stats(const uint8_t* d_stream, const flb_header& h, flb_stats* st);
