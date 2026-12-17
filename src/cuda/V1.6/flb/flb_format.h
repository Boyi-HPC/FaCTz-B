// FLB stream format (version 1). All fields little-endian.
//
//   [ header: 48 bytes ]
//   [ rate bytes: one per 8x8 block, raster block order, padded to a multiple of 4 bytes ]
//   [ payload: variable; blocks are grouped by the GPU thread that encodes them (see below) ]
//
// Rate byte of one block (W = bit width, A = anchor mode, NB = anchor bytes):
//   bits 0-4  W   0..30 = bits per packed value, 31 = block stored verbatim (256 bytes)
//   bits 5-6  NB-1 (only meaningful when A = 1)
//   bit  7    A   1 = the first element of the block is stored separately in NB bytes
//
//   A=0 W=0      all 64 quantized residuals are zero            ->  0 bytes
//   A=0 W=1..30  8 rows, each row = 8 zigzag residuals x W bits  ->  8*W bytes
//   A=1 W=0      only the first element is non-zero              ->  NB bytes (zigzag of the element)
//   A=1 W=1..30  NB bytes (magnitude of the first element), then 8 rows as above; the first
//                slot of row 0 holds the sign of the first element ->  NB + 8*W bytes
//   W=31         64 floats verbatim (error-bound check failed, non-finite input, or overflow)
//
// Payload order: the encoder's threads are numbered in warps of 32 and each thread owns `bpt` data
// blocks: thread `lane` of warp `w` (counted over the whole grid) owns blocks (w*bpt + j)*32 + lane,
// j = 0..bpt-1. The payload is the concatenation, over warps, then lanes, then j, of the block
// payloads. `bpt` is stored in the header so that any decoder can reproduce the order; how many warps
// the encoder puts into one CUDA block does not change it.
#pragma once
#include <cstdint>

#define FLB_MAGIC 0x31424C46u /* "FLB1" */
#define FLB_VERSION 1
#define FLB_HEADER_BYTES 48u
#define FLB_RAW 31u
#define FLB_FLAG_PER_BLOCK 1u
#define FLB_FLAG_LEVELS 2u
#define FLB_MAX_LEVEL 72u

struct flb_header {
  uint32_t magic;       // FLB_MAGIC
  uint16_t version;     // FLB_VERSION
  uint8_t block_log2;   // 3 (8x8 blocks)
  uint8_t bpt;          // data blocks per GPU thread used by the encoder (payload order)
  uint32_t nx, ny;      // field size; nx is the fastest-varying dimension
  float step;           // reconstruction is q * step (uniform mode)
  uint32_t flags;       // FLB_FLAG_PER_BLOCK: quantization parameters come from an external per-block table;
                        // FLB_FLAG_LEVELS: they come from external per-tile bound levels (FaCTz-B)
  double eb;            // absolute error bound requested by the user
  uint64_t total_bytes; // size of the whole stream, header included
  uint64_t reserved;
};

#ifdef __CUDACC__
#define FLB_HD __host__ __device__
#else
#define FLB_HD
#endif

// Payload bytes of one block, from its rate byte.
FLB_HD static inline uint32_t flb_block_bytes(uint32_t rate) {
  const uint32_t w = rate & 31u;
  if (w == FLB_RAW) return 256u;
  return ((rate & 0x80u) ? ((rate >> 5) & 3u) + 1u : 0u) + 8u * w;
}
