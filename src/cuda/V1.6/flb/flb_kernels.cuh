// FLB device code: one compression kernel and one decompression kernel.
//
// Roles (see README "Design"):
//   one thread     : owns BPT data blocks (8x8 values each); quantizes, predicts, checks the error bound,
//                    picks each block's bit width and packs the block into a thread-local buffer.
//   one warp       : a shuffle-based prefix sum turns the 32 per-thread byte counts into per-thread
//                    offsets inside the warp's output range.
//   one CUDA block : FLB_WPB warps; a shared-memory prefix sum over the warp totals gives every warp its
//                    offset inside the block's range, and one thread joins the inter-block chain (a
//                    look-back prefix sum over three small global arrays), so every block learns its
//                    global output offset inside the kernel -- no second kernel, no CPU round trip.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "flb.h"
#include "flb_format.h"

#ifndef FLB_WPB
#define FLB_WPB 8 /* warps per CUDA block (implementation detail; does not affect the stream) */
#endif

namespace flbk {

__device__ __forceinline__ uint32_t bitlen(uint32_t x) { return 32u - (uint32_t)__clz((int)x); }
__device__ __forceinline__ uint32_t zig(int r) { return ((uint32_t)r << 1) ^ (uint32_t)(r >> 31); }
__device__ __forceinline__ int unzig(uint32_t z) { return (int)((z >> 1) ^ (0u - (z & 1u))); }

// Quantization and reconstruction. Both sides use exactly these expressions; __fmul_rn is never
// contracted into an FMA, so the value the encoder checks is bit-identical to what the decoder writes.
__device__ __forceinline__ int quant(float x, float recip) { return __float2int_rn(__fmul_rn(x, recip)); }
__device__ __forceinline__ float recon(int q, float step) { return __fmul_rn((float)q, step); }

// Quantization parameters of FaCTz-B bound level L: bound 2^(2L - 20), step 2^(2L - 19). All three numbers
// are exact powers of two, so x * recip and q * step are exact and |q * step - x| <= step / 2 always holds
// unless x * recip leaves the int32 range (then the check fails and the block is stored verbatim).
__device__ __forceinline__ flb_quant level_quant(uint32_t level) {
  const uint32_t e = 2u * min(level, (uint32_t)FLB_MAX_LEVEL) + 108u; // biased exponent of the step: 127 + 2L - 19
  flb_quant p;
  p.step = __uint_as_float(e << 23);
  p.recip = __uint_as_float((254u - e) << 23);
  p.ebf = __uint_as_float((e - 1u) << 23);
  return p;
}

// Bound level of the tile that contains block (bx, by).
__device__ __forceinline__ uint32_t block_level(const flb_levels lv, uint32_t bx, uint32_t by) {
  return lv.d_level[(size_t)(by >> lv.tile_shift) * lv.tiles_x + (bx >> lv.tile_shift)];
}

// ---------------------------------------------------------------------------------------------
// Byte writer into the thread-local buffer (always word aligned, so plain 32-bit stores).
struct LocalWriter {
  uint32_t* buf;
  uint32_t nw;  // complete words written
  uint64_t acc; // pending bytes (low n bytes valid)
  uint32_t n;   // 0..3

  // Append the low k bytes of v (1 <= k <= 8). Bytes of v above k must be zero.
  __device__ __forceinline__ void put(uint64_t v, uint32_t k) {
    const uint64_t lo = acc | (v << (8u * n));
    const uint32_t t = n + k;
    if (t >= 8u) {
      buf[nw] = (uint32_t)lo;
      buf[nw + 1] = (uint32_t)(lo >> 32);
      nw += 2;
      acc = n ? (v >> (64u - 8u * n)) : 0ull;
      n = t - 8u;
    } else if (t >= 4u) {
      buf[nw++] = (uint32_t)lo;
      acc = lo >> 32;
      n = t - 4u;
    } else {
      acc = lo;
      n = t;
    }
  }
  __device__ __forceinline__ uint32_t bytes() const { return 4u * nw + n; }
  __device__ __forceinline__ void flush() { buf[nw] = (uint32_t)acc; } // pending bytes stay counted in n
};

// Byte reader over the global stream. Loads aligned 32-bit words only; may read up to 8 bytes past
// the last byte it returns (the stream buffer carries that much slack).
struct Reader {
  const uint32_t* w;
  uint64_t acc; // low n bytes valid, the rest zero
  uint32_t n;   // 0..7

  __device__ __forceinline__ void init(const uint8_t* base, uint32_t ofs) {
    const uint32_t a = ofs & 3u;
    w = reinterpret_cast<const uint32_t*>(base + (ofs - a));
    acc = (uint64_t)(*w++) >> (8u * a);
    n = 4u - a;
  }
  // Next k bytes (1 <= k <= 8) as a little-endian integer.
  __device__ __forceinline__ uint64_t get(uint32_t k) {
    const uint64_t mask = (k == 8u) ? ~0ull : ((1ull << (8u * k)) - 1ull);
    if (n >= k) {
      const uint64_t v = acc & mask;
      acc >>= 8u * k;
      n -= k;
      return v;
    }
    const uint64_t x = (uint64_t)w[0] | ((uint64_t)w[1] << 32);
    w += 2;
    const uint64_t v = (acc | (x << (8u * n))) & mask;
    const uint32_t c = k - n; // bytes taken from x, 1..8
    acc = (c == 8u) ? 0ull : (x >> (8u * c));
    n = 8u - c;
    return v;
  }
};

// ---------------------------------------------------------------------------------------------
// Inter-block prefix sum (decoupled look-back, as in cuSZp). Called by one thread per CUDA block with the
// block's byte count; returns the number of payload bytes produced by all earlier blocks ("warp" below
// is the index of the chain participant, i.e. the CUDA block).
// g_flag[w] - ep: <= 0 nothing published in this call, 1 = g_loc[w] valid, 2 = g_glob[w] valid.
// `ep` grows by 2 on every kernel launch, so the arrays never need to be cleared between calls.
__device__ __forceinline__ uint32_t chain_prefix(volatile uint32_t* g_loc, volatile uint32_t* g_glob,
                                                 volatile int* g_flag, int ep, uint32_t warp, uint32_t total) {
  if (warp == 0) {
    g_glob[0] = total;
    __threadfence();
    g_flag[0] = ep + 2;
    __threadfence();
    return 0;
  }
  g_loc[warp] = total;
  __threadfence();
  g_flag[warp] = ep + 1;
  __threadfence();
  uint32_t sum = 0;
  int k = (int)warp - 1;
  for (;;) {
    int s;
    do { s = g_flag[k] - ep; } while (s <= 0);
    if (s == 2) { sum += g_glob[k]; break; }
    sum += g_loc[k];
    --k;
  }
  g_glob[warp] = sum + total;
  __threadfence();
  g_flag[warp] = ep + 2;
  __threadfence();
  return sum;
}

// ---------------------------------------------------------------------------------------------
// Block encoder. Two implementations of the same format:
//   encode_block      fully unrolled, everything in registers; handles interior blocks of 16-byte aligned
//                     fields whose bit width is at most 16 (practically all blocks of real data).
//   encode_block_slow out of line, scalar; handles edge blocks, unaligned fields, wider blocks and
//                     verbatim blocks. It recomputes the block from the input, so the fast path never
//                     has to keep its residuals in (slow) thread-local memory.
struct SlowResult {
  LocalWriter w;
  uint32_t rate;
};

__device__ __noinline__ SlowResult encode_block_slow(const float* __restrict__ in, uint32_t nx, uint32_t ny,
                                                     uint32_t bx, uint32_t by, const flb_quant qp, LocalWriter w) {
  uint32_t z[64];  // zigzag residuals
  uint32_t m2 = 0; // max over the 63 non-anchor residuals
  bool ok = true;  // strict error-bound check
  int qcol = 0;    // quantized first element of the previous row
  const uint32_t x0 = bx << 3, y0 = by << 3;
  for (int i = 0; i < 8; ++i) {
    const uint32_t y = y0 + i;
    int prev = qcol;
    for (int k = 0; k < 8; ++k) {
      const uint32_t xx = x0 + k;
      uint32_t zz = 0; // positions outside the field get residual 0
      if (y < ny && xx < nx) {
        const float v = in[(size_t)y * nx + xx];
        const int q = quant(v, qp.recip);
        ok &= (fabsf(recon(q, qp.step) - v) <= qp.ebf);
        zz = zig((int)((uint32_t)q - (uint32_t)prev));
        prev = q;
        if (k == 0) qcol = q;
      }
      z[i * 8 + k] = zz;
      if (i | k) m2 = max(m2, zz);
    }
  }
  const uint32_t za = z[0];
  const int a0 = unzig(za);
  const uint32_t amag = (a0 < 0) ? (0u - (uint32_t)a0) : (uint32_t)a0;
  const uint32_t W2 = bitlen(m2);
  const uint32_t W1 = bitlen(max(m2, za));
  const uint32_t nb = (bitlen(W2 ? amag : za) + 7u) >> 3;
  const bool anchor = (za != 0u) && (nb + 8u * W2 < 8u * W1);
  const uint32_t W = anchor ? W2 : W1;

  SlowResult r;
  if (!ok || W >= FLB_RAW) {
    // Verbatim block: bound check failed (float rounding, NaN, Inf) or residuals too wide.
    for (int i = 0; i < 8; ++i) {
      const uint32_t y = y0 + i;
      for (int k = 0; k < 8; k += 2) {
        uint32_t lo = 0, hi = 0;
        if (y < ny && x0 + k < nx) lo = __float_as_uint(in[(size_t)y * nx + x0 + k]);
        if (y < ny && x0 + k + 1 < nx) hi = __float_as_uint(in[(size_t)y * nx + x0 + k + 1]);
        w.put(((uint64_t)hi << 32) | lo, 8u);
      }
    }
    r.w = w;
    r.rate = FLB_RAW;
    return r;
  }
  uint32_t rate = W;
  if (anchor) {
    rate |= 0x80u | ((nb - 1u) << 5);
    w.put(W ? amag : za, nb);
    z[0] = (a0 < 0) ? 1u : 0u;
  }
  if (W) {
    for (int i = 0; i < 8; ++i) { // one row = 8 values x W bits, emitted as a little-endian integer
      uint64_t acc = 0;
      uint32_t nbits = 0;
      for (int k = 0; k < 8; ++k) {
        acc |= (uint64_t)z[i * 8 + k] << nbits;
        nbits += W;
        if (nbits >= 32u) {
          w.put(acc & 0xffffffffull, 4u);
          acc >>= 32;
          nbits -= 32u;
        }
      }
      if (nbits) w.put(acc, nbits >> 3);
    }
  }
  r.w = w;
  r.rate = rate;
  return r;
}

// Encode one 8x8 block into the thread-local buffer; returns its rate byte.
template <bool VEC>
__device__ __forceinline__ uint32_t encode_block(const float* __restrict__ in, uint32_t nx, uint32_t ny,
                                                 uint32_t bx, uint32_t by, const flb_quant qp, LocalWriter& w) {
  const uint32_t x0 = bx << 3, y0 = by << 3;
  if (!(VEC && (x0 + 8u <= nx) && (y0 + 8u <= ny))) {
    const SlowResult r = encode_block_slow(in, nx, ny, bx, by, qp, w);
    w = r.w;
    return r.rate;
  }

  uint32_t z[64];  // zigzag residuals; only ever indexed by constants, so they stay in registers
  uint32_t m2 = 0; // max over the 63 non-anchor residuals
  bool ok = true;  // strict error-bound check
  int qcol = 0;    // quantized first element of the previous row
  const float* row = in + (size_t)y0 * nx + x0;
#pragma unroll
  for (int i = 0; i < 8; ++i, row += nx) {
    const float4 a = reinterpret_cast<const float4*>(row)[0];
    const float4 b = reinterpret_cast<const float4*>(row)[1];
    const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    int prev = qcol;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int q = quant(x[k], qp.recip);
      ok &= (fabsf(recon(q, qp.step) - x[k]) <= qp.ebf);
      const uint32_t zz = zig((int)((uint32_t)q - (uint32_t)prev));
      prev = q;
      if (k == 0) qcol = q;
      z[i * 8 + k] = zz;
      if (i | k) m2 = max(m2, zz);
    }
  }

  // Bit width with and without storing the first element separately.
  const uint32_t za = z[0];
  const int a0 = unzig(za);
  const uint32_t amag = (a0 < 0) ? (0u - (uint32_t)a0) : (uint32_t)a0;
  const uint32_t W2 = bitlen(m2);
  const uint32_t W1 = bitlen(max(m2, za));
  const uint32_t nb = (bitlen(W2 ? amag : za) + 7u) >> 3; // anchor bytes
  const bool anchor = (za != 0u) && (nb + 8u * W2 < 8u * W1);
  const uint32_t W = anchor ? W2 : W1;

  if (!ok || W > 16u) { // rare: let the out-of-line encoder redo this block (same decisions, same bytes)
    const SlowResult r = encode_block_slow(in, nx, ny, bx, by, qp, w);
    w = r.w;
    return r.rate;
  }

  uint32_t rate = W;
  uint32_t z0 = za;
  if (anchor) {
    rate |= 0x80u | ((nb - 1u) << 5);
    w.put(W ? amag : za, nb);
    z0 = (a0 < 0) ? 1u : 0u; // sign of the first element lives in its otherwise unused slot
  }
  if (W == 0u) return rate;

  if (W <= 8u) {
    // One row = 8 values x W bits = W bytes; two 32-bit halves, then a single 64-bit word.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t v0 = (i == 0) ? z0 : z[i * 8];
      const uint32_t lo = v0 | (z[i * 8 + 1] << W) | (z[i * 8 + 2] << (2u * W)) | (z[i * 8 + 3] << (3u * W));
      const uint32_t hi = z[i * 8 + 4] | (z[i * 8 + 5] << W) | (z[i * 8 + 6] << (2u * W)) | (z[i * 8 + 7] << (3u * W));
      w.put((uint64_t)lo | ((uint64_t)hi << (4u * W)), W);
    }
  } else {
    // 9..16 bits: the row is a 128-bit integer built from two 64-bit halves (4*W <= 64 bits each).
    const uint32_t s4 = 4u * W;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t v0 = (i == 0) ? z0 : z[i * 8];
      const uint64_t lo = (uint64_t)v0 | ((uint64_t)z[i * 8 + 1] << W) | ((uint64_t)z[i * 8 + 2] << (2u * W)) | ((uint64_t)z[i * 8 + 3] << (3u * W));
      const uint64_t hi = (uint64_t)z[i * 8 + 4] | ((uint64_t)z[i * 8 + 5] << W) | ((uint64_t)z[i * 8 + 6] << (2u * W)) | ((uint64_t)z[i * 8 + 7] << (3u * W));
      w.put(s4 < 64u ? (lo | (hi << s4)) : lo, 8u);
      w.put(s4 < 64u ? (hi >> (64u - s4)) : hi, W - 8u);
    }
  }
  return rate;
}

// Copy the thread's packed bytes to their final place. Other threads own the neighbouring bytes,
// so the unaligned head and tail are written byte by byte and everything in between as 32-bit words.
__device__ __forceinline__ void copy_out(uint8_t* __restrict__ out, uint32_t dst, const uint32_t* buf, uint32_t nbytes) {
  if (nbytes == 0u) return;
  uint32_t h = (4u - (dst & 3u)) & 3u;
  if (h > nbytes) h = nbytes;
  for (uint32_t i = 0; i < h; ++i) out[dst + i] = (uint8_t)(buf[0] >> (8u * i));
  const uint32_t rem = nbytes - h, nwords = rem >> 2, sh = 8u * h;
  uint32_t* o = reinterpret_cast<uint32_t*>(out + dst + h);
  for (uint32_t i = 0; i < nwords; ++i) {
    const uint64_t two = ((uint64_t)buf[i + 1] << 32) | buf[i];
    o[i] = (uint32_t)(two >> sh);
  }
  const uint32_t tail = rem & 3u;
  if (tail) {
    const uint64_t two = ((uint64_t)buf[nwords + 1] << 32) | buf[nwords];
    const uint32_t v = (uint32_t)(two >> sh);
    for (uint32_t i = 0; i < tail; ++i) out[dst + h + 4u * nwords + i] = (uint8_t)(v >> (8u * i));
  }
}

template <int BPT, bool VEC>
__global__ void compress_kernel(const float* __restrict__ in, uint8_t* __restrict__ out,
                                volatile uint32_t* __restrict__ g_loc, volatile uint32_t* __restrict__ g_glob,
                                volatile int* __restrict__ g_flag, int ep, flb_header hdr, flb_quant qp,
                                const flb_quant* __restrict__ per_block, flb_levels lv,
                                uint64_t* __restrict__ total_out) {
  __shared__ uint32_t s_ofs[FLB_WPB]; // per-warp byte totals, then per-warp exclusive offsets
  __shared__ uint32_t s_base;         // bytes produced by all earlier CUDA blocks
  const uint32_t lane = threadIdx.x & 31u, wv = threadIdx.x >> 5;
  const uint32_t warp = blockIdx.x * FLB_WPB + wv; // global warp index: fixes which data blocks this thread owns
  const uint32_t nx = hdr.nx, ny = hdr.ny;
  const uint32_t nbx = (nx + 7u) >> 3, nby = (ny + 7u) >> 3, nblk = nbx * nby;
  const uint32_t pay_base = FLB_HEADER_BYTES + ((nblk + 3u) & ~3u);

  // Stage 1: quantize + predict + check + pack this thread's blocks into a local buffer.
  uint32_t buf[BPT * 64 + 2];
  LocalWriter w{buf, 0u, 0ull, 0u};
  for (int j = 0; j < BPT; ++j) {
    const uint32_t b = (warp * BPT + j) * 32u + lane;
    if (b < nblk) {
      const uint32_t by = b / nbx, bx = b - by * nbx;
      const flb_quant p = lv.d_level ? level_quant(block_level(lv, bx, by)) : (per_block ? per_block[b] : qp);
      out[FLB_HEADER_BYTES + b] = (uint8_t)encode_block<VEC>(in, nx, ny, bx, by, p, w);
      if (b == nblk - 1u) // zero the padding after the rate bytes so that the stream is fully defined
        for (uint32_t k = nblk; k < ((nblk + 3u) & ~3u); ++k) out[FLB_HEADER_BYTES + k] = 0;
    }
  }
  w.flush();
  const uint32_t nbytes = w.bytes();

  // Stage 2: offsets. (a) inclusive prefix sum inside the warp, (b) prefix sum over the warps of this
  // CUDA block in shared memory, (c) one thread joins the inter-block chain.
  uint32_t incl = nbytes;
#pragma unroll
  for (int i = 1; i < 32; i <<= 1) {
    const uint32_t t = __shfl_up_sync(0xffffffffu, incl, i);
    if (lane >= (uint32_t)i) incl += t;
  }
  if (lane == 31u) s_ofs[wv] = incl;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t run = 0;
    for (int v = 0; v < FLB_WPB; ++v) {
      const uint32_t t = s_ofs[v];
      s_ofs[v] = run;
      run += t;
    }
    const uint32_t base = chain_prefix(g_loc, g_glob, g_flag, ep, blockIdx.x, run);
    s_base = base;
    if (blockIdx.x == gridDim.x - 1u) {
      const uint64_t total = (uint64_t)pay_base + base + run;
      *reinterpret_cast<uint64_t*>(out + 32) = total; // header.total_bytes
      if (total_out) *total_out = total;               // host-mapped copy: the host learns the size without a memcpy
    }
    if (blockIdx.x == 0u) {
      uint32_t* h32 = reinterpret_cast<uint32_t*>(out);
      const uint32_t* src = reinterpret_cast<const uint32_t*>(&hdr);
      for (int i = 0; i < 8; ++i) h32[i] = src[i]; // everything before total_bytes
      h32[10] = 0u;
      h32[11] = 0u;
    }
  }
  __syncthreads();

  // Stage 3: move the packed bytes to their final position.
  copy_out(out, pay_base + s_base + s_ofs[wv] + (incl - nbytes), buf, nbytes);
}

// ---------------------------------------------------------------------------------------------
template <bool VEC>
__device__ __forceinline__ void store_row(float* __restrict__ out, uint32_t nx, uint32_t ny, uint32_t x0, uint32_t y,
                                          bool fast, const float* v) {
  if (VEC && fast) {
    float4* p = reinterpret_cast<float4*>(out + (size_t)y * nx + x0);
    p[0] = make_float4(v[0], v[1], v[2], v[3]);
    p[1] = make_float4(v[4], v[5], v[6], v[7]);
  } else if (y < ny) {
    for (int k = 0; k < 8; ++k)
      if (x0 + k < nx) out[(size_t)y * nx + x0 + k] = v[k];
  }
}

template <bool VEC>
__device__ __forceinline__ void decode_block(Reader& rd, uint32_t rate, float* __restrict__ out, uint32_t nx,
                                             uint32_t ny, uint32_t bx, uint32_t by, float step) {
  const uint32_t W = rate & 31u;
  const bool anchor = (rate & 0x80u) != 0u;
  const uint32_t x0 = bx << 3, y0 = by << 3;
  const bool fast = (x0 + 8u <= nx) && (y0 + 8u <= ny);
  float v[8];

  if (W == FLB_RAW) {
    for (int i = 0; i < 8; ++i) {
      for (int k = 0; k < 8; k += 2) {
        const uint64_t t = rd.get(8u);
        v[k] = __uint_as_float((uint32_t)t);
        v[k + 1] = __uint_as_float((uint32_t)(t >> 32));
      }
      store_row<VEC>(out, nx, ny, x0, y0 + i, fast, v);
    }
    return;
  }

  uint32_t amag = 0;
  if (anchor) amag = (uint32_t)rd.get(((rate >> 5) & 3u) + 1u);

  if (W == 0u) {
    // All residuals but (possibly) the first are zero: the block is constant.
    const float y = recon(anchor ? unzig(amag) : 0, step);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = y;
#pragma unroll
    for (int i = 0; i < 8; ++i) store_row<VEC>(out, nx, ny, x0, y0 + i, fast, v);
    return;
  }

  const uint32_t mask = (1u << W) - 1u;
  int qcol = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t zr[8];
    if (W <= 8u) {
      const uint64_t X = rd.get(W);
#pragma unroll
      for (int k = 0; k < 8; ++k) zr[k] = (uint32_t)(X >> (k * W)) & mask;
    } else {
      uint64_t acc = 0;
      uint32_t nbits = 0, remaining = W;
      for (int k = 0; k < 8; ++k) {
        if (nbits < W) {
          const uint32_t c = remaining < 4u ? remaining : 4u;
          acc |= rd.get(c) << nbits;
          nbits += 8u * c;
          remaining -= c;
        }
        zr[k] = (uint32_t)acc & mask;
        acc >>= W;
        nbits -= W;
      }
    }
    const int r0 = (anchor && i == 0) ? (int)((zr[0] & 1u) ? (0u - amag) : amag) : unzig(zr[0]);
    int q = (int)((uint32_t)qcol + (uint32_t)r0);
    qcol = q;
    v[0] = recon(q, step);
#pragma unroll
    for (int k = 1; k < 8; ++k) {
      q = (int)((uint32_t)q + (uint32_t)unzig(zr[k]));
      v[k] = recon(q, step);
    }
    store_row<VEC>(out, nx, ny, x0, y0 + i, fast, v);
  }
}

template <int BPT, bool VEC>
__global__ void decompress_kernel(float* __restrict__ out, const uint8_t* __restrict__ in,
                                  volatile uint32_t* __restrict__ g_loc, volatile uint32_t* __restrict__ g_glob,
                                  volatile int* __restrict__ g_flag, int ep, uint32_t nx, uint32_t ny, float step,
                                  const flb_quant* __restrict__ per_block, flb_levels lv) {
  __shared__ uint32_t s_ofs[FLB_WPB];
  __shared__ uint32_t s_base;
  const uint32_t lane = threadIdx.x & 31u, wv = threadIdx.x >> 5;
  const uint32_t warp = blockIdx.x * FLB_WPB + wv;
  const uint32_t nbx = (nx + 7u) >> 3, nby = (ny + 7u) >> 3, nblk = nbx * nby;
  const uint32_t pay_base = FLB_HEADER_BYTES + ((nblk + 3u) & ~3u);

  // Stage 1: sizes of this thread's blocks from their rate bytes.
  uint8_t rate[BPT];
  uint32_t nbytes = 0;
#pragma unroll
  for (int j = 0; j < BPT; ++j) {
    const uint32_t b = (warp * BPT + j) * 32u + lane;
    rate[j] = (b < nblk) ? in[FLB_HEADER_BYTES + b] : (uint8_t)0;
    nbytes += flb_block_bytes(rate[j]);
  }

  // Stage 2: offsets, exactly as in the compressor.
  uint32_t incl = nbytes;
#pragma unroll
  for (int i = 1; i < 32; i <<= 1) {
    const uint32_t t = __shfl_up_sync(0xffffffffu, incl, i);
    if (lane >= (uint32_t)i) incl += t;
  }
  if (lane == 31u) s_ofs[wv] = incl;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t run = 0;
    for (int v = 0; v < FLB_WPB; ++v) {
      const uint32_t t = s_ofs[v];
      s_ofs[v] = run;
      run += t;
    }
    s_base = chain_prefix(g_loc, g_glob, g_flag, ep, blockIdx.x, run);
  }
  __syncthreads();

  // Stage 3: unpack, undo the prediction, reconstruct.
  Reader rd;
  rd.init(in, pay_base + s_base + s_ofs[wv] + (incl - nbytes));
  for (int j = 0; j < BPT; ++j) {
    const uint32_t b = (warp * BPT + j) * 32u + lane;
    if (b < nblk) {
      const uint32_t by = b / nbx, bx = b - by * nbx;
      const float st = lv.d_level ? level_quant(block_level(lv, bx, by)).step : (per_block ? per_block[b].step : step);
      decode_block<VEC>(rd, rate[j], out, nx, ny, bx, by, st);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Min / max of a field: each CUDA block reduces a strided slice and writes one (min, max) pair.
__global__ void minmax_kernel(const float* __restrict__ in, size_t n, float* __restrict__ out) {
  __shared__ float smn[256], smx[256];
  float mn = INFINITY, mx = -INFINITY;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = in[i];
    mn = fminf(mn, v);
    mx = fmaxf(mx, v);
  }
  smn[threadIdx.x] = mn;
  smx[threadIdx.x] = mx;
  __syncthreads();
  for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      smn[threadIdx.x] = fminf(smn[threadIdx.x], smn[threadIdx.x + s]);
      smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + s]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[2 * blockIdx.x] = smn[0];
    out[2 * blockIdx.x + 1] = smx[0];
  }
}

} // namespace flbk
