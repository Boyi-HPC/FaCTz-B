#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>

// .flcpsz: container written by the FaCTz-B V1.6 compressor. All fields little-endian.
//
//   [ FlcpszHeader, 96 bytes ]
//   [ FLB stream of U ] [ FLB stream of V ]           stream_bytes[0], stream_bytes[1]
//   [ tile levels of U ] [ tile levels of V ]         tile_bytes each: one byte per tile, raster tile order
//   [ land bitpack ]                                  land_bitpack_bytes: (n + 7) / 8, or 0 if there is no land
//   [ zero-EB mask of U ] [ zero-EB values of U ]     flcpsz_mask_bytes(n) if zeroeb_count_U > 0, then 4 * zeroeb_count_U
//   [ zero-EB mask of V ] [ zero-EB values of V ]     same for V
//
// Compared with V1.5's .cucpsz the two entropy-coded quantization-code blobs and the two outlier lists
// are replaced by the two FLB streams; tile levels, land bitpack and zero-EB side streams are unchanged.
struct FlcpszHeader {
    char magic[8];             // "FLCPSZ\0\1"
    uint64_t r1, r2;           // rows, columns
    float max_pwr_eb;          // the bound passed on the command line
    uint32_t tile_dim;         // 8, 16 or 32: values per tile side; one bound level per tile and component
    uint32_t zeroeb_count_U;
    uint32_t zeroeb_count_V;
    uint64_t stream_bytes[2];  // FLB streams of U and V (each starts with its own 48-byte FLB header)
    uint64_t tile_bytes;       // tile levels per component = ceil(r1 / tile_dim) * ceil(r2 / tile_dim)
    uint64_t land_bitpack_bytes;
    uint64_t reserved[3];
};

static_assert(sizeof(FlcpszHeader) == 96, "FlcpszHeader must stay 96 bytes");

inline void flcpsz_set_magic(FlcpszHeader& header) { std::memcpy(header.magic, "FLCPSZ\0\1", 8); }

inline bool flcpsz_has_valid_magic(const FlcpszHeader& header)
{
    return std::memcmp(header.magic, "FLCPSZ\0\1", 8) == 0;
}

inline bool flcpsz_valid_tile_dim(uint32_t tile_dim)
{
    return tile_dim == 8u || tile_dim == 16u || tile_dim == 32u;
}

// log2(tile_dim / 8): what the FLB kernels need to find the tile of an 8x8 block.
inline uint32_t flcpsz_tile_shift(uint32_t tile_dim) { return tile_dim == 8u ? 0u : (tile_dim == 16u ? 1u : 2u); }

// Bytes of a row-major bitmask stored as 32-bit words.
inline size_t flcpsz_mask_bytes(size_t count) { return ((count + 31) / 32) * sizeof(uint32_t); }

// Absolute error bound of level L: 4^L * 2^-20 (level 0 never reaches the quantizer for a point that needs
// a lossless value: such points are stored in the zero-EB side stream).
inline double flcpsz_level_bound(uint32_t level) { return std::ldexp(1.0, 2 * static_cast<int>(level) - 20); }
