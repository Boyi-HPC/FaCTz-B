// CPU check of a V1.6 round trip against the bounds stored in the .flcpsz file. Independent of the GPU
// codec: it only reads the container's side information (tile levels, land bitpack, zero-EB masks) and
// compares the original with the decompressed fields point by point:
//   land point            -> both decompressed components must be exactly zero;
//   zero-EB point         -> the decompressed value must be bit-identical to the original;
//   every other point     -> |decompressed - original| <= 4^L * 2^-20, L = level of its tile.
// Exit code 0 if no point violates its rule, 2 otherwise.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "flcpsz_2d_format.hpp"

namespace {

bool read_exact(FILE* file, void* data, size_t bytes) { return bytes == 0 || fread(data, 1, bytes, file) == bytes; }

bool read_field(const char* filename, size_t count, std::vector<float>& values)
{
    FILE* file = fopen(filename, "rb");
    if (!file) return false;
    values.resize(count);
    const bool ok = read_exact(file, values.data(), count * sizeof(float)) && fgetc(file) == EOF;
    fclose(file);
    return ok;
}

struct ComponentReport {
    size_t quantized = 0, zeroeb = 0, violations = 0, zeroeb_mismatch = 0;
    double max_ratio = 0.0;      // max over quantized points of |error| / bound
    double max_abs_error = 0.0;  // max over quantized points
    size_t level_points[256] = {};
};

bool mask_bit(const std::vector<uint8_t>& mask, size_t i) { return !mask.empty() && ((mask[i >> 3] >> (i & 7u)) & 1u); }

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 6) {
        fprintf(stderr, "Usage: %s original_U original_V input.flcpsz decompressed_U decompressed_V\n", argv[0]);
        return 1;
    }
    FILE* file = fopen(argv[3], "rb");
    if (!file) {
        fprintf(stderr, "Cannot open %s\n", argv[3]);
        return 1;
    }
    FlcpszHeader header{};
    if (!read_exact(file, &header, sizeof(header)) || !flcpsz_has_valid_magic(header) ||
        !flcpsz_valid_tile_dim(header.tile_dim) || header.r1 == 0 || header.r2 == 0) {
        fprintf(stderr, "Invalid .flcpsz header in %s\n", argv[3]);
        fclose(file);
        return 1;
    }
    if (header.r1 > SIZE_MAX / sizeof(float) / header.r2) {
        fprintf(stderr, "Field size in %s is too large\n", argv[3]);
        fclose(file);
        return 1;
    }
    const size_t r1 = header.r1, r2 = header.r2, n = r1 * r2, tile = header.tile_dim;
    const size_t tile_cols = (r2 + tile - 1) / tile, tile_rows = (r1 + tile - 1) / tile;
    // The segments are indexed by point and by tile below, so their sizes must match the field.
    if (header.tile_bytes != tile_cols * tile_rows ||
        (header.land_bitpack_bytes != 0 && header.land_bitpack_bytes != (n + 7) / 8) ||
        header.zeroeb_count_U > n || header.zeroeb_count_V > n) {
        fprintf(stderr, "Segment sizes in the header of %s do not match the field size\n", argv[3]);
        fclose(file);
        return 1;
    }
    std::vector<uint8_t> tiles[2], land(header.land_bitpack_bytes), zero_mask[2];
    bool ok = fseek(file, static_cast<long>(header.stream_bytes[0] + header.stream_bytes[1]), SEEK_CUR) == 0;
    for (int c = 0; c < 2 && ok; ++c) {
        tiles[c].resize(header.tile_bytes);
        ok = read_exact(file, tiles[c].data(), tiles[c].size());
    }
    ok = ok && read_exact(file, land.data(), land.size());
    const uint32_t zero_count[2] = {header.zeroeb_count_U, header.zeroeb_count_V};
    for (int c = 0; c < 2 && ok; ++c) {
        if (zero_count[c] == 0) continue;
        zero_mask[c].resize(flcpsz_mask_bytes(n));
        ok = read_exact(file, zero_mask[c].data(), zero_mask[c].size()) &&
             fseek(file, static_cast<long>(zero_count[c] * sizeof(float)), SEEK_CUR) == 0;
    }
    ok = ok && fgetc(file) == EOF;  // nothing may follow the last segment
    fclose(file);
    if (!ok) {
        fprintf(stderr, "Truncated or oversized .flcpsz file %s\n", argv[3]);
        return 1;
    }

    std::vector<float> original[2], decompressed[2];
    if (!read_field(argv[1], n, original[0]) || !read_field(argv[2], n, original[1]) ||
        !read_field(argv[4], n, decompressed[0]) || !read_field(argv[5], n, decompressed[1])) {
        fprintf(stderr, "Cannot read the fields (expected %zu floats each)\n", n);
        return 1;
    }

    ComponentReport report[2];
    size_t land_points = 0, land_violations = 0, land_not_zero_in_original = 0;
    for (size_t y = 0; y < r1; ++y) {
        for (size_t x = 0; x < r2; ++x) {
            const size_t i = y * r2 + x;
            if (mask_bit(land, i)) {
                ++land_points;
                if (original[0][i] != 0.0f || original[1][i] != 0.0f) ++land_not_zero_in_original;
                if (decompressed[0][i] != 0.0f || decompressed[1][i] != 0.0f) ++land_violations;
                continue;
            }
            const size_t tile_id = (y / tile) * tile_cols + (x / tile);
            for (int c = 0; c < 2; ++c) {
                ComponentReport& r = report[c];
                if (mask_bit(zero_mask[c], i)) {
                    ++r.zeroeb;
                    if (memcmp(&original[c][i], &decompressed[c][i], sizeof(float)) != 0) ++r.zeroeb_mismatch;
                    continue;
                }
                const uint32_t level = tiles[c][tile_id];
                ++r.quantized;
                ++r.level_points[level];
                // A value restored bit for bit is always within its bound. This also covers NaN and
                // infinities, which the codec stores verbatim and for which the difference is NaN.
                if (memcmp(&original[c][i], &decompressed[c][i], sizeof(float)) == 0) continue;
                const double bound = flcpsz_level_bound(level);
                const double error = std::fabs(static_cast<double>(decompressed[c][i]) - original[c][i]);
                if (!(error <= bound)) ++r.violations;  // also counts a NaN that was not restored exactly
                if (error / bound > r.max_ratio) r.max_ratio = error / bound;
                if (error > r.max_abs_error) r.max_abs_error = error;
            }
        }
    }

    size_t zero_mask_count[2] = {0, 0};
    for (int c = 0; c < 2; ++c) {
        for (size_t i = 0; i < n; ++i) zero_mask_count[c] += mask_bit(zero_mask[c], i);
    }

    printf("Bound check (%zu x %zu, tile %zux%zu, max_pwr_eb %g):\n", r1, r2, tile, tile, header.max_pwr_eb);
    printf("  land points: %zu  not restored to zero: %zu  non-zero in the original: %zu\n",
           land_points, land_violations, land_not_zero_in_original);
    bool pass = land_violations == 0 && land_not_zero_in_original == 0;
    const char* names[2] = {"U", "V"};
    for (int c = 0; c < 2; ++c) {
        const ComponentReport& r = report[c];
        printf("  %s: quantized=%zu  over bound=%zu  max |error|/bound=%.9f  max |error|=%.9g\n",
               names[c], r.quantized, r.violations, r.max_ratio, r.max_abs_error);
        printf("     zero-EB points=%zu (mask bits %zu, header %u)  not bit-identical=%zu\n",
               r.zeroeb, zero_mask_count[c], zero_count[c], r.zeroeb_mismatch);
        printf("     points per tile level:");
        for (int level = 0; level < 256; ++level) {
            if (r.level_points[level]) printf(" L%d=%zu", level, r.level_points[level]);
        }
        printf("\n");
        // Land points are never zero-EB points, so the mask population must equal the header count.
        pass = pass && r.violations == 0 && r.zeroeb_mismatch == 0 && zero_mask_count[c] == zero_count[c];
    }
    printf("  result: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 2;
}
