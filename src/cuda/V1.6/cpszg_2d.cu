// FaCTz-B V1.6 compressor: critical-point preserving compression of a 2D vector field (U, V).
//
// Front half, unchanged from V1.5: derive one error-bound level per point, classify land and zero-EB
// points, reduce the levels to one per tile and component, compact the zero-EB values.
// Back half, new in V1.6: instead of cuSZ-style quantization codes + outlier list + Huffman/ANS, each
// component is coded by one FLB kernel (cuSZp-style fixed-length coding of 8x8 blocks) that takes the
// bound of every block from the level of its tile. See V1_6_ANALYSIS.md.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

#include "derive_eb_kernel.cuh"
#include "flb/flb.h"
#include "flcpsz_2d_format.hpp"
#include "fused_ebzero_kernel.cuh"

namespace {

void cp_cuda_check(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

// derive_eb_offline_v2 writes rows 0 .. r1-2 and columns 0 .. r2-2 only. The last row and column get
// level 0 (lossless) here, the same value the kernel gives to the first row and column.
__global__ void kernel_clear_last_row_and_column(
    uint8_t* __restrict__ eq_dEb_U, uint8_t* __restrict__ eq_dEb_V, size_t r1, size_t r2)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < r2) {
        eq_dEb_U[(r1 - 1) * r2 + i] = 0;
        eq_dEb_V[(r1 - 1) * r2 + i] = 0;
    }
    if (i < r1) {
        eq_dEb_U[i * r2 + (r2 - 1)] = 0;
        eq_dEb_V[i * r2 + (r2 - 1)] = 0;
    }
}

struct CpCompressionWorkspace2D {
    size_t r1 = 0, r2 = 0, n = 0;
    uint32_t tile_dim = 0;
    size_t tile_cols = 0, tile_rows = 0, tile_count = 0;
    size_t mask_word_count = 0, mask_bytes = 0, land_bitpack_capacity = 0;
    size_t stream_capacity = 0;

    float* dU = nullptr;
    float* dV = nullptr;
    uint8_t* eq_dEb_U = nullptr;       // one level per point
    uint8_t* eq_dEb_V = nullptr;
    uint8_t* tile_eq_dEb_U = nullptr;  // one level per tile
    uint8_t* tile_eq_dEb_V = nullptr;
    uint32_t* zeroeb_U_word_offsets = nullptr;
    uint32_t* zeroeb_V_word_offsets = nullptr;
    uint32_t* zeroeb_mask_U = nullptr;
    uint32_t* zeroeb_mask_V = nullptr;
    uint32_t* land_mask = nullptr;
    float* zeroeb_val_U = nullptr;
    float* zeroeb_val_V = nullptr;
    uint32_t* zeroeb_count_U = nullptr;
    uint32_t* zeroeb_count_V = nullptr;
    uint32_t* land_count = nullptr;
    void* scan_temp = nullptr;
    size_t scan_temp_bytes = 0;
    uint8_t* stream_U = nullptr;       // FLB streams
    uint8_t* stream_V = nullptr;
    flb_workspace* flb_U = nullptr;
    flb_workspace* flb_V = nullptr;

    // One pair per stage; all are read after the final synchronization.
    static constexpr int kStages = 5;
    cudaEvent_t stage_start[kStages] = {};
    cudaEvent_t stage_stop[kStages] = {};
    cudaEvent_t e2e_start = nullptr;
    cudaEvent_t e2e_stop = nullptr;

    CpCompressionWorkspace2D(size_t rows, size_t cols, uint32_t tile) : r1(rows), r2(cols), tile_dim(tile)
    {
        if (r1 < 4 || r2 < 4 || r1 > std::numeric_limits<int>::max() / r2) {
            throw std::invalid_argument("Invalid compression workspace dimensions");
        }
        if (!flcpsz_valid_tile_dim(tile_dim)) throw std::invalid_argument("Tile dimension must be 8, 16 or 32");
        n = r1 * r2;
        tile_cols = (r2 + tile_dim - 1) / tile_dim;
        tile_rows = (r1 + tile_dim - 1) / tile_dim;
        tile_count = tile_cols * tile_rows;
        mask_word_count = (n + 31) / 32;
        mask_bytes = mask_word_count * sizeof(uint32_t);
        land_bitpack_capacity = (n + 7) / 8;
        stream_capacity = flb_max_stream_bytes(r1, r2);

        try {
            cp_cuda_check(cudaMalloc(&dU, n * sizeof(float)), "allocate device U");
            cp_cuda_check(cudaMalloc(&dV, n * sizeof(float)), "allocate device V");
            cp_cuda_check(cudaMalloc(&eq_dEb_U, n), "allocate U levels");
            cp_cuda_check(cudaMalloc(&eq_dEb_V, n), "allocate V levels");
            cp_cuda_check(cudaMalloc(&tile_eq_dEb_U, tile_count), "allocate U tile levels");
            cp_cuda_check(cudaMalloc(&tile_eq_dEb_V, tile_count), "allocate V tile levels");
            cp_cuda_check(cudaMalloc(&zeroeb_U_word_offsets, mask_bytes), "allocate U zeroEB offsets");
            cp_cuda_check(cudaMalloc(&zeroeb_V_word_offsets, mask_bytes), "allocate V zeroEB offsets");
            cp_cuda_check(cudaMalloc(&zeroeb_mask_U, mask_bytes), "allocate U zeroEB mask");
            cp_cuda_check(cudaMalloc(&zeroeb_mask_V, mask_bytes), "allocate V zeroEB mask");
            cp_cuda_check(cudaMalloc(&land_mask, mask_bytes), "allocate land mask");
            // Full-capacity arrays: no data-dependent allocation inside the compression.
            cp_cuda_check(cudaMalloc(&zeroeb_val_U, n * sizeof(float)), "allocate U zeroEB values");
            cp_cuda_check(cudaMalloc(&zeroeb_val_V, n * sizeof(float)), "allocate V zeroEB values");
            cp_cuda_check(cudaMalloc(&zeroeb_count_U, sizeof(uint32_t)), "allocate U zeroEB count");
            cp_cuda_check(cudaMalloc(&zeroeb_count_V, sizeof(uint32_t)), "allocate V zeroEB count");
            cp_cuda_check(cudaMalloc(&land_count, sizeof(uint32_t)), "allocate land count");
            cp_cuda_check(cub::DeviceScan::ExclusiveSum(
                              nullptr, scan_temp_bytes, zeroeb_U_word_offsets, zeroeb_U_word_offsets,
                              static_cast<int>(mask_word_count)),
                          "query CUB scan workspace");
            cp_cuda_check(cudaMalloc(&scan_temp, scan_temp_bytes), "allocate CUB scan workspace");
            cp_cuda_check(cudaMalloc(&stream_U, stream_capacity), "allocate U stream");
            cp_cuda_check(cudaMalloc(&stream_V, stream_capacity), "allocate V stream");
            flb_U = flb_create(r1, r2);
            flb_V = flb_create(r1, r2);
            if (!flb_U || !flb_V) throw std::runtime_error("allocate FLB workspaces");
            for (int i = 0; i < kStages; ++i) {
                cp_cuda_check(cudaEventCreate(&stage_start[i]), "create stage start event");
                cp_cuda_check(cudaEventCreate(&stage_stop[i]), "create stage stop event");
            }
            cp_cuda_check(cudaEventCreate(&e2e_start), "create E2E start event");
            cp_cuda_check(cudaEventCreate(&e2e_stop), "create E2E stop event");
        }
        catch (...) {
            release();
            throw;
        }
    }

    CpCompressionWorkspace2D(const CpCompressionWorkspace2D&) = delete;
    CpCompressionWorkspace2D& operator=(const CpCompressionWorkspace2D&) = delete;
    ~CpCompressionWorkspace2D() { release(); }

private:
    void release()
    {
        if (e2e_start) cudaEventDestroy(e2e_start);
        if (e2e_stop) cudaEventDestroy(e2e_stop);
        for (int i = 0; i < kStages; ++i) {
            if (stage_start[i]) cudaEventDestroy(stage_start[i]);
            if (stage_stop[i]) cudaEventDestroy(stage_stop[i]);
            stage_start[i] = stage_stop[i] = nullptr;
        }
        e2e_start = e2e_stop = nullptr;
        flb_destroy(flb_V);
        flb_destroy(flb_U);
        flb_U = flb_V = nullptr;
        void* buffers[] = {
            stream_V, stream_U, scan_temp, land_count, zeroeb_count_V, zeroeb_count_U,
            zeroeb_val_V, zeroeb_val_U, land_mask, zeroeb_mask_V, zeroeb_mask_U,
            zeroeb_V_word_offsets, zeroeb_U_word_offsets, tile_eq_dEb_V, tile_eq_dEb_U,
            eq_dEb_V, eq_dEb_U, dV, dU};
        for (void* buffer : buffers) {
            if (buffer) cudaFree(buffer);
        }
        stream_V = stream_U = nullptr;
        scan_temp = nullptr;
        land_count = zeroeb_count_V = zeroeb_count_U = nullptr;
        zeroeb_val_V = zeroeb_val_U = nullptr;
        land_mask = zeroeb_mask_V = zeroeb_mask_U = nullptr;
        zeroeb_V_word_offsets = zeroeb_U_word_offsets = nullptr;
        tile_eq_dEb_V = tile_eq_dEb_U = eq_dEb_V = eq_dEb_U = nullptr;
        dV = dU = nullptr;
    }
};

struct CpCompressTimes {
    float derive_eb = 0.0f;
    float special_classify = 0.0f;
    float word_scan = 0.0f;
    float zero_compact = 0.0f;
    float fixed_length = 0.0f;
    size_t stream_bytes_U = 0;
    size_t stream_bytes_V = 0;
};

template <int TileDim>
void launch_classify(const CpCompressionWorkspace2D& w, uint8_t replace_id)
{
    const dim3 block(32, 8, 1);
    const dim3 grid(static_cast<unsigned int>(w.tile_cols), static_cast<unsigned int>(w.tile_rows), 1);
    kernel_classify_specials_and_tile_eb<float, uint8_t, TileDim><<<grid, block>>>(
        w.dU, w.dV, w.eq_dEb_U, w.eq_dEb_V,
        w.zeroeb_mask_U, w.zeroeb_mask_V, w.land_mask,
        w.tile_eq_dEb_U, w.tile_eq_dEb_V,
        replace_id, w.r1, w.r2, w.mask_word_count,
        true /* replace land */, true /* replace zero EB */);
}

// GPU-resident compression. Inputs are in workspace.dU/dV; on return every compressed segment is on the
// device: the two FLB streams, the tile levels, the three bitmasks and the compacted zero-EB values.
// Nothing is printed and nothing is allocated between the first and the last kernel.
void sz_compress_cp_preserve_2d_offline_gpu(
    CpCompressionWorkspace2D& w, float max_pwr_eb, CpCompressTimes& times)
{
    const float threshold = 1.0f / (1 << 20);
    const dim3 derive_block(BLOCKSIZE_X, BLOCKSIZE_Y, 1);
    const dim3 derive_grid(
        (w.r2 + derive_block.x - 3) / (derive_block.x - 2),
        (w.r1 + derive_block.y - 3) / (derive_block.y - 2));
    constexpr int line_block = 256;
    const size_t longest = w.r1 > w.r2 ? w.r1 : w.r2;
    const int line_grid = static_cast<int>((longest + line_block - 1) / line_block);

    // Stage 1: one error-bound level per point and component.
    cudaEventRecord(w.stage_start[0]);
    kernel_clear_last_row_and_column<<<line_grid, line_block>>>(w.eq_dEb_U, w.eq_dEb_V, w.r1, w.r2);
    derive_eb_offline_v2<<<derive_grid, derive_block>>>(
        w.dU, w.dV, w.eq_dEb_U, w.eq_dEb_V,
        static_cast<int>(w.r1), static_cast<int>(w.r2), max_pwr_eb);
    cudaEventRecord(w.stage_stop[0]);

    // Stage 2: land / zero-EB masks and one level per tile.
    const int replace_id = static_cast<int>(log2(max_pwr_eb / threshold) / 2.0);
    cudaMemset(w.zeroeb_mask_U, 0, w.mask_bytes);
    cudaMemset(w.zeroeb_mask_V, 0, w.mask_bytes);
    cudaMemset(w.land_mask, 0, w.mask_bytes);
    cudaMemset(w.zeroeb_count_U, 0, sizeof(uint32_t));
    cudaMemset(w.zeroeb_count_V, 0, sizeof(uint32_t));
    cudaMemset(w.land_count, 0, sizeof(uint32_t));
    cudaEventRecord(w.stage_start[1]);
    switch (w.tile_dim) {
        case 8: launch_classify<8>(w, static_cast<uint8_t>(replace_id)); break;
        case 16: launch_classify<16>(w, static_cast<uint8_t>(replace_id)); break;
        default: launch_classify<32>(w, static_cast<uint8_t>(replace_id)); break;
    }
    cudaEventRecord(w.stage_stop[1]);

    // Stage 3: zero-EB counts per mask word and their prefix sums.
    constexpr int word_block = 256;
    const int word_grid = static_cast<int>((w.mask_word_count + word_block - 1) / word_block);
    cudaEventRecord(w.stage_start[2]);
    kernel_mask_word_counts_pair_and_land<<<word_grid, word_block>>>(
        w.zeroeb_mask_U, w.zeroeb_mask_V, w.land_mask,
        w.zeroeb_U_word_offsets, w.zeroeb_V_word_offsets, w.land_count, w.mask_word_count);
    cp_cuda_check(cub::DeviceScan::ExclusiveSum(
                      w.scan_temp, w.scan_temp_bytes,
                      w.zeroeb_U_word_offsets, w.zeroeb_U_word_offsets,
                      static_cast<int>(w.mask_word_count)),
                  "scan U zeroEB word counts");
    cp_cuda_check(cub::DeviceScan::ExclusiveSum(
                      w.scan_temp, w.scan_temp_bytes,
                      w.zeroeb_V_word_offsets, w.zeroeb_V_word_offsets,
                      static_cast<int>(w.mask_word_count)),
                  "scan V zeroEB word counts");
    kernel_finalize_zeroeb_counts<<<1, 1>>>(
        w.zeroeb_mask_U, w.zeroeb_mask_V,
        w.zeroeb_U_word_offsets, w.zeroeb_V_word_offsets,
        w.zeroeb_count_U, w.zeroeb_count_V, w.mask_word_count);
    cudaEventRecord(w.stage_stop[2]);

    // Stage 4: ordered compaction of the zero-EB values.
    constexpr int compact_block = 256;
    constexpr int compact_warps = compact_block / 32;
    const int compact_grid = static_cast<int>((w.mask_word_count + compact_warps - 1) / compact_warps);
    cudaEventRecord(w.stage_start[3]);
    kernel_compact_zeroeb_values_pair_by_word<float><<<compact_grid, compact_block>>>(
        w.dU, w.dV, w.zeroeb_mask_U, w.zeroeb_mask_V,
        w.zeroeb_U_word_offsets, w.zeroeb_V_word_offsets,
        w.zeroeb_val_U, w.zeroeb_val_V, w.n, w.mask_word_count);
    cudaEventRecord(w.stage_stop[3]);

    // Stage 5: one fixed-length kernel per component, bounds taken from the tile levels.
    const flb_levels levels_U = {
        w.tile_eq_dEb_U, flcpsz_tile_shift(w.tile_dim), static_cast<uint32_t>(w.tile_cols)};
    const flb_levels levels_V = {
        w.tile_eq_dEb_V, flcpsz_tile_shift(w.tile_dim), static_cast<uint32_t>(w.tile_cols)};
    cudaEventRecord(w.stage_start[4]);
    const int launch_U = flb_compress_launch(
        w.flb_U, w.dU, w.r1, w.r2, max_pwr_eb, -1.0, w.stream_U, 0, 0, nullptr, &levels_U);
    const int launch_V = flb_compress_launch(
        w.flb_V, w.dV, w.r1, w.r2, max_pwr_eb, -1.0, w.stream_V, 0, 0, nullptr, &levels_V);
    cudaEventRecord(w.stage_stop[4]);
    if (launch_U != 0 || launch_V != 0) throw std::runtime_error("FLB kernel launch failed");

    // The only CPU round trip: the two stream sizes (read from mapped host memory after a synchronize).
    times.stream_bytes_U = flb_compress_finish(w.flb_U, w.stream_U);
    times.stream_bytes_V = flb_compress_finish(w.flb_V, w.stream_V);
    if (times.stream_bytes_U == 0 || times.stream_bytes_V == 0) {
        throw std::runtime_error("FLB compression failed");
    }
    cp_cuda_check(cudaGetLastError(), "compression kernels");

    cudaEventElapsedTime(&times.derive_eb, w.stage_start[0], w.stage_stop[0]);
    cudaEventElapsedTime(&times.special_classify, w.stage_start[1], w.stage_stop[1]);
    cudaEventElapsedTime(&times.word_scan, w.stage_start[2], w.stage_stop[2]);
    cudaEventElapsedTime(&times.zero_compact, w.stage_start[3], w.stage_stop[3]);
    cudaEventElapsedTime(&times.fixed_length, w.stage_start[4], w.stage_stop[4]);
}

void print_stage_times(const CpCompressTimes& t, size_t n)
{
    const double input_bytes = static_cast<double>(n) * 2.0 * sizeof(float);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const float total = t.derive_eb + t.special_classify + t.word_scan + t.zero_compact + t.fixed_length;
    printf("COMPRESS_TIME (GPU kernels only)\n");
    printf("  derive_eb  : %8.3f ms  (derive per-point EB IDs)\n", t.derive_eb);
    printf("  special_cls: %8.3f ms  (land/zeroEB masks + tile minimum EB)\n", t.special_classify);
    printf("  word_scan  : %8.3f ms  (mask popcount + CUB U/V prefix scans)\n", t.word_scan);
    printf("  zero_pack  : %8.3f ms  (ordered U/V zeroEB compaction)\n", t.zero_compact);
    printf("  fl_encode  : %8.3f ms  (U/V fixed-length kernels: quantize + predict + pack)\n", t.fixed_length);
    printf("  total      : %8.3f ms  (%.2f GiB/s)\n\n", total, input_bytes / gib / (total / 1000.0));
}

void print_stream_stats(const char* name, const uint8_t* d_stream)
{
    flb_header header;
    flb_stats stats;
    if (flb_read_header(d_stream, &header) != 0 || flb_stream_stats(d_stream, header, &stats) != 0) {
        printf("  %s: statistics unavailable\n", name);
        return;
    }
    printf("  %s: blocks=%llu  all-zero=%llu  anchor=%llu  verbatim=%llu  mean width=%.2f bits\n",
           name,
           static_cast<unsigned long long>(stats.blocks),
           static_cast<unsigned long long>(stats.zero_blocks),
           static_cast<unsigned long long>(stats.anchor_blocks),
           static_cast<unsigned long long>(stats.raw_blocks), stats.mean_width);
}

// Download every compressed segment and write the .flcpsz file. Outside the GPU-resident timer.
double download_and_write_flcpsz(
    const char* fname, const CpCompressionWorkspace2D& w, float max_pwr_eb,
    const CpCompressTimes& times, double* out_download_seconds)
{
    using Clock = std::chrono::steady_clock;
    const auto download_start = Clock::now();
    uint32_t zeroeb_count_U = 0, zeroeb_count_V = 0, land_count = 0;
    cudaMemcpy(&zeroeb_count_U, w.zeroeb_count_U, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&zeroeb_count_V, w.zeroeb_count_V, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&land_count, w.land_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    std::vector<uint8_t> stream_U(times.stream_bytes_U), stream_V(times.stream_bytes_V);
    std::vector<uint8_t> tile_U(w.tile_count), tile_V(w.tile_count);
    cudaMemcpy(stream_U.data(), w.stream_U, stream_U.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(stream_V.data(), w.stream_V, stream_V.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(tile_U.data(), w.tile_eq_dEb_U, tile_U.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(tile_V.data(), w.tile_eq_dEb_V, tile_V.size(), cudaMemcpyDeviceToHost);

    const size_t land_bytes = land_count ? w.land_bitpack_capacity : 0;
    const size_t mask_bytes_U = zeroeb_count_U ? w.mask_bytes : 0;
    const size_t mask_bytes_V = zeroeb_count_V ? w.mask_bytes : 0;
    std::vector<uint8_t> land(land_bytes), mask_U(mask_bytes_U), mask_V(mask_bytes_V);
    std::vector<float> val_U(zeroeb_count_U), val_V(zeroeb_count_V);
    if (land_bytes) cudaMemcpy(land.data(), w.land_mask, land_bytes, cudaMemcpyDeviceToHost);
    if (zeroeb_count_U) {
        cudaMemcpy(mask_U.data(), w.zeroeb_mask_U, mask_bytes_U, cudaMemcpyDeviceToHost);
        cudaMemcpy(val_U.data(), w.zeroeb_val_U, zeroeb_count_U * sizeof(float), cudaMemcpyDeviceToHost);
    }
    if (zeroeb_count_V) {
        cudaMemcpy(mask_V.data(), w.zeroeb_mask_V, mask_bytes_V, cudaMemcpyDeviceToHost);
        cudaMemcpy(val_V.data(), w.zeroeb_val_V, zeroeb_count_V * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cp_cuda_check(cudaGetLastError(), "download compressed segments");
    if (out_download_seconds) {
        *out_download_seconds = std::chrono::duration<double>(Clock::now() - download_start).count();
    }

    FlcpszHeader header{};
    flcpsz_set_magic(header);
    header.r1 = w.r1;
    header.r2 = w.r2;
    header.max_pwr_eb = max_pwr_eb;
    header.tile_dim = w.tile_dim;
    header.zeroeb_count_U = zeroeb_count_U;
    header.zeroeb_count_V = zeroeb_count_V;
    header.stream_bytes[0] = stream_U.size();
    header.stream_bytes[1] = stream_V.size();
    header.tile_bytes = w.tile_count;
    header.land_bitpack_bytes = land_bytes;

    const size_t special_U = mask_bytes_U + zeroeb_count_U * sizeof(float);
    const size_t special_V = mask_bytes_V + zeroeb_count_V * sizeof(float);
    const size_t compressed_U = stream_U.size() + tile_U.size() + special_U;
    const size_t compressed_V = stream_V.size() + tile_V.size() + special_V;
    const size_t total_bytes = sizeof(header) + land_bytes + compressed_U + compressed_V;
    auto pct = [&](size_t bytes) { return bytes * 100.0 / total_bytes; };

    printf("COMPRESSED_RESULT\n");
    printf("  zeroeb_U=%u  zeroeb_V=%u  land=%u  tile=%ux%u\n",
           zeroeb_count_U, zeroeb_count_V, land_count, w.tile_dim, w.tile_dim);
    printf("  payload fl_U       : %zu bytes (%.1f%%)\n", stream_U.size(), pct(stream_U.size()));
    printf("  payload fl_V       : %zu bytes (%.1f%%)\n", stream_V.size(), pct(stream_V.size()));
    printf("  payload tile_dEb_U : %zu bytes (%.1f%%)\n", tile_U.size(), pct(tile_U.size()));
    printf("  payload tile_dEb_V : %zu bytes (%.1f%%)\n", tile_V.size(), pct(tile_V.size()));
    printf("  land bitpack       : %zu bytes (%.1f%%)\n", land_bytes, pct(land_bytes));
    printf("  special U (zeroeb=%u mask/val): %zu bytes (%.1f%%)\n", zeroeb_count_U, special_U, pct(special_U));
    printf("    zeroeb U mask    : %zu bytes\n", mask_bytes_U);
    printf("  special V (zeroeb=%u mask/val): %zu bytes (%.1f%%)\n", zeroeb_count_V, special_V, pct(special_V));
    printf("    zeroeb V mask    : %zu bytes\n", mask_bytes_V);
    printf("  total              : %zu bytes\n", total_bytes);
    printf("FL_STREAM_STATS (8x8 blocks)\n");
    print_stream_stats("U", w.stream_U);
    print_stream_stats("V", w.stream_V);

    const auto write_start = Clock::now();
    FILE* file = fopen(fname, "wb");
    if (!file) {
        fprintf(stderr, "Cannot open %s for writing\n", fname);
        return -1.0;
    }
    bool ok = true;
    auto put = [&](const void* data, size_t bytes) {
        if (bytes != 0 && fwrite(data, 1, bytes, file) != bytes) ok = false;
    };
    put(&header, sizeof(header));
    put(stream_U.data(), stream_U.size());
    put(stream_V.data(), stream_V.size());
    put(tile_U.data(), tile_U.size());
    put(tile_V.data(), tile_V.size());
    put(land.data(), land.size());
    put(mask_U.data(), mask_U.size());
    put(val_U.data(), val_U.size() * sizeof(float));
    put(mask_V.data(), mask_V.size());
    put(val_V.data(), val_V.size() * sizeof(float));
    if (fclose(file) != 0) ok = false;
    const double write_seconds = std::chrono::duration<double>(Clock::now() - write_start).count();
    if (!ok) {
        fprintf(stderr, "Failed while writing %s\n", fname);
        return -1.0;
    }
    printf("Written %s\n", fname);

    const size_t original_field_bytes = w.n * sizeof(float);
    printf("COMPUTE_RATIO\n");
    printf("U compression ratio: %f\n", static_cast<double>(original_field_bytes) / compressed_U);
    printf("V compression ratio: %f\n", static_cast<double>(original_field_bytes) / compressed_V);
    printf("Overall compression ratio: %f\n\n", static_cast<double>(2 * original_field_bytes) / total_bytes);
    return write_seconds;
}

// One untimed compression of a small synthetic field before the measured one: it absorbs CUDA context
// creation, module loading and the first launch of every kernel (same role as in V1.5).
double warmup_offline_compress(uint32_t tile_dim)
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    constexpr size_t warm_r1 = 64, warm_r2 = 64, warm_n = warm_r1 * warm_r2;
    std::vector<float> h_u(warm_n), h_v(warm_n);
    for (size_t i = 0; i < warm_n; ++i) {
        h_u[i] = 1.0f + 0.5f * sinf(static_cast<float>(i) * 0.037f);
        h_v[i] = 1.0f + 0.5f * cosf(static_cast<float>(i) * 0.053f);
    }
    {
        CpCompressionWorkspace2D workspace(warm_r1, warm_r2, tile_dim);
        cudaMemcpy(workspace.dU, h_u.data(), warm_n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(workspace.dV, h_v.data(), warm_n * sizeof(float), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        CpCompressTimes times;
        sz_compress_cp_preserve_2d_offline_gpu(workspace, 0.1f, times);
        cudaDeviceSynchronize();
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool read_field(const char* filename, size_t expected, std::vector<float>& values)
{
    FILE* file = fopen(filename, "rb");
    if (!file) {
        fprintf(stderr, "Cannot open %s\n", filename);
        return false;
    }
    fseek(file, 0, SEEK_END);
    const long bytes = ftell(file);
    fseek(file, 0, SEEK_SET);
    if (bytes < 0 || static_cast<size_t>(bytes) != expected * sizeof(float)) {
        fprintf(stderr, "%s holds %ld bytes; expected %zu floats\n", filename, bytes, expected);
        fclose(file);
        return false;
    }
    values.resize(expected);
    const bool ok = fread(values.data(), sizeof(float), expected, file) == expected;
    fclose(file);
    if (!ok) fprintf(stderr, "Cannot read %s\n", filename);
    return ok;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "Usage: %s U.bin V.bin r1 r2 max_relative_eb [tile_dim = 16 | 8 | 32]\n", argv[0]);
        return 1;
    }
    const size_t r1 = strtoull(argv[3], nullptr, 10);
    const size_t r2 = strtoull(argv[4], nullptr, 10);
    const float max_eb = strtof(argv[5], nullptr);
    const uint32_t tile_dim = argc == 7 ? static_cast<uint32_t>(strtoul(argv[6], nullptr, 10)) : 16u;
    if (r1 < 4 || r2 < 4 || r1 > std::numeric_limits<int>::max() / r2) {
        fprintf(stderr, "Invalid dimensions: %s x %s\n", argv[3], argv[4]);
        return 1;
    }
    if (!flcpsz_valid_tile_dim(tile_dim)) {
        fprintf(stderr, "Invalid tile dimension '%s'; expected 8, 16 or 32\n", argv[6]);
        return 1;
    }
    if (!(max_eb > 0.0f) || !std::isfinite(max_eb)) {
        fprintf(stderr, "Invalid error bound '%s'\n", argv[5]);
        return 1;
    }

    using Clock = std::chrono::steady_clock;
    try {
        printf("=== GPU warmup (untimed, synthetic 64x64 field) ===\n");
        const double warmup_seconds = warmup_offline_compress(tile_dim);
        printf("=== warmup done: %.6f s ===\n\n", warmup_seconds);

        const size_t n = r1 * r2;
        std::vector<float> U, V;
        const auto read_start = Clock::now();
        if (!read_field(argv[1], n, U) || !read_field(argv[2], n, V)) return 1;
        const double read_seconds = std::chrono::duration<double>(Clock::now() - read_start).count();

        printf("start Compression (codec=fl, tile=%ux%u)\n", tile_dim, tile_dim);
        CpCompressionWorkspace2D workspace(r1, r2, tile_dim);
        const auto h2d_start = Clock::now();
        cp_cuda_check(cudaMemcpy(workspace.dU, U.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy U to GPU");
        cp_cuda_check(cudaMemcpy(workspace.dV, V.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy V to GPU");
        cp_cuda_check(cudaDeviceSynchronize(), "finish input preparation");
        const double h2d_seconds = std::chrono::duration<double>(Clock::now() - h2d_start).count();
        std::vector<float>().swap(U);
        std::vector<float>().swap(V);

        CpCompressTimes times;
        cp_cuda_check(cudaEventRecord(workspace.e2e_start), "record E2E start");
        const auto resident_start = Clock::now();
        sz_compress_cp_preserve_2d_offline_gpu(workspace, max_eb, times);
        cp_cuda_check(cudaEventRecord(workspace.e2e_stop), "record E2E stop");
        cp_cuda_check(cudaEventSynchronize(workspace.e2e_stop), "finish GPU-resident compression");
        const double resident_wall_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - resident_start).count();
        float resident_event_ms = 0.0f;
        cp_cuda_check(cudaEventElapsedTime(&resident_event_ms, workspace.e2e_start, workspace.e2e_stop),
                      "measure GPU-resident compression");

        print_stage_times(times, n);
        const double input_gib = n * 2.0 * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
        printf("GPU_RESIDENT_E2E (warmed up with RANDOM dataset)\n");
        printf("  boundary   : device inputs/workspace ready -> compressed device segments ready\n");
        printf("  wall       : %8.3f ms  (%.2f GiB/s)\n", resident_wall_ms, input_gib / (resident_wall_ms / 1000.0));
        printf("  CUDA event : %8.3f ms  (same device-ready boundary)\n\n", resident_event_ms);

        const std::string out_name = std::string(argv[1]) + ".flcpsz";
        double d2h_seconds = 0.0;
        const double write_seconds =
            download_and_write_flcpsz(out_name.c_str(), workspace, max_eb, times, &d2h_seconds);
        if (write_seconds < 0.0) return 1;

        printf("GPU_TRANSFER_TIME (excluded from GPU_RESIDENT_E2E)\n");
        printf("  input H2D : %.6f s\n", h2d_seconds);
        printf("  result D2H: %.6f s\n\n", d2h_seconds);
        printf("FILE_IO_TIME\n");
        printf("  read   : %.6f s\n", read_seconds);
        printf("  write  : %.6f s\n", write_seconds);
        return 0;
    }
    catch (const std::exception& error) {
        fprintf(stderr, "Compression failed: %s\n", error.what());
        return 1;
    }
}
