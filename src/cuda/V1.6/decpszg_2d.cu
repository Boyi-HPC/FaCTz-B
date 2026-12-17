// FaCTz-B V1.6 decompressor for .flcpsz files (see flcpsz_2d_format.hpp and V1_6_ANALYSIS.md).
//
// GPU-resident path: one FLB kernel per component rebuilds the quantized field under the tile levels,
// then the zero-EB values are put back and land points are set to zero, exactly as in V1.5.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

#include "flb/flb.h"
#include "flcpsz_2d_format.hpp"

namespace {

void check_cuda(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

struct HostCompressedPayload2D {
    FlcpszHeader header{};
    size_t r1 = 0, r2 = 0, n = 0;
    std::vector<uint8_t> stream_U, stream_V;
    std::vector<uint8_t> tile_U, tile_V;
    std::vector<uint8_t> land_bitpack;
    std::vector<uint8_t> zeroeb_mask_U, zeroeb_mask_V;
    std::vector<float> zeroeb_val_U, zeroeb_val_V;
};

template <typename T>
void read_items(FILE* file, std::vector<T>& values, size_t count, const char* label)
{
    values.resize(count);
    if (count != 0 && fread(values.data(), sizeof(T), count, file) != count) {
        throw std::runtime_error(std::string("Truncated .flcpsz payload: ") + label);
    }
}

// The FLB header of a stream must describe the same field as the container header.
void validate_stream(const std::vector<uint8_t>& stream, size_t r1, size_t r2, const char* label)
{
    flb_header h;
    if (stream.size() < sizeof(h)) throw std::runtime_error(std::string("FLB stream too short: ") + label);
    memcpy(&h, stream.data(), sizeof(h));
    const size_t blocks = ((r1 + 7) / 8) * ((r2 + 7) / 8);
    if (h.magic != FLB_MAGIC || h.version != FLB_VERSION || h.block_log2 != 3 ||
        h.ny != r1 || h.nx != r2 || (h.flags & FLB_FLAG_LEVELS) == 0u ||
        h.total_bytes != stream.size() ||
        stream.size() < FLB_HEADER_BYTES + ((blocks + 3) & ~static_cast<size_t>(3))) {
        throw std::runtime_error(std::string("Invalid FLB stream header: ") + label);
    }
    // The block sizes implied by the rate bytes must add up to the stream size, so that the kernel
    // never reads outside the buffer even if the file is damaged.
    size_t payload_bytes = 0;
    for (size_t b = 0; b < blocks; ++b) payload_bytes += flb_block_bytes(stream[FLB_HEADER_BYTES + b]);
    if (FLB_HEADER_BYTES + ((blocks + 3) & ~static_cast<size_t>(3)) + payload_bytes != stream.size()) {
        throw std::runtime_error(std::string("FLB rate bytes do not match the stream size: ") + label);
    }
}

// The restore kernel indexes a value list by the number of set mask bits in front of a point, so the
// population of a zero-EB mask must equal the stored value count and no bit may lie outside the field.
void validate_zeroeb_mask(const std::vector<uint8_t>& mask, size_t n, size_t count, const char* label)
{
    size_t bits = 0;
    for (const uint8_t byte : mask) bits += static_cast<size_t>(__builtin_popcount(byte));
    for (size_t i = n; i < mask.size() * 8; ++i) {
        if ((mask[i >> 3] >> (i & 7u)) & 1u) {
            throw std::runtime_error(std::string("Zero-EB mask has bits outside the field: ") + label);
        }
    }
    if (bits != count) {
        throw std::runtime_error(std::string("Zero-EB mask does not match the stored value count: ") + label);
    }
}

HostCompressedPayload2D read_flcpsz_file(const char* filename)
{
    FILE* file = fopen(filename, "rb");
    if (!file) throw std::runtime_error(std::string("Cannot open ") + filename);

    HostCompressedPayload2D payload;
    try {
        FlcpszHeader& header = payload.header;
        if (fread(&header, sizeof(header), 1, file) != 1) throw std::runtime_error("Cannot read .flcpsz header");
        if (!flcpsz_has_valid_magic(header)) throw std::runtime_error("Invalid .flcpsz magic");
        if (header.r1 < 4 || header.r2 < 4 ||
            header.r1 > static_cast<uint64_t>(std::numeric_limits<int>::max()) / header.r2) {
            throw std::runtime_error("Invalid dimensions in .flcpsz header");
        }
        if (!flcpsz_valid_tile_dim(header.tile_dim)) throw std::runtime_error("Unsupported tile dimension");
        payload.r1 = static_cast<size_t>(header.r1);
        payload.r2 = static_cast<size_t>(header.r2);
        payload.n = payload.r1 * payload.r2;

        const size_t tile_cols = (payload.r2 + header.tile_dim - 1) / header.tile_dim;
        const size_t tile_rows = (payload.r1 + header.tile_dim - 1) / header.tile_dim;
        const size_t max_stream = flb_max_stream_bytes(payload.r1, payload.r2);
        if (header.tile_bytes != tile_cols * tile_rows) throw std::runtime_error("Invalid tile level payload size");
        if (header.stream_bytes[0] > max_stream || header.stream_bytes[1] > max_stream) {
            throw std::runtime_error("Invalid FLB stream size");
        }
        if (header.zeroeb_count_U > payload.n || header.zeroeb_count_V > payload.n) {
            throw std::runtime_error("Invalid zero-EB count in .flcpsz header");
        }
        if (header.land_bitpack_bytes != 0 && header.land_bitpack_bytes != (payload.n + 7) / 8) {
            throw std::runtime_error("Invalid land bitpack size");
        }

        read_items(file, payload.stream_U, static_cast<size_t>(header.stream_bytes[0]), "U stream");
        read_items(file, payload.stream_V, static_cast<size_t>(header.stream_bytes[1]), "V stream");
        read_items(file, payload.tile_U, static_cast<size_t>(header.tile_bytes), "U tile levels");
        read_items(file, payload.tile_V, static_cast<size_t>(header.tile_bytes), "V tile levels");
        read_items(file, payload.land_bitpack, static_cast<size_t>(header.land_bitpack_bytes), "land bitpack");
        const size_t mask_bytes = flcpsz_mask_bytes(payload.n);
        read_items(file, payload.zeroeb_mask_U, header.zeroeb_count_U ? mask_bytes : 0, "U zero-EB mask");
        read_items(file, payload.zeroeb_val_U, header.zeroeb_count_U, "U zero-EB values");
        read_items(file, payload.zeroeb_mask_V, header.zeroeb_count_V ? mask_bytes : 0, "V zero-EB mask");
        read_items(file, payload.zeroeb_val_V, header.zeroeb_count_V, "V zero-EB values");
        if (fgetc(file) != EOF) throw std::runtime_error("Unexpected data after the last .flcpsz segment");
        fclose(file);
        file = nullptr;

        validate_stream(payload.stream_U, payload.r1, payload.r2, "U");
        validate_stream(payload.stream_V, payload.r1, payload.r2, "V");
        validate_zeroeb_mask(payload.zeroeb_mask_U, payload.n, header.zeroeb_count_U, "U");
        validate_zeroeb_mask(payload.zeroeb_mask_V, payload.n, header.zeroeb_count_V, "V");
        return payload;
    }
    catch (...) {
        if (file) fclose(file);
        throw;
    }
}

// The three restore kernels below are V1.5's (src/cuda/V1.5/decpszg_2d.cu), unchanged.
__global__ void kernel_mask_word_counts_pair(
    const uint32_t* __restrict__ mask_U,
    const uint32_t* __restrict__ mask_V,
    uint32_t* __restrict__ offsets_U,
    uint32_t* __restrict__ offsets_V,
    size_t word_count,
    bool has_U,
    bool has_V)
{
    const size_t word = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (word >= word_count) return;
    offsets_U[word] = has_U ? __popc(mask_U[word]) : 0;
    offsets_V[word] = has_V ? __popc(mask_V[word]) : 0;
}

__global__ void kernel_restore_zeroeb_values_pair(
    const uint32_t* __restrict__ mask_U,
    const uint32_t* __restrict__ mask_V,
    const uint32_t* __restrict__ offsets_U,
    const uint32_t* __restrict__ offsets_V,
    const float* __restrict__ values_U,
    const float* __restrict__ values_V,
    float* __restrict__ output_U,
    float* __restrict__ output_V,
    size_t n,
    bool has_U,
    bool has_V)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t word = i >> 5;
    const unsigned lane = static_cast<unsigned>(i & 31u);
    const uint32_t lower_bits = lane == 0 ? 0u : ((1u << lane) - 1u);
    if (has_U) {
        const uint32_t mask = mask_U[word];
        if ((mask >> lane) & 1u) {
            output_U[i] = values_U[offsets_U[word] + __popc(mask & lower_bits)];
        }
    }
    if (has_V) {
        const uint32_t mask = mask_V[word];
        if ((mask >> lane) & 1u) {
            output_V[i] = values_V[offsets_V[word] + __popc(mask & lower_bits)];
        }
    }
}

__global__ void kernel_restore_land(
    const uint8_t* __restrict__ land_bitpack,
    float* __restrict__ output_U,
    float* __restrict__ output_V,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && (land_bitpack[i >> 3] & (1u << (i & 7u)))) {
        output_U[i] = 0.0f;
        output_V[i] = 0.0f;
    }
}

struct GpuDecompressionWorkspace2D {
    size_t r1 = 0, r2 = 0, n = 0;
    uint32_t tile_dim = 0;
    size_t tile_cols = 0;
    size_t mask_word_count = 0;
    uint32_t zeroeb_count_U = 0, zeroeb_count_V = 0;
    flb_header header_U{}, header_V{};

    uint8_t* d_stream_U = nullptr;
    uint8_t* d_stream_V = nullptr;
    uint8_t* d_tile_U = nullptr;
    uint8_t* d_tile_V = nullptr;
    uint32_t* d_zeroeb_mask_U = nullptr;
    uint32_t* d_zeroeb_mask_V = nullptr;
    float* d_zeroeb_val_U = nullptr;
    float* d_zeroeb_val_V = nullptr;
    uint32_t* d_zeroeb_offsets_U = nullptr;
    uint32_t* d_zeroeb_offsets_V = nullptr;
    void* d_scan_temp = nullptr;
    size_t scan_temp_bytes = 0;
    uint8_t* d_land_bitpack = nullptr;
    float* d_output_U = nullptr;
    float* d_output_V = nullptr;
    flb_workspace* flb = nullptr;
    cudaEvent_t e2e_start = nullptr;
    cudaEvent_t e2e_stop = nullptr;

    explicit GpuDecompressionWorkspace2D(const HostCompressedPayload2D& payload)
        : r1(payload.r1), r2(payload.r2), n(payload.n), tile_dim(payload.header.tile_dim),
          zeroeb_count_U(payload.header.zeroeb_count_U), zeroeb_count_V(payload.header.zeroeb_count_V)
    {
        tile_cols = (r2 + tile_dim - 1) / tile_dim;
        mask_word_count = (n + 31) / 32;
        memcpy(&header_U, payload.stream_U.data(), sizeof(header_U));
        memcpy(&header_V, payload.stream_V.data(), sizeof(header_V));
        try {
            check_cuda(cudaEventCreate(&e2e_start), "create decode E2E start event");
            check_cuda(cudaEventCreate(&e2e_stop), "create decode E2E stop event");
            upload_stream(payload.stream_U, &d_stream_U, "U stream");
            upload_stream(payload.stream_V, &d_stream_V, "V stream");
            upload(payload.tile_U, &d_tile_U, "U tile levels");
            upload(payload.tile_V, &d_tile_V, "V tile levels");
            if (zeroeb_count_U || zeroeb_count_V) {
                const size_t bytes = mask_word_count * sizeof(uint32_t);
                check_cuda(cudaMalloc(&d_zeroeb_offsets_U, bytes), "allocate U zeroEB offsets");
                check_cuda(cudaMalloc(&d_zeroeb_offsets_V, bytes), "allocate V zeroEB offsets");
                check_cuda(cub::DeviceScan::ExclusiveSum(
                               nullptr, scan_temp_bytes, d_zeroeb_offsets_U, d_zeroeb_offsets_U,
                               static_cast<int>(mask_word_count)),
                           "query CUB scan workspace");
                check_cuda(cudaMalloc(&d_scan_temp, scan_temp_bytes), "allocate CUB scan workspace");
            }
            if (zeroeb_count_U) {
                upload(payload.zeroeb_mask_U, &d_zeroeb_mask_U, "U zeroEB mask");
                upload(payload.zeroeb_val_U, &d_zeroeb_val_U, "U zeroEB values");
            }
            if (zeroeb_count_V) {
                upload(payload.zeroeb_mask_V, &d_zeroeb_mask_V, "V zeroEB mask");
                upload(payload.zeroeb_val_V, &d_zeroeb_val_V, "V zeroEB values");
            }
            if (!payload.land_bitpack.empty()) upload(payload.land_bitpack, &d_land_bitpack, "land bitpack");
            check_cuda(cudaMalloc(&d_output_U, n * sizeof(float)), "allocate recovered U");
            check_cuda(cudaMalloc(&d_output_V, n * sizeof(float)), "allocate recovered V");
            flb = flb_create(r1, r2);
            if (!flb) throw std::runtime_error("allocate FLB workspace");
            check_cuda(cudaDeviceSynchronize(), "finish decompression preparation");
        }
        catch (...) {
            release();
            throw;
        }
    }

    GpuDecompressionWorkspace2D(const GpuDecompressionWorkspace2D&) = delete;
    GpuDecompressionWorkspace2D& operator=(const GpuDecompressionWorkspace2D&) = delete;
    ~GpuDecompressionWorkspace2D() { release(); }

private:
    template <typename T, typename D>
    void upload(const std::vector<T>& host, D** device, const char* label)
    {
        const size_t bytes = host.size() * sizeof(T);
        check_cuda(cudaMalloc(device, bytes ? bytes : 1), label);
        if (bytes) check_cuda(cudaMemcpy(*device, host.data(), bytes, cudaMemcpyHostToDevice), label);
    }

    // The FLB reader loads whole 32-bit words and may touch a few bytes past the stream: add zeroed slack.
    void upload_stream(const std::vector<uint8_t>& host, uint8_t** device, const char* label)
    {
        constexpr size_t slack = 64;
        check_cuda(cudaMalloc(device, host.size() + slack), label);
        check_cuda(cudaMemset(*device + host.size(), 0, slack), label);
        check_cuda(cudaMemcpy(*device, host.data(), host.size(), cudaMemcpyHostToDevice), label);
    }

    void release()
    {
        if (e2e_start) cudaEventDestroy(e2e_start);
        if (e2e_stop) cudaEventDestroy(e2e_stop);
        e2e_start = e2e_stop = nullptr;
        flb_destroy(flb);
        flb = nullptr;
        void* buffers[] = {
            d_output_V, d_output_U, d_land_bitpack, d_scan_temp, d_zeroeb_offsets_V, d_zeroeb_offsets_U,
            d_zeroeb_val_V, d_zeroeb_val_U, d_zeroeb_mask_V, d_zeroeb_mask_U,
            d_tile_V, d_tile_U, d_stream_V, d_stream_U};
        for (void* buffer : buffers) {
            if (buffer) cudaFree(buffer);
        }
        d_output_V = d_output_U = nullptr;
        d_land_bitpack = nullptr;
        d_scan_temp = nullptr;
        d_zeroeb_offsets_V = d_zeroeb_offsets_U = nullptr;
        d_zeroeb_val_V = d_zeroeb_val_U = nullptr;
        d_zeroeb_mask_V = d_zeroeb_mask_U = nullptr;
        d_tile_V = d_tile_U = d_stream_V = d_stream_U = nullptr;
    }
};

// GPU-resident boundary: all compressed segments are on the device and every output/scratch allocation
// exists. On return (after the caller synchronizes) recovered U/V are in workspace.d_output_U/V.
void decompress_flcpsz(GpuDecompressionWorkspace2D& workspace)
{
    const flb_levels levels_U = {
        workspace.d_tile_U, flcpsz_tile_shift(workspace.tile_dim), static_cast<uint32_t>(workspace.tile_cols)};
    const flb_levels levels_V = {
        workspace.d_tile_V, flcpsz_tile_shift(workspace.tile_dim), static_cast<uint32_t>(workspace.tile_cols)};
    if (flb_decompress(workspace.flb, workspace.d_stream_U, workspace.header_U, workspace.d_output_U,
                       0, nullptr, &levels_U) != 0 ||
        flb_decompress(workspace.flb, workspace.d_stream_V, workspace.header_V, workspace.d_output_V,
                       0, nullptr, &levels_V) != 0) {
        throw std::runtime_error("FLB decompression kernel launch failed");
    }

    constexpr int block_size = 256;
    const int data_grid = static_cast<int>((workspace.n + block_size - 1) / block_size);
    const bool has_zeroeb_U = workspace.zeroeb_count_U != 0;
    const bool has_zeroeb_V = workspace.zeroeb_count_V != 0;
    if (has_zeroeb_U || has_zeroeb_V) {
        const int word_grid = static_cast<int>((workspace.mask_word_count + block_size - 1) / block_size);
        kernel_mask_word_counts_pair<<<word_grid, block_size>>>(
            workspace.d_zeroeb_mask_U, workspace.d_zeroeb_mask_V,
            workspace.d_zeroeb_offsets_U, workspace.d_zeroeb_offsets_V,
            workspace.mask_word_count, has_zeroeb_U, has_zeroeb_V);
        check_cuda(cub::DeviceScan::ExclusiveSum(
                       workspace.d_scan_temp, workspace.scan_temp_bytes,
                       workspace.d_zeroeb_offsets_U, workspace.d_zeroeb_offsets_U,
                       static_cast<int>(workspace.mask_word_count)),
                   "scan U zeroEB mask words");
        check_cuda(cub::DeviceScan::ExclusiveSum(
                       workspace.d_scan_temp, workspace.scan_temp_bytes,
                       workspace.d_zeroeb_offsets_V, workspace.d_zeroeb_offsets_V,
                       static_cast<int>(workspace.mask_word_count)),
                   "scan V zeroEB mask words");
        kernel_restore_zeroeb_values_pair<<<data_grid, block_size>>>(
            workspace.d_zeroeb_mask_U, workspace.d_zeroeb_mask_V,
            workspace.d_zeroeb_offsets_U, workspace.d_zeroeb_offsets_V,
            workspace.d_zeroeb_val_U, workspace.d_zeroeb_val_V,
            workspace.d_output_U, workspace.d_output_V,
            workspace.n, has_zeroeb_U, has_zeroeb_V);
    }
    if (workspace.d_land_bitpack) {
        kernel_restore_land<<<data_grid, block_size>>>(
            workspace.d_land_bitpack, workspace.d_output_U, workspace.d_output_V, workspace.n);
    }
    check_cuda(cudaGetLastError(), "launch decompression kernels");
}

void write_field(const char* filename, const std::vector<float>& values)
{
    std::ofstream output(filename, std::ios::binary);
    if (!output) throw std::runtime_error(std::string("Cannot open output file: ") + filename);
    output.write(reinterpret_cast<const char*>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!output) throw std::runtime_error(std::string("Failed to write output file: ") + filename);
}

// One untimed decompression of a small synthetic payload (encoded in-process), same role as in V1.5.
double warmup_offline_decompress()
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    constexpr size_t warm_r1 = 256, warm_r2 = 256, warm_n = warm_r1 * warm_r2;
    constexpr uint32_t warm_tile = 16;
    const size_t tile_cols = warm_r2 / warm_tile, tile_rows = warm_r1 / warm_tile;

    std::vector<float> field(warm_n);
    for (size_t i = 0; i < warm_n; ++i) field[i] = 1.0f + 0.5f * sinf(static_cast<float>(i) * 0.037f);
    std::vector<uint8_t> levels(tile_cols * tile_rows, uint8_t{3});

    float* d_field = nullptr;
    uint8_t* d_levels = nullptr;
    uint8_t* d_stream = nullptr;
    check_cuda(cudaMalloc(&d_field, warm_n * sizeof(float)), "allocate warmup field");
    check_cuda(cudaMalloc(&d_levels, levels.size()), "allocate warmup levels");
    check_cuda(cudaMalloc(&d_stream, flb_max_stream_bytes(warm_r1, warm_r2)), "allocate warmup stream");
    cudaMemcpy(d_field, field.data(), warm_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_levels, levels.data(), levels.size(), cudaMemcpyHostToDevice);

    HostCompressedPayload2D payload;
    payload.r1 = warm_r1;
    payload.r2 = warm_r2;
    payload.n = warm_n;
    {
        flb_workspace* encoder = flb_create(warm_r1, warm_r2);
        const flb_levels lv = {d_levels, flcpsz_tile_shift(warm_tile), static_cast<uint32_t>(tile_cols)};
        const size_t bytes = encoder
            ? flb_compress(encoder, d_field, warm_r1, warm_r2, 0.1, -1.0, d_stream, 0, 0, nullptr, &lv) : 0;
        flb_destroy(encoder);
        if (bytes == 0) throw std::runtime_error("warmup encode failed");
        payload.stream_U.resize(bytes);
        cudaMemcpy(payload.stream_U.data(), d_stream, bytes, cudaMemcpyDeviceToHost);
        payload.stream_V = payload.stream_U;
    }
    cudaFree(d_stream);
    cudaFree(d_levels);
    cudaFree(d_field);

    payload.tile_U = levels;
    payload.tile_V = levels;
    // A few zero-EB points and land points so that every restore kernel runs once.
    const size_t mask_bytes = flcpsz_mask_bytes(warm_n);
    payload.zeroeb_mask_U.assign(mask_bytes, 0);
    payload.zeroeb_mask_V.assign(mask_bytes, 0);
    payload.zeroeb_mask_U[0] = 0x0f;
    payload.zeroeb_mask_V[4] = 0xf0;
    payload.zeroeb_val_U.assign(4, 1.0f);
    payload.zeroeb_val_V.assign(4, 2.0f);
    payload.land_bitpack.assign((warm_n + 7) / 8, 0);
    payload.land_bitpack[16] = 0xff;
    payload.header.r1 = warm_r1;
    payload.header.r2 = warm_r2;
    payload.header.tile_dim = warm_tile;
    payload.header.zeroeb_count_U = 4;
    payload.header.zeroeb_count_V = 4;
    {
        GpuDecompressionWorkspace2D workspace(payload);
        decompress_flcpsz(workspace);
        check_cuda(cudaDeviceSynchronize(), "finish warmup decompression");
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 4) {
        fprintf(stderr, "Usage: %s input.flcpsz U.out V.out\n", argv[0]);
        return 1;
    }

    using Clock = std::chrono::steady_clock;
    try {
        printf("=== GPU warmup (untimed, synthetic 256x256 payload) ===\n");
        const double warmup_seconds = warmup_offline_decompress();
        printf("=== warmup done: %.6f s ===\n\n", warmup_seconds);

        const auto read_start = Clock::now();
        const HostCompressedPayload2D payload = read_flcpsz_file(argv[1]);
        const auto read_stop = Clock::now();
        printf("Decompress: codec=fl r1=%zu r2=%zu  tile=%u  zeb_U=%u  zeb_V=%u\n",
               payload.r1, payload.r2, payload.header.tile_dim,
               payload.header.zeroeb_count_U, payload.header.zeroeb_count_V);
        printf("  FL streams: U=%zu bytes  V=%zu bytes;  tile levels: %zu bytes each\n",
               payload.stream_U.size(), payload.stream_V.size(), payload.tile_U.size());

        const auto prepare_start = Clock::now();
        GpuDecompressionWorkspace2D workspace(payload);
        const auto prepare_stop = Clock::now();

        check_cuda(cudaEventRecord(workspace.e2e_start), "record decompression E2E start");
        const auto resident_start = Clock::now();
        decompress_flcpsz(workspace);
        check_cuda(cudaEventRecord(workspace.e2e_stop), "record decompression E2E stop");
        check_cuda(cudaEventSynchronize(workspace.e2e_stop), "finish GPU-resident decompression");
        const auto resident_stop = Clock::now();

        float resident_event_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&resident_event_ms, workspace.e2e_start, workspace.e2e_stop),
                   "measure GPU-resident decompression");
        const double resident_wall_ms =
            std::chrono::duration<double, std::milli>(resident_stop - resident_start).count();
        const double output_gib = payload.n * 2.0 * sizeof(float) / (1024.0 * 1024.0 * 1024.0);
        printf("\nGPU_RESIDENT_DECOMPRESSION_E2E (warmed up with RANDOM dataset)\n");
        printf("  boundary   : compressed device segments ready -> recovered U/V ready on GPU\n");
        printf("  wall       : %8.3f ms  (%.2f GiB/s)\n", resident_wall_ms, output_gib / (resident_wall_ms / 1000.0));
        printf("  CUDA event : %8.3f ms  (same device-ready boundary)\n\n", resident_event_ms);

        const auto d2h_start = Clock::now();
        std::vector<float> host_U(payload.n), host_V(payload.n);
        check_cuda(cudaMemcpy(host_U.data(), workspace.d_output_U, payload.n * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "download recovered U");
        check_cuda(cudaMemcpy(host_V.data(), workspace.d_output_V, payload.n * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "download recovered V");
        const auto d2h_stop = Clock::now();
        write_field(argv[2], host_U);
        write_field(argv[3], host_V);
        const auto write_stop = Clock::now();

        printf("DECOMPRESSION_PREPARE_TIME (excluded from GPU-resident E2E)\n");
        printf("  file read                 : %.6f s\n",
               std::chrono::duration<double>(read_stop - read_start).count());
        printf("  alloc + H2D + init/config : %.6f s\n\n",
               std::chrono::duration<double>(prepare_stop - prepare_start).count());
        printf("RECOVERED_OUTPUT_TIME (excluded from GPU-resident E2E)\n");
        printf("  recovered D2H : %.6f s\n", std::chrono::duration<double>(d2h_stop - d2h_start).count());
        printf("  file write    : %.6f s\n", std::chrono::duration<double>(write_stop - d2h_stop).count());
        printf("Written %s\nWritten %s\n", argv[2], argv[3]);
        return 0;
    }
    catch (const std::exception& error) {
        fprintf(stderr, "Decompression failed: %s\n", error.what());
        return 1;
    }
}
