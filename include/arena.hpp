#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ltx_strata {

enum class ErrorCode : int32_t {
    OK = 0,
    ERR_CUDA_OOM = -1,
    ERR_HOST_OOM = -2,
    ERR_ARENA_EXHAUSTED = -3,
    ERR_INVALID_TIER = -4,
    ERR_IO_FAILED = -5,
    ERR_INVALID_SHAPE = -6
};

enum class DType : uint8_t {
    BF16 = 0,
    FP16 = 1,
    FP8_E4M3 = 2,
    FP32 = 3
};

enum class VramTier : uint8_t {
    AUTO = 0,
    TIER_12GB = 1, // RTX 3060 (10.5 GB usable pool)
    TIER_16GB = 2, // RTX 4060 Ti (14.5 GB usable pool)
    TIER_24GB = 3  // RTX 3090/4090 (22.0 GB usable pool)
};

struct VramTierConfig {
    VramTier tier;
    size_t total_pool_bytes;
    size_t slot_compute_bytes;
    size_t slot_prefetch_bytes;
    size_t slot_activations_bytes;
    size_t slot_io_bytes;
    uint32_t default_chunk_pixel_frames;
    uint32_t default_chunk_carry_frames;
    uint32_t default_vae_decode_chunk;

    static constexpr VramTierConfig from_tier(VramTier t) noexcept {
        constexpr size_t MB = 1024ULL * 1024ULL;
        switch (t) {
            case VramTier::TIER_12GB:
                return {t, 10752 * MB, 1228 * MB, 1228 * MB, 5224 * MB, 3072 * MB, 81, 17, 8};
            case VramTier::TIER_24GB:
                return {t, 22528 * MB, 2048 * MB, 2048 * MB, 14336 * MB, 4096 * MB, 257, 25, 16};
            case VramTier::TIER_16GB:
            default:
                return {VramTier::TIER_16GB, 14848 * MB, 1536 * MB, 1536 * MB, 7680 * MB, 4096 * MB, 121, 17, 16};
        }
    }
};

struct TensorView {
    void* data = nullptr;
    DType dtype = DType::BF16;
    uint8_t ndim = 0;
    int64_t shape[6] = {0, 0, 0, 0, 0, 0};
    size_t byte_size = 0;
    bool is_device = false;
};

// Pre-allocated page-locked DDR4 arena (zero dynamic allocations in render loop)
class HostPinnedArena {
public:
    HostPinnedArena() = default;
    ~HostPinnedArena();

    HostPinnedArena(const HostPinnedArena&) = delete;
    HostPinnedArena& operator=(const HostPinnedArena&) = delete;

    ErrorCode init(size_t capacity_bytes) noexcept;
    void destroy() noexcept;

    // 256-byte aligned bump allocation
    ErrorCode alloc(size_t bytes, void** out_ptr) noexcept;

    // Watermark helpers for transient stage buffers
    size_t mark() const noexcept { return offset_; }
    void reset_to(size_t watermark) noexcept { offset_ = watermark; }
    void reset_all() noexcept { offset_ = 0; }

    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

// Static partitioned VRAM workspace for double-buffered PCIe block streaming
class VramArena {
public:
    VramArena() = default;
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    ErrorCode init(VramTier requested_tier, int device_id = 0) noexcept;
    void destroy() noexcept;

    // Swaps slot_compute and slot_prefetch pointers at DiT block boundaries
    void swap_block_slots() noexcept {
        uint8_t* tmp = slot_compute_;
        slot_compute_ = slot_prefetch_;
        slot_prefetch_ = tmp;
    }

    const VramTierConfig& config() const noexcept { return config_; }
    uint8_t* slot_compute() const noexcept { return slot_compute_; }
    uint8_t* slot_prefetch() const noexcept { return slot_prefetch_; }
    uint8_t* slot_activations() const noexcept { return slot_activations_; }
    uint8_t* slot_io() const noexcept { return slot_io_; }

private:
    int device_id_ = 0;
    VramTierConfig config_{};
    uint8_t* base_ = nullptr;
    uint8_t* slot_compute_ = nullptr;
    uint8_t* slot_prefetch_ = nullptr;
    uint8_t* slot_activations_ = nullptr;
    uint8_t* slot_io_ = nullptr;
};

} // namespace ltx_strata