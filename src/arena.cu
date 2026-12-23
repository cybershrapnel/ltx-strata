// ltx-strata :: arena.cu
// Implementation of the locked arena contract (include/arena.hpp):
//   HostPinnedArena — page-locked DDR4 arena for chunk paging (cudaHostAlloc)
//   VramArena       — static VRAM partitions per tier profile (cudaMalloc)
// Zero malloc/new/cudaMalloc after init(), per the engine design rules.

#include "arena.hpp"

#include <cuda_runtime.h>

namespace ltx_strata {

// ------------------------------------------------------- HostPinnedArena ----

HostPinnedArena::~HostPinnedArena() { destroy(); }

ErrorCode HostPinnedArena::init(size_t capacity_bytes) noexcept {
    if (base_) destroy();
    if (capacity_bytes == 0) return ErrorCode::ERR_INVALID_SHAPE;
    void* p = nullptr;
    cudaError_t rc = cudaHostAlloc(&p, capacity_bytes, cudaHostAllocDefault);
    if (rc != cudaSuccess || !p) return ErrorCode::ERR_CUDA_OOM;
    base_ = reinterpret_cast<uint8_t*>(p);
    capacity_ = capacity_bytes;
    offset_ = 0;
    return ErrorCode::OK;
}

void HostPinnedArena::destroy() noexcept {
    if (base_) {
        cudaFreeHost(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
}

ErrorCode HostPinnedArena::alloc(size_t bytes, void** out_ptr) noexcept {
    if (!out_ptr) return ErrorCode::ERR_ARENA_EXHAUSTED;
    uintptr_t aligned = (offset_ + 255) & ~(uintptr_t)255; // 256-byte alignment
    if (aligned + bytes > capacity_) return ErrorCode::ERR_ARENA_EXHAUSTED;
    *out_ptr = base_ + aligned;
    offset_ = aligned + bytes;
    return ErrorCode::OK;
}

// ------------------------------------------------------------- VramArena ----

VramArena::~VramArena() { destroy(); }

ErrorCode VramArena::init(VramTier requested_tier, int device_id) noexcept {
    if (base_) destroy();

    cudaError_t rc = cudaSetDevice(device_id);
    // The locked ErrorCode enum has no device-specific member; an unusable
    // device falls under ERR_INVALID_TIER (bad configuration for this box).
    if (rc != cudaSuccess) return ErrorCode::ERR_INVALID_TIER;

    cudaDeviceProp prop{};
    rc = cudaGetDeviceProperties(&prop, device_id);
    if (rc != cudaSuccess) return ErrorCode::ERR_INVALID_TIER;

    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);

    VramTier tier = requested_tier;
    if (tier == VramTier::AUTO) {
        const size_t GiB = 1024ull * 1024ull * 1024ull;
        if (total_bytes >= 23ull * GiB)      tier = VramTier::TIER_24GB;
        else if (total_bytes >= 15ull * GiB) tier = VramTier::TIER_16GB;
        else                                 tier = VramTier::TIER_12GB;
    }
    config_ = VramTierConfig::from_tier(tier);

    if (free_bytes < config_.total_pool_bytes) return ErrorCode::ERR_CUDA_OOM;

    void* p = nullptr;
    rc = cudaMalloc(&p, config_.total_pool_bytes);
    if (rc != cudaSuccess || !p) return ErrorCode::ERR_CUDA_OOM;
    base_ = reinterpret_cast<uint8_t*>(p);
    device_id_ = device_id;

    // Partition layout (exact per tier table — partitions tile the pool):
    //   [ slot_compute | slot_prefetch | slot_activations | slot_io ]
    uint8_t* q = base_;
    slot_compute_     = q; q += config_.slot_compute_bytes;
    slot_prefetch_    = q; q += config_.slot_prefetch_bytes;
    slot_activations_ = q; q += config_.slot_activations_bytes;
    slot_io_          = q;
    return ErrorCode::OK;
}

void VramArena::destroy() noexcept {
    if (base_) {
        cudaFree(base_);
        base_ = nullptr;
    }
    slot_compute_ = nullptr;
    slot_prefetch_ = nullptr;
    slot_activations_ = nullptr;
    slot_io_ = nullptr;
}

} // namespace ltx_strata