#pragma once
// ltx-strata :: gguf.hpp
// GGUF v2/v3 loader: metadata KV scan, tensor enumeration, zero-copy data
// access, and CPU reference dequantization (F32/F16/BF16/Q4_K for Step 3;
// Q5_K/Q6_K land with the Step 4 compute kernels).
//
// Layout facts (validated against gguf-py 0.19 GGUFReader on the actual
// ltx-2-3-22b-dev-Q4_K_M.gguf):
//   header: magic "GGUF" | u32 version | u64 tensor_count | u64 kv_count
//   kv pairs: key(string) | u32 type | value
//   tensor infos (per tensor): name(string) | u32 n_dims | u64 dims[n_dims]
//                              | u32 type | u64 offset
//   after infos: position aligned up to `general.alignment` (default 32)
//   tensor data = map_base + data_offset + info.offset   (little-endian file)

#include "arena.hpp"  // ErrorCode (for interop), DType

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ltx_strata {

enum class GgufStatus : int {
    OK = 0,
    ERR_IO = -1,
    ERR_MAGIC = -2,
    ERR_VERSION = -3,
    ERR_PARSE = -4,
    ERR_UNSUPPORTED_TYPE = -5,
    ERR_NOT_FOUND = -6,
    ERR_RANGE = -7,
};

// gguf-py 0.19 GGMLQuantizationType values (authoritative for these files).
enum GGUFType : uint32_t {
    GGUF_F32 = 0, GGUF_F16 = 1, GGUF_Q4_0 = 2, GGUF_Q4_1 = 3,
    GGUF_Q5_0 = 6, GGUF_Q5_1 = 7, GGUF_Q8_0 = 8, GGUF_Q8_1 = 9,
    GGUF_Q2_K = 10, GGUF_Q3_K = 11, GGUF_Q4_K = 12, GGUF_Q5_K = 13,
    GGUF_Q6_K = 14, GGUF_Q8_K = 15,
    GGUF_IQ2_XXS = 16, GGUF_IQ2_XS = 17, GGUF_IQ3_XXS = 18, GGUF_IQ1_S = 19,
    GGUF_IQ4_NL = 20, GGUF_IQ3_S = 21, GGUF_IQ2_S = 22, GGUF_IQ4_XS = 23,
    GGUF_I8 = 24, GGUF_I16 = 25, GGUF_I32 = 26, GGUF_I64 = 27,
    GGUF_F64 = 28, GGUF_IQ1_M = 29, GGUF_BF16 = 30,
    GGUF_TQ1_0 = 34, GGUF_TQ2_0 = 35, GGUF_MXFP4 = 39, GGUF_NVFP4 = 40,
    GGUF_Q1_0 = 41,
};

const char* gguf_type_name(uint32_t t) noexcept;
size_t gguf_item_size(uint32_t t) noexcept;          // bytes per element for plain types, 0 for quantized
// Quantized block geometry: block_size elements per block, block_size bytes per block.
// Returns false for plain types.
bool gguf_quant_block(uint32_t t, size_t* block_elems, size_t* block_bytes) noexcept;
size_t gguf_quant_total_bytes(uint32_t t, size_t n_elements) noexcept;

struct GGUFKV {
    std::string key;
    uint32_t type = 0;
    std::string sval;          // for STRING
    uint64_t nval = 0;         // for scalar ints
    double dval = 0;           // for floats/bool
    size_t array_len = 0;      // for ARRAY
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;       // relative to data_offset
    size_t n_elements = 0;     // product of dims (for quantized: element count, padded blocks implied)
    size_t n_bytes = 0;        // on-disk size (quant types padded to block multiple)
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile() { close(); }
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    GgufStatus open(const std::string& path);
    void close() noexcept;

    bool is_open() const noexcept { return map_base_ != nullptr; }
    uint32_t version() const noexcept { return version_; }
    uint32_t alignment() const noexcept { return alignment_; }
    size_t data_offset() const noexcept { return data_offset_; }
    size_t file_size() const noexcept { return map_size_; }

    size_t tensor_count() const noexcept { return tensors_.size(); }
    const GGUFTensorInfo& tensor_info(size_t i) const noexcept { return tensors_[i]; }
    const GGUFTensorInfo* find_tensor(const std::string& name) const;

    // Zero-copy pointer to raw (possibly quantized) tensor bytes.
    const uint8_t* tensor_data(const GGUFTensorInfo& t) const noexcept {
        return map_base_ + data_offset_ + t.offset;
    }

    const std::vector<GGUFKV>& metadata() const noexcept { return metadata_; }
    GgufStatus get_meta_string(const std::string& key, std::string* out) const;

    // ---- CPU reference dequantization (Step 3 scope) ----
    // Dequantizes up to `max_elements` elements of `t` into `out` (float32).
    // Supported now: F32, F16, BF16, Q4_K. Q5_K/Q6_K: Step 4 (ERR_UNSUPPORTED_TYPE).
    GgufStatus dequantize_to_f32(const GGUFTensorInfo& t, float* out,
                                 size_t max_elements, size_t* written) const;

    // Exposed for tests: dequantize Q4_K from a raw block buffer.
    static void dequantize_q4_k_blocks(const uint8_t* data, size_t n_elements,
                                       float* out, size_t max_out);
    // Step 4: Q5_K / Q6_K CPU references (mirror ComfyUI-GGUF/dequant.py).
    static void dequantize_q5_k_blocks(const uint8_t* data, size_t n_elements,
                                       float* out, size_t max_out);
    static void dequantize_q6_k_blocks(const uint8_t* data, size_t n_elements,
                                       float* out, size_t max_out);
    // LTX-2.5 GGUF family (UD-Q4_K_XL mixes these in): CPU references, same sources.
    static void dequantize_q8_0_blocks(const uint8_t* data, size_t n_elements,
                                       float* out, size_t max_out);
    static void dequantize_q2_k_blocks(const uint8_t* data, size_t n_elements,
                                       float* out, size_t max_out);
    static void dequantize_q3_k_blocks(const uint8_t* data, size_t n_elements,
                                       float* out, size_t max_out);
    static float f16_to_f32(uint16_t h) noexcept;
    static float bf16_to_f32(uint16_t h) noexcept;

private:
    GgufStatus parse_all();

    void* map_ = nullptr;
    const uint8_t* map_base_ = nullptr;
    size_t map_size_ = 0;
    uint32_t version_ = 0;
    uint32_t alignment_ = 32;
    size_t data_offset_ = 0;
    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::vector<GGUFKV> metadata_;
};

} // namespace ltx_strata