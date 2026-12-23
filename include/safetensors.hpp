#pragma once
// ltx-strata :: safetensors.hpp
// Zero-copy safetensors loader (Windows file mapping + minimal header scan).
// Reuses the locked contract types from arena.hpp (ErrorCode, TensorView, DType).

#include "arena.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ltx_strata {

// safetensors dtype strings -> internal enum. Kept separate from the locked
// DType enum so we can represent every on-disk type without touching arena.hpp.
enum class STDType : uint8_t {
    F64 = 0, F32, F16, BF16,
    I64, I32, I16, I8,
    U64, U32, U16, U8,
    BOOL, F8_E4M3, F8_E5M2,
    UNKNOWN = 255
};

size_t st_dtype_size(STDType t) noexcept;
const char* st_dtype_name(STDType t) noexcept;
STDType st_dtype_from_string(const char* s, size_t n) noexcept;

struct STTensorInfo {
    std::string name;
    STDType dtype = STDType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t data_offset = 0;   // bytes from start of the data region
    size_t byte_size = 0;
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile() { close(); }
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    ErrorCode open(const std::string& path);
    void close() noexcept;

    bool is_open() const noexcept { return map_ != nullptr; }
    size_t tensor_count() const noexcept { return tensors_.size(); }
    const STTensorInfo& tensor_info(size_t i) const noexcept { return tensors_[i]; }
    const STTensorInfo* find_tensor(const std::string& name) const;

    // Zero-copy pointer into the mapped file (valid until close()).
    const void* tensor_data(const STTensorInfo& t) const noexcept {
        return (const uint8_t*)map_base_ + data_start_ + t.data_offset;
    }

    // Fill a TensorView for a tensor (host pointer, is_device=false).
    TensorView view_of(const STTensorInfo& t) const noexcept;

    size_t file_size() const noexcept { return map_size_; }
    size_t data_start() const noexcept { return data_start_; }

private:
    void* map_ = nullptr;          // HANDLE (file mapping)
    void* map_base_ = nullptr;     // mapped view
    size_t map_size_ = 0;
    size_t data_start_ = 0;        // 8 + header_len
    std::vector<STTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> index_;
};

// Exposed for unit tests: parse a header buffer into tensor infos.
// Returns OK or ERR_INVALID_SHAPE on malformed input.
ErrorCode st_parse_header(const uint8_t* header, size_t header_len,
                          std::vector<STTensorInfo>* out);

} // namespace ltx_strata