// ltx-strata :: safetensors.cpp
// Zero-copy safetensors loader (Windows file mapping + minimal header scan).

#define NOMINMAX
#include "safetensors.hpp"

#include <windows.h>

#include <cstring>
#include <cstdlib>

namespace ltx_strata {

// ---------------------------------------------------------------- dtypes ----

size_t st_dtype_size(STDType t) noexcept {
    switch (t) {
        case STDType::F64: case STDType::U64: case STDType::I64: return 8;
        case STDType::F32: case STDType::U32: case STDType::I32: return 4;
        case STDType::F16: case STDType::BF16: case STDType::U16: case STDType::I16: return 2;
        case STDType::U8: case STDType::I8: case STDType::BOOL:
        case STDType::F8_E4M3: case STDType::F8_E5M2: return 1;
        default: return 0;
    }
}

const char* st_dtype_name(STDType t) noexcept {
    switch (t) {
        case STDType::F64: return "F64"; case STDType::F32: return "F32";
        case STDType::F16: return "F16"; case STDType::BF16: return "BF16";
        case STDType::I64: return "I64"; case STDType::I32: return "I32";
        case STDType::I16: return "I16"; case STDType::I8: return "I8";
        case STDType::U64: return "U64"; case STDType::U32: return "U32";
        case STDType::U16: return "U16"; case STDType::U8: return "U8";
        case STDType::BOOL: return "BOOL";
        case STDType::F8_E4M3: return "F8_E4M3"; case STDType::F8_E5M2: return "F8_E5M2";
        default: return "UNKNOWN";
    }
}

STDType st_dtype_from_string(const char* s, size_t n) noexcept {
    auto match = [&](const char* lit) {
        size_t l = std::strlen(lit);
        return n == l && std::memcmp(s, lit, l) == 0;
    };
    if (match("F64")) return STDType::F64;   if (match("F32")) return STDType::F32;
    if (match("F16")) return STDType::F16;   if (match("BF16")) return STDType::BF16;
    if (match("I64")) return STDType::I64;   if (match("I32")) return STDType::I32;
    if (match("I16")) return STDType::I16;   if (match("I8")) return STDType::I8;
    if (match("U64")) return STDType::U64;   if (match("U32")) return STDType::U32;
    if (match("U16")) return STDType::U16;   if (match("U8")) return STDType::U8;
    if (match("BOOL")) return STDType::BOOL;
    if (match("F8_E4M3")) return STDType::F8_E4M3;
    if (match("F8_E5M2")) return STDType::F8_E5M2;
    return STDType::UNKNOWN;
}

// ----------------------------------------------------- minimal JSON scan ----
// The safetensors header is a flat object:
//   {"name": {"dtype": "F32", "shape": [1, 4096], "data_offsets": [0, 8192]}, ...}
// We scan it with a tiny hand-rolled parser (no external deps).

namespace {

struct Scanner {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    bool expect(char c) {
        ws();
        if (p >= end || *p != (uint8_t)c) { ok = false; return false; }
        ++p;
        return true;
    }
    // Read a JSON string (handles \" and \\ escapes only; tensor names never
    // contain other escapes in practice).
    bool string(std::string* out) {
        if (!expect('"')) return false;
        out->clear();
        while (p < end) {
            char c = (char)*p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) { ok = false; return false; }
                char e = (char)*p++;
                if (e == 'u') { // \uXXXX -> store raw 4 hex chars (good enough for names)
                    if (p + 4 > end) { ok = false; return false; }
                    out->append("\\u");
                    out->append((const char*)p, 4);
                    p += 4;
                } else {
                    out->push_back(e);
                }
            } else {
                out->push_back(c);
            }
        }
        ok = false;
        return false;
    }
    bool number(int64_t* out) {
        ws();
        if (p >= end) { ok = false; return false; }
        const uint8_t* start = p;
        if (*p == '-' || *p == '+') ++p;
        const uint8_t* dstart = p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p == dstart) { ok = false; return false; }
        *out = std::strtoll((const char*)start, nullptr, 10);
        return true;
    }
    void skip_value() {
        // Skip any JSON value (object/array/scalar/string) without storing it.
        ws();
        if (p >= end) { ok = false; return; }
        char c = (char)*p;
        if (c == '{' || c == '[') {
            char close = (c == '{') ? '}' : ']';
            int depth = 0;
            while (p < end) {
                char d = (char)*p;
                if (d == '"') { std::string tmp; if (!string(&tmp)) return; continue; }
                if (d == c) ++depth;
                else if (d == close) { --depth; ++p; if (depth == 0) return; continue; }
                ++p;
            }
            ok = false;
        } else if (c == '"') {
            std::string tmp; string(&tmp);
        } else {
            while (p < end) {
                char d = (char)*p;
                if (d == ',' || d == '}' || d == ']') return;
                ++p;
            }
            ok = false;
        }
    }
};

} // namespace

ErrorCode st_parse_header(const uint8_t* header, size_t header_len,
                          std::vector<STTensorInfo>* out) {
    out->clear();
    Scanner s{header, header + header_len, true};
    if (!s.expect('{')) return ErrorCode::ERR_INVALID_SHAPE;

    bool first = true;
    while (s.ok) {
        s.ws();
        if (s.p >= s.end) break;
        if (*s.p == '}') break;
        if (!first) {
            if (!s.expect(',')) return ErrorCode::ERR_INVALID_SHAPE;
        }
        first = false;

        std::string key;
        if (!s.string(&key)) return ErrorCode::ERR_INVALID_SHAPE;
        if (!s.expect(':')) return ErrorCode::ERR_INVALID_SHAPE;

        if (key == "__metadata__") { s.skip_value(); continue; }

        if (!s.expect('{')) return ErrorCode::ERR_INVALID_SHAPE;
        STTensorInfo t;
        t.name = std::move(key);
        bool have_dtype = false, have_offsets = false;
        bool first_field = true;
        while (s.ok) {
            s.ws();
            if (s.p >= s.end) return ErrorCode::ERR_INVALID_SHAPE;
            if (*s.p == '}') { ++s.p; break; }
            if (!first_field) {
                if (!s.expect(',')) return ErrorCode::ERR_INVALID_SHAPE;
                s.ws();
                if (s.p < s.end && *s.p == '}') { ++s.p; break; } // trailing comma
            }
            first_field = false;
            std::string field;
            if (!s.string(&field)) return ErrorCode::ERR_INVALID_SHAPE;
            if (!s.expect(':')) return ErrorCode::ERR_INVALID_SHAPE;
            if (field == "dtype") {
                std::string v;
                if (!s.string(&v)) return ErrorCode::ERR_INVALID_SHAPE;
                t.dtype = st_dtype_from_string(v.data(), v.size());
                have_dtype = (t.dtype != STDType::UNKNOWN);
            } else if (field == "shape") {
                if (!s.expect('[')) return ErrorCode::ERR_INVALID_SHAPE;
                s.ws();
                if (s.p < s.end && *s.p != ']') {
                    while (s.ok) {
                        int64_t d = 0;
                        if (!s.number(&d)) return ErrorCode::ERR_INVALID_SHAPE;
                        if (d < 0) return ErrorCode::ERR_INVALID_SHAPE;
                        t.shape.push_back(d);
                        s.ws();
                        if (s.p < s.end && *s.p == ',') { ++s.p; continue; }
                        break;
                    }
                }
                if (!s.expect(']')) return ErrorCode::ERR_INVALID_SHAPE;
            } else if (field == "data_offsets") {
                int64_t vals[2] = {0, 0};
                if (!s.expect('[')) return ErrorCode::ERR_INVALID_SHAPE;
                for (int i = 0; i < 2; ++i) {
                    if (!s.number(&vals[i])) return ErrorCode::ERR_INVALID_SHAPE;
                    s.ws();
                    if (s.p < s.end && *s.p == ',') ++s.p;
                }
                if (!s.expect(']')) return ErrorCode::ERR_INVALID_SHAPE;
                if (vals[1] < vals[0]) return ErrorCode::ERR_INVALID_SHAPE;
                t.data_offset = (size_t)vals[0];
                t.byte_size = (size_t)(vals[1] - vals[0]);
                have_offsets = true;
            } else {
                s.skip_value();
            }
        }
        if (!have_dtype || !have_offsets) return ErrorCode::ERR_INVALID_SHAPE;
        out->push_back(std::move(t));
    }
    if (!s.ok) return ErrorCode::ERR_INVALID_SHAPE;
    return ErrorCode::OK;
}

// ------------------------------------------------------------- file I/O ----

ErrorCode SafetensorsFile::open(const std::string& path) {
    close();
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return ErrorCode::ERR_IO_FAILED;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hFile, &sz)) { CloseHandle(hFile); return ErrorCode::ERR_IO_FAILED; }
    map_size_ = (size_t)sz.QuadPart;

    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) { CloseHandle(hFile); return ErrorCode::ERR_IO_FAILED; }
    void* base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(hMap); CloseHandle(hFile); return ErrorCode::ERR_IO_FAILED; }
    CloseHandle(hFile); // mapping keeps the file alive

    map_ = hMap; map_base_ = base;
    if (map_size_ < 8) { close(); return ErrorCode::ERR_IO_FAILED; }

    uint64_t header_len = 0;
    std::memcpy(&header_len, map_base_, 8);
    if (header_len == 0 || header_len > map_size_ - 8) { close(); return ErrorCode::ERR_IO_FAILED; }
    data_start_ = 8 + (size_t)header_len;

    const uint8_t* header = (const uint8_t*)map_base_ + 8;
    ErrorCode rc = st_parse_header(header, (size_t)header_len, &tensors_);
    if (rc != ErrorCode::OK) { close(); return rc; }

    index_.reserve(tensors_.size());
    for (size_t i = 0; i < tensors_.size(); ++i) {
        index_[tensors_[i].name] = i;
        // Sanity: tensor data must fit inside the mapped file.
        if (data_start_ + tensors_[i].data_offset + tensors_[i].byte_size > map_size_) {
            close();
            return ErrorCode::ERR_INVALID_SHAPE;
        }
    }
    return ErrorCode::OK;
}

void SafetensorsFile::close() noexcept {
    if (map_base_) { UnmapViewOfFile(map_base_); map_base_ = nullptr; }
    if (map_) { CloseHandle(map_); map_ = nullptr; }
    map_size_ = 0;
    data_start_ = 0;
    tensors_.clear();
    index_.clear();
}

const STTensorInfo* SafetensorsFile::find_tensor(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

TensorView SafetensorsFile::view_of(const STTensorInfo& t) const noexcept {
    TensorView v;
    v.data = const_cast<void*>(tensor_data(t));
    v.is_device = false;
    v.byte_size = t.byte_size;
    v.ndim = (uint8_t)t.shape.size();
    if (v.ndim > 6) v.ndim = 6;
    for (size_t i = 0; i < v.ndim; ++i) v.shape[i] = t.shape[i];
    switch (t.dtype) {
        case STDType::BF16: v.dtype = DType::BF16; break;
        case STDType::F16: v.dtype = DType::FP16; break;
        case STDType::F32: v.dtype = DType::FP32; break;
        case STDType::F8_E4M3: v.dtype = DType::FP8_E4M3; break;
        default: v.dtype = DType::FP32; break; // raw bytes for int types
    }
    return v;
}

} // namespace ltx_strata