// ltx-strata :: gguf.cpp
// GGUF v2/v3 loader + CPU reference dequantization.
// Q4_K dequantization mirrors ComfyUI-GGUF/dequant.py exactly (validated
// against GGUFReader on ltx-2-3-22b-dev-Q4_K_M.gguf).

#define NOMINMAX
#include "gguf.hpp"

#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace ltx_strata {

// ------------------------------------------------------------- type table ----

const char* gguf_type_name(uint32_t t) noexcept {
    switch (t) {
        case GGUF_F32: return "F32";   case GGUF_F16: return "F16";
        case GGUF_Q4_0: return "Q4_0"; case GGUF_Q4_1: return "Q4_1";
        case GGUF_Q5_0: return "Q5_0"; case GGUF_Q5_1: return "Q5_1";
        case GGUF_Q8_0: return "Q8_0"; case GGUF_Q8_1: return "Q8_1";
        case GGUF_Q2_K: return "Q2_K"; case GGUF_Q3_K: return "Q3_K";
        case GGUF_Q4_K: return "Q4_K"; case GGUF_Q5_K: return "Q5_K";
        case GGUF_Q6_K: return "Q6_K"; case GGUF_Q8_K: return "Q8_K";
        case GGUF_IQ2_XXS: return "IQ2_XXS"; case GGUF_IQ2_XS: return "IQ2_XS";
        case GGUF_IQ3_XXS: return "IQ3_XXS"; case GGUF_IQ1_S: return "IQ1_S";
        case GGUF_IQ4_NL: return "IQ4_NL"; case GGUF_IQ3_S: return "IQ3_S";
        case GGUF_IQ2_S: return "IQ2_S"; case GGUF_IQ4_XS: return "IQ4_XS";
        case GGUF_I8: return "I8";   case GGUF_I16: return "I16";
        case GGUF_I32: return "I32"; case GGUF_I64: return "I64";
        case GGUF_F64: return "F64"; case GGUF_IQ1_M: return "IQ1_M";
        case GGUF_BF16: return "BF16";
        case GGUF_TQ1_0: return "TQ1_0"; case GGUF_TQ2_0: return "TQ2_0";
        case GGUF_MXFP4: return "MXFP4"; case GGUF_NVFP4: return "NVFP4";
        case GGUF_Q1_0: return "Q1_0";
        default: return "UNKNOWN";
    }
}

size_t gguf_item_size(uint32_t t) noexcept {
    switch (t) {
        case GGUF_F64: case GGUF_I64: return 8;
        case GGUF_F32: case GGUF_I32: return 4;
        case GGUF_F16: case GGUF_BF16: case GGUF_I16: return 2;
        case GGUF_I8: return 1;
        default: return 0; // quantized + unknown
    }
}

bool gguf_quant_block(uint32_t t, size_t* block_elems, size_t* block_bytes) noexcept {
    switch (t) {
        case GGUF_Q4_K: *block_elems = 256; *block_bytes = 144; return true;  // d(2)+dmin(2)+sc(12)+qs(128)
        case GGUF_Q5_K: *block_elems = 256; *block_bytes = 176; return true;  // +qh(32)
        case GGUF_Q6_K: *block_elems = 256; *block_bytes = 210; return true;  // ql(128)+qh(64)+sc(16)+d(2)
        case GGUF_Q8_0: *block_elems = 32;  *block_bytes = 34;  return true;  // d(f16)+x(32 x i8)
        case GGUF_Q2_K: *block_elems = 256; *block_bytes = 84;  return true;  // sc(16)+qs(64)+d(2)+dmin(2)
        case GGUF_Q3_K: *block_elems = 256; *block_bytes = 110; return true;  // hmask(32)+qs(64)+sc(12)+d(2)
        default: return false;
    }
}

size_t gguf_quant_total_bytes(uint32_t t, size_t n_elements) noexcept {
    size_t be, bb;
    if (!gguf_quant_block(t, &be, &bb)) return 0;
    return ((n_elements + be - 1) / be) * bb;
}

// --------------------------------------------------------------- readers ----

namespace {

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    uint64_t u64() {
        if (p + 8 > end) { ok = false; return 0; }
        uint64_t v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
        p += 8;
        return v;
    }
    uint32_t u32() {
        if (p + 4 > end) { ok = false; return 0; }
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        p += 4;
        return v;
    }
    bool string(std::string* out) {
        uint64_t n = u64();
        if (!ok || n > (uint64_t)(end - p)) { ok = false; return false; }
        out->assign((const char*)p, (size_t)n);
        p += n;
        return true;
    }
    // Skip a KV value of the given type (recursive for arrays).
    void skip_value(uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: if (p < end) ++p; break;             // u8/i8/bool
            case 2: case 3: p += 2; break;                                 // u16/i16
            case 4: case 5: case 6: p += 4; break;                         // u32/i32/f32
            case 8: { std::string s; string(&s); break; }                  // string
            case 9: {                                                       // array
                uint32_t et = u32();
                uint64_t n = u64();
                for (uint64_t i = 0; i < n && ok; ++i) skip_value(et);
                break;
            }
            case 10: case 11: case 12: p += 8; break;                      // u64/i64/f64
            default: ok = false; break;
        }
        if (p > end) { p = end; ok = false; }
    }
};

uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

} // namespace

// ------------------------------------------------------------- conversions --

float GGUFFile::f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    int32_t exp = (int32_t)((h >> 10) & 0x1F);
    uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) { man <<= 1; --exp; }
            man &= 0x3FF;
            bits = sign | ((uint32_t)exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float GGUFFile::bf16_to_f32(uint16_t h) noexcept {
    uint32_t bits = ((uint32_t)h) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Q4_K dequantization — mirrors ComfyUI-GGUF/dequant.py:
//   block = d(f16) | dmin(f16) | scales(12B) | qs(128B), 256 elements/block
//   get_scale_min: 12B -> (3 rows x 4B): d=sc[0..3], m=sc[4..7], m_d=sc[8..11]
//     sc[j]   = d[j] & 0x3F                       (j<4)
//     sc[4+j] = (m_d[j] & 0x0F) | ((d[j] >> 2) & 0x30)
//     mn[j]   = m[j] & 0x3F
//     mn[4+j] = (m_d[j] >> 4) | ((m[j] >> 2) & 0x30)
//   qs unpack: sub-block r (0..7) -> g=r>>1, h=r&1;
//     out[r*32+k] = (d*sc[r]) * ((qs[g*32+k] >> (4*h)) & 0xF) - (dmin*mn[r])
void GGUFFile::dequantize_q4_k_blocks(const uint8_t* data, size_t n_elements,
                                      float* out, size_t max_out) {
    size_t wr = 0;
    size_t n_blocks = n_elements / 256;
    size_t rem = n_elements % 256;
    for (size_t b = 0; b <= n_blocks && wr < max_out; ++b) {
        size_t elems_here = (b < n_blocks) ? 256 : rem;
        if (elems_here == 0) break;
        const uint8_t* blk = data + b * 144;
        float d = f16_to_f32(rd16(blk));
        float dmin = f16_to_f32(rd16(blk + 2));
        const uint8_t* sc_bytes = blk + 4;
        const uint8_t* qs = blk + 16;

        float sc[8], mn[8];
        for (int j = 0; j < 4; ++j) {
            uint8_t dd = sc_bytes[j];
            uint8_t mm = sc_bytes[4 + j];
            uint8_t mdd = sc_bytes[8 + j];
            sc[j] = (float)(dd & 0x3F);
            sc[4 + j] = (float)((mdd & 0x0F) | ((dd >> 2) & 0x30));
            mn[j] = (float)(mm & 0x3F);
            mn[4 + j] = (float)((mdd >> 4) | ((mm >> 2) & 0x30));
        }

        for (int r = 0; r < 8 && wr < max_out; ++r) {
            int g = r >> 1, h = r & 1;
            float dsc = d * sc[r];
            float dmn = dmin * mn[r];
            int kmax = 32;
            if (b == n_blocks) { // final partial block
                int sub_elems = (int)elems_here - r * 32;
                if (sub_elems <= 0) break;
                if (sub_elems < kmax) kmax = sub_elems;
            }
            for (int k = 0; k < kmax && wr < max_out; ++k) {
                uint8_t byte = qs[g * 32 + k];
                float nib = (float)((byte >> (4 * h)) & 0xF);
                out[wr++] = dsc * nib - dmn;
            }
        }
    }
}

// Q5_K: block = d(f16) | dmin(f16) | scales(12) | qh(32) | qs(128) = 176 B / 256 elems
//   sub-block r: g=r>>1, h=r&1; nib=(qs[g*32+k]>>(4h))&0xF; hb=(qh[k]>>r)&1;
//   val = nib | (hb<<4);  out = (d*sc[r])*val - (dmin*mn[r])
void GGUFFile::dequantize_q5_k_blocks(const uint8_t* data, size_t n_elements,
                                      float* out, size_t max_out) {
    size_t wr = 0;
    size_t n_blocks = n_elements / 256;
    size_t rem = n_elements % 256;
    for (size_t b = 0; b <= n_blocks && wr < max_out; ++b) {
        size_t elems_here = (b < n_blocks) ? 256 : rem;
        if (elems_here == 0) break;
        const uint8_t* blk = data + b * 176;
        float d = f16_to_f32(rd16(blk));
        float dmin = f16_to_f32(rd16(blk + 2));
        float sc[8], mn[8];
        for (int j = 0; j < 4; ++j) {
            uint8_t dd = blk[4 + j];
            uint8_t mm = blk[8 + j];
            uint8_t mdd = blk[12 + j];
            sc[j] = (float)(dd & 0x3F);
            sc[4 + j] = (float)((mdd & 0x0F) | ((dd >> 2) & 0x30));
            mn[j] = (float)(mm & 0x3F);
            mn[4 + j] = (float)((mdd >> 4) | ((mm >> 2) & 0x30));
        }
        const uint8_t* qh = blk + 16;   // 32 bytes: bit-plane r of qh[k] -> sub-block r
        const uint8_t* qs = blk + 48;   // 128 nibble bytes
        for (int r = 0; r < 8 && wr < max_out; ++r) {
            int g = r >> 1, h = r & 1;
            float dsc = d * sc[r];
            float dmn = dmin * mn[r];
            int kmax = 32;
            if (b == n_blocks) {
                int sub_elems = (int)elems_here - r * 32;
                if (sub_elems <= 0) break;
                if (sub_elems < kmax) kmax = sub_elems;
            }
            for (int k = 0; k < kmax && wr < max_out; ++k) {
                int nib = (qs[g * 32 + k] >> (4 * h)) & 0xF;
                int hb = (qh[k] >> r) & 1;
                int val = nib | (hb << 4);
                out[wr++] = dsc * (float)val - dmn;
            }
        }
    }
}

// Q6_K: block = ql(128) | qh(64) | scales(16 x int8) | d(f16) = 210 B / 256 elems
//   sub-block r: g=r>>2; ql byte = ql[g*64 + (r&1)*32 + k], nibble = (r>>1)&1
//                qh byte = qh[g*32 + k],      2 bits  = (r&3)
//   val6 = low4 | (high2<<4); q = (int8)val6 - 32;  group = (r*32+k)>>4
//   out = (d * scales[group]) * q
void GGUFFile::dequantize_q6_k_blocks(const uint8_t* data, size_t n_elements,
                                      float* out, size_t max_out) {
    size_t wr = 0;
    size_t n_blocks = n_elements / 256;
    size_t rem = n_elements % 256;
    for (size_t b = 0; b <= n_blocks && wr < max_out; ++b) {
        size_t elems_here = (b < n_blocks) ? 256 : rem;
        if (elems_here == 0) break;
        const uint8_t* blk = data + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc8 = reinterpret_cast<const int8_t*>(blk + 192);
        float d = f16_to_f32(rd16(blk + 208));
        for (int r = 0; r < 8 && wr < max_out; ++r) {
            int g = r >> 2;
            int h = (r >> 1) & 1;
            int j = r & 3;
            float dsc_base = d; // (d * scales[group]) computed per element below
            int kmax = 32;
            if (b == n_blocks) {
                int sub_elems = (int)elems_here - r * 32;
                if (sub_elems <= 0) break;
                if (sub_elems < kmax) kmax = sub_elems;
            }
            for (int k = 0; k < kmax && wr < max_out; ++k) {
                int low4 = (ql[g * 64 + (r & 1) * 32 + k] >> (4 * h)) & 0xF;
                int high2 = (qh[g * 32 + k] >> (2 * j)) & 3;
                int val6 = low4 | (high2 << 4);
                int q = (int)(int8_t)(uint8_t)val6 - 32;
                int grp = ((r * 32 + k) >> 4);
                float ds = dsc_base * (float)sc8[grp];
                out[wr++] = ds * (float)q;
            }
        }
    }
}

// ---------------------------------------------------------------- parsing ----

GgufStatus GGUFFile::parse_all() {
    Reader r{map_base_, map_base_ + map_size_, true};

    // magic + header
    if (!r.ok || r.end - r.p < 24) return GgufStatus::ERR_IO;
    if (std::memcmp(r.p, "GGUF", 4) != 0) return GgufStatus::ERR_MAGIC;
    r.p += 4;
    version_ = r.u32();
    if (version_ != 2 && version_ != 3) return GgufStatus::ERR_VERSION;
    uint64_t tensor_count = r.u64();
    uint64_t kv_count = r.u64();
    if (!r.ok) return GgufStatus::ERR_PARSE;

    // KV pairs
    for (uint64_t i = 0; i < kv_count && r.ok; ++i) {
        GGUFKV kv;
        if (!r.string(&kv.key)) return GgufStatus::ERR_PARSE;
        kv.type = r.u32();
        if (!r.ok) return GgufStatus::ERR_PARSE;
        switch (kv.type) {
            case 0: kv.nval = r.p < r.end ? *r.p : 0; ++r.p; break;
            case 1: kv.nval = r.p < r.end ? (uint64_t)(int8_t)*r.p : 0; ++r.p; break;
            case 2: if (r.p + 2 > r.end) return GgufStatus::ERR_PARSE;
                    kv.nval = (uint64_t)(r.p[0] | (r.p[1] << 8)); r.p += 2; break;
            case 3: if (r.p + 2 > r.end) return GgufStatus::ERR_PARSE;
                    kv.nval = (uint64_t)(int16_t)(r.p[0] | (r.p[1] << 8)); r.p += 2; break;
            case 4: kv.nval = r.u32(); break;
            case 5: { uint32_t v = r.u32(); kv.nval = (uint64_t)(int32_t)v; break; }
            case 6: { uint32_t v = r.u32(); float f; std::memcpy(&f, &v, 4); kv.dval = f; break; }
            case 7: kv.nval = r.p < r.end ? (*r.p != 0) : 0; ++r.p; break;
            case 8: if (!r.string(&kv.sval)) return GgufStatus::ERR_PARSE; break;
            case 9: { uint32_t et = r.u32(); uint64_t n = r.u64(); kv.array_len = (size_t)n;
                      for (uint64_t j = 0; j < n && r.ok; ++j) r.skip_value(et);
                      break; }
            case 10: kv.nval = r.u64(); break;
            case 11: { uint64_t v = r.u64(); kv.nval = v; break; }
            case 12: { uint64_t v = r.u64(); double d; std::memcpy(&d, &v, 8); kv.dval = d; break; }
            default: return GgufStatus::ERR_PARSE;
        }
        if (!r.ok) return GgufStatus::ERR_PARSE;
        if (kv.key == "general.alignment" && kv.type == 4) alignment_ = (uint32_t)kv.nval;
        metadata_.push_back(std::move(kv));
    }
    if (!r.ok) return GgufStatus::ERR_PARSE;

    // Tensor infos
    tensors_.reserve((size_t)tensor_count);
    for (uint64_t i = 0; i < tensor_count && r.ok; ++i) {
        GGUFTensorInfo t;
        if (!r.string(&t.name)) return GgufStatus::ERR_PARSE;
        uint32_t n_dims = r.u32();
        if (!r.ok || n_dims > 8) return GgufStatus::ERR_PARSE;
        t.dims.reserve(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = r.u64();
            if (!r.ok) return GgufStatus::ERR_PARSE;
            t.dims.push_back(dim);
        }
        t.type = r.u32();
        t.offset = r.u64();
        if (!r.ok) return GgufStatus::ERR_PARSE;

        t.n_elements = 1;
        for (uint64_t d : t.dims) t.n_elements *= d;
        if (t.dims.empty()) t.n_elements = 1;

        size_t is = gguf_item_size(t.type);
        if (is > 0) {
            t.n_bytes = t.n_elements * is;
        } else {
            t.n_bytes = gguf_quant_total_bytes(t.type, t.n_elements);
        }
        tensors_.push_back(std::move(t));
    }
    if (!r.ok) return GgufStatus::ERR_PARSE;

    // Align up to `alignment` -> data region start
    uintptr_t pos = (uintptr_t)r.p;
    uintptr_t base = (uintptr_t)map_base_;
    uintptr_t aligned = (pos + alignment_ - 1) / alignment_ * alignment_;
    data_offset_ = aligned - base;

    // Sanity: every tensor must fit inside the mapped file
    for (const auto& t : tensors_) {
        if (t.n_bytes == 0) continue; // unknown quant geometry -> skip check
        if (data_offset_ + t.offset + t.n_bytes > map_size_) return GgufStatus::ERR_RANGE;
    }

    index_.reserve(tensors_.size());
    for (size_t i = 0; i < tensors_.size(); ++i) index_[tensors_[i].name] = i;
    return GgufStatus::OK;
}

GgufStatus GGUFFile::open(const std::string& path) {
    close();
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return GgufStatus::ERR_IO;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hFile, &sz)) { CloseHandle(hFile); return GgufStatus::ERR_IO; }
    map_size_ = (size_t)sz.QuadPart;
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) { CloseHandle(hFile); return GgufStatus::ERR_IO; }
    void* base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(hMap); CloseHandle(hFile); return GgufStatus::ERR_IO; }
    CloseHandle(hFile);
    map_ = hMap;
    map_base_ = (const uint8_t*)base;
    if (map_size_ < 24) { close(); return GgufStatus::ERR_IO; }

    GgufStatus st = parse_all();
    if (st != GgufStatus::OK) { close(); return st; }
    return GgufStatus::OK;
}

void GGUFFile::close() noexcept {
    if (map_base_) { UnmapViewOfFile((void*)map_base_); map_base_ = nullptr; }
    if (map_) { CloseHandle(map_); map_ = nullptr; }
    map_size_ = 0;
    data_offset_ = 0;
    version_ = 0;
    alignment_ = 32;
    tensors_.clear();
    index_.clear();
    metadata_.clear();
}

const GGUFTensorInfo* GGUFFile::find_tensor(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

GgufStatus GGUFFile::get_meta_string(const std::string& key, std::string* out) const {
    for (const auto& kv : metadata_) {
        if (kv.key == key && kv.type == 8) { *out = kv.sval; return GgufStatus::OK; }
    }
    return GgufStatus::ERR_NOT_FOUND;
}

// Q8_0: block = d(f16) | x(32 x int8) = 34 B / 32 elems
//   out[i] = f32(d) * f32(x[i])   (ComfyUI-GGUF/dequant.py dequantize_blocks_Q8_0)
void GGUFFile::dequantize_q8_0_blocks(const uint8_t* data, size_t n_elements,
                                      float* out, size_t max_out) {
    size_t wr = 0;
    size_t n_blocks = n_elements / 32;
    size_t rem = n_elements % 32;
    for (size_t b = 0; b <= n_blocks && wr < max_out; ++b) {
        size_t elems_here = (b < n_blocks) ? 32 : rem;
        if (elems_here == 0) break;
        const uint8_t* blk = data + b * 34;
        float d = f16_to_f32(rd16(blk));
        const int8_t* x = reinterpret_cast<const int8_t*>(blk + 2);
        for (size_t k = 0; k < elems_here && wr < max_out; ++k)
            out[wr++] = d * (float)x[k];
    }
}

// Q2_K: block = scales(16) | qs(64) | d(f16) | dmin(f16) = 84 B / 256 elems
//   subband s = e>>4 (16 elems): dl = d*(sc[s]&0xF), ml = dmin*(sc[s]>>4)
//   v = (qs[e>>2] >> ((e&3)*2)) & 3;  out = dl*v - ml
//   (ComfyUI-GGUF/dequant.py dequantize_blocks_Q2_K; CPU ref = f32 semantics)
void GGUFFile::dequantize_q2_k_blocks(const uint8_t* data, size_t n_elements,
                                      float* out, size_t max_out) {
    size_t wr = 0;
    size_t n_blocks = n_elements / 256;
    size_t rem = n_elements % 256;
    for (size_t b = 0; b <= n_blocks && wr < max_out; ++b) {
        size_t elems_here = (b < n_blocks) ? 256 : rem;
        if (elems_here == 0) break;
        const uint8_t* blk = data + b * 84;
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 16;
        float d = f16_to_f32(rd16(blk + 80));
        float dmin = f16_to_f32(rd16(blk + 82));
        float dl[16], ml[16];
        for (int s = 0; s < 16; ++s) {
            dl[s] = d * (float)(sc[s] & 0xF);
            ml[s] = dmin * (float)(sc[s] >> 4);
        }
        for (size_t e = 0; e < elems_here && wr < max_out; ++e) {
            int v = (qs[e >> 2] >> ((e & 3) * 2)) & 3;
            out[wr++] = dl[e >> 4] * (float)v - ml[e >> 4];
        }
    }
}

// Q3_K: block = hmask(32) | qs(64) | scales(12) | d(f16) = 110 B / 256 elems
//   16 subbands of 16 elems; 6-bit scale[s] = (ls[s] & 0xF) | ((hs[s] & 3) << 4), -32:
//     ls from scales[0..7]:  s<8  -> scales[s] & 0xF      (low nibbles, in order)
//                          s>=8 -> (scales[s-8] >> 4) & 0xF (high nibbles, in order)
//     hs from scales[8..11]: hs[s] = (scales[8 + (s>>2)] >> (2*(s&3))) & 3
//   q bits: ql = (qs[e>>2] >> ((e&3)*2)) & 3; hb = (hmask[e>>3] >> (e&7)) & 1
//   q = ql - 4*(1-hb)  (range [-4,3]);  out = (d * (scale-32)) * q
//   (ComfyUI-GGUF/dequant.py dequantize_blocks_Q3_K; CPU ref = f32 semantics)
void GGUFFile::dequantize_q3_k_blocks(const uint8_t* data, size_t n_elements,
                                      float* out, size_t max_out) {
    size_t wr = 0;
    size_t n_blocks = n_elements / 256;
    size_t rem = n_elements % 256;
    for (size_t b = 0; b <= n_blocks && wr < max_out; ++b) {
        size_t elems_here = (b < n_blocks) ? 256 : rem;
        if (elems_here == 0) break;
        const uint8_t* blk = data + b * 110;
        const uint8_t* hmask = blk;
        const uint8_t* qs = blk + 32;
        const uint8_t* scb = blk + 96;
        float d = f16_to_f32(rd16(blk + 108));
        float dscale[16];
        for (int s = 0; s < 16; ++s) {
            int ls = (s < 8) ? (scb[s] & 0xF) : ((scb[s - 8] >> 4) & 0xF);
            int hs = (scb[8 + (s >> 2)] >> (2 * (s & 3))) & 3;
            int sc6 = (ls & 0xF) | ((hs & 3) << 4);
            dscale[s] = d * ((float)(int)(unsigned)sc6 - 32.0f);
        }
        for (size_t e = 0; e < elems_here && wr < max_out; ++e) {
            int ql = (qs[e >> 2] >> ((e & 3) * 2)) & 3;
            int hb = (hmask[e >> 3] >> (e & 7)) & 1;
            int q = ql - 4 * (1 - hb);
            out[wr++] = dscale[e >> 4] * (float)q;
        }
    }
}

GgufStatus GGUFFile::dequantize_to_f32(const GGUFTensorInfo& t, float* out,
                                       size_t max_elements, size_t* written) const {
    *written = 0;
    const uint8_t* data = tensor_data(t);
    switch (t.type) {
        case GGUF_F32: {
            size_t n = t.n_elements < max_elements ? t.n_elements : max_elements;
            for (size_t i = 0; i < n; ++i) {
                float f;
                std::memcpy(&f, data + i * 4, 4);
                out[i] = f;
            }
            *written = n;
            return GgufStatus::OK;
        }
        case GGUF_F16: {
            size_t n = t.n_elements < max_elements ? t.n_elements : max_elements;
            for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(rd16(data + i * 2));
            *written = n;
            return GgufStatus::OK;
        }
        case GGUF_BF16: {
            size_t n = t.n_elements < max_elements ? t.n_elements : max_elements;
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(rd16(data + i * 2));
            *written = n;
            return GgufStatus::OK;
        }
        case GGUF_Q4_K: {
            dequantize_q4_k_blocks(data, t.n_elements, out, max_elements);
            *written = t.n_elements < max_elements ? t.n_elements : max_elements;
            return GgufStatus::OK;
        }
        case GGUF_Q5_K: {
            dequantize_q5_k_blocks(data, t.n_elements, out, max_elements);
            *written = t.n_elements < max_elements ? t.n_elements : max_elements;
            return GgufStatus::OK;
        }
        case GGUF_Q6_K: {
            dequantize_q6_k_blocks(data, t.n_elements, out, max_elements);
            *written = t.n_elements < max_elements ? t.n_elements : max_elements;
            return GgufStatus::OK;
        }
        case GGUF_Q8_0: {
            dequantize_q8_0_blocks(data, t.n_elements, out, max_elements);
            *written = t.n_elements < max_elements ? t.n_elements : max_elements;
            return GgufStatus::OK;
        }
        case GGUF_Q2_K: {
            dequantize_q2_k_blocks(data, t.n_elements, out, max_elements);
            *written = t.n_elements < max_elements ? t.n_elements : max_elements;
            return GgufStatus::OK;
        }
        case GGUF_Q3_K: {
            dequantize_q3_k_blocks(data, t.n_elements, out, max_elements);
            *written = t.n_elements < max_elements ? t.n_elements : max_elements;
            return GgufStatus::OK;
        }
        default:
            return GgufStatus::ERR_UNSUPPORTED_TYPE;
    }
}

} // namespace ltx_strata