#include "lora.hpp"

#include <cstring>
#include <cstdio>

namespace ltx_strata {

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bool ends_with(const std::string& s, const char* suf) {
    size_t ls = std::strlen(suf);
    return s.size() >= ls && s.compare(s.size() - ls, ls, suf) == 0;
}

constexpr size_t K_LORA_A = 14;  // strlen(".lora_A.weight") == strlen(".lora_B.weight")
constexpr size_t K_ALPHA  = 6;   // strlen(".alpha")

} // namespace

ErrorCode LoraModel::open(const std::string& path, float strength) {
    layers_.clear();
    ErrorCode ec = file_.open(path);
    if (ec != ErrorCode::OK) return ec;

    struct Entry {
        const STTensorInfo* A = nullptr;
        const STTensorInfo* B = nullptr;
        float alpha = 0.0f;
        bool has_alpha = false;
    };
    std::unordered_map<std::string, Entry> by_base;  // key = "diffusion_model.<X>"

    for (size_t i = 0; i < file_.tensor_count(); i++) {
        const STTensorInfo& t = file_.tensor_info(i);
        const std::string& n = t.name;
        std::string base;
        int kind = 0;  // 1=A 2=B 3=alpha
        if (ends_with(n, ".lora_A.weight"))      { base = n.substr(0, n.size() - K_LORA_A); kind = 1; }
        else if (ends_with(n, ".lora_B.weight")) { base = n.substr(0, n.size() - K_LORA_A); kind = 2; }
        else if (ends_with(n, ".alpha"))         { base = n.substr(0, n.size() - K_ALPHA);  kind = 3; }
        else continue;
        Entry& e = by_base[base];
        if (kind == 1) e.A = &t;
        else if (kind == 2) e.B = &t;
        else {  // alpha scalar (bf16 or f32)
            const void* p = file_.tensor_data(t);
            if (p && t.dtype == STDType::BF16 && t.byte_size >= 2) {
                e.alpha = bf16_bits_to_f32(*static_cast<const uint16_t*>(p));
                e.has_alpha = true;
            } else if (p && t.dtype == STDType::F32 && t.byte_size >= 4) {
                std::memcpy(&e.alpha, p, 4);
                e.has_alpha = true;
            }
        }
    }

    const std::string prefix = "diffusion_model.";
    int skipped = 0;
    for (auto& kv : by_base) {
        const Entry& e = kv.second;
        if (!e.A || !e.B) { ++skipped; continue; }  // need both A and B
        if (e.A->shape.size() < 2 || e.B->shape.size() < 2) { ++skipped; continue; }
        const int64_t rank = e.A->shape[0];
        const int64_t in_dim = e.A->shape[1];
        const int64_t out_dim = e.B->shape[0];
        if (rank <= 0 || e.B->shape[1] != rank) { ++skipped; continue; }

        std::string eng = kv.first;
        if (eng.rfind(prefix, 0) == 0) eng = eng.substr(prefix.size());
        eng += ".weight";

        const float alpha_eff = e.has_alpha ? (e.alpha / static_cast<float>(rank)) : 1.0f;
        LoraLayer L;
        L.A = static_cast<const uint16_t*>(file_.tensor_data(*e.A));
        L.B = static_cast<const uint16_t*>(file_.tensor_data(*e.B));
        L.rank = rank; L.in_dim = in_dim; L.out_dim = out_dim;
        L.scale = strength * alpha_eff;
        L.name = eng;
        layers_.emplace(eng, L);
    }
    std::printf("LoraModel: loaded %zu LoRA layers (strength %g, skipped %d incomplete)\n",
                layers_.size(), strength, skipped);
    return ErrorCode::OK;
}

const LoraLayer* LoraModel::find(const std::string& engine_name) const {
    auto it = layers_.find(engine_name);
    return it == layers_.end() ? nullptr : &it->second;
}

} // namespace ltx_strata