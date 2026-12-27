// ltx-strata :: gemma3.cpp — gemma3-12B text encoder weight loading (T2V front-end).
//
// Loads the language half of gemma_3_12B_it_fp4_mixed.safetensors:
//   - embedding model.embed_tokens.weight (BF16) scaled by sqrt(hidden)
//   - 48 x TransformerBlockGemma2: NVFP4 linears (q/k/v/o, gate/up/down) kept
//     as zero-copy refs for on-the-fly dequant, bf16 norms (q/k-norm + 4 block
//     layernorms) with gemma's weight+1.0 folded in at load
//   - final model.norm.weight (BF16, +1.0)
// The vision tower / multi_modal_projector are intentionally skipped (T2V only).
#include "gemma3.hpp"
#include "nvfp4.hpp"
#include <cmath>
#include <cstring>
#include <cstdio>

namespace ltx_strata {

// ---- host bf16 helpers (bf16 = top 16 bits of f32) ----
static inline float g_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
static inline uint16_t g_f32_to_bf16(float f) {  // RNE
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// Find a tensor; returns nullptr if absent.
static const STTensorInfo* g_find(const SafetensorsFile& st, const std::string& name) {
    return st.find_tensor(name);
}

// Load a 1-D bf16 vector, optionally adding 1.0 (gemma norm add=True) and/or
// scaling. Returns an owned bf16 buffer of length n.
static uint16_t* g_load_bf16_vec(const SafetensorsFile& st, const std::string& name,
                                 int n, bool add_one, float scale, Gemma3Status& err) {
    const STTensorInfo* t = g_find(st, name);
    if (!t || t->dtype != STDType::BF16 || (int)t->byte_size != n * 2) {
        err = Gemma3Status::ERR_SHAPE;
        std::fprintf(stderr, "gemma3: missing/bad tensor %s\n", name.c_str());
        return nullptr;
    }
    const uint8_t* src = (const uint8_t*)st.tensor_data(*t);
    uint16_t* dst = (uint16_t*)std::malloc((size_t)n * 2);
    if (!dst) { err = Gemma3Status::ERR_IO; return nullptr; }
    for (int i = 0; i < n; i++) {
        uint16_t h; std::memcpy(&h, src + (size_t)i * 2, 2);
        float v = g_bf16_to_f32(h);
        if (add_one) v += 1.0f;
        if (scale != 1.0f) v *= scale;
        dst[i] = g_f32_to_bf16(v);
    }
    return dst;
}

// Bind a quantized linear (q/k/v/o/gate/up/down). The gemma_3_12B_it_fp4_mixed
// file mixes two per-tensor formats: NVFP4 (weight U8 [out,in/2] + blocked
// F8_E4M3 scales + F32 global) and float8_e4m3fn (weight F8_E4M3 [out,in] +
// F32 scalar scale). Both kept as zero-copy refs; dequant is per-layer in fwd.
static bool g_bind_linear(const SafetensorsFile& st, const std::string& prefix,
                          int out, int in, Gemma3Linear& L, Gemma3Status& err) {
    const STTensorInfo* qw = g_find(st, prefix + ".weight");
    if (!qw) {
        err = Gemma3Status::ERR_SHAPE;
        std::fprintf(stderr, "gemma3: missing tensor %s.weight\n", prefix.c_str());
        return false;
    }
    L.out = out; L.in = in; L.bf16 = nullptr;
    if (qw->dtype == STDType::U8) {                       // NVFP4
        const STTensorInfo* qs = g_find(st, prefix + ".weight_scale");
        const STTensorInfo* q2 = g_find(st, prefix + ".weight_scale_2");
        if (!qs || !q2) { err = Gemma3Status::ERR_SHAPE;
            std::fprintf(stderr, "gemma3: missing NVFP4 scales for %s\n", prefix.c_str()); return false; }
        if ((int)qw->byte_size != out * (in / 2)) { err = Gemma3Status::ERR_SHAPE; return false; }
        L.qx = (const uint8_t*)st.tensor_data(*qw);
        L.blocked_scales = (const uint8_t*)st.tensor_data(*qs);
        L.global_scale = (const float*)st.tensor_data(*q2);  // F32 scalar tensor
    } else if (qw->dtype == STDType::F8_E4M3) {           // float8_e4m3fn
        const STTensorInfo* qs = g_find(st, prefix + ".weight_scale");
        if (!qs) { err = Gemma3Status::ERR_SHAPE;
            std::fprintf(stderr, "gemma3: missing FP8 scale for %s\n", prefix.c_str()); return false; }
        if ((int)qw->byte_size != out * in) { err = Gemma3Status::ERR_SHAPE; return false; }
        L.fp8 = (const uint8_t*)st.tensor_data(*qw);
        L.fp8_scale = (const float*)st.tensor_data(*qs);
    } else {
        err = Gemma3Status::ERR_SHAPE;
        std::fprintf(stderr, "gemma3: unexpected weight dtype for %s\n", prefix.c_str());
        return false;
    }
    return true;
}

// Dequantize one bound linear (NVFP4 or FP8) into an owned bf16 [out*in] buffer.
// Used by the dequant_all path: host RAM is abundant (256 GB), so the whole
// gemma3 model can live as bf16 and the forward just streams layers to the GPU.
static Gemma3Status g_dequant_linear(Gemma3Linear& L) {
    size_t n = (size_t)L.out * L.in;
    uint16_t* buf = (uint16_t*)std::malloc(n * 2);
    if (!buf) return Gemma3Status::ERR_IO;
    if (L.is_nvfp4()) {
        Nvfp4Status s = nvfp4_dequantize(L.qx, L.blocked_scales, *L.global_scale,
                                         L.out, L.in, buf, true);
        if (s != Nvfp4Status::OK) { std::free(buf); return Gemma3Status::ERR_SHAPE; }
    } else if (L.is_fp8()) {
        float scale = *L.fp8_scale;
        for (size_t i = 0; i < n; i++)
            buf[i] = g_f32_to_bf16(f8_e4m3_to_f32(L.fp8[i]) * scale);
    } else { std::free(buf); return Gemma3Status::ERR_SHAPE; }
    L.bf16 = buf;
    return Gemma3Status::OK;
}

Gemma3Status gemma3_load(const SafetensorsFile& st, Gemma3Weights& w, bool dequant_all) {
    Gemma3Status err = Gemma3Status::OK;
    const int H = w.hidden, I = w.intermediate, NL = w.n_layers;
    const int qo = w.n_heads * w.head_dim;        // 4096
    const int kvo = w.n_kv_heads * w.head_dim;    // 2048

    // embedding: [vocab, hidden] BF16, scaled by sqrt(hidden)
    {
        const STTensorInfo* t = g_find(st, "model.embed_tokens.weight");
        if (!t || t->dtype != STDType::BF16 || (int)t->shape.size() != 2) { err = Gemma3Status::ERR_SHAPE; return err; }
        size_t r = t->shape[0], c = t->shape[1];
        if ((int)r != w.vocab || (int)c != H) { err = Gemma3Status::ERR_SHAPE; return err; }
        const uint8_t* src = (const uint8_t*)st.tensor_data(*t);
        w.embed = (uint16_t*)std::malloc(r * c * 2);
        if (!w.embed) return Gemma3Status::ERR_IO;
        float scale = std::sqrt((float)H);
        for (size_t i = 0; i < r * c; i++) {
            uint16_t h; std::memcpy(&h, src + i * 2, 2);
            w.embed[i] = g_f32_to_bf16(g_bf16_to_f32(h) * scale);
        }
    }

    // sliding_attention pattern [1024 x5, False] repeating over layer index
    auto sliding_for = [](int i) { static const int pat[6] = {1024,1024,1024,1024,1024,0}; return pat[i % 6]; };

    w.layers.resize(NL);
    for (int i = 0; i < NL; i++) {
        Gemma3LayerW& L = w.layers[i];
        std::string p = "model.layers." + std::to_string(i);
        bool ok = true;
        ok &= g_bind_linear(st, p + ".self_attn.q_proj", qo,  H,     L.q,    err);
        ok &= g_bind_linear(st, p + ".self_attn.k_proj", kvo, H,     L.k,    err);
        ok &= g_bind_linear(st, p + ".self_attn.v_proj", kvo, H,     L.v,    err);
        ok &= g_bind_linear(st, p + ".self_attn.o_proj", H,   qo,    L.o,    err);
        ok &= g_bind_linear(st, p + ".mlp.gate_proj",    I,   H,     L.gate, err);
        ok &= g_bind_linear(st, p + ".mlp.up_proj",      I,   H,     L.up,   err);
        ok &= g_bind_linear(st, p + ".mlp.down_proj",    H,   I,     L.down, err);
        if (!ok) return err;
        L.q_norm       = g_load_bf16_vec(st, p + ".self_attn.q_norm.weight",            w.head_dim, true,  1.0f, err);
        L.k_norm       = g_load_bf16_vec(st, p + ".self_attn.k_norm.weight",            w.head_dim, true,  1.0f, err);
        L.input_ln     = g_load_bf16_vec(st, p + ".input_layernorm.weight",             H,          true,  1.0f, err);
        L.post_attn_ln = g_load_bf16_vec(st, p + ".post_attention_layernorm.weight",    H,          true,  1.0f, err);
        L.pre_ff_ln    = g_load_bf16_vec(st, p + ".pre_feedforward_layernorm.weight",   H,          true,  1.0f, err);
        L.post_ff_ln   = g_load_bf16_vec(st, p + ".post_feedforward_layernorm.weight",  H,          true,  1.0f, err);
        if (!L.q_norm || !L.k_norm || !L.input_ln || !L.post_attn_ln || !L.pre_ff_ln || !L.post_ff_ln) return err;
        L.sliding_window = sliding_for(i);
        if (dequant_all) {
            // Host RAM is abundant: materialize every linear as owned bf16 now so
            // the forward never touches the NVFP4/FP8 refs or the file mapping.
            Gemma3Linear* ls[7] = { &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down };
            for (Gemma3Linear* lp : ls) {
                Gemma3Status ds = g_dequant_linear(*lp);
                if (ds != Gemma3Status::OK) { err = ds; return err; }
            }
        }
    }

    w.final_norm = g_load_bf16_vec(st, "model.norm.weight", H, true, 1.0f, err);
    if (!w.final_norm) return err;
    return Gemma3Status::OK;
}

void gemma3_free(Gemma3Weights& w) {
    if (w.embed) { std::free(w.embed); w.embed = nullptr; }
    for (auto& L : w.layers) {
        if (L.q_norm) std::free(L.q_norm);
        if (L.k_norm) std::free(L.k_norm);
        if (L.input_ln) std::free(L.input_ln);
        if (L.post_attn_ln) std::free(L.post_attn_ln);
        if (L.pre_ff_ln) std::free(L.pre_ff_ln);
        if (L.post_ff_ln) std::free(L.post_ff_ln);
        if (L.q.bf16) std::free(L.q.bf16);
        if (L.k.bf16) std::free(L.k.bf16);
        if (L.v.bf16) std::free(L.v.bf16);
        if (L.o.bf16) std::free(L.o.bf16);
        if (L.gate.bf16) std::free(L.gate.bf16);
        if (L.up.bf16) std::free(L.up.bf16);
        if (L.down.bf16) std::free(L.down.bf16);
    }
    w.layers.clear();
    if (w.final_norm) { std::free(w.final_norm); w.final_norm = nullptr; }
}

} // namespace ltx_strata