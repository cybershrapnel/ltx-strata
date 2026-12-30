// ltx-strata :: gemma4.cpp — gemma4-12B-LTX loader (LTX-2.5 text front-end).
//
// See gemma4.hpp for the architecture + provenance (comfy/text_encoders/
// gemma4.py). All language weights are plain BF16 in
// gemma4-12b-with-proj-ltx-2.5-bf16.safetensors -> zero-copy refs into the
// mapped file (no dequant, no materialization). The vision tower / audio
// projector / multi_modal_projector tensors are intentionally skipped (T2V
// text-only path), same as the gemma3 loader skips the vision tower.
//
// Norm weights are loaded AS-IS: comfy's gemma4 RMSNorm (llama.py:624-632,
// add=False default) applies the standard x*w — NOT gemma3's +1.0 folding.
// Verified empirically on the real file (q_norm ~1.02 const, k_norm ~0.12
// const, block norms wild multipliers; the projection's per-tap RMS-norm
// absorbs scale).
//
// Geometry per layer (cross-checked against Gemma4_12B_Config):
//   sliding (i % 6 != 5): q[4096,3840] k[2048,3840] v[2048,3840] o[3840,4096],
//                         q/k_norm[256], window 1024
//   global  (i % 6 == 5): q[8192,3840] k[512,3840] (NO v_proj) o[3840,8192],
//                         q/k_norm[512], window 0
#include "gemma4.hpp"

#include <cstdio>
#include <string>

namespace ltx_strata {

namespace {

const STTensorInfo* g_find(const SafetensorsFile& st, const std::string& name) {
    return st.find_tensor(name.c_str());
}

// BF16 zero-copy ref with exact numel check.
bool ref_bf16(const SafetensorsFile& st, const std::string& name,
              const uint16_t*& out, size_t expect_numel) {
    const STTensorInfo* t = g_find(st, name);
    if (!t || t->dtype != STDType::BF16) {
        std::fprintf(stderr, "gemma4: missing/not-BF16 tensor %s\n", name.c_str());
        return false;
    }
    size_t n = 1;
    for (int64_t d : t->shape) n *= (size_t)d;
    if (n != expect_numel) {
        std::fprintf(stderr, "gemma4: %s numel %zu != expected %zu\n", name.c_str(), n, expect_numel);
        return false;
    }
    out = (const uint16_t*)st.tensor_data(*t);
    return true;
}

// Linear [out, H] ref (q/k/v/gate/up — input dim must equal hidden).
bool ref_linear_inH(const SafetensorsFile& st, const std::string& name, Gemma4Linear& lin, int H) {
    const STTensorInfo* t = g_find(st, name);
    if (!t || t->dtype != STDType::BF16 || t->shape.size() != 2) {
        std::fprintf(stderr, "gemma4: missing/not-2D-BF16 tensor %s\n", name.c_str());
        return false;
    }
    if ((int)t->shape[1] != H) {
        std::fprintf(stderr, "gemma4: %s in=%lld != hidden %d\n", name.c_str(), (long long)t->shape[1], H);
        return false;
    }
    lin.w = (const uint16_t*)st.tensor_data(*t);
    lin.out = (int)t->shape[0]; lin.in = H;
    return true;
}

} // namespace

Gemma4Status gemma4_load(const SafetensorsFile& st, Gemma4Weights& w) {
    const int H = w.hidden, I = w.intermediate, NL = w.n_layers;

    // embedding [vocab, H] — vocab derived from the file (gemma4 = 262144,
    // NOT gemma3's padded 262208). sqrt(H) scaling happens at gather time
    // (gemma4.cu), numerically identical to gemma3's load-time materialization.
    {
        const STTensorInfo* t = g_find(st, "model.embed_tokens.weight");
        if (!t || t->dtype != STDType::BF16 || t->shape.size() != 2) {
            std::fprintf(stderr, "gemma4: missing embed_tokens\n"); return Gemma4Status::ERR_SHAPE;
        }
        w.vocab = (int)t->shape[0];
        if ((int)t->shape[1] != H) { std::fprintf(stderr, "gemma4: embed cols != hidden\n"); return Gemma4Status::ERR_SHAPE; }
        w.embed = (const uint16_t*)st.tensor_data(*t);
    }
    // final norm
    if (!ref_bf16(st, "model.norm.weight", w.final_norm, (size_t)H)) return Gemma4Status::ERR_SHAPE;

    w.layers.resize(NL);
    for (int i = 0; i < NL; i++) {
        Gemma4LayerW& L = w.layers[i];
        const std::string P = "model.layers." + std::to_string(i) + ".";
        const bool sliding = (i % 6) != 5;   // sliding_attention = [1024 x5, False]
        // attention linears
        if (!ref_linear_inH(st, P + "self_attn.q_proj.weight", L.q, H)) return Gemma4Status::ERR_SHAPE;
        if (!ref_linear_inH(st, P + "self_attn.k_proj.weight", L.k, H)) return Gemma4Status::ERR_SHAPE;
        if (sliding) {
            if (!ref_linear_inH(st, P + "self_attn.v_proj.weight", L.v, H)) return Gemma4Status::ERR_SHAPE;
        } // global layers have NO v_proj (k_eq_v, gemma4.py:300-302)
        // o_proj is [H, QO] — transposed orientation vs q/k/v
        {
            const STTensorInfo* t = g_find(st, P + "self_attn.o_proj.weight");
            if (!t || t->dtype != STDType::BF16 || t->shape.size() != 2) {
                std::fprintf(stderr, "gemma4: missing o_proj layer %d\n", i); return Gemma4Status::ERR_SHAPE;
            }
            if ((int)t->shape[0] != H) { std::fprintf(stderr, "gemma4: o_proj out != hidden (layer %d)\n", i); return Gemma4Status::ERR_SHAPE; }
            L.o.w = (const uint16_t*)st.tensor_data(*t);
            L.o.out = H; L.o.in = (int)t->shape[1];
        }
        // mlp
        if (!ref_linear_inH(st, P + "mlp.gate_proj.weight", L.gate, H)) return Gemma4Status::ERR_SHAPE;
        if (!ref_linear_inH(st, P + "mlp.up_proj.weight", L.up, H)) return Gemma4Status::ERR_SHAPE;
        {   // down: [H, I]
            const STTensorInfo* t = g_find(st, P + "mlp.down_proj.weight");
            if (!t || t->dtype != STDType::BF16 || t->shape.size() != 2) {
                std::fprintf(stderr, "gemma4: missing down_proj layer %d\n", i); return Gemma4Status::ERR_SHAPE;
            }
            if ((int)t->shape[0] != H || (int)t->shape[1] != I) {
                std::fprintf(stderr, "gemma4: down_proj shape (layer %d)\n", i); return Gemma4Status::ERR_SHAPE;
            }
            L.down.w = (const uint16_t*)st.tensor_data(*t); L.down.out = H; L.down.in = I;
        }
        // q/k norm [HD] — HD from the file (256 sliding, 512 global)
        const STTensorInfo* tq = g_find(st, P + "self_attn.q_norm.weight");
        const STTensorInfo* tk = g_find(st, P + "self_attn.k_norm.weight");
        if (!tq || tq->dtype != STDType::BF16 || tq->shape.size() != 1) {
            std::fprintf(stderr, "gemma4: missing q_norm layer %d\n", i); return Gemma4Status::ERR_SHAPE;
        }
        if (!tk || tk->dtype != STDType::BF16 || tk->shape.size() != 1) {
            std::fprintf(stderr, "gemma4: missing k_norm layer %d\n", i); return Gemma4Status::ERR_SHAPE;
        }
        int HD = (int)tq->shape[0];
        if ((int)tk->shape[0] != HD) { std::fprintf(stderr, "gemma4: q/k_norm HD mismatch layer %d\n", i); return Gemma4Status::ERR_SHAPE; }
        // geometry cross-checks vs Gemma4_12B_Config (gemma4.py:100-115)
        int NH = L.q.out / HD;
        int NKV = L.k.out / HD;
        if (NH * HD != L.q.out || NKV * HD != L.k.out) {
            std::fprintf(stderr, "gemma4: geometry mismatch layer %d (q=%d k=%d HD=%d)\n", i, L.q.out, L.k.out, HD);
            return Gemma4Status::ERR_SHAPE;
        }
        if (sliding) {
            if (HD != 256 || NH != 16 || NKV != 8 || L.v.out != 2048 || L.o.in != 4096) {
                std::fprintf(stderr, "gemma4: sliding geometry FAIL layer %d (HD=%d NH=%d NKV=%d v=%d oin=%d)\n",
                             i, HD, NH, NKV, L.v.out, L.o.in);
                return Gemma4Status::ERR_SHAPE;
            }
            L.sliding_window = 1024;
        } else {
            if (HD != 512 || NH != 16 || NKV != 1 || L.v.w != nullptr || L.o.in != 8192) {
                std::fprintf(stderr, "gemma4: global geometry FAIL layer %d (HD=%d NH=%d NKV=%d v=%p oin=%d)\n",
                             i, HD, NH, NKV, (void*)L.v.w, L.o.in);
                return Gemma4Status::ERR_SHAPE;
            }
            L.sliding_window = 0;
        }
        L.n_heads = NH; L.n_kv_heads = NKV; L.head_dim = HD;
        if (!ref_bf16(st, P + "self_attn.q_norm.weight", L.q_norm, (size_t)HD)) return Gemma4Status::ERR_SHAPE;
        if (!ref_bf16(st, P + "self_attn.k_norm.weight", L.k_norm, (size_t)HD)) return Gemma4Status::ERR_SHAPE;
        if (!ref_bf16(st, P + "input_layernorm.weight", L.input_ln, (size_t)H)) return Gemma4Status::ERR_SHAPE;
        if (!ref_bf16(st, P + "post_attention_layernorm.weight", L.post_attn_ln, (size_t)H)) return Gemma4Status::ERR_SHAPE;
        if (!ref_bf16(st, P + "pre_feedforward_layernorm.weight", L.pre_ff_ln, (size_t)H)) return Gemma4Status::ERR_SHAPE;
        if (!ref_bf16(st, P + "post_feedforward_layernorm.weight", L.post_ff_ln, (size_t)H)) return Gemma4Status::ERR_SHAPE;
        // layer_scalar: [1] bf16, NO .weight suffix (gemma4.py:321-322)
        if (!ref_bf16(st, P + "layer_scalar", L.layer_scalar, 1)) return Gemma4Status::ERR_SHAPE;
    }
    return Gemma4Status::OK;
}

void gemma4_free(Gemma4Weights& w) {
    // Zero-copy: every weight is a ref into the mapped safetensors file.
    (void)w;
}

} // namespace ltx_strata
