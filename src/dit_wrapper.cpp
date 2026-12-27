// ltx-strata :: dit_wrapper.cpp — Step 7c latent<->token wrapper (contract: dit_wrapper.hpp).
//
// Semantics sources (traced 2026-12-24; see header):
//   - timestep embedder: model.py:55-206 (sinusoidal dim 256, flip_sin_to_cos=True,
//     downscale_freq_shift=0, max_period=10000) + TimestepEmbedding (linear_1 -> SiLU ->
//     linear_2). The sinusoidal kernel (sinusoidal_bf16_gpu, Step 5c) is torch-CUDA-parity.
//   - output adaLN: model.py:1423-1451 — sst[None,None] + emb[:,:,None]; shift=row0,
//     scale=row1; norm_out non-affine LayerNorm eps 1e-6 (f32 math, one bf16 rounding);
//     modulation uses the torch-eager per-op chain (same as ctx_modulate_bf16_gpu).
//   - patchify: symmetric_patchifier "b c (f p1)(h p2)(w p3) -> b (f h w)(c p1 p2 p3)",
//     p=1 -> pure token permutation + patchify_proj Linear; audio "b c t f -> b t (c f)".
//
// All GEMMs: gemm_bf16_bias_bf16out_bt (GGUF flat 2D = original (out,in) row-major).
#include "dit_wrapper.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ltx_strata {

bool dw_load_bf16(GGUFFile& g, const char* name, uint16_t* dst_dev,
                  void* raw_stage, size_t raw_stage_cap) {
    const GGUFTensorInfo* t = g.find_tensor(name);
    if (!t) { std::fprintf(stderr, "dit_wrapper: tensor missing: %s\n", name); return false; }
    size_t ne = t->n_elements;
    if (ne == 0) {
        ne = 1;
        for (auto d : t->dims) ne *= (size_t)d;
    }
    size_t nb = gguf_quant_total_bytes(t->type, ne);
    if (nb == 0) nb = gguf_item_size(t->type) * ne;
    if (nb == 0) { std::fprintf(stderr, "dit_wrapper: unsupported type %u for %s\n", t->type, name); return false; }
    if (nb > raw_stage_cap) { std::fprintf(stderr, "dit_wrapper: raw stage too small for %s (%zu B)\n", name, nb); return false; }
    if (cudaMemcpy(raw_stage, g.tensor_data(*t), nb, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    dequant_gguf_gpu(raw_stage, t->type, ne, dst_dev, true);
    return true;
}

// 8d-3: merge delta = scale * lora_B @ lora_A into a FRESH device copy of W[N,K]
// (the caller's weight buffer is never modified — repeated calls stay idempotent).
// Returns the temp device pointer (caller frees) or nullptr on failure.
static uint16_t* dw_merge_tmp(const uint16_t* w_dev, int N, int K, const LoraLayer* L) {
    if (!L || L->in_dim != K || L->out_dim != N) return nullptr;
    uint16_t* tmp = nullptr;
    if (cudaMalloc((void**)&tmp, (size_t)N * K * 2) != cudaSuccess) return nullptr;
    if (cudaMemcpy(tmp, w_dev, (size_t)N * K * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        cudaFree(tmp); return nullptr;
    }
    uint16_t *da = nullptr, *db = nullptr;
    const size_t na = (size_t)L->rank * L->in_dim, nb = (size_t)L->out_dim * L->rank;
    bool ok = cudaMalloc((void**)&da, na * 2) == cudaSuccess &&
              cudaMalloc((void**)&db, nb * 2) == cudaSuccess &&
              cudaMemcpy(da, L->A, na * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(db, L->B, nb * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
              gemm_bf16_lora_merge((const __nv_bfloat16*)db, (const __nv_bfloat16*)da,
                                   tmp, N, (int)L->rank, K, L->scale) == KernelStatus::OK;
    if (da) cudaFree(da);
    if (db) cudaFree(db);
    if (!ok) { cudaFree(tmp); return nullptr; }
    // 8d-8: dump patchify/output merged tiles for WD parity (LTX_PX_DUMP=<prefix>).
    if (std::getenv("LTX_PX_DUMP")) {
        static bool s_pv = false, s_pa = false, s_pov = false, s_poa = false;
        const char* suf = nullptr;
        bool* done = nullptr;
        if (L->name == "patchify_proj.weight")            { suf = "patchify_v"; done = &s_pv; }
        else if (L->name == "audio_patchify_proj.weight") { suf = "patchify_a"; done = &s_pa; }
        else if (L->name == "proj_out.weight")            { suf = "proj_out_v"; done = &s_pov; }
        else if (L->name == "audio_proj_out.weight")      { suf = "proj_out_a"; done = &s_poa; }
        if (suf && !*done) {
            std::vector<uint16_t> h((size_t)N * K);
            if (cudaMemcpy(h.data(), tmp, (size_t)N * K * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::string path = std::string(std::getenv("LTX_PX_DUMP")) + "." + suf + ".u16";
                FILE* f = std::fopen(path.c_str(), "wb");
                if (f) { std::fwrite(h.data(), 2, h.size(), f); std::fclose(f); }
                std::fprintf(stderr, "LTX px dump %s -> %s (%zu elems, N=%d K=%d)\n",
                             L->name.c_str(), path.c_str(), h.size(), N, K);
                *done = true;
            }
        }
    }
    return tmp;
}

int dit_timestep_emb(const uint16_t* l1w, const uint16_t* l1b,
                     const uint16_t* l2w, const uint16_t* l2b,
                     int dim, float t, uint16_t* emb_out, uint16_t* scratch,
                     const LoraLayer* l1, const LoraLayer* l2) {
    // scratch layout: [0..255] sinusoidal bf16 row; [256..256+dim) mid bf16.
    float* t_dev = nullptr;
    if (cudaMalloc((void**)&t_dev, 4) != cudaSuccess) return -1;
    if (cudaMemcpy(t_dev, &t, 4, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(t_dev); return -2; }
    // 8d-3: optional LoRA — merged copies (freed at exit; caller buffers untouched).
    uint16_t *t1 = nullptr, *t2 = nullptr;
    const uint16_t *w1 = l1w, *w2 = l2w;
    if (l1) { t1 = dw_merge_tmp(l1w, dim, 256, l1); if (!t1) { cudaFree(t_dev); return -5; } w1 = t1; }
    if (l2) { t2 = dw_merge_tmp(l2w, dim, dim, l2); if (!t2) { cudaFree(t_dev); if (t1) cudaFree(t1); return -6; } w2 = t2; }
    sinusoidal_bf16_gpu(t_dev, scratch, 1);
    cudaFree(t_dev);
    uint16_t* mid = scratch + 256;
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)scratch, (const __nv_bfloat16*)w1,
                                  l1b, mid, 1, 256, dim) != KernelStatus::OK) {
        if (t1) cudaFree(t1); if (t2) cudaFree(t2); return -3;
    }
    silu_bf16_gpu(mid, mid, (size_t)dim);
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)mid, (const __nv_bfloat16*)w2,
                                  l2b, emb_out, 1, dim, dim) != KernelStatus::OK) {
        if (t1) cudaFree(t1); if (t2) cudaFree(t2); return -4;
    }
    if (t1) cudaFree(t1);
    if (t2) cudaFree(t2);
    return 0;
}

int dit_patchify_video(const uint16_t* lat_host, int F, int H, int W,
                       const uint16_t* pw_dev, const uint16_t* pb_dev, int dim,
                       uint16_t* tok_dev, uint16_t* stage_dev, const LoraLayer* L) {
    const size_t Tv = (size_t)F * (size_t)H * (size_t)W;
    std::vector<uint16_t> tok(Tv * 128);
    // lat [1,128,F,H,W] channel-first: lat[c, t] at c*Tv + t; token row t = lat[:, t].
    for (size_t t = 0; t < Tv; ++t)
        for (int c = 0; c < 128; ++c)
            tok[t * 128 + (size_t)c] = lat_host[(size_t)c * Tv + t];
    if (cudaMemcpy(stage_dev, tok.data(), Tv * 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    const uint16_t* w = pw_dev;
    uint16_t* tmp = nullptr;
    if (L) { tmp = dw_merge_tmp(pw_dev, dim, 128, L); if (!tmp) return -3; w = tmp; }
    // 8d-15: dump the patchify GEMM's exact operands (input tokens, effective weight, bias)
    // so we can replay them through the engine's own kernel and bit-compare vs production.
    if (const char* d = std::getenv("LTX_PXIO_DUMP")) {
        static bool dumped = false;
        if (!dumped) {
            dumped = true;
            std::vector<uint16_t> h((size_t)Tv * 128);
            cudaMemcpy(h.data(), stage_dev, (size_t)Tv * 128 * 2, cudaMemcpyDeviceToHost);
            FILE* f = nullptr;
            if (fopen_s(&f, (std::string(d) + ".pxin.u16").c_str(), "wb") == 0) { fwrite(h.data(), 2, h.size(), f); fclose(f); }
            std::vector<uint16_t> hw((size_t)dim * 128);
            cudaMemcpy(hw.data(), w, (size_t)dim * 128 * 2, cudaMemcpyDeviceToHost);
            if (fopen_s(&f, (std::string(d) + ".pxw.u16").c_str(), "wb") == 0) { fwrite(hw.data(), 2, hw.size(), f); fclose(f); }
            std::vector<uint16_t> hb(dim);
            cudaMemcpy(hb.data(), pb_dev, (size_t)dim * 2, cudaMemcpyDeviceToHost);
            if (fopen_s(&f, (std::string(d) + ".pxb.u16").c_str(), "wb") == 0) { fwrite(hb.data(), 2, hb.size(), f); fclose(f); }
            std::fprintf(stderr, "LTX_PXIO_DUMP: wrote %s.px{in,w,b}.u16 (Tv=%zu dim=%d)\n", d, Tv, dim);
        }
    }
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)stage_dev, (const __nv_bfloat16*)w,
                                  pb_dev, tok_dev, (int)Tv, 128, dim) != KernelStatus::OK) {
        if (tmp) cudaFree(tmp); return -2;
    }
    if (tmp) cudaFree(tmp);
    return 0;
}

void dit_unpatchify_video(const uint16_t* tok_host, int F, int H, int W, uint16_t* lat_host) {
    const size_t Tv = (size_t)F * (size_t)H * (size_t)W;
    for (size_t t = 0; t < Tv; ++t)
        for (int c = 0; c < 128; ++c)
            lat_host[(size_t)c * Tv + t] = tok_host[t * 128 + (size_t)c];
}

int dit_patchify_audio(const uint16_t* lat_host, int Ta,
                       const uint16_t* pw_dev, const uint16_t* pb_dev, int dim,
                       uint16_t* tok_dev, uint16_t* stage_dev, const LoraLayer* L) {
    // lat [1,8,Ta,16]: lat[c,t,f] at c*Ta*16 + t*16 + f; token[t, c*16+f].
    std::vector<uint16_t> tok((size_t)Ta * 128);
    for (int t = 0; t < Ta; ++t)
        for (int c = 0; c < 8; ++c)
            for (int f = 0; f < 16; ++f)
                tok[(size_t)t * 128 + (size_t)(c * 16 + f)] =
                    lat_host[(size_t)c * Ta * 16 + (size_t)t * 16 + (size_t)f];
    if (cudaMemcpy(stage_dev, tok.data(), (size_t)Ta * 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    const uint16_t* w = pw_dev;
    uint16_t* tmp = nullptr;
    if (L) { tmp = dw_merge_tmp(pw_dev, dim, 128, L); if (!tmp) return -3; w = tmp; }
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)stage_dev, (const __nv_bfloat16*)w,
                                  pb_dev, tok_dev, Ta, 128, dim) != KernelStatus::OK) {
        if (tmp) cudaFree(tmp); return -2;
    }
    if (tmp) cudaFree(tmp);
    return 0;
}

void dit_unpatchify_audio(const uint16_t* tok_host, int Ta, uint16_t* lat_host) {
    for (int t = 0; t < Ta; ++t)
        for (int c = 0; c < 8; ++c)
            for (int f = 0; f < 16; ++f)
                lat_host[(size_t)c * Ta * 16 + (size_t)t * 16 + (size_t)f] =
                    tok_host[(size_t)t * 128 + (size_t)(c * 16 + f)];
}

int dit_output_path(const uint16_t* x_dev, int T, int dim,
                    const uint16_t* emb_host, const uint16_t* sst_host,
                    const uint16_t* pw_dev, const uint16_t* pb_dev, int out_ch,
                    uint16_t* out_dev, uint16_t* mod_dev, const LoraLayer* L) {
    const size_t n = (size_t)T * (size_t)dim;
    // 1. D2H tokens.
    std::vector<uint16_t> x(n);
    if (cudaMemcpy(x.data(), x_dev, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    // 2. norm_out: bf16 -> f32 -> LayerNorm(non-affine, eps 1e-6) -> bf16 (one rounding).
    std::vector<float> xf(n), ln(n);
    for (size_t i = 0; i < n; ++i) xf[i] = bf16_to_f32_host(x[i]);
    std::vector<float> ones((size_t)dim, 1.f), zeros((size_t)dim, 0.f);
    layernorm_f32_cpu(xf.data(), ln.data(), T, dim, 1e-6f, ones.data(), zeros.data());
    std::vector<uint16_t> normed(n);
    for (size_t i = 0; i < n; ++i) normed[i] = f32_to_bf16_rne(ln[i]);
    // 3. Per-batch shift/scale rows: bf16(sst[row,d] + emb[d]) (torch bf16 add = f32 + RNE).
    std::vector<uint16_t> shift_row((size_t)dim), scale_row((size_t)dim);
    for (int d = 0; d < dim; ++d) {
        const float e = bf16_to_f32_host(emb_host[d]);
        shift_row[d] = f32_to_bf16_rne(bf16_to_f32_host(sst_host[d]) + e);
        scale_row[d] = f32_to_bf16_rne(bf16_to_f32_host(sst_host[(size_t)dim + d]) + e);
    }
    // 4. Modulate — torch-eager per-op chain (identical to k_ctx_modulate):
    //    t1 = bf16(1+scale); t2 = bf16(x*t1); out = bf16(t2+shift); broadcast over tokens.
    auto rne = [](float v) -> float { return bf16_to_f32_host(f32_to_bf16_rne(v)); };
    std::vector<uint16_t> mod(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t d = i % (size_t)dim;
        const float t1 = rne(1.f + bf16_to_f32_host(scale_row[d]));
        const float t2 = rne(bf16_to_f32_host(normed[i]) * t1);
        mod[i] = f32_to_bf16_rne(t2 + bf16_to_f32_host(shift_row[d]));
    }
    // 5. proj_out GEMM on device (8d-3: optional LoRA merge into a fresh copy).
    if (cudaMemcpy(mod_dev, mod.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) return -2;
    const uint16_t* w = pw_dev;
    uint16_t* tmp = nullptr;
    if (L) { tmp = dw_merge_tmp(pw_dev, out_ch, dim, L); if (!tmp) return -4; w = tmp; }
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)mod_dev, (const __nv_bfloat16*)w,
                                  pb_dev, out_dev, T, dim, out_ch) != KernelStatus::OK) {
        if (tmp) cudaFree(tmp); return -3;
    }
    if (tmp) cudaFree(tmp);
    return 0;
}

} // namespace ltx_strata