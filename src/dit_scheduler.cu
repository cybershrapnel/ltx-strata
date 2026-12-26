// ltx-strata :: dit_scheduler.cu — Step 5c: timestep embedders, adaLN expansion, rope PE build.
//
// Contract + source map: scheduler.hpp. Numerical policy:
//   - sinusoidal/silu/pe cos-sin run on DEVICE (cosf/sinf/expf = torch CUDA functions) so the
//     bf16 stores are bit-exact vs production; host code only builds f32 freqs (all-IEEE ops).
//   - embedder GEMMs = gemm_bf16_bias_bf16out_bt (flat (out,in) buffers; prod F.linear semantics).
//   - ada expansion = ONE bf16 add per element (get_ada_values: table_slice + emb), then
//     spatial replication (CompressedTimestep.expand_for_computation).
//   - indices via the numpy-f64 path (config frequencies_precision=float64):
//     idx[i] = f32(pow(10000, i/(I-1)) * pi/2); endpoint i=I-1 -> exactly 1.0 (numpy forces it).

#include "scheduler.hpp"

#include "kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace ltx_strata {

namespace {

// ---- weight tiling (same policy as dit_block.cpp: BF16 direct H2D; else stage+dequant) ----
ErrorCode sc_tile(const WRef& r, SchedScratch& sc, uint16_t* dst, size_t cap) {
    const size_t ne = r.numel();
    if (!r.valid() || ne > cap) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (r.type == GGUF_BF16) {
        return cudaMemcpy(dst, r.data, ne * 2, cudaMemcpyHostToDevice) == cudaSuccess
                   ? ErrorCode::OK
                   : ErrorCode::ERR_CUDA_OOM;
    }
    size_t nb = gguf_quant_total_bytes(r.type, ne);
    if (nb == 0) nb = gguf_item_size(r.type) * ne;
    if (!sc.raw || nb > sc.raw_bytes) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (cudaMemcpy(sc.raw, r.data, nb, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    dequant_gguf_gpu(sc.raw, r.type, ne, dst, true);
    return ErrorCode::OK;
}

ErrorCode sc_linear(const WRef& wgt, const WRef& bias, const uint16_t* x, uint16_t* y,
                    int M, int K, int N, SchedScratch& sc, const LoraLayer* L = nullptr) {
    if (sc_tile(wgt, sc, sc.wtile, sc.wtile_elems) != ErrorCode::OK) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (L) {
        // 8d-3: merge delta = scale * lora_B @ lora_A into the dequantized tile
        // (same kernel/semantics as dit_block.cpp linear(); staging allocated lazily).
        const int64_t r = L->rank;
        if (L->in_dim != K || L->out_dim != N) return ErrorCode::ERR_INVALID_SHAPE;
        const size_t na = (size_t)r * (size_t)K, nb = (size_t)N * (size_t)r;
        constexpr size_t CA = 1u << 21, CB = 16u << 20;  // A: 384x4096; B: 36864x384 (+margin)
        if (na > CA || nb > CB) return ErrorCode::ERR_ARENA_EXHAUSTED;
        if (!sc.lora_a && cudaMalloc(&sc.lora_a, CA * 2) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
        if (!sc.lora_b && cudaMalloc(&sc.lora_b, CB * 2) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
        if (cudaMemcpy(sc.lora_a, L->A, na * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return ErrorCode::ERR_CUDA_OOM;
        if (cudaMemcpy(sc.lora_b, L->B, nb * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return ErrorCode::ERR_CUDA_OOM;
        if (gemm_bf16_lora_merge((const __nv_bfloat16*)sc.lora_b, (const __nv_bfloat16*)sc.lora_a,
                                 sc.wtile, N, (int)r, K, L->scale) != KernelStatus::OK)
            return ErrorCode::ERR_CUDA_OOM;
        // 8d-9: dump ALL 8 embedders' lin1/lin2/lin merged tiles (parity gate vs
        // production). Keyed by family prefix + layer, one-shot per file.
        static std::set<std::string> s_emb_done;
        if (const char* ed = std::getenv("LTX_EMB_DUMP")) {
            const std::string& nm = L->name;
            if (nm.find("adaln_single") != std::string::npos) {   // all 8 embedders
                int tag = -1;
                if (nm.find("linear_1") != std::string::npos)      tag = 0;
                else if (nm.find("linear_2") != std::string::npos) tag = 1;
                else if (nm.find("linear") != std::string::npos)   tag = 2;
                if (tag >= 0) {
                    static const char* tn[3] = {"lin1", "lin2", "lin"};
                    std::size_t dot = nm.find('.');
                    std::string fam = (dot == std::string::npos) ? nm : nm.substr(0, dot);
                    std::string key = fam + "." + tn[tag];
                    if (s_emb_done.insert(key).second) {
                        std::vector<uint16_t> h((size_t)N * K);
                        if (cudaMemcpy(h.data(), sc.wtile, (size_t)N * K * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
                            std::string path = std::string(ed) + "." + key + ".u16";
                            FILE* f = std::fopen(path.c_str(), "wb");
                            if (f) { std::fwrite(h.data(), 2, h.size(), f); std::fclose(f); }
                            std::fprintf(stderr, "LTX emb dump[%s] name=%s -> %s (%zu elems)\n",
                                         key.c_str(), nm.c_str(), path.c_str(), h.size());
                        }
                    }
                }
            }
        }
    }
    if (sc_tile(bias, sc, sc.btile, sc.btile_elems) != ErrorCode::OK) return ErrorCode::ERR_ARENA_EXHAUSTED;
    // B = flat (out,in) buffer -> y = x @ B^T (production F.linear semantics; see dit_block.hpp §4).
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)x, (const __nv_bfloat16*)sc.wtile, sc.btile,
                                  y, M, K, N) != KernelStatus::OK)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

} // namespace

ErrorCode resolve_single(GGUFFile& g, const char* prefix, SingleW& w, size_t& dim, size_t& coeff,
                         const LoraModel* lora) {
    const std::string p = std::string(prefix) + ".";
    auto get = [&](const char* s, WRef& r) {
        const GGUFTensorInfo* t = g.find_tensor(p + s);
        if (!t) return false;
        r.data = g.tensor_data(*t);
        r.type = t->type;
        r.ndim = (int)t->dims.size();
        r.d0 = (int64_t)t->dims[0];
        r.d1 = r.ndim > 1 ? (int64_t)t->dims[1] : 1;
        return true;
    };
    const bool ok =
        get("emb.timestep_embedder.linear_1.weight", w.lin1_w) &&
        get("emb.timestep_embedder.linear_1.bias", w.lin1_b) &&
        get("emb.timestep_embedder.linear_2.weight", w.lin2_w) &&
        get("emb.timestep_embedder.linear_2.bias", w.lin2_b) &&
        get("linear.weight", w.out_w) &&
        get("linear.bias", w.out_b);
    if (!ok) {
        std::printf("resolve_single: missing tensor(s) under '%s'\n", prefix);
        return ErrorCode::ERR_IO_FAILED;
    }
    if (lora) {  // 8d-3: attach the embedder LoRA deltas by engine name.
        w.lin1 = lora->find(p + "emb.timestep_embedder.linear_1.weight");
        w.lin2 = lora->find(p + "emb.timestep_embedder.linear_2.weight");
        w.lout = lora->find(p + "linear.weight");
    }
    dim = (size_t)w.lin1_w.d1;                    // stored (256, dim)
    coeff = (size_t)(w.out_w.d1 / (int64_t)dim);  // stored (dim, coeff*dim)
    return ErrorCode::OK;
}

ErrorCode adaln_single_run(const SingleW& w, size_t dim, size_t coeff,
                           const float* t_scaled, size_t N,
                           uint16_t* emb, uint16_t* out, SchedScratch& sc) {
    const size_t nproj = N * 256;
    const size_t ndim = N * dim;
    if (nproj > sc.proj_elems || ndim > sc.h1_elems) return ErrorCode::ERR_ARENA_EXHAUSTED;
    // 1. sinusoidal f32 -> bf16 (device trig; torch-parity) -> proj scratch
    float* d_t = nullptr;
    if (cudaMalloc(&d_t, N * 4) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(d_t, t_scaled, N * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_t);
        return ErrorCode::ERR_CUDA_OOM;
    }
    sinusoidal_bf16_gpu(d_t, sc.proj, N);
    cudaFree(d_t);
    // 2. lin1 -> h1; silu in-place
    if (sc_linear(w.lin1_w, w.lin1_b, sc.proj, sc.h1, (int)N, 256, (int)dim, sc, w.lin1) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    silu_bf16_gpu(sc.h1, sc.h1, ndim);
    // 3. lin2 -> emb (caller buffer, KEPT RAW = production output 2); silu(emb) -> h1 (dead after lin2)
    if (sc_linear(w.lin2_w, w.lin2_b, sc.h1, emb, (int)N, (int)dim, (int)dim, sc, w.lin2) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    silu_bf16_gpu(emb, sc.h1, ndim);
    // 4. linear(silu(emb)) -> out (caller buffer)
    if (sc_linear(w.out_w, w.out_b, sc.h1, out, (int)N, (int)dim, (int)(coeff * dim), sc, w.lout) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    // 8d-10: optional adaLN modulation dump (bf16 out buffer) for activation-level parity.
    // One-shot per embedder family so we capture step 0 (production captures the first forward).
    // `out` is a DEVICE buffer (cuBLASLt output) -> stage to host before writing.
    if (const char* ad = std::getenv("LTX_ADALN_DUMP")) {
        std::string nm = w.lout ? w.lout->name : std::string("null");
        std::size_t dot = nm.find('.');
        std::string fam = (dot == std::string::npos) ? nm : nm.substr(0, dot);
        static std::set<std::string> s_ad_done;
        if (s_ad_done.insert(fam).second) {
            std::string path = std::string(ad) + "." + fam + ".adaln.u16";
            size_t ne = N * coeff * dim;
            std::vector<uint16_t> h(ne);
            if (cudaMemcpy(h.data(), out, ne * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
                FILE* fp = fopen(path.c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(uint16_t), ne, fp); fclose(fp);
                    fprintf(stderr, "LTX_ADALN_DUMP: wrote %s (%zu elems)\n", path.c_str(), ne); }
            } else {
                fprintf(stderr, "LTX_ADALN_DUMP: cudaMemcpy failed for %s\n", fam.c_str());
            }
        }
    }
    return ErrorCode::OK;
}

// ---- freq indices (numpy-f64 path; generate_freq_grid_np) ----
void freq_indices(size_t I, std::vector<float>& idx) {
    idx.assign(I, 0.0f);
    if (I == 0) return;
    if (I == 1) {  // numpy linspace(0,1,1) = [0.] -> pow(10000,0)=1 -> 1*pi/2
        idx[0] = (float)((1.0 * 3.14159265358979323846) / 2.0);
        return;
    }
    const double step = 1.0 / (double)(I - 1);
    for (size_t i = 0; i < I; ++i) {
        const double e = (i + 1 == I) ? 1.0 : (double)i * step;  // numpy forces the endpoint
        // numpy: pow_indices * math.pi / 2 — f64, left-to-right, then one f64->f32 cast
        idx[i] = (float)((std::pow(10000.0, e) * 3.14159265358979323846) / 2.0);
    }
}

// ---- host freqs builders ----
void pe_freqs_video_host(const SchedGeometry& g, std::vector<float>& freqs, size_t& F_real) {
    const size_t Tv = g.Tv();
    const size_t I = 4096 / (2 * 3);  // 682
    const size_t n_pos = 3;
    std::vector<float> idx;
    freq_indices(I, idx);
    F_real = I * n_pos;  // 2046
    freqs.assign(Tv * F_real, 0.0f);
    const float inv_fps = (float)(1.0 / (double)g.frame_rate);
    const float mp[3] = {20.0f, 2048.0f, 2048.0f};
    for (size_t fi = 0; fi < g.F; ++fi) {
        for (size_t hi = 0; hi < g.H; ++hi) {
            for (size_t wi = 0; wi < g.W; ++wi) {
                const size_t s = (fi * g.H + hi) * g.W + wi;
                // integer pixel coords (start/end), causal fix on the time channel, then f32 /fps
                float ps[3] = {(float)(fi * 8), (float)(hi * 32), (float)(wi * 32)};
                float pe[3] = {(float)((fi + 1) * 8), (float)((hi + 1) * 32), (float)((wi + 1) * 32)};
                ps[0] = fmaxf(ps[0] + 1.0f - 8.0f, 0.0f);
                pe[0] = fmaxf(pe[0] + 1.0f - 8.0f, 0.0f);
                // torch: fractional_coords[:, 0] * (1.0 / frame_rate) — MULTIPLY by the f32
                // reciprocal (division by 24 differs by 1 ulp on ~6% of elements).
                ps[0] *= inv_fps;
                pe[0] *= inv_fps;
                float frac[3];
                for (int c = 0; c < 3; ++c) {
                    const float mid = (ps[c] + pe[c]) / 2.0f;  // middle indices grid
                    frac[c] = mid / mp[c];
                }
                for (size_t i = 0; i < I; ++i) {
                    for (int c = 0; c < 3; ++c)
                        freqs[s * F_real + i * n_pos + c] = idx[i] * (frac[c] * 2.0f - 1.0f);
                }
            }
        }
    }
}

void pe_freqs_audio_host(const SchedGeometry& g, std::vector<float>& freqs, size_t& F_real) {
    const size_t I = 2048 / (2 * 1);  // 1024
    std::vector<float> idx;
    freq_indices(I, idx);
    F_real = I;  // n_pos = 1
    freqs.assign(g.Ta * I, 0.0f);
    for (size_t i = 0; i < g.Ta; ++i) {
        // start/end latent times in seconds (is_causal, hop 160, sr 16000, downsample 4)
        float m0 = (float)i * 4.0f;
        m0 = fmaxf((m0 + 1.0f) - 4.0f, 0.0f);
        const float t0 = (m0 * 160.0f) / 16000.0f;
        float m1 = (float)(i + 1) * 4.0f;
        m1 = fmaxf((m1 + 1.0f) - 4.0f, 0.0f);
        const float t1 = (m1 * 160.0f) / 16000.0f;
        const float mid = (t0 + t1) / 2.0f;
        const float a = (mid / 20.0f) * 2.0f - 1.0f;
        for (size_t k = 0; k < I; ++k) freqs[i * I + k] = idx[k] * a;
    }
}

void pe_freqs_cross_video_host(const SchedGeometry& g, std::vector<float>& freqs, size_t& F_real) {
    // video TIME channel only (post causal_fix x 1/fps), max_pos [20], dim 2048 -> I=1024, n_pos=1
    const size_t Tv = g.Tv();
    const size_t I = 1024;
    std::vector<float> idx;
    freq_indices(I, idx);
    F_real = I;
    freqs.assign(Tv * I, 0.0f);
    const float inv_fps = (float)(1.0 / (double)g.frame_rate);
    for (size_t fi = 0; fi < g.F; ++fi) {
        float ps = (float)(fi * 8);
        float pe = (float)((fi + 1) * 8);
        ps = fmaxf(ps + 1.0f - 8.0f, 0.0f) * inv_fps;
        pe = fmaxf(pe + 1.0f - 8.0f, 0.0f) * inv_fps;
        const float a = ((ps + pe) / 2.0f / 20.0f) * 2.0f - 1.0f;
        const size_t s0 = fi * g.ppf();
        for (size_t t = 0; t < g.ppf(); ++t) {
            const size_t s = s0 + t;
            for (size_t k = 0; k < I; ++k) freqs[s * I + k] = idx[k] * a;
        }
    }
}

// ---- device finalize ----
ErrorCode pe_finalize(const float* freqs, size_t N, size_t F_real, size_t pad, size_t H, uint16_t** out) {
    if ((F_real + pad) % H != 0) return ErrorCode::ERR_INVALID_SHAPE;
    const size_t p = (F_real + pad) / H;
    float* df = nullptr;
    uint16_t* d = nullptr;
    if (cudaMalloc(&df, N * F_real * 4) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (cudaMalloc(&d, N * H * p * 4 * 2) != cudaSuccess) {
        cudaFree(df);
        return ErrorCode::ERR_CUDA_OOM;
    }
    if (cudaMemcpy(df, freqs, N * F_real * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(df);
        cudaFree(d);
        return ErrorCode::ERR_CUDA_OOM;
    }
    pe_build_bf16_gpu(df, d, N, F_real, H, pad);
    cudaFree(df);
    *out = d;
    return ErrorCode::OK;
}

ErrorCode pe_build_video(const SchedGeometry& g, uint16_t** out) {
    std::vector<float> f;
    size_t F_real = 0;
    pe_freqs_video_host(g, f, F_real);
    return pe_finalize(f.data(), g.Tv(), F_real, 2, 32, out);
}

ErrorCode pe_build_audio(const SchedGeometry& g, uint16_t** out) {
    std::vector<float> f;
    size_t F_real = 0;
    pe_freqs_audio_host(g, f, F_real);
    return pe_finalize(f.data(), g.Ta, F_real, 0, 32, out);
}

ErrorCode pe_build_cross_video(const SchedGeometry& g, uint16_t** out) {
    std::vector<float> f;
    size_t F_real = 0;
    pe_freqs_cross_video_host(g, f, F_real);
    return pe_finalize(f.data(), g.Tv(), F_real, 0, 32, out);
}

} // namespace ltx_strata