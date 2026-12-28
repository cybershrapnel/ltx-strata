// ltx-strata :: audio_vae.cpp — Step 6: LTX-2.3 audio VAE decoder (CausalAudioAutoencoder).
// 2D causal UNet, position-last PL [T,F,C]. Latent [1,8,T,F] -> mel [1,2,4T-3,2F].
// CausalConv2d k3 HEIGHT causality: time-front ZERO pad 2, freq ZERO pad 1. PixelNorm eps=1e-6.
// Upsample = nearest x2 + conv k3 + drop first time frame. nin_shortcut k1 on up.1/up.0 block.0.
// See AUDIO_VAE_ARCHITECTURE.md. Mirrors vae.cpp buffer discipline: sc.act = current (frozen
// shortcut during res chains), sc.act2 = pn/silu scratch, sc.act3 = conv-output (Cbuf).
#include "audio_vae.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

namespace ltx_strata {

// ---- env-gated stage dumps (LTX_AVAE_STAGES=<dir>): writes <name>.u16 bf16 bits ----
static void adump(const char* name, const uint16_t* dev, size_t numel) {
    static std::string dir = []() {
        const char* e = std::getenv("LTX_AVAE_STAGES");
        return e ? std::string(e) : std::string();
    }();
    if (dir.empty()) return;
    std::vector<uint16_t> h(numel);
    if (cudaMemcpy(h.data(), dev, numel * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    std::string path = dir + "/" + name + ".u16";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fwrite(h.data(), 2, numel, f);
    std::fclose(f);
    std::printf("  [astage] %s (%zu elems)\n", name, numel);
}

// ---------------- weight loading ----------------------------------------------

static bool aref(const SafetensorsFile& st, const std::string& name, VaeRef& r) {
    const STTensorInfo* t = st.find_tensor(name.c_str());
    if (!t || t->dtype != STDType::BF16) return false;
    r.data = (const uint16_t*)st.tensor_data(*t);
    r.numel = t->byte_size / 2;
    return true;
}

ErrorCode AudioVaeW::load(const SafetensorsFile& st) {
    auto need = [&](bool ok, const std::string& name) -> ErrorCode {
        if (!ok) { std::fprintf(stderr, "audio_vae: missing/not-bf16 tensor %s\n", name.c_str());
                   return ErrorCode::ERR_INVALID_SHAPE; }
        return ErrorCode::OK;
    };
    auto conv = [&](AVaeConvW& c, const std::string& base) -> ErrorCode {
        if (need(aref(st, base + ".conv.weight", c.w), base + ".conv.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        if (need(aref(st, base + ".conv.bias", c.b), base + ".conv.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        return ErrorCode::OK;
    };
    // conv_in / conv_out: keys are "<base>.conv.weight" (module.conv = Conv2d)
    if (conv(conv_in,  "audio_vae.decoder.conv_in")  != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (conv(conv_out, "audio_vae.decoder.conv_out") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (conv(mid_b1_c1, "audio_vae.decoder.mid.block_1.conv1") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (conv(mid_b1_c2, "audio_vae.decoder.mid.block_1.conv2") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (conv(mid_b2_c1, "audio_vae.decoder.mid.block_2.conv1") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (conv(mid_b2_c2, "audio_vae.decoder.mid.block_2.conv2") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    // up.2 (L2): block.0/1/2 conv1/conv2 (512<->512), upsample.conv (key .conv.conv.weight)
    for (int i = 0; i < 3; ++i) {
        char b[96];
        std::snprintf(b, sizeof(b), "audio_vae.decoder.up.2.block.%d.conv1", i);
        if (conv(l2_r[i][0], b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(b, sizeof(b), "audio_vae.decoder.up.2.block.%d.conv2", i);
        if (conv(l2_r[i][1], b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    }
    if (conv(l2_up, "audio_vae.decoder.up.2.upsample.conv") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    // up.1 (L1): block.0 (512->256, nin), block.1/2 (256->256), upsample.conv
    for (int i = 0; i < 3; ++i) {
        char b[96];
        std::snprintf(b, sizeof(b), "audio_vae.decoder.up.1.block.%d.conv1", i);
        if (conv(l1_r[i][0], b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(b, sizeof(b), "audio_vae.decoder.up.1.block.%d.conv2", i);
        if (conv(l1_r[i][1], b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    }
    if (conv(l1_r0_nin, "audio_vae.decoder.up.1.block.0.nin_shortcut") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (conv(l1_up, "audio_vae.decoder.up.1.upsample.conv") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    // up.0 (L0): block.0 (256->128, nin), block.1/2 (128->128), no upsample
    for (int i = 0; i < 3; ++i) {
        char b[96];
        std::snprintf(b, sizeof(b), "audio_vae.decoder.up.0.block.%d.conv1", i);
        if (conv(l0_r[i][0], b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(b, sizeof(b), "audio_vae.decoder.up.0.block.%d.conv2", i);
        if (conv(l0_r[i][1], b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    }
    if (conv(l0_r0_nin, "audio_vae.decoder.up.0.block.0.nin_shortcut") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    // per-channel statistics (patch space, 128)
    if (need(aref(st, "audio_vae.per_channel_statistics.std-of-means", stats_std), "std-of-means") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(aref(st, "audio_vae.per_channel_statistics.mean-of-means", stats_mean), "mean-of-means") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    return ErrorCode::OK;
}

ErrorCode AudioVaeScratch::bind(uint16_t* a, size_t an, uint16_t* a2, size_t a2n,
                                uint16_t* a3, size_t a3n, uint16_t* c, size_t cn,
                                uint16_t* w, size_t wn, uint16_t* b, size_t bn) {
    if (!a || !a2 || !a3 || !c || !w || !b) return ErrorCode::ERR_ARENA_EXHAUSTED;
    act = a; act_numel = an; act2 = a2; act2_numel = a2n; act3 = a3; act3_numel = a3n;
    col = c; col_numel = cn; wtile = w; wtile_numel = wn; btile = b; btile_numel = bn;
    return ErrorCode::OK;
}

size_t audio_vae_max_act_numel(size_t T, size_t F) {
    size_t m = 0;
    auto cons = [&](size_t t, size_t f, size_t c) { m = std::max(m, t * f * c); };
    cons(T, F, 8);                 // latent PL
    cons(T, F, 512);               // conv_in / mid / L2
    cons(2 * T, 2 * F, 512);       // L2 upsample target (pre-drop)  <- often max
    cons(2 * T - 1, 2 * F, 512);   // L2 post-drop
    cons(2 * T - 1, 2 * F, 256);   // L1 res
    cons(4 * T - 2, 4 * F, 256);   // L1 upsample target (pre-drop)  <- max
    cons(4 * T - 3, 4 * F, 256);   // L1 post-drop / L0 res input
    cons(4 * T - 3, 4 * F, 128);   // L0 res
    cons(4 * T - 3, 4 * F, 2);     // conv_out / mel
    return m;
}

size_t audio_vae_max_col_numel(size_t Ta) {
    // Largest conv2d_causal im2col in decode: the L1-upsample conv runs at
    // [4Ta-2, 64] with Cin=256 -> M*K = (4Ta-2)*64*9*256. L2-upstage [2Ta,32]@512
    // and the L0 stages are all smaller. 74.0M at Ta=126 (D=5), 147.8M at Ta=251.
    return (4 * Ta - 2) * 64 * 9 * 256;
}

// ---------------- conv primitives ------------------------------------------------

// y[T,F,Cout] = conv2d_causal_k3(x[T,F,Cin]) + bias. im2col (time-front zero-pad 2,
// freq zero-pad 1) + gemm_bt. Single im2col (audio tensors small).
static ErrorCode conv2d_causal(const AVaeConvW& c, const uint16_t* x, uint16_t* y,
                               size_t T, size_t F, size_t Cin, size_t Cout,
                               AudioVaeScratch& sc) {
    if (!c.w.valid() || !c.b.valid()) { std::printf("    aconv2d %zu->%zu invalid weight/bias ref\n", Cin, Cout); return ErrorCode::ERR_INVALID_SHAPE; }
    if (c.w.numel > sc.wtile_numel || c.b.numel > sc.btile_numel) {
        std::printf("    aconv2d %zu->%zu wgt/bias ARENA (wgt %zu > wtile %zu, bias %zu > btile %zu)\n",
                    Cin, Cout, c.w.numel, sc.wtile_numel, c.b.numel, sc.btile_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    if (cudaMemcpy(sc.wtile, c.w.data, c.w.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(sc.btile, c.b.data, c.b.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    const size_t K = 9 * Cin, M = T * F;
    if (M * K > sc.col_numel) {
        std::printf("    aconv2d %zu->%zu col ARENA (T=%zu F=%zu M*K %zu > col %zu) - size acol_n via audio_vae_max_col_numel\n",
                    Cin, Cout, T, F, M * K, sc.col_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    im2col2d_causal_pl_gpu(x, sc.col, T, F, Cin);
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)sc.col, (const __nv_bfloat16*)sc.wtile,
                                  sc.btile, y, (int)M, (int)K, (int)Cout) != KernelStatus::OK)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

// y[N,Cout] = conv1x1(x[N,Cin]) + bias  (nin_shortcut). gemm_bt, no im2col.
static ErrorCode conv_k1(const AVaeConvW& c, const uint16_t* x, uint16_t* y,
                         size_t N, size_t Cin, size_t Cout, AudioVaeScratch& sc) {
    if (!c.w.valid() || !c.b.valid()) { std::printf("    aconv1x1 %zu->%zu invalid weight/bias ref\n", Cin, Cout); return ErrorCode::ERR_INVALID_SHAPE; }
    if (c.w.numel > sc.wtile_numel || c.b.numel > sc.btile_numel) {
        std::printf("    aconv1x1 %zu->%zu wgt/bias ARENA (wgt %zu > wtile %zu)\n", Cin, Cout, c.w.numel, sc.wtile_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    if (cudaMemcpy(sc.wtile, c.w.data, c.w.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(sc.btile, c.b.data, c.b.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)x, (const __nv_bfloat16*)sc.wtile,
                                  sc.btile, y, (int)N, (int)Cin, (int)Cout) != KernelStatus::OK)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

// ResnetBlock2D (pixel_norm eps 1e-6). X and result both live in sc.act (current buffer).
// result = shortcut(X) + conv2(silu(pn(conv1(silu(pn(X)))))).  nin==nullptr -> identity.
// Internal: B=sc.act2 (pn/silu scratch, freed before shortcut), Cbuf=sc.act3 (conv output).
//   identity: residual_add(act, Cbuf) in place.  nin: conv_k1(act->B), B+=Cbuf, copy B->act.
static ErrorCode res_block(const AVaeConvW& c1, const AVaeConvW& c2, const AVaeConvW* nin,
                           size_t T, size_t F, size_t Cin, size_t Cout, AudioVaeScratch& sc) {
    const size_t N = T * F;
    uint16_t* A = sc.act;             // X (frozen) / result
    uint16_t* B = sc.act2;
    uint16_t* Cbuf = sc.act3;
    pixel_norm_pl_gpu(A, B, N, Cin, 1e-6f);
    silu_bf16_gpu(B, B, N * Cin);
    if (conv2d_causal(c1, B, Cbuf, T, F, Cin, Cout, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    pixel_norm_pl_gpu(Cbuf, B, N, Cout, 1e-6f);
    silu_bf16_gpu(B, B, N * Cout);
    if (conv2d_causal(c2, B, Cbuf, T, F, Cout, Cout, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (nin) {
        if (conv_k1(*nin, A, B, N, Cin, Cout, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;  // B = nin(X)
        residual_add_bf16_gpu(B, Cbuf, N * Cout);                          // B = nin(X) + conv2
        if (cudaMemcpyAsync(A, B, N * Cout * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    } else {
        residual_add_bf16_gpu(A, Cbuf, N * Cout);                          // A = X + conv2 (in place)
    }
    return ErrorCode::OK;
}

// Upsample: nearest x2 (T,F) -> conv k3 causal (in-place) -> drop first time frame.
// X and result both in sc.act. T/F updated in place. C channels in/out.
static ErrorCode upsample_block(const AVaeConvW& up, size_t& T, size_t& F, size_t C, AudioVaeScratch& sc) {
    const size_t T2 = 2 * T, F2 = 2 * F;
    if (T2 * F2 * C > sc.act2_numel) {
        std::printf("    aupsample act2 ARENA (T=%zu F=%zu C=%zu need %zu > %zu)\n", T, F, C, T2 * F2 * C, sc.act2_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    nearest_upsample2d_pl_gpu(sc.act, sc.act2, T, F, C);                   // [2T,2F,C]
    if (conv2d_causal(up, sc.act2, sc.act2, T2, F2, C, C, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    // drop first time frame: sc.act = act2[F2*C ..], length (2T-1)*F2*C
    const size_t cnt = (T2 - 1) * F2 * C;
    if (cnt > sc.act_numel) { std::printf("    aupsample act ARENA (cnt %zu > %zu)\n", cnt, sc.act_numel); return ErrorCode::ERR_ARENA_EXHAUSTED; }
    if (cudaMemcpyAsync(sc.act, sc.act2 + F2 * C, cnt * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    T = T2 - 1; F = F2;
    return ErrorCode::OK;
}

// ---------------- decode ---------------------------------------------------------

ErrorCode audio_vae_decode(const AudioVaeW& w, AudioVaeScratch& sc,
                           const uint16_t* latent_ct, size_t T, size_t F,
                           uint16_t* mel_ct) {
    size_t Tout, Fout;
    audio_vae_mel_shape(T, F, Tout, Fout);
    const size_t maxact = audio_vae_max_act_numel(T, F);
    if (sc.act_numel < maxact || sc.act2_numel < maxact || sc.act3_numel < maxact) {
        std::printf("AUD: act arena FAIL (T=%zu F=%zu need %zu, have %zu/%zu/%zu)\n",
                    T, F, maxact, sc.act_numel, sc.act2_numel, sc.act3_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }

    // 1) denormalize (patch space) + transpose latent CT [8,T,F] -> PL [T,F,8] (device kernel).
    //    patch_idx = c*F + f ;  denorm = bf16(bf16(x*std[pidx]) + mean[pidx])  (video-faithful).
    {
        const size_t lat_n = 8 * T * F;
        if (lat_n > sc.act2_numel) { std::printf("AUD: denorm lat ARENA (lat_n %zu > act2 %zu)\n", lat_n, sc.act2_numel); return ErrorCode::ERR_ARENA_EXHAUSTED; }
        if (sc.btile_numel < 256) { std::printf("AUD: denorm btile too small (%zu < 256)\n", sc.btile_numel); return ErrorCode::ERR_ARENA_EXHAUSTED; }
        uint16_t* dstd = sc.btile;             // reuse bias tile (>=128 elems each)
        uint16_t* dmean = sc.btile + 128;
        if (cudaMemcpy(dstd, w.stats_std.data, 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
        if (cudaMemcpy(dmean, w.stats_mean.data, 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
        denorm_patch_pl_gpu(latent_ct, sc.act2, T, F, dstd, dmean);
    }

    // 2) conv_in: act2 (8ch) -> act (512ch)
    if (conv2d_causal(w.conv_in, sc.act2, sc.act, T, F, 8, 512, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a0_convin", sc.act, T * F * 512);

    // 3) mid: block_1, block_2 (identity res @512)
    if (res_block(w.mid_b1_c1, w.mid_b1_c2, nullptr, T, F, 512, 512, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (res_block(w.mid_b2_c1, w.mid_b2_c2, nullptr, T, F, 512, 512, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a1_mid", sc.act, T * F * 512);

    // 4) L2 (up.2): 3 identity res @512, then upsample (512->512) -> [2T-1, 2F]
    for (int i = 0; i < 3; ++i)
        if (res_block(w.l2_r[i][0], w.l2_r[i][1], nullptr, T, F, 512, 512, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a2_l2", sc.act, T * F * 512);
    if (upsample_block(w.l2_up, T, F, 512, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a3_l2up", sc.act, T * F * 512);

    // 5) L1 (up.1): res0 512->256 (nin), res1/2 256->256, upsample (256->256) -> [2T-1, 2F]
    if (res_block(w.l1_r[0][0], w.l1_r[0][1], &w.l1_r0_nin, T, F, 512, 256, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (res_block(w.l1_r[1][0], w.l1_r[1][1], nullptr, T, F, 256, 256, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (res_block(w.l1_r[2][0], w.l1_r[2][1], nullptr, T, F, 256, 256, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a4_l1", sc.act, T * F * 256);
    if (upsample_block(w.l1_up, T, F, 256, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a5_l1up", sc.act, T * F * 256);

    // 6) L0 (up.0): res0 256->128 (nin), res1/2 128->128
    if (res_block(w.l0_r[0][0], w.l0_r[0][1], &w.l0_r0_nin, T, F, 256, 128, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (res_block(w.l0_r[1][0], w.l0_r[1][1], nullptr, T, F, 128, 128, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (res_block(w.l0_r[2][0], w.l0_r[2][1], nullptr, T, F, 128, 128, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a6_l0", sc.act, T * F * 128);

    // 7) norm_out (pixel_norm) -> silu -> conv_out (128->2)
    const size_t N = T * F;
    pixel_norm_pl_gpu(sc.act, sc.act, N, 128, 1e-6f);
    silu_bf16_gpu(sc.act, sc.act, N * 128);
    if (conv2d_causal(w.conv_out, sc.act, sc.act2, T, F, 128, 2, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    adump("a7_convout", sc.act2, N * 2);

    // 8) mel PL [Tout,Fout,2] -> CT [2,Tout,Fout]  (treat W=1)
    transpose_pl_ct_gpu(sc.act2, mel_ct, 2, Tout, Fout, 1);
    return ErrorCode::OK;
}

} // namespace ltx_strata