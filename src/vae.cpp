// ltx-strata :: vae.cpp — Step 6: LTX-2.3 Video VAE decoder.
// Production-faithful single-chunk decode (CausalVideoAutoencoder, config:
// pixel_norm, no timestep conditioning, causal=False, patch_size 4).
// See VAE_ARCHITECTURE.md for the full map. All activations position-last PL [T,H,W,C].
#include "vae.hpp"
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

// ---- env-gated stage dumps (LTX_VAE_STAGES=<dir>): writes <name>.u16 bf16 bits ----
static void vdump(const char* name, const uint16_t* dev, size_t numel) {
    static std::string dir = []() {
        const char* e = std::getenv("LTX_VAE_STAGES");
        return e ? std::string(e) : std::string();
    }();
    if (dir.empty()) return;
    std::vector<uint16_t> h(numel);
    if (cudaMemcpy(h.data(), dev, numel * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "vae: vdump %s D2H FAIL\n", name);
        return;
    }
    std::string path = dir + "/" + name + ".u16";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "vae: vdump %s open FAIL\n", name); return; }
    std::fwrite(h.data(), 2, numel, f);
    std::fclose(f);
    std::printf("  [stage] %s (%zu elems)\n", name, numel);
}

// ---------------- weight loading ----------------------------------------------

static bool st_ref(const SafetensorsFile& st, const char* name, VaeRef& r) {
    const STTensorInfo* t = st.find_tensor(name);
    if (!t || t->dtype != STDType::BF16) return false;
    r.data = (const uint16_t*)st.tensor_data(*t);
    r.numel = t->byte_size / 2;
    return true;
}

ErrorCode VaeW::load(const SafetensorsFile& st) {
    auto need = [&](bool ok, const char* name) -> ErrorCode {
        if (!ok) {
            std::fprintf(stderr, "vae: missing/not-bf16 tensor %s\n", name);
            return ErrorCode::ERR_INVALID_SHAPE;
        }
        return ErrorCode::OK;
    };
    if ((need(st_ref(st, "decoder.conv_in.conv.weight", conv_in_w), "decoder.conv_in.conv.weight")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "decoder.conv_in.conv.bias", conv_in_b), "decoder.conv_in.conv.bias")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "decoder.conv_out.conv.weight", conv_out_w), "decoder.conv_out.conv.weight")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "decoder.conv_out.conv.bias", conv_out_b), "decoder.conv_out.conv.bias")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "per_channel_statistics.std-of-means", std_means), "per_channel_statistics.std-of-means")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "per_channel_statistics.mean-of-means", mean_means), "per_channel_statistics.mean-of-means")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;

    // res blocks in forward order: ub0(2) ub2(2) ub4(4) ub6(6) ub8(4) = 18
    static const int kUbRes[] = {0, 2, 4, 6, 8};
    static const int kResN[] = {2, 2, 4, 6, 4};
    int idx = 0;
    char buf[160];
    for (int s = 0; s < 5; ++s) {
        for (int j = 0; j < kResN[s]; ++j, ++idx) {
            std::snprintf(buf, sizeof(buf), "decoder.up_blocks.%d.res_blocks.%d.conv1.conv.weight", kUbRes[s], j);
            if (need(st_ref(st, buf, res_c1w[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(buf, sizeof(buf), "decoder.up_blocks.%d.res_blocks.%d.conv1.conv.bias", kUbRes[s], j);
            if (need(st_ref(st, buf, res_c1b[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(buf, sizeof(buf), "decoder.up_blocks.%d.res_blocks.%d.conv2.conv.weight", kUbRes[s], j);
            if (need(st_ref(st, buf, res_c2w[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(buf, sizeof(buf), "decoder.up_blocks.%d.res_blocks.%d.conv2.conv.bias", kUbRes[s], j);
            if (need(st_ref(st, buf, res_c2b[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        }
    }
    // D2S convs: ub1 (1024->4096), ub3 (512->4096), ub5 (512->512), ub7 (256->512)
    static const int kUbD2S[] = {1, 3, 5, 7};
    for (int s = 0; s < kD2S; ++s) {
        std::snprintf(buf, sizeof(buf), "decoder.up_blocks.%d.conv.conv.weight", kUbD2S[s]);
        if (need(st_ref(st, buf, d2s_w[s]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "decoder.up_blocks.%d.conv.conv.bias", kUbD2S[s]);
        if (need(st_ref(st, buf, d2s_b[s]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    }
    return ErrorCode::OK;
}

// ---------------- scratch ------------------------------------------------------

ErrorCode VaeScratch::bind(uint16_t* a, size_t an, uint16_t* a2, size_t a2n,
                           uint16_t* a3, size_t a3n, uint16_t* c, size_t cn,
                           uint16_t* w, size_t wn, uint16_t* b, size_t bn) {
    if (!a || !a2 || !a3 || !c || !w || !b) return ErrorCode::ERR_ARENA_EXHAUSTED;
    act = a; act_numel = an;
    act2 = a2; act2_numel = a2n;
    act3 = a3; act3_numel = a3n;
    col = c; col_numel = cn;
    wtile = w; wtile_numel = wn;
    btile = b; btile_numel = bn;
    return ErrorCode::OK;
}

void vae_decode_output_shape(size_t T, size_t H, size_t W,
                             size_t* Tout, size_t* Hout, size_t* Wout) {
    *Tout = 8 * T - 7;
    *Hout = 32 * H;
    *Wout = 32 * W;
}

size_t vae_max_act_numel(size_t T, size_t H, size_t W) {
    size_t m = 0;
    auto consider = [&](size_t t, size_t h, size_t w, size_t c) {
        m = std::max(m, t * h * w * c);
    };
    const size_t t1 = 2 * T - 1, h1 = 2 * H, w1 = 2 * W;         // ub1 out
    const size_t t3 = 2 * t1 - 1, h3 = 2 * h1, w3 = 2 * w1;      // ub3 out
    const size_t t5 = 2 * t3 - 1;                                 // ub5 out (H/W same)
    const size_t h7 = 2 * h3, w7 = 2 * w3;                        // ub7 out
    consider(T, H, W, 1024);        // conv_in out
    consider(t1, h1, w1, 512);      // ub1/ub2
    consider(t3, h3, w3, 512);      // ub3/ub4
    consider(t5, h3, w3, 256);      // ub5/ub6
    consider(t5, h7, w7, 128);      // ub7/ub8  <- max
    consider(t5, h7, w7, 48);       // conv_out
    return m;
}

// ---------------- conv primitive ------------------------------------------------

// y[T,H,W,Cout] = conv3d_k3(x[T,H,W,Cin]) + bias, single-chunk causal=False
// (temporal replicate-edge pad, spatial zero pad). Frame-batched im2col + GEMM.
static ErrorCode conv3d_same(const VaeRef& wgt, const VaeRef& bias,
                             const uint16_t* x, uint16_t* y,
                             size_t T, size_t H, size_t W, size_t Cin, size_t Cout,
                             VaeScratch& sc) {
    if (!wgt.valid() || !bias.valid()) return ErrorCode::ERR_INVALID_SHAPE;
    if (wgt.numel > sc.wtile_numel || bias.numel > sc.btile_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (cudaMemcpy(sc.wtile, wgt.data, wgt.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(sc.btile, bias.data, bias.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    const size_t K = 27 * Cin, M1 = H * W;
    if (M1 * K > sc.col_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
    size_t batch = sc.col_numel / (M1 * K);
    if (batch == 0) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (batch > T) batch = T;
    for (size_t t0 = 0; t0 < T; t0 += batch) {
        const size_t cnt = std::min(batch, T - t0);
        im2col_conv3d_k3_pl_gpu(x, sc.col, T, H, W, Cin, t0, cnt);
        uint16_t* yout = y + t0 * M1 * Cout;
        if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)sc.col, (const __nv_bfloat16*)sc.wtile,
                                      sc.btile, yout, (int)(cnt * M1), (int)K, (int)Cout)
            != KernelStatus::OK)
            return ErrorCode::ERR_CUDA_OOM;
    }
    return ErrorCode::OK;
}

// ResnetBlock3D (pixel_norm, identity shortcut): A += conv2(silu(pn(conv1(silu(pn(A))))))
// A holds the shortcut x (FROZEN until the residual add); B/Cbuf are scratch.
static ErrorCode res_block(const VaeRef& c1w, const VaeRef& c1b, const VaeRef& c2w, const VaeRef& c2b,
                           uint16_t* A, uint16_t* B, uint16_t* Cbuf,
                           size_t T, size_t H, size_t W, size_t Cc, VaeScratch& sc) {
    const size_t N = T * H * W;
    pixel_norm_pl_gpu(A, B, N, Cc, 1e-8f);     // B = pn(x)          [A = x intact]
    silu_bf16_gpu(B, B, N * Cc);               // B = silu(pn(x))
    if (conv3d_same(c1w, c1b, B, Cbuf, T, H, W, Cc, Cc, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    pixel_norm_pl_gpu(Cbuf, B, N, Cc, 1e-8f);  // B = pn(conv1)
    silu_bf16_gpu(B, B, N * Cc);               // B = silu(pn(conv1))
    if (conv3d_same(c2w, c2b, B, Cbuf, T, H, W, Cc, Cc, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    residual_add_bf16_gpu(A, Cbuf, N * Cc);    // A = x + conv2(...)  (identity shortcut)
    return ErrorCode::OK;
}

// DepthToSpaceUpsample: conv(in->Cout) then shuffle (channel->space) with first-frame drop.
static ErrorCode d2s_block(int di, const VaeW& w, uint16_t* A, uint16_t* B,
                           size_t& T, size_t& H, size_t& W, size_t Cin,
                           size_t p1, size_t p2, size_t p3, size_t red, VaeScratch& sc) {
    const size_t Cout = p1 * p2 * p3 * Cin / red;
    if (conv3d_same(w.d2s_w[di], w.d2s_b[di], A, B, T, H, W, Cin, Cout, sc) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    const size_t To = T * p1 - (p1 == 2 ? 1 : 0);
    const size_t Ho = H * p2, Wo = W * p3;
    d2s_shuffle_pl_gpu(B, A, T, H, W, Cout, p1, p2, p3, p1 == 2);
    T = To; H = Ho; W = Wo;
    return ErrorCode::OK;
}

// ---------------- decode ---------------------------------------------------------

ErrorCode vae_video_decode(const VaeW& w, VaeScratch& sc,
                           const uint16_t* latent_ct, size_t T, size_t H, size_t W,
                           uint16_t* out_ct) {
    size_t Tout, Hout, Wout;
    vae_decode_output_shape(T, H, W, &Tout, &Hout, &Wout);

    const size_t maxact = vae_max_act_numel(T, H, W);
    if (sc.act_numel < maxact || sc.act2_numel < maxact || sc.act3_numel < maxact)
        return ErrorCode::ERR_ARENA_EXHAUSTED;

    // 1) latent CT [1,128,T,H,W] -> PL into act2, then un_normalize (per-channel stats)
    const size_t lat_n = 128 * T * H * W;
    if (lat_n > sc.act2_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
    transpose_ct_pl_gpu(latent_ct, sc.act2, 128, T, H, W);
    {
        // stage stats to device (bf16, direct)
        uint16_t* dstd = sc.btile;             // reuse bias tile (>=128 elems)
        uint16_t* dmean = sc.btile + 128;
        if (sc.btile_numel < 256) return ErrorCode::ERR_ARENA_EXHAUSTED;
        if (cudaMemcpy(dstd, w.std_means.data, 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return ErrorCode::ERR_CUDA_OOM;
        if (cudaMemcpy(dmean, w.mean_means.data, 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return ErrorCode::ERR_CUDA_OOM;
        unnormalize_pl_gpu(sc.act2, sc.act2, lat_n, 128, dstd, dmean);
    }

    // 2) conv_in: act2 (128ch) -> act (1024ch)
    if (conv3d_same(w.conv_in_w, w.conv_in_b, sc.act2, sc.act, T, H, W, 128, 1024, sc) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    vdump("s0_convin", sc.act, T * H * W * 1024);

    // 3) up_blocks (forward order = reversed decoder_blocks):
    //    ub0 res(2)@1024 | ub1 D2S(2,2,2,r2) | ub2 res(2)@512 | ub3 D2S(2,2,2,r1)
    //    ub4 res(4)@512 | ub5 D2S(2,1,1,r2) | ub6 res(6)@256 | ub7 D2S(1,2,2,r2) | ub8 res(4)@128
    int ri = 0;
    auto res_stage = [&](size_t Cc, int n) -> ErrorCode {
        for (int j = 0; j < n; ++j, ++ri) {
            if (res_block(w.res_c1w[ri], w.res_c1b[ri], w.res_c2w[ri], w.res_c2b[ri],
                          sc.act, sc.act2, sc.act3, T, H, W, Cc, sc) != ErrorCode::OK)
                return ErrorCode::ERR_CUDA_OOM;
        }
        return ErrorCode::OK;
    };
    if (res_stage(1024, 2) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s1_ub0", sc.act, T * H * W * 1024);
    if (d2s_block(0, w, sc.act, sc.act2, T, H, W, 1024, 2, 2, 2, 2, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s2_ub1", sc.act, T * H * W * 512);
    if (res_stage(512, 2) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s3_ub2", sc.act, T * H * W * 512);
    if (d2s_block(1, w, sc.act, sc.act2, T, H, W, 512, 2, 2, 2, 1, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s4_ub3", sc.act, T * H * W * 512);
    if (res_stage(512, 4) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s5_ub4", sc.act, T * H * W * 512);
    if (d2s_block(2, w, sc.act, sc.act2, T, H, W, 512, 2, 1, 1, 2, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s6_ub5", sc.act, T * H * W * 256);
    if (res_stage(256, 6) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s7_ub6", sc.act, T * H * W * 256);
    if (d2s_block(3, w, sc.act, sc.act2, T, H, W, 256, 1, 2, 2, 2, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s8_ub7", sc.act, T * H * W * 128);
    if (res_stage(128, 4) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    vdump("s9_ub8", sc.act, T * H * W * 128);

    // 4) PixelNorm -> SiLU -> conv_out (128->48) -> unpatchify (p=(1,4,4), 48->3)
    const size_t N = T * H * W;
    pixel_norm_pl_gpu(sc.act, sc.act, N, 128, 1e-8f);
    silu_bf16_gpu(sc.act, sc.act, N * 128);
    if (conv3d_same(w.conv_out_w, w.conv_out_b, sc.act, sc.act2, T, H, W, 128, 48, sc) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    // unpatchify: production rearrange "(c p r q) f h w -> c (f p) (h q) (w r)" — transposed
    // vs the generic d2s shuffle (h gets o%4, w gets (o/4)%4). 48ch -> 3ch, Hx4, Wx4.
    unpatchify4_pl_gpu(sc.act2, sc.act, T, H, W);
    vdump("s10_unpatch", sc.act, Tout * Hout * Wout * 3);

    // 5) final PL [Tout,Hout,Wout,3] -> CT out [1,3,Tout,Hout,Wout]
    transpose_pl_ct_gpu(sc.act, out_ct, 3, Tout, Hout, Wout);
    return ErrorCode::OK;
}

} // namespace ltx_strata