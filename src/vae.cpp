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

    // ---- encoder (I2V encode path; block config verified against safetensors
    //      __metadata__ and tensor names/shapes 2026-12-28) ----
    if ((need(st_ref(st, "encoder.conv_in.conv.weight", enc_conv_in_w), "encoder.conv_in.conv.weight")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "encoder.conv_in.conv.bias", enc_conv_in_b), "encoder.conv_in.conv.bias")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "encoder.conv_out.conv.weight", enc_conv_out_w), "encoder.conv_out.conv.weight")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if ((need(st_ref(st, "encoder.conv_out.conv.bias", enc_conv_out_b), "encoder.conv_out.conv.bias")) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    // res blocks in forward order: db0:4@128 db2:6@256 db4:4@512 db6:2@1024 db8:2@1024 = 18
    static const int kEncUbRes[] = {0, 2, 4, 6, 8};
    static const int kEncResN[] = {4, 6, 4, 2, 2};
    idx = 0;
    for (int s = 0; s < 5; ++s) {
        for (int j = 0; j < kEncResN[s]; ++j, ++idx) {
            std::snprintf(buf, sizeof(buf), "encoder.down_blocks.%d.res_blocks.%d.conv1.conv.weight", kEncUbRes[s], j);
            if (need(st_ref(st, buf, enc_res_c1w[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(buf, sizeof(buf), "encoder.down_blocks.%d.res_blocks.%d.conv1.conv.bias", kEncUbRes[s], j);
            if (need(st_ref(st, buf, enc_res_c1b[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(buf, sizeof(buf), "encoder.down_blocks.%d.res_blocks.%d.conv2.conv.weight", kEncUbRes[s], j);
            if (need(st_ref(st, buf, enc_res_c2w[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(buf, sizeof(buf), "encoder.down_blocks.%d.res_blocks.%d.conv2.conv.bias", kEncUbRes[s], j);
            if (need(st_ref(st, buf, enc_res_c2b[idx]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        }
    }
    // S2D convs: db1 sp(1,2,2)  db3 time(2,1,1)  db5 all(2,2,2)m2  db7 all(2,2,2)m1
    static const int kEncS2DIdx[] = {1, 3, 5, 7};
    for (int s = 0; s < kEncS2D; ++s) {
        std::snprintf(buf, sizeof(buf), "encoder.down_blocks.%d.conv.conv.weight", kEncS2DIdx[s]);
        if (need(st_ref(st, buf, enc_s2d_w[s]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "encoder.down_blocks.%d.conv.conv.bias", kEncS2DIdx[s]);
        if (need(st_ref(st, buf, enc_s2d_b[s]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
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

// y[T,H,W,Cout] = conv3d_k3(x[T,H,W,Cin]) + bias, single-chunk.
// causal=false: temporal replicate-edge pad (decoder parity). causal=true: CausalConv3d
// parity — taps (t-2,t-1,t), past replicates the FIRST frame, no future pad (encoder).
// Spatial zero pad. Frame-batched im2col + GEMM.
static ErrorCode conv3d_same(const VaeRef& wgt, const VaeRef& bias,
                             const uint16_t* x, uint16_t* y,
                             size_t T, size_t H, size_t W, size_t Cin, size_t Cout,
                             VaeScratch& sc, bool causal = false) {
    if (!wgt.valid() || !bias.valid()) {
        std::fprintf(stderr, "vae: conv3d_same invalid wgt/bias (Cin=%zu Cout=%zu)\n", Cin, Cout);
        return ErrorCode::ERR_INVALID_SHAPE;
    }
    if (wgt.numel > sc.wtile_numel || bias.numel > sc.btile_numel) {
        std::fprintf(stderr, "vae: conv3d_same arena (wgt %zu>%zu, bias %zu>%zu)\n",
                     wgt.numel, sc.wtile_numel, bias.numel, sc.btile_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    if (cudaMemcpy(sc.wtile, wgt.data, wgt.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "vae: conv3d_same wtile H2D FAIL (%zu elems)\n", wgt.numel);
        return ErrorCode::ERR_CUDA_OOM;
    }
    if (cudaMemcpy(sc.btile, bias.data, bias.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "vae: conv3d_same btile H2D FAIL (%zu elems)\n", bias.numel);
        return ErrorCode::ERR_CUDA_OOM;
    }
    const size_t K = 27 * Cin, M1 = H * W;
    if (M1 * K > sc.col_numel) {
        std::fprintf(stderr, "vae: conv3d_same col (M1*K=%zu > %zu) Cin=%zu Cout=%zu T=%zu H=%zu W=%zu\n",
                     M1 * K, sc.col_numel, Cin, Cout, T, H, W);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    size_t batch = sc.col_numel / (M1 * K);
    if (batch == 0) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (batch > T) batch = T;
    for (size_t t0 = 0; t0 < T; t0 += batch) {
        const size_t cnt = std::min(batch, T - t0);
        if (causal) im2col_conv3d_k3_causal_pl_gpu(x, sc.col, T, H, W, Cin, t0, cnt);
        else        im2col_conv3d_k3_pl_gpu(x, sc.col, T, H, W, Cin, t0, cnt);
        uint16_t* yout = y + t0 * M1 * Cout;
        const KernelStatus gs = gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)sc.col, (const __nv_bfloat16*)sc.wtile,
                                      sc.btile, yout, (int)(cnt * M1), (int)K, (int)Cout);
        if (gs != KernelStatus::OK) {
            std::fprintf(stderr, "vae: conv3d_same gemm FAIL status=%d (M=%d K=%d N=%d causal=%d)\n",
                         (int)gs, (int)(cnt * M1), (int)K, (int)Cout, (int)causal);
            return ErrorCode::ERR_CUDA_OOM;
        }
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

// ---------------- encode (I2V image -> latent, T=1) ---------------------------

size_t vae_encode_max_act_numel(size_t H, size_t W) {
    const size_t Hp = H / 4, Wp = W / 4;
    size_t m = 0;
    auto consider = [&](size_t t, size_t h, size_t w, size_t c) {
        m = std::max(m, t * h * w * c);
    };
    consider(1, Hp, Wp, 48);              // patchify out
    consider(1, Hp, Wp, 128);             // conv_in out / res db0
    consider(1, Hp / 2, Wp / 2, 256);     // s2d-sp out / res db2
    consider(2, Hp / 2, Wp / 2, 256);     // s2d-time dup + conv_y
    consider(1, Hp / 2, Wp / 2, 512);     // s2d-time out / res db4
    consider(2, Hp / 2, Wp / 2, 512);     // s2d-all-m2 dup   <- max
    consider(2, Hp / 2, Wp / 2, 128);     // s2d-all-m2 conv_y
    consider(1, Hp / 4, Wp / 4, 1024);    // s2d-all-m2 out / res db6
    consider(2, Hp / 4, Wp / 4, 1024);    // s2d-all-m1 dup
    consider(2, Hp / 4, Wp / 4, 128);     // s2d-all-m1 conv_y
    consider(1, Hp / 8, Wp / 8, 129);     // conv_out
    return m;
}

size_t vae_encode_max_col_numel(size_t H, size_t W) {
    const size_t Hp = H / 4, Wp = W / 4;
    size_t m = 0;
    auto consider = [&](size_t hw, size_t cin) {
        m = std::max(m, hw * 27 * cin);
    };
    consider(Hp * Wp, 48);                // conv_in
    consider(Hp * Wp, 128);               // res db0 + s2d-sp conv
    consider((Hp / 2) * (Wp / 2), 256);   // res db2 + s2d-time conv (per frame)
    consider((Hp / 2) * (Wp / 2), 512);   // res db4 + s2d-all-m2 conv   <- max
    consider((Hp / 4) * (Wp / 4), 1024);  // res db6/db8 + s2d-all-m1 conv
    consider((Hp / 8) * (Wp / 8), 1024);  // conv_out
    return m;
}

// SpaceToDepthDownsample stage. S = state (in/out, by-ref: rotates when the fold is
// out-of-place), B/Cb = scratch. p1==2 duplicates the first frame into B (production
// parity), conv runs causal into Cb, then fold+skip-add writes the new state.
static ErrorCode s2d_stage(const VaeRef& cw, const VaeRef& cb,
                           uint16_t*& S, uint16_t*& B, uint16_t*& Cb,
                           size_t& T, size_t& H, size_t& W, size_t Cin, size_t Cconv,
                           int p1, int p2, int p3, size_t G, VaeScratch& sc) {
    const size_t fn = H * W * Cin;
    const uint16_t* xsrc = S;
    size_t Tp = T;
    uint16_t* out = S;
    if (p1 == 2) {
        // production duplicates frame 0 for the temporal fold (B becomes the conv input)
        if (2 * fn > sc.act2_numel) {
            std::fprintf(stderr, "vae: s2d dup arena (2*fn=%zu > %zu) p=(%d,%d,%d)\n",
                         2 * fn, sc.act2_numel, p1, p2, p3);
            return ErrorCode::ERR_ARENA_EXHAUSTED;
        }
        cudaMemcpy(B, S, fn * 2, cudaMemcpyDeviceToDevice);
        cudaMemcpy(B + fn, S, fn * 2, cudaMemcpyDeviceToDevice);
        xsrc = B; Tp = 2;
    } else {
        out = B;    // S is read by the skip branch -> out-of-place, rotate after
    }
    if (conv3d_same(cw, cb, xsrc, Cb, Tp, H, W, Cin, Cconv, sc, true) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    s2d_down_pl_gpu(xsrc, Cb, out, Tp, H, W, Cin, Cconv, p1, p2, p3, G);
    if (out != S) { uint16_t* oldS = S; S = out; B = oldS; }   // Cb stays free scratch
    T = Tp / (size_t)p1; H /= (size_t)p2; W /= (size_t)p3;     // Tp: post-dup temporal len
    return ErrorCode::OK;
}

ErrorCode vae_video_encode(const VaeW& w, VaeScratch& sc,
                           const uint16_t* pixels_pl, size_t H, size_t W,
                           uint16_t* latent_ct) {
    if (H % 32 || W % 32) return ErrorCode::ERR_INVALID_SHAPE;
    const size_t maxact = vae_encode_max_act_numel(H, W);
    if (sc.act_numel < maxact || sc.act2_numel < maxact || sc.act3_numel < maxact) {
        std::fprintf(stderr, "vae: encode arena (act %zu/%zu/%zu < %zu)\n",
                     sc.act_numel, sc.act2_numel, sc.act3_numel, maxact);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }

    uint16_t* S = sc.act; uint16_t* B = sc.act2; uint16_t* Cb = sc.act3;
    size_t T = 1, h = H / 4, wc = W / 4;    // geometry after patchify

    // 1) patchify 4x4: pixels (H,W,3) -> S (Hp,Wp,48)
    patchify4_pl_gpu(pixels_pl, S, H, W);
    // 2) conv_in causal 48->128: S -> B, rotate
    if (conv3d_same(w.enc_conv_in_w, w.enc_conv_in_b, S, B, 1, h, wc, 48, 128, sc, true)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    { uint16_t* t = S; S = B; B = t; }
    vdump("e0_convin", S, h * wc * 128);

    int ri = 0;
    auto res_stage = [&](size_t Cc, int n) -> ErrorCode {
        for (int j = 0; j < n; ++j, ++ri) {
            if (res_block(w.enc_res_c1w[ri], w.enc_res_c1b[ri], w.enc_res_c2w[ri], w.enc_res_c2b[ri],
                          S, B, Cb, T, h, wc, Cc, sc) != ErrorCode::OK)
                return ErrorCode::ERR_CUDA_OOM;
        }
        return ErrorCode::OK;
    };
    // 3) res db0 x4 @128
    if (res_stage(128, 4) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    // 4) s2d db1 sp(1,2,2) G=2: 128 -> 256, H/W /2
    if (s2d_stage(w.enc_s2d_w[0], w.enc_s2d_b[0], S, B, Cb, T, h, wc, 128, 64, 1, 2, 2, 2, sc)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    vdump("e1_s2dsp", S, T * h * wc * 256);
    // 5) res db2 x6 @256
    if (res_stage(256, 6) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    // 6) s2d db3 time(2,1,1) G=1: 256 -> 512, T 1 -> 1 (dup -> 2 -> fold)
    if (s2d_stage(w.enc_s2d_w[1], w.enc_s2d_b[1], S, B, Cb, T, h, wc, 256, 256, 2, 1, 1, 1, sc)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    vdump("e2_s2dt", S, T * h * wc * 512);
    // 7) res db4 x4 @512
    if (res_stage(512, 4) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    // 8) s2d db5 all(2,2,2) G=4 m2: 512 -> 1024, H/W /2, T /2
    if (s2d_stage(w.enc_s2d_w[2], w.enc_s2d_b[2], S, B, Cb, T, h, wc, 512, 128, 2, 2, 2, 4, sc)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    vdump("e3_s2dall2", S, T * h * wc * 1024);
    // 9) res db6 x2 @1024
    if (res_stage(1024, 2) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    // 10) s2d db7 all(2,2,2) G=8 m1: 1024 -> 1024, H/W /2, T /2
    if (s2d_stage(w.enc_s2d_w[3], w.enc_s2d_b[3], S, B, Cb, T, h, wc, 1024, 128, 2, 2, 2, 8, sc)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    vdump("e4_s2dall1", S, T * h * wc * 1024);
    // 11) res db8 x2 @1024
    if (res_stage(1024, 2) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;

    // 12) pixel_norm -> silu -> conv_out causal (1024->129) -> B
    const size_t N = T * h * wc;
    pixel_norm_pl_gpu(S, S, N, 1024, 1e-8f);
    silu_bf16_gpu(S, S, N * 1024);
    if (conv3d_same(w.enc_conv_out_w, w.enc_conv_out_b, S, B, T, h, wc, 1024, 129, sc, true)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;

    // 13) normalize first 128 channels (per_channel_statistics) + PL -> CT
    uint16_t* dstd = sc.btile;
    uint16_t* dmean = sc.btile + 128;
    if (sc.btile_numel < 256) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (cudaMemcpy(dstd, w.std_means.data, 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dmean, w.mean_means.data, 128 * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    normalize_pl_ct129_gpu(B, latent_ct, dmean, dstd, T, h, wc);
    vdump("e5_latent", latent_ct, 128 * T * h * wc);
    return ErrorCode::OK;
}

} // namespace ltx_strata