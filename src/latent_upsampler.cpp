// ltx-strata :: latent_upsampler.cpp — Step 8a: LTX-2.3 spatial latent upscaler (x2).
// Mirrors vae.cpp's conv3d/im2col/GEMM orchestration; GroupNorm + Conv2d are new (kernels.cu).
#include "latent_upsampler.hpp"

#include "kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ltx_strata {

namespace {

constexpr float kGN_EPS = 1e-5f;   // torch GroupNorm default (comfy ops.GroupNorm = nn.GroupNorm)
constexpr int   kGN_GROUPS = 32;

// Debug: if env LTX_UPS_DUMP is a directory, dump device buffer `dev` (n bf16) to <dir>/<tag>.u16.
void ups_dump(const char* tag, const uint16_t* dev, size_t n) {
    const char* dir = std::getenv("LTX_UPS_DUMP");
    if (!dir || !*dir) return;
    std::vector<uint16_t> h(n);
    cudaMemcpy(h.data(), dev, n * 2, cudaMemcpyDeviceToHost);
    std::string p = std::string(dir) + "/" + tag + ".u16";
    FILE* f = std::fopen(p.c_str(), "wb");
    if (f) { std::fwrite(h.data(), 2, n, f); std::fclose(f); }
    std::printf("  [dump] %s (%zu)\n", tag, n);
}

bool ups_st_ref(const SafetensorsFile& st, const char* name, VaeRef& r) {
    const STTensorInfo* t = st.find_tensor(name);
    if (!t || t->dtype != STDType::BF16) return false;
    r.data = (const uint16_t*)st.tensor_data(*t);
    r.numel = t->byte_size / 2;
    return true;
}

// Conv3d k3 pad1 (single-chunk causal=False), PL [T,H,W,Cin] -> [T,H,W,Cout]. Frame-batched
// im2col + GEMM (same orchestration as vae.cpp's conv3d_same).
ErrorCode ups_conv3d_same(const VaeRef& wgt, const VaeRef& bias,
                          const uint16_t* x, uint16_t* y,
                          size_t T, size_t H, size_t W, size_t Cin, size_t Cout,
                          VaeScratch& sc) {
    if (!wgt.valid() || !bias.valid()) { std::printf("    conv3d %zu->%zu invalid weight/bias ref\n", Cin, Cout); return ErrorCode::ERR_INVALID_SHAPE; }
    if (wgt.numel > sc.wtile_numel || bias.numel > sc.btile_numel) {
        std::printf("    conv3d %zu->%zu ARENA (wgt %zu > wtile %zu?)\n", Cin, Cout, wgt.numel, sc.wtile_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    if (cudaMemcpy(sc.wtile, wgt.data, wgt.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("    conv3d %zu->%zu wgt memcpy FAIL\n", Cin, Cout);
        return ErrorCode::ERR_CUDA_OOM;
    }
    if (cudaMemcpy(sc.btile, bias.data, bias.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("    conv3d %zu->%zu bias memcpy FAIL\n", Cin, Cout);
        return ErrorCode::ERR_CUDA_OOM;
    }
    const size_t K = 27 * Cin, M1 = H * W;
    if (M1 * K > sc.col_numel) {
        std::printf("    conv3d %zu->%zu col ARENA (M1*K %zu > col %zu)\n", Cin, Cout, M1 * K, sc.col_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    size_t batch = sc.col_numel / (M1 * K);
    if (batch == 0) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (batch > T) batch = T;
    for (size_t t0 = 0; t0 < T; t0 += batch) {
        const size_t cnt = std::min(batch, T - t0);
        im2col_conv3d_k3_zt_pl_gpu(x, sc.col, T, H, W, Cin, t0, cnt);
        uint16_t* yout = y + t0 * M1 * Cout;
        KernelStatus gs = gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)sc.col, (const __nv_bfloat16*)sc.wtile,
                                      sc.btile, yout, (int)(cnt * M1), (int)K, (int)Cout);
        if (gs != KernelStatus::OK) {
            std::printf("    conv3d %zu->%zu GEMM FAIL (M=%d K=%d N=%d) status=%d\n",
                        Cin, Cout, (int)(cnt * M1), (int)K, (int)Cout, (int)gs);
            return ErrorCode::ERR_CUDA_OOM;
        }
    }
    return ErrorCode::OK;
}

// Conv2d k3 pad1 (per-frame, spatial only), PL [T,H,W,Cin] -> [T,H,W,Cout]. Single im2col + GEMM.
ErrorCode ups_conv2d_same(const VaeRef& wgt, const VaeRef& bias,
                          const uint16_t* x, uint16_t* y,
                          size_t T, size_t H, size_t W, size_t Cin, size_t Cout,
                          VaeScratch& sc) {
    if (!wgt.valid() || !bias.valid()) { std::printf("    conv2d %zu->%zu invalid weight/bias ref\n", Cin, Cout); return ErrorCode::ERR_INVALID_SHAPE; }
    if (wgt.numel > sc.wtile_numel || bias.numel > sc.btile_numel) {
        std::printf("    conv2d %zu->%zu wgt/bias ARENA (wgt %zu > wtile %zu, bias %zu > btile %zu)\n",
                    Cin, Cout, wgt.numel, sc.wtile_numel, bias.numel, sc.btile_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    const size_t K = 9 * Cin, M = T * H * W;
    if (M * K > sc.col_numel) {
        std::printf("    conv2d %zu->%zu col ARENA (M*K %zu > col %zu) - size coln via ups_max_col_numel\n",
                    Cin, Cout, M * K, sc.col_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }
    if (cudaMemcpy(sc.wtile, wgt.data, wgt.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(sc.btile, bias.data, bias.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    im2col2d_k3_pl_gpu(x, sc.col, T, H, W, Cin);
    KernelStatus gs = gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)sc.col, (const __nv_bfloat16*)sc.wtile,
                                  sc.btile, y, (int)M, (int)K, (int)Cout);
    if (gs != KernelStatus::OK) {
        std::printf("    conv2d %zu->%zu GEMM FAIL (M=%d K=%d N=%d) status=%d\n",
                    Cin, Cout, (int)M, (int)K, (int)Cout, (int)gs);
        return ErrorCode::ERR_CUDA_OOM;
    }
    return ErrorCode::OK;
}

// ResBlock: out = SiLU(GN2(Conv2(SiLU(GN1(Conv1(x))))) + x). A holds x (frozen until the
// residual add); B = conv1/gn1/silu scratch; Cbuf = conv2/gn2 scratch.
// GroupNorm affine (weight/bias) live in the host-mapped safetensors file, so they are
// staged into the device bias tile (btile: weight at +0, bias at +C) before each kernel.
ErrorCode gn_stage(VaeScratch& sc, const VaeRef& wgt, const VaeRef& bias, size_t C) {
    if (!wgt.valid() || !bias.valid()) { std::printf("    gn_stage invalid weight/bias ref (C=%zu)\n", C); return ErrorCode::ERR_INVALID_SHAPE; }
    if (2 * C > sc.btile_numel) { std::printf("    gn_stage btile ARENA (2*C %zu > %zu)\n", 2 * C, sc.btile_numel); return ErrorCode::ERR_ARENA_EXHAUSTED; }
    if (cudaMemcpy(sc.btile, wgt.data, wgt.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(sc.btile + C, bias.data, bias.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

ErrorCode ups_res_block(const VaeRef& c1w, const VaeRef& c1b, const VaeRef& c2w, const VaeRef& c2b,
                        const VaeRef& n1w, const VaeRef& n1b, const VaeRef& n2w, const VaeRef& n2b,
                        uint16_t* A, uint16_t* B, uint16_t* Cbuf,
                        size_t T, size_t H, size_t W, size_t C, VaeScratch& sc) {
    const size_t N = T * H * W;
    if (ups_conv3d_same(c1w, c1b, A, B, T, H, W, C, C, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (gn_stage(sc, n1w, n1b, C) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    groupnorm_bf16_gpu(B, sc.btile, sc.btile + C, B, N, C, kGN_GROUPS, kGN_EPS);
    silu_bf16_gpu(B, B, N * C);
    if (ups_conv3d_same(c2w, c2b, B, Cbuf, T, H, W, C, C, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    if (gn_stage(sc, n2w, n2b, C) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    groupnorm_bf16_gpu(Cbuf, sc.btile, sc.btile + C, Cbuf, N, C, kGN_GROUPS, kGN_EPS);
    residual_add_bf16_gpu(A, Cbuf, N * C);   // A = x + conv2(...)
    silu_bf16_gpu(A, A, N * C);              // A = SiLU(x + conv2(...))
    return ErrorCode::OK;
}

} // namespace

ErrorCode UpsW::load(const SafetensorsFile& st) {
    auto need = [&](bool ok, const char* name) -> ErrorCode {
        if (!ok) {
            std::fprintf(stderr, "upsampler: missing/not-bf16 tensor %s\n", name);
            return ErrorCode::ERR_INVALID_SHAPE;
        }
        return ErrorCode::OK;
    };
    if (need(ups_st_ref(st, "initial_conv.weight", initial_conv_w), "initial_conv.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(ups_st_ref(st, "initial_conv.bias", initial_conv_b), "initial_conv.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(ups_st_ref(st, "initial_norm.weight", initial_norm_w), "initial_norm.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(ups_st_ref(st, "initial_norm.bias", initial_norm_b), "initial_norm.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;

    char buf[192];
    for (int i = 0; i < kBlocks; ++i) {
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.conv1.weight", i);
        if (need(ups_st_ref(st, buf, r_c1w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.conv1.bias", i);
        if (need(ups_st_ref(st, buf, r_c1b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.conv2.weight", i);
        if (need(ups_st_ref(st, buf, r_c2w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.conv2.bias", i);
        if (need(ups_st_ref(st, buf, r_c2b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.norm1.weight", i);
        if (need(ups_st_ref(st, buf, r_n1w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.norm1.bias", i);
        if (need(ups_st_ref(st, buf, r_n1b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.norm2.weight", i);
        if (need(ups_st_ref(st, buf, r_n2w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "res_blocks.%d.norm2.bias", i);
        if (need(ups_st_ref(st, buf, r_n2b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;

        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.conv1.weight", i);
        if (need(ups_st_ref(st, buf, p_c1w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.conv1.bias", i);
        if (need(ups_st_ref(st, buf, p_c1b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.conv2.weight", i);
        if (need(ups_st_ref(st, buf, p_c2w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.conv2.bias", i);
        if (need(ups_st_ref(st, buf, p_c2b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.norm1.weight", i);
        if (need(ups_st_ref(st, buf, p_n1w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.norm1.bias", i);
        if (need(ups_st_ref(st, buf, p_n1b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.norm2.weight", i);
        if (need(ups_st_ref(st, buf, p_n2w[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(buf, sizeof(buf), "post_upsample_res_blocks.%d.norm2.bias", i);
        if (need(ups_st_ref(st, buf, p_n2b[i]), buf) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    }

    if (need(ups_st_ref(st, "upsampler.0.weight", up_w), "upsampler.0.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(ups_st_ref(st, "upsampler.0.bias", up_b), "upsampler.0.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(ups_st_ref(st, "final_conv.weight", final_conv_w), "final_conv.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(ups_st_ref(st, "final_conv.bias", final_conv_b), "final_conv.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    return ErrorCode::OK;
}

size_t ups_max_act_numel(size_t T, size_t H, size_t W) {
    // post-upsample [T, 2H, 2W, 1024] == conv2d out [T, H, W, 4096]
    return T * (2 * H) * (2 * W) * 1024;
}

size_t ups_max_col_numel(size_t T, size_t H, size_t W) {
    // conv2d(1024->4096) pre-pixelshuffle: M*K = (T*H*W) * (9*1024)
    // conv3d k3 Cin=1024 (post-upsample resblocks + final): M1*K = (2H*2W) * (27*1024)
    const size_t c2 = T * H * W * 9 * 1024;
    const size_t c3 = (2 * H) * (2 * W) * 27 * 1024;
    return c2 > c3 ? c2 : c3;
}

ErrorCode latent_upsampler_forward(const UpsW& w, VaeScratch& sc,
                                   const uint16_t* in_ct, size_t T, size_t H, size_t W,
                                   uint16_t* out_ct) {
    const size_t C = 128, CM = 1024;
    const size_t T2 = T, H2 = H * 2, W2 = W * 2;
    const size_t maxact = ups_max_act_numel(T, H, W);
    if (sc.act_numel < maxact || sc.act2_numel < maxact || sc.act3_numel < maxact) {
        std::printf("UPS: act arena FAIL (T=%zu H=%zu W=%zu need %zu, have act=%zu act2=%zu act3=%zu)\n",
                    T, H, W, maxact, sc.act_numel, sc.act2_numel, sc.act3_numel);
        return ErrorCode::ERR_ARENA_EXHAUSTED;
    }

    // 1) latent CT [1,128,T,H,W] -> PL act2 [T,H,W,128]
    transpose_ct_pl_gpu(in_ct, sc.act2, C, T, H, W);

    // 2) initial_conv (128->1024): act2 -> act ; 3) GroupNorm + SiLU (in-place act)
    if (ups_conv3d_same(w.initial_conv_w, w.initial_conv_b, sc.act2, sc.act, T, H, W, C, CM, sc)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    ups_dump("s0_convin", sc.act, T * H * W * CM);
    if (gn_stage(sc, w.initial_norm_w, w.initial_norm_b, CM) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    groupnorm_bf16_gpu(sc.act, sc.btile, sc.btile + CM, sc.act, T * H * W, CM,
                       kGN_GROUPS, kGN_EPS);
    ups_dump("s0g_norm", sc.act, T * H * W * CM);
    silu_bf16_gpu(sc.act, sc.act, T * H * W * CM);
    ups_dump("sA_init", sc.act, T * H * W * CM);

    // 4) pre-upsample ResBlocks (act = x)
    for (int i = 0; i < UpsW::kBlocks; ++i) {
        if (ups_res_block(w.r_c1w[i], w.r_c1b[i], w.r_c2w[i], w.r_c2b[i],
                          w.r_n1w[i], w.r_n1b[i], w.r_n2w[i], w.r_n2b[i],
                          sc.act, sc.act2, sc.act3, T, H, W, CM, sc) != ErrorCode::OK) {
            std::printf("UPS: pre res_block %d failed\n", i);
            return ErrorCode::ERR_CUDA_OOM;
        }
    }
    ups_dump("sB_preres", sc.act, T * H * W * CM);

    // 5) upsampler: Conv2d(1024->4096) act -> act2 [T,H,W,4096]; PixelShuffle x2 act2 -> act
    if (ups_conv2d_same(w.up_w, w.up_b, sc.act, sc.act2, T, H, W, CM, 4 * CM, sc) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    d2s_shuffle_pl_gpu(sc.act2, sc.act, T, H, W, 4 * CM, 1, 2, 2, false);  // act = [T,2H,2W,1024]
    ups_dump("sC_upsamp", sc.act, T * H2 * W2 * CM);

    // 6) post-upsample ResBlocks (act = x)
    for (int i = 0; i < UpsW::kBlocks; ++i) {
        if (ups_res_block(w.p_c1w[i], w.p_c1b[i], w.p_c2w[i], w.p_c2b[i],
                          w.p_n1w[i], w.p_n1b[i], w.p_n2w[i], w.p_n2b[i],
                          sc.act, sc.act2, sc.act3, T2, H2, W2, CM, sc) != ErrorCode::OK) {
            std::printf("UPS: post res_block %d failed\n", i);
            return ErrorCode::ERR_CUDA_OOM;
        }
    }
    ups_dump("sD_postres", sc.act, T * H2 * W2 * CM);

    // 7) final_conv (1024->128): act -> act2 [T,2H,2W,128]
    if (ups_conv3d_same(w.final_conv_w, w.final_conv_b, sc.act, sc.act2, T2, H2, W2, CM, C, sc)
        != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    ups_dump("sE_final_pl", sc.act2, T * H2 * W2 * C);

    // 8) PL -> CT out [1,128,T,2H,2W]
    transpose_pl_ct_gpu(sc.act2, out_ct, C, T2, H2, W2);
    return ErrorCode::OK;
}

} // namespace ltx_strata