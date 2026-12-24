// ltx-strata :: text_projection.cpp — Step 6: LTX-2.3 dual-linear text projection.
// hidden [B,49,S,3840] -> RMS-norm per (token,tap) -> flatten (d*49+l) -> scale -> 2 GEMMs.
// See include/text_projection.hpp + AUDIO_VAE_ARCHITECTURE.md. Production ref: DualLinearProjection
// (comfy/text_encoders/lt.py:115) run on synthetic hidden states (build/textref).
#include "text_projection.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <string>

namespace ltx_strata {

static bool vref(const SafetensorsFile& st, const std::string& name, VaeRef& r) {
    const STTensorInfo* t = st.find_tensor(name.c_str());
    if (!t || t->dtype != STDType::BF16) return false;
    r.data = (const uint16_t*)st.tensor_data(*t);
    r.numel = t->byte_size / 2;
    return true;
}

ErrorCode text_projection_load(const SafetensorsFile& st, TextProjW& w) {
    auto need = [&](bool ok, const char* n) -> ErrorCode {
        if (!ok) { std::fprintf(stderr, "textproj: missing tensor %s\n", n); return ErrorCode::ERR_INVALID_SHAPE; }
        return ErrorCode::OK;
    };
    w.L = 49; w.D = 3840;   // gemma3-12b: 48 layer taps + final normed; hidden 3840
    const std::string P = "text_embedding_projection.";
    if (need(vref(st, P + "video_aggregate_embed.weight", w.wv), "video_aggregate_embed.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "video_aggregate_embed.bias", w.bv), "video_aggregate_embed.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "audio_aggregate_embed.weight", w.wa), "audio_aggregate_embed.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "audio_aggregate_embed.bias", w.ba), "audio_aggregate_embed.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    const size_t KL = (size_t)w.L * w.D;   // 188160
    if (w.wv.numel % KL || w.wa.numel % KL) {
        std::fprintf(stderr, "textproj: weight numel not divisible by L*D (%zu)\n", w.wv.numel);
        return ErrorCode::ERR_INVALID_SHAPE;
    }
    w.out_v = (int)(w.wv.numel / KL);   // 4096
    w.out_a = (int)(w.wa.numel / KL);   // 2048
    if (w.bv.numel != (size_t)w.out_v || w.ba.numel != (size_t)w.out_a) {
        std::fprintf(stderr, "textproj: bias numel mismatch\n");
        return ErrorCode::ERR_INVALID_SHAPE;
    }
    return ErrorCode::OK;
}

ErrorCode text_projection_forward(const TextProjW& w,
                                  const uint16_t* hidden, int B, int S,
                                  const uint16_t* wv, const uint16_t* bv,
                                  const uint16_t* wa, const uint16_t* ba,
                                  uint16_t* video_out, uint16_t* audio_out,
                                  uint16_t* agg_v, uint16_t* agg_a, float* rstd) {
    const int L = w.L, D = w.D;
    const size_t M = (size_t)B * S;
    const size_t K = (size_t)D * L;                       // 188160
    const float scale_v = std::sqrt((float)w.out_v / (float)D);   // sqrt(4096/3840)
    const float scale_a = std::sqrt((float)w.out_a / (float)D);   // sqrt(2048/3840)
    // 1) per-(token,tap) RMS stats
    text_rstd_gpu(hidden, rstd, B, L, S, D);
    // 2) movedim + RMS-norm + flatten (p = d*L + l) + scale -> agg_v / agg_a
    text_agg_scatter_gpu(hidden, rstd, agg_v, agg_a, B, L, S, D, scale_v, scale_a);
    // 3) video = agg_v @ wv^T + bv ; audio = agg_a @ wa^T + ba   (production Linear)
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)agg_v, (const __nv_bfloat16*)wv, bv,
                                  video_out, (int)M, (int)K, w.out_v) != KernelStatus::OK)
        return ErrorCode::ERR_CUDA_OOM;
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)agg_a, (const __nv_bfloat16*)wa, ba,
                                  audio_out, (int)M, (int)K, w.out_a) != KernelStatus::OK)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

} // namespace ltx_strata