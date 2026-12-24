#pragma once
// ltx-strata :: text_projection.hpp — Step 6: LTX-2.3 text projection (dual linear).
// Input: gemma3 hidden states [B, 49, S, 3840] bf16 — 48 per-layer taps + final normed
//   output, cat dim=1 (Llama2_.forward layer="all", sd1_clip.py). encode_token_weights
//   trims left-pad on dim 2 and casts bf16 before the projection.
// Math (DualLinearProjection.forward, lt.py:121-128):
//   movedim(1,-1) -> [B,S,3840,49]; per-(s,l) RMS over the 3840 dim
//   (rsqrt(mean(x^2,dim=2)+1e-6)); flatten(start_dim=2) -> [B,S,188160] idx p = d*49 + l;
//   scale sqrt(out_dim/3840); Linear(188160 -> 4096/2048) + bias; cat -> [B,S,6144].
//   Production returns cat(video,audio); the DiT consumes the two halves (v/a context).
// Weights: text_embedding_projection.{video,audio}_aggregate_embed.{weight,bias} bf16.
#include "vae.hpp"          // VaeRef, ErrorCode
#include "safetensors.hpp"  // SafetensorsFile, STTensorInfo, STDType
#include <cstddef>
#include <cstdint>

namespace ltx_strata {

struct TextProjW {
    VaeRef wv, bv;                 // video_aggregate_embed weight (out_v, D*L) / bias (out_v)
    VaeRef wa, ba;                 // audio_aggregate_embed weight (out_a, D*L) / bias (out_a)
    int L = 49;                    // layer taps (48 + final normed)
    int D = 3840;                  // gemma3-12b hidden
    int out_v = 0, out_a = 0;      // 4096 / 2048 (filled by load)
};

ErrorCode text_projection_load(const SafetensorsFile& st, TextProjW& w);

// hidden [B, L, S, D] bf16 (device) -> video_out [B*S, out_v] + audio_out [B*S, out_a] bf16.
// wv/bv/wa/ba = DEVICE bf16 weight/bias buffers (caller H2D once). agg_v/agg_a [B*S, D*L]
// and rstd [B*S*L] f32 are device scratch owned by the caller.
ErrorCode text_projection_forward(const TextProjW& w,
                                  const uint16_t* hidden, int B, int S,
                                  const uint16_t* wv, const uint16_t* bv,
                                  const uint16_t* wa, const uint16_t* ba,
                                  uint16_t* video_out, uint16_t* audio_out,
                                  uint16_t* agg_v, uint16_t* agg_a, float* rstd);

} // namespace ltx_strata