#pragma once
// ltx-strata :: dit_wrapper.hpp — Step 7c latent<->token wrapper.
//
// Composes around the 48-block loop (dit_model.hpp):
//   - timestep embedder: sinusoidal(256) -> linear_1 -> SiLU -> linear_2 (raw adaln emb)
//   - patchify / unpatchify (patch_size=1)
//   - output adaLN: norm_out (LayerNorm non-affine eps 1e-6) + per-batch
//     x*(1+scale)+shift (shift/scale = scale_shift_table rows + raw emb) + proj_out
//
// Contract source (traced 2026-12-24, DIT_ARCHITECTURE.md §9.3):
//   model.py:55-206   get_timestep_embedding / TimestepEmbedding / Timesteps
//   model.py:209-247  AdaLayerNormSingle — SECOND return = raw emb -> output adaLN
//   av_model.py:740-849 _prepare_timestep — ts_input = timestep * 1000 (multiplier)
//   model.py:1423-1451 video _process_output; av_model.py:1035-1072 audio side.
//   recombine_audio_and_video_latents returns [v_lat, a_lat]; input x = [v_lat, a_lat].
//
// GGUF facts (probe7c, 2026-12-24): Linear weights BF16 (type 30), biases +
// scale_shift tables F32 (type 0); 2D weights flat (out,in) row-major (use _bt GEMM);
// scale_shift_table raw buffer is (rows=2, dim) row-major — row 0 = shift, row 1 = scale
// (production reshapes raw -> param WITHOUT transposing; verified for block tables 2026-12-23).

#include "gguf.hpp"
#include "lora.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

// ---- weight loading ----
// Dequant one GGUF tensor to bf16 (RNE) into a DEVICE buffer.
// raw_stage: device scratch >= on-disk bytes of the tensor.
bool dw_load_bf16(GGUFFile& g, const char* name, uint16_t* dst_dev,
                  void* raw_stage, size_t raw_stage_cap);

// ---- timestep embedder ----
// t (f32, AFTER timestep_scale_multiplier — production passes timestep*1000) ->
// sinusoidal(256, bf16) -> linear_1 (256->dim) -> SiLU -> linear_2 (dim->dim)
// -> emb_out [dim] bf16 (device). This is the RAW adaln emb (second return of
// AdaLayerNormSingle) consumed by the output adaLN.
// Weights device bf16: l1w/l2w flat (out,in) row-major; l1b/l2b [dim].
// scratch: device bf16, >= 256 + dim elements.
// 8d-3: optional LoRA deltas for linear_1 / linear_2 (merged into fresh device
// copies; the caller's weight buffers are never modified).
int dit_timestep_emb(const uint16_t* l1w, const uint16_t* l1b,
                     const uint16_t* l2w, const uint16_t* l2b,
                     int dim, float t, uint16_t* emb_out, uint16_t* scratch,
                     const LoraLayer* l1 = nullptr, const LoraLayer* l2 = nullptr);

// ---- patchify / unpatchify (patch_size=1) ----
// Video: lat host [1,128,F,H,W] bf16 -> token rows t=(f*H+h)*W+w equal lat[:,:,f,h,w]
// ("b c (f p1)(h p2)(w p3) -> b (f h w)(c p1 p2 p3)" with p=1) -> H2D ->
// patchify_proj GEMM (128->dim) -> tok_dev [F*H*W, dim].
// stage_dev: device bf16 [F*H*W*128].
int dit_patchify_video(const uint16_t* lat_host, int F, int H, int W,
                       const uint16_t* pw_dev, const uint16_t* pb_dev, int dim,
                       uint16_t* tok_dev, uint16_t* stage_dev,
                       const LoraLayer* L = nullptr);
// Inverse permutation on host: tok host [F*H*W,128] -> lat host [128,F,H,W].
void dit_unpatchify_video(const uint16_t* tok_host, int F, int H, int W, uint16_t* lat_host);

// Audio: lat host [1,8,Ta,16] ("b c t f -> b t (c f)": token[t, c*16+f]) ->
// audio_patchify_proj GEMM -> tok_dev [Ta, dim].
int dit_patchify_audio(const uint16_t* lat_host, int Ta,
                       const uint16_t* pw_dev, const uint16_t* pb_dev, int dim,
                       uint16_t* tok_dev, uint16_t* stage_dev,
                       const LoraLayer* L = nullptr);
void dit_unpatchify_audio(const uint16_t* tok_host, int Ta, uint16_t* lat_host);

// ---- output adaLN + proj (B=1) ----
// x_dev [T,dim] bf16 (post-block tokens) ->
//   norm_out: LayerNorm(elementwise_affine=False, eps=1e-6), f32 math, one bf16 rounding
//   modulate: shift/scale = bf16(sst[row] + emb) per dim, broadcast over T tokens,
//             torch-eager per-op chain t1=bf16(1+scale); t2=bf16(x*t1); out=bf16(t2+shift)
//   proj_out GEMM (dim->out_ch, bias) -> out_dev [T, out_ch].
// emb_host [dim] (raw adaln emb, host bf16); sst_host [2*dim] row-major (row0 shift).
// pw_dev (out_ch,dim) flat + pb_dev [out_ch] device bf16.
// mod_dev: device bf16 [T*dim] staging.
int dit_output_path(const uint16_t* x_dev, int T, int dim,
                    const uint16_t* emb_host, const uint16_t* sst_host,
                    const uint16_t* pw_dev, const uint16_t* pb_dev, int out_ch,
                    uint16_t* out_dev, uint16_t* mod_dev,
                    const LoraLayer* L = nullptr);

} // namespace ltx_strata