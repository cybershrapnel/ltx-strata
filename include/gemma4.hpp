#pragma once
// ltx-strata :: gemma4.hpp — gemma4-12B-LTX text encoder (LTX-2.5 prompt front-end).
//
// Replicates comfy.text_encoders.gemma4 (Gemma4_12B_Config at gemma4.py:100-115,
// block forward :290-363, transformer forward :449-654) for the text-only (T2V)
// path: prompt tokens -> 48-layer forward -> 49 layer taps -> DualLinearProjection
// (text_projection.cpp — the projection weights live INSIDE
// gemma4-12b-with-proj-ltx-2.5-bf16.safetensors under the SAME tensor names the
// 2.3 projection file uses) -> video/audio context.
//
// Architecture vs the gemma3-12b port (gemma3.hpp):
//   hidden 3840, intermediate 15360, 48 layers, vocab 262144 (NOT gemma3's
//   padded 262208), eps 1e-6. TWO attention geometries by layer — pattern
//   i % 6 == 5 -> global (sliding_attention = [1024 x5, False], gemma4.py:109):
//     sliding (40 layers): 16 q / 8 kv heads, head_dim 256, v_proj present,
//                          window 1024, RoPE theta 1e4 full (HD 256)
//     global  (8 layers):  16 q /  1 kv head, head_dim 512 (global_head_dim),
//                          NO v_proj — k_eq_v (gemma4.py:219-222): V = weightless
//                          RMSNorm(raw K projection), no window, RoPE theta 1e6
//                          PARTIAL rotary: partial_rotary_factor 0.25 ->
//                          int(0.25*512/2)=64 of 256 pairs rotated, rest
//                          zero-frequency (identity rotation)
//   Block: 4-norm Gemma2 structure (input/post_attn/pre_ff/post_ff) + NEW
//   per-layer `layer_scalar` [1] bf16 (tensor name has NO .weight suffix)
//   multiplied into the block OUTPUT after both residuals (gemma4.py:362-363).
//   Norm weights are applied AS-IS: comfy's RMSNorm (llama.py:624-632) has
//   add=False by default -> standard x*w, NOT gemma3's +1.0 folding. Verified
//   empirically on the real file (q_norm ~1.02 const, k_norm ~0.12 const, block
//   norms wild multipliers — the DualLinearProjection's per-tap RMS-norm
//   absorbs any scale).
//   Weights are plain BF16 in the safetensors -> zero-copy refs into the mapped
//   file (no dequant/materialization; the file must stay open while weights
//   live; lin_fwd streams each linear host->device per use).
//
// 49 taps (same contract as gemma3 / text_projection.hpp): embedding + 48
//   layer outputs (each INCLUDING the previous layer's layer_scalar scaling,
//   captured BEFORE the next layer runs — gemma4.py:567-569) + final-normed
//   output -> [49, S, 3840] bf16 (device).

#include "safetensors.hpp"   // SafetensorsFile
#include <cuda_runtime.h>    // cudaStream_t
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ltx_strata {

enum class Gemma4Status : int { OK = 0, ERR_ARG = -1, ERR_IO = -2, ERR_SHAPE = -3, ERR_CUDA = -4 };

// Plain BF16 [out, in] weight — zero-copy ref into the mapped safetensors file.
struct Gemma4Linear {
    const uint16_t* w = nullptr;
    int out = 0, in = 0;
};

struct Gemma4LayerW {
    Gemma4Linear q, k, v, o;       // v.w == nullptr on global layers (k_eq_v)
    Gemma4Linear gate, up, down;
    const uint16_t* q_norm;        // [HD] bf16 AS-IS (no +1 folding)
    const uint16_t* k_norm;        // [HD]
    const uint16_t* input_ln;      // [H]
    const uint16_t* post_attn_ln;  // [H]
    const uint16_t* pre_ff_ln;     // [H]
    const uint16_t* post_ff_ln;    // [H]
    const uint16_t* layer_scalar;  // [1] bf16
    int sliding_window;            // 1024 (sliding) or 0 (global/full)
    int n_heads, n_kv_heads, head_dim;  // per-layer: sliding 16/8/256, global 16/1/512
};

struct Gemma4Weights {
    const uint16_t* embed = nullptr;       // [vocab, H] bf16 (sqrt(H) scaling at gather)
    std::vector<Gemma4LayerW> layers;      // 48
    const uint16_t* final_norm = nullptr;  // [H] as-is
    int vocab = 262144, hidden = 3840, intermediate = 15360;
    int n_layers = 48;
    float rms_eps = 1e-6f;
    // RoPE constants (gemma4.py:59 partial_rotary_factor 0.25 — base config,
    // NOT overridden by Gemma4_12B_Config; freqs built at :398-407):
    double rope_theta_global = 1e6;    // theta[0] — global layers, partial rotary
    double rope_theta_sliding = 1e4;   // theta[1] — sliding layers, full rotary
    double partial_rotary_factor = 0.25;
};

// Load + validate (shapes/geometry derived from the file, cross-checked against
// the 12B-LTX config). Zero-copy: the SafetensorsFile must outlive the weights.
// gemma4_free() is a no-op kept for API symmetry.
Gemma4Status gemma4_load(const SafetensorsFile& st, Gemma4Weights& w);
void gemma4_free(Gemma4Weights& w);

// Forward: tokens [S] (int32) -> hidden [49, S, 3840] bf16 (device), the same
// tap contract gemma3_forward fills for text_projection_forward. pad_start:
// first REAL token (left-pad rows masked out of attention; 0 = no padding).
Gemma4Status gemma4_forward(const Gemma4Weights& w, const int32_t* tokens, int S,
                            uint16_t* hidden_out, cudaStream_t stream = 0, int pad_start = 0);

} // namespace ltx_strata
