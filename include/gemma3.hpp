#pragma once
// ltx-strata :: gemma3.hpp — gemma3-12B text encoder (the LTX-2.3 prompt front-end).
//
// Replicates comfy.text_encoders.lt.LTXAVTEModel + llama.Gemma3_12B for the
// text-only (T2V) path: prompt tokens -> 48-layer gemma3 forward -> 49 layer
// taps -> DualLinearProjection (text_projection.cpp) -> video/audio context.
//
// Architecture (Gemma3_12B_Config, llama.py:598):
//   hidden 3840, 48 layers, 16 query / 8 kv heads, head_dim 256 (GQA),
//   gemma3 q/k-norm (RMSNorm over head_dim, weight+1.0), dual RoPE
//   (theta [1e6, 1e4], rope_scale [8,1]), sliding-window attention (win 1024,
//   pattern [1024 x5, False] repeating), 4-norm Gemma2 block (add=True),
//   GELU-tanh MLP (intermediate 15360), scaled embedding (*sqrt(3840)), final
//   norm. Weights are NVFP4 (nvfp4.hpp dequant). Tokenizer = embedded
//   SentencePiece (spiece_model tensor).
//
// 49 taps (text_projection.hpp): embedding + 48 layer outputs + final-normed
//   output, cat dim=1 -> [B, 49, S, 3840] bf16, left-pad trimmed before proj.

#include "safetensors.hpp"   // SafetensorsFile
#include "nvfp4.hpp"         // Nvfp4Status
#include <cuda_runtime.h>    // cudaStream_t
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ltx_strata {

enum class Gemma3Status : int { OK = 0, ERR_ARG = -1, ERR_IO = -2, ERR_SHAPE = -3, ERR_CUDA = -4 };

// One dequantized [out, in] bf16 weight (row-major), or NVFP4 source refs for
// on-the-fly dequant. NVFP4 tensors keep pointers into the mapped file.
struct Gemma3Linear {
    // Dequantized bf16 bits (out*in), filled by load when dequant_on_load.
    uint16_t* bf16 = nullptr;      // owned buffer (out*in), nullptr if streaming
    // NVFP4 source (points into the safetensors mapping; valid while st open).
    const uint8_t* qx = nullptr;          // [out, in/2]
    const uint8_t* blocked_scales = nullptr; // F8_E4M3 blocked
    const float* global_scale = nullptr;      // F32 scalar
    // FP8 (float8_e4m3fn) source: full [out,in] weight + scalar scale.
    const uint8_t* fp8 = nullptr;          // [out, in]
    const float* fp8_scale = nullptr;      // F32 scalar
    int out = 0, in = 0;
    bool is_fp8()   const { return fp8 != nullptr; }
    bool is_nvfp4() const { return qx  != nullptr; }
};

struct Gemma3LayerW {
    Gemma3Linear q, k, v, o;          // attn: q[4096,3840] k[2048,3840] v[2048,3840] o[3840,4096]
    Gemma3Linear gate, up, down;      // mlp:  gate/up[15360,3840] down[3840,15360]
    uint16_t* q_norm;                 // [256] bf16
    uint16_t* k_norm;                 // [256] bf16
    uint16_t* input_ln;               // [3840] bf16
    uint16_t* post_attn_ln;           // [3840] bf16
    uint16_t* pre_ff_ln;              // [3840] bf16
    uint16_t* post_ff_ln;             // [3840] bf16
    int sliding_window;               // 1024 or 0 (full)
};

struct Gemma3Weights {
    uint16_t* embed = nullptr;        // [262208, 3840] bf16 (scaled by sqrt(3840) at load)
    std::vector<Gemma3LayerW> layers; // 48
    uint16_t* final_norm = nullptr;   // [3840] bf16
    // config constants
    int vocab = 262208, hidden = 3840, intermediate = 15360;
    int n_layers = 48, n_heads = 16, n_kv_heads = 8, head_dim = 256;
    float rms_eps = 1e-6f;
};

// Load + dequantize the gemma3 language model from the safetensors file.
// The file must stay open (zero-copy NVFP4 refs) unless dequant_all=true.
Gemma3Status gemma3_load(const SafetensorsFile& st, Gemma3Weights& w, bool dequant_all);
void gemma3_free(Gemma3Weights& w);

// Forward: tokens [S] (int32, already templated) -> hidden [49, S, 3840] bf16
// (device) — the 49 layer taps the DualLinearProjection consumes. Exact tap
// order (embedding / per-layer / final-norm) is pinned against ComfyUI's
// v_context during bring-up. Caller provides device scratch.
// pad_start: index of the first REAL token (left-pad rows are [0, pad_start)).
//   Keys j < pad_start are masked out of attention (comfy masks pad tokens via
//   attention_mask; lt.py trims to sum(mask)). 0 = no padding (pure causal).
Gemma3Status gemma3_forward(const Gemma3Weights& w, const int32_t* tokens, int S,
                            uint16_t* hidden_out, cudaStream_t stream = 0, int pad_start = 0);

} // namespace ltx_strata