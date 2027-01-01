#pragma once
// flux2_te_gpu.hpp — FLUX.2 Klein Qwen3-4B text encoder on GPU (S6 milestone 1).
//
// Same contract as the CPU port (flux2_te.cpp, S2 gate PASS): tokens int64 [T]
// -> fp32 [T, 7680] = per-token [tap9|tap18|tap27] (comfy flux.py:122-128).
// Numerics class: bf16 activations + f32-accumulate cuBLASLt gemm — the same
// class the gemma3/gemma4 encoder ports proved against production. Weights are
// plain BF16 zero-copy refs into the mapped safetensors file, streamed
// host->device per-linear (peak VRAM = activations only).
//
// Exact semantic mirrors of the CPU port (provenance in its header):
//   - RIGHT-pad mask by TOKEN IDENTITY (key ok iff tokens[j] != 151643) +
//     causal — NOT gemma3's positional left-pad mask.
//   - GQA 32q/8kv, head_dim 128, kv = q/4, scale 1/sqrt(128), f32 softmax.
//   - per-head q/k RMSNorm eps 1e-6, weights AS-IS (comfy add=False).
//   - split-half RoPE theta 1e6 with an f32 cos/sin table (the CPU port's
//     exact formula — closer parity than gemma3's bf16 rotation matrices).
//   - SiLU MLP m = silu(gate)*up; llama-style pre-norm residuals (2 norms).
//   - raw (unscaled) embedding gather; taps = hidden BEFORE layers 9/18/27.

#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ltx_strata {

struct Flux2TeGpuLinear {
    const uint16_t* w = nullptr;   // [out, in] bf16 row-major, zero-copy ref
    int out = 0, in = 0;
};

struct Flux2TeGpuLayerW {
    Flux2TeGpuLinear q, k, v, o, gate, up, down;
    const uint16_t* ln1 = nullptr;   // [2560] input_layernorm
    const uint16_t* ln2 = nullptr;   // [2560] post_attention_layernorm
    const uint16_t* qn = nullptr;    // [128] per-head q RMSNorm (shared heads)
    const uint16_t* kn = nullptr;    // [128] per-head k RMSNorm
};

struct Flux2TeGpuWeights {
    const uint16_t* embed = nullptr;   // [151936, 2560] bf16
    std::vector<Flux2TeGpuLayerW> layers;
    int n_layers = 0;
};

// CUDA availability probe (device count + context init). Cheap, cached.
bool flux2_te_gpu_available();

// Zero-copy load + shape/dtype validation. `st` (the mapped file) must outlive `w`.
bool flux2_te_gpu_load(SafetensorsFile& st, Flux2TeGpuWeights& w, std::string* err);

// Forward: tokens int64 [T] -> out fp32 [T*7680] (host buffer, resized here).
// Returns false on any failure (the caller falls back to the CPU port).
bool flux2_te_gpu_forward(const Flux2TeGpuWeights& w, const int64_t* tokens, int T,
                          std::vector<float>& out);

} // namespace ltx_strata