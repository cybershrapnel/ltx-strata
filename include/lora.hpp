#pragma once
// ltx-strata :: lora.hpp — distilled-LoRA loading + application contract (Step 8d).
//
// Production applies ltx-2.3-22b-distilled-lora (safetensors, bf16) to the GGUF
// DiT. Formula (comfy/weight_adapter/lora.py LoRAAdapter.calculate_weight, the
// "diffusers2" key mapping this file uses — lora_B.weight = up/mat1, lora_A.weight
// = down/mat2):
//     delta      = lora_B.weight @ lora_A.weight        # (out,rank)@(rank,in) -> (out,in)
//     alpha_eff  = alpha / rank        (alpha tensor absent -> 1.0)
//     W'         = W + strength * alpha_eff * delta     (delta computed f32, cast to w dtype)
// This LoRA has alpha == rank on EVERY layer (adaln_single.linear alpha=None -> 1.0)
// and strength 1 => alpha_eff == 1 => W' = W + lora_B @ lora_A.
//
// For the quantized GGUF the engine applies delta at RUNTIME (ComfyUI's additive
// bypass for models whose weights are not directly writable):
//     out = W@x + scale * (x @ A^T) @ B^T
// algebraically identical to merging (W + scale*B@A) @ x.
//
// Key mapping: LoRA key "diffusion_model.<X>.lora_{A,B}.weight" -> engine GGUF
// tensor "<X>.weight" (strip the "diffusion_model." prefix, swap the lora_A/B
// suffix for .weight). Matches resolve_block_weights names (transformer_blocks.N.*).

#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace ltx_strata {

// One LoRA-targeted linear layer. A/B are zero-copy host pointers into the mapped
// LoRA file (bf16, row-major): A is (rank, in), B is (out, rank).
struct LoraLayer {
    const uint16_t* A = nullptr;   // lora_A.weight (rank, in)
    const uint16_t* B = nullptr;   // lora_B.weight (out, rank)
    int64_t rank = 0, in_dim = 0, out_dim = 0;
    float scale = 1.0f;            // strength * alpha_eff
    std::string name;              // 8d-4: engine GGUF tensor name (diagnostics)
};

// Loads the LoRA safetensors + indexes it by engine GGUF tensor name.
class LoraModel {
public:
    ErrorCode open(const std::string& path, float strength = 1.0f);
    // engine_name = GGUF tensor name, e.g. "transformer_blocks.0.attn1.to_q.weight".
    // Returns nullptr when the layer carries no LoRA.
    const LoraLayer* find(const std::string& engine_name) const;
    size_t count() const noexcept { return layers_.size(); }
    bool empty() const noexcept { return layers_.empty(); }
    // Iterate every loaded layer as (engine_name, LoraLayer).
    template <typename F> void for_each(F&& fn) const {
        for (const auto& kv : layers_) fn(kv.first, kv.second);
    }

private:
    SafetensorsFile file_;
    std::unordered_map<std::string, LoraLayer> layers_;
};

} // namespace ltx_strata