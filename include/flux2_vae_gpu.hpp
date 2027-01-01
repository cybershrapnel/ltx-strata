#pragma once
// flux2_vae_gpu.hpp — FLUX.2 Klein VAE decode on GPU (S6-3).
//
// Same contract as the S4-gated CPU port (flux2_vae.cpp):
//   latent fp32 [128,Hl,Hl] -> raw decoder out fp32 [3,16Hl,16Hl] NCHW.
// Pipeline mirrored exactly: bn de-norm (host, f32) -> pixel_shuffle r=2 ->
// post_quant_conv 1x1 -> conv_in 3x3 32->512 -> mid (2 resnets + single-head
// attn) -> up_blocks.0..3 (12 resnets, 3 nearest-x2+conv3x3 upsamplers) ->
// norm_out GN(32,128,1e-6,affine) -> SiLU -> conv_out 3x3 128->3.
//
// Numerics: bf16 activations + f32-accumulate cuBLASLt gemm. Conv bias is
// FOLDED into the weights (im2col emits a ones tail row; W' = [w | bias],
// K' = K+1) — bias joins the f32 accumulation for ONE bf16 rounding, exactly
// like the CPU port's bias-first accumulation. VAE weights are F32 on disk
// (336 MB total) -> bf16 device-resident at load (no streaming needed).
// Peak VRAM ~7 GB at 1024^2 (dominated by the attention score matrix and the
// im2col buffer); smaller cards fall back to the CPU port gracefully.

#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ltx_strata {

struct Flux2VaeGpuRS {
    int cin = 0, cout = 0;
    const uint16_t *n1w = nullptr, *n1b = nullptr;
    const uint16_t *c1w = nullptr;   // [cout, cin*9+1] bias-folded
    const uint16_t *n2w = nullptr, *n2b = nullptr;
    const uint16_t *c2w = nullptr;   // [cout, cout*9+1] bias-folded
    const uint16_t *scw = nullptr;   // [cout, cin+1] bias-folded (null when cin==cout)
    bool has_sc = false;
};

struct Flux2VaeGpuUS {
    int c = 0;
    const uint16_t *w = nullptr;     // [c, c*9+1] bias-folded
};

struct Flux2VaeGpuWeights {
    std::vector<float> bn_mean, bn_var;             // host f32 (de-norm)
    const uint16_t *pqc_w = nullptr;                // [32, 33] folded
    const uint16_t *cin_w = nullptr;                // [512, 289] folded
    const uint16_t *cout_w = nullptr;               // [3, 1153] folded (f32-out gemm)
    const uint16_t *normout_w = nullptr, *normout_b = nullptr;  // [128] GN affine
    const uint16_t *m_gnw = nullptr, *m_gnb = nullptr;          // [512]
    const uint16_t *m_qw = nullptr, *m_kw = nullptr, *m_vw = nullptr, *m_pw = nullptr; // [512,513] folded
    std::vector<Flux2VaeGpuRS> mid_res;             // 2 (512->512)
    std::vector<Flux2VaeGpuUS> up_us;               // 3
    std::vector<Flux2VaeGpuRS> up_res;              // 12 (ub*3+rb)
    std::vector<void*> dev_bufs;                    // all device allocations
};

// CUDA availability probe (device count + context init). Cheap, cached.
bool flux2_vae_gpu_available();

// F32->bf16 convert + bias folding + device upload. `st` must outlive `w`
// only for the call (weights are copied to the device).
bool flux2_vae_gpu_load(SafetensorsFile& st, Flux2VaeGpuWeights& w, std::string* err);

// Free all device allocations (safe to call twice).
void flux2_vae_gpu_free(Flux2VaeGpuWeights& w);

// Forward: lat fp32 [128*Hl*Hl] -> raw fp32 [3*(16Hl)*(16Hl)] NCHW (resized here).
bool flux2_vae_gpu_forward(const Flux2VaeGpuWeights& w, const float* lat, int Hl,
                           std::vector<float>& raw);

// CLI-side GPU attempt mirroring --flux2-vae's argv + input validations.
// Returns 0 = done (raw written), 1 = fall back to the CPU port (printed),
// 2 = hard refusal (bad inputs — same messages as CPU).
int flux2_vae_gpu_try_cli(int argc, char** argv);

} // namespace ltx_strata