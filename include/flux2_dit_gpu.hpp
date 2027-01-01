#pragma once
// flux2_dit_gpu.hpp — FLUX.2 Klein DiT forward on GPU (S6-2).
//
// Same contract as the S3-gated CPU port (flux2_dit.cpp):
//   latent [128,H,W] fp32 + embeddings [T,7680] fp32 + raw sigma
//   -> vpred [N,128] fp32 token-major.
// Numerics class: bf16 activations + f32-accumulate cuBLASLt gemm (same class
// as S6-1 TE and the gemma ports); the CONDITIONING path (timestep embedding,
// global modulation, final adaLN) runs on the CPU from f32-upcast weight
// slices — bit-identical vec/mod chunks vs the CPU port, zero added noise.
// RoPE angles are built host-side with the CPU port's exact fp64 formula.
//
// Weight strategy: plain BF16 zero-copy refs into the mapped safetensors file,
// streamed per-linear through a 176 MB device ring (peak VRAM ~1.6 GB at
// 1024^2 incl. activations; no per-linear malloc churn).

#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ltx_strata {

struct Flux2DitGpuLinear {
    const uint16_t* w = nullptr;   // [out, in] bf16 row-major, zero-copy ref
    int out = 0, in = 0;
};

struct Flux2DitGpuWeights {
    Flux2DitGpuLinear img_in, txt_in, fin_lin;
    std::vector<Flux2DitGpuLinear> d_qkv, d_proj, d_mlp0, d_mlp2; // index i*2+s (s: 0=img,1=txt)
    std::vector<const uint16_t*> d_qn, d_kn;                      // [128] each, same index order
    std::vector<Flux2DitGpuLinear> s_lin1, s_lin2;                // [27648,3072], [3072,12288]
    std::vector<const uint16_t*> s_qn, s_kn;                      // [128] each
    int n_dbl = 0, n_sgl = 0;
    // CPU-side f32 upcasts of the M=1 conditioning weights (bit-exact vs CPU port):
    std::vector<float> t_in_f, t_out_f, mod_img_f, mod_txt_f, mod_sgl_f, fin_ada_f;
};

// CUDA availability probe (device count + context init). Cheap, cached.
bool flux2_dit_gpu_available();

// Zero-copy load + shape/dtype validation + conditioning-slice upcast.
// `st` (the mapped file) must outlive `w`.
bool flux2_dit_gpu_load(SafetensorsFile& st, Flux2DitGpuWeights& w, std::string* err);

// Forward: lat [128*H*W] fp32 channel-first, emb [T*7680] fp32, raw sigma
// -> vpred [N*128] fp32 token-major (host buffer, resized here).
bool flux2_dit_gpu_forward(const Flux2DitGpuWeights& w, const float* lat, int H, int W,
                           const float* emb, int T, double sigma, std::vector<float>& vpred);

// CLI-side GPU attempt mirroring --flux2-dit's argv + input validations.
// Returns 0 = done (vpred written), 1 = fall back to the CPU port (GPU
// failure, printed), 2 = hard refusal (bad inputs — same messages as CPU).
int flux2_dit_gpu_try_cli(int argc, char** argv);

} // namespace ltx_strata