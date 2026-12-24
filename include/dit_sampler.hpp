#pragma once
// ============================================================================
// dit_sampler.hpp — Step 7c-2: production sampler noise + RF flow step.
//
// Noise provenance (traced 2026-12-24):
//  * Per-step noise: comfy k_diffusion default_noise_sampler ->
//      torch.Generator(cuda).manual_seed(42); per step
//      torch.randn(212736, f32, cuda, generator=g).
//    torch CUDA path (aten/src/ATen/native/cuda/DistributionTemplates.h):
//      curand Philox4_32_10; per thread: curand_init(seed, subseq=gtid, offset)
//      + curand_normal4; grid-stride unroll=4, block=256,
//      grid.x = min(SMs*(maxThrPerSM/256), ceil(numel/256));
//      counter_offset = ((numel-1)/(256*grid.x*4)+1)*4; draw k uses
//      offset = k*counter_offset (philox_cuda_state advance).
//    Transform for randn(0,1) is identity (rand*1+0).
//  * Initial noise: CPU MT19937 — see dit_rng.hpp (bit-exact, verified).
//
// Flow step: sample_euler_ancestral_RF (sampling.py:242; the RF variant runs
// because LTX model_sampling is a CONST subclass). s_noise = 1.0 * noise_scale
// (noise_scale = 1.0 default for LTX). x ** 0.5 dispatches to sqrt in torch
// (PowKernel.cu special-case) -> sqrtf is the matching op. All f32, IEEE
// deterministically rounded -> host/device identical.
// ============================================================================
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

// counter_offset for torch's calc_execution_policy (device-queried grid).
uint64_t ltx_noise_counter_offset(size_t numel);

// One torch-CUDA-randn draw into out_dev (f32 [numel]).
// draw_index k -> generator offset k * counter_offset. seed = 42 in production.
int ltx_noise_cuda(float* out_dev, size_t numel, uint64_t seed, uint64_t draw_index);

// RF euler-ancestral step (in-place x), torch op order, eta/s_noise scalars:
//   downstep_ratio = 1 + (sig_next/sig - 1)*eta
//   sigma_down     = sig_next * downstep_ratio
//   alpha_ip1      = 1 - sig_next;  alpha_down = 1 - sigma_down
//   rc             = sqrt(sig_next^2 - (sigma_down^2*alpha_ip1^2)/alpha_down^2)
//   ratio          = sigma_down / sig
//   x              = ratio*x + (1-ratio)*x0
//   x              = (alpha_ip1/alpha_down)*x + noise*s_noise*rc
int ltx_rf_step(float* x_dev, const float* x0_dev, const float* noise_dev,
                float sig, float sig_next, float eta, float s_noise, size_t n);

// Host-side f32 helpers (IEEE-identical to device elementwise ops):
// x0 = x - v*sigma (CONST.calculate_denoised), v promoted from bf16.
void ltx_denoise_f32(const float* x, const uint16_t* v_bf16, float sigma,
                     float* x0, size_t n);

}  // namespace ltx_strata