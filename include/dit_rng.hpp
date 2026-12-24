#pragma once
// ============================================================================
// dit_rng.hpp — bit-exact reproduction of the production sampler noise.
//
// Production noise provenance (traced 2026-12-24):
//  * Initial noise: comfy.sample.prepare_noise -> torch.manual_seed(42) ->
//    torch.randn(size, f32, device="cpu", generator=cpu_gen) -> .to(bf16).
//    Video (196608 elems) drawn first, then audio (16128), SAME generator.
//    CPU path = MT19937 (init_genrand) + uniform_real (low-24 bits) +
//    NormalFill16 (AVX2 cephes log256_ps/sincos256_ps path, size>=16).
//    VERIFIED BIT-EXACT vs torch 2.12.1 (build/rngref/cpu_small42.f32).
//  * Per-step noise: k_diffusion default_noise_sampler ->
//    torch.Generator(cuda).manual_seed(42); per step torch.randn(212736, f32,
//    cuda, generator=g). CUDA path = cuRAND Philox4_32_10:
//    curand_init(42, subseq=threadIdx_global, offset=k*counter_offset) +
//    curand_normal4, grid-stride unroll=4, block=256,
//    grid = min(SMs * (maxThrPerSM/256), ceil(numel/256)).
// ============================================================================
#include <cstdint>
#include <cstddef>

namespace ltx {

// ---------------------------------------------------------------- MT19937 --
struct MtState {
    uint32_t mt[624];
    int idx;
};

void mt_seed(MtState& s, uint32_t seed);   // init_genrand seeding
uint32_t mt_next(MtState& s);              // twist on exhaustion, temper output

// bf16 helpers (RNE; shared with the sampler replay).
uint16_t f32_to_bf16_rne(float v);
float bf16_to_f32_bits(uint16_t b);

// ------------------------------------------------------- torch CPU randn ---
// In-place Box-Muller on 16 floats (torch NormalFill16, AVX2 cephes path):
//   u1 = 1 - data[j], u2 = data[j+8]
//   r  = sqrtf(-2 * log256(u1)); theta = f32(2pi) * u2
//   out[j] = r*cos(theta); out[j+8] = r*sin(theta)
void normal_fill16(float* data);

// Generate n (multiple of 16) torch-CPU-randn-equivalent f32 values into out,
// continuing the MT stream. Returns nothing; advances s.
void torch_cpu_randn_f32(MtState& s, float* out, size_t n);

// Full initial-noise generation for the LTX AV workflow (seed 42):
//   video: 196608 f32 -> bf16 (RNE) into out_v  (196608 uint16)
//   audio:  16128 f32 -> bf16 (RNE) into out_a  (16128 uint16)
// Single shared MT generator, video first.
void initial_noise_bf16(uint16_t* out_v, uint16_t* out_a, uint32_t seed);

// Same, but produces the packed f32 x_init layout used by the sampler:
//   x[i]        = v_randn[i]   for i < 196608   (RAW f32 — the empty AV latent
//   x[196608+j] = a_randn[j]            is f32, so prepare_noise's .to(dtype)
//                                       is a no-op; no bf16 rounding at the
//                                       sampler level — verified bit-exact vs
//                                       the production traj_c0_x_in dump)
void initial_noise_packed_f32(float* x_init, uint32_t seed);

// Generalized: draw nv video randn values then na audio randn values from ONE
// shared MT generator (seed), packing [video|audio] f32 into x_init. Used for
// the refine stage, whose nested AV latent is video 786432 + audio 16128
// (base is 196608 + 16128). Mirrors comfy prepare_noise's per-stream draw on a
// single torch.manual_seed(seed) generator, video stream first.
void initial_noise_packed_f32_sz(float* x_init, size_t nv, size_t na, uint32_t seed);

} // namespace ltx