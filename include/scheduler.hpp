#pragma once
// ltx-strata :: scheduler.hpp — Step 5c: timestep embedders, adaLN expansion, rope PE build.
//
// Sources (verified against the installed comfy, 2026-12-25):
//   model.py:178-247   PixArtAlphaCombinedTimestepSizeEmbeddings + AdaLayerNormSingle
//                      (emb = TimestepEmbedding[linear_1 -> silu -> linear_2]; out = linear(silu(emb)))
//   diffusers get_timestep_embedding: sinusoidal 256 f32; flip_sin_to_cos -> [cos | sin]
//   av_model.py:24-84  CompressedTimestep (per-frame ada computed, then spatially replicated)
//   av_model.py:207-219 get_ada_values: table_slice + emb.reshape(B,T,rows,-1)[:, :, rows, :]
//                      — ONE bf16 add (single rounding), then unbind
//   model.py:573-592   compute_prompt_timestep: max over tokens -> single global [B,1,coeff*dim]
//   model.py:617-701   generate_freqs + freqs_cis_matrix; config frequencies_precision=float64
//                      -> numpy-f64 indices: idx[i] = f32(pow(10000, i/(I-1)) * pi/2), I = dim/(2*n_pos)
//   symmetric_patchifier.py: video coords = meshgrid(F,H,W) top-left corners x(8,32,32),
//                      causal_fix t=(p+1-8).clamp0 (int), then f32 x 1/frame_rate; middle grid
//                      (start+end)/2. Audio times: mel=i*4, causal (mel+1-4).clip0, sec=mel*160/16000.
//   av_model.py:755-846 timestep plumbing: video per-frame ts = sigma*1000 (N=F); audio ts =
//                      sigma*1000 (N=Ta); AV gates: max(a/v ts)*1000 * av_ca_factor(=1.0 per
//                      config); prompts: max(ts) -> single scalar. Uniform sigma => ALL embedders
//                      see the same input value (outputs differ by weights).

#include "arena.hpp"
#include "dit_block.hpp"  // WRef
#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ltx_strata {

// Geometry. patch_size=1 (hardcoded both patchifiers): every latent cell is a token.
struct SchedGeometry {
    size_t F = 16;           // latent frames (video)
    size_t H = 24, W = 16;   // latent cells per frame (pixel dims / 32)
    size_t Ta = 126;         // audio latent tokens (~25/s)
    float frame_rate = 24.0f;
    size_t Tv() const { return F * H * W; }
    size_t ppf() const { return H * W; }  // patches (tokens) per latent frame
};

// One AdaLayerNormSingle: 6 tensors, flat (out, in) buffers (declared (in,out) is a mislabel).
struct SingleW {
    WRef lin1_w, lin1_b, lin2_w, lin2_b, out_w, out_b;
    // 8d-3 LoRA deltas (resolve_single attaches by engine name; nullptr = no LoRA).
    const LoraLayer *lin1 = nullptr, *lin2 = nullptr, *lout = nullptr;
};

// Scratch for embedder GEMMs (caller-owned; sized by the arena scheduler in 5c-later).
struct SchedScratch {
    void* raw = nullptr;        // quantized weight staging (H2D before GPU dequant)
    uint16_t* wtile = nullptr;  // dequant weight tile
    uint16_t* btile = nullptr;  // dequant bias tile
    uint16_t* proj = nullptr;   // sinusoidal bf16 [N, 256]
    uint16_t* h1 = nullptr;     // linear_1 output [N, dim]
    uint16_t* lora_a = nullptr; // 8d-3: lazy LoRA merge staging (A tile, <= 384x4096)
    uint16_t* lora_b = nullptr; // 8d-3: lazy LoRA merge staging (B tile, <= 36864x384)
    size_t raw_bytes = 0, wtile_elems = 0, btile_elems = 0;
    size_t proj_elems = 0, h1_elems = 0;
};

// Resolve one embedder's 6 tensors by GGUF prefix (e.g. "adaln_single").
// dim = lin1 stored d1 (256 -> dim); coeff = out_w stored d1 / dim.
// `lora` (optional, 8d-3): attaches the embedder LoRA deltas by engine name.
ErrorCode resolve_single(GGUFFile& g, const char* prefix, SingleW& w, size_t& dim, size_t& coeff,
                         const LoraModel* lora = nullptr);

// AdaLayerNormSingle.forward chain (model.py:237-247):
//   proj = sinusoidal_256(t_scaled) f32 -> bf16 (device cos/sin/expf, torch parity)
//   emb  = lin2( silu( lin1(proj) ) )   [N, dim]     (TimestepEmbedding, act = silu)
//   out  = linear( silu(emb) )          [N, coeff*dim]
// t_scaled [N] f32 = timestep * timestep_scale_multiplier (caller pre-scales; uniform-sigma
// workflows feed the same scalar to all 8 embedders — interface stays general).
ErrorCode adaln_single_run(const SingleW& w, size_t dim, size_t coeff,
                           const float* t_scaled, size_t N,
                           uint16_t* emb, uint16_t* out, SchedScratch& sc);

// Per-token ada expansion (get_ada_values + CompressedTimestep):
//   out[t, d] = bf16( f32(table[C*dim + d]) + f32(emb[(t/ppf)*(emb_rows*dim) + E*dim + d]) )
// table: bf16 tile of the GGUF table in (rows, dim) ROW-MAJOR raw order (GGUF declares
// (dim, rows) but data is the original (rows, dim) layout — prod loader reshapes raw, no transpose);
// C = logical row index; E = emb feature row (aligned with C except table[4:] gates with a
// coeff-1 emb: C=4, E=0); emb [F, emb_rows*dim] per-frame (ppf>1) or per-token (ppf=1).
void ada_expand_bf16_gpu(const uint16_t* emb, const uint16_t* table, uint16_t* out,
                         size_t C, size_t E, size_t dim, size_t tbl_rows, size_t emb_rows,
                         size_t ppf, size_t T);

// ---- rope PE build (once per clip; host freqs -> device cos/sin matrices) ----
// Host freqs are f32 and bit-parity with torch (all-IEEE ops; indices via the numpy-f64 path).
// Device finalize uses cosf/sinf = torch CUDA functions -> bf16 matrices bit-exact.
// Video self:  N=Tv, max_pos [20,2048,2048], dim 4096 (I=682, n_pos=3), pad 2, H=32 -> p=64.
// Audio self:  N=Ta, max_pos [20], dim 2048 (I=1024, n_pos=1), pad 0, H=32 -> p=32.
// AV cross v:  N=Tv, video TIME channel only (post causal_fix x 1/fps), max_pos [20], dim 2048.
// AV cross a:  identical params to audio self — caller may alias the buffer.
ErrorCode pe_build_video(const SchedGeometry& g, uint16_t** out);
ErrorCode pe_build_audio(const SchedGeometry& g, uint16_t** out);
ErrorCode pe_build_cross_video(const SchedGeometry& g, uint16_t** out);

// Host freqs builders (freqs [N, F_real] f32 row-major) — also the gate's dump surface.
void pe_freqs_video_host(const SchedGeometry& g, std::vector<float>& freqs, size_t& F_real);
void pe_freqs_audio_host(const SchedGeometry& g, std::vector<float>& freqs, size_t& F_real);
void pe_freqs_cross_video_host(const SchedGeometry& g, std::vector<float>& freqs, size_t& F_real);
// freq_indices: numpy-f64 path (generate_freq_grid_np): f32(pow(10000, i/(I-1)) * pi/2).
void freq_indices(size_t I, std::vector<float>& idx);
// Shared finalize: host freqs -> device matrices [N*H, p, 2, 2] bf16 (cudaMalloc'd).
ErrorCode pe_finalize(const float* freqs, size_t N, size_t F_real, size_t pad, size_t H, uint16_t** out);

} // namespace ltx_strata