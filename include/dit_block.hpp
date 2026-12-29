#pragma once
// ltx-strata :: dit_block.hpp — DiT block-forward contract (Step 5b assembly).
// Source of truth: DIT_ARCHITECTURE.md §§2-5 (= comfy/ldm/lightricks/av_model.py
// BasicAVTransformerBlock + lightricks CrossAttention + lightricks FeedForward (model.py:316:
// Linear+gelu_tanh+Linear — NOT attention.py's GEGLU; the glu=True kwarg is ignored).
//
// DESIGN RULES (production parity — every kernel already gated against these):
//  1. Residuals vx/ax are BF16, updated IN PLACE with torch-per-op rounding:
//       addcmul_(x, out, gate): x = bf16(f32(x) + f32(gate)*f32(out))   [one rounding]
//       add_(x, y):             x = bf16(f32(x) + f32(y))
//  2. GEMM dtype policy:
//       - Linear projections (q/k/v/out, gate_logits, ff): bf16 x bf16 -> BF16 store with
//         bias in the cuBLASLt epilogue (f32 acc + bias -> ONE rounding; torch addmm semantics)
//         => gemm_bf16_bias_bf16out (gated vs torch F.linear, 99.7-99.9% bit-exact).
//       - QK^T scores: f32 out (flash semantics); softmax f32; P bf16; PV f32 acc -> bf16 store.
//  3. Weights are NEVER resident: dequant per-GEMM into slot_compute tiles; 5c streams
//     block N+1 (slot_prefetch) while block N computes (slot_compute).
//  4. GGUF 2D flat buffers are in the ORIGINAL torch-Linear (out, in) row-major order —
//     the declared (in, out) shape is a converter mislabel (verified vs prod ca_* dumps
//     2026-12-23): prod F.linear(x, flat_as_(out,in)) = x @ flat.T. Use
//     gemm_bf16_bias_bf16out_bt with B = flat (N=out, K=in); tables: GGUF declares
//     [dim, rows] but the raw data buffer is the ORIGINAL [rows, dim] layout
//     (prod loader reshapes raw, no transpose)
//     -> logical row r = contiguous dim slice at data[r*dim .. r*dim+dim)
//  5. Sub-op order per block (av_model.py forward, inference path):
//       video: rms_adaln(msa) -> self-attn(rope q/k, gate) -> gated residual
//              -> text x-attn (adaLN Q rows 6-8, ctx modulated by prompt tables) -> residual
//       audio: mirror
//       AV-CA: ax_norm3 = rms_norm(ax) plain; a2v (q=video rms_adaln'd, kv=audio modulated)
//              -> gated residual (video gate row 4); v2a mirror (audio gate row 4)
//       FF: rms_adaln(mlp rows 3-4) -> net.0.proj(+bias) -> gelu_tanh -> net.2(+bias)
//           -> gated residual (row 5). [LTX FeedForward = plain MLP, tanh-approx gelu]
//       NOTE audio-side plain-rms paths use per-op bf16 rounding EXCEPT video rms_adaln
//       which uses the ck DISPATCH fused chain (kernels.cu k_rms_adaln).
//  6. LoRA (Step 8d-4): every linear may carry a LoraLayer (resolved by engine name in
//     resolve_block_weights). When present, linear() merges delta = scale * B@A into the
//     dequantized weight tile (gemm_bf16_lora_merge, C6 two-pass: bf16 delta then residual
//     add — production calculate_weight formula, bit-exact) BEFORE the main GEMM.
//     nullptr => no LoRA (default paths).

#include "arena.hpp"
#include "gguf.hpp"
#include "lora.hpp"

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

// One raw weight reference into the mmap'd GGUF (no copy; quant type per tensor).
struct WRef {
    const uint8_t* data = nullptr;  // tensor bytes (file order)
    uint32_t type = 0;              // GGML type: F32=0? see gguf.hpp (F32/BF16/Q4_K/Q5_K/Q6_K)
    int64_t d0 = 0, d1 = 0;         // stored dims (d1 unused for 1D)
    int ndim = 1;
    bool valid() const { return data != nullptr && d0 > 0; }
    size_t numel() const { return (size_t)d0 * (ndim > 1 ? (size_t)d1 : 1); }
};

// One CrossAttention weight set (model.py:427; bias=true everywhere; gates optional).
struct AttnW {
    WRef q, k, v, out;        // flat (out, in) — gemm _bt
    WRef qb, kb, vb, outb;    // biases [out]
    WRef qn, kn;              // q_norm/k_norm [inner] F32 (FULL-dim rms, eps 1e-5)
    WRef gw, gb;              // to_gate_logits stored (in, heads) + bias [heads]
    // Step 8d LoRA deltas (keyed by engine name; nullptr = layer carries no LoRA).
    const LoraLayer *lq = nullptr, *lk = nullptr, *lv = nullptr, *lout = nullptr, *lgw = nullptr;
};

struct FFW {                  // LTX MLP (model.py:316): net.0.proj stored (in, 4*dim);
    WRef p1, b1, p2, b2;      // net.2 stored (4*dim, out); gelu_tanh between; biases [out]
    const LoraLayer *lp1 = nullptr, *lp2 = nullptr;  // Step 8d LoRA (net.0.proj / net.2)
};

struct DitBlockW {
    AttnW v_self, v_text;     // video self (32x128), video text cross (ctx 4096)
    AttnW a_self, a_text;     // audio self (32x64), audio text cross (ctx 2048)
    AttnW a2v, v2a;           // AV cross: q video 4096->2048 / q audio 2048, kv mirrored
    FFW v_ff, a_ff;
    // adaLN tables — raw buffer in [rows, dim] order (GGUF declares [dim, rows]; data is NOT
    // transposed — see kernels.hpp); logical rows:
    //  v_tbl/a_tbl  [4096|2048, 9]: 0 shift_msa 1 scale_msa 2 gate_msa 3 shift_mlp
    //                               4 scale_mlp 5 gate_mlp 6 shift_q 7 scale_q 8 gate_x
    //  v_ptbl/a_ptbl [dim, 2]:      0 shift_kv 1 scale_kv (text-ctx modulation)
    //  v_a2v/a_a2v  [dim, 5]:       0 a2v_scale 1 a2v_shift 2 v2a_scale 3 v2a_shift 4 gate
    WRef v_tbl, a_tbl, v_ptbl, a_ptbl, v_a2v, a_a2v;
};

// Per-token ada values (bf16 [T, dim] each), precomputed by the scheduler (5c) from
// timestep embedders + CompressedTimestep expansion (per-frame video, spatially expanded).
struct AdaStream {
    const uint16_t *shift_msa, *scale_msa, *gate_msa;
    const uint16_t *shift_mlp, *scale_mlp, *gate_mlp;
    const uint16_t *shift_q, *scale_q, *gate_x;
    const uint16_t *ctx_shift, *ctx_scale;  // prompt-table KV modulation [Tp, dim]
};

struct DitAda {
    AdaStream v, a;
    // AV-CA per-token modulations (from *_a2v tables + cross timesteps):
    const uint16_t *v_a2v_scale, *v_a2v_shift, *v_a2v_gate;  // [Tv, 4096]
    const uint16_t *v_v2a_scale, *v_v2a_shift;               // [Tv, 4096]
    const uint16_t *a_a2v_scale, *a_a2v_shift, *a_a2v_gate;  // [Ta, 2048]
    const uint16_t *a_v2a_scale, *a_v2a_shift;               // [Ta, 2048]
};

// Rotation matrices (bf16 [R, p, 2, 2], R = B*T*heads, row-major; from §4 freqs build).
struct DitPos {
    const uint16_t *v_self;   // video 3D rope:  R=B*Tv*32, p=64
    const uint16_t *a_self;   // audio 1D rope:  R=B*Ta*32, p=32
    const uint16_t *v_cross;  // time-only video (÷fps, middle grid): R=B*Tv*32, p=32 (2048-dim geo)
    const uint16_t *a_cross;  // time-only audio: R=B*Ta*32, p=32
};

// Query-block size for attention: attn_call processes this many query rows at a time so the
// QK^T/softmax/PV scratch only needs qblock*Tkv instead of Tq*Tkv. Softmax + PV are strictly
// per-query-row (each row attends over ALL keys), so the per-row math is bit-identical - this
// is what lets D=30 refine attention fit on 12GB (scores/probs ~7.3GB -> ~0.9GB).
constexpr size_t LTX_ATTN_QBLOCK = 4096;

// In/out activations + scratch (all arena-resident; caller partitions slot_activations).
struct DitBlockAct {
    uint16_t* vx;             // bf16 [Tv, 4096] IN/OUT residual (in-place)
    uint16_t* ax;             // bf16 [Ta, 2048] IN/OUT residual (in-place)
    const uint16_t* vctx;     // text context bf16 [Tp_v, 4096] (read-only)
    const uint16_t* actx;     // text context bf16 [Tp_a, 2048] (read-only)
    uint16_t* work;           // generic bf16 scratch (projections/norms/gates)
    float* scores;            // f32 QK^T scratch (max Tq*Tkv over the 6 attn calls)
    uint16_t* probs;          // bf16 softmax P scratch
    void* raw = nullptr;      // raw quantized weight staging (H2D copy before GPU dequant)
    uint16_t* wtile = nullptr; // dequantized bf16 weight tile for the current GEMM
    uint16_t* btile = nullptr; // dequantized bf16 bias tile [N] (reuses raw staging)
    uint16_t* lora_a = nullptr; // Step 8d: bf16 staging lora_A tile (rank, in) for the merge
    uint16_t* lora_b = nullptr; // Step 8d: bf16 staging lora_B tile (out, rank)
    size_t work_elems = 0, scores_elems = 0, probs_elems = 0;
    size_t qblock = 0;         // attn query-block step (0 => no blocking); scores/probs sized qblock*Tv
    size_t raw_bytes = 0, wtile_elems = 0, btile_elems = 0;
    size_t lora_a_elems = 0, lora_b_elems = 0;
};

// Resolve the 86 tensors of transformer block `block` from an open GGUF by name.
// `lora` (optional, Step 8d): when non-null, each linear's LoraLayer is attached by
// engine name (nullptr stays for layers the LoRA does not target).
ErrorCode resolve_block_weights(GGUFFile& g, int block, DitBlockW& w, const LoraModel* lora = nullptr);

// Execute one transformer block in-place. Returns ErrorCode (OK / ERR_ARENA_EXHAUSTED /
// ERR_CUDA_OOM / ERR_ARG...). Gate: 5d compares per-substep dumps vs patched ComfyUI.
// block_idx (8d-12, default -1): tags LTX5D_STAGES dumps with ".b<N>" so per-block
// activations don't overwrite; passed by dit_blocks_forward each iteration.
ErrorCode dit_block_forward(const DitBlockW& w, DitBlockAct& act, const DitAda& ada,
                            const DitPos& pos, size_t Tv, size_t Ta, size_t Tp_v, size_t Tp_a,
                            int block_idx = -1);

} // namespace ltx_strata