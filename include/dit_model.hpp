#pragma once
// ltx-strata :: dit_model.hpp — Step 7a: the full DiT forward = the 48x transformer-block loop.
// Source of truth: DIT_ARCHITECTURE.md §9.1 (av_model.py _process_transformer_blocks:914).
//
// This module runs the 48 BasicAVTransformerBlock forwards IN PLACE on patchified tokens
// (vx [Tv,4096], ax [Ta,2048]) — the block forward itself (dit_block_forward) is built + 5d-gated.
// Per block we: (1) resolve the 86 GGUF tensors, (2) H2D+dequant the 6 adaLN tables, (3) expand the
// per-token ada coefficients from the SHARED timestep embeddings + this block's tables, (4) run the
// block. Patchify/unpatchify + the output adaLN/proj_out live in the latent<->latent wrapper (7c+).
//
// ada buffer layout (mirrors the 5d act test):
//   ada_v = [ 9 video msa rows (Tv*4096) | 2 video prompt rows (Tp_v*4096) | 5 av-ca video rows (Tv*4096) ]
//   ada_a = [ 9 audio msa rows (Ta*2048) | 2 audio prompt rows (Tp_a*2048) | 5 av-ca audio rows (Ta*2048) ]
#include "dit_block.hpp"
#include "gguf.hpp"

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

// One timestep-embedding group: device buffer + the two expansion scalars the scheduler derives
// from the embedding shape (emb_rows = shape[2]/dim, ppf = n_tokens/shape[1]).
struct DitAdaEmb {
    const uint16_t* emb = nullptr;
    size_t emb_rows = 0;
    size_t ppf = 0;
};

// Shared (across blocks) inputs to the 48-block loop. All device buffers, caller-owned.
struct DitModelCtx {
    const uint16_t* vctx = nullptr;   // text context video  [Tp_v, 4096]
    const uint16_t* actx = nullptr;   // text context audio  [Tp_a, 2048]
    DitAdaEmb v_t, a_t;               // msa embeddings (9 rows; v dim 4096, a dim 2048)
    DitAdaEmb v_pt, a_pt;             // prompt embeddings (2 rows)
    DitAdaEmb av_sv, av_a2v;          // av-ca video scale-shift (rows 0-3) + a2v gate (row 4)
    DitAdaEmb av_ss, av_v2a;          // av-ca audio scale-shift (rows 0-3) + v2a gate (row 4)
    const uint16_t* v_pe = nullptr;    // video self rope   [Tv*32, 64, 2, 2]
    const uint16_t* a_pe = nullptr;    // audio self rope   [Ta*32, 32, 2, 2]
    const uint16_t* v_cross_pe = nullptr;  // av-cross video time-only rope
    const uint16_t* a_cross_pe = nullptr;  // av-cross audio time-only rope
};

// Caller-owned scratch (alloc/free via the helpers below). Reused across all 48 blocks + all
// sampling steps (the ada + table buffers are overwritten per block).
struct DitModelScratch {
    DitBlockAct act;                 // block activations + GEMM/attention scratch
    uint16_t* ada_v = nullptr;
    uint16_t* ada_a = nullptr;
    uint16_t* t_v = nullptr;         // dequantized bf16 adaLN tables (raw [rows, dim] order)
    uint16_t* t_a = nullptr;
    uint16_t* t_vpt = nullptr;
    uint16_t* t_aptp = nullptr;
    uint16_t* t_vav = nullptr;
    uint16_t* t_aav = nullptr;
    void* raw_stage = nullptr;       // H2D staging for one quantized/F32 table
    size_t raw_stage_bytes = 0;
};

// qblock_ovr > 0 overrides the engine's attention query-block size (Pro knob:
// smaller = less scores/probs VRAM, more gemm batches; 0 = LTX_ATTN_QBLOCK).
ErrorCode dit_model_scratch_alloc(size_t Tv, size_t Ta, size_t Tp_v, size_t Tp_a, DitModelScratch& sc, size_t qblock_ovr = 0);
void dit_model_scratch_free(DitModelScratch& sc);

// Run `n_blocks` (default 48) transformer blocks in-place on act.vx/act.ax. The caller must have
// H2D'd ctx + the act residual/context buffers and filled sc (via dit_model_scratch_alloc) +
// called lt_init_workspace. `lora` (optional, Step 8d): when non-null the per-block linears
// carry their distilled-LoRA deltas (merged into the dequantized wt ile tiles).
// Returns ErrorCode (OK / ERR_ARENA_EXHAUSTED / ERR_CUDA_OOM / ERR_ARG).
ErrorCode dit_blocks_forward(GGUFFile& g, const DitModelCtx& ctx, DitModelScratch& sc,
                             size_t Tv, size_t Ta, size_t Tp_v, size_t Tp_a, int n_blocks = 48,
                             const LoraModel* lora = nullptr);

} // namespace ltx_strata