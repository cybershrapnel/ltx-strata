// ltx-strata :: dit_model.cpp — Step 7a: the full DiT forward = the 48x transformer-block loop.
// See include/dit_model.hpp + DIT_ARCHITECTURE.md §9.1. Per block: resolve 86 GGUF tensors,
// H2D+dequant the 6 adaLN tables, expand per-token ada from the shared timestep embeddings +
// this block's tables, run dit_block_forward (built + 5d-gated). Mirrors the 5d act test,
// generalized block 0 -> 47.
#include "dit_model.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace ltx_strata {

namespace {
constexpr size_t VD = 4096, AD = 2048;

// H2D one GGUF tensor's raw bytes + dequant to bf16 into dst (tables are F32 -> bf16, RNE).
bool load_table(GGUFFile& g, const char* name, uint16_t* dst, void* raw_stage, size_t raw_stage_bytes) {
    const GGUFTensorInfo* t = g.find_tensor(name);
    if (!t) { std::fprintf(stderr, "dit_model: table missing %s\n", name); return false; }
    size_t ne = (size_t)t->dims[0];
    for (size_t k = 1; k < t->dims.size(); ++k) ne *= (size_t)t->dims[k];
    size_t nb = gguf_quant_total_bytes(t->type, ne);
    if (nb == 0) nb = gguf_item_size(t->type) * ne;
    if (nb > raw_stage_bytes) { std::fprintf(stderr, "dit_model: raw stage too small for %s\n", name); return false; }
    if (cudaMemcpy(raw_stage, g.tensor_data(*t), nb, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    dequant_gguf_gpu(raw_stage, t->type, ne, dst, true);
    return true;
}

bool dm(void** p, size_t bytes) { return cudaMalloc(p, bytes) == cudaSuccess; }
} // namespace

ErrorCode dit_model_scratch_alloc(size_t Tv, size_t Ta, size_t Tp_v, size_t Tp_a, DitModelScratch& sc, size_t qblock_ovr) {
    const size_t sv = Tv * VD, sa = Ta * AD, scv = Tp_v * VD, sca = Tp_a * AD;
    if (!dm((void**)&sc.ada_v, (14 * sv + 2 * scv) * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&sc.ada_a, (14 * sa + 2 * sca) * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&sc.t_v, 9 * VD * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&sc.t_a, 9 * AD * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&sc.t_vpt, 2 * VD * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&sc.t_aptp, 2 * AD * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&sc.t_vav, 5 * VD * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&sc.t_aav, 5 * AD * 2)) return ErrorCode::ERR_CUDA_OOM;
    sc.raw_stage_bytes = 1u << 20;
    if (!dm(&sc.raw_stage, sc.raw_stage_bytes)) return ErrorCode::ERR_CUDA_OOM;
    // block activation + GEMM/attention scratch (same sizing as the 5d act test)
    DitBlockAct& act = sc.act;
    const size_t work_n = Tv * 32768 + Tp_v * VD + (1u << 20);
    // Query-blocked attention: scores/probs only need qblk*Tv (max Tkv=Tv, video self-attn),
    // not Tv*Tv. At D=30 (Tv=34944): 143M elems (scores 573MB + probs 286MB) vs 1221M (7.3GB).
    const size_t qblk_want = qblock_ovr > 0 ? qblock_ovr : LTX_ATTN_QBLOCK;
    const size_t qblk = qblk_want < Tv ? qblk_want : Tv;
    const size_t scores_n = qblk * Tv;
    const size_t raw_n = 64u * 1024 * 1024, wtile_n = 16384 * VD, btile_n = 32768;
    if (!dm((void**)&act.work, work_n * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&act.scores, scores_n * 4)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&act.probs, scores_n * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm(&act.raw, raw_n)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&act.wtile, wtile_n * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&act.btile, btile_n * 2)) return ErrorCode::ERR_CUDA_OOM;
    // 8d LoRA merge staging. Dynamic-rank LoRA: measured max over the 1632 block layers of
    // ltx-2.3-22b-distilled (rank p99=219, max=230): B = 16384x224 = 3,670,016 elems,
    // A = 200x16384 = 3,276,800 elems. 8M-elem buffers (16 MB each) cover rank<=512 at
    // N=16384; the arena check in linear() fails loudly (never corrupts) if exceeded.
    const size_t lora_n = 8ull * 1024 * 1024;
    if (!dm((void**)&act.lora_a, lora_n * 2)) return ErrorCode::ERR_CUDA_OOM;
    if (!dm((void**)&act.lora_b, lora_n * 2)) return ErrorCode::ERR_CUDA_OOM;
    act.work_elems = work_n; act.scores_elems = scores_n; act.probs_elems = scores_n;
    act.qblock = qblk;
    act.raw_bytes = raw_n; act.wtile_elems = wtile_n; act.btile_elems = btile_n;
    act.lora_a_elems = lora_n; act.lora_b_elems = lora_n;
    return ErrorCode::OK;
}

void dit_model_scratch_free(DitModelScratch& sc) {
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(sc.ada_v); fr(sc.ada_a); fr(sc.t_v); fr(sc.t_a); fr(sc.t_vpt); fr(sc.t_aptp);
    fr(sc.t_vav); fr(sc.t_aav); fr(sc.raw_stage);
    DitBlockAct& act = sc.act;
    fr(act.work); fr(act.scores); fr(act.probs); fr(act.raw); fr(act.wtile); fr(act.btile);
    fr(act.lora_a); fr(act.lora_b);
    sc = DitModelScratch{};
}

ErrorCode dit_blocks_forward(GGUFFile& g, const DitModelCtx& ctx, DitModelScratch& sc,
                             size_t Tv, size_t Ta, size_t Tp_v, size_t Tp_a, int n_blocks,
                             const LoraModel* lora) {
    DitBlockAct& act = sc.act;
    const size_t sv = Tv * VD, sa = Ta * AD, scv = Tp_v * VD, sca = Tp_a * AD;
    for (int i = 0; i < n_blocks; ++i) {
        DitBlockW w;
        if (resolve_block_weights(g, i, w, lora) != ErrorCode::OK) {
            std::fprintf(stderr, "dit_model: resolve_block_weights(%d) FAIL\n", i);
            return ErrorCode::ERR_IO_FAILED;
        }
        char nm[160];
        auto tbl = [&](const char* suffix, uint16_t* dst) -> bool {
            std::snprintf(nm, sizeof nm, "transformer_blocks.%d.%s", i, suffix);
            return load_table(g, nm, dst, sc.raw_stage, sc.raw_stage_bytes);
        };
        if (!tbl("scale_shift_table", sc.t_v)) return ErrorCode::ERR_IO_FAILED;
        if (!tbl("audio_scale_shift_table", sc.t_a)) return ErrorCode::ERR_IO_FAILED;
        if (!tbl("prompt_scale_shift_table", sc.t_vpt)) return ErrorCode::ERR_IO_FAILED;
        if (!tbl("audio_prompt_scale_shift_table", sc.t_aptp)) return ErrorCode::ERR_IO_FAILED;
        if (!tbl("scale_shift_table_a2v_ca_video", sc.t_vav)) return ErrorCode::ERR_IO_FAILED;
        if (!tbl("scale_shift_table_a2v_ca_audio", sc.t_aav)) return ErrorCode::ERR_IO_FAILED;

        // ---- per-block ada expansion (shared embeddings + this block's tables) ----
        uint16_t* vs = sc.ada_v;  uint16_t* vc = vs + 9 * sv;  uint16_t* va = vc + 2 * scv;
        uint16_t* as_ = sc.ada_a; uint16_t* ac = as_ + 9 * sa; uint16_t* aa = ac + 2 * sca;
        for (size_t C = 0; C < 9; ++C)
            ada_expand_bf16_gpu(ctx.v_t.emb, sc.t_v, vs + C * sv, C, C, VD, 9, ctx.v_t.emb_rows, ctx.v_t.ppf, Tv);
        ada_expand_bf16_gpu(ctx.v_pt.emb, sc.t_vpt, vc + 0 * scv, 0, 0, VD, 2, ctx.v_pt.emb_rows, ctx.v_pt.ppf, Tp_v);
        ada_expand_bf16_gpu(ctx.v_pt.emb, sc.t_vpt, vc + 1 * scv, 1, 1, VD, 2, ctx.v_pt.emb_rows, ctx.v_pt.ppf, Tp_v);
        for (size_t C = 0; C < 4; ++C)
            ada_expand_bf16_gpu(ctx.av_sv.emb, sc.t_vav, va + C * sv, C, C, VD, 5, ctx.av_sv.emb_rows, ctx.av_sv.ppf, Tv);
        ada_expand_bf16_gpu(ctx.av_a2v.emb, sc.t_vav, va + 4 * sv, 4, 0, VD, 5, ctx.av_a2v.emb_rows, ctx.av_a2v.ppf, Tv);
        for (size_t C = 0; C < 9; ++C)
            ada_expand_bf16_gpu(ctx.a_t.emb, sc.t_a, as_ + C * sa, C, C, AD, 9, ctx.a_t.emb_rows, ctx.a_t.ppf, Ta);
        ada_expand_bf16_gpu(ctx.a_pt.emb, sc.t_aptp, ac + 0 * sca, 0, 0, AD, 2, ctx.a_pt.emb_rows, ctx.a_pt.ppf, Tp_a);
        ada_expand_bf16_gpu(ctx.a_pt.emb, sc.t_aptp, ac + 1 * sca, 1, 1, AD, 2, ctx.a_pt.emb_rows, ctx.a_pt.ppf, Tp_a);
        for (size_t C = 0; C < 4; ++C)
            ada_expand_bf16_gpu(ctx.av_ss.emb, sc.t_aav, aa + C * sa, C, C, AD, 5, ctx.av_ss.emb_rows, ctx.av_ss.ppf, Ta);
        ada_expand_bf16_gpu(ctx.av_v2a.emb, sc.t_aav, aa + 4 * sa, 4, 0, AD, 5, ctx.av_v2a.emb_rows, ctx.av_v2a.ppf, Ta);

        DitAda ada{};
        ada.v.shift_msa = vs + 0 * sv; ada.v.scale_msa = vs + 1 * sv; ada.v.gate_msa = vs + 2 * sv;
        ada.v.shift_mlp = vs + 3 * sv; ada.v.scale_mlp = vs + 4 * sv; ada.v.gate_mlp = vs + 5 * sv;
        ada.v.shift_q   = vs + 6 * sv; ada.v.scale_q   = vs + 7 * sv; ada.v.gate_x    = vs + 8 * sv;
        ada.v.ctx_shift = vc + 0 * scv; ada.v.ctx_scale = vc + 1 * scv;
        ada.v_a2v_scale = va + 0 * sv; ada.v_a2v_shift = va + 1 * sv;
        ada.v_v2a_scale = va + 2 * sv; ada.v_v2a_shift = va + 3 * sv;
        ada.v_a2v_gate  = va + 4 * sv;
        ada.a.shift_msa = as_ + 0 * sa; ada.a.scale_msa = as_ + 1 * sa; ada.a.gate_msa = as_ + 2 * sa;
        ada.a.shift_mlp = as_ + 3 * sa; ada.a.scale_mlp = as_ + 4 * sa; ada.a.gate_mlp = as_ + 5 * sa;
        ada.a.shift_q   = as_ + 6 * sa; ada.a.scale_q   = as_ + 7 * sa; ada.a.gate_x    = as_ + 8 * sa;
        ada.a.ctx_shift = ac + 0 * sca; ada.a.ctx_scale = ac + 1 * sca;
        ada.a_a2v_scale = aa + 0 * sa; ada.a_a2v_shift = aa + 1 * sa;
        ada.a_v2a_scale = aa + 2 * sa; ada.a_v2a_shift = aa + 3 * sa;
        ada.a_a2v_gate  = aa + 4 * sa;

        DitPos pos{};
        pos.v_self = ctx.v_pe; pos.a_self = ctx.a_pe;
        pos.v_cross = ctx.v_cross_pe; pos.a_cross = ctx.a_cross_pe;

        ErrorCode rc = dit_block_forward(w, act, ada, pos, Tv, Ta, Tp_v, Tp_a, i);
        if (rc != ErrorCode::OK) {
            std::fprintf(stderr, "dit_model: block %d forward FAIL (%d)\n", i, (int)rc);
            return rc;
        }
    }
    return ErrorCode::OK;
}

} // namespace ltx_strata