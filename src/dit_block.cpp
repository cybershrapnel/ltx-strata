// ltx-strata :: dit_block.cpp — BasicAVTransformerBlock forward (contract: dit_block.hpp).
//
// Semantics source (verified against the installed comfy, 2026-12-25):
//   av_model.py:261-390  BasicAVTransformerBlock.forward (inference path)
//   model.py:427-505     CrossAttention.forward — full-dim q/k RMSNorm (eps 1e-5),
//                        per-head gate 2*sigmoid(to_gate_logits(x_in)) applied to the
//                        attention output BEFORE to_out; NO rope on text cross-attn
//                        (pe only passed for self-attn and AV-CA)
//   model.py:595-615     apply_cross_attention_adaln — fused rms_adaln on the Q side,
//                        PLAIN per-op ctx modulation, q_gate (table row 8) multiplied
//                        after the attention returns
//   model.py:316-331     FeedForward = Linear + gelu_tanh + Linear (NOT GEGLU; the
//                        glu=True kwarg is ignored; inference uses the fused op whose
//                        semantics equal net.2(gelu_tanh(proj(x))))
//   comfy/rmsnorm.py     rms_norm = torch F.rms_norm(eps=1e-6) — the plain audio paths
// Rounding chains: DIT_ARCHITECTURE.md §7 — every kernel used here was gated individually.
//
// Production asymmetry map (inference path):
//   FUSED (ck.rms_adaln dispatch chain -> rms_adaln_bf16_gpu):
//     video self-attn norm, video FF norm, cross-attn Q side (both streams),
//     AV-CA video side (a2v + v2a queries)
//   PLAIN (torch per-op bf16 rounding -> rms_norm_bf16_gpu + ctx_modulate_bf16_gpu):
//     audio self-attn norm, audio FF norm, AV-CA audio side, text-ctx modulation
//   Residuals: addcmul_ (one rounding) / add_ (one rounding); cross-attn final step is
//   mul-then-add_ (two roundings) — elem_mul_bf16_gpu + residual_add_bf16_gpu.
//
// Scratch contract (caller = arena scheduler / test mode):
//   work_elems  >= max(Tv*21000 + Tp_v*12500, per-phase peaks)  (bump allocator, reset
//                 per phase; video-self and video-FF phases dominate)
//   scores_elems>= max(Tq*Tkv) over the 6 attn calls (= Tv*Tv for video self) — f32;
//                 also doubles as the PV output => requires Tkv >= D for every call
//                 (holds: audio tokens >= 64)
//   probs_elems >= max(Tq*Tkv) — bf16
//   raw_bytes   >= largest quantized tensor on disk (FF proj Q6_K 4096x16384 ~ 55 MB)
//   wtile_elems >= largest weight numel (FF proj 4096*16384)
//   btile_elems >= largest bias (FF proj bias 16384)

#include "dit_block.hpp"

#include "connector.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "scheduler.hpp"  // freq_indices + pe_finalize (connector 1D rope)

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace ltx_strata {

namespace {

constexpr float EPS_ADALN = 1e-6f;   // rms_adaln / plain rms_norm (comfy defaults)
constexpr float EPS_QKNORM = 1e-5f;  // q/k norm (operations.RMSNorm eps=1e-5)

// 8d-12: current block index for stage_dump filenames, set by dit_blocks_forward each block.
// -1 (default) keeps the legacy <name>.u16 overwrite behaviour; >=0 appends ".b<N>" so the 48
// per-block dumps no longer clobber each other (needed to compare block-0 activations).
int g_ltx_dump_block = -1;

// Debug: dump a stage tensor to $LTX5D_STAGES/<name>[.b<block>].u16 when the env var is set.
// 8d-12: one-shot per (name, block) — the traj loop re-runs all 48 blocks every sampler step,
// so without this guard block-0's files would hold the LAST step's values. Dumping only the
// first occurrence captures step 0 (the cleanest comparison point), matching the other
// engine dumps' first-forward semantics.
void stage_dump(const char* name, const uint16_t* dev, size_t n) {
    const char* dir = std::getenv("LTX5D_STAGES");
    if (!dir || !dir[0] || !dev) return;
    static std::set<std::string> s_stage_done;
    char key[128];
    std::snprintf(key, sizeof(key), "%s.b%d", name, g_ltx_dump_block);
    if (!s_stage_done.insert(key).second) return;
    std::vector<uint16_t> h(n);
    if (cudaMemcpy(h.data(), dev, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    char path[512];
    if (g_ltx_dump_block >= 0)
        std::snprintf(path, sizeof(path), "%s/%s.b%d.u16", dir, name, g_ltx_dump_block);
    else
        std::snprintf(path, sizeof(path), "%s/%s.u16", dir, name);
    FILE* f = std::fopen(path, "wb");
    if (!f) return;
    std::fwrite(h.data(), 2, n, f);
    std::fclose(f);
}

// Config constants (tests/ref_model_dit_gguf_config.json).
constexpr size_t VD = 4096, AD = 2048;         // video / audio hidden
constexpr size_t VH = 32, VDH = 128;           // video heads / head dim
constexpr size_t AH = 32, ADH = 64;            // audio heads / head dim
constexpr size_t VFF = 4 * VD, AFF = 4 * AD;   // FF inner dims (mult=4)

// ---- weight tiling: host raw GGUF bytes -> device bf16 tile ----
ErrorCode tile(const WRef& r, DitBlockAct& act, uint16_t* dst, size_t cap) {
    const size_t ne = r.numel();
    if (!r.valid() || ne > cap) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (r.type == GGUF_BF16) {  // plain bf16: direct H2D (no staging, no dequant kernel)
        if (cudaMemcpy(dst, r.data, ne * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return ErrorCode::ERR_CUDA_OOM;
        return ErrorCode::OK;
    }
    size_t nb = gguf_quant_total_bytes(r.type, ne);
    if (nb == 0) nb = gguf_item_size(r.type) * ne;
    if (!act.raw || nb > act.raw_bytes) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (cudaMemcpy(act.raw, r.data, nb, cudaMemcpyHostToDevice) != cudaSuccess)
        return ErrorCode::ERR_CUDA_OOM;
    dequant_gguf_gpu(act.raw, r.type, ne, dst, true);
    return ErrorCode::OK;
}

// y[M,N] = x[M,K] @ W_flat[N,K]^T + bias[N] — W_flat = GGUF flat buffer in the ORIGINAL
// (out,in) row-major order (declared (in,out) shape is a converter mislabel; production
// F.linear(x, flat_as_(out,in)) = x @ flat.T, verified vs ca_* dumps 2026-12-23).
ErrorCode linear(const WRef& wgt, const WRef& bias, const uint16_t* x, uint16_t* y,
                 int M, int K, int N, DitBlockAct& act, const LoraLayer* L = nullptr) {
    if (tile(wgt, act, act.wtile, act.wtile_elems) != ErrorCode::OK) return ErrorCode::ERR_ARENA_EXHAUSTED;
    // 8d-4 diagnostic: LTX_TILE_DUMP=<path> dumps block5 attn1.to_q's tiles ONCE (first
    // forward = step 0): pre-merge dequant tile -> <path>.pre, post-merge -> <path>.
    static bool s_pre_dumped = false;
    if (!s_pre_dumped && L && L->name == "transformer_blocks.5.attn1.to_q.weight") {
        if (const char* td = std::getenv("LTX_TILE_DUMP")) {
            std::vector<uint16_t> h((size_t)N * K);
            if (cudaMemcpy(h.data(), act.wtile, (size_t)N * K * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
                FILE* f = std::fopen((std::string(td) + ".pre").c_str(), "wb");
                if (f) { std::fwrite(h.data(), 2, h.size(), f); std::fclose(f); }
                std::fprintf(stderr, "LTX tile dump pre-merge -> %s.pre (%zu elems)\n", td, h.size());
                s_pre_dumped = true;
            }
        }
    }
    if (L) {
        // 8d-4: merge delta = scale * lora_B @ lora_A into the dequantized tile (ComfyUI
        // calculate_weight C6 semantics: W' = bf16(f32(W) + f32(bf16(scale*B@A))) — the
        // delta is rounded to bf16 before the add; production bit-exact, see kernels.cu).
        const int64_t r = L->rank, nin = L->in_dim, nout = L->out_dim;
        if (nin != K || nout != N) {
            std::fprintf(stderr, "lora shape: r=%lld in=%lld out=%lld vs K=%d N=%d\n",
                         (long long)r, (long long)nin, (long long)nout, K, N);
            return ErrorCode::ERR_INVALID_SHAPE;
        }
        if ((size_t)r * (size_t)K > act.lora_a_elems || (size_t)nout * (size_t)r > act.lora_b_elems) {
            std::fprintf(stderr, "lora arena: r=%lld K=%d nout=%lld a_elems=%zu b_elems=%zu\n",
                         (long long)r, K, (long long)nout, act.lora_a_elems, act.lora_b_elems);
            return ErrorCode::ERR_ARENA_EXHAUSTED;
        }
        if (std::getenv("LTX_LORA_TRACE"))
            std::fprintf(stderr, "lora merge: N=%d r=%lld K=%d scale=%f\n", N, (long long)r, K, L->scale);
        if (cudaMemcpy(act.lora_a, L->A, (size_t)r * (size_t)K * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "lora memcpyA FAIL r=%lld K=%d: %s\n",
                         (long long)r, K, cudaGetErrorString(cudaGetLastError()));
            return ErrorCode::ERR_CUDA_OOM;
        }
        if (cudaMemcpy(act.lora_b, L->B, (size_t)nout * (size_t)r * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "lora memcpyB FAIL r=%lld nout=%lld: %s\n",
                         (long long)r, (long long)nout, cudaGetErrorString(cudaGetLastError()));
            return ErrorCode::ERR_CUDA_OOM;
        }
        if (gemm_bf16_lora_merge((const __nv_bfloat16*)act.lora_b, (const __nv_bfloat16*)act.lora_a,
                                 act.wtile, (int)nout, (int)r, (int)K, L->scale) != KernelStatus::OK) {
            std::fprintf(stderr, "lora merge FAIL N=%d r=%lld K=%d scale=%f: %s\n",
                         N, (long long)r, K, L->scale, cudaGetErrorString(cudaGetLastError()));
            return ErrorCode::ERR_CUDA_OOM;
        }
        if (std::getenv("LTX_LORA_SYNC")) {
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "lora merge ASYNC FAIL N=%d r=%lld K=%d: %s\n", N, (long long)r, K, cudaGetErrorString(e));
                return ErrorCode::ERR_CUDA_OOM;
            }
        }
    }
    // 8d-4 diagnostic: post-merge effective tile for block5 attn1.to_q, once.
    static bool s_post_dumped = false;
    if (!s_post_dumped && L && L->name == "transformer_blocks.5.attn1.to_q.weight") {
        if (const char* td = std::getenv("LTX_TILE_DUMP")) {
            std::vector<uint16_t> h((size_t)N * K);
            if (cudaMemcpy(h.data(), act.wtile, (size_t)N * K * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
                FILE* f = std::fopen(td, "wb");
                if (f) { std::fwrite(h.data(), 2, h.size(), f); std::fclose(f); }
                std::fprintf(stderr, "LTX tile dump post-merge -> %s (%zu elems)\n", td, h.size());
                s_post_dumped = true;
            }
        }
    }
    // 8d-11: block-index-configurable gate dump. LTX_GATE_DUMP=<prefix> + LTX_GATE_DUMP_BLOCK=<N>
    // dumps the post-merge tile of EVERY LoRA layer in block N (default 5), once each (first
    // forward = step 0). Output: <prefix>.<sanitized suffix> (bf16, N*K elems, (out,in)
    // row-major). Lets us compare blocks other than 5 (and all 34 LoRA layers, not just 9)
    // against production's get_weight — the WD capture must target the same block via
    // LTX_WD_BLOCK. Replaces the hardcoded block-5 branches (8d-5/8d-7/8d-8).
    if (L && std::getenv("LTX_GATE_DUMP")) {
        const char* gd = std::getenv("LTX_GATE_DUMP");
        int target_blk = 5;
        if (const char* tb = std::getenv("LTX_GATE_DUMP_BLOCK")) target_blk = std::atoi(tb);
        const std::string TB = "transformer_blocks.";
        if (L->name.rfind(TB, 0) == 0) {
            size_t pos = TB.size();
            size_t dot = L->name.find('.', pos);
            if (dot != std::string::npos) {
                int blk = std::atoi(L->name.substr(pos, dot - pos).c_str());
                if (blk == target_blk) {
                    std::string suf = L->name.substr(dot + 1);  // e.g. "attn1.to_q.weight"
                    for (auto& c : suf) if (c == '.') c = '_';  // sanitize for filename
                    static std::set<std::string> s_gd_done;
                    if (s_gd_done.insert(suf).second) {
                        std::vector<uint16_t> h((size_t)N * K);
                        if (cudaMemcpy(h.data(), act.wtile, (size_t)N * K * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
                            FILE* f = std::fopen((std::string(gd) + "." + suf).c_str(), "wb");
                            if (f) { std::fwrite(h.data(), 2, h.size(), f); std::fclose(f); }
                            std::fprintf(stderr, "LTX gate dump %s -> %s.%s (%zu elems, N=%d K=%d)\n",
                                         L->name.c_str(), gd, suf.c_str(), h.size(), N, K);
                        }
                    }
                }
            }
        }
    }
    if (bias.valid()) {
        if (tile(bias, act, act.btile, act.btile_elems) != ErrorCode::OK) return ErrorCode::ERR_ARENA_EXHAUSTED;
    } else {
        // LTX-2.5 bias-free FF: zero the bias tile (gemm + zero bias == no bias).
        // The arena always sizes btile for the largest bias (16384), so N <= cap.
        size_t bbytes = (size_t)N * sizeof(uint16_t);
        if (bbytes > act.btile_elems * sizeof(uint16_t)) bbytes = act.btile_elems * sizeof(uint16_t);
        if (cudaMemset(act.btile, 0, bbytes) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    }
    if (gemm_bf16_bias_bf16out_bt((const __nv_bfloat16*)x, (const __nv_bfloat16*)act.wtile, act.btile,
                                  y, M, K, N) != KernelStatus::OK) {
        std::fprintf(stderr, "main gemm FAIL M=%d K=%d N=%d: %s\n",
                     M, K, N, cudaGetErrorString(cudaGetLastError()));
        return ErrorCode::ERR_CUDA_OOM;
    }
    return ErrorCode::OK;
}

// Per-head attention: QK^T (f32) -> row softmax (f32, P bf16) -> PV (f32 acc) -> scatter.
// Query-blocked: process act.qblock query rows at a time so scores/probs scratch only needs
// qblock*Tkv (not Tq*Tkv). Softmax + PV are strictly per-query-row (each row attends over all
// Tkv keys), so blocking the query dim leaves the per-row math bit-identical - only the gemm
// batching changes. This is what makes D=30 refine attention fit on 12GB.
ErrorCode attn_call(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                    size_t Tq, size_t Tkv, size_t H, size_t D, uint16_t* out,
                    uint16_t* qh, uint16_t* kh, uint16_t* vh, DitBlockAct& act) {
    const float scale = 1.0f / std::sqrt((float)D);
    const size_t Bq = act.qblock > 0 ? act.qblock : Tq;
    for (size_t h = 0; h < H; ++h) {
        gather_head_bf16_gpu(q, qh, Tq, H, D, h);
        gather_head_bf16_gpu(k, kh, Tkv, H, D, h);
        gather_head_bf16_gpu(v, vh, Tkv, H, D, h);
        for (size_t q0 = 0; q0 < Tq; q0 += Bq) {
            const size_t bq = (q0 + Bq < Tq) ? Bq : (Tq - q0);
            const __nv_bfloat16* qh_b = (const __nv_bfloat16*)(qh + q0 * D);
            if (gemm_bf16_f32out_bt(qh_b, (const __nv_bfloat16*)kh, act.scores,
                                    (int)bq, (int)D, (int)Tkv) != KernelStatus::OK)
                return ErrorCode::ERR_CUDA_OOM;
            softmax_scale_bf16out_gpu(act.scores, act.probs, bq, Tkv, scale);
            if (gemm_bf16_f32out((const __nv_bfloat16*)act.probs, (const __nv_bfloat16*)vh, act.scores,
                                 (int)bq, (int)Tkv, (int)D) != KernelStatus::OK)
                return ErrorCode::ERR_CUDA_OOM;
            scatter_head_f32_gpu(act.scores, out + q0 * H * D, bq, H, D, h);
        }
    }
    return ErrorCode::OK;
}

// Full CrossAttention.forward (inference path). x_in = attention input (gate-logits
// source); ctx = context (== x_in for self-attn). rope_q/rope_k: rotation rows
// [T*H, D/2, 2, 2] bf16, or null for no rope. Projections land in sq/sk/sv; head
// scratch in qh/kh/vh; gate logits in gl; attention out in aout; to_out result in y.
ErrorCode cross_attention(const AttnW& w, const uint16_t* x_in, const uint16_t* ctx,
                          size_t Tq, size_t Tctx, size_t qdim, size_t kdim, size_t H, size_t D,
                          const uint16_t* rope_q, const uint16_t* rope_k,
                          uint16_t* sq, uint16_t* sk, uint16_t* sv,
                          uint16_t* qh, uint16_t* kh, uint16_t* vh,
                          uint16_t* gl, uint16_t* aout, uint16_t* y, DitBlockAct& act) {
    const size_t inner = H * D;
    if (linear(w.q, w.qb, x_in, sq, (int)Tq, (int)qdim, (int)inner, act, w.lq) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    if (linear(w.k, w.kb, ctx, sk, (int)Tctx, (int)kdim, (int)inner, act, w.lk) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    if (linear(w.v, w.vb, ctx, sv, (int)Tctx, (int)kdim, (int)inner, act, w.lv) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    // Full-dim q/k RMSNorm (eps 1e-5, affine) — norm weights tiled through btile.
    if (tile(w.qn, act, act.btile, act.btile_elems) != ErrorCode::OK) return ErrorCode::ERR_ARENA_EXHAUSTED;
    rms_norm_weighted_bf16_gpu(sq, act.btile, sq, Tq, inner, EPS_QKNORM);
    if (tile(w.kn, act, act.btile, act.btile_elems) != ErrorCode::OK) return ErrorCode::ERR_ARENA_EXHAUSTED;
    rms_norm_weighted_bf16_gpu(sk, act.btile, sk, Tctx, inner, EPS_QKNORM);
    // RoPE split-half, in-place (kernel is pair-based: each thread owns both halves).
    if (rope_q) rope_split_half_bf16_gpu(sq, rope_q, sq, Tq * H, D);
    if (rope_k) rope_split_half_bf16_gpu(sk, rope_k, sk, Tctx * H, D);
    // Per-head gate from the attention INPUT; applied to attn output before to_out.
    if (linear(w.gw, w.gb, x_in, gl, (int)Tq, (int)qdim, (int)H, act, w.lgw) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    gate2_sigmoid_bf16_gpu(gl, gl, Tq * H);
    if (attn_call(sq, sk, sv, Tq, Tctx, H, D, aout, qh, kh, vh, act) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    attn_gate_mul_bf16_gpu(aout, gl, Tq, H, D);
    if (linear(w.out, w.outb, aout, y, (int)Tq, (int)inner, (int)qdim, act, w.lout) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

} // namespace

ErrorCode resolve_block_weights(GGUFFile& g, int block, DitBlockW& w, const LoraModel* lora) {
    const std::string p = "transformer_blocks." + std::to_string(block) + ".";
    int missing = 0;
    // 8d: attach LoRA deltas by engine name (lora == nullptr => no LoRA anywhere).
    auto lget = [&](const std::string& suffix, const LoraLayer*& dst) {
        if (lora) dst = lora->find(p + suffix);
    };
    auto get = [&](const std::string& suffix, WRef& r) {
        const GGUFTensorInfo* t = g.find_tensor(p + suffix);
        if (!t) { ++missing; return; }
        r.data = g.tensor_data(*t);
        r.type = t->type;
        r.ndim = (int)t->dims.size();
        r.d0 = (int64_t)t->dims[0];
        r.d1 = r.ndim > 1 ? (int64_t)t->dims[1] : 1;
    };
    auto fill_attn = [&](const char* pre, AttnW& a) {
        const std::string s = std::string(pre) + ".";
        get(s + "to_q.weight", a.q);            get(s + "to_q.bias", a.qb);
        get(s + "to_k.weight", a.k);            get(s + "to_k.bias", a.kb);
        get(s + "to_v.weight", a.v);            get(s + "to_v.bias", a.vb);
        get(s + "to_out.0.weight", a.out);      get(s + "to_out.0.bias", a.outb);
        get(s + "q_norm.weight", a.qn);
        get(s + "k_norm.weight", a.kn);
        get(s + "to_gate_logits.weight", a.gw); get(s + "to_gate_logits.bias", a.gb);
        lget(s + "to_q.weight", a.lq);     lget(s + "to_k.weight", a.lk);
        lget(s + "to_v.weight", a.lv);     lget(s + "to_out.0.weight", a.lout);
        lget(s + "to_gate_logits.weight", a.lgw);
    };
    fill_attn("attn1", w.v_self);
    fill_attn("attn2", w.v_text);
    fill_attn("audio_attn1", w.a_self);
    fill_attn("audio_attn2", w.a_text);
    fill_attn("audio_to_video_attn", w.a2v);
    fill_attn("video_to_audio_attn", w.v2a);
    // LTX-2.5: the video FF is bias-free (all 96 ff.net.*.bias tensors are gone
    // from the 2.5 GGUFs); the audio FF keeps biases in both 2.3 and 2.5.
    // opt_bias => a missing bias tensor is legal and does NOT count as missing.
    auto get_opt = [&](const std::string& suffix, WRef& r) {
        const GGUFTensorInfo* t = g.find_tensor(p + suffix);
        if (!t) return;
        r.data = g.tensor_data(*t);
        r.type = t->type;
        r.ndim = (int)t->dims.size();
        r.d0 = (int64_t)t->dims[0];
        r.d1 = r.ndim > 1 ? (int64_t)t->dims[1] : 1;
    };
    auto fill_ff = [&](const char* pre, FFW& f, bool opt_bias) {
        const std::string s = std::string(pre) + ".";
        get(s + "net.0.proj.weight", f.p1);
        get(s + "net.2.weight", f.p2);
        if (opt_bias) {
            get_opt(s + "net.0.proj.bias", f.b1); get_opt(s + "net.2.bias", f.b2);
        } else {
            get(s + "net.0.proj.bias", f.b1);     get(s + "net.2.bias", f.b2);
        }
        lget(s + "net.0.proj.weight", f.lp1);   lget(s + "net.2.weight", f.lp2);
    };
    fill_ff("ff", w.v_ff, true);
    fill_ff("audio_ff", w.a_ff, false);
    get("scale_shift_table", w.v_tbl);
    get("audio_scale_shift_table", w.a_tbl);
    get("prompt_scale_shift_table", w.v_ptbl);
    get("audio_prompt_scale_shift_table", w.a_ptbl);
    get("scale_shift_table_a2v_ca_video", w.v_a2v);
    get("scale_shift_table_a2v_ca_audio", w.a_a2v);
    if (missing > 0) {
        std::printf("resolve_block_weights: %d tensor(s) missing for block %d\n", missing, block);
        return ErrorCode::ERR_IO_FAILED;
    }
    return ErrorCode::OK;
}

ErrorCode dit_block_forward(const DitBlockW& w, DitBlockAct& act, const DitAda& ada,
                            const DitPos& pos, size_t Tv, size_t Ta, size_t Tp_v, size_t Tp_a,
                            int block_idx) {
    g_ltx_dump_block = block_idx;  // 8d-12: tag stage_dump filenames with the block index
    if (Tv == 0 || Ta == 0 || Tp_v == 0 || Tp_a == 0) return ErrorCode::ERR_INVALID_SHAPE;
    // 8d-12: dump the RAW block input (act.vx/act.ax = patchified latents) BEFORE any in-place
    // modification, so we can test whether the block-0 output divergence originates upstream
    // (patchify/conditioning) or inside the block. One-shot per (name, block) via stage_dump.
    stage_dump("in_vx", act.vx, Tv * VD);
    stage_dump("in_ax", act.ax, Ta * AD);
    const size_t TM = Tv > Ta ? Tv : Ta;
    size_t woff = 0;
    auto take = [&](size_t n) -> uint16_t* {
        if (woff + n > act.work_elems) return nullptr;
        uint16_t* p = act.work + woff;
        woff += n;
        return p;
    };

    // ============================ video self-attention ============================
    {
        woff = 0;
        uint16_t* norm = take(Tv * VD);
        uint16_t* q = take(Tv * VD);
        uint16_t* k = take(Tv * VD);
        uint16_t* v = take(Tv * VD);
        uint16_t* qh = take(Tv * VDH);
        uint16_t* kh = take(Tv * VDH);
        uint16_t* vh = take(Tv * VDH);
        uint16_t* gl = take(Tv * VH);
        uint16_t* aout = take(Tv * VD);
        uint16_t* y = norm;  // to_out result reuses the dead norm slot
        if (!norm || !q || !k || !v || !qh || !kh || !vh || !gl || !aout)
            return ErrorCode::ERR_ARENA_EXHAUSTED;
        rms_adaln_bf16_gpu(act.vx, ada.v.scale_msa, ada.v.shift_msa, norm, Tv, VD, EPS_ADALN);
        stage_dump("e_norm_vx", norm, Tv * VD);
        if (cross_attention(w.v_self, norm, norm, Tv, Tv, VD, VD, VH, VDH,
                            pos.v_self, pos.v_self, q, k, v, qh, kh, vh, gl, aout, y, act)
                != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gated_residual_add_bf16_gpu(act.vx, y, ada.v.gate_msa, Tv * VD);
        stage_dump("e_vx_self", act.vx, Tv * VD);
    }

    // ============================ video text cross-attention ============================
    {
        woff = 0;
        uint16_t* ain = take(Tv * VD);
        uint16_t* ctxm = take(Tp_v * VD);
        uint16_t* q = take(Tv * VD);
        uint16_t* k = take(Tp_v * VD);
        uint16_t* v = take(Tp_v * VD);
        uint16_t* qh = take(Tv * VDH);
        uint16_t* kh = take(Tp_v * VDH);
        uint16_t* vh = take(Tp_v * VDH);
        uint16_t* gl = take(Tv * VH);
        uint16_t* aout = take(Tv * VD);
        uint16_t* y = take(Tv * VD);
        if (!ain || !ctxm || !q || !k || !v || !qh || !kh || !vh || !gl || !aout || !y)
            return ErrorCode::ERR_ARENA_EXHAUSTED;
        rms_adaln_bf16_gpu(act.vx, ada.v.scale_q, ada.v.shift_q, ain, Tv, VD, EPS_ADALN);
        ctx_modulate_bf16_gpu(act.vctx, ada.v.ctx_scale, ada.v.ctx_shift, ctxm, Tp_v * VD);
        if (cross_attention(w.v_text, ain, ctxm, Tv, Tp_v, VD, VD, VH, VDH,
                            nullptr, nullptr, q, k, v, qh, kh, vh, gl, aout, y, act)
                != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        elem_mul_bf16_gpu(y, ada.v.gate_x, y, Tv * VD);  // * q_gate (table row 8)
        residual_add_bf16_gpu(act.vx, y, Tv * VD);       // vx.add_(...)
        stage_dump("e_vx_xattn", act.vx, Tv * VD);
    }

    // ============================ audio self-attention (PLAIN rms path) ============================
    {
        woff = 0;
        uint16_t* norm = take(Ta * AD);
        uint16_t* q = take(Ta * AD);
        uint16_t* k = take(Ta * AD);
        uint16_t* v = take(Ta * AD);
        uint16_t* qh = take(Ta * ADH);
        uint16_t* kh = take(Ta * ADH);
        uint16_t* vh = take(Ta * ADH);
        uint16_t* gl = take(Ta * AH);
        uint16_t* aout = take(Ta * AD);
        uint16_t* y = norm;
        if (!norm || !q || !k || !v || !qh || !kh || !vh || !gl || !aout)
            return ErrorCode::ERR_ARENA_EXHAUSTED;
        rms_norm_bf16_gpu(act.ax, norm, Ta, AD, EPS_ADALN);  // plain F.rms_norm
        stage_dump("e_rms_ax_raw", norm, Ta * AD);
        ctx_modulate_bf16_gpu(norm, ada.a.scale_msa, ada.a.shift_msa, norm, Ta * AD);
        stage_dump("e_norm_ax", norm, Ta * AD);
        stage_dump("e_ada_as0", ada.a.shift_msa, Ta * AD);
        stage_dump("e_ada_as1", ada.a.scale_msa, Ta * AD);
        if (cross_attention(w.a_self, norm, norm, Ta, Ta, AD, AD, AH, ADH,
                            pos.a_self, pos.a_self, q, k, v, qh, kh, vh, gl, aout, y, act)
                != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gated_residual_add_bf16_gpu(act.ax, y, ada.a.gate_msa, Ta * AD);
        stage_dump("e_ax_self", act.ax, Ta * AD);
    }

    // ============================ audio text cross-attention ============================
    {
        woff = 0;
        uint16_t* ain = take(Ta * AD);
        uint16_t* ctxm = take(Tp_a * AD);
        uint16_t* q = take(Ta * AD);
        uint16_t* k = take(Tp_a * AD);
        uint16_t* v = take(Tp_a * AD);
        uint16_t* qh = take(Ta * ADH);
        uint16_t* kh = take(Tp_a * ADH);
        uint16_t* vh = take(Tp_a * ADH);
        uint16_t* gl = take(Ta * AH);
        uint16_t* aout = take(Ta * AD);
        uint16_t* y = take(Ta * AD);
        if (!ain || !ctxm || !q || !k || !v || !qh || !kh || !vh || !gl || !aout || !y)
            return ErrorCode::ERR_ARENA_EXHAUSTED;
        rms_adaln_bf16_gpu(act.ax, ada.a.scale_q, ada.a.shift_q, ain, Ta, AD, EPS_ADALN);
        ctx_modulate_bf16_gpu(act.actx, ada.a.ctx_scale, ada.a.ctx_shift, ctxm, Tp_a * AD);
        if (cross_attention(w.a_text, ain, ctxm, Ta, Tp_a, AD, AD, AH, ADH,
                            nullptr, nullptr, q, k, v, qh, kh, vh, gl, aout, y, act)
                != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        elem_mul_bf16_gpu(y, ada.a.gate_x, y, Ta * AD);
        residual_add_bf16_gpu(act.ax, y, Ta * AD);
        stage_dump("e_ax_xattn", act.ax, Ta * AD);
    }

    // ============================ AV cross-attention (a2v + v2a) ============================
    {
        woff = 0;
        uint16_t* axn3 = take(Ta * AD);          // plain rms_norm(ax), shared by both dirs
        uint16_t* vxs = take(Tv * VD);           // video-side scaled [Tv, 4096]
        uint16_t* axs = take(Ta * AD);           // audio-side scaled [Ta, 2048]
        uint16_t* q = take(TM * AD);
        uint16_t* k = take(TM * AD);
        uint16_t* v = take(TM * AD);
        uint16_t* qh = take(TM * ADH);
        uint16_t* kh = take(TM * ADH);
        uint16_t* vh = take(TM * ADH);
        uint16_t* gl = take(TM * AH);
        uint16_t* aout = take(TM * VD);          // max(Tv*VD, Ta*AD)
        uint16_t* y = take(TM * VD);
        if (!axn3 || !vxs || !axs || !q || !k || !v || !qh || !kh || !vh || !gl || !aout || !y)
            return ErrorCode::ERR_ARENA_EXHAUSTED;
        rms_norm_bf16_gpu(act.ax, axn3, Ta, AD, EPS_ADALN);
        // --- a2v: Q = video (fused rms_adaln, table rows 0-1), KV = audio (plain, rows 0-1) ---
        rms_adaln_bf16_gpu(act.vx, ada.v_a2v_scale, ada.v_a2v_shift, vxs, Tv, VD, EPS_ADALN);
        ctx_modulate_bf16_gpu(axn3, ada.a_a2v_scale, ada.a_a2v_shift, axs, Ta * AD);
        if (cross_attention(w.a2v, vxs, axs, Tv, Ta, VD, AD, AH, ADH,
                            pos.v_cross, pos.a_cross, q, k, v, qh, kh, vh, gl, aout, y, act)
                != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gated_residual_add_bf16_gpu(act.vx, y, ada.v_a2v_gate, Tv * VD);
        stage_dump("e_vx_a2v", act.vx, Tv * VD);
        // --- v2a: Q = audio (plain, rows 2-3), KV = video (fused rms_adaln, rows 2-3) ---
        ctx_modulate_bf16_gpu(axn3, ada.a_v2a_scale, ada.a_v2a_shift, axs, Ta * AD);
        rms_adaln_bf16_gpu(act.vx, ada.v_v2a_scale, ada.v_v2a_shift, vxs, Tv, VD, EPS_ADALN);
        if (cross_attention(w.v2a, axs, vxs, Ta, Tv, AD, VD, AH, ADH,
                            pos.a_cross, pos.v_cross, q, k, v, qh, kh, vh, gl, aout, y, act)
                != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gated_residual_add_bf16_gpu(act.ax, y, ada.a_a2v_gate, Ta * AD);
        stage_dump("e_ax_v2a", act.ax, Ta * AD);
    }

    // ============================ video FF (fused rms_adaln + gelu_tanh MLP) ============================
    {
        woff = 0;
        uint16_t* n = take(Tv * VD);
        uint16_t* p1 = take(Tv * VFF);   // [Tv, 16384]
        uint16_t* y = n;                 // net.2 result reuses the dead norm slot
        if (!n || !p1) return ErrorCode::ERR_ARENA_EXHAUSTED;
        rms_adaln_bf16_gpu(act.vx, ada.v.scale_mlp, ada.v.shift_mlp, n, Tv, VD, EPS_ADALN);
        if (linear(w.v_ff.p1, w.v_ff.b1, n, p1, (int)Tv, (int)VD, (int)VFF, act, w.v_ff.lp1) != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gelu_tanh_bf16_gpu(p1, p1, Tv * VFF);
        if (linear(w.v_ff.p2, w.v_ff.b2, p1, y, (int)Tv, (int)VFF, (int)VD, act, w.v_ff.lp2) != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gated_residual_add_bf16_gpu(act.vx, y, ada.v.gate_mlp, Tv * VD);
        stage_dump("e_vx_ff", act.vx, Tv * VD);
    }

    // ============================ audio FF (PLAIN rms path) ============================
    {
        woff = 0;
        uint16_t* n = take(Ta * AD);
        uint16_t* p1 = take(Ta * AFF);   // [Ta, 8192]
        uint16_t* y = n;
        if (!n || !p1) return ErrorCode::ERR_ARENA_EXHAUSTED;
        rms_norm_bf16_gpu(act.ax, n, Ta, AD, EPS_ADALN);
        ctx_modulate_bf16_gpu(n, ada.a.scale_mlp, ada.a.shift_mlp, n, Ta * AD);
        if (linear(w.a_ff.p1, w.a_ff.b1, n, p1, (int)Ta, (int)AD, (int)AFF, act, w.a_ff.lp1) != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gelu_tanh_bf16_gpu(p1, p1, Ta * AFF);
        if (linear(w.a_ff.p2, w.a_ff.b2, p1, y, (int)Ta, (int)AFF, (int)AD, act, w.a_ff.lp2) != ErrorCode::OK)
            return ErrorCode::ERR_CUDA_OOM;
        gated_residual_add_bf16_gpu(act.ax, y, ada.a.gate_mlp, Ta * AD);
        stage_dump("e_ax_ff", act.ax, Ta * AD);
    }

    return ErrorCode::OK;
}

// ============================================================================
// Step 7d — embeddings connectors (text conditioning -> DiT context).
// The connector attention == the DiT block's gated self-attention (cross_attention
// above); differences: plain rms pre-norm (eps 1e-6 == EPS_ADALN), plain residual
// (residual_add_bf16_gpu, no ada gate), 1D split rope, register padding (caller).
// ============================================================================

ErrorCode resolve_connector_weights(GGUFFile& g, ConnectorW& w) {
    int missing = 0;
    auto load_half = [&](const char* root, ConnectorHalf& h) {
        auto get = [&](const std::string& full, WRef& r) {
            const GGUFTensorInfo* t = g.find_tensor(full);
            if (!t) { ++missing; return; }
            r.data = g.tensor_data(*t);
            r.type = t->type;
            r.ndim = (int)t->dims.size();
            r.d0 = (int64_t)t->dims[0];
            r.d1 = r.ndim > 1 ? (int64_t)t->dims[1] : 1;
        };
        for (int i = 0; i < w.n_layers; ++i) {
            const std::string p = std::string(root) + ".transformer_1d_blocks." +
                                  std::to_string(i) + ".";
            AttnW& a = h.attn[i];
            get(p + "attn1.to_q.weight", a.q);       get(p + "attn1.to_q.bias", a.qb);
            get(p + "attn1.to_k.weight", a.k);       get(p + "attn1.to_k.bias", a.kb);
            get(p + "attn1.to_v.weight", a.v);       get(p + "attn1.to_v.bias", a.vb);
            get(p + "attn1.to_out.0.weight", a.out); get(p + "attn1.to_out.0.bias", a.outb);
            get(p + "attn1.q_norm.weight", a.qn);
            get(p + "attn1.k_norm.weight", a.kn);
            get(p + "attn1.to_gate_logits.weight", a.gw); get(p + "attn1.to_gate_logits.bias", a.gb);
            FFW& f = h.ff[i];
            get(p + "ff.net.0.proj.weight", f.p1);   get(p + "ff.net.0.proj.bias", f.b1);
            get(p + "ff.net.2.weight", f.p2);        get(p + "ff.net.2.bias", f.b2);
        }
        get(std::string(root) + ".learnable_registers", h.registers);
    };
    load_half("video_embeddings_connector", w.v);
    load_half("audio_embeddings_connector", w.a);
    if (missing > 0) {
        std::printf("resolve_connector_weights: %d tensor(s) missing\n", missing);
        return ErrorCode::ERR_IO_FAILED;
    }
    return ErrorCode::OK;
}

ErrorCode build_connector_rope(size_t S, uint16_t** rope_v, uint16_t** rope_a) {
    // video: inner 4096 -> I = 2048, p = 64; audio: inner 2048 -> I = 1024, p = 32.
    // freqs[s, j] = idx[j] * (2*s/4096 - 1); idx = numpy-f64 freq_indices.
    std::vector<float> idx, freqs;
    freq_indices(2048, idx);
    freqs.assign(S * 2048, 0.0f);
    for (size_t s = 0; s < S; ++s) {
        const float a = 2.0f * ((float)s / 4096.0f) - 1.0f;
        for (size_t j = 0; j < 2048; ++j) freqs[s * 2048 + j] = idx[j] * a;
    }
    if (pe_finalize(freqs.data(), S, 2048, 0, 32, rope_v) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    freq_indices(1024, idx);
    freqs.assign(S * 1024, 0.0f);
    for (size_t s = 0; s < S; ++s) {
        const float a = 2.0f * ((float)s / 4096.0f) - 1.0f;
        for (size_t j = 0; j < 1024; ++j) freqs[s * 1024 + j] = idx[j] * a;
    }
    if (pe_finalize(freqs.data(), S, 1024, 0, 32, rope_a) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

ErrorCode connector_forward(const ConnectorW& w, uint16_t* vid, uint16_t* aud, size_t S,
                            const uint16_t* rope_v, const uint16_t* rope_a, DitBlockAct& act) {
    auto run_stream = [&](uint16_t* stream, size_t dim, size_t H, size_t D, size_t FF,
                          const uint16_t* rope, const AttnW* attn, const FFW* ff) -> ErrorCode {
        for (int i = 0; i < w.n_layers; ++i) {
            size_t woff = 0;
            auto take = [&](size_t n) -> uint16_t* {
                if (woff + n > act.work_elems) return nullptr;
                uint16_t* p = act.work + woff; woff += n; return p;
            };
            // --- gated self-attention (plain rms pre-norm) ---
            uint16_t* norm = take(S * dim);
            uint16_t* q = take(S * dim); uint16_t* k = take(S * dim); uint16_t* v = take(S * dim);
            uint16_t* qh = take(S * D); uint16_t* kh = take(S * D); uint16_t* vh = take(S * D);
            uint16_t* gl = take(S * H); uint16_t* aout = take(S * dim); uint16_t* y = norm;
            if (!norm || !q || !k || !v || !qh || !kh || !vh || !gl || !aout)
                return ErrorCode::ERR_ARENA_EXHAUSTED;
            rms_norm_bf16_gpu(stream, norm, S, dim, EPS_ADALN);
            if (cross_attention(attn[i], norm, norm, S, S, dim, dim, H, D,
                                rope, rope, q, k, v, qh, kh, vh, gl, aout, y, act)
                != ErrorCode::OK)
                return ErrorCode::ERR_CUDA_OOM;
            residual_add_bf16_gpu(stream, y, S * dim);
            // --- gelu_tanh MLP (plain rms pre-norm) ---
            woff = 0;
            uint16_t* n = take(S * dim); uint16_t* p1 = take(S * FF); y = n;
            if (!n || !p1) return ErrorCode::ERR_ARENA_EXHAUSTED;
            rms_norm_bf16_gpu(stream, n, S, dim, EPS_ADALN);
            if (linear(ff[i].p1, ff[i].b1, n, p1, (int)S, (int)dim, (int)FF, act) != ErrorCode::OK)
                return ErrorCode::ERR_CUDA_OOM;
            gelu_tanh_bf16_gpu(p1, p1, S * FF);
            if (linear(ff[i].p2, ff[i].b2, p1, y, (int)S, (int)FF, (int)dim, act) != ErrorCode::OK)
                return ErrorCode::ERR_CUDA_OOM;
            residual_add_bf16_gpu(stream, y, S * dim);
        }
        // --- final output rms_norm (connector_norm_output; tmp + copy back) ---
        rms_norm_bf16_gpu(stream, act.work, S, dim, EPS_ADALN);
        if (cudaMemcpy(stream, act.work, S * dim * 2, cudaMemcpyDeviceToDevice) != cudaSuccess)
            return ErrorCode::ERR_CUDA_OOM;
        return ErrorCode::OK;
    };
    if (run_stream(vid, VD, VH, VDH, VFF, rope_v, w.v.attn, w.v.ff) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    if (run_stream(aud, AD, AH, ADH, AFF, rope_a, w.a.attn, w.a.ff) != ErrorCode::OK)
        return ErrorCode::ERR_CUDA_OOM;
    return ErrorCode::OK;
}

} // namespace ltx_strata