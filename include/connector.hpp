#pragma once
// ltx-strata :: connector.hpp — Step 7d: the embeddings connectors (text conditioning ->
// DiT context). Source of truth (verified against the installed comfy, 2026-12-25):
//   av_model.py:561-583   Embeddings1DConnector x2 (video inner 32*128=4096, audio 32*64=2048,
//                         8 layers, split_rope, double_precision_rope, gated attention,
//                         128 learnable registers)
//   av_model.py:585-602   preprocess_text_embeds: split[4096|2048] -> caption_projection
//                         (IDENTITY: caption_projection_first_linear=false + second=false +
//                         input_norm=false — NO caption weights in the GGUF) -> connectors -> cat
//   embeddings_connector.py:113-313  Embeddings1DConnector: register-pad to 1024 ->
//                         8x BasicTransformerBlock1D -> final rms_norm (non-affine eps 1e-6)
//   embeddings_connector.py:15-110   BasicTransformerBlock1D: rms_norm -> gated self-attn
//                         (full-dim qk rms eps 1e-5 + 1D split rope + 2*sigmoid per-head gate
//                         from the attn INPUT) -> plain residual -> rms_norm -> gelu_tanh MLP
//                         (net.0.proj -> gelu_tanh -> net.2, inner 4*dim) -> plain residual
//   model.py:628-701      generate_freq_grid_np + freqs_cis_matrix (1D rope, max_pos 4096)
// The connector attention is the SAME computation as the DiT block's gated self-attention
// (cross_attention in dit_block.cpp); the only differences: plain rms pre-norm (no adaLN),
// plain residual (no ada gate), 1D rope, and the register padding.
#include "dit_block.hpp"  // WRef, AttnW, FFW, DitBlockAct, ErrorCode

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

struct ConnectorHalf {
    AttnW attn[8];     // transformer_1d_blocks.{0..7}.attn1 (to_q/k/v/out, qk_norm, gate_logits)
    FFW   ff[8];       // transformer_1d_blocks.{0..7}.ff    (net.0.proj, net.2)
    WRef  registers;   // learnable_registers: f32, logical [128, inner] (GGUF mislabel dims)
};

struct ConnectorW {
    ConnectorHalf v, a;   // video (dim 4096, 32x128) + audio (dim 2048, 32x64)
    int n_layers = 8;
};

// Resolve both connectors' 8*(10 attn + 4 ff) tensors + registers from the open GGUF.
ErrorCode resolve_connector_weights(GGUFFile& g, ConnectorW& w);

// 1D split-rope rotation matrices (bf16 [S*32, p, 2, 2], cudaMalloc'd):
//   video p=64 (I=2048), audio p=32 (I=1024); freqs[s,j] = idx[j]*(2*s/4096 - 1),
//   idx = freq_indices(I) (numpy-f64 path), device cos/sin via pe_finalize (torch parity).
ErrorCode build_connector_rope(size_t S, uint16_t** rope_v, uint16_t** rope_a);

// Process both streams IN PLACE (already register-padded to S=1024): vid [S,4096],
// aud [S,2048]. Per stream: 8x (rms_norm(eps 1e-6) -> gated self-attn(rope) -> residual_add
// -> rms_norm -> gelu_tanh MLP -> residual_add), then a final rms_norm. `act` supplies the
// GEMM/attention scratch (DitBlockAct sized for T=1024). Caller owns all device buffers.
ErrorCode connector_forward(const ConnectorW& w, uint16_t* vid, uint16_t* aud, size_t S,
                            const uint16_t* rope_v, const uint16_t* rope_a, DitBlockAct& act);

} // namespace ltx_strata