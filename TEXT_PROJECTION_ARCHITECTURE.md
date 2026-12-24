# TEXT PROJECTION (Step 6) — GATE PASSED (BIT-EXACT)

## Contract
Input: gemma3-12b hidden states `[B, 49, S, 3840]` bf16.
- 49 taps = 48 per-layer inputs + the final normed output (`Llama2_.forward` with
  `layer="all"`: `x.unsqueeze(1)` per layer, `torch.cat(dim=1)`). `encode_token_weights`
  trims the left-pad on dim 2 (S) and casts to bf16 before the projection.
Weights (`ltx-2.3_text_projection_bf16.safetensors`, 4 tensors):
- `text_embedding_projection.video_aggregate_embed.weight [4096, 188160]` + bias `[4096]`
- `text_embedding_projection.audio_aggregate_embed.weight [2048, 188160]` + bias `[2048]`
- 188160 = 49 taps × 3840 hidden.

## Math (DualLinearProjection.forward, comfy/text_encoders/lt.py:115-128)
1. `source_dim = 3840`; `movedim(1,-1)`: `[B,49,S,3840] -> [B,S,3840,49]`.
2. Per-(token s, tap l) RMS over the 3840 dim: `x * rsqrt(mean(x^2, dim=2) + 1e-6)`.
   bf16 chain: x^2 rounded, mean rounded to bf16, rsqrt rounded to bf16.
3. `flatten(start_dim=2)`: `[B,S,3840,49] -> [B,S,188160]`, index `p = d*49 + l`.
4. `video = Linear(188160->4096)(x * sqrt(4096/3840))`;
   `audio = Linear(188160->2048)(x * sqrt(2048/3840))`.
5. `return cat(video, audio, -1) -> [B,S,6144]`. The DiT consumes the two halves
   (v_context 4096 / a_context 2048).

## Engine
- `include/text_projection.hpp` + `src/text_projection.cpp` + 2 kernels (`text_rstd_gpu`,
  `text_agg_scatter_gpu`) + reused `gemm_bf16_bias_bf16out_bt` (production-faithful Linear,
  B in (out,in) row-major = safetensors layout, cuBLASLt BIAS epilogue).
- `text_projection_forward`: rstd -> scatter (movedim+norm+flatten+scale) -> 2 GEMMs.

## Gate `--textproj-test`
Reference `build/textref` = the REAL production `DualLinearProjection` run on GPU over
synthetic hidden states `[1,49,256,3840]` (seed 42, randn·0.3, incl. an all-zero padding
token that exercises the RMS eps path). Dumped by `text_ref.py`.
```
video : relL2=0.0000e+00 maxabs=0 bitexact=100.00% nonfinite=0
audio : relL2=0.0000e+00 maxabs=0 bitexact=100.00% nonfinite=0
TEXT PROJ TEST: PASS   (BIT-EXACT vs production)
```
The bf16 rounding chain + `d*49+l` flatten ordering + GEMM bias epilogue reproduce torch
exactly. Zero-token edge case (output = bias) matches.

## Note
Synthetic-input validation against the real production code path. A real gemma3 hidden-state
dump (end-to-end interface check) is deferred to the Steps 7-8 integration, where the text
encoder output feeds the engine directly.

**STEP 6 COMPLETE:** video VAE (6.7e-3) · audio VAE (2.96e-3) · base vocoder (6.1e-2) ·
BWE (wav48 7.2e-3, mel48 bitexact) · text projection (bit-exact) — all gated.