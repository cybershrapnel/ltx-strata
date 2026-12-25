# LTX-2.3 DiT (LTXAVModel) — C++/CUDA Port Specification

Source of truth: `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\comfy\ldm\lightricks\` (av_model.py 1123 L, model.py 1451 L,
embeddings_connector.py, symmetric_patchifier.py) + `comfy/ldm/modules/attention.py` + comfy_kitchen eager refs.
Weights: `ltx-2-3-22b-dev-Q4_K_M.gguf` (4444 tensors) + embedded config JSON (`tests/ref_model_dit_gguf_config.json`).

## 0. Model config (from GGUF `config` string, AVTransformer3DModel)

| Key | Value | Meaning |
|---|---|---|
| num_attention_heads / attention_head_dim | 32 / 128 | video: hidden 4096 |
| audio_num_attention_heads / audio_attention_head_dim | 32 / 64 | audio: hidden 2048 |
| num_layers | 48 | transformer blocks |
| input/final channels | 128 / 128 | latent ch (patchify_proj / proj_out) |
| cross_attention_dim | 4096 | text ctx (video); audio ctx = 2048 |
| qk_norm / standardization_norm | rms_norm / rms_norm | eps 1e-6 (std), **1e-5 (q/k norm)** |
| positional_embedding_theta / max_pos | 10000 / [20, 2048, 2048] | video RoPE (t,h,w); audio [20]; causal_temporal |
| audio_audio_cross_attention_dim | 2048 | AV-CA shared geometry |
| use_audio_video_cross_attention | true | a2v + v2a per block |
| activation_fn | gelu-approximate | (code actually uses `F.gelu` default = **erf-exact**) |
| attention_bias | true | all q/k/v/to_out have bias |
| adaln: num_embeds_ada_norm 1000, timestep_scale_multiplier 1000 | | timestep embedder |
| apply_gated_attention | true | per-head gates `2*sigmoid` |
| cross_attention_adaln | true | 9-row ada tables (+3 for cross-attn Q) |
| connectors | 8×(audio+video) 1D blocks, 128 registers, gated attn, connector_positional max_pos [4096] | embeddings_connector.py |

## 1. GGUF storage rules (CRITICAL)

- **2D weights stored TRANSPOSED**: `(in_features, out_features)` — torch `nn.Linear` computes with `(out, in)`.
  Verified: `ff.net.0.proj [4096,16384]`→linear (16384,4096); `to_gate_logits [4096,32]`→(32,4096);
  `scale_shift_table [4096,9]`→(9,4096); `patchify_proj [128,4096]`→(4096,128); `audio_to_video_attn.to_q [4096,2048]`→(2048,4096).
  1D tensors (norms, biases) as-is. Engine must transpose on dequant/use.
- Quant types: Q4_K (1214), Q6_K (326), Q5_K (204), F32 (2672), BF16 (28). Attn/FF weights are Q5_K/Q6_K/Q4_K;
  tables/norms/biases F32; patchify_proj/proj_out BF16.
- Dequant kernels: DONE + bit-exact (Step 3/4). NVFP4 (gemma TE): DONE + bit-exact (Step 5a).

## 2. Tensor inventory map (4444 names → roles)

Per block N (0..47), 86 tensors:
- `transformer_blocks.N.attn1.{to_q,to_k,to_v,to_out.0}.weight[+bias]` — video self-attn (4096³, bias ✓)
- `transformer_blocks.N.attn1.{q_norm,k_norm}.weight [4096]` — FULL-dim RMSNorm (eps 1e-5, affine) — NOT per-head
- `transformer_blocks.N.attn1.to_gate_logits.weight [32,4096]+bias[32]` — per-head gate (input = attn1 INPUT x)
- `transformer_blocks.N.attn2.*` — video text cross-attn (q 4096, kv ctx 4096)
- `transformer_blocks.N.audio_attn1.*` (2048²), `audio_attn2.*` (q 2048, ctx 2048)
- `transformer_blocks.N.audio_to_video_attn.*` — Q video 4096→2048 (32×64), KV audio 2048→2048
- `transformer_blocks.N.video_to_audio_attn.*` — Q audio 2048→2048, KV video 4096→2048
- `transformer_blocks.N.ff.net.0.proj.weight [16384,4096]+bias` — GEGLU proj (value=first 8192, gate=last 8192)
- `transformer_blocks.N.ff.net.2.weight [4096,16384]+bias` — FF out; `audio_ff.*` same at 2048 (inner 8192)
- `transformer_blocks.N.scale_shift_table [9,4096]` — rows: 0=shift_msa 1=scale_msa 2=gate_msa 3=shift_mlp 4=scale_mlp 5=gate_mlp 6=shift_q 7=scale_q 8=gate_xattn
- `transformer_blocks.N.audio_scale_shift_table [9,2048]` — same layout
- `transformer_blocks.N.prompt_scale_shift_table [2,4096]` (row0=shift_kv, row1=scale_kv) + `audio_prompt_scale_shift_table [2,2048]`
- `transformer_blocks.N.scale_shift_table_a2v_ca_audio [5,2048]` — rows 0,1=a2v (scale,shift)… actually [:4] slices [0:2]=a2v(scale,shift), [2:4]=v2a(scale,shift), [4:]=gate
- `transformer_blocks.N.scale_shift_table_a2v_ca_video [5,4096]` — same slicing
Model-level:
- `adaln_single.{0..5?}.timestep_embedder.linear_{1,2}.{weight,bias}` — 8 variants (video/audio × cond/uncond/etc — map via _prepare_timestep)
- `scale_shift_table [4096,2]`, `audio_scale_shift_table [2048,2]` — input standardization (model-level)
- `patchify_proj [4096,128]`, `proj_out [128,4096]`, `audio_patchify_proj`, `audio_proj_out` — BF16
- `audio_embeddings_connector.transformer_1d_blocks.{0..7}.*` + `video_embeddings_connector.…` — 8 blocks each:
  attn1.{to_q,to_k,to_v,to_out.0}, q_norm/k_norm, to_gate_logits, ff.net.0.proj/net.2, scale_shift_table, norm(s)
- `text_embedding_projection`?? — NO: that's the separate projection safetensors (gemma→4096/2048)

## 3. Block forward (BasicAVTransformerBlock.forward — inference path, in_training=False)

Inputs: vx [B,Tv,4096], ax [B,Ta,2048], contexts, timesteps (CompressedTimestep for video), pos-embeds.
ada_values(table, timestep, indices) = (table[indices] + timestep.reshape(B,F,9,-1)[:,:,indices,:]).unbind(2)
— CompressedTimestep: compute per-FRAME then spatially expand (patches_per_frame identical within frame).

```
# VIDEO
vshift,vscale = ada(scale_shift_table, v_t, slice(0,2))          # rms_adaln inputs
norm_vx = rms_adaln(vx, vscale, vshift)                          # ck fused: rmsnorm(vx)*(1+scale)+shift, eps 1e-6
attn1_out = attn1(norm_vx, pe=v_pe)                              # §4
vx += attn1_out * ada(scale_shift_table, v_t, slice(2,3))        # gated residual (gate row 2)
vx += text_xattn(vx, v_context, attn2, ...)                      # §5
# AUDIO (mirror with audio_scale_shift_table / audio_attn1 / audio_attn2 / a_timestep)
...
# AV CROSS (run_a2v = vx && ax; run_v2a = ax && vx)
ax_norm3 = rms_norm(ax)                                          # plain, eps 1e-6
a2v: v_s,v_sh = ada(a2v_ca_video[:4], v_cross_ts)[:2]; a_s,a_sh = ada(a2v_ca_audio[:4], a_cross_ts)[:2]
     vx_scaled = rms_adaln(vx, v_s, v_sh); ax_scaled = ax_norm3*(1+a_s)+a_sh   # NOTE audio side uses PLAIN rms_norm math
     out = audio_to_video_attn(vx_scaled, context=ax_scaled, pe=v_cross_pe, k_pe=a_cross_pe)
     vx += out * ada(a2v_ca_video[4:], v_cross_gate_ts)[0]
v2a: mirror (audio queries): ax_scaled = ax_norm3*(1+a_s')+a_sh' (slices [2:4]); vx_scaled = rms_adaln(vx, v_s2, v_sh2) ([2:4])
     out = video_to_audio_attn(ax_scaled, context=vx_scaled, pe=a_cross_pe, k_pe=v_cross_pe)
     ax += out * ada(a2v_ca_audio[4:], a_cross_gate_ts)[0]
# FF (both streams)
vx_scaled = rms_adaln(vx, ada(slice(3,5))[1], ada(slice(3,5))[0])   # shift= row3, scale= row4
vx += ff(vx_scaled) * ada(scale_shift_table, v_t, slice(5,6))[0]    # GEGLU FF §6
# audio FF same (audio tables)
```
Order NOTE: self-attn → text x-attn → AV-CA → FF. Residuals are IN-PLACE (vx.addcmul_/add_).

## 4. Attention (lightricks CrossAttention, model.py:427)

```
q = to_q(x); k = to_k(ctx); v = to_v(ctx)            # bias=True, x = attn input (post rms_adaln)
q = q_norm(q)   # RMSNorm FULL inner_dim, eps=1e-5, affine weight — spans all heads!
k = k_norm(k)
if pe: q,k = apply_rope_qk(q,k,pe)   (self-attn)  |  q=rope(q,pe); k=rope(k,k_pe)  (cross)
out = optimized_attention(q,k,v,heads,mask)          # comfy backend (sdpa/flash); softmax(QK^T*scale)V
if gate: out = out.view(B,T,H,D) * (2*sigmoid(to_gate_logits(x))).unsqueeze(-1); out = out.view(B,T,H*D)
return to_out(out)
```
- STG skip option exists (stg_skip_self_attn → out=v) — NOT used by our workflow; ignore.
- a2v/v2a use heads=32, dim_head=64 (audio geometry) even though query is video 4096→2048 proj.
- rope: **LTX-2.3 config `rope_type: "split"` → ALL rope is split-half** (interleaved apply_rope1 is dead code here).
  **Freqs construction** (model.py `_precompute_freqs_cis`/`generate_freqs`/`freqs_cis_matrix`):
  indices_grid is CHANNEL-FIRST `[B, n_pos, S, (2)]` (config `use_middle_indices_grid: true` → (start,end) pairs averaged);
  indices = theta^linspace(0,1,dim//(2·n_pos))·π/2 (f32); angle = index·(2·coord/max_pos − 1) — note coord/max_pos ∈ [0,1]
  mapped to [−1,+1]; video: dim 4096, n_pos 3 → 682 indices ×3 + **2 identity pad pairs prepended** = 64 pairs/head;
  audio: dim 2048, n_pos 1 → 1024 ×1, pad 0 → 32 pairs/head; av-cross: time-only coords (÷frame_rate), dim 2048.
  cos/sin computed f32 then **cast to bf16** (out_dtype); rotation = [[cos,−sin],[sin,cos]] per pair, laid out
  `[B,S,H,p,2,2]`; apply_rotary_emb reshapes x to (B,S,H,D) first.
- **RoPE kernel — GATE PASSED (2026-12-24), bit-exact vs production DISPATCH** (video [2,37,32,128] 0/303k,
  audio [2,101,32,64] 0/414k). Dispatch chain (rope_chain_probe2: candB 0 mismatches): **both products rounded to
  bf16, sum in f32, single final rounding**: o0 = bf16(bf16(cos·f) − bf16(sin·s)); o1 = bf16(bf16(sin·f) + bf16(cos·s)).
  (eager differs on ~23-25% of elems — probe technique was essential again.) Kernel: `rope_split_half_bf16_gpu`.

## 5. Text cross-attention with adaLN (apply_cross_attention_adaln, model.py:595)

```
shift_kv, scale_kv = (prompt_scale_shift_table[None,None] + prompt_timestep.reshape(B,Tp,2,-1)).unbind(2)
attn_input = rms_adaln(x, q_scale, q_shift)                    # q rows = scale_shift_table slice(6,9) → (shift_q, scale_q, gate)
ctx_mod = context * (1 + scale_kv) + shift_kv                  # PLAIN math (not ck fused)
out = attn(attn_input, context=ctx_mod, mask=attention_mask) * q_gate
```
prompt_timestep: from prompt_scale_shift_table path — per-token text embeddings modulated (Tdim=2).

## 6. FeedForward — LTX FeedForward (model.py:316), NOT attention.py's GEGLU
**CORRECTION (2026-12-25):** av_model.py imports FeedForward from lightricks/model.py — it is a
plain MLP with **tanh-approximate GELU**; the `glu=True` kwarg is IGNORED. The earlier "GEGLU
value*gelu(gate), erf" note was from attention.py (wrong class) — disproven by the shape dump
(proj/net.2 numels are EQUAL, impossible for GEGLU-chunk) and confirmed by model.py:316-331.

```
p   = net.0.proj(x)                    # GELU_approx.proj: Linear(dim -> 4*dim) + bias
h   = F.gelu(p, approximate="tanh")    # 0.5*p*(1+tanh(sqrt(2/pi)*(p + 0.044715*p^3)))
out = net.2(h)                         # Linear(4*dim -> dim) + bias
```
- Inference path is FUSED: `comfy.ops.linear_input_act(net[2], net[0].proj(x), "gelu_tanh")`
  — activation applied inside the fused op; semantics = net.2(gelu_tanh(proj(x))).
- Shapes (verified from GGUF; **flat buffer = ORIGINAL (out,in) row-major — the declared (in,out)
  shape is a converter mislabel**, verified vs production ca_* dumps 2026-12-23): video proj
  flat (16384,4096)+bias[16384], net.2 flat (4096,16384)+bias[4096]; audio proj flat (8192,2048),
  net.2 flat (2048,8192). Production Linear = `F.linear(x, flat_as_(out,in))` = `x @ flat.T` →
  engine uses **gemm_bf16_bias_bf16out_bt** (B = flat (N=out, K=in)).
- gelu_tanh kernel: torch bf16 F.gelu semantics = f32-through, single bf16 rounding at store
  (same structure as the gated gelu_erf kernel). GATE vs torch required (new kernel).

## 7. Stateless op math (exact rounding chains for bit-exact kernels)

torch bf16 elementwise: compute f32 → round RNE to bf16 per op. Reductions (mean) accumulate f32 → round once.
- `rms_norm(x, eps)`: **fused f32-through, SINGLE bf16 rounding at store**: r = rsqrtf(mean_f32(x²)+eps);
  out = bf16(x_f32 * r) [weighted: bf16(x_f32 * r * w_f32)]. Verified bit-exact vs torch F.rms_norm (2M elems, 0 flips;
  weighted variant: 5/2M 1-ulp boundary flips from reduction order — tolerated).
- `rms_adaln(x, scale, shift, eps)` — **TWO SEMANTICS, kernel targets PRODUCTION dispatch**:
  * eager ref (comfy_kitchen/backends/eager/adaln.py): per-op bf16 rounding (norm→bf16, ×(1+scale)→bf16, +shift→bf16).
  * production dispatch (CUDA fused kernel, identified empirically via rms_chain_probe.py): **all-f32-through,
    single bf16 rounding at store**: out = bf16(x*r*(1+scale)+shift) with __fmul_rn/__fadd_rn (no FMA contraction).
  * dispatch ≠ eager on 43% of elements (≤2 ulp) — kernel matches dispatch (37/2M residual boundary flips = reduction order).
  * **WARNING: other ck fused ops (apply_rope1 / apply_rope_split_half) likely ALSO differ dispatch-vs-eager —
    rope gate MUST compare against production dispatch (same probe technique), not just eager.**
- `gelu_erf(x)`: bf16(0.5*x*(1+erf(x/√2))) f32-through — bit-exact vs F.gelu (1M elems, 0 flips).
- `gate`: s = bf16(1/(1+expf(-x))); out = 2*s (×2 exact) — bit-exact vs 2*sigmoid (1M elems, 0 flips).
- Validation refs (venv python): torch.nn.functional.rms_norm / comfy_kitchen rms_adaln (dispatch AND eager) / F.gelu.

## 8. Timestep / adaLN plumbing

- `adaln_single.*`: timestep embedder (linear_1 → GELU? → linear_2 — verify in model.py AdaLayerNormSingle ~L167-237)
  produces per-token/per-frame ada embeddings [B, T, 9*dim]?; timestep_scale_multiplier 1000, num_embeds 1000 (sinusoidal?).
- Video ada is CompressedTimestep: per-FRAME [B, F, 9*4096] → expand_for_computation computes ada per frame then
  unsqueeze/expand/reshape to per-token. Audio: plain per-token (verify _prepare_timestep).
- Cross-attn prompt timesteps: [B, Tp, 2*dim] (shift/scale per text token) + gates from main table slice(6,9).
- AV-CA timesteps: v_cross_scale_shift_timestep / a_cross_* / *_gate_timestep — separate compressed tensors (verify _prepare_timestep).

## 9. Pipeline (LTXAVModel.forward, av_model.py:1074+)

```
_process_input(x, keyframes, denoise_mask)        # patchify video+audio (symmetric_patchifier), standardization tables
_prepare_timestep(timestep, B, dtype)             # embedders → CompressedTimestep(video) + plain(audio) + cross timesteps
_prepare_context(context, B, x)                   # text embeds (from projection model) → v/a contexts
_prepare_positional_embeddings(pixel_coords, fps) # v_pe (3D rope), a_pe (1D), av-cross time-only freqs (÷frame_rate, middle indices)
_process_transformer_blocks(x, context, ...)      # 48× BasicAVTransformerBlock (av_model.py:914-1035 — streaming/prefetch structure)
_process_output(x, embedded_timestep, ...)        # proj_out (+audio_proj_out), unpatchify
```
### 9.1 Full-forward contract (read + verified 2026-12-24 — Steps 7-8 blueprint)

Master orchestration `LTXBaseModel._forward` (model.py:978): `_process_input` -> `_prepare_timestep` ->
`_prepare_context` -> `_prepare_attention_mask` -> `_prepare_positional_embeddings` -> `_build_guide_self_
attention_mask` -> `_process_transformer_blocks` -> `_process_output`. `LTXAVModel.forward` (av_model.py:1074)
splits a `(v_timestep, a_timestep)` tuple then calls `super().forward`.

PROCESS_INPUT (av_model.py:687 / model.py:1114):
- `x = [vx, ax]`. **DiT latent vx=[B,128,16,8,12]** (NOT the VAE 16x24 — see upscaler), ax=[B,8,126,16].
- VIDEO patchify: `SymmetricPatchifier(1)` -> `_patch_size=(1,1,1)` (patch_size=1, model.py:1112). rearrange
  `"b c (f p1)(h p2)(w p3) -> b (f h w)(c p1 p2 p3)"` => tokens = f*h*w = 16*8*12 = **1536**, token_ch=128.
  `patchify_proj` Linear(128->4096) [BF16, declared (in,out)=(128,4096)]. `apply_keyframes_abs_pos_embedding`
  = NO-OP without keyframes (confirm at build). NO input standardization (scale_shift_table = OUTPUT adaLN).
- AUDIO patchify: `AudioPatchifier(1)` rearrange `"b c t f -> b t (c f)"` => [B,126,128]; `audio_patchify_proj`
  Linear(128->2048). start_end=True => a_latent_coords carries [start,end] second-timings.
- **2x LATENT UPSCALER (CONFIRMED in workflow: LTXVLatentUpsampler + LatentUpscaleModelLoader nodes):**
  the DiT samples latent 8x12 (=1536 tok); the x2 LatentUpsampler (72 tensors, spatial_scale 2.0) lifts it
  to the VAE latent 16x24 -> VideoVAE (32x) -> 768x512. Workflow has TWO SamplerCustomAdvanced (base 8 +
  refine 3 sigmas) + RandomNoise + CFGGuider x2 + LTXVImgToVideoInplace (I2V) + LTXVChunkFeedForward +
  LTXVSeparateAVLatent/ConcatAVLatent. Exact sampler<->upsampler link order: trace at end-to-end (8c).

PREPARE_TIMESTEP (av_model.py:740): 8 AdaLayerNormSingle embedders; timestep_scale_multiplier=1000,
av_ca_factor=1000/1000=1. Video = CompressedTimestep (per-frame ppf); audio/prompt plain. Returns
`[v_t,a_t,cross_av_ss[4],v_prompt,a_prompt]` + `[v_embedded,a_embedded]`. Scheduler 5c builds embedders+ada.

PREPARE_CONTEXT (av_model.py:851) + preprocess_text_embeds (av_model.py:585): DualLinearProjection out
[B,S,6144] is flagged `unprocessed_ltxav_embeds=True`; model_base.py:1263 -> preprocess_text_embeds(ctx,
unprocessed=True) -> split[4096|2048] -> caption_projection/audio_caption_projection (caption_proj_before_
connector=True) -> video/audio_embeddings_connector -> cat. **OPEN: connector effect on the dumped
v_context/a_context ([1,1024,4096]/[1,1024,2048], Tp=1024, NO +128 registers). DiT-forward/sampling gates
use the DUMPED contexts directly; the connector only matters to reproduce them from text (end-to-end 7d).**

PREPARE_POSITIONAL_EMBEDDINGS (av_model.py:875): v_pe (3D split), a_pe (1D), av-cross time-only freqs
(v_coords t *= 1/frame_rate, middle indices). Scheduler 5c builds these.

PROCESS_TRANSFORMER_BLOCKS (av_model.py:914): plain 48x loop == dit_block_forward contract (BUILT, act5d).
Per block: resolve weights_i + ada_expand(v_timestep,table_i)/audio/av_ca/prompt — **ada is PER-BLOCK**
(each block has its own scale_shift_tables); the timestep EMBEDDINGS are shared across blocks.

PROCESS_OUTPUT (av_model.py:1035 / model.py:1423):
- VIDEO: v_embedded CompressedTimestep.expand(); scale_shift = model `scale_shift_table[4096,2]` + embedded;
  `norm_out` (LayerNorm affine=False, no weights); x*(1+scale)+shift; `proj_out` Linear(4096->128); unpatchify
  `"b (f h w)(c p q) -> b c f (h p)(w q)"` -> [B,128,16,8,12].
- AUDIO: `audio_norm_out`; `audio_scale_shift_table[2048,2]` + a_embedded; `audio_proj_out` Linear(2048->128);
  AudioPatchifier.unpatchify `"b t (c f) -> b c t f"` -> [B,8,126,16]. recombine -> [vx,ax].

### 9.2 Steps 7-8 build plan (sequential, one gate at a time)
- **7a. DONE** (`60de3c9`): `dit_model.hpp/cpp` — the 48x dit_block_forward loop over patchified tokens
  (per-block weight resolution + 6 adaLN tables + per-token ada expansion from the shared timestep
  embeddings). `--ditmodel-test` smoke gate PASS (all 48 blocks resolve+run, finite). Patchify/unpatchify
  + output adaLN/proj_out live in the latent<->latent wrapper (7c+).
- **7b. DONE** (`13622d0`): patch5d extended so the LAST block writes out_vx47/out_ax47; runner waits for
  the full forward; re-ran the ref prompt on :8189. `--ditmodel-test` full-forward gate PASS vs production
  post-48-block: vx relL2=4.04e-3, ax relL2=4.03e-3 (thr 5e-2); block-0 2.5e-3 -> full 4.0e-3 (minimal
  accumulation). av_model.py restored pristine; server stopped.
- **7c. DONE** (`5eb3d16` wrapper, `ffb4d84` sampler/RNG, `bb5060b` replay): euler_ancestral_RF loop
  (base 8 + refine 3 sigmas, CFG=1.0) + seeded noise (CPU MT19937+cephes / CUDA Philox, bit-exact);
  `--traj-test` full base replay vs production PASS (final relL2 2.92e-2, thr 5e-2).
- **7d. DONE** (`connector.hpp` + dit_block.cpp): caption_projection is the IDENTITY (config-verified);
  embeddings connectors (8+8 gated blocks, 1D split rope, register pad) reproduce the production
  contexts; `--conn-test` PASS (relL2 4.16e-3; cond_out halves bit-exact vs dump5d v/a_context).
- **8a. DONE** (`latent_upsampler.hpp/cpp` + kernels): LatentUpsampler (x2) 8x12 -> 16x24 (72 tensors);
  `--ups-test` PASS (relL2 2.53e-2, thr 5e-2). Two fixes: GroupNorm affine staged to device (host-mapped
  safetensors unreadable by kernels) + conv3d ZERO temporal padding (torch Conv3d parity, not the VAE's
  replicate-edge). See "8a DONE" below.
- **8b.** ffmpeg mux (VideoVAE frames + BWE wav48 -> mp4).
- **8c. IN PROGRESS** — End-to-end: text -> base sample -> upscale -> refine sample -> video/audio VAE -> vocoder/BWE ->
  mux; validate vs ref_ltx23_121f.mp4 (same seed => near-bit-exact latent; decode chain already gated).
  - **8c-1. DONE** (`--refine-test` in main.cpp): refine-stage replay — 3 steps at the upscaled geometry
    (Tv=6144, F16 H16 W24), freshly-built rope PE, dumped refine input (dump6d traj_c1_x_in) — PASS vs
    production traj_c1 (final relL2 **8.68e-3**, thr 5e-2). Also proves the PE-build H/W convention (base-PE
    rebuild differs from dump5d v_pe by only 1 bf16 ULP, maxabs 0.0039, 0 structural) + the refine noise
    indexing (fresh per-sampler generator, draw_index = step). See "8c-1 DONE" below.
  - **8c-2. DONE** (`--handoff-test` + `--pipe-test`): full latent pipeline: engine base sampler ->
    un_normalize -> upscale -> normalize -> concat base audio -> CONST noise_scaling -> engine refine.
    **Handoff root-caused + noise verified (2026-12-24).** The refine sampler's input `x` is NOT the clean
    upscaled latent: comfy `KSAMPLER.sample` builds it via `noise_scaling(sigmas[0], noise, latent_image)`
    (samplers.py:1004->1016) and LTXV uses the CONST model_sampling, `noise_scaling(s,n,lat) = s*n + (1-s)*lat`
    (model_sampling.py:94). So refine `x_in = 0.8025*noise + 0.1975*concat(normalize(up_out), base_audio)` —
    verified in Python vs dump6d `traj_c1_x_in` (relL2 3.2e-4; audio 3.2e-8 bit-exact, video 3.3e-4 from bf16
    up_out). `initial_noise_packed_f32_sz` generalized to the refine AV shape (video 786432 + audio 16128, one
    shared MT generator, video first); `--rng-refine-test` gate PASS bit-exact (0/802560).
    **Handoff gate DONE** (`--handoff-test`, commit 125fdfc): new CT-layout kernels `normalize_ct_gpu` /
    `unnormalize_ct_gpu` (bf16 two-rounding per-channel stats; `__fdiv_rn` keeps the division IEEE under
    kernels.cu fast math) + the CONST f32 blend reproduce the FULL refine input bit-exactly:
    un_normalize(bf16 base video) == dump8a `up_in` (0/196608 mismatches) and x_in == dump6d
    `traj_c1_x_in` at **100.00% bit-exact** (video + audio).
    **Full-chain gate DONE** (`--pipe-test`): the engine's own pipeline (base sampler -> un_normalize ->
    upscaler -> normalize_ct -> concat -> noise_scaling -> refine sampler) from seed 42 + dumped
    conditioning tracks production at every boundary: gate1 base x7 relL2=**2.92e-2** (thr 5e-2, same as
    7c-3), gate2 engine-built x_in **9.21e-3** (thr 1e-1 — the 0.1975x latent blend shrinks the propagated
    base error), gate3 refine final x2 **3.13e-2** (thr 2.5e-1; per-step 1.02e-2 / 2.27e-2 / 3.13e-2,
    no divergence). 8c-2 COMPLETE.
  - **8c-3. DONE** (`--decode-test`): decode-chain wiring on the REAL production refine latent
    (dump6d traj_c1_x2 -> build/dump8d via decode_ref.py/decode_ref_aud.py). Video: production
    VAEDecodeTiled != whole decode (5.13e-2 relL2 in production itself — visible seams), so the engine
    replicates the tiler: 2 W-tiles [0:16)+[14:24) (tile=(256,16,16), overlap=(1,2,2) after
    temporal/spatial compression 8/32) + `tile_blend_w_gpu` linear-feather blend (f32 accumulate).
    Gate: whole 3.34e-2, **tiled 3.36e-2** (thr 5e-2). Audio: full chain (audio VAE -> vocoder ->
    BWE) vs production on the real latent = 2.73e-1 (thr 3.5e-1) — root-caused: engine mel is 3.1e-3
    off (f32-vs-bf16 audio VAE), the high-gain vocoder amplifies ~85x on structured audio
    (isolation: engine vocoder on PRODUCTION mel = 5.5e-2, same as synthetic gate); diff is
    noise-like (corr 0.963, no gain error, 74% broadband). Engine audio = higher-precision
    rendering of the same latent; bf16-emulation remains an option if exact-reference parity is
    ever required. Process note: raw decode output is ~[-1.7,1.7] — the node's process_output
    ((x+1)/2 clamp) belongs to the mux step (8b), not the decode gate.
- Chunking: ref = 16 latent frames < max_pos[0]=20 -> SINGLE window; temporal sliding-window chunking is a
  later feature for longer videos (chunk_manager.cu is currently a 3-line stub).

### 9.3 Step 7c sampler + flow blueprint (traced 2026-12-24)

LTX uses `ModelType.FLOW_AV` -> `class ModelSampling(ModelSamplingAV, CONST)` (model_base.py:158-163).

**Flow math** (comfy/model_sampling.py):
- **CONST** (86): model predicts VELOCITY v.
  - `calculate_input(sigma, noise) = noise` (identity).
  - `calculate_denoised(sigma, v, x) = x - v*sigma`  =>  x0 = x - v*sigma.
  - `noise_scaling(sigma, noise, x0) = sigma*noise + (1-sigma)*x0`  (forward process; initial latent; x0=0 for t2v).
  - `inverse_noise_scaling(sigma, latent) = latent/(1-sigma)`.
- **ModelSamplingDiscreteFlow** (294): `timestep(sigma) = sigma*multiplier` (multiplier=1000);
  `sigma(timestep) = time_snr_shift(shift, timestep/multiplier)`.
- **time_snr_shift(alpha, t)** (289): `alpha*t/(1+(alpha-1)*t)` (returns t if alpha==1).
- **ModelSamplingAV** (338): audio rides the video schedule scaled by `audio_scale = shift/audio_shift`.

**Sampler** = `comfy/k_diffusion/sampling.py:217 sample_euler_ancestral` (KSampler dispatches
`getattr(k_diffusion_sampling, "sample_"+name)`, samplers.py:1044; LTX sigma is NOT CONST so the generic
path runs, NOT sample_euler_ancestral_RF):
```
for i in range(len(sigmas)-1):
    v        = model(x, sigmas[i])          # DiT forward -> velocity (latent<->latent wrapper)
    denoised = x - v*sigmas[i]              # CONST.calculate_denoised
    sigma_down, sigma_up = get_ancestral_step(sigmas[i], sigmas[i+1], eta=1)
    if sigma_down == 0:
        x = denoised
    else:
        d  = (x - denoised)/sigmas[i]       # to_d == v
        dt = sigma_down - sigmas[i]
        x  = x + d*dt + noise_sampler(sigmas[i], sigmas[i+1])*s_noise*sigma_up
```
- `to_d(x,sigma,denoised) = (x-denoised)/sigma` (sampling.py:63).
- `get_ancestral_step(sf, st, eta)` (68): `sigma_up = min(st, eta*sqrt(st^2*(sf^2-st^2)/sf^2))`,
  `sigma_down = sqrt(st^2 - sigma_up^2)`; eta=0 -> (st, 0).
- `default_noise_sampler(x, seed)` (78): seeded `torch.randn(x.size(), generator=generator)`;
  **bit-exactness hinges on reproducing torch's seeded RNG** (the crux of 7c-2/7c-3).
- Model call: `model(x, sigma)` = CFGGuider(cfg=1.0) -> predict_noise -> calculate_denoised -> x0.

**Output path** (per step, after the 48-block loop): video `model.py:1423 _process_output` =
`scale_shift_table + embedded_timestep` -> shift/scale -> `norm_out` LayerNorm -> `x*(1+scale)+shift`
-> `proj_out` Linear(4096->128) -> unpatchify. Audio mirrors (`audio_norm_out`/`audio_proj_out`, 2048->128).
The DiT output is the VELOCITY; the sampler converts to x0 via CONST.

**Output adaLN detail (shapes nailed 2026-12-24):** `embedded_timestep` = the RAW adaln_single emb
(PixArtAlphaCombinedTimestepSizeEmbeddings, model.py:246 SECOND return), shape (B,dim) -> view(B,1,dim).
Output adaLN weight `scale_shift_table` (2,dim)[video] / `audio_scale_shift_table` (2,2048)[audio]
(created in `_init_output_components`, av_model.py:629): `sst[None,None] + emb[:,:,None]` = (B,1,2,dim) ->
`shift = sst[0]+emb`, `scale = sst[1]+emb`, both PER-BATCH (broadcast over all Tv/Ta tokens). av_model.py:1035
splits x=(vx,ax) + emb=(v_emb,a_emb): video via `super()._process_output`, audio via `audio_norm_out` ->
`ax*(1+a_scale)+a_shift` -> `audio_proj_out` -> `a_patchifier.unpatchify(channels, freq)`.

**7c-1 GGUF tensor map (all confirmed present):** patchify `patchify_proj.{weight,bias}` (128->4096),
`audio_patchify_proj.{weight,bias}` (128->2048); output adaLN `scale_shift_table` (2,4096),
`audio_scale_shift_table` (2,2048); output proj `proj_out.{weight,bias}` (4096->128),
`audio_proj_out.{weight,bias}` (2048->128); timestep embedders `adaln_single.emb.timestep_embedder.
linear_1/2.{weight,bias}` + `audio_adaln_single.emb.timestep_embedder.linear_1/2.{weight,bias}`.
`norm_out`/`audio_norm_out` = LayerNorm(elementwise_affine=False, eps 1e-6) — NO weights.
**Output adaLN emb = the RAW `adaln_single.emb` output (B,4096) = timestep_embedder(timestep)** — distinct
from the 9-row block `v_timestep` (which is adaln_single.linear(silu(emb))). The timestep_embedder MLP
(sinusoidal -> linear_1 -> act -> linear_2) must be stood up to produce it.

**Timestep embedder structure (model.py:55-206, verified):**
- Sinusoidal `get_timestep_embedding(t, dim=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1, max_period=10000)`:
  `half=128`; `exp_i = exp(-ln(10000)*i/(128-0))`; `e = t*exp_i`; `cat([sin(e),cos(e)])` then flip -> `[cos(e),sin(e)]` (256).
- `Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)` -> (N,256).
- `TimestepEmbedding(in=256, time_embed_dim=dim)`: `linear_1` 256->dim -> SiLU -> `linear_2` dim->dim -> emb (N,dim).
- Video dim=4096 (`adaln_single.emb.timestep_embedder.linear_1/2`), audio dim=2048 (`audio_adaln_single.emb...`).
- `norm_out`/`audio_norm_out` = `torch.nn.functional.layer_norm` (no affine, eps 1e-6) — engine uses `layernorm_f32_gpu`
  (bf16 tokens -> f32 -> LN -> bf16). **RESOLVED at 7c-1 gate D: accumulation matches production (relL2 1.75e-5, 99.99% bitexact).**
- Kernel map: patchify_proj/proj_out/linear_1/linear_2 = `gemm_bf16_bias_bf16out`(+`_bt`); SiLU = `silu_bf16_gpu`.

**Sub-steps:** 7c-1 latent<->token wrapper — **DONE**; 7c-2 euler_ancestral sampler + flow + seeded noise — **DONE**;
7c-3 production trajectory dump + replay gate — **DONE**.

**7c-1 DONE (2026-12-24) — `dit_wrapper.hpp/cpp` + `--ditwrap-test`.** New production capture
(`patch5d_v5.py`: hooks at forward entry + `_process_output` dump `lat_v/lat_a/v_ts/a_ts/v_emb/a_emb/
out_v_lat/out_a_lat`; v_ts=a_ts=1.0 f32; ts_input = 1.0*1000). GGUF facts (probe7c): Linear weights
BF16 (type 30), biases + sst tables F32 (type 0); **GGUF offsets are relative to the data-region start**
(`data_offset_` in gguf.cpp) — the two top-level `scale_shift_table`s carry offsets 0/16384, engine reads
them correctly via `tensor_data()`. Gate results vs production (thr: A/B 1e-2, C 5e-3, D 1e-2, E 5e-2):
- A  v_temb vs v_emb      relL2=1.39e-4 (67% bitexact)   A2 vs v_timestep 2.99e-4 (98%)
- B  a_temb vs a_emb      relL2=3.90e-5 (75%)            B2 vs a_timestep 1.63e-5 (99.5%)
- C  patchify_v 2.67e-3;  patchify_a **bit-exact**
- D  output_v 1.75e-5 (99.99%); output_a **bit-exact**  -> output adaLN path CONFIRMED
- E  FULL wrapper (patchify->48 blocks->output): v 6.91e-3, a 6.81e-3  -> **PASS**

**7c-2 DONE (2026-12-24) — `dit_rng.{hpp,cpp}` + `dit_sampler.{hpp,cu}` + `--sampler-test`: ALL BIT-EXACT, PASS.**
The central 7c risk (reproducing production's seeded RNG) is resolved on both streams:
- **CPU initial noise** (`prepare_noise` -> `torch.manual_seed(42)` -> `randn(f32, device="cpu")` ->
  `.to(bf16)`; video 196608 drawn first, then audio 16128, SAME generator): MT19937 `init_genrand` +
  standard twist/temper; uniform = `(temper(w) & 0xFFFFFF) * 2^-24` (torch `uniform_real_distribution<float>`
  low-24 bits — verified vs `torch.rand`); `NormalFill16` (size>=16 path, AVX2 cephes variant):
  `u1=1-u[j]; u2=u[j+8]; r=sqrtf(-2*log256(u1)); theta=f32(2pi)*u2; out[j]=r*cos(theta); out[j+8]=r*sin(theta)`
  with cephes `log256_ps`/`sincos256_ps` ported scalar-f32 from avx_mathfun.h (v2.5.0; per-lane IEEE ops
  make the scalar port identical to the AVX2 lanes). sizes %16==0 -> no tail redraw.
  **Gate R1: video 0/196608 + audio 0/16128 BIT-EXACT vs torch dumps** (315+ twists across the stream).
- **CUDA per-step noise** (`default_noise_sampler` -> `Generator(cuda).manual_seed(42)`; per step
  `randn(212736, f32)`): torch CUDA path = cuRAND Philox4_32_10 — per thread `curand_init(seed,
  subseq=gtid, offset)` + `curand_normal4` (Box-Muller: `u=x*2^-32+2^-33`, `v=y*(2^-32*2pi)+…`,
  `s=sqrtf(-2*logf(u))`, `__sincosf`); grid-stride unroll=4 block=256,
  `grid=min(SMs*(maxThr/256), ceil(numel/256))`; `counter_offset=((numel-1)/(256*grid*4)+1)*4`;
  draw k uses `offset = k*counter_offset`. Engine kernel replicates exactly (curand headers from pip
  `nvidia-curand-cu12` 10.3.10.19 copied into `C:\cuda129\Library\include`; CUDA 12.9 curand ==
  torch cu130 curand — algorithm frozen across versions).
  **Gate R2: draw0 + draw1 each 0/212736 BIT-EXACT vs torch dumps (offset advance confirmed).**
- **RF step** (`sample_euler_ancestral_RF` — the RF variant RUNS because LTX `model_sampling` is a
  CONST subclass; `s_noise = 1.0*noise_scale = 1.0`; `**0.5` dispatches to `sqrt_kernel_cuda`,
  `**2` -> `base*base`): torch runs each op as a SEPARATE kernel (one rounding each) — the engine
  kernel uses explicit `__fdiv_rn/__fsqrt_rn/__fmul_rn/__fadd_rn` throughout (no FMA contraction).
  **Gate R3: BIT-EXACT vs independent numpy-f32 reference (rf_ref.py) on the first base step.**
- **Fast-math finding:** `--use_fast_math` shifts `logf` by 1 ulp (`logf(0.5)`: 0xBF317217 vs IEEE
  0xBF317218) and `-prec-*` restore flags do NOT fix it (probe_fm2 verified) — removed from the global
  CUDA flags; the four pre-7c-2 `.cu` files keep it via per-source `COMPILE_OPTIONS` (their gated
  numerics are unchanged); `dit_sampler.cu` compiles IEEE-precise.
- Sampler constants: base sigmas `[1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]`
  (8 steps; last step `sigmas[i+1]==0` -> `x = denoised`, no noise); eta=1.0; CFG=1.0 single forward
  (samplers.py `sampling_function` cfg1 optimization); noise_scale/audio_shift = defaults 1.0 for LTX.

**7c-3 DONE (2026-12-24) — full base-stage sampler replay vs production: PASS (final relL2 2.92e-2, thr 5e-2).**
- Capture: `patch6d.py` (scratch; apply|restore, backup `sampling.py.bak6d`) wraps
  `sample_euler_ancestral_RF` to dump the f32 trajectory (`build/dump6d/traj_c{call}_{x_in,sigmas,x0..xN}.f32`);
  `run6d.py` queues the dump5d prompt, waits for base+refine, interrupts. Base call 0 (8 steps, x = 212736 f32),
  refine call 1 (3 steps, x = 802560 f32 = 4x video geometry 16x24 — captured for 8a). ComfyUI restored pristine.
- **Key correction found by the gate**: the empty AV latent (`EmptyLTXVLatentVideo`/`LTXVEmptyLatentAudio`) is
  **f32** (`torch.zeros` w/o dtype), so `prepare_noise`'s `.to(latent_image.dtype)` is a no-op — the sampler
  carries **RAW f32 noise** (no bf16 rounding at sampler level; `initial_noise_packed_f32` fixed accordingly).
  The bf16 cast happens at the model boundary (model input lat_v/lat_a are bf16 — confirmed via dtype-aware
  5d dump). Model input per step = bf16(x); model output v = bf16; x0 = x - v*sigma in f32; RF in f32.
- Replay (`--traj-test`, `traj_test_cmd`): per step = 8 embedders @ sigma*1000 (adaln_single_run, N=1) ->
  ada tables; patchify bf16(x); `dit_blocks_forward`; output adaLN/proj_out -> v; x0; cuRAND noise draw i;
  RF step. Results vs production per step:
  T0 x_init **bit-exact** (0/212736) | sigmas bit-exact | step relL2: 4.3e-5, 7.0e-5, 8.8e-5, 1.1e-4,
  6.9e-4, 3.7e-3, 1.4e-2, **2.9e-2** (final) — the slow growth is the expected accumulation of bf16
  GEMM-ordering error (~7e-3/step on v, diluted early by ratio~1, entering harder as ratio shrinks).
- **The entire base sampler chain (RNG -> patchify -> 48 blocks -> output -> x0 -> RF) is now validated
  end-to-end against production.** Refine-stage geometry captured (dump6d traj_c1_*) for the 8a upscaler gate.

**7d DONE (2026-12-24) — embeddings connectors (text conditioning -> DiT context): PASS (relL2 4.16e-3, thr 5e-2).**
- **Config (GGUF kv `config`)**: video connector inner 32x128=4096, audio 32x64=2048, 8 layers each,
  split rope (float64), 128 learnable registers, gated attention ON, `connector_positional_embedding_
  max_pos=[4096]`, `connector_norm_output=true`. **`caption_projection_first_linear=false` +
  `second_linear=false` + `input_norm=false` -> caption_projection is the IDENTITY** (0 caption weights
  in the GGUF — confirmed via tensor census).
- **Chain**: conditioning [B,S,6144] (DualLinearProjection output, step 6) -> split [4096|2048] ->
  (identity projection) -> connector (register-pad S->1024 -> 8x [rms_norm(eps 1e-6) -> gated self-attn
  (full-dim qk rms eps 1e-5 + 1D split rope + 2*sigmoid per-head gate from the attn INPUT) -> plain
  residual -> rms_norm -> gelu_tanh MLP (inner 4*dim) -> plain residual] -> final rms_norm) ->
  cat [B,1024,6144] -> re-split -> v_context [1,1024,4096] + a_context [1,1024,2048].
- **Capture**: `patch7d.py` hooks `preprocess_text_embeds` (dumps cond_in + cond_out); the ref prompt's
  conditioning is [1,350,6144] (350 tokens) -> connector pads to 1024 (674 register tokens). av_model.py
  restored pristine.
- **Engine**: `connector.hpp` + impl in `dit_block.cpp` (reuses the in-TU `cross_attention`/`linear`/
  `tile`). The connector attention == the DiT gated self-attention; differences: plain rms pre-norm
  (eps 1e-6 == EPS_ADALN), plain residual (no ada gate), 1D rope (`build_connector_rope` via the
  scheduler's `freq_indices`+`pe_finalize`: freqs[s,j]=idx[j]*(2s/4096-1), video I=2048->p=64,
  audio I=1024->p=32), register padding (host-side in the gate; reg data f32 [128,inner] row-major).
- **GGUF orientation**: ALL 2D weights stored [in, out] (converter mislabel; verified patchify_proj
  [128,4096], proj_out [4096,128], to_gate_logits [2048,32]) — the engine's `gemm_..._bt` convention
  applies unchanged.
- **Gate (`--conn-test`)**: engine(cond_in) vs cond_out: **relL2 4.16e-3** (57.7% bitexact, maxabs 0.75
  outlier — bf16 GEMM ordering). Cross-check: cond_out halves vs dump5d v_context/a_context (a SEPARATE
  run): **100% bit-exact** (confirms run-to-run determinism + the chain). **Text->context chain VALIDATED.**
  The gemma3 forward itself is deferred ("engine gemma3 later"); 8c consumes the dumped conditioning.

**8a DONE (2026-12-24) — LTX-2.3 spatial latent upscaler (x2): PASS (relL2 2.53e-2, thr 5e-2).**
- **Architecture** (`latent_upsampler.hpp/cpp`, 72 bf16 tensors): initial_conv Conv3d(128->1024,k3,p1) ->
  GroupNorm(32,1024,eps 1e-5,affine) -> SiLU -> 4x ResBlock(1024) [conv1->GN->SiLU->conv2->GN->SiLU(+res)]
  -> per-frame Conv2d(1024->4096,k3,p1) + PixelShuffle x2 (d2s_shuffle p1=1,p2=2,p3=2) -> 4x ResBlock(1024)
  -> final_conv Conv3d(1024->128). Geometry [1,128,16,8,12] -> [1,128,16,16,24] (T=16 untouched).
- **New kernels** (kernels.cu/hpp): `groupnorm_bf16_gpu` (affine GroupNorm, biased var, f32-through single
  rounding; `d_block_sum2` two-value block reduce), `im2col2d_k3_pl_gpu` (k=c*9+kh*3+kw), and
  `im2col_conv3d_k3_zt_pl_gpu` (Conv3d im2col with ZERO temporal padding).
- **Fix 1 — GroupNorm affine on host**: the norm weight/bias live in the host-mapped safetensors file; CUDA
  kernels cannot read host memory (illegal address). Staged into the device bias tile before each kernel
  (`gn_stage`: weight->btile, bias->btile+C). (Conv weights were already H2D-copied per call.)
- **Fix 2 — conv3d temporal padding**: vae.cpp's im2col uses temporal REPLICATE-edge (causal VAE), but the
  upscaler's plain torch Conv3d(padding=1) uses ZERO padding on all dims. The mismatch corrupted exactly the
  temporal-boundary frames (t=0/15: relL2 ~0.2, ~99% of values) while interior frames matched to bf16 noise.
  Fixed with the zero-temporal im2col; s0_convin dropped 5.8e-2 -> 2.8e-3 and the gate went 1.24 -> 2.53e-2.
- **Capture**: `patch8a.py` hooks `LatentUpsampler.forward` (dumps up_in [1,128,16,8,12] + up_out
  [1,128,16,16,24], bf16); latent_upsampler.py restored pristine. Torch reference (`ref_ups.py`) reproduces
  up_out BIT-EXACT (relL2 0) — ground truth. Engine stage dumps via env `LTX_UPS_DUMP`.
- **Gate (`--ups-test`)**: engine vs up_out **relL2 2.53e-2** (maxabs 0.047, no non-finite; thr 5e-2).
  Intermediate stages accumulate bf16/GroupNorm error (pre-res 8e-2, post-res 1.15e-1) but the final output
  lands at 2.53e-2 — under threshold, consistent with the sampler's 2.92e-2.

**8c-1 DONE (2026-12-24) — refine-stage replay (`--refine-test`): PASS (final relL2 8.68e-3, thr 5e-2).**
- **What**: replays the production refine sampler (call 1) — 3 steps, sigmas [0.8025, 0.6332, 0.3425, 0.0],
  upscaled geometry Tv=6144 (F=16, H=16, W=24), NPACK=802560 (video 786432 + audio 16128) — starting from the
  dumped refine input (dump6d `traj_c1_x_in`) and comparing each step vs `traj_c1_x0/x1/x2`.
- **Result**: step0 2.47e-3 -> step1 6.71e-3 -> step2 **8.68e-3** (maxabs 0.085, no non-finite). sigma schedule
  bit-exact. The refine stage is fully reproduced from the dumped input.
- **PE-build convention PROVEN**: the gate first rebuilds the BASE video PE (`pe_build_video` F16 H8 W12) and
  diffs it vs the dumped dump5d `v_pe`. Mismatch is 4.85% of elements but **maxabs 0.0039 = 1 bf16 ULP, 0 values
  > 0.02** => pure bf16 rounding (the dump was captured on a different GPU's cosf/sinf), NOT a geometry error.
  This pins the convention: SchedGeometry H/W == latent H/W (refine uses H=16, W=24), and the rope is built
  correctly for arbitrary geometry. (The 5c sched gate only dumped the PE; this is the first production diff.)
- **Refine noise indexing CONFIRMED**: each SamplerCustomAdvanced gets a FRESH generator (comfy `prepare_noise`
  re-seeds per call), so the refine uses `ltx_noise_cuda(802560, seed=42, draw_index=step)` with step=0..2 —
  not a continuation of the base's 0..7. Verified by the matching trajectory.
- **Contexts reused unchanged**: dump5d `v_context`/`a_context` (Tp=1024) feed the refine DiT as-is (text
  conditioning is geometry-independent); no separate refine conditioning dump needed.
- **Refine PE built, not dumped**: `pe_build_video/audio/cross_video(SchedGeometry{F16,H16,W24,Ta126,fps24})`;
  AV cross-a aliases the audio-self buffer. DiT scratch at Tv=6144 is ~1.3 GB (scores=Tv^2 fp32, ada_v 14*Tv*4096)
  — fits the 12 GB card with weights streamed per-GEMM.
- **Gate (`--refine-test <dump5d> <dump6d> <gguf>`)**: PASS (final relL2 8.68e-3). This de-risks 8c-2: the two
  sampler stages (base 7c-3 @ 2.92e-2, refine 8c-1 @ 8.68e-3) + the upscaler (8a @ 2.53e-2) are all validated;
  8c-2 only has to chain them (base -> upscale -> concat audio -> refine) and 8c-3 wire the decode chain.

**8c-2 DONE (2026-12-24) — full latent chain (`--handoff-test` + `--pipe-test`).**
- **Refine-input root cause** (the big one): the refine sampler's `x` is NOT the clean upscaled latent. Comfy
  `KSAMPLER.sample` applies `noise_scaling(sigmas[0], noise, latent_image)` before entering the sampler function
  (samplers.py:1004->1016); LTXV's `CONST.noise_scaling(s,n,lat) = s*n + (1-s)*lat` (model_sampling.py:94).
  So `x_in = 0.8025*noise + 0.1975*concat(normalize(up_out), base_audio)` — refine starts 80% fresh noise.
- **New kernels** (`normalize_ct_gpu`/`unnormalize_ct_gpu`): per-channel stats on [C,T,H,W] flat layout with
  bf16 two-rounding (`bf16(x*std)+mean` / `(x-mean)/std` in f32); `__fdiv_rn` keeps division IEEE RN despite
  kernels.cu `--use_fast_math`.
- **`--rng-refine-test`**: `initial_noise_packed_f32_sz(noise, 786432, 16128, 42)` bit-exact vs torch
  `prepare_noise` (0/802560 mismatches) — one shared MT generator, video first, re-seeded per sampler call.
- **`--handoff-test`**: un_normalize(bf16 base video) == dump8a `up_in` (0/196608 mismatches) and the
  engine-built `x_in` == dump6d `traj_c1_x_in` at **100.00% bit-exact** (video + audio, relL2 0.0).
- **`--pipe-test` (full chain)**: the engine's own pipeline from seed 42 + dumped conditioning —
  gate1 base x7 **2.92e-2** (thr 5e-2, identical to 7c-3), gate2 x_in **9.21e-3** (thr 1e-1; the 0.1975x
  latent blend shrinks the propagated base error), gate3 refine x2 **3.13e-2** (thr 2.5e-1; per-step
  1.02e-2 / 2.27e-2 / 3.13e-2, no divergence). Entire latent pipeline validated end-to-end.
- **Remaining for 8c**: ~~8c-3 decode chain~~ DONE (see "8c-3" above) -> 8b ffmpeg mux + end-to-end
  validation vs ref_ltx23_121f.mp4.
- **8b e2e attempt (2026-12-24) — ROOT CAUSE of the ref mismatch found: model-target mismatch, NOT an engine
  bug.** The engine decode+mux path is correct: its frames match `process_output(production tiled decode)` at
  **2.7e-2** (diag_e2e B). But `tests/ref_ltx23_121f.mp4` does NOT correspond to the dump latents — structurally
  different content (gray NCC **0.36**, per-channel linear fits R^2 < 0.2; not a color-space/encoding artifact).
  Traced to a workflow difference: the reference mp4 and the dumps were generated with **different model
  configurations**. The only node differing between `tests/ref_ltx23_121f.prompt.json` (-> reference) and
  `tests/ref_ltx23_121f.prompt.dump5d.json` (-> every dump + engine validation) is `759:1075
  (LTX2SamplingPreviewOverride).model`, which feeds both CFGGuiders -> samplers:
    - prompt.json : `366 GGUF -> 211 Power Lora Loader (distilled LoRA, on) -> 700 LTXVChunkFeedForward -> 759:1075`.
    - dump5d.json : `366 GGUF -> 759:1075` — nodes **211 (LoRA) and 700 (ChunkFF) are dangling/bypassed**.
  So the reference ran with the **distilled LoRA + ChunkFeedForward**; every dump (and the engine) ran the **raw
  GGUF**. The LoRA is real: 2.5 GB, 1660 A/B pairs, rank up to 384, bf16, across the DiT video+audio adaln /
  timestep embedder / linears — definitively NOT numerically inert. **This disproves the earlier "LoRA appears
  inert" hypothesis**: the gates passed without LoRA only because the dumps never contained it.
  **Consequence:** the engine faithfully reproduces the raw GGUF (latents 3.1e-2, video 3.3e-2, audio 2.7e-1) but
  cannot match ref_ltx23_121f.mp4 until the LoRA is implemented (or the reference is regenerated without it).
  **Decision: implement the distilled LoRA** (acceptance target is the reference = the LoRA model). ChunkFF
  (chunks=4, dim_threshold=4096) to be verified as numerically transparent (likely a memory-only chunking) or
  implemented if it changes the output.
- **ChunkFF RESOLVED (2026-12-26): numerically transparent — engine does NOT need it.** Source: kjnodes
  `nodes/ltxv_nodes.py ffn_chunked_forward` (node pack comfyui-kjnodes, "model optimization" file). It patches
  `block.ff` and chunks **dimension 1 = the token/sequence dim** (`x[:, a:b] = self.net(x[:, a:b])`, disjoint
  slices, in-place). The LTX FFN is a per-token MLP (net.0.proj -> gelu_tanh -> net.2, no cross-token mixing),
  so token-dim chunking is mathematically identical; the only effect is bf16 GEMM-rounding from the changed
  batch shape (the node's "EXPERIMENTAL — MAY CHANGE THE MODEL OUTPUT!!" banner refers to that + its
  experimental status). Magnitude is within the existing ~3e-2 engine-vs-production noise. **Scope confirmed:
  only the distilled LoRA is a real model difference.**
- [x] **8d-1 LoRA loading — GATE PASSED (2026-12-26, commit 9cf2637):** `lora.hpp/cpp` zero-copy safetensors
  loader; key map `diffusion_model.<X>.lora_{A,B}.weight` -> engine GGUF name `<X>.weight`; stores A(rank,in)/
  B(out,rank)/scale = strength*alpha/rank (alpha absent -> 1.0). `--lora-test`: **1660/1660 layers load, all
  resolve to real GGUF tensors, scale range [1.0, 1.0]** (alpha == rank everywhere, as derived from
  comfy/weight_adapter/lora.py).
- [x] **8d-2 LoRA merge at block linears — GATE PASSED (2026-12-26):** new `gemm_bf16_lora_merge` (cuBLASLt NN
  bf16, f32 acc, **beta=1 accumulate**, one bf16 rounding) merges `wtile += scale * lora_B @ lora_A` into the
  dequantized weight tile before the main GEMM — ComfyUI `calculate_weight` semantics. `AttnW`/`FFW` carry
  `const LoraLayer*` (resolved by engine name in `resolve_block_weights`, optional `lora` param through
  `dit_blocks_forward`); `linear()` applies the merge when non-null (nullptr = old path, byte-identical).
  `--lora-merge-test` vs host f32 reference: real attn1.to_q (4096², r52) **100% bit-exact**, real ff.net.2
  (4096x16384, r18) **100% bit-exact**, synth 64x96 r7 a=0.7 99.98% bit-exact (relL2 5.9e-8). Regressions
  unchanged: `--ditblock-test` PASS (resolver 86/86), `--ditmodel-test` PASS (4.04e-3, thr 5e-2).
  Remaining for full LoRA coverage: **8d-3** the 28 single-shot layers (patchify_proj/proj_out + audio
  mirrors, adaln_single/prompt_adaln_single/audio_adaln_single + av-ca adaln timestep embedders — scheduler +
  wrapper GEMM sites), then **8d-4** re-capture LoRA-workflow reference dumps + re-gate + e2e vs ref mp4.
- [x] **8d-3 single-shot LoRA (24 embedder + 4 wrapper linears) — GATE PASSED (2026-12-26):**
  `resolve_single` takes an optional `LoraModel` (attaches lin1/lin2/lout by engine name); `sc_linear`
  merges via the same `gemm_bf16_lora_merge` (lazy lora_a/lora_b staging in SchedScratch, A<=384x4096,
  B<=36864x384). Wrapper `dit_timestep_emb`/`dit_patchify_video`/`dit_patchify_audio`/`dit_output_path`
  take optional `LoraLayer*` and merge into FRESH device copies (`dw_merge_tmp` — caller weight buffers
  never modified, repeated calls idempotent). `--lora-singles-test`: **24/24 embedder linears resolve**
  (ranks match the scope list, e.g. adaln_single 12/29/384), **4/4 wrapper projections** in LoRA+GGUF;
  sanity: LoRA ON changes emb (relL2 6.5e-2) / out (1.5e-2) / patchify (6.1e-3), 0 non-finite.
  Regressions IDENTICAL: `--ditblock-test` PASS, `--ditwrap-test` PASS (patchify 100% bit-exact, full
  wrapper 6.9e-3), `--ditmodel-test` PASS (4.0358e-3/4.0312e-3). **Engine-side LoRA coverage complete:
  1632 block + 28 single-shot = 1660/1660.** Next: **8d-4** — re-capture the reference dumps with the
  LoRA workflow (prompt.json graph), re-gate traj/pipe/decode with LoRA ON, then true e2e vs ref mp4.

## 10. Engine mapping (ltx-strata)

- Stream blocks N+1 dequant (slot_prefetch) while block N computes (slot_compute) — Q5_K/Q6_K/Q4_K dequant kernels DONE.
- Per-block weight footprint: video attn 4×4096² + audio 4×2048² + AV-CA 2×(4096×2048+2048²) + FF 2×(16384×4096+4096×16384)…
  ≈ 1.5 GB fp32-equiv per block?? — dequant-on-the-fly per GEMM keeps VRAM tier 12GB feasible (compute tier streams).
- GEMM: cuBLASLt bf16 (DONE, kernels.cu) — dequant Q5_K/Q6_K/Q4_K → bf16 tile → GEMM.
- Attention: custom flash-style kernel or cuBLASLt batched GEMM + softmax (decide at 5b impl; ref = optimized_attention tolerance gate).
- Validation: per-block intermediate dumps from patched ComfyUI run (5d) + kernel-level bit-exact gates (this step).

## 11. Gate status

- [x] Dequant Q4_K/Q5_K/Q6_K bit-exact (Step 3/4); NVFP4 bit-exact ×3 (Step 5a)
- [x] **Step 5b kernels — GATE PASSED (2026-12-24):** rms_norm bit-exact (0/2M), rms_norm_weighted 5/2M 1-ulp
      boundary flips (tolerated, reduction order), rms_adaln == production dispatch chain (37/2M flips, ≤0.002%),
      gelu_erf bit-exact (0/1M), gate 2*sigmoid bit-exact (0/1M). Dispatch-vs-eager rms_adaln difference
      IDENTIFIED and documented (§7) — kernel targets dispatch (production).
- [x] **RoPE split-half — GATE PASSED (2026-12-24): bit-exact vs dispatch, video 0/303k + audio 0/414k** (§4;
      dispatch chain = products-rounded-then-f32-sum; interleaved variant dead code for rope_type="split").
- [x] **Attention core — GATE PASSED (2026-12-24):** per-head QK^T (cuBLASLt bf16→f32, transposed-B variant) +
      row softmax-scale (f32, bf16 P) + PV GEMM + scatter. vs torch flash (production backend: no flash_attn/
      xformers → attention_pytorch → F.sdpa FLASH-priority): relL2(mine,flash) ≈ 3.2e-3 vs flash's own
      relL2(flash,exact-math) ≈ 2.5e-3 → numerically equivalent (1-2 bf16 ulp). Cases: video self 4096²(32×128),
      audio self 512²(32×64), a2v 4096×512, v2a 512×4096. NOTE: head-sequential full-S design (S buffer reused
      per head: 4096² f32 = 67MB; 12k tokens → 642MB — fits act tier; flash-style tiling = future opt).
- [x] **Full-block forward assembly — SYNTHETIC GATE PASSED (2026-12-25):** dit_block.cpp implements the
      locked contract; resolver 86/86 block-0 tensors from the real GGUF; synthetic forward (random bf16
      weights/activations, Tv=128/Ta=64) 0 non-finite outputs (commit 77db3e3). FF = Linear+gelu_tanh+Linear
      (model.py:316 — NOT GEGLU); new gemm_bf16_bias_bf16out (BIAS epilogue = addmm one-rounding).
- [x] **Scheduler (Step 5c) — GATE PASSED 34/34 (2026-12-25):** dit_scheduler.cu — 8 AdaLayerNormSingle
      embedders (real GGUF weights, 4 distinct timesteps), ada expansion (block-0 tables, ppf spatial
      replication, gate-style coeff-1 path), RoPE PE build (video/audio/cross). Freq indices + all 3
      freq grids BIT-EXACT vs comfy (generate_freq_grid_np f64 path; multiply-by-f32-reciprocal fps fix);
      ada rows 10/10 bit-exact (0/32768); emb/out relL2 1.4–5e-3 (GEMM order + 1-ulp proj); PE matrices
      ≤1 bf16 ulp on 4.4–4.7% of elements (libdevice cosf/sinf CUDA 12.9 vs torch cu130 — accepted,
      numerically inert: full-chain ndiff == isolated ndiff proves formula correctness).
      **RE-GATED 2026-12-23 after the orientation fixes: 34/34 PASS, now NON-CIRCULAR** — embedder
      GEMMs switched to _bt (x @ flat.T) and the ada table read to raw (rows,dim) on BOTH sides
      (sched_ref.py fixed; the original 34/34 had been circular: engine+ref shared the same
      wrong table layout and the same scrambled embedder convention).
- [x] **5d activation validation — GATE PASSED (2026-12-23):** dit_block_forward on the real
      production block-0 dumps (Tv=1536/Ta=126/Tp=1024, real GGUF weights, comfy-diagnostic dumps
      of vx/ax + all 12 intermediate stages + CrossAttention internals): **vx relL2=2.50e-3,
      ax relL2=2.90e-3 (gate ≤5e-2), ~70% bit-exact, maxabs ≤4 bf16 ulp, 0 non-finite**
      (commit 48ca3c6). A faithful torch replay (replay5d.py) independently matches production to
      3.45e-3/2.77e-3, which localized every engine bug. Four production-semantics bugs found+fixed:
      (1) adaLN tables: GGUF declares [dim,rows] but the raw buffer is ORIGINAL [rows,dim]
      (prod loader reshapes raw, no transpose) — engine k_ada_expand + replay; (2) RoPE matrix
      orientation: prod applies out0=rm00·x0+rm01·x1, out1=rm10·x0+rm11·x1 (row elements,
      per-product bf16 rounding) — kernel + replay, bit-exact vs ck.apply_rope_split_half1;
      (3) 2D weight orientation: flat buffer = ORIGINAL (out,in), declared (in,out) is a mislabel
      — prod = x @ flat.T — new gemm_bf16_bias_bf16out_bt for block+embedder GEMMs;
      (4) **ctx_modulate kernel: `out[i] = d_rne(...)` assigned a float to uint16_t (implicit
      truncation, NOT bf16 bits) — every modulated stage was denormal garbage; fixed to d_f2bf;
      this kernel had never been gated — new --ctxmod-test (0/1M bad, bit-exact vs CPU ref).**
      Also: self-attn rope applies pe to BOTH q and k (apply_rotary_emb_qk) — replay fixed.
      Lesson: synthetic/self-consistent gates cannot catch convention errors (table layout, weight
      orientation, truncation) — only production-intermediate dumps can.