# LTX-2.5 Mode — research & port plan

**Status: P0 + P1 + P5 COMPLETE — LTX-2.5 RENDERS END-TO-END AND FULLY SMOKED.
GGUF loader compat (§7.2, ktest 6/6, 2.3 byte-exact ×6), gemma4 encoder + HF
parity (§7.6, v_ctx relL2 5.8e-3), variant wiring (§7.7): first render, res=2
(seam-free), A2V (+orig-audio carry), I2V (+pin fidelity), FULL mode 1 (+clean
chain boundary) ALL VERIFIED on the 12 GB 3060, plus swarm per-job variant
(byte-identical to local). Grain root-caused to UD-Q4_K_XL quantization (§7.8):
refine table fixed (`6ab42cf`), VAE/ups ruled out (bit-identical to 2.3),
**24+8 steps = quality default** (train 5693→2039, vision-usable); Q8_0 shelved
(large-GGUF streaming), Q6_K test pending. Remaining: owner A/B on the 16 GB
card, FULL mode 2 on 2.5, duration-head/auto-duration research (P6+).**
Everything below was verified against: the HuggingFace `Lightricks/LTX-2.5`
file list, the `Lightricks/LTX-2` README (the 2.5 reference code, Apache-2.0),
the installed ComfyUI 0.49.3 (`comfy/ldm/lightricks/`, `comfy_extras/nodes_lt*.py`,
`comfy/text_encoders/gemma4.py`, `comfy/float.py`), and `unsloth/LTX-2.5-GGUF`.

---

## 1. What we run today — the LTX-2.3 stack

The engine is a from-scratch C++/CUDA port whose blueprint is ComfyUI's core
LTX implementation at `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\comfy\ldm\lightricks\`:

| Blueprint (ComfyUI core) | Engine counterpart |
|---|---|
| `av_model.py` — `LTXAVModel.forward`, 48× `BasicAVTransformerBlock`, `PREPARE_TIMESTEP` (8 AdaLayerNormSingle embedders), `preprocess_text_embeds` [B,S,6144] | `dit_model` (port + per-frame masked timesteps for pins) |
| `model.py` / `model_base.py` — `process_timestep`, `CompressedTimestep` | sampler timestep paths (base + refine) |
| `symmetric_patchifier.py`, `embeddings_connector.py`, `latent_upsampler.py` | patchify / connectors / `res=2` spatial upscale |
| `vae/` (causal 3D conv video VAE), `vocoders/` (audio) | video + audio VAE ports (encode parity relL2 0.0092 vs production) |
| `duration_head.py` — "LTX **2.4** DurationHead" + `LTXVDurationPredictor` node + `ModelPatchLoader` | **not used by the engine yet** (manual duration today) |

Workflow surface ("the 2.3 workflow we were using") = ComfyUI core nodes
(`comfy_extras/nodes_lt.py`, `nodes_lt_audio.py`, `nodes_lt_keyframes.py`,
`nodes_lt_upsampler.py`): `LTXVPreprocess`, `LTXVImgToVideo(Inplace)`,
`LTXVAddGuide` / `LTXVAddLatentGuide` / `LTXVCropGuides` / `LTXVFreezeLatent`,
`LTXVConditioning`, `LTXVScheduler`, `ModelSamplingLTXV/Advanced`,
`LTXVAudioVAEEncode/Decode`, `LTXVConcatAVLatent` / `LTXVSeparateAVLatent`,
`LTXVLatentUpsampler`, `LTXVDualCFGGuider` / `Guider_LTXAVDualCFG`,
`LTXVDurationPredictor`, `LTXVReferenceAudio` (speaker-identity transfer),
`LTXVModalityGuidance`, `LTXVSpatioTemporalGuidance`, keyframe nodes,
`EmptyLTXVLatentVideo/Audio`.

Our features map onto that surface as:

| App feature | 2.3 mechanism |
|---|---|
| T2V | `EmptyLTXVLatentVideo` → `ModelSamplingLTXV` + `LTXVScheduler` → sampler → VAE decode (CFG-free distilled) |
| I2V pins (first/middle/last, strength) | `LTXVImgToVideoInplace` + per-frame masked timesteps (production `CompressedTimestep` parity) |
| A2V | `LTXVAudioVAEEncode` → `LTXVConcatAVLatent` → sample → `LTXVSeparateAVLatent` → `LTXVAudioVAEDecode` |
| Full MV mode 1 (chained) | chained `LTXVAddGuide` + audio-latent swap per segment |
| Full MV mode 2 (per-image) | one image pin per time-slice chunk |
| V2V | `LTXVPreprocess` + keyframe pins |
| res=2 | `LTXVLatentUpsampler` (spatial ×2) |

Fixed engine geometry today: **768×512 @ 24 fps, 121 frames** (latent
16×16×24 base → 2× refine), 22B dev GGUF `Q4_K_M` + distilled LoRA,
gemma3-12B fp4-mixed encoder + separate text-projection file, causal-conv
video VAE + audio VAE.

## 2. What LTX-2.5 changes (released 2026-08-11)

Code + weights live in a **separate repo**: `Lightricks/LTX-2` (code Apache-2.0;
weights under the **LTX-2.x Community License**). Pipelines: `DistilledPipeline`
(fast), `DFRPipeline` (production quality), `TI2Vid` / `Keyframe` / `A2Vid`
(guided two-stage, dev transformer), `ICLoraPipeline`, `DubItPipeline`.

| Component | 2.3 (ours) | 2.5 | Impact on the engine |
|---|---|---|---|
| Transformer | `ltx-2-3-22b-dev-Q4_K_M.gguf` + distilled **LoRA** | `ltx-2.5-22b-{dev,distilled}-transformer` in bf16 / comfy-int8-**convrot** / **nvfp4**; distilled is a **standalone checkpoint** (no LoRA-on-dev); community GGUFs: `unsloth/LTX-2.5-GGUF` (BF16, Q2_K…Q8_0, UD-Q2_K_XL…UD-Q5_K_XL for distilled) | 22B class continues → existing GGUF dequant is type-agnostic and reusable; tensor-name/layout map must be re-derived (`--inspect` equivalent); distilled-native changes our LoRA assumption |
| Text encoder | gemma3-12B fp4-mixed + separate `ltx-2.3_text_projection` | **`gemma4-12b-with-proj-ltx-2.5`** — Gemma 4 12B fine-tuned for LTX with projection **bundled**; version-locked (`gemma4-12b-ltx-v1`; stock Gemma 4 is rejected) | Biggest unknown: C++ port of Gemma-4-12B-with-proj. ComfyUI core already has `comfy/text_encoders/gemma4.py` (Python reference, llama-family base — same family as our gemma3 port) |
| Video VAE | `LTX23_video_vae` causal 3D **conv** (ported, parity-verified) | two choices: `ltx-2.5-video-vae-bf16` = **`NADiffusionDecoder`** (diffusion decoder, neighborhood attention; natten is Linux-only, Triton/eager fallback — "improved quality, longer decode, more VRAM") or `ltx-2.5-video-vae-conv-bf16` = **convolutional decoder** (lighter, no deps) | **Stage 1 = conv variant** (small delta from our existing conv VAE port). NADiffusionDecoder = new neighborhood-attention CUDA work — defer |
| Audio VAE | `LTX23_audio_vae` | `ltx-2.5-audio-vae-bf16` | Same family role; expect small delta |
| Upscalers | spatial ×2 (latent, v1.1) | spatial ×2 **bf16-1.0** + **NEW temporal ×2** (`--temporal-upscalings 1\|2`) + IC-LoRA **Pixel-Spatial-Upscaler** (pixel-space detailing, used by DFR) | Temporal upscaler = new port; spatial ≈ existing path; IC-LoRA rides the existing LoRA machinery |
| Duration head | (manual duration; ComfyUI has the 2.4 DurationHead + node) | `model_patches/ltx-2.5-duration-head-bf16.safetensors` → **auto clip duration** | New small model + "auto" duration option; Python reference in ComfyUI core already |
| Multi-shot | manual chaining (mode 1) | **native multi-shot scenes consistent across cuts** | May replace or simplify mode 1 chaining — design decision after reading the LTX-2 multi-shot API |
| Quantization | GGUF Q4_K_M (community) | comfy-int8-**convrot** (new scheme, not in ComfyUI 0.49.3 yet), **nvfp4** (ComfyUI core HAS nvfp4 ops: `comfy/float.py`), `--quantization fp8-cast --offload {cpu,disk}` (LTX-2 CLI) | GGUF-first strategy stays valid for consumer cards; convrot/nvfp4 later |
| Geometry | hardcoded 768×512 @24, 121f | DFR default **1024×1536 @24**, UHD 4K = **3840×2176** (not 2160!), `--num-frames 121`, variable size/fps | Engine geometry must become parameterized (per-variant defaults) |
| License | LTX-2 Community License (weights) | **LTX-2.x Community License** (weights); LTX-2 code Apache-2.0 | Weights stay out of the repo; README license note updated when 2.5 support ships |

Ecosystem extras (2.5): IC-LoRA family — Layout-To-Render, Ingredients,
Alpha-Gen, Refine-Details, Day-To-Night, Cinemagraph; `Lightricks/LTX-2.5-Diffusers`;
mlx q4/q8 (Apple). HF download for the quick-start set ≈ **66 GiB** (bf16).

## 3. Equivalent-workflow mapping (2.3 workflow → 2.5)

| Our feature | 2.5 equivalent |
|---|---|
| T2V (fast path) | `python -m ltx_pipelines.distilled` — distilled transformer + gemma4-with-proj + both VAEs + spatial upscaler |
| Production quality (new for us) | `python -m ltx_pipelines.dfr_pipeline` — same distilled transformer **+ detailing IC-LoRA** + extra generated keyframes + spatial detailing pass ("longer runtime, more VRAM, same prompting style"; do NOT feed the dev transformer) |
| I2V multi-pin | `Keyframe` pipeline (multi-keyframe conditioning) |
| A2V | `A2Vid` pipeline (guided two-stage, dev transformer) |
| Full MV mode 1 (chained) | **native multi-shot** — re-evaluate chaining vs multi-shot once the API is read (song-synced slicing may still want our chunker) |
| Full MV mode 2 (per-image) | multi-shot + image ingredients (Ingredients IC-LoRA?) — design TBD |
| res=2 | spatial upscaler 1.0 (+ NEW temporal axis: `--temporal-upscalings`) |
| V2V | `Keyframe` pipeline / preprocessing path TBD |
| auto duration (new) | DurationHead model patch (ComfyUI: `LTXVDurationPredictor` + `ModelPatchLoader`) |
| dubbing/lip-sync (new mode candidate) | `DubItPipeline` (+ ComfyUI's `reference_audio` speaker-identity node already installed) |

## 4. Engine work breakdown (phases)

- **P0 — research & references (enables everything; low risk).**
  **Model placement rule: every 2.5 download goes to the J: drive** (project
  standard — large assets/models never on C:). J: currently has ~235 GB free:
  enough for both the ~13 GB GGUF path (unsloth UD-Q4_K_XL) and the ~66 GiB
  bf16 reference set. Suggested root: `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\`
  alongside the 2.3 files (29.3 GB, all verified present on J: 2026-12-30).
  Clone `Lightricks/LTX-2` (Apache-2.0 code). Read `packages/ltx-pipelines/docs`
  (pipelines.md, installation.md, optimization.md#diffusion-vae-decoder).
  Diff 2.5 transformer code vs `comfy/ldm/lightricks/av_model.py`.
  Run an `--inspect`-equivalent on `unsloth/LTX-2.5-GGUF` distilled
  `UD-Q4_K_XL` → tensor-name/layout map vs the 2.3 GGUF (does the existing
  dequant loader consume it as-is?). Diff `comfy/text_encoders/gemma4.py` vs
  the gemma3 implementation. Answer §6.
- **P1 — Gemma-4-12B-with-proj encoder port.** Biggest unknown; version-locked
  (`gemma4-12b-ltx-v1`; the 2.5 equivalent is `gemma4-12b-with-proj`). Our gemma3
  C++ port is the scaffolding; ComfyUI's
  gemma4.py is the reference. Risk: **MEDIUM** — §7.3: 12B dims are IDENTICAL to the
  gemma3-12b port (3840/15360/48L, GQA 16/8); delta = k_eq_v value path, sliding
  pattern, rope-group details. First step: unsloth `gemma4-with-proj` Q4_K_M GGUF.
- **P2 — transformer port.** 2.5 22B deltas on the existing DiT engine;
  distilled-standalone path; duration-head integration; multi-shot
  conditioning; GGUF via existing dequant (new tensor map). Risk: MEDIUM-HIGH.
- **P3 — VAEs.** Stage 1: `video-vae-conv` variant (conv architecture family
  we already ported; weight deltas hopefully small). Audio VAE 2.5 delta.
  Defer `NADiffusionDecoder` (neighborhood-attention CUDA kernel; Windows has
  no natten anyway). Risk: MEDIUM (conv) / HIGH (diffusion decoder, deferred).
- **P4 — features.** Temporal upscaler port; auto-duration option; DFR
  detailing pass (IC-LoRA + generated keyframes — keyframe generation loop is
  new); **geometry parameterization** (variable W/H/fps/frames per variant);
  multi-shot mode decision. Risk: MEDIUM-HIGH overall.
- **P5 — UI/server.** Model-variant selector (2.3 | 2.5); new model-path rows
  (gemma4-with-proj, video-vae[-conv], audio-vae, spatial/temporal upscalers,
  duration head, IC-LoRA); per-variant config keys; knobs validation updates;
  swarm keeps the same-build rule. Risk: LOW-MEDIUM.
- **P6 — verification.** Parity harness vs LTX-2 CLI reference outputs (latent
  relL2/cos like the 2.3 work, frame-level pins, audio roundtrip), then the
  GPU campaign on the 12 GB card (UD-Q4_K_XL + qblock) and the 16 GB card.

## 5. VRAM reality (our cards)

- 22B bf16 ≈ 44 GB — out of the question locally; bf16 is reference-only.
- Target for 12–16 GB: **unsloth distilled GGUF** (UD-Q4_K_XL first) — the 2.3
  Q4_K_M precedent says Q4-class fits a 12 GB card with the existing
  yield/qblock machinery; 2.5 activations/geometry may shift that.
- nvfp4 (core has the ops) and int8-convrot (new) are later options;
  `fp8-cast + cpu/disk offload` is the LTX-2 CLI's low-VRAM escape hatch.
- DFR detailing pass + temporal upscalers add VRAM and time — phase them last.
- 4K (3840×2176) is datacenter-class; not a consumer-card goal.
- NADiffusionDecoder costs more VRAM/time than the conv decoder (per
  Lightricks) — another reason conv-first staging is right.

## 6. Open questions (answer in P0 before writing engine code)

1. ~~unsloth GGUF tensor layout vs our loader~~ **ANSWERED (§7.1/§7.2):** name diff
   = 96 ff-bias deletions + 1 addition (`keyframes_abs_pos_embedding`); dev Q4_K_M
   loads as-is today; UD-Q4_K_XL needs Q2_K/Q3_K/Q8_0 dequant (sources located).
2. ~~gemma4-with-proj internals~~ **MOSTLY ANSWERED (§7.3):** 12B config dims ==
   gemma3-12b; k_eq_v; sliding `[1024×5, False]`. Residual: version-lock enforcement
   detail + head_dim confirmation during port.
3. Multi-shot conditioning API — how shots/scenes are specified (script?
   token layout?), and whether mode-1 chaining should become multi-shot.
4. `comfy_extras/nodes_ar_video.py` (EmptyARVideoLatent / SamplerARVideo /
   ARVideoI2V) — unexplored; possibly long-form/autoregressive relevance.
5. DubIt pipeline scope — candidate for a new app mode (lip-sync dubbing).
6. Per-pipeline default geometry/fps (DFR: 1024×1536@24; distilled: ?).
7. When ComfyUI ships 2.5 nodes (0.49.3 has gemma4 + duration head + nvfp4 ops
   but NO 2.5 LTX nodes / convrot / NADiffusion) — secondary blueprint.

## 7. P0 findings — hard data (2026-12-30 night)

Verified against the real files tonight: GGUF headers via HTTP range-fetch + parse
(no 13 GB download needed for the map), reference repo cloned to `J:\LTX-2`
(7 MB, depth-1), engine source inspected.

### 7.1 Transformer tensor map (GGUF v3 headers)

| File | Tensors | Size | Types |
|---|---|---|---|
| 2.3 dev Q4_K_M (local, running today) | 4444 | 13.31 GiB | F32 2672, Q4_K 1214, Q6_K 326, Q5_K 204, BF16 28 |
| 2.5 dev Q4_K_M (unsloth) | 4349 | 12.65 GiB | F32 2577, Q4_K 1216, BF16 332, Q6_K 224 |
| 2.5 distilled UD-Q4_K_XL (unsloth) | 4349 | 13.04 GiB | F32 2577, BF16 332, Q4_K 311, Q5_K 297, Q3_K 284, Q2_K 232, Q6_K 226, Q8_0 90 |

Both 2.5 files: `general.architecture = ltxv` (same as 2.3). Name diff 2.3dev→2.5dev:
- **96 deletions** = every `transformer_blocks.N.ff.net.{0,2}.bias` (48 blocks × 2) —
  2.5's feed-forward is **bias-free** (CHANGELOG 1.6.1: fused bias-free
  linear+GELU-tanh kernel, `LinearGELUNoBiasPass`).
- **1 addition** = `keyframes_abs_pos_embedding` (lazy parameter, reference
  `model.py:172-197`; keyframe-conditioning slot — new, engine has nothing yet).
- Everything else matches by name; scale-shift tables identical shapes
  (`[2048,2] [4096,2] [2048,9] [4096,9] [2048,5] [4096,5]`); a2v CA tables in both.
  `dit_block.cpp:344-349` already loads exactly those names via `get()`.
- No duration/shot/multi/camera/upsampler tensors inside the transformer GGUF —
  duration head is its own file; multi-shot lives in conditioning/pipelines.

### 7.2 Loader-compat verdict (the "can we C++ it" answer for the DiT)

- **2.5 dev Q4_K_M loads with the CURRENT `gguf.cpp` as-is** — its type set
  {F32, BF16, Q4_K, Q6_K} is fully implemented (`gguf.cpp:479` only rejects unknown).
- **UD-Q4_K_XL needs 3 dequant functions ported**: Q2_K, Q3_K, Q8_0. Sources:
  `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\custom_nodes\ComfyUI-GGUF\dequant.py`
  (Q8_0 line 65, Q3_K line 197, Q2_K next) — the engine already mirrors this exact
  file for Q4_K ("validated against GGUFReader", `gguf.cpp:3`).
- **FF bias fix**: `dit_block.cpp:338-339` unconditionally gets `net.0.proj.bias` +
  `net.2.bias`; 2.5 lacks them → make optional + a bias-less `linear()` path. Math
  unchanged: reference `gelu_approx.py` = `F.gelu(proj(x), approximate="tanh")`,
  then bias-less `Linear` out.
- `keyframes_abs_pos_embedding`: new weight slot + conditioning wiring (P2+;
  not needed for basic T2V/A2V first render).
- **Implemented + verified on real hardware (2026-12-30 night):** Q8_0/Q2_K/Q3_K
  CPU references (gguf.cpp) + GPU kernels with prod f16-chain emulation
  (kernels.cu) + bias-free-FF tolerance (dit_block.cpp: video-FF biases optional,
  `linear()` zero-fills a missing bias tile). Gates: `--ktest` on the real
  UD-Q4_K_XL → **all 6 types PASS** (relL2 2.1e-4…1.1e-3 vs the f32 CPU ref =
  f16-rounding level; an indexing bug would be O(1)); LN/modulation/GEMM batteries
  PASS. NOTE: ktest's old bit-exact gates were **stale since b13cb86** (when GPU
  dequant switched to prod f16-chain emulation while CPU refs stayed f32) — the
  gates now check formula agreement + bf16 write-path self-consistency and are
  meaningful again. `--inspect`/`--dump-names` on the 2.5 GGUF: 4349 tensors,
  type histogram and name set **identical** to the independent Python header
  parse. 2.3 production regression: T2V 5s K=2 re-render sha256
  `d66ee04320fc195e8befee7e799635c25bc1417d272edc223eb00b0347a94312` == baseline
  (run 2026-12-30_09-16-52_132, 5.8 min, exit 0). The engine now PARSES +
  DEQUANTS 2.5 weights end-to-end; a full 2.5 render still needs the gemma4
  encoder port (P1) + VAE/variant wiring (P3/P5).

### 7.3 Gemma-4-12B-with-proj (encoder port scope — better than feared)

`comfy/text_encoders/gemma4.py` (1756 lines; NOTE: comfy has no gemma3.py — the
gemma4 module subsumes the family):
- `Gemma4_12B_Config`: hidden **3840**, intermediate **15360**, layers **48**,
  heads **16**, kv heads **8** (GQA 2:1) — **dims identical to the engine's
  gemma3-12b port** (`gemma3.cu`: `QO = NH*HD = 4096`, GQA h→h/2, dual rope groups,
  sliding-window causal kernel). head_dim is passed at construction (confirm 256 →
  inner 4096 during port).
- Deltas to port: **`attention_k_eq_v = True`** — V reuses the K projection with NO
  v_proj weight: `xv = rms_norm(xk_raw)` (weight-free norm, pre-k_norm/pre-rope;
  `gemma4.py:219-222`); sliding pattern `[1024,1024,1024,1024,1024,False]` (window
  schedule semantics to confirm); `num_global_key_value_heads = 1`; split-half RoPE
  ("kitchen" kernel, bitwise-equal to unfused with bf16 freqs); `q_norm/k_norm =
  RMSNorm(head_dim)` — same as gemma3; `hidden_size_per_layer_input = 0` for 12B
  (disabled ✓ no side-input); `suppress_tokens [258883, 258882]`.
- Engine scaffold: `gemma3.cpp` (197) + `gemma3.cu` (297) = **494 lines total** →
  gemma4 port risk is **MEDIUM** (config + attention value-path + window params),
  not HIGH as first estimated.
- Distribution: unsloth `ltx-2.5-22b-gemma4-with-proj-{BF16,Q4_K_M,Q8_0}.gguf` —
  encoder+projection in ONE file, ungated, types gguf.cpp already reads. Replaces
  today's fp4-mixed safetensors + separate projection file for 2.5 mode.
- Tokenizer: the with-proj file bundles `tokenizer_json` (32 MB, HF tokenizers
  format) + `hf_asset__tokenizer_config.json` — NOT gemma3's sentencepiece
  spiece; load via `PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_buffer(...))`
  (reference `build_gemma_hf_tokenizer` pattern). Wiring = P1b.

### 7.4 Reference repo map (`J:\LTX-2`, Apache-2.0, CHANGELOG to 1.6.3)

- `ltx-core/model/transformer/`: model.py, transformer.py, feed_forward.py,
  gelu_approx.py, adaln.py, attention.py, rope.py, modality.py, text_projection.py,
  timestep_embedding.py, model_configurator.py (2.5 defaults: 48 layers, rms_norm,
  qk_norm rms, gelu-approximate, rope "split", max_pos [20,2048,2048], audio
  cross-dim 2048 — engine geometry matches), transformer_args.py.
- `ltx-core/`: duration_head/, model/audio_vae/ (attention.py, causal_conv_2d,
  vocoder), model/video_vae/, model/upsampler/ (blur_downsample), quantization/,
  text_encoders/, conditioning/ (keyframe_cond, keyframe_slots, reference_audio_cond,
  reference_video_cond, noise_mask_cond, latent_cond, mask_cond), loader/
  (model_builder, streaming_model), tiling.py, modality_tiling.py, multigpu/, color/.
- `ltx-pipelines/`: distilled(+_mgpu), dfr_pipeline(+dfr_stages, dfr_helpers,
  dfr_mgpu), ic_lora(+hdr_ic_lora), a2vid_two_stage, ti2vid_one/two_stages(+_hq),
  dubit, retake, t2a_one_stage, chunks/ (long-form chunking), multigpu/, marking/,
  alpha_gen, iclora_utils.
- `pipeline-selection.md` decision tree == our app map: Retake ≈ region regenerate,
  A2VidTwoStage = A2V, ICLora = V2V (VideoConditionByKeyframeIndex), TI2Vid +
  ImageGuide = our pins, DFR = production tier (detailing IC-LoRA + generated
  keyframes + spatial/temporal 2x/4x), DubIt = dubbing-mode candidate,
  T2A = text-to-audio (new mode idea), HDRICLora = SDR→HDR.
- `conditioning.md`: ImageReplace must sit on causal-latent boundaries (frame 0,
  1+8k…); ImageGuide = ANY frame + strength → matches engine pin semantics.
- CHANGELOG highlights: 1.6.3 CUDA-graph `with_active_weights`; 1.6.2
  OutOfClipGuideRepeat + NEGATIVE-frame guides (keyframe before frame 0!); 1.6.1
  ACES2065_1/AP0 HDR + bias-free FF kernel fusion; 1.6.0 STG gate fix + ICLora
  audio input (frozen clean target — same pattern as our A2V) + t2a pipeline.
- `MODELS-LTX-2.3.md`: official 2.3 checkpoints are single-file bundles
  (transformer+video VAE+audio VAE+text-projection); 2.5 weights are split per
  component and **not interchangeable** with the 2.3 files. Our community-GGUF
  stack remains the consumer-card path for both.

### 7.5 Downloads & access status

- `ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf` → `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\
  models\diffusion_models\` (downloading tonight ~8 MB/s, resumable `curl -C -`).
- Official `Lightricks/LTX-2.5` bf16 set = **gated (HTTP 401)** — needs the owner's
  HF token; only required later for Python parity references. unsloth GGUF family
  is ungated (both header fetches returned HTTP 206).
- DONE: `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` → `J:\...\models\text_encoders\`
  — complete, 26,263,858,182 B == content-length.

### 7.6 P1 IMPLEMENTED — gemma4-12B-LTX encoder port + HF parity (2026-12-30 night)

- New files: `include/gemma4.hpp`, `src/gemma4.cpp` (loader), `src/gemma4.cu`
  (forward); CLI `--gemma4-load-test` / `--gemma4-fwd-test <st> <prompt> [dump_prefix]`
  (dump writes hidden/vctx/actx raw bf16 for the parity harness). Weights are
  zero-copy bf16 refs (the file is native BF16 — no dequant/materialization;
  `lin_fwd` streams per linear, device peak ~120 MB); first encode 15.1 s.
- Port spec — every item cross-verified against comfy `gemma4.py`, HF
  `modeling_gemma4_unified.py` (transformers 5.20.2, in the ComfyUI venv), and
  the real file shapes:
  - per-layer geometry: sliding (i%6 != 5) 16q/8kv/HD256 + v_proj + window 1024;
    global (i%6 == 5) 16q/1kv/HD512 (global_head_dim), NO v_proj — k_eq_v.
  - **V = weightless RMSNorm on ALL layers** (sliding: v_proj output; global:
    raw K proj pre-k_norm/pre-rope) — comfy `xv = rms_norm(xv)` == HF
    `value_states = self.v_norm(...)` (with_scale=False). Both stacks agree.
  - **Attention logits UNSCALED** — HF `self.scaling = 1.0`
    (modeling_gemma4_unified.py:346); comfy's attention likewise has no /sqrt(d).
    NOT the gemma3 1/sqrt(HD) convention.
  - RoPE: sliding theta 1e4 full HD256 (== engine gemma3 group1); global theta
    1e6 PARTIAL — partial_rotary_factor 0.25 → int(0.25*512/2) = 64 of 256
    pairs rotated, remaining 192 pairs zero-frequency (identity).
  - `layer_scalar` [1] bf16 per layer (tensor name has NO `.weight` suffix),
    multiplied into the block output after both residuals (comfy :362-363 ==
    HF :513). Values are small learned scalars (0.053 … 0.355).
  - Norms AS-IS (comfy llama.py RMSNorm `add=False` → standard x*w; NOT
    gemma3's +1.0 folding). Verified empirically on the file: q_norm 1.0234
    const, k_norm 0.1221 const, block norms wild multipliers (max 512) — safe
    because the projection RMS-normalizes per tap.
  - Embed scale = **bf16(sqrt(3840)) = 62.0 exactly** — HF casts embed_scale
    to the weight dtype (ScaledWordEmbedding); f32 61.9677 would be 0.05% off.
  - vocab **262144** (not gemma3's padded 262208); eps 1e-6; MLP bias-free
    gelu-tanh gated (no double-wide: num_kv_shared_layers = 0).
  - Taps = [embed, L0_out, …, L46_out, **norm(L47_out)**] — tap 48 is the
    FINAL-NORMED hidden state (HF tuple entry 48 == last_hidden_state; a raw
    tap48 scored relL2 0.997 vs the reference — the parity gate caught it).
- Projection: the with-proj file bundles `text_embedding_projection.*` under
  the SAME names/shapes as the 2.3 projection file → `text_projection_load`
  + `text_projection_forward` reused **unchanged**. Formula == reference
  FeatureExtractorV2 (per-tap RMS eps 1e-6, d-major flatten p = d*L + l,
  sqrt(out/D) rescale, dual linear+bias).
- **HF parity gate** (`scratch/parity_gemma4.py`, reusable): Gemma4UnifiedTextModel
  bf16 CPU on the same 13 placeholder tokens + the file's own projection weights.
  `load_state_dict missing=0 unexpected=0`; config asserts pass (layer_types
  40/8, per_layer_config[5] = HD 512/kv 1/k_eq_v true, rope params exact).
  Per-tap relL2: tap0 = **0.0 (bit-exact)** → 1.6e-2 worst mid-network →
  tap48 = 2.7e-3. **v_ctx relL2 = 5.8e-3, a_ctx = 4.2e-3** — bf16 GEMM-order
  level. (One harness bug found+fixed en route: variance was taken over L
  instead of D in the script's reference projection — the ENGINE was right.)
- Regression: 2.3 T2V 5s byte-exact on the gemma4 build — run
  `2026-12-30_10-23-09_424`, sha256 d66ee043… == baseline.
- Remaining for a first 2.5 render: P1b tokenizer wiring (tokenizer_json from
  the file), then P3 (2.5 conv-VAE delta) + P5 (variant wiring/selector).

### 7.7 P5 WIRED — variant=2.5 end-to-end; FIRST LTX-2.5 RENDER VERIFIED (2026-12-30 evening)

- Recon shrank P3/P1b to ZERO code + paths-only:
  - **DiT geometry**: engine `dit_block.cpp` `VH=32, VDH=128, AH=32, ADH=64`
    == reference `model_configurator.py` defaults (32 heads/128 dim; audio
    32/64) == comfy `av_model.py:402-403`. The 2.5 GGUF drops into the
    existing DiT unchanged (to_q [4096,4096] shapes agree).
  - **Schedule**: engine `SIG_BASE_TABLE[9]` (main.cpp) == reference
    `DISTILLED_SIGMA_VALUES` BYTE-FOR-BYTE {1.0, 0.99375, 0.9875, 0.98125,
    0.975, 0.909375, 0.725, 0.421875, 0.0}; its tail (idx 5-8) ==
    `STAGE_2_DISTILLED_SIGMA_VALUES`. Zero scheduler changes.
  - **Geometry**: reference `PipelineParams` defaults (stage_1 512x768,
    121 frames, 24 fps; stage_2 = 2x stage_1) == the engine's hardcoded
    768x512x121@24 + res=2 refine structure (stage_1 = width//2 per
    distilled.py:331-332). Zero geometry changes.
  - **VAE/upscaler (P3)**: 2.5 tensor-name sets VERIFIED IDENTICAL to 2.3
    (video 170/170, audio 1329/1329, upscaler 72/72 — empty name diffs via
    header range-fetches); only the weights differ. Downloaded to J::
    `ltx-2.5-video-vae-conv-bf16` 1,452,269,922 B, `ltx-2.5-audio-vae-bf16`
    364,866,540 B, `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0`
    995,778,752 B (all == content-length). vae.cpp/upsampler consume them
    with path swaps only.
  - **Tokenizer (P1b)**: gemma4 `tokenizer_json` vs gemma3 spiece — raw
    encodes IDENTICAL on plain/emoji/unicode/number/punct/whitespace prompts
    (`scratch/tokenizer_compare.py` + `tok_mismatch.py`); the only vocab
    diffs are `<unused*>` control pieces (gemma4 inserted 7 special tokens
    early, shifting reserved slots) which text encoding never emits.
    2.5 reuses the engine sentencepiece from the gemma3 file via `--tok`.
  - **Encode contract**: reference `LTXGemmaTokenizer.tokenize_with_weights`
    = strip + BOS-prepend + NO chat template + left-pad ("Gemma 3 already
    emits BOS via post_processor; Gemma 4 does not, so we prepend") — ==
    the engine's existing raw path (chat_template=false, pad_to=1024,
    BOS=2; gemma4 `bos_token_id=2` confirmed in the config dump).
- **Wiring (minimal diff, 2.3 default byte-exact)**: server `variant` body
  key + cfg fallback; v2.5 remaps gemma/textproj → the gemma4 file (bundles
  the projection under 2.3's tensor names), gguf → gguf25, ups/vaev/vaee →
  2.5 set, lora → "" (distilled GGUF self-contained; the 2.3 LoRA belongs
  to the 2.3 dev model); trailing `--variant 2.5 --tok <gemma3 file>`.
  Engine: `encode_prompt_to_context` gained `gemma4`/`tok_st` params
  (load/forward/free branch; projection + padding + cond_in paths shared);
  `generate_cmd`/`generate_full_cmd`/both dispatches thread the flags
  (unknown-arg refusal preserved; `--variant` validated 2.3|2.5). UI:
  Model variant dropdown (persists via /api/config), 5 new settings fields
  (CFG_KEYS auto-render), variant line in the generate body.
- **BUG FOUND+FIXED en route**: `quote_win("")` returned a bare empty
  string — CreateProcess command lines with bare gaps shift positional args
  in the CRT argv parser, so the empty LoRA slot made lora="42"/seed="5"
  → `lora open FAIL` on the first 2.5 attempt. Fix: empty args now quote as
  `""` (server.cpp:74). 2.3 never hit it (lora always non-empty).
- **FIRST 2.5 RENDER — VERIFIED**: run `2026-12-30_18-04-51_721`, T2V 5 s
  seed 42 "a calm ocean wave at sunset, cinematic, gentle motion", 768x512
  @24, res=1, production 8+3 steps. `video.mp4` 5,047,433 B (sha256
  042ca941d0b45cd813ae046550b5acd5289e190b22987e7794c224d55c075a13) +
  `audio.wav` 961,964 B. **DONE in 2.4 min** on the 12 GB 3060 — gemma4
  encode 0.4 min vs gemma3's 2.3 min. Phase log: PHASE 0 (gemma4) → 0.5
  connector vctx[1024,4096]/actx[1024,2048] → 1 base 8 steps → 2 upscaler
  x2 → 3 refine 3 steps → 4 tiled decode + audio → 5 mux, exit 0.
  Frame check (t=2.5 s, vision): calm ocean + sunset + coherent sun disc,
  straight horizon, natural ripple texture — **no artifacts** (no garbled
  text, distortion, corrupt regions, tiling; banding negligible). On-prompt.
- **res=2 (1536×1024) on 2.5 — VERIFIED**: run `2026-12-30_20-38-24_839`,
  video.mp4 16,322,640 B (sha256
  befde5dfa495ecf03ffe92fa896d2bd658c41cb8e9e863a7151032bb60c55a68) +
  audio.wav 961,964 B — **DONE in ~9 min** on the 12 GB 3060 (2.3 res=2
  reference: 13.1 min). Frame check: on-prompt (a gentle swell with white
  crest visible), **NO vertical tile seams** (ripple + sky gradients run
  continuously across the full width), no structural artifacts.
- **Mode smoke chain on 2.5 — all VERIFIED (12 GB 3060)**:
  - **A2V** (source-music-driven, run `20-48-35_264`): video.mp4 4,512,780 B
    + **video_orig_audio.mp4 4,423,510 B** — the second-video/original-audio
    carry works on 2.5; frame clean (vision); ~2 min.
  - **I2V** (image pin strength 1.0, run `20-56-23_916`): video.mp4
    1,713,904 B; the t=0.4 s frame is visibly faithful to the pin (same
    character, outfit colors, backdrop); ~2 min.
  - **FULL mode 1** (10 s audio → 2 chained 5 s segments, run
    `20-59-05_378`): video.mp4 7,434,413 B, Duration 10.10 s, segments
    seg_000/seg_001 (seed 42/43, "chained from previous last frame" per
    full_plan.txt); boundary frame t=5.1 s: continuous scene, **NO hard
    break/seam/brightness jump**; ~4 min total.
  - **45 s scale test (end-goal mechanics)** — run `2026-12-30_21-54-44_662`:
    45.06 s source → **9 chained segments** (splitter tail-merge fix
    `acf1ed7`; the first attempt `21-44-09_784` hit the pre-fix stub-segment
    abort and was stopped at segment 3), video.mp4 18,810,636 B (sha256
    90356639…), Duration 45.40 s, **video_orig_audio.mp4 18,009,547 B**
    (per-segment-aligned orig carry), ~17.5 min on the 12 GB 3060. Frames
    t=2 / t=10.2 (boundary) / t=40 (8 hops): no corruption, no hard boundary
    breaks, world stays coherent to the end — **honest observation: gradual
    desaturation/contrast drift toward the chain tail** (sun/wave detail fades
    by t=40; "mild drift toward blandness rather than catastrophic failure").
    Inherent to deep chaining (VAE round-trip softness compounds per hop);
    `chain` strength and mode 2 (per-image pins, no long chains) are the
    owner-tunable mitigations.
- 2.3 byte-exact regression after the quote_win change: **PASS** — run
  `2026-12-30_18-08-10_126`, video.mp4 1,091,023 B, sha256
  d66ee04320fc195e8befee7e799635c25bc1417d272edc223eb00b0347a94312 ==
  baseline (5th consecutive byte-exact run: 03-27-10, 06-00-15, 09-16-52,
  10-23-09, 18-08-10).
- **Swarm per-job variant — IMPLEMENTED + VERIFIED** (`019126b`): the client
  sends its resolved variant in the job spec; the worker falls back to its own
  cfg when empty (older clients), remaps its OWN model paths for 2.5, and
  appends `--variant 2.5 --tok <gemma3>`. Loopback test: job `j2882609-1`
  rendered on the 2.5 stack → video.mp4 **byte-identical (sha256 042ca941…)**
  to the local 2.5 T2V run — determinism preserved across the swarm path.
  (Host must have swarm_open=1 to accept jobs — a missing flag refuses plainly
  with "swarm is closed"; config reverted to neutral after the test.)

### 7.8 Grain investigation (2026-12-31) — root cause: quantization, not the pipeline

Owner report: "a few ok outputs but most are grainy or bad." Isolation ladder with an
objective grain metric (mean per-frame Laplacian variance on decoded gray frames,
`grain_metric.py`; 2.3 ocean baseline = 69.5):

1. **Refine sigma table — fixed, but NOT the grain cause.** 2.5 was refining on the 2.3
   production table `{0.8025, 0.6332, 0.3425, 0}` instead of the reference stage-2
   distilled schedule `{0.909375, 0.725, 0.421875, 0}` (fixed in `6ab42cf`, gemma4-flag
   gated; 2.3 byte-exact regression d66ee043 PASS, 6th consecutive). Ocean grain
   unchanged (415.3 → 414.5) — the schedule mismatch was real but not the grain.
2. **VAE/upscaler — RULED OUT by weight identity.** The 2.5 "new" video-VAE and
   upscaler files are **bit-identical weights** to 2.3 (per-tensor safetensors data
   hashes: 170/170 and 72/72 tensors identical; size deltas are header/`__metadata__`
   only — the 2.5 files embed the full LTX-2.x community license text). A VAE-mix run
   (2.5 DiT + 2.3 VAE/ups) came out byte-identical (f152ef69…) to the pure-2.5 run.
   Lightricks reused the 2.3 decoders for 2.5.
3. **DiT quantization — CONFIRMED cause.** UD-Q4_K_XL places **481 critical-path
   tensors at 2–3 bit**: of its 232 Q2_K tensors, 225 are attention
   `to_q/to_k/to_v/to_out` projections (plus the 21 MiB video-FF output projections);
   of 284 Q3_K, 256 are attention projections. 2-bit attention weights = structured
   prediction noise. Grain severity scales with scene brightness/fine detail (snow,
   reflections, dense foliage) and is near-invisible in dark/smooth scenes.
4. **Step count is an effective knob.** Same-seed ladder, snow-train prompt:
   16+6 → lap_var 5693 (dense speckle, incoherent, unusable); **24+8 → 2039** (vision:
   "film-style grain … watchable content … all prompt elements clearly and correctly
   realized") at 306 s/clip. Ocean: 8+3 → 414.5, 16+6 → 169.5. Moon (dense foliage):
   8+3 → 6526, 16+6 → 4319.
5. **Q8_0 (22.8 GB) — SHELVED on the 12 GB box.** First run did not finish inside
   25 min (engine died silently after PHASE 0, no WER/event-log trace); second run
   died at `connector_forward` (exit 1). ~10× worse than linear scaling from the 14 GB
   file — points at the large-GGUF streaming path; investigate separately.
6. **Q6_K (17.8 GB) — VALIDATED quality default.** Same speed as UD-Q4 (~5 min/clip,
   no cliff — Q8's pathology is Q8-specific or >17.8 GB). Grain: train @24+8
   2039→634 (−69%); **fox @24+8 3418→137 (−96%)** — and vision confirms the Q6 fox
   is anatomically coherent (muzzle/eyes/ears/legs/tail vs Q4's dissolve) on the
   SAME prompt+seed → **fine-detail structural mush is quantization-caused, not a
   model/prompt limit.** Owner config `gguf25` → Q6_K; UD-Q4_K_XL stays as the
   smaller (14 GB) fallback with the grain caveats above.

**Content-batch verdicts** (UD-Q4_K_XL, original prompts, random seeds; batch 1 @16+6,
train re-render + batch 2 @24+8): ballet dancer (36.4) **usable — strong match**;
neon alley (1090) **conditional B-roll** after grading/denoise; snow train
(5693 → 2039 @24+8) **usable**; astronaut (58.3) and hummingbird (147) = prompt-lottery
failures at 5 s (subject didn't materialize — not grain; reseeds land differently).

**Operating guidance:** 2.5 @ **24+8 steps** is the quality default on 12 GB (~5 min
per 5 s clip): dark/moody/stage content renders near-clean (36–58, better than the 2.3
baseline's 69.5); bright fine-detail content gets acceptable film-grain texture. Until
a higher-precision quant validates, 2.3 remains the cleaner choice for bright
fine-detail hero shots (ocean 69.5, ~4.6 min/clip).

**Content-generation lessons (batches 2–3, 10 clips):** the distilled model at 5 s
follows prompts loosely — **prompt adherence is the bigger quality factor than grain.**
Winning formula (vision-confirmed usable): **human figure in simple/stage/fog lighting,
medium-wide, motion as subject** (ballet dancer, train crossing, figure walking into
fog). Failure modes: fine-detail subjects (fox fur → structural mush at UD-Q4 even at
24+8 — **corrected by Q6_K**: same prompt+seed renders a coherent fox, grain 137),
complex human actions/props (latte pour → a man drinking; violinist → no violin),
subtle light effects (bioluminescence → too subtle), occasional total black frames
(rain-on-window → black; lottery — reseed). Low-light scenes amplify *perceived* noise
beyond what Laplacian variance shows (candles at 58.5 read grainier than ocean at 414
on paper) — vision is the final judge, the metric only screens. Batch verdicts: B1
1/5 fully usable (dancer) + train rescued at 24+8; B2 0/5 (2 conditional backgrounds);
B3 1/5 (fog figure) + 3 marginal background plates. Combined: 3/15 fully usable.

**Batches 4–5 (late 2026-12-31):** B4 (Q4 @24+8, winning formula): beach runner ✓,
snow figure ✓✓ ("natural low-light/film grain" at 595), rain-coat ~conditional (rain
didn't read), drummer ✗ (subject too dark to resolve), dancer re-roll ~weak (seed
lottery — same formula, underlit). B5 (**Q6_K** @24+8, formula + detail probes):
side-lit dancer ✓ ("exposure fix works … content-ready"), spider-web macro ✓ (813
reads as "intentional fine texture, not distracting noise"), rainy-neon figure ✓✓
("prompt match: yes, fully … readily usable"), moonlit-snow forest ✓✓ (138.6, "no
corruption"), fox re-roll ~conditional (315; moving cutaway yes, hero close-up no —
mouth/leg artifacts on that seed). **Q6 pipeline: 4/5 fully usable at ~5 min/clip.**
Session ledger: 10/25 clips fully usable; detail-heavy subjects unlocked on Q6_K
(the fox anatomy test: 137, coherent, same prompt+seed that mushed at Q4).

## 8. Carries over unchanged

Swarm (clips + MV slices + orig carry), full-mode orchestration (splitters,
manifests, concat, orig-mux), the knobs framework + plain refusals, temporal
chunked decode, arena/tiling + the two-pass blend fix, UI shell + HTTP API +
run history, sig-test/parity harnesses, GGUF dequant, ffmpeg plumbing, VRAM
preflight + dynamic yielding. The 2.5 mode is a **new engine variant behind a
selector**, not a rewrite.
