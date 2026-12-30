# LTX-2.5 Mode — research & port plan

**Status: P0 COMPLETE (§7) + GGUF loader compat IMPLEMENTED & VERIFIED on real
hardware (§7.2): engine parses + dequantizes 2.5 UD-Q4_K_XL (ktest 6/6 types),
2.3 path byte-exact regression holds. Next: P1 gemma4 encoder port (bf16
weights downloading to J:), then 2.5 variant wiring.**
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
- Tokenizer: same gemma sentencepiece family → engine `tokenizer.cpp` reusable.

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

## 8. Carries over unchanged

Swarm (clips + MV slices + orig carry), full-mode orchestration (splitters,
manifests, concat, orig-mux), the knobs framework + plain refusals, temporal
chunked decode, arena/tiling + the two-pass blend fix, UI shell + HTTP API +
run history, sig-test/parity harnesses, GGUF dequant, ffmpeg plumbing, VRAM
preflight + dynamic yielding. The 2.5 mode is a **new engine variant behind a
selector**, not a rewrite.
