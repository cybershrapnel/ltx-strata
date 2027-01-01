# FLUX.2 Klein 4B — In-App Image Generation (Image Slots)

Status: **contract fully decoded from ComfyUI source; golden image produced on this machine
(headless ComfyUI 0.49.3, torch 2.12.1+cu130, RTX 3060 12 GB, ~40 s/image incl. load).**
C++ port to ltx-strata in progress, stage-gated against oracle goldens (gemma4 playbook).

Purpose: pre-create base images for the image slots (I2V pins / FULL mode 2 per-image pins)
right inside the app, so a music video's starting frames never require leaving the tool.
Klein was chosen by the owner: strong quality, runs on ~6 GB cards and worse.

## 1. Model files (all already on J:, no downloads needed)

| Component | File | Size | Notes |
|---|---|---|---|
| DiT | `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\diffusion_models\flux-2-klein-4b.safetensors` | 7,751,105,712 B | bf16 native; ComfyUI workflow casts to fp8_e4m3fn |
| Text encoder | `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\text_encoders\qwen_3_4b.safetensors` | 8,044,982,048 B | Qwen3-4B LM (no lm_head use) |
| VAE | `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\vae\flux2-vae.safetensors` | 336,213,556 B | **diffusers-format keys** → comfy `diffusers_convert.convert_vae_state_dict` (sd.py:521) |
| Tokenizer | `J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\comfy\text_encoders\qwen25_tokenizer\` | vocab.json + merges.txt + tokenizer_config.json | HF byte-level BPE |

## 2. Pipeline contract (decoded from source)

### 2.1 Tokenizer (comfy/text_encoders/flux.py:144-175)
- Chat template, default `thinking=False` KEEPS the think block (flux.py:162, od-verified):
  `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n` + THINK_OPEN (id 151667) + `\n\n` + THINK_CLOSE (id 151668) + `\n\n`
  (thinking=True removesuffix("\n\n") — model opens its own think block. Golden tail tokens:
  198, 151667, 271, 151668, 271 = \n, think-open, \n\n, think-close, \n\n.)
- `` / `` are added-vocab tokens (ids 151667/151668, special:false) — literal-matched.
- `system_prompt` (unused by workflow): prepends `<|im_start|>system\n{s}<|im_end|>\n`.
- Qwen2Tokenizer = HF tokenizers BPE (tokenization_qwen2.py): NFC normalizer (skip in port —
  inputs are NFC in practice) → GPT-2-style regex pre-tokenizer WITH contraction alt
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)` (ordered-alternation backtracking; `\s+(?!\S)` matches run-1)
  → ByteLevel bytes_to_unicode encoder → BPE merges (merges.txt rank order, merge-all-best-pair
  per iteration). unk/eos/pad = `<|endoftext|>` = **151643**; added tokens 151643-151668
  (im_start/im_end/object_ref/box/quad/vision/image/video/tool_call/fim/repo_name/file_sep/
  tool_response/think) literal-matched longest-first.
- SDTokenizer: pad token **151643**, `min_length=512` → right-pad to **T=512** for typical
  prompts, `pad_to_max_length=False`, `max_length=99999999` (no truncation). Attention mask
  1=real/0=pad (golden: 43 real, pads from 43). DiT ignores the mask (oracle-verified).

### 2.2 Text encoder Qwen3-4B (llama.py:408-429, flux.py:181-183)
- vocab 151936, hidden 2560, inter 9728, **36 layers**, GQA **32 Q / 8 KV heads, head_dim 128**,
  RoPE theta **1e6** (standard HF half-split rotate, positions arange incl. pads),
  RMSNorm eps **1e-6** (input/per-layer/final), **QK-norm "gemma3" style** on q,k (RMSNorm 128),
  SwiGLU (gate/up/down, no bias), no lm_head, final norm exists but taps are pre-final.
- **Taps: layers [9, 18, 27]** (0-indexed outputs, pre-final-norm), `layer_norm_hidden_state=False`.
- Reshape (flux.py:122-128): per-token `concat(tap9, tap18, tap27)` → context **[B, T, 7680]**
  (tap-major per token). Pooled unused.

### 2.3 Latent + scheduler
- Latent: **[B, 128, H/16, W/16]** (1024² → [1,128,64,64]), 128ch = 32ch space-to-depth
  (see VAE), `latent_formats.Flux2`: 16x downscale, process_in/out = identity.
- `Flux2Scheduler(steps, width, height)` (nodes_flux.py:185-234):
  `seq_len = round(W*H/256)` (1024² → 4096);
  `mu = a2*seq+b2` if seq>4300 else interp: `m200=a2*seq+b2, m10=a1*seq+b1, a=(m200-m10)/190,
  b=m200-200a, mu=a*steps+b` with a1=8.73809524e-05 b1=1.89833333 a2=0.00016927 b2=0.45666666;
  `t = linspace(1, 0, steps+1)`; `sigma = e^mu / (e^mu + 1/t - 1)` (t=0 → sigma 0).
  1024², 4 steps → mu≈2.29119, sigmas ≈ [1.0, 0.9674, 0.9081, 0.7672, 0.0].
- Sampler: KSamplerSelect **euler** + SamplerCustomAdvanced, **CFGGuider cfg=1.0** (single
  forward, positive only). Flow-matching: model input timestep = sigma*1000 (comfy convention —
  confirm against oracle), step: `x += (sigma_next - sigma) * v_pred`. Initial latent:
  EmptyFlux2LatentImage (zeros) + RandomNoise(seed) → x = noise.

### 2.4 DiT (ldm/flux/model.py + layers.py + math.py; detection model_detection.py:274-328)
- `model_base.Flux2` → `ldm/flux/model.py Flux` (FLUX.1 MMDiT class), FluxParams for Klein:
  hidden **3072**, heads **24** (head_dim 128 = sum(axes_dim)), **depth 5 double + 20 single**,
  in/out channels **128**, patch **1**, context_in_dim **7680**, axes_dim **[32,32,32,32]**,
  **theta 2000**, mlp_ratio **3.0** (mlp_hidden 9216), `mlp_silu_act=True` (fused gate/up:
  mlp_in [3072→18432] → SiLUActivation split → 9216 → mlp_out [9216→3072]),
  `global_modulation=True`, no biases anywhere, `vec_in_dim=None`, guidance_embed=False,
  txt_ids_dims=[3], default_ref_method="index", ref_index_scale=10.
- Time: `timestep_embedding(t*1000, 256)` (time_factor **1000**, max_period 10000, cos/sin
  concat) → MLPEmbedder(256→3072).
- **IDs**: img tokens `[0, row, col, 0]` (axis0 written from axis1 BEFORE axis1 is set → all
  zeros; axis1/2 = linspace row/col); txt tokens `[0, 0, 0, j]` (j = linspace(0, T-1)).
  EmbedND: 4-axis RoPE, 16 freqs/axis × 4 = 64 pairs = head_dim 128;
  rotation per pair: `(cos·x0 + sin·x1, -sin·x0 + cos·x1)`, `omega = theta^-linspace(0,(d-2)/d,d/2)` (float64).
- **Global modulation** (shared across ALL blocks of a stream):
  `double_stream_modulation_img/txt`: lin(silu(vec)).chunk(6) → (attn shift/scale/gate, mlp
  shift/scale/gate) — lin [18432, 3072]; `single_stream_modulation`: chunk(3) — lin [9216, 3072].
- Double block: per-stream `LayerNorm(eps 1e-6, no affine)` → `x*(1+scale)+shift` → qkv
  [3072→9216] → view/permute [B,24,N,128] → QKNorm RMSNorm(128) → **joint attention with q =
  cat(txt, img), TXT FIRST** (pe per stream) → split → `img += proj(img_attn)*gate_attn` →
  gated mlp. Single block: pre_norm → modulated → linear1 [3072→27648] split (qkv 9216 | fused
  mlp 18432) → QKNorm → rope-attn → SiLUActivation → linear2 [12288→3072] → `x += out*gate`.
- LastLayer: `adaLN = Linear(silu(vec_raw), 6144)` → shift/scale → LayerNorm → Linear [3072→128].
- Output: [B, 4096, 128] → rearrange → [B, 128, 64, 64] velocity.
- Attention: standard scaled dot-product (1/√128), `attn_mask` applied to joint attention
  (text pads masked — exact construction via conditioning; oracle dumps it).

### 2.5 VAE decode (sd.py:711-746 + ldm/models/autoencoder.py + diffusionmodules/model.py)
- Detection: SD1.x-default branch + `bn.running_mean` → `batch_norm_latent=True, fused_norm=True`,
  dtype fp16/bf16/fp32, `AutoencoderKL(ddconfig, embed_dim=32)`; ddconfig: ch=128,
  ch_mult **[1,2,4]** (x4-upscaler branch), num_res_blocks 2, attn_resolutions [], resamp_with_conv.
- **BN latent normalization (the 128↔32 link)**: `bn_eps=1e-4`, BatchNorm2d(128, affine=False).
  - decode: `z = z*sqrt(var+eps) + mean` (per 128-ch) → rearrange `(c pi pj) i j -> c (i pi) (j pj)`
    (128@h,w → 32@2h,2w; channel ch ↔ c=ch//4, pi=(ch%4)//2, pj=ch%2) → post_quant_conv (32→32 1×1)
    → Decoder.
  - encode (not needed in-app): …→32@H/8 → space-to-depth → 128@H/16 → (z-mean)/sqrt(var+eps).
- Decoder: conv_in [512,32,3,3] → mid (resnet 512, AttnBlock GN(32) 512 q/k/v/proj 1×1, resnet 512)
  → up L2: 3 resnets @512 + Upsample(nearest 2x + conv3x3 512→512) → up L1: resnet0 512→256
  (nin_shortcut 1×1) + 2 resnets @256 + Upsample 256 → up L0: resnet0 256→128 + 2 resnets @128
  → GroupNorm norm_out [128] → conv_out [3,128,3,3] → RGB. ResnetBlock: GN(32)→SiLU→conv3x3→
  GN→SiLU→conv3x3 (+shortcut), no temb. `fused_norm_served` = fp16/bf16-CUDA fast path (same math).
  Total spatial: H/8 (encoder) ×2 (pixel-shuffle) = **16x** ✓.
- diffusers→comfy key conversion handles `mid_block.attentions.N.to_q` → `mid.attn_1.q` etc.

## 3. Oracle (this machine)

- Headless ComfyUI: `python main.py --port 8190 --listen 127.0.0.1 --disable-all-custom-nodes`
  (venv `J:\...\ComfyUI\.venv`, torch 2.12.1+cu130, CUDA ok on the 3060).
- User's exact workflow POSTed as API JSON (`scratch/klein_oracle_body.json`): seed 42,
  fp8_e4m3fn, TE device cpu, 4 steps, 1024², cyberpunk-market prompt →
  **`output/Flux2-Klein-4B_00001_.png` (2,219,324 B) in ~40 s** — vision-verified on-prompt
  (neon market, wet-asphalt reflections, stalls, figures, rain streaks).
- Stage goldens (embeddings, per-step latents, final latent) via torch scripts using comfy's own
  loaders (`comfy.sd.load_clip` / diffusion-model load path) — for C++ parity gates.

## 4. Engine integration (ltx-strata)

- New sources (flat layout like gemma4.*): `flux2_tokenizer.cpp` (BPE + template + pad/mask),
  `flux2_te.cpp/.cu` (Qwen3-4B), `flux2_dit.cpp/.cu` (MMDiT), `flux2_vae.cpp/.cu` (decode),
  `flux2_scheduler` (sigmas + euler) — reused: safetensors.cpp, kernels, RNG.
- CLI: `--image <prompt> [--img-width/--img-height/--img-steps/--img-seed/--img-out]`
  (image mode, no audio/video). Server: `POST /api/image` → PNG bytes/path; config keys
  `klein_dit/klein_te/klein_vae/klein_tok` (defaults = the J: ComfyUI paths above).
- Web UI: "Image" tab (prompt, W/H presets incl. slot aspect, steps, seed, generate) with
  **"Use as pin"** → feeds the I2V / FULL mode-2 image slot. Generated images also listed
  for reuse.
- Memory plan (12 GB card): sequential phases — TE (8 GB bf16, stream or fit) → encode → free
  → DiT (7.75 GB bf16 in VRAM or streamed; activations small at 4608 tokens) → sample → free
  → VAE (63 MB weights, fp32) → decode → PNG. Same proven pattern as LTX phases.
- Compute: bf16 DiT/TE (fp16 fallback), fp32 VAE; no fp8 in v1 (parity reference = bf16 oracle).

## 5. Build stages + parity gates

| Stage | Deliverable | Gate |
|---|---|---|
| S0 | scheduler sigmas + euler flow step (CPU) | exact vs `get_schedule` formula values |
| S1 | tokenizer (template+BPE+pad512+mask) | token ids + mask == oracle dump |
| S2 | Qwen3-4B TE | embeddings [B,512,7680] vs oracle (max-abs/cos) |
| S3 | DiT forward | v_pred vs oracle per-step (oracle noise+emb inputs); full chain final latent PSNR |
| S4 | VAE decode | image vs golden PNG (PSNR > 40 dB fp32 path) |
| S5 | engine wiring CLI/API/UI/pins | end-to-end in-app image; seed reproducibility |
| S6 | docs + README + commit/push | — |

## 6. Resolved by oracle (2026-12-31, all goldens in scratch/klein_goldens/)

- **Timestep input = RAW sigma** (model sees t ∈ [0,1]: [1.0, 0.9673840403556824,
  0.9081438779830933, 0.7671999335289001]); the ×1000 happens inside timestep_embedding
  (time_factor) — confirmed by forward_orig hook.
- **DiT does NOT use the attention mask**: with-mask vs no-mask final latent byte-identical
  (sha 9a20e9ed…). Cond carries attention_mask [1,512] (43 real tokens, pads from 43) and the
  TE masks pads internally, but the DiT joint attention runs unmasked. Port: no DiT mask.
- **Per-step v_pred goldens** [1,4096,128] fp32 saved (step0..3) + timesteps — S3 bisection
  targets. v_pred is PRE-unpatchify token layout.
- Gate shas: tokens ad96be72 (512 ids), embeddings ff7d0f51 [1,512,7680] fp32, noise
  0ec1f6ab [1,128,64,64], final_latent 9a20e9ed, image_tensor 49e83c73 [1,1024,1024,3] fp32
  [0,1]; sigmas float64 exact. Sampling 4 steps ≈ 5 s on the 3060 (fp8).
- tokenize(string) is the node path (list form differs — use string).

## 7. Open items

- Noise RNG: v1 = engine-internal seed→noise (self-consistent); ComfyUI `prepare_noise`
  bit-parity deferred (oracle noise injected for parity debugging).
- fp8 golden (user's exact dtype) vs bf16 port: bf16/fp32 oracle = parity reference here
  (goldens computed from fp8 weights! — if C++ bf16 weights diverge beyond tolerance,
  regenerate goldens with weight_dtype default/bf16).
- 8B variant (qwen3_8b TE, 12288 taps) — out of scope v1.

## 8. Build status (2027-01-01) — COMPLETE through S6
- **S0–S4 CPU ports gate-pass** vs the fp32/fp16 oracle (commits e61bc24 / 1c7cfaa /
  aab648a / 8bcfa3e); gates preserved in `scripts/`.
- **S5 chain entry** `--flux2-klein` (5a9d310): tokenize→TE→seeded noise→euler DiT→VAE→BMP
  in-process with the klein_gen.py JSON contract; full 1024² e2e PASS on GPU (~24 s total:
  TE 3.7 + DiT 4×4.5 + VAE 1.6), vision 9/10 prompt adherence.
- **S6 GPU acceleration — all stages gate-pass**: TE 3.5 s vs 35 s (de88411), DiT 4.7 s/step
  vs 390–650 s (d4d155b, teacher-forced ≥0.999 per step), VAE 1.8 s vs 324.7 s = 180×
  (7d94571, corr 0.99999 vs the fp16 goldens). `FLUX2_{TE,DIT,VAE}_FORCE_CPU=1` opts out;
  GPU failures print and fall back to the CPU port (never silent).
- **Server**: `klein_backend` config switch (comfy default | native = in-app chain coprocess,
  config keys klein_te/klein_dit/klein_vae/klein_tokdir); UI selector in the Reference card.
  CPU-verified (config round-trip + refusal path); happy path GPU-gated.
- Remaining: GPU happy-path check of the native server backend; 8B TE variant (out of scope).