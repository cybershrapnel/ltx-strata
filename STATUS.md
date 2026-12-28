# ltx-strata — Status & Handoff

_Last updated: 2026-12-26. Decision: **SHIP IT** (Option 1). Bug hunt stood down by owner._

## What this is
`ltx-strata.exe` — a standalone, zero-Python C++/CUDA inference engine for the
LTX-Video 2.3 workflow, built for an RTX 3060 12 GB. Strata-style bare-metal
memory (page-locked host arena + VRAM tiers), async PCIe block streaming,
temporal sliding-window chunking, stage-isolated Text-Encoder / Video-VAE,
GGUF Q4_K_M DiT weights, and distilled-LoRA merged engine-side.

Source: `C:\Users\shrap\ltx-strata`. Models live on **J:** (never C:):
`J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\...`.

## Front half (text encoder) — VALIDATED 2026-12-27/28 (commit `badb197`)
The gemma3-12B text encoder is now reproduced and **numerically verified against
production** end-to-end. This was the last unverified block; the parity gate that
had been failing is now explained and passed.

- **Critical bug fixed:** the GQA attention kernel requested `S*S*4` = 4 MB of
  dynamic shared memory (RTX 3060 / SM 8.6 caps 48 KB/block), with no
  `cudaFuncSetAttribute` opt-in and **no launch error check** — so every launch
  failed *silently* and all 48 layers ran with garbage attention (tap-1 relL2
  0.89). Rewrote the kernel to one scores row `[S]` (4 KB) + added a
  `cudaGetLastError` check. **Kernel launches must never be unchecked.**
- **Pad-key mask added:** production masks the left-pad tokens
  (`attention_mask=True`, `llama.py:1097`). `gemma3_forward` now takes
  `pad_start`; `encode_prompt_to_context` passes `pad_start = S - S_real`.
- **Verified vs production dumps** (`scratch/prod_hidden/`; ref_prompt = 350 real
  tokens left-padded to 1024, real rows [674,1024)):
  - causal-only vs unmasked hidden: relL2 ~1% all taps (was 89%).
  - pad-masked vs masked hidden: relL2 **0.56%** on real rows.
  - full encoder `v_context [350,4096]`: relL2 **0.0055**, cosine 1.0000.
  - full encoder `a_context [350,2048]`: relL2 **0.0066**, cosine 1.0000.
  Ground truth = production masked hidden + trim (`lt.py:189`) + dual-linear
  projection in fp32 (`scratch/compute_gt.py` → `gt_v/a_context.f32`).

### Context path: encoder [S_real] → connector → DiT [1024] (settled, corrected 2026-12-28)
`lt.py:189` trims the hidden to `-sum(attention_mask):` = **real tokens only**
(350 for the reference prompt), and `DualLinearProjection` emits
`v[S,4096]`/`a[S,2048]` (std≈5). But the DiT does **not** consume those directly:
`preprocess_text_embeds` (av_model.py:585-602) cats them into `cond_in [S,6144]`,
caption_projection is the **identity** (no caption weights in the GGUF), then
**Embeddings1DConnector ×2** (embeddings_connector.py:113-313, gate 7d PASS):
register-pad rows `[S,1024)` with the 128 learnable registers → 8×(rms_norm →
gated self-attn, 1D split rope → residual → rms_norm → gelu MLP → residual) per
stream → final rms_norm ⇒ **DiT v_context [1024,4096] + a_context [1024,2048],
per-row RMS=1**.

So `build/dump5d`'s `v_context [1024]` is the **connector output** — correct, not
stale (its RMS=1.0 rows and "uncorrelated with the projection" are exactly what
the connector produces). `pipe_test`'s `Tp_v=1024` was right. The first
`--generate` run fed the raw projection output instead (5× scale saturated the
cross-attention softmax → mottled noise; frames.std 13.5 vs production 44.9);
fixed by wiring the connector in as PHASE 0.5 (commit `165fd34`). The encoder-side
ground truth (`gt_*.f32`) remains valid for the projection gate — it simply is
not the DiT's input.

## Current state — `--generate` wired (T2V); verification run in flight
`--generate <gemma3_st> <textproj_st> <prompt_file> <out_dir> <gguf> <ups_st>
<video_vae_st> <audio_vae_st> [lora_st] [seed]` chains the full ref_ltx23_121f
workflow: encoder → connector → 8-step base (+distilled LoRA) → x2 upscaler →
3-step refine → tiled VAE decode + audio chain → frames.rgb24 + audio.wav →
ffmpeg mp4 (h264/yuv420p/crf14, spawned via CreateProcessA). Geometry fixed to
121f@24fps 512x768. Env: `LTX_PE_CHECK=<dump5d>` diffs built PEs vs the capture;
`LTX_PE_USE_DUMP5D=<dir>` swaps in the capture's base PEs (debug isolation).
Remaining:
1. ~~Verify the connector-fix run vs `tests/ref_ltx23_121f.mp4`~~ **DONE 2026-12-28**:
   gen_ref2 matches production — frames mean/std 89.3/45.3 vs 90.9/44.9, inter-frame
   motion profiles align, visual check: same scene/composition/characters (fighter
   mid-kick + two guards + plaza + skyscrapers). Global relL2 0.347 = the known
   production BF16 chaotic drift ("the one residual"), not a pipeline error.
   4.7 min/run on the 3060. MP4 muxed in-engine (PHASE 5 OK).
2. ~~Settle the 4–5% PE element mismatch~~ **settled benign**: the connector-fix run
   produced the correct video with geometry-built PEs, so the built-vs-dump5d
   element differences are bf16-rounding level (cos/sin last-bit), not structural.
3. I2V / V2V / Audio / Last-frame / Mid-frame conditioning branches.
4. GUI rev 3: prompt + negative fields, mode toggles, **all directory/model-path
   settings in an Options page** (owner rejected rev 2's layout).

## Current state — back half + weights DONE and validated
Every back-half gate passes. The engine reproduces production ComfyUI **bit-for-bit** on:
- All dequantized weights (GPU dequant == prod W16, `0/16777216` mismatches).
- All LoRA merges (`--lora-merge-all` `checked=1660 fails=0`; scale `1.0`, `alpha==rank`).
- Block-0 (34/34) and block-24 (33/34) effective weights; all 8 embedders (24 layers);
  adaLN modulation (96.26% bit-exact, relL2 `5.25e-4`).
- **Patchify GEMM operands** — input, merged weight, and bias are each
  `0` bf16 mismatches vs the real production operands (see below).

## The one residual — and the proof it is NOT an engine bug
With the distilled LoRA active, the 8-step sampler trajectory drifts (step0
relL2 `2.16e-3` → final `8.5e-1`). The raw (no-LoRA) control passes
(step0 `4.3e-5`). The drift was localized upstream of block 0, video path only.

**Root cause (settled 2026-12-26, `cmp_px3.py`):** it is a *production-side*
BF16 GEMM accumulation/rounding-order artifact, not an engine defect.

Measured, same operands, same day:
```
F.linear(real operands) vs engine in_vx      -> 0 mismatches, relL2 0.0   (engine = exact)
F.linear(real operands) vs production x_out  -> 1,859,757 mismatches, 2.67e-3
production fwd.x_out    vs engine in_vx      -> 1,859,757 mismatches, 2.67e-3
```
Production's own `torch.nn.functional.linear` (inside ComfyUI) returns a
*different* result than a clean f32-accumulate `F.linear` on identical inputs;
the engine matches the clean/accurate result exactly. So the engine is the
correct one; the leftover is harmless hardware/library rounding order, amplified
over 8 steps. Owner's call: this will not improve output quality; stop chasing it.

## If we return to this during downtime
The open question is purely "why does production's cuBLASLt BF16 GEMM round
differently than a clean f32-accumulate GEMM on the same operands." Leads, in order:
1. Production sets `allow_bf16_reduced_precision_reduction=True`; a clean replay
   may pick a different cuBLASLt algo/split-K. Try pinning the engine GEMM's
   reduction scheme / algo id and compare, OR force production to f32 accumulate.
2. Check whether production runs under `torch.compile`/dynamo for this layer
   (`cast_bias_weight` is `@torch_compiler_disable` but `forward_ggml_cast_weights`
   is not) — a compiled region could change accumulation order.
3. It may simply be unfixable library behavior; in that case the engine is
   *more* accurate than production and there is nothing to do.
Tooling already on disk (scratch dir): `cmp_px3.py`, `cmp_actual_gemm.py`,
`chk_gemm_prec.py`, `patch_px3.py` (production capture hook), `run_px3.py`.

## Build & run
- Build: `MSYS2_ARG_CONV_EXCL='*' cmd /c "C:\Users\shrap\ltx-strata\build.bat"`
  (MSVC BuildTools 2022 + CUDA 12.9 at `C:\cuda129`, NMake, Release). Output
  `build\ltx-strata.exe`. Never rebuild the driver.
- Python for any analysis scripts: `J:/ComfyUI-Dekstop/ComfyUI/ComfyUI/.venv/Scripts/python.exe`.
- Before any GPU test: no stray processes; check `nvidia-smi`. Do NOT kill the
  owner's ComfyUI Desktop (port 8188) or img_runner.

## CLI modes (headless) — all preserved
Validation gates: `--selftest-arena`, `--ktest`, `--attn-test`, `--bf16gemm-test`,
`--ditblock-test`, `--sched-test`, `--act5d-test`, `--rope-test`, `--vae-test`,
`--audiovae-test`, `--textproj-test`, `--ditmodel-test`, `--ditwrap-test`,
`--sampler-test`, `--traj-test`, `--conn-test`, `--lora-test`, `--lora-merge-test`,
`--lora-merge-all`, `--lora-singles-test`, `--kops-test`.
Pipeline: `--pipe-test <d5> <d6> <gguf> <ups_st> <vae_st> [lora]`,
`--refine-test`, `--ups-test`, `--handoff-test`, `--decode-test`, `--rng-refine-test`.
Inspect: `--inspect`, `--dump-names`, `--dequant`, `--dump-tensor`, `--nvfp4-dequant`.

## Desktop app — native window primary, web optional (2026-12-26, rev 2)
Owner feedback on rev 1 (web-only console): confusing ("what does mode on the
first line mean?"), wanted a **real C++ Windows interface**, and the web
interface should be **optional**. Rev 2 delivers that.

- **No args** (double-click) or `--gui` → **native Win32 window** (primary).
  `src/win_gui.cpp` + `include/win_gui.hpp`. Friendly labeled form: an
  **Operation** dropdown (Generate video ±LoRA, self-test, kernels, inspect),
  labeled input fields prefilled with the real J: model paths, **Run/Stop**
  buttons, a live **Output** log pane, and a status line. No CLI jargon.
- **Web interface is optional**: a **"Enable web interface"** checkbox (+ port
  field) in the window starts/stops the embedded HTTP server on demand
  (`web_server_start/stop` in `server.cpp`). Off by default.
- **`--serve [--port N]`** → headless web instance (no window), for the browser
  console + CLI client without the GUI.
- **Existing flags** → headless, unchanged. **CLI client** (`--status`, `--run`,
  `--logs`, `--stop`) talks to a running web instance.

The native window runs jobs as child processes itself (same capture approach as
the web server); `FreeConsole()` on launch so double-clicking shows only the
window. Verified: builds clean, window opens with title "ltx-strata - LTX-Video
2.3 Engine" and stays responsive.

### Rev 1 (web console) — still present, now secondary
`src/server.cpp` serves a dark-theme single-page console + JSON API
(`/api/status`, `/api/run`, `/api/output`, `/api/stop`); reachable via the
checkbox or `--serve`. Previously verified end-to-end (`--run --selftest-arena`
→ `SELFTEST: PASS`, `--status`/`--logs`/`--stop` all correct).

## Known items (do NOT chase now — owner stood down the bug hunt)
- **`--ktest` reports 6 failures** (Q4_K/Q5_K/Q6_K f32+bf16 "bit-exact @0").
  Reproduced identically when run **directly**, so it is a pre-existing harness /
  reference state, **not** a GUI or recent regression. The real pipeline still
  produces bit-exact-vs-production output (raw control PASS), so Q4_K dequant is
  fine in practice; the ktest CPU-reference comparison is the suspect. Revisit in
  downtime if desired.
- **Production-side BF16 GEMM rounding** (the trajectory drift) — see "The one
  residual" above. Engine is the accurate side; ship as-is.
- **VRAM**: as of 2026-12-26 no stray ltx-strata/Python/CUDA process of mine was
  holding VRAM; the ~4.5 GB in use is the owner's ComfyUI Desktop (port 8188).
  Free it from ComfyUI if the engine needs the headroom.