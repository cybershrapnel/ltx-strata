# ltx-strata — Status & Handoff

_Last updated: 2027-01-01 (late). Music-video system complete: frame-perfect
segments + ONE continuous source-audio overlay, swarm-MV trim protocol, the
🎬 Storyboard mode (per-chunk first/middle/last frames, Klein gen per slot,
per-chunk render/monitor/control, continuity chain, agent-drivable API), and
Klein native C++ as the default backend._

## 2027-01-01 (late) — Music-video system: frame-perfect audio + storyboard mode + native default
- **Music-video audio fix (60317ad)**: segments frame-perfect (`trim_last_frame`
  drops the +1 chain frame → exactly D seconds each); `video_orig_audio.mp4` =
  the ENTIRE source audio in ONE continuous overlay (orig_mux_single) — zero
  gaps/drift. CPU-verified: fulltrim PASS, fullpipe fractional tail (45+45+10.5
  → final 2412 frames = 100.5×24 exactly), even:N, orig-mux regression.
- **Swarm-MV frame-perfect slices (4329ebb)**: `trim:1` spec key (fullswarm
  handler ONLY) → worker passes `--trim-last-frame`; normal --generate/swarm jobs
  untouched (compile-enforced default); old workers ignore the key (safe).
  CPU-verified on the wire (3 specs, dur 45/45/11, seeds 42/43/44).
- **Storyboard mode (this commit)**: 🎬 card + full HTTP API (docs/STORYBOARD_API.md):
  split a song into chunks; per-chunk first/middle/last slots (upload OR ✨ Klein
  native genframe 768×432 with `--no-cpu-fallback`); per-chunk prompt/seed
  overrides; per-chunk render with live status (monitor / control / re-render any
  subset); continuity = first-image pins OR last-frame→next-first chain (auto
  after each render + manual `chainframe`); concat REQUIRES all chunks →
  `--mv-concat` (frame-perfect + one global original overlay). State file-based
  under output\<run>\storyboard\ (restart-proof). Agent-drivable end to end;
  mequavamp-staged audio is the default split source.
- **Klein native C++ is the DEFAULT backend** (owner: "default is python and not
  C++, that's bs"); comfy still selectable. New `--flux2-klein --no-cpu-fallback`
  (stages refuse to burn CPU when the GPU fails/unavailable — owner rule).
- **`--last-frame <in.mp4> <out.png>`** engine CLI (chain-handoff extraction).
- CPU-verified (GPU blackout still on): 12/12 storyboard HTTP checks on an
  isolated instance (fake models → clean refusals, zero GPU), dummy 3-chunk
  concat (101.02 s + orig overlay), --last-frame, --no-cpu-fallback clean fail.
  His mequavamp track re-staged on :8791, ready for the storyboard.

## 2027-01-01 — Klein C++ port complete + GPU chain + server wiring
- **S0–S4 CPU ports gate-pass** (scheduler/tokenizer/TE/DiT/VAE vs the fp32/fp16 oracle —
  commits e61bc24 / 1c7cfaa / aab648a / 8bcfa3e).
- **S5 chain entry** `--flux2-klein` (commit 5a9d310): in-process tokenize→TE→euler DiT→VAE→BMP
  with the klein_gen.py JSON contract; full 1024² e2e PASS on GPU (~24 s), vision 9/10
  prompt adherence (lighthouse_1024_gpu.bmp, seed 837291046).
- **S6 GPU acceleration — all three stages gate-pass**: TE 3.5 s (de88411), DiT 4.7 s/step
  ~100× (d4d155b, teacher-forced ≥0.999), VAE 1.8 s vs 324.7 s CPU = 180× (7d94571, corr
  0.99999 vs the fp16 goldens). `FLUX2_{TE,DIT,VAE}_FORCE_CPU=1` opts out; fallbacks print.
- **Klein server backend switch**: `klein_backend` = comfy (default) | native — native spawns a
  `--flux2-klein` coprocess of the server exe (config keys klein_te/klein_dit/klein_vae/
  klein_tokdir, defaults → J: ComfyUI); UI selector in the Reference card. CPU-verified
  (config round-trip + native refusal path with a fake model path); the happy path is
  GPU-gated (owner's card).
- **mequavamp audio import**: `/api/audio-import` live-verified (path + b64 modes, extension
  refusal, `staged_audio` status); mequavamp.exe is built with the staging ACTION block.
- **Server**: :8791 runs the S6 build (swapped 2027-01-01). Old locked-exe copies removed.

## 2026-12-29 — Pro knobs (full customization surface, zero lockouts)
- **GenKnobs** threaded through engine + server + UI: `--steps` (base sampler steps,
  prod 8; sigma curve resampled piecewise-linear — prod counts reproduce the tables
  bit-exactly, proven by `--sig-test`), `--refine-steps` (prod 3), `--qblock`
  (attention query-block rows, 0 = engine default 4096; bit-identical math, VRAM dial),
  `--tile-w` (decode tile width latent cols; 0/16 = production [0:16)+[14:24) with the
  production GPU blend kernel — K≠2 uses a normalized host feather blend), `--chunk` /
  `--carry` (temporal decode window; 0 = 16/17 or LTX_TWIN_* env), `--res` (1 = 768×512
  native; 2 = 1536×1024 EXPERIMENTAL — preflight scales, warns but attempts), plus a
  full-mode `chain` strength UI field.
- **No lockouts anywhere**: UI number inputs carry no max/min; the server never clamps
  (empty = engine default); the engine refuses plainly BEFORE any GPU work (steps≥1,
  refine≥1, tile-w 0-or-≥3, res≥1, chunk/carry≥0); unrecognized trailing args are refused,
  never silently ignored. Defaults reproduce the production path exactly (sig-test
  bit-exact; K=2 tile layout = production pair; K==2 keeps the GPU blend kernel).
- **CPU offload is the existing architecture**: DiT weights already stream from host RAM
  per tile (GGUFFile + dequant arenas); the knobs are VRAM↔speed dials on top — qblock /
  tile-w / chunk trade VRAM for speed, res scales output. Encoder frees after prompt
  encode; full mode encodes the prompt once for all segments.
- **CLI**: trailing flags in ANY order after the 8 model paths (lora/seed/dur positionals
  are flag-aware and omittable); `--sig-test` = CPU-only math proof; both `--generate`
  and `--generate-full` take the knobs; full mode passes them to every segment.
- **UI presets + persistence** (browser-verified): Production (clears all) / Quick test
  (4+2 steps — fast iteration) / Low VRAM (qblock 2048, tile-w 8, chunk 8) / 2× res (exp).
  Presets only FILL the fields (cumulative, everything stays editable); values persist
  across reloads via localStorage `ltx_knobs` (same pattern as ltx_prompt/ltx_run).
- **res=2 structural audit (CPU) — COMPLETE**: no silent-corruption path found — col arena
  fails LOUD (`conv3d_same` checks M1*K > col_numel → ERR_ARENA_EXHAUSTED + diagnostics; col is
  frame-batched so it's a throughput dial, and res=2 fits: worst case batch=1 ~169M/268M);
  image-pin encodes + insertion derive from knob-scaled HB/WB (`HBx = HB*2`), V2V
  (`video_conditioning_pl`) encodes at base+refine resolution through the same
  `image_to_pixels_pl` path with runtime HB/WB (no hardcoded dims); upscaler forward +
  scratch are formula-driven (`ups_max_*_numel(FB,HB,WB)`); progress parser is dynamic
  (`base step (\d+)/(\d+)` regex — any step count works). Remaining res=2 unknowns are
  GPU-only: real VRAM behavior (preflight warns) + output quality at 2× latent input.
- **Blend-weight math now CPU-proven**: the K≠2 host blend's per-column feather weights live
  in a shared `tile_blend_weight(tl, i, gx, feather)` helper — the tested code IS the shipped
  code. `--sig-test` proves across 5 layouts (prod 24/16 K=2, single-tile 24/32, res-2 width
  48/16 K=4, odd 30/16, extreme 24/3 K=22): every weight ∈ [0,1], every column covered with
  total ≥ 1 (w/wsum normalization is brightness-preserving, incl. 3-tile columns at TW=3),
  single-tile columns exactly 1. Direction verified against the production kernel
  (`k_tile_blend_w`: m1=(W1-w)/feather out, m2=(w-seam+1)/feather in — same crossfade;
  K=2 still uses the kernel, so the default stays byte-identical).
- **Orchestrator pill (UI)**: footer indicator — `orch: off` / `orch: peer idle · depth N` /
  `orch: holding GPU` (accent) — polled from /api/orch-status every 10 s, independent of the
  job poller; browser-verified.
- **Server audit + Range fix (2026-12-29)**: user-controlled file routes (/api/video,
  /api/openfolder, /uploads/) already guarded by `safe_name` (rejects `..`, `/`, `\`);
  runs list capped at 40. FIXED: `send_file` advertised `Accept-Ranges: bytes` but never
  honored `Range` — always 200 full-file (a protocol lie the video element pays for in
  seek stalls on 48 MB full-mode videos). Now: single-range 206 + Content-Range + exact
  partial bytes (suffix form `bytes=-N` too; invalid/out-of-range → graceful full 200);
  `read_request` exposes the header block. Verified byte-exact vs a real run video:
  head/mid/tail ranges cmp-identical, headers correct. Also removed a stale 284 MB
  `frames.rgb24` from output/ (pre-fix leftover; the engine deletes these by design now).
  Harness finding: the browser_exec Chromium has NO working media stack (known-good
  external mp4 canary also stalls at readyState 0; blobs stall too) — player-handshake
  element-side behavior is untestable here; verify the server side with curl range tests
  instead. The owner's Edge app window has full codecs.
- **Swarm v1 — LAN GPU network (2026-12-30)**: machines enroll their GPU with a HOSTING
  instance; the host keeps a member registry (heartbeat, 30 s stale sweep, self-healing
  re-enroll) + FIFO queue; clients submit whole-clip jobs (payload = BYTES via b64 — never
  paths); workers pull jobs via /next, render with the NORMAL engine CLI into
  %APPDATA%\ltx-strata\swarm\jobs\<id>\, POST the mp4 back; clients poll + download into
  their own run dir (UI/stop/runs all behave like local jobs). Endpoints /api/swarm/*
  (status/enroll/heartbeat/next/submit/result/job/result-file/requeue/cancel); config keys
  swarm_host/open/lan/enroll/use/name/url; UI Swarm panel (toggles + name/URL + live status/
  members/queue, 5 s poll). Closed swarm = plain refusal; open/closed gates submits.
  Workers take the canonical gpu-orch lock per job (user jobs always win; start_job refuses
  while a swarm job renders). LAN bind (swarm_lan) = 0.0.0.0 + firewall prompt, restart to
  change; loopback stays default. v1 scope: single clips; full music-video mode renders
  locally (chained segments are sequential by design). VERIFIED CPU-ONLY end-to-end:
  client submit → assignment → worker materialize (prompt byte-exact through the whole
  b64/JSON wire) → engine refusal (steps:0, pre-CUDA) → failure upload → poller shows the
  full lifecycle → exit 1; result upload/download byte-exact via curl fake workers;
  gate/enroll/busy/requeue/cancel/unknown-worker all exact. Bugs found+fixed while testing:
  (1) handler-thread HTTP to our OWN server deadlocks the single-threaded accept loop →
  local submits go in-process; (2) swarm_poll_thread ran INLINE (name ≠ thread) → must be
  std::thread(...).detach()ed by the caller; (3) worker busy-check self-blocked on the
  client's own poll job → exclude "swarm:" cmdlines; (4) swarm_mkdirs dropped the drive
  root ("C:\..." built junk prefixes, real dirs never created → silent write failures);
  (5) cancelled jobs counted as "failed" in stats. Long renders: keepalive thread refreshes
  the gpu lock AND heartbeats busy (membership can't go stale mid-render).
- **Swarm audit round (2026-12-30, CPU-only)**: fresh-eyes pass over the whole swarm block
  found + fixed: (1) **keepalive/sweep race** — the render keepalive's FIRST busy beat fired
  at T+30 s while eviction pulled stale members at T+30 s; a slow job could be requeued
  mid-render, its result then rejected (job no longer "assigned"), and the worker would
  re-pickup the same job in a zombie re-render loop — FIXED: keepalive beats IMMEDIATELY on
  start + eviction threshold 30 s → 75 s (> one beat period). (2) **dead-worker stranding** —
  a job assigned to a vanished worker never completed; sweep now REQUEUES jobs whose worker
  is gone. (3) **zombie result uploads** — results now require state==assigned AND a
  matching worker_id (query param) so a requeued/reassigned job can't be overwritten by the
  old worker. (4) **Stop couldn't kill a same-machine swarm render** (client poll job has no
  process) — capture_run gained a proc-sink; stop_job TerminateProcess-es the worker engine.
  (5) **poller could write a plain-text 404 as video.mp4** — done-branch now validates the
  ftyp box at offset 4. (6) worker image triplets default empty strength/pos like the local
  path; (7) http_req_to resolves hostnames via getaddrinfo (coordinator URL by computer
  name); (8) b64_decode now stops at '=' padding instead of skipping it. INCIDENT during
  verification: one e2e request body arrived corrupted (one-off, never reproducible —
  3/3 inline retries + file-based body byte-exact; client's own prompt_gui.txt proved the
  corruption was in the arriving body, not the app) — the corrupted spec lost steps:0, the
  engine fell back to 8 steps and STARTED A REAL RENDER (blackout!) — caught via
  nvidia-smi compute-apps + CIM CommandLine forensics, killed (main+engine), GPU freed;
  the zombie loop it triggered is exactly what fixes (1)-(3) now prevent. LESSON (testing):
  byte-exact test bodies MUST go through --data-binary @file, never inline multi-line -d
  through the tool-call chain. DIAGNOSTIC PLAYBOOK: swarm job dirs under
  %APPDATA%\ltx-strata\swarm\jobs\<id>\{meta.txt,prompt.txt} show the exact spec a worker
  received; nvidia-smi --query-compute-apps + Get-CimInstance Win32_Process CommandLine
  identify stray engine children instantly. Final e2e re-verified on the fixed build
  (file body → refusal → failure upload with worker_id → poller lifecycle → exit 1 →
  worker idle); SIG_TEST PASS, refusals exact, swarm neutral, 1 process, UI 200.
- **Bug-hunt pass (2026-12-29) — full-mode + conditioning audit**: full-mode mechanics
  verified sound by reading (chunk walker handles LIST/odd padding, truncated-data loud
  failure, fractional last segment, chain-extraction failure degrades with a warning,
  single-segment copy bypasses concat, pin strength clamped [0,1] engine-side). TWO FIXES:
  (1) V2V frame extraction + A2V audio decode used `std::system` (cmd.exe — metacharacters
  `& | ^ %` in paths break it) → now `ltx_run_process` (CreateProcessA, no shell);
  (2) `full_concat` now escapes `'` in the concat list (`'\''`) — CLI run dirs CAN contain
  apostrophes. Audited clean: `image_to_pixels_pl` (center-crop NOT stretch, crf-35 x264
  LTXVPreprocess parity, raw-size checked, res-aware dims), `audio_conditioning_pl`
  (plain refusals never fallback, formula-driven scratch, fit_audio tail-generate/trim +
  keep-mask correct, channel-major indexing exact). FULLPIPE regression EXACT after the
  fixes: 45+45+10, final 48,542,220 B, chain 72,817 B, 00:01:40.02.
- **Fail-fast + truth chip (2026-12-29)**: the prompt-file read now runs BEFORE the VRAM
  preflight — a typo'd path refuses instantly without spinning up a CUDA context (all
  fake-path CLI tests are now completely GPU-free; verified: refusals/env-fallback/passthrough
  print no preflight WARNING). `LTX_TWIN_CHUNK`/`LTX_TWIN_CARRY` env fallback verified
  end-to-end through the knob echo. The result card's resolution chip (`#specRes`) now tracks
  the engine's actual `output WxH` geometry line — a res=2 run shows 1536 × 1024 instead of a
  stale static label. The failure toast now catches EVERY engine refusal phrasing (must be /
  invalid / not found / cannot / required / unrecognized / out of range / no ffmpeg) —
  browser-verified 11/11 refusals caught, benign progress lines clean; a knob typo used to
  surface as a generic "Engine exited with code 1".
- Verified (CPU): build GREEN; SIG_TEST PASS (bit-exact tables, monotone resample at 12
  counts, tile-layout coverage); 7 entry-point refusals exact; passthrough echo + res=2
  preflight scaling; server-format argv intact; app restarted, Pro panel served (HTTP 200,
  browser-verified). GPU numerics for res=2 / K≠2 blends / non-prod step counts = owner's
  16 GB card (copy `build\ltx-strata.exe` + `web\index.html`).

## 2026-12-29 — V2V + A2V + full music video mode
- **V2V** (`--video <path> [strength]`): source decoded + pinned through the proven image-pin
  path (extended pins, every latent frame from evenly-spaced keyframes). Compiled; GPU gate pending.
- **A2V** (`--audio <path>`): ffmpeg → 16k mono f32 → mel frontend → audio-VAE encode (46/46
  weight tensors verified vs the real safetensors) → fit_audio trim/pad → content-pin in the x+x0
  sampler passes → output audio decoded from the encoded latent (muxed track = exact source
  roundtrip). UI audio drive live. GPU-numeric gate pending (owner tests 45 s on the 16 GB card).
- **Duration UNCAPPED** at every layer (UI number input, server pass-through, engine clamps
  removed, VRAM preflight warns-but-attempts). Owner's rule: "if it errors it errors."
- **Full music video mode**: `--generate-full` / server body `full:1` / UI "Full music video"
  checkbox. One source audio → sample-exact whole-second segments (Duration field = seconds per
  segment) → `generate_cmd` per segment with the prompt encoded ONCE (`pre_enc`) → last frame of
  segment i chained into segment i+1's first pin (`-sseof` extraction; strength 1.0 default, 0 =
  off) → ffmpeg concat (stream copy, re-encode fallback) → one `video.mp4`. Progress bar shows
  Seg i/N. `--fullpipe-test` (CPU-only mechanics smoke) PASSED: 100 s → 45+45+10, exact slice
  bytes, chain png extracted, concat duration 00:01:40.02. GPU end-to-end gate pending with A2V.
- **Test topology**: the owner runs the app on the separate 16 GB machine (192.168.7.218). This
  box maps Z: = `\\192.168.7.218\ComfyUI-Shared` but it is READ-ONLY from here, and the server
  binds 127.0.0.1 only. After exe/web changes the test machine stays on the OLD build until the
  owner copies `build\ltx-strata.exe` + `web\index.html` (the only two files that change).
- **Orchestrator client (GPU sharing with mequavamp) — two layers**: Settings → "Share GPU with
  MEQUAVAMP" (`share_gpu`) gates every job on a gate thread. (1) Politeness HTTP layer:
  free_vram → wait-idle (600 s cap) → hold → auto-release; transports HTTP 8181 → snapshot
  (15 s freshness) → agent files. (2) Canonical file lock (mequavamp docs/GPU_ORCHESTRATOR.md,
  authoritative; works with mequavamp OFF): %APPDATA%\gpu-orch\gpu-owner.json acquire
  (free/stale/ours only, never steal a fresh lock, bounded 30-min force-acquire escape), 30 s
  refresh thread during the render, release + idle publish on exit; publishes
  gpu-orch\ltx-strata.json (state idle|waiting_gpu|rendering, depth, wants_gpu) at startup +
  every transition, atomic tmp+rename writes. Verified 2026-12-29: mock HTTP sequence exact;
  lock tests — startup publish, free-lock acquire+release, fresh foreign lock waits then
  bounded-escapes, stale foreign lock acquires immediately, final shared state clean
  (owner null, mequavamp.json untouched). Real-player run still pending.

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
3. ~~I2V / V2V / Audio conditioning branches~~ DONE 2026-12-29 (image pins, `--video`,
   `--audio`; GPU-numeric gates pending on the 16 GB card). Last-frame/Mid-frame ride the
   same pin triplets. Full music video (multi-segment) mode also built — see top section.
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

## Desktop app — native window primary, web optional (2026-12-28, rev 3)
Rev 2 was rejected by the owner ("crappy white ui", no prompt field, model
paths not on an options page). Rev 3 is the accepted shape — screenshot-verified:

- **No args** (double-click) or `--gui` → **native Win32 window**, dark theme,
  owner-drawn buttons/checkbox/page toggles. `src/win_gui.cpp`.
- **Generate page**: mode combo (T2V / I2V / V2V / A2V / Last-frame / Mid-frame
  — only T2V runs; the rest are engine work items and say so in the log),
  prompt + negative prompt fields (persisted to `gui_prompt.txt` /
  `gui_negative.txt`), seed, **Duration (sec)** (UNCAPPED per owner rule — plain
  input, no max/clamp/refusal; integer D → frames=24D+1, FB=3D+1, Ta=25D+1, mel=100D+1; D=5 bit-identical to the
  verified reference, D=3 verified end-to-end), live **streaming** log
  (engine stdout `_IONBF`), Generate/Stop/Open-output buttons.
- **Options page**: every model path + output folder (persisted to
  `gui_config.ini`; defaults = the J: model files), optional web-interface
  checkbox + port (off by default), Save settings. Run validates that the
  model files exist and lists any missing ones in the log.
- Win32 pitfalls hit & fixed: `WM_DRAWITEM` goes to the control's **direct
  parent** (page-resident owner-drawn buttons need routing there — shared
  `gui_drawitem()`); MSVC `setvbuf(NULL,…)` fastfails (0xC0000409) and
  `_IOLBF` didn't flush per-line → `_IONBF` with a valid static buffer.
- A running GUI **locks `build\ltx-strata.exe`** — close it before rebuilding.
- **`--serve [--port N]`** → headless web instance; **existing flags** unchanged;
  **CLI client** (`--status`, `--run`, `--logs`, `--stop`) talks to a running
  web instance. Jobs run as child processes; `FreeConsole()` on launch.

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

## Full music video — mode 2 (per-image), 2026-12-29
- **What**: Full mode gained a second driving mode beside the proven simple one.
  Simple (mode 1, default): same pinned images on every chunk, Duration = chunk
  length. Per-image (mode 2): upload N images → N chunks, chunk i driven by
  image i, chunks timed evenly from the audio (audio ÷ N; whole-second middle
  slices, last chunk absorbs the remainder; ≥1 s geometry enforced — plain
  refusal when N images can't fit). Per-image role toggle: **First only** (1 pin)
  or **First+Middle+Last** (3 pins, wire role `all`).
- **Pin order**: per-image mode puts the chain pin FIRST, then the chunk's image
  pins — later-wins stacking means the user's image takes frame 0. Simple mode
  keeps the old order (chain deliberately overrides the user's first pin).
- **Wire**: body `fullmode:2` + `image:` triplets (pos = first|all) + trailing
  `--full-per-image` flag; seg_dur argv ignored in mode 2. Engine writes
  `full_plan.txt` in the run dir (chunk timings + image roles + per-chunk seed).
- **UI**: Full-video mode selector under the Full music video checkbox; mode 2
  reveals the image-set manager (multi-upload via /api/upload, role select,
  ▲▼ reorder, remove, thumbnails, localStorage `ltx_imgset`). generate() sends
  imgSet lines (strength 1.0) instead of the 3 slots when mode 2 is active.
- **Verified (CPU, zero-GPU)**: fullpipe even:3 → 33+33+34 PASS; even:7 →
  6×14+16 PASS; even:101 on 100 s audio → clean refusal; 45 s regression
  byte-identical to the FULLPIPE reference (48,542,220 B); refusals before any
  model load: no images / bad role / missing image / steps:0; server: mode-2
  no-image refusal + argv carries `--full-per-image` + triplet (checked via
  /api/status; engine refused at steps:0, zero GPU); UI: toggles, real upload
  flow, role/reorder/remove, guard toast, generate() body capture, mode-1
  regression; SIG_TEST PASS. **Real render: GPU-gated (owner's 16 GB card).**
- **Dispatch argv contract** (--generate-full): 8 model paths (argv[2..9]), then
  optional positional lora/seed/seg_dur/chain, then image triplets (path,
  strength, pos as 3 separate args), then trailing flags (--audio, knobs,
  --full-per-image) in any order. Manual test commands MUST match this layout
  or tokens shift into the wrong slots (cost two false "unrecognized argument").
- **Mode 3**: not specified yet — owner to define (candidates: per-chunk prompt,
  per-chunk video drive, AI-suggested scenes).

## Second video: original-audio overlay — BUILT 2026-12-29 (CPU-verified, zero-GPU)
- **What**: every audio-driven render now emits TWO mp4s: `video.mp4` (engine's
  VAE-decoded audio, byte-unchanged) + `video_orig_audio.mp4` (same picture,
  ORIGINAL source audio). Single clips (A2V / V2V-with-audio): one mux after
  PHASE 5 (`-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -af apad -shortest` —
  apad pads a short source, -shortest trims a long one; both streams start at
  t=0 so sync is exact by construction). Full mode: **per-segment** mux +
  concat — each segment's video runs 1/24 s longer than its audio slice
  (+1-frame geometry), so one global overlay would drift i/24 s per boundary
  (10 chunks ≈ 0.4 s); muxing each segment against its own source slice
  (`-ss` accumulated offset, `-t` slice length, apad/-shortest) and concat-ing
  keeps every chunk locked to its picture. Source sample rate/channels
  preserved (aac 192k). Warn-only: a mux failure never fails the render.
- **Serving/UI**: `/api/video?run=X&v=orig` + `/api/has-orig?run=X`; `/api/runs`
  carries a per-run `orig` flag. Result card: "🎵 Watch with original audio"
  player swap + "⬇ Original audio MP4" download — discovery fires BEFORE the
  video stream so the buttons land ~500 ms in (single-threaded server answers
  the small request first). Recent rows get a "⬇ orig" chip (stopPropagation).
  Mode-2 set manager also gained per-image pin strength (wire
  `image:path|strength|role`, persisted in `ltx_imgset`).
- **Verified (CPU)**: `--orig-mux-test` PASS (2 s source pads to the 5.00 s
  video, 8 s source trims to 5.00 s, video stream copied); fullpipe even:3 →
  per-segment orig muxes 33/33/34 s + concat 1:40.06 with the primary
  byte-identical (48,602,386 B); 45 s regression byte-identical (48,542,220 B)
  + second video emitted (47,550,027 B); SIG_TEST PASS; server routes exact
  (633,563 B served = source file), 404s clean, runs `orig` field correct;
  UI: buttons appear/swap/hide, chip stop-propagation, strength
  render/persist/body-capture (`|0.7|`, `|2.5|`), discovery timing. Swarm jobs
  Swarm jobs still upload only video.mp4 (protocol extension = future). Real-render
  GPU-gated (owner's 16 GB card).

## Swarm spec corruption — CASE CLOSED 2026-12-30 (bisect run, app INNOCENT)
- **Verdict**: the incident's corrupted worker meta (`prompt:YXVksW==`, no
  `steps:0`) was a **corrupted ARRIVING BODY** — a harness/transfer artifact,
  not an app bug. The app chain is byte-exact, proven by five independent wire
  captures: `-1` file body → exact spec incl. `steps:0`; `-2` direct
  `/api/swarm/submit` exact bytes → byte-identical (isolates store/jesc);
  `-4` inline `-d` body whose COMMAND TEXT had `steps:0` → wire had NO steps
  line; `-6` file body WITHOUT a steps line → wire **byte-identical to `-4`**
  (so `-4`'s body genuinely arrived without steps — the app echoed faithfully);
  `-7` second file body → exact. `prompt_gui.txt` = "audit sweep" (11 B) exact.
- **Mechanism**: inline test bodies traverse JSON→bash→curl escaping layers
  that drop/alter fields in transit (demonstrated controlled: command text vs
  arrived bytes). The original incident body was altered the same way (prompt
  field changed + steps line lost); the repro files written afterwards didn't
  match the original command's actual bytes.
- **Rule (now evidence-backed)**: byte-exact request bodies go through
  `curl --data-binary @file` ONLY — inline `-d` is untrustworthy.
- **Bonus runtime verifications during the bisect** (audit fixes, live):
  sweep requeued `-2` after its sim worker was swept (75 s TTL) and it
  re-fetched correctly (vanished-worker fix works); stop → poller-cancel →
  swarm-cancel chain works; `/next` "unknown worker" for swept members and
  re-enroll refresh works; one swarm client job per instance (the poller owns
  g_job) — by design. No code changes needed.

## Swarm music video — BUILT + CPU-verified 2026-12-30
- **What**: full mode + 🐝 "Render on swarm" = one audio → N INDEPENDENT
  whole-second slices → N **parallel** swarm jobs (real speedup — no chain
  links, montage-style) → client collects, concatenates, muxes the ORIGINAL
  audio. Chained full mode stays LOCAL by design (segments are sequential).
- **Engine helpers** (CPU-only, zero models): `--split-audio <audio> <out>
  <seg:S|even:N>` reuses the tested full-mode splitters + writes
  `swarm_mv_slices.txt` ("sec\twav" per line); `--mv-concat <run_dir>` reads
  `swarm_mv_final.txt` (slice mp4s in order + optional `orig:<audio>` line) →
  full_concat → orig_mux_single. Both in --help.
- **Server**: body key `fullswarm:1` (needs audio; mode 2 needs images; needs
  swarm_use=1 — plain refusal otherwise). Branch: split via engine CLI →
  manifest → N×swarm_submit_clip (slice i: dur=sec_i, seed=base+i, image i in
  mode 2, all knobs passthrough) → `swarm_mv_poll_thread` aggregator: polls the
  N jobs every 3 s, ftyp-checks downloads into `run\slices\`, writes the final
  manifest, runs `--mv-concat` via capture_run (stop-killable via proc sink).
  Failure → cancel queued siblings + honest message + finish(1); stop/abort →
  same cancel, finish(130). Busy-check predicate extended: `swarm-mv:` cmdlines
  don't block same-machine worker pickup (the self-deadlock class).
- **UI**: 🐝 checkbox in fullOpts + guard toast (needs swUse) + `fullswarm:1`
  body key + swarm-panel note. Result card / has-orig / Recent chip work
  UNCHANGED — the aggregator's video.mp4 + video_orig_audio.mp4 land in the run
  dir like any local render.
- **Verified (CPU, fake worker)**: splits seg:45 → 45/45/10, even:3 → 33/33/34,
  refusals (seg:0 / even:101 / bogus mode); standalone mv-concat (3 fakes →
  video.mp4 284,466 B + orig 311,707 B); FULL e2e: 100 s song → 3 jobs on the
  wire with duration 45/45/10 + seeds 7/8/9 + slice audio BYTES → fake uploads →
  aggregator → concat BYTE-IDENTICAL to standalone → has-orig true → /api/runs
  orig flag; failure path (slice 2 failed → "2 other slice job(s) stopped —
  queued ones cancelled; a rendering one finishes on its own", exit 1, no
  video); refusal at swarm_use=0; UI (checkbox visibility, guard toast with 0
  fetches, mode-1 + mode-2 body capture incl. role/strength, no-checkbox
  regression).
- **Worker side: ZERO changes** — slice jobs are plain single-clip A2V specs, so
  old workers render them (no worker version-mix hazard). The CLIENT machine
  (submitting) still needs the new build; both machines same build for 2-machine
  runs (standing rule). Real-render e2e is GPU-gated (owner's 16 GB card).
- Cleanup after verify: config all-0, test run dirs + all test jobdirs removed
  (j758662453-1 evidence kept), 7 stale audit-round jobdirs purged, app
  restarted neutral.

## Full GPU verification campaign — 2026-12-30 night (owner unlocked the dev 12 GB GPU)
Everything below ran on the REAL engine + REAL worker (RTX 3060 12 GB). ENV
FACT: the owner's strata.exe (mequa worker) DYNAMICALLY YIELDS VRAM —
nvidia-smi can read ~0.8 GB free pre-render, then renders fit anyway and
~10 GB frees up after; NEVER kill strata.exe for VRAM.

### Verified PASS (real renders, tonight's runs kept in build\output\)
- T2V 5s: 4.6 min; coherent frame (vision); frames.rgb24 deleted by design.
- A2V 5s: + orig second video; AUDIO ROUNDTRIP NUMERIC PASS — 220 Hz source
  tone dominant in output audio (f220 2.7e8; f440/f880 100x down).
- I2V 5s: frame-0 pin VISUAL PASS (SMPTE bars recognizable).
- V2V 5s: composition tracked at 2 timestamps (vision grid); texture
  softening on some frames = model/style behavior, NOT a pinning failure.
- Full mode 1 (2x5s chained): seam frames "essentially identical —
  continuous" (vision); plan + chain png + per-segment orig mux correct.
- Full mode 2 (3 imgs, even 3/3/4s): plan perfect (seeds 42/43/44, roles
  first/all/first, strengths 1.0/0.8/1.0); chunk-start frames 3/3 derived
  from their pins (vision; img_c was a mandelbrot fractal — asset surprise).
- SWARM MV REAL e2e: worker rendered both slices (~4.6 min each), aggregator
  concat 10.10s/4,171,279 B + orig 3,992,592 B; slices/ + manifests; has-orig
  true. ~10.5 min total.
- Swarm single-clip REAL worker: PASS (bonus — the knobs body rode it).
- Knobs: engine echoed "steps=4 refine=2", samplers ran 4/2 steps (3.9 min);
  swarm jobdir meta proved knobs ride the wire spec.
- Abort path on a real run: /api/stop -> exit 130, queued slices cancelled,
  honest message ("queued ones cancelled; a rendering one finishes on its own").
- steps:0 refusal: instant, pre-CUDA.
- res=2 5s: WORKS on 12 GB — preflight warned (~16.5 GB est vs 11.8 free) but
  the estimate is conservative; finished 17.1 min, 1536x1024, 6.27 MB video.
- Duration floors: D=2 (Tv=672) + D=3 (Tv=960) PASS.

### Bugs found + fixed (build 05:21)
1. **swarm_enroll was boot-only** — the Swarm panel checkbox implies runtime,
   but the worker thread spawned only at boot with enroll=1 (a flipped flag did
   NOTHING: swarm mv sat queued 8+ min with enrolled:false). FIXED: loop spawns
   always, checks the flag every cycle (off -> step down, host TTL sweeps; on
   -> re-enroll), coordinator resolved IN the loop, no early return ever kills
   the thread, nvidia-smi query moved into the enroll branch. Verified: boot
   self-enroll, OFF -> enrolled:false ~3s, ON -> true ~2s, no restart.
2. **v2v_frames left behind: 76 MB / 241 PNGs per 5s V2V run** (~350 MB per
   45s source). FIXED: remove_all after keyframe encode.
3. **a2v_pcm.raw left behind** (320 KB/run). FIXED: removed after the read
   (failure paths keep it for debugging).
4. **D=1 opaque crash** — "dit_model: block 0 forward FAIL (-3)" (=
   ERR_ARENA_EXHAUSTED, arena.hpp) after the 2.4-min encoder load. FIXED:
   generate_cmd refuses duration < 2 s BEFORE the encoder; full_split_audio +
   full_split_audio_even floors 1s->2s; even degenerate last-chunk guard
   0.5->1.5s. Verified: D=1/D=0 instant plain refusals; seg:1 / even:6(10s) /
   even:3(4s) split refusals.
5. **K!=2 host tile blend: bright ghost bands at EVERY tile boundary** — the
   normalized host blend divided each tile's weight by the PARTIAL wsum (only
   tiles processed so far), so earlier tiles contributed w/w = 1.0 on top of
   later tiles' partial weights -> bright superimposed bands over each 64 px
   overlap. Invisible at res=1 (K=2 uses the production GPU kernel blend);
   res=2's K=4 layout hit it 3x — static seams at latent cols 16/30/44 =
   0.33/0.62/0.92 of width, confirmed at 2 timestamps by vision (old run
   05-23-00_080 = before). FIXED (build 05:53): two-pass — accumulate all
   tiles' weights first, then blend with the FINAL per-column totals. Verified:
   res=2 re-render (06-05-01_052) vision-clean at all boundaries; tilew=8
   res=1 (K=4 host blend) vision-clean 2 frames; K=2 regression BYTE-IDENTICAL
   (sha256 d66ee043... = original t2v5 run 03-27-10_750); --sig-test PASS.
   NOTE: the tilew knob's non-default layouts were ALWAYS on this buggy path —
   nobody had eyeballed a K!=2 render until tonight.

### Known limits (documented, not bugs)
- res=2: ~13-17 min for 5s on 12 GB; longer durations will hit the real wall —
  use qblock=1 and/or shorter clips; his 16 GB card has more headroom. Runs at
  res=2 are NOT bit-reproducible across renders on a VRAM-pressured card
  (cuDNN algo/launch variance under the ~16.5 GB estimate vs ~11.8 GB free):
  scene content identical, fine pixels diverge (~21 dB PSNR run-to-run).
  res=1 IS bit-reproducible — verified byte-identical across builds.
- Seg-mode splits whose LAST chunk lands < 2s fail per-segment with the plain
  engine refusal (splitter floors only the base chunk; even mode is guarded).
- Off-prompt subjects on short clips = 22B distilled model behavior (refs
  bit-exact vs production), not engine drift.