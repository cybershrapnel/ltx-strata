# ltx-strata

**Alpha** — a from-scratch C++/CUDA inference engine for **LTX-Video 2.3 and 2.5** (22B distilled, GGUF-quantized) with a local studio web UI, full music-video modes, and a LAN GPU swarm. Everything runs **offline on your own NVIDIA GPU** — no cloud, no API keys, no telemetry.

Verified end-to-end on an RTX 3060 12 GB: a 5-second clip renders in ~2.4–4.6 minutes (2.5 distilled vs 2.3), a 10-second chained music video in ~4–4.5, and 1536×1024 (`res=2`) in ~9–17. See [Status](#project-status) for the full verified matrix.

![LTX-Video Studio](docs/images/app-main.png)

![Recent generations](docs/images/app-recent.png)

*The studio (left: prompt / reference media / duration / knobs / swarm, right: result player + live engine console) and the run history with per-run second-video (`orig`) downloads.*

![Model settings](docs/images/app-settings.png)

*Model paths are configured in the settings modal (persisted to `gui_config.ini`).*

![Music video demo](docs/images/demo-music-video.gif)

*Demo: 10 s song → full music video (mode 1, two chained segments) on an RTX 3060 12 GB.*

---

## What it does

Point it at text, images, audio, or video — it generates video:

| Mode | What you give it | What you get |
|---|---|---|
| **T2V** | prompt + duration + seed | video with generated audio |
| **I2V** | one or more images (First / Middle / Last pins, per-image strength) | video that continues your images |
| **V2V** | source video | reimagined video tracking the source composition |
| **A2V** | prompt + audio | video driven by the audio's rhythm/content |
| **Full music video — mode 1** | song + duration | chained segments, continuous across seams (last frames feed the next segment) |
| **Full music video — mode 2** | song + N images | each image pins its own time slice of the song |
| **Second video** | any of the above with audio | an extra `video_orig_audio.mp4` carrying the **original** audio track |

Duration is an **uncapped input** — the engine refuses plainly (with a reason) on geometry it can't run; it never silently clamps. A 2 s floor is verified (1 s clips exhaust the DiT scratch arena); everything above that is yours to try.

### LTX-2.5 mode (variant dropdown)

The studio has a **Model variant** switch (2.3 / 2.5, persisted) that remaps every component path — no restart, no second install. LTX-2.5 (Aug 2026) swaps the text encoder to **Gemma 4 12B** (the community with-proj file bundles the text projection under the same tensor names the 2.3 projection uses), ships a **distilled 22B DiT** as a self-contained GGUF (no separate LoRA needed), and new VAE/upscaler files whose tensor names are *identical* to 2.3's — so the same engine kernels run both variants; only paths change. Recon-verified: identical sigma schedule, latent geometry, and tokenizer encodes (the 2.5 encoder's bundled tokenizer produces the same raw encodes as the 2.3 sentencepiece path); 2.3 stays byte-reproducible while 2.5 runs. Full evidence: [docs/LTX25_PLAN.md](docs/LTX25_PLAN.md).

### Pro knobs (no lockouts — test your system, if it fails it fails)

`steps`, `refine`, `qblock` (query-blocked attention for long clips), `tilew` (decode tile width), `chunk`/`carry` (temporal decode windows), `res` (1 or 2 → up to 1536×1024), seed, LoRA paths. A VRAM preflight estimates peak scratch and warns before you burn minutes — then attempts anyway.

### GPU swarm (LAN)

Any machine on your network can enroll as a **worker** (runtime toggle — no restart), and one machine can **host** the job queue. Single clips and **music videos** both swarm: a music video is split into independent per-slice jobs (parallel across workers, montage-style — the UI discloses this), rendered by whichever workers pick them up, then concatenated + muxed with the original audio on the host. Every worker carries the second video (orig-audio) back too.

> **Version hazard:** all machines in a swarm must run the *same* build. A new worker against an old host corrupts results (the old host stores the second video as the result).

## Architecture (one paragraph)

A hand-written CUDA inference stack — no Python, no PyTorch at runtime: GGUF dequantization (with GPU dequant paths verified bit-exact vs CPU), the 22B DiT with per-frame masked timesteps for image pins (production-parity KSamplerX0Inpaint blending), a causal 3D VAE (video + audio) with **temporal chunked decoding** (carry/chunk windows so 45 s+ clips fit in modest VRAM), query-blocked refine attention for long durations, a Gemma-3-based text encoder path with text projection, tiled decode with production-parity GPU feather blending (K=2) and a normalized host blend for arbitrary tile widths (K≠2), and an x264 mux through ffmpeg. Single `ltx-strata.exe` (~3.5 MB) + a small HTTP server serving the studio UI.

Deep docs live in the repo: [`DIT_ARCHITECTURE.md`](DIT_ARCHITECTURE.md), [`VAE_ARCHITECTURE.md`](VAE_ARCHITECTURE.md), [`AUDIO_VAE_ARCHITECTURE.md`](AUDIO_VAE_ARCHITECTURE.md), [`TEXT_PROJECTION_ARCHITECTURE.md`](TEXT_PROJECTION_ARCHITECTURE.md), [`TOOLCHAIN.md`](TOOLCHAIN.md). The full engineering log — every fix with its evidence — is [`STATUS.md`](STATUS.md).

## Requirements

- **Windows 10/11 x64**
- **NVIDIA GPU, 12 GB+ VRAM** (16 GB+ recommended for `res=2` and long durations; 12 GB verified for everything up to 5 s clips and `res=2`@5 s)
- **CUDA 12 runtime** — either installed system-wide, or drop the DLLs from the `cuda-dlls` release asset next to the exe (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`)
- **ffmpeg** on `PATH` (any recent build; also tried: a bundled imageio-ffmpeg path) — used for image/video conditioning and the final mux
- **~30 GB disk** for models (below)
- MSVC 2022 runtime DLLs are included in the release zip

## Models

Seven files, none included (they're large and license-gated). Get them from the LTX-Video 2.3 ecosystem — Lightricks' HuggingFace releases (DiT, VAEs, spatial upscaler, distilled LoRA, text projection), the Gemma 3 12B text encoder, and a community GGUF quantization of the 22B DiT. If you already run ComfyUI-LTXVideo, you have most of these.

| Key | File | Role |
|---|---|---|
| `gguf` | `ltx-2-3-22b-dev-Q4_K_M.gguf` | the 22B DiT (Q4_K_M GGUF) |
| `gemma3` | `gemma_3_12B_it_fp4_mixed.safetensors` | text encoder |
| `textproj` | `ltx-2.3_text_projection_bf16.safetensors` | text projection |
| `lora` | `ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors` | distilled LoRA |
| `ups` | `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | spatial upscaler (refine / res=2) |
| `vaev` | `LTX23_video_vae_bf16.safetensors` | video VAE |
| `vaee` | `LTX23_audio_vae_bf16.safetensors` | audio VAE |

**LTX-2.5 files** (the variant dropdown points at these keys; from the unsloth/LTX-2.5-GGUF community repo + Gemma 4):

| Key | File | Role |
|---|---|---|
| `gguf25` | `ltx-2.5-22b-distilled-Q6_K.gguf` | the 22B DiT, distilled (self-contained — no LoRA). **Q6_K recommended** — fine detail stays clean (detailed-scene grain 3418→137); `UD-Q4_K_XL` also runs but grains up on bright/fine-detail content (see `docs/LTX25_PLAN.md` §7.8) |
| `gemma4` | `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | text encoder AND text projection (bundled) |
| `ups25` | `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | spatial upscaler (refine / res=2) |
| `vaev25` | `ltx-2.5-video-vae-conv-bf16.safetensors` | video VAE |
| `vaee25` | `ltx-2.5-audio-vae-bf16.safetensors` | audio VAE |

**Setting paths:** the web UI's settings section has a row per model (persisted), or edit `gui_config.ini` next to the exe:

```ini
[settings]
gguf=D:\models\diffusion_models\ltx-2-3-22b-dev-Q4_K_M.gguf
gemma3=D:\models\text_encoders\gemma_3_12B_it_fp4_mixed.safetensors
; ...one line per key
```

## Quick start (alpha build)

1. Download **both** release assets: `ltx-strata-...-win64.zip` (app) and `...-cuda-dlls-win64.zip` (CUDA runtime DLLs — skip if you have CUDA 12 installed system-wide).
2. Extract the app zip anywhere; copy the CUDA DLLs from the second zip next to `ltx-strata.exe` (if needed).
3. Make sure `ffmpeg` is on your `PATH`.
4. Set your model paths (web UI settings, or `gui_config.ini`).
5. Run `ltx-strata.exe` → open **http://127.0.0.1:8791**.
6. First render loads the text encoder (~2.4 min on this hardware) — subsequent runs in the same session are faster.

## Building from source

You need: **MSVC 2022** (BuildTools suffice), **CMake**, a **CUDA 12.x toolkit**, and **vcpkg** with `abseil` + `protobuf`.

```bat
cmake -S . -B build -G NMake Makefiles -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake ^
  -DCUDAToolkit_ROOT=C:\cuda129
cmake --build build
copy C:\vcpkg\installed\x64-windows\bin\abseil_dll.dll build\
copy C:\vcpkg\installed\x64-windows\bin\libprotobuf.dll build\
```

(`build.bat` in the repo is the dev machine's exact wrapper — same steps, hardcoded paths.) Then copy your CUDA 12 runtime DLLs next to the exe and the `web\` folder alongside it (the server looks for `web\index.html` next to the exe, then one level up; an embedded fallback console exists but the studio UI needs the file).

Sanity checks that need no models: `ltx-strata.exe --sig-test` (sigma-resample + tile-layout math, CPU-only) and `--selftest-arena`. `--help` lists everything else (`--generate`, `--split-audio`, `--mv-concat`, `--pipe-test`, `--decode-test`, `--ktest`, `--inspect`).

## Usage

**Web UI** (the main path): prompt/negative-free generation (the distilled model is CFG-free), duration + seed inputs, image rows with First/Middle/Last + strength, audio row, video source row, full-music-video checkboxes (mode 1 chained / mode 2 per-image / swarm), the **Model-variant dropdown (2.3 / 2.5)**, the Pro-knobs section, a Swarm panel (host / open / enroll-as-worker / use-workers, all runtime toggles), run history with per-run second-video downloads, and live output streaming. Swarm jobs carry the submitting machine's variant — workers render with their own model paths but honor the job's variant.

**HTTP API** (what the UI uses — scriptable):

| Endpoint | Purpose |
|---|---|
| `POST /api/generate` | start a run (JSON body: `prompt`, `duration`, `seed`, `full`, `fullmode`, `fullswarm`, knobs, media paths) |
| `GET /api/status` | running / exit / full output log / run dir |
| `POST /api/stop` | graceful abort (queued swarm jobs cancelled; a rendering one finishes on its own — the API says exactly that) |
| `POST /api/config` / `GET` | read/write settings (model paths, swarm flags, knobs) |
| `GET /api/runs`, `GET /api/has-orig?run=` | history + second-video availability |
| `GET /api/swarm/status` | members, queue, job states |

**CLI:** `ltx-strata.exe --generate <prompt> <out_dir> [duration] [seed] [images...] [audio] [video] [knobs...]` — `--help` has the full grammar.

## Project status

**Alpha.** Every path below was verified on real hardware (RTX 3060 12 GB, Dec 2026 campaign; details + evidence in [STATUS.md](STATUS.md)):

- ✅ T2V, I2V (multi-image pins), V2V, A2V (+ original-audio second video; audio roundtrip verified numerically)
- ✅ Full music video mode 1 (chained — seams visually continuous) and mode 2 (per-image pins, 3/3 chunks verified)
- ✅ Swarm: single-clip jobs, music-video slice jobs, real-worker e2e, runtime enrollment toggle, honest failure/cancel semantics
- ✅ Knobs end-to-end (local echo + swarm wire spec), duration floors with plain refusals, abort path, `res=2` (after fixing a real tile-blend bug it exposed)
- ✅ Bit-reproducibility at `res=1` (same inputs → byte-identical `video.mp4` across builds)
- ✅ **LTX-2.5** (variant dropdown, Dec 2026 campaign): T2V, `res=2` (seam-free), A2V (+orig-audio carry), I2V (pin fidelity), FULL mode 1 (clean chain boundary) all verified on the 12 GB 3060; swarm jobs carrying the per-job variant render **byte-identical** to the local run; 2.3 stays byte-exact through every 2.5 change

**Known limits (documented, not bugs):** `res=2` runs are not bit-reproducible across renders on a VRAM-pressured card (cuDNN algorithm variance; scene content identical); `res=2` beyond ~5 s on 12 GB will hit the real wall (use `qblock=1`); segment-mode music-video splits whose *last* chunk lands under 2 s fail per-segment with a plain refusal; off-prompt subjects on very short clips are the distilled model's behavior, not engine drift.

## What's next

- **LTX-2.5 follow-ups** — shipped + verified (full port record: [docs/LTX25_PLAN.md](docs/LTX25_PLAN.md)); next: duration-head / auto-duration research, FULL mode 2 on 2.5, owner A/B on 16 GB cards
- Two-machine swarm verification on a 16 GB card (single-box swarm is proven; LAN across machines is built but unexercised end-to-end)
- Long-duration (45 s+) A2V and `res=2` tuning with `qblock` on smaller cards
- RAM-primed model caching for fast mode switching
- A third full-music-video mode (slot reserved; spec pending)
- Packaging polish (installer, portable profile) and Linux exploration

## License & credits

Source license: **not chosen yet** (the repo ships without a LICENSE file for now — see the project owner). Model weights are **not** included and remain license-gated: LTX-2.3 weights under the LTX-2 Community License, LTX-2.5 weights under the LTX-2.x Community License (the LTX-2 reference code is Apache-2.0), Gemma weights under their respective terms.

Built on: **LTX-Video 2.3 / 2.5** (Lightricks), **Gemma 3 & Gemma 4** (Google), community GGUF quantizations (unsloth), ffmpeg/x264.
