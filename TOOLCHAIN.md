# ltx-strata toolchain (validated 2026-12-23)

## What works on this machine
- **CUDA toolkit 12.9.86** — conda env at `C:\cuda129` (layout `Library\{bin,include,lib}`
  == CMake `CUDAToolkit_ROOT` layout). Built 2026-12-17 via micromamba
  (`C:\tmp\mamba\Library\bin\micromamba.exe`); 2026-12-23 added `libcublas-dev=12.9`
  (cublas.lib/cublasLt.lib import libs; DLLs+headers were already present).
- **MSVC 14.44** — VS 2022 BuildTools:
  `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` (vcvarsall x64).
- **CMake 3.31** — VS-bundled:
  `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe`
- **Generator: `NMake Makefiles`** (NOT Visual Studio — see installer bug below).
- **Build + smoke run**: `build.bat` (project root) — vcvars -> configure -> build -> run.
  Runtime DLLs (cudart64_12, cublas64_12, cublasLt64_12, msvcp140, vcruntime140[_1])
  are copied next to `build\ltx-strata.exe`.

## Known machine quirks
- **NVIDIA CUDA installers (12.9.x) fail with exit 0xE0E00019** — their driver-detection
  code aborts on the installed driver **610.88 (R610, 2026)** which postdates the
  installers (mid-2025, bundle R576.57). Both network and offline installers, both
  with subpackage selection and default. Logs: `%TEMP%\NvidiaLogging\Log.*.log`,
  failure right after `DiscoverDisplayDriverPackage`. Do NOT retry the installers;
  use/extend the conda toolkit instead (`micromamba install -p C:\cuda129 -c conda-forge <pkg>`).
- git-bash re-escapes quotes passed to `cmd /c` — put multi-quote command lines in
  .bat files (like `build.bat`) instead of inline `cmd /c '...'`.
- CMakeLists genex bug fixed 2026-12-23: each MSVC/CUDA flag must be its own quoted
  genex (`"$<$<COMPILE_LANGUAGE:CXX>:/O2>"`); unquoted multi-flag replacements leak
  literal fragments into the nvcc command line.

## Step 3 status — COMPLETE (2026-12-23), all gates green
- `src/arena.cu` — HostPinnedArena + VramArena per locked contract (self-test 15/15 PASS on RTX 3060: 12GB tier pool 10752MB alloc+memset, partitions tile exactly, slot swap OK).
- `include/safetensors.hpp` + `src/safetensors.cpp` — zero-copy mmap loader; all 6 model files parse with exact expected tensor counts (gemma 2040, projection 4, video VAE 170, audio VAE 1329, upscaler 72, LoRA 4979).
- `include/gguf.hpp` + `src/gguf.cpp` — GGUF v3 loader (v3/align32/data_offset 400704/4444 tensors/histogram exact vs GGUFReader; 4444/4444 names identical) + CPU Q4_K dequant **bit-exact vs ComfyUI-GGUF/dequant.py** (max_abs_diff 0.0 on 65536-elem tensor). Q5_K/Q6_K dequant land with Step 4 kernels.
- CLI: `--selftest-arena`, `--inspect`, `--dump-names`, `--dequant`, `--dump-tensor`.
- NOTE: arena.hpp ErrorCode has no device-error member — VramArena::init maps cudaSetDevice/GetDeviceProperties failures to ERR_INVALID_TIER (documented in arena.cu).
- NOTE: tests/ref_model_dit_gguf_tensor_names.json regenerated 2026-12-23 (original had one license-text fragment from the Step 1 extraction).

## Step 4 status — COMPLETE (2026-12-23), KTEST all green
- `include/kernels.hpp` + `src/kernels.cu` — GPU dequant (Q4_K/Q5_K/Q6_K, f32+bf16-RNE outputs), LayerNorm, adaLN modulation, cuBLASLt GEMM wrapper (bf16×bf16→f32, row-major via col-major trick).
- Gates (`--ktest`): Q4_K/Q5_K/Q6_K GPU dequant **bit-exact vs CPU ref** (tensors up to 4.2M elems) AND **bit-exact vs ComfyUI-GGUF/dequant.py** (all 3 types) — derivation chain closed; LayerNorm max err 3.6e-07; adaLN bit-exact; GEMM rel Frobenius err 1.75e-07.
- Bit-exactness discipline: kernels use __fmul_rn/__fsub_rn/__fadd_rn (no FMA contraction under --use_fast_math); CPU refs keep the same op order.
- cuBLASLt workspace: 32MB cudaMalloc in lt_init_workspace() for tests — Step 5 moves it into arena slot_io.
- CPU dequant refs for Q5_K/Q6_K added to gguf.cpp (dequantize_to_f32 now covers all quant types in the file).

## Step 5b status — IN PROGRESS (2026-12-24): architecture mapped, stateless-op kernels gated
- **DIT_ARCHITECTURE.md** (project root) — full port spec: source of truth = `comfy/ldm/lightricks/` (av_model.py,
  model.py, embeddings_connector.py, symmetric_patchifier.py) + comfy_kitchen eager refs. Config, tensor inventory
  (4444 names → roles), per-block forward (exact slices/order), attention (full-dim q/k RMSNorm eps 1e-5, per-head
  gate 2*sigmoid, AV-CA 32×64 geometry), GEGLU FF (value=first half, gate=second, erf-exact), **GGUF 2D weights
  stored TRANSPOSED (in,out)** — engine must transpose on use, CompressedTimestep per-frame adaLN, pipeline outline.
- Kernels landed + GATE PASSED (`--kops-test`, refs via torch/comfy_kitchen on GPU):
  rms_norm **bit-exact** (0/2M), rms_norm_weighted 5/2M 1-ulp boundary flips (reduction order, tolerated),
  rms_adaln == **production dispatch chain** (37/2M flips ≤0.002%), gelu_erf **bit-exact** (0/1M), gate **bit-exact** (0/1M).
- **Key discovery:** comfy_kitchen CUDA fused kernels (dispatch) ≠ eager refs (rms_adaln differs on 43% of elems,
  ≤2 ulp; dispatch = all-f32-through single-rounding). Kernels target dispatch. **Rope gate must also compare
  against dispatch** (apply_rope1/apply_rope_split_half), not just eager. Probe technique: rms_chain_probe.py.
- Remaining 5b: ~~rope kernel~~ **DONE — rope split-half GATE PASSED bit-exact vs dispatch (video 0/303k,
  audio 0/414k; dispatch chain = both products bf16-rounded, f32 sum, one final rounding — rope_chain_probe2 candB)**.
  Freqs construction fully documented (DIT_ARCHITECTURE.md §4): indices_grid channel-first [B,n_pos,S,(2)] middle grid,
  cos/sin bf16-cast, identity pad pairs prepended (video 2, audio 0), interleaved = dead code (rope_type="split").
  Next: ~~attention core~~ **DONE — ATTN GATE PASSED (2026-12-24): per-head GEMM(QK^T transposed-B)+softmax+PV vs
  torch flash production backend: relL2(mine,flash) 3.2e-3 ≈ flash-vs-exact 2.5e-3 → equivalent; 4 cases
  (video/audio self + a2v/v2a cross) all OK.** All block-forward kernels now gated.
  Next: full-block forward assembly → 5c slot-streaming scheduler → 5d activation validation.

## Step 5b assembly status — COMPLETE (2026-12-25): synthetic gate PASS
- src/dit_block.cpp (~380 L): dit_block_forward (locked contract: 6 attn + 2 FF + AV-CA, per-op rounding
  map; video fused-rms_adaln paths vs audio plain-rms paths) + resolve_block_weights (86 tensors/block).
- New kernels: gelu_tanh (LTX FF = Linear+gelu_tanh+Linear, model.py:316 — NOT GEGLU), gemm_bf16_bias_bf16out
  (cuBLASLt BIAS epilogue, torch addmm one-rounding), ctx_modulate (3 single roundings), gated_residual_add
  (addcmul_), residual_add (add_), attn_gate_mul, elem_mul (q_gate), F32/BF16 plain-dequant casts.
- Gate: --ditblock-test — resolver 86/86 block-0 tensors from the real GGUF; synthetic forward (Tv=128,
  Ta=64, random bf16) 0/655,360 non-finite, range [-1.41, 1.33]. Commit 77db3e3.
- Next: ~~5c scheduler~~ DONE (below) → 5d activation validation vs comfy dumps.

## Step 5c scheduler — COMPLETE (2026-12-25): GATE PASSED 34/34
- include/scheduler.hpp + src/dit_scheduler.cu: 8 AdaLayerNormSingle embedders (resolve_single +
  adaln_single_run: sinusoidal→lin1→silu→lin2→emb KEPT RAW; out=linear(silu(emb)) via h1),
  ada_expand (table[d*tbl_rows+C] + emb[(t/ppf)*feat+E*dim+d], one bf16 add), PE build
  (freq_indices numpy-f64 path; pe_freqs_{video,audio,cross_video}_host; pe_build_* → [[c,-s],[s,c]]).
- New kernels: sinusoidal_bf16 (host-computed -ln(10000) f64→f32; device cosf/sinf/expf), silu_bf16,
  ada_expand_bf16, pe_build_bf16 (identity pad pairs prepended).
- Gate (--sched-test, real GGUF weights, 4 timesteps {300,500,700,1000}):
  idx682/idx1024 + freqs_video/audio/cross BIT-EXACT vs comfy generate_freq_grid_np chain;
  ada rows 10/10 bit-exact (0/32768); emb/out relL2 1.4–5e-3, bitexact 32–65%;
  PE ≤1 bf16 ulp on 4.4–4.7% (libdevice cosf/sinf CUDA 12.9 vs torch cu130; full-chain==isolated
  ndiff → formula exact). Gate-found fixes: emb silu'd in-place (dump wrong, out right);
  /=fps vs torch *(1/fps) reciprocal (1-ulp on 6% of video/cross freqs); ada test fed emb
  instead of output-1 (feat stride 36864 vs 4096).
- Scripts: scratch/sched_ref.py (Layer A formulas + Layer B kernel isolation), sched_crosscheck.py,
  pe_probe.py. Engine dumps: build/sched/, refs: build/sched_ref/.
- Next: 5d activation validation (patched comfy run dumps block-0 vx/ax/vctx/actx/ada/pe →
  dit_block_forward real-weights comparison) → Step 6 VAEs.

## Step 5a status — COMPLETE (2026-12-24): NVFP4 text-encoder format reversed, bit-exact
- `include/nvfp4.hpp` + `src/nvfp4.cpp` — NVFP4 dequantizer for comfy_kitchen TensorCoreNVFP4Layout (gemma_3_12B_it_fp4_mixed.safetensors).
- Format: weight U8 [out, in/2] E2M1 hi_first (even elems = HIGH nibble); weight_scale F8_E4M3 [out, in/16] in cuBLAS to_blocked layout; weight_scale_2 F32 global; comfy_quant U8[19] = `{"format": "nvfp4"}`.
- Math (mirrors comfy_kitchen/backends/eager/quantization.py::dequantize_nvfp4): E2M1 LUT {0,±0.5,±1,±1.5,±2,±3,±4,±6} (idx8 = -0.0); total = bf16(bf16(global)×bf16(block)); val = bf16(lut×total) — two RNE roundings.
- Blocked-layout index: ((r/128)·ncb + c/4)·512 + (r%32)·16 + ((r%128)/32)·4 + (c%4), ncb = ceil((in/16)/4). All file dims are exact multiples (128 rows / 4 block-cols) → no padding ambiguity.
- Gates: k_proj [2048,3840] + down_proj [3840,15360] + L47 gate_proj [15360,3840] — **bit-exact vs eager ref AND vs runtime QuantizedTensor.dequantize (compiled CUDA backend)** — three-way agreement.
- CLI: `--nvfp4-dequant <file.st> <prefix> <out> [--bf16]`.
- Remaining Step 5: 5b DiT forward mapping/kernels, 5c slot-streaming scheduler, 5d text-encoder forward + activation validation vs ComfyUI dumps.

## Reference data (Step 1 output, in tests/)
- `ref_ltx23_121f.mp4` — 768x512, 121f, 24fps, audio, seed 42 (ComfyUI LTX-2.3 workflow)
- `ref_ltx23_121f.prompt.json` / `.params.json` — exact API prompt + all params
- `ref_model_dit_gguf_tensor_names.json` — 4,443 DiT tensor names (48 transformer blocks)
- `ref_model_dit_gguf_config.json` — embedded architecture config (transformer/vae/scheduler/audio_vae/vocoder)

## Model files (all under J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\)
diffusion_models\ltx-2-3-22b-dev-Q4_K_M.gguf | text_encoders\gemma_3_12B_it_fp4_mixed.safetensors
+ ltx-2.3_text_projection_bf16.safetensors | vae\LTX23_video_vae_bf16.safetensors
+ LTX23_audio_vae_bf16.safetensors | latent_upscale_models\ltx-2.3-spatial-upscaler-x2-1.1.safetensors
+ loras\ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors
ffmpeg: J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe