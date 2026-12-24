# LTX-2.3 Audio VAE + Vocoder — Engine Architecture (Step 6, research complete)

Production reference: `comfy/ldm/lightricks/vae/audio_vae.py` (AudioVAE),
`causal_audio_autoencoder.py` (CausalAudioAutoencoder: 2D causal UNet),
`vocoders/vocoder.py` (BigVGAN v2 Vocoder + VocoderWithBWE + MelSTFT).
Ground truth: `build/audioref/` (audio_ref.py + audio_ref_stages.py — seeded latent
[1,8,126,16] bf16, state_dict load 0 missing / 0 unexpected).

## Geometry (verified vs production)
latent [1,8,126,16] (121f@24fps: 126 = round(121/24 × 25 latents/s), freq 16 = 64/4)
→ mel_spec [1,2,501,64] (time 501 = 4×126−3)
→ wav16 [1,2,80160] @16kHz (501×160)
→ wav48 [1,2,240480] @48kHz (80160×3, BWE). Final = clamp(residual+skip,−1,1)[:240480].

## Pipeline (AudioVAE.decode)
1. **denormalize** (AudioLatentNormalizer + AudioPatchifier): rearrange `b c t f -> b t (c f)`
   → [1,126,128] (128 = 8ch×16freq, index c·16+f) → `x*std[128]+mean[128]` (two bf16
   roundings) → rearrange back `b t (c f) -> b c t f`. (per_channel_statistics (128,) bf16.)
2. **CausalAudioAutoencoder.Decoder** (2D causal UNet, HEIGHT causality = time):
   - CausalConv2d k3: F.pad (W:1,1 | H:2,0) → time-front ZERO pad 2, freq ZERO pad 1.
     (NOTE: zero pad, not replicate — differs from video VAE.)
   - PixelNorm dim=1 (channels) **eps=1e-6** (video used 1e-8).
   - conv_in 8→512 | mid: block_1 res, attn=Identity, block_2 res (@512)
   - L2 (up[2]): 3 res @512 → Upsample: nearest×2 (T,F) + conv 512→512 + DROP first time
     frame → (251,32)
   - L1 (up[1]): 3 res (512→256 nin_shortcut k1, 256→256, 256→256) → Upsample conv 256→256
     + drop → (501,64)
   - L0 (up[0]): 3 res (256→128 nin_shortcut, 128→128, 128→128), no upsample
   - norm_out PixelNorm → SiLU → conv_out 128→2 → _adjust_output_shape (exact here) → mel [1,2,501,64]
   - ResnetBlock: x + conv2(silu(pn(conv1(silu(pn(x)))))) (+ nin_shortcut k1 conv when in≠out).
   - up[level] indexing: up=[L0,L1,L2] (insert(0)); forward runs levels 2,1,0.
3. **Base Vocoder** (BigVGAN v2, config: resblock AMP1, activation snakebeta, stereo,
   upsample_initial_channel 1536, rates [5,2,2,2,2,2] factor 160, kernels [11,4,4,4,4,4],
   resblock kernels [3,7,11] dilations [[1,3,5]]×3, use_tanh false, use_bias_at_final false):
   - input mel [1,2,501,64] → transpose(2,3) → [1,2,64,501] → cat ch → [1,128,501]
   - conv_pre 128→1536 k7 pad3 (symmetric, get_padding=(k·d−d)/2)
   - 6 up stages: ConvTranspose1d (1536→768 k11 s5; then 768→384→…→24, k4 s2) + 3 AMPBlock1
     averaged (xs/3)
   - AMPBlock1: ×3 pairs {convs1 dilated(1,3,5) k3, convs2 k3 d1} with Activation1d(SnakeBeta)
     between each: x += c2(a2(c1(a1(x))))
   - Activation1d = UpSample1d(kaiser ratio2 k12, replicate pad) → SnakeBeta → DownSample1d
     (LowPassFilter kaiser k12 stride2, replicate pad)
   - SnakeBeta: x + sin²(x·a)/b, a=exp(alpha), b=exp(beta), per-channel (alpha_logscale)
   - act_post Activation1d(SnakeBeta) → conv_post 24→2 k7 pad3 NO bias → clamp(−1,1)
     (apply_final_activation defaults True, use_tanh False → clamp)
   - → wav16 [1,2,80160] @16k
4. **BWE** (VocoderWithBWE, 16k→48k):
   - pad wav16 to multiple of hop 80 (80160 exact)
   - MelSTFT (n_fft 512, hop 80, win 512, 64 mels): causal STFT = conv1d with LOADED
     forward_basis (514×1×512, bf16 from ckpt) → real/imag → magnitude sqrt(re²+im²)
     → mel_basis (64×257) @ magnitude → log(clamp(·,1e-5)) → [1·2,64,1002] → [1,2,64,1002]
   - bwe_generator Vocoder (512 init, rates [6,5,2,2,2] factor 240, kernels [12,11,4,4,4],
     AMP1 snakebeta, NO final activation, NO bias): [1,2,64,1002]→cat→[1,128,1002]→…→[1,2,240480]
   - resampler UpSample1d(ratio 3, hann window k43, replicate pad): wav16 → [1,2,240480]
   - output = clamp(residual + skip, −1, 1)[..., :240480] @48kHz

## Tensor budget (verified exact)
- audio_vae.* = 102: decoder 56 (conv_in 2, conv_out 2, mid 8, up 44) + encoder 44 + stats 2.
- vocoder.* = 1227: base Vocoder ~667 + bwe_generator ~557 + mel_stft 3 (forward_basis,
  inverse_basis, mel_basis). AMPBlock1 = 12 conv tensors + 6 acts×(snakebeta alpha+beta +
  upsample filter (1,1,12) + lowpass filter (1,1,12)) = 36. (1,1,12)×400 in histogram =
  the kaiser LowPass/UpSample filter buffers (persistent).

## Engine kernels needed (not yet built)
- im2col2d_causal_pl (time-front zero-pad 2, freq zero-pad 1) + GEMM_bt (reuse).
- nearest_upsample2d_pl (duplicate T,F).
- pixel_norm with eps param (audio 1e-6 vs video 1e-8) — parameterize existing.
- conv1d (k3/k7/k11/k12, dilated, symmetric pad) + conv_transpose1d (k11 s5, k4 s2, k12 s6,
  k11 s5, k43 s3 hann) — NEW (transposed conv).
- SnakeBeta (sin/exp), clamp, leaky (unused — AMP1 path), grouped conv1d (LowPass/UpSample).
- STFT: conv1d with loaded basis + magnitude + mel matmul + log.
- replicate pad (UpSample1d/DownSample1d/LowPassFilter boundary).
- denormalize: host-side (latent tiny) rearrange + per-channel stats.

## Gate plan (incremental, like video VAE)
`--audiovae-test` latent→mel; `--audiovoc-test` mel→wav16; `--audiobwe-test` wav16→wav48;
full `--audio-test` latent→wav48. Tolerance relL2 ≤ 5e-2, nonfinite 0 (bf16 chain).
Production intermediates already dumped: build/audioref/{mel,wav16,wav48,waveform}.u16.

## STATUS — audio VAE decoder (2D causal UNet): IMPLEMENTED, GATE PASSED 2026-12-24
`--audiovae-test` latent [1,8,126,16] → mel [1,2,501,64]:
  **relL2=2.9609e-03  maxabs=0.0625  bitexact=68.76%  nonfinite=0 → PASS** (gate 5e-2).
No regression: video VAE 6.7371e-03 PASS, act5d vx 2.4953e-03 / ax 2.8991e-03 PASS.
Files: include/audio_vae.hpp, src/audio_vae.cpp, kernels (im2col2d_causal_pl,
nearest_upsample2d_pl, denorm_patch_pl, pixel_norm eps param — video 1e-8 / audio 1e-6).
Lessons: (1) mel freq = 4F (two x2-up), time = 4T-3 (two x2-up + drop-first each).
(2) denormalize MUST be a device kernel (latent arrives as a device pointer; a host
dereference segfaults). (3) nin_shortcut k1 reuses the freed pn/silu scratch (B) — the
shortcut output buffer must not alias Cbuf. (4) Weight keys: "<base>.conv.weight" for
conv_in/res/nin, "<base>.conv.conv.weight" for upsample (Upsample.conv is a CausalConv2d).
REMAINING Step 6 audio: base BigVGAN vocoder (mel→wav16) + BWE (wav16→wav48). NOT yet built.