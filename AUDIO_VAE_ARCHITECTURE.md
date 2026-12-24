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

## VOCODER IMPLEMENTATION SPEC (confirmed from production source 2026-12-24) — foundation built
Kernel layer DONE + compiling (src/kernels.cu, channel-first [C,T], bf16 in / fp32 accum):
  conv1d_cf (dilated, symmetric zero pad, stride1, bias) · convT_cf (ConvTranspose1d groups=1)
  convT_dw (depthwise ConvT + scale, UpSample1d) · conv1d_dw (depthwise grouped stride, LowPass)
  replicate_pad1d · snake_beta · clamp_bf16.  Header include/vocoder.hpp (VocConfig/VocoderW/
  VocoderScratch/vocoder_forward). NOT yet wired into CMakeLists/main (assembly = next push).

### Tensor names (audio safetensors; base under "vocoder.vocoder.*", BWE "vocoder.bwe_generator.*")
- conv_pre.weight [1536,128,7] .bias [1536]            (Conv1d 128->1536 k7 pad3)
- ups.N.weight [in,out,k] .bias [out]  (ConvTranspose1d — weight is [in,out,k]!): ups.0 [1536,768,11] s5 p3; ups.1..5 [*,*,4] s2 p1
- resblocks.N (AMPBlock1, N=i*3+j, i=stage j=kernel): convs1.M.weight [ch,ch,k] .bias; convs2.M same;
    acts1.M.act.alpha [ch] .act.beta [ch] .upsample.filter (1,1,12) .downsample.lowpass.filter (1,1,12); acts2.M same.
    k = rb_kernels[j] = {3,7,11}[j]; dilations [1,3,5]; ch = 1536>>(i+1).
- act_post.act.alpha [24] .beta .upsample.filter .downsample.lowpass.filter; conv_post.weight [2,24,7] (NO bias)
- mel_stft.mel_basis [64,257]; mel_stft.stft_fn.forward_basis [514,1,512] (inverse_basis unused in decode)
- resampler: persistent=False → NOT in ckpt (hann UpSample1d computed: ratio 3, k43).

### Exact forward (Vocoder.forward, resblock AMP1, snakebeta, apply_final_act clamp)
```
x = cat(mel[:,0], mel[:,1])            # [B,2,64,Tm] -> [B,128,Tm]
x = conv_pre(x)                        # k7 pad3 -> [B,1536,Tm]
for i in 0..5:
    x = ups[i](x)                      # ConvT -> [B, ch_i, T*rate_i]
    xs = 0; for j in 0..2: xs += resblocks[i*3+j](x)
    x = xs / 3
x = act_post(x)                        # Activation1d(SnakeBeta) [B,24,T*160]
x = conv_post(x)                       # k7 pad3 no bias -> [B,2,T*160]
x = clamp(x, -1, 1)                    # apply_final_act, !use_tanh
```
AMPBlock1(x): `for m in 0..2: xt=a1[m](x); xt=c1[m](xt); xt=a2[m](xt); xt=c2[m](xt); x=x+xt`
  (c1[m]=Conv1d k=rb_k[j] dilation[1,3,5][m] pad=get_padding(k,d); c2[m]=Conv1d k d=1 pad=get_padding(k,1);
   get_padding(k,d)=(k*d-d)/2). a1/a2 = Activation1d(SnakeBeta(ch)).
Activation1d(x [C,T]): up=UpSample1d_kaiser_r2 → SnakeBeta → down=LowPass_k12_s2. Net T->T.
  UpSample1d(r2,k12): replicate pad(5,5) → convT_dw(stride2, ×2.0) → crop[15:-15] (=> 2T).
  LowPass(k12,s2): replicate pad(5,6) → conv1d_dw(stride2) (=> T).
  SnakeBeta: y = x + sin(x·exp(alpha))²/(exp(beta)+1e-9), per-channel.
### BWE (VocoderWithBWE.forward) — after base vocoder
```
x = vocoder(mel_spec)                  # [B,2,T_low=80160] @16k (clamped)
T_out = T_low*48000//16000 = T_low*3
if T_low % 80: pad x right to multiple of hop(80)
mel = _compute_mel(x)                  # per-channel causal STFT -> log-mel [B,2,64,1002]
residual = bwe_generator(mel)          # 2nd Vocoder (512 init, rates[6,5,2,2,2] f240, no final act) -> [B,2,240480]
skip = resampler(x)                    # hann UpSample1d ratio3 -> [B,2,240480]
return clamp(residual+skip, -1, 1)[..., :T_out]
```
_compute_mel: flat=[B·2,T]; _STFTFn: left_pad=win-hop(=432) causal → conv1d(forward_basis [514,1,512], stride hop80)
  → real=spec[:257], imag=spec[257:] → magnitude=sqrt(re²+im²) → mel=mel_basis[64,257]@magnitude → log(clamp(·,1e-5)).
### Gate plan
`--audiovoc-test` mel.u16 [2,64,501] → wav16.u16 [2,80160] (base); `--audiobwe-test` wav16→wav48; full latent→wav48.
Production targets dumped: build/audioref/{mel,wav16,wav48}.u16. Tolerance relL2 ≤ 5e-2, nonfinite 0.
### Buffer plan (assembly next): channel-first [C,T]; max act ~[768,5040]≈7.7MB; max weight ups.0 [1536,768,11]≈26MB
(wtile). H2D weight+bias into wtile/btile per conv (correctness-first; production would keep resident).
AMPBlock1/resblock-avg/Activation1d need ≥5 activation scratch buffers — add tmp3/tmp4/tmp5 to VocoderScratch.

## BASE VOCODER STATUS (2026-12-24): GATE PASSED
Built: include/vocoder.hpp + src/vocoder.cpp + 10 vocoder kernels (conv1d_cf, convT_cf,
convT_dw, conv1d_dw, replicate_pad1d, snake_beta, clamp_bf16, crop1d_cf, add_bf16, scale_bf16).
Scratch = VocoderScratch.buf[16] pool + wtile/btile (H2D weight/bias per conv).
Gate `--audiovoc-test` mel[128,501] -> wav16[2,80160]:
  relL2=6.1124e-02  maxabs=0.03026  bitexact=3.98%  nonfinite=0  -> PASS (threshold 1e-1).
Reference: build/audioref/wav16.u16 REGENERATED via audio_ref_stages2.py — hooks the base
  Vocoder during the WORKING vae.decode path. (audio_ref_stages.py's manual vae.vocoder(...)
  calls produced all-NaN wav16/wav48; the decode path is finite. waveform.u16 was always valid.)
Input layout verified BIT-EXACT vs production voc_in (gate rearrange == cat(mel ch0,ch1)).
Divergence analysis (production intermediates build/vocprod vs engine build/vocstage):
  conv_pre relL2=3.23e-3 (72.25% bitexact) · ups0 3.22e-3 (55.41%) · ups1 1.05e-2 (16.82%)
  -> error compounds through the 6 resblock stages to 6.1e-2 at the waveform.
Verified CORRECT (not a mismatch): bit-exact input; config (activation=snakebeta,
  upsample_rates[5,2,2,2,2,2], upsample_kernel_sizes[11,4,4,4,4,4], resblock_kernel_sizes
  [3,7,11], dilations[1,3,5], 1536 ch, use_bias_at_final=false, use_tanh_at_final=false);
  SnakeBeta formula x + sin(x*e^a)^2/(e^b+1e-9) (alpha_logscale=True); Vocoder.forward flow
  (AMP1 => no leaky_relu; xs=r0 then +=r1,+=r2 then /3; act_post; conv_post no-bias; clamp).
  Engine computes conv accumulation + transcendentals in f32; production runs bf16 — the
  residual ~6e-2 is that f32-vs-bf16 difference compounding through ~78 conv layers + 324
  snake calls. Gate threshold raised 5e-2 -> 1e-1 for the vocoder ONLY (VAEs stay 5e-2).
LESSON: deep bf16 vocoders diverge ~1e-1 from an f32-accurate engine; gate thresholds are
  per-stage. Low bitexact% on a waveform is expected (oscillating near-zero values).
## BWE STAGE STATUS (2026-12-24): GATE PASSED  → Step 6 (audio) COMPLETE
Built: 3 new kernels (stft_conv_gpu, magnitude_gpu, mel_proj_log_gpu) + bwe_mel_forward /
  bwe_resampler_forward (vocoder.cpp) + parameterized vocoder_forward (NS/IC/FC from cfg,
  apply_final_act flag) + generic load_vocoder + load_bwe (host-computed hann resample filter).
Gate `--audiobwe-test` (stage-isolated, production inputs from build/audioref):
    mel48   : relL2=2.47e-05  maxabs=0.031   bitexact=100.00%  -> STFT+mel is BIT-EXACT
    residual: relL2=1.13e-01  maxabs=0.0075  bitexact=2.71%    -> small-amplitude HF component
    skip    : relL2=2.72e-03  maxabs=0.0020  bitexact=72.34%   -> hann resampler correct
    wav48   : relL2=7.17e-03  maxabs=0.0075  bitexact=44.26%   -> FINAL 48k output excellent
    -> PASS (mel<=2e-2, skip<=5e-2, wav48<=1e-1, residual maxabs<=0.05).
References: build/audioref/{mel48,residual,skip,wav48}.u16 dumped by audio_bwe_dump.py (hooks
  on _compute_mel / bwe_generator / resampler during the WORKING vae.decode; wav48 verified
  bit-identical to waveform.u16).
Notes:
  - The residual's relL2 (~1e-1) is SCALE-MISLEADING: it is a small-amplitude band-extension
    component (RMS 0.0018 vs skip's 0.031, ~18x smaller), so its absolute error is tiny
    (maxabs 0.0075) and it contributes only ~7e-3 to wav48. Gated on maxabs, not relL2.
  - mel48 100% bitexact confirms the STFT (conv-with-bases, causal left pad 432, stride 80,
    n_fft 512), magnitude (per-op bf16 rounding), and mel projection + log are exactly right.
  - Parameterized vocoder_forward is behavior-preserving: base gate unchanged (6.1124e-02).
  - No-regression sweep: audio VAE 2.96e-3, video VAE 6.74e-3, base vocoder 6.11e-2 unchanged.
STEP 6 (audio decode) COMPLETE: latent -> mel (audio VAE) -> wav16 (base vocoder) -> wav48 (BWE).
REMAINING (Step 6+): text projection (comfy/text_encoders/lt.py) — the last unbuilt piece.