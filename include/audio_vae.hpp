#pragma once
// ltx-strata :: audio_vae.hpp — Step 6: LTX-2.3 audio VAE decoder (CausalAudioAutoencoder).
// 2D causal UNet: latent [1,8,T,F] -> mel [1,2,4T-3,2F].
//   Activations position-last PL [T,F,C]. CausalConv2d k3 HEIGHT causality: time-front ZERO
//   pad 2, freq ZERO pad 1 (video VAE used temporal REPLICATE — different). PixelNorm eps=1e-6.
//   Upsample = nearest x2 (T,F) + conv k3 + DROP first time frame. ResnetBlock shortcut:
//   nin_shortcut k1 when in!=out (up.1/up.0 block.0), else identity. Denormalize (patch space,
//   per_channel_statistics (128,)) happens host-side inside decode. See AUDIO_VAE_ARCHITECTURE.md.
// Weights: audio_vae.decoder.* bf16 flat [Cout,Cin,3,3] (k = cin*9 + dt*3 + df), direct H2D.
#include "vae.hpp"        // VaeRef, ErrorCode, arena.hpp, safetensors.hpp
#include <cstddef>
#include <cstdint>

namespace ltx_strata {

struct AVaeConvW {                 // zero-copy bf16 conv weight + bias
    VaeRef w;                      // flat [Cout, Cin*9] (k1: [Cout, Cin])
    VaeRef b;                      // [Cout]
};

struct AudioVaeW {
    AVaeConvW conv_in;             // 8 -> 512
    AVaeConvW conv_out;            // 128 -> 2
    AVaeConvW mid_b1_c1, mid_b1_c2, mid_b2_c1, mid_b2_c2;   // 512<->512
    AVaeConvW l2_r[3][2];          // up.2 block.0/1/2 conv1/conv2 (512<->512, identity)
    AVaeConvW l2_up;               // up.2.upsample.conv 512->512
    AVaeConvW l1_r[3][2];          // up.1 block.0 (512->256) / 1 / 2 (256->256)
    AVaeConvW l1_r0_nin;           // up.1.block.0.nin_shortcut k1 512->256
    AVaeConvW l1_up;               // up.1.upsample.conv 256->256
    AVaeConvW l0_r[3][2];          // up.0 block.0 (256->128) / 1 / 2 (128->128)
    AVaeConvW l0_r0_nin;           // up.0.block.0.nin_shortcut k1 256->128
    VaeRef stats_std;              // per_channel_statistics.std-of-means [128]
    VaeRef stats_mean;             // per_channel_statistics.mean-of-means [128]

    // Resolve every audio_vae.decoder.* + per_channel_statistics key. Fails on any missing.
    ErrorCode load(const SafetensorsFile& st);
};

struct AudioVaeScratch {
    uint16_t* act = nullptr;       // current activation PL [T,F,C] bf16
    size_t act_numel = 0;
    uint16_t* act2 = nullptr;      // scratch B (pn/silu out)
    size_t act2_numel = 0;
    uint16_t* act3 = nullptr;      // shortcut/output Y (nin) / ping-pong
    size_t act3_numel = 0;
    uint16_t* col = nullptr;       // im2col [T*F, Cin*9] bf16
    size_t col_numel = 0;
    uint16_t* wtile = nullptr;     // conv weight flat (Cout, K) bf16
    size_t wtile_numel = 0;
    uint16_t* btile = nullptr;     // conv bias (Cout,) bf16
    size_t btile_numel = 0;

    ErrorCode bind(uint16_t* act, size_t an, uint16_t* act2, size_t a2n,
                   uint16_t* act3, size_t a3n, uint16_t* col, size_t cn,
                   uint16_t* w, size_t wn, uint16_t* b, size_t bn);
};

// Output mel geometry: time = 4T-3 (two x2-up + drop-first each), freq = 4F (two x2-up).
// Latent [1,8,T,F] -> mel [1,2,4T-3,4F].  (126,16) -> (501,64).
inline void audio_vae_mel_shape(size_t T, size_t F, size_t& out_t, size_t& out_f) {
    out_t = 4 * T - 3;
    out_f = 4 * F;
}

// Max activation elements over all stages (arena sizing) for latent T x F.
size_t audio_vae_max_act_numel(size_t T, size_t F);

// Max im2col elements over the decode = L1-upsample conv at [4T-2, 64], Cin=256:
// (4T-2)*64*9*256. (F is fixed 16 at the call site.) 74.0M at T=126, 147.8M at T=251.
size_t audio_vae_max_col_numel(size_t Ta);

// Encoder (A2V) arena sizing: max activation = down.0 resblock [T_mel,F_mel,128] (full mel
// res); max im2col = down.0 resblock conv (Cin=128) at full res = T_mel*F_mel*128*9.
size_t audio_vae_enc_max_act_numel(size_t T_mel, size_t F_mel);
size_t audio_vae_enc_max_col_numel(size_t T_mel, size_t F_mel);

// Decode latent CT [1,8,T,F] (raw bf16, NOT denormalized) -> mel CT [1,2,4T-3,2F].
// Denormalize + PL transpose are internal (host-side; latent tiny).
ErrorCode audio_vae_decode(const AudioVaeW& w, AudioVaeScratch& sc,
                           const uint16_t* latent_ct, size_t T, size_t F,
                           uint16_t* mel_ct);

// ---------------- encoder (A2V: mel -> latent) --------------------------------
// Mirror of the decoder for AudioVAE.encode (causal_audio_autoencoder.py Encoder):
//   mel [1,2,4T-3,4F] -> latent [1,8,T,F]. 2D causal UNet, height-causal, PL [T,F,C].
//   Downsample = strided conv k3 s2 (time-front zero-pad 2, freq right-pad 1) — the
//   decoder's Upsample is nearest-x2+conv+drop-first; the encoder has no upsample.
//   conv_out emits 2*z_channels = 16 (mean+logvar, double_z); mode() takes the mean
//   (first 8 ch), then per-channel normalize in patch space (inverse of the decode
//   denormalize) -> the normalized latent the diffusion sampler consumes.
//   Weight keys audio_vae.encoder.* (44 tensors) + shared per_channel_statistics.
struct AudioVaeEncW {
    AVaeConvW conv_in;                 // 2 -> 128
    AVaeConvW d0_r[2][2];              // down.0 block.0/1 conv1/conv2 (128<->128, identity)
    AVaeConvW d0_down;                 // down.0.downsample conv 128->128 (stride 2)
    AVaeConvW d1_r0_c1, d1_r0_c2;      // down.1 block.0 conv1(128->256)/conv2(256->256)
    AVaeConvW d1_r0_nin;               // down.1 block.0 nin_shortcut k1 128->256
    AVaeConvW d1_r1_c1, d1_r1_c2;      // down.1 block.1 conv1/conv2 (256<->256)
    AVaeConvW d1_down;                 // down.1.downsample conv 256->256 (stride 2)
    AVaeConvW d2_r0_c1, d2_r0_c2;      // down.2 block.0 conv1(256->512)/conv2(512->512)
    AVaeConvW d2_r0_nin;               // down.2 block.0 nin_shortcut k1 256->512
    AVaeConvW d2_r1_c1, d2_r1_c2;      // down.2 block.1 conv1/conv2 (512<->512)
    AVaeConvW mid_b1_c1, mid_b1_c2;    // mid block_1 (512<->512, identity)
    AVaeConvW mid_b2_c1, mid_b2_c2;    // mid block_2 (512<->512, identity)
    AVaeConvW conv_out;                // 512 -> 16 (double_z: mean+logvar)
    VaeRef stats_std;                  // per_channel_statistics (shared with decoder)
    VaeRef stats_mean;
    ErrorCode load(const SafetensorsFile& st);
};

// Encoder mel geometry inverse: mel [T_mel=4T-3, F_mel=4F] -> latent [T=(T_mel+3)/4, F=F_mel/4].
inline void audio_vae_latent_shape(size_t T_mel, size_t F_mel, size_t& T, size_t& F) {
    T = (T_mel + 3) / 4;
    F = F_mel / 4;
}

// Encode mel CT [2,T_mel,F_mel] -> normalized latent CT [8,T,F].
// UNet -> [16,T,F] (mean+logvar) -> mode (mean, 8ch) -> normalize (patch stats).
// Reuses AudioVaeScratch (act/act2/act3/col/wtile/btile). Max act/col sizing mirrors
// the decode arena but for the down path (largest stage = conv_in/mid at [T_mel,F_mel]@128
// then [T_mel/2,F_mel/2]@256 ... ; see audio_vae_enc_max_* helpers when wiring).
ErrorCode audio_vae_encode(const AudioVaeEncW& w, AudioVaeScratch& sc,
                           const uint16_t* mel_ct, size_t T_mel, size_t F_mel,
                           uint16_t* latent_ct);

// ---------------- mel frontend (A2V encode: waveform -> mel) ----------------
// Host f32 DSP reproducing comfy.audio.MelSpectrogram + MelScale + log(clamp 1e-5):
//   center-reflect-pad (n_fft//2=512) -> periodic Hann(1024) -> radix-2 rfft (n_fft=1024,
//   hop=160, onesided -> 513 bins) -> magnitude (power=1.0) -> Slaney mel fb [513,64]
//   -> log -> mel CT bf16 [2, T_mel, 64]. T_mel = 1 + T_wav/160 (= 100D+1 @ 16 kHz).
//   Mono (channels==1) replicated to 2 channels (AudioVAE.encode expand). wav is planar
//   f32 [channels][T_wav] @ 16 kHz in [-1,1] (ffmpeg-decoded mp3), values NOT pre-windowed.
size_t mel_frontend_t_mel(size_t T_wav);
ErrorCode waveform_to_mel_ct(const float* wav, size_t channels, size_t T_wav,
                             uint16_t* mel_ct);

} // namespace ltx_strata