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

// Decode latent CT [1,8,T,F] (raw bf16, NOT denormalized) -> mel CT [1,2,4T-3,2F].
// Denormalize + PL transpose are internal (host-side; latent tiny).
ErrorCode audio_vae_decode(const AudioVaeW& w, AudioVaeScratch& sc,
                           const uint16_t* latent_ct, size_t T, size_t F,
                           uint16_t* mel_ct);

} // namespace ltx_strata