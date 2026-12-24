#pragma once
// ltx-strata :: vocoder.hpp — Step 6: BigVGAN v2 vocoder + BWE (LTX-2.3 audio).
// Base Vocoder: mel [B,128,Tm] -> wav16 [B,2,Tm*160] (conv_pre + 6 up stages of
//   ConvTranspose1d + 3 averaged AMPBlock1 + act_post + conv_post + clamp).
// BWE (VocoderWithBWE): wav16 -> causal-STFT (loaded DFT basis conv) -> log-mel ->
//   bwe_generator (2nd Vocoder, no final act) + hann UpSample1d resampler -> clamp.
// All 1D convs are symmetric-padded (get_padding=(k*d-d)/2); Activation1d =
//   UpSample1d(kaiser r2) -> SnakeBeta -> DownSample1d(LowPass kaiser r2 stride2).
// Weights: vocoder.* bf16 from the audio safetensors (prefix already stripped to "vocoder.").
// See AUDIO_VAE_ARCHITECTURE.md. Reusable for base + bwe_generator via VocConfig.
#include "vae.hpp"        // VaeRef, ErrorCode
#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>

namespace ltx_strata {

struct VocConvW { VaeRef w, b; int in = 0, out = 0, k = 0, stride = 1, pad = 0; bool transposed = false; };
struct VocActW  { VaeRef alpha, beta, up_filter, down_filter; };   // SnakeBeta[ch] + kaiser (1,1,12) x2
struct VocAMPW  { VocConvW c1[3], c2[3]; VocActW a1[3], a2[3]; };  // AMPBlock1

struct VocConfig {
    int num_upsamples = 6, num_kernels = 3;
    int init_ch = 1536;             // upsample_initial_channel
    int in_ch = 128;                // 2 * n_mel (stereo)
    int out_ch = 2;
    int up_rates[6] = {5,2,2,2,2,2};
    int up_kernels[6] = {11,4,4,4,4,4};
    int rb_kernels[3] = {3,7,11};   // resblock_kernel_sizes (AMPBlock1 kernel_size)
    int rb_dilations[3][3] = {{1,3,5},{1,3,5},{1,3,5}};
    bool use_bias_final = false;
    bool apply_final_act = true;    // base true (clamp), bwe false
    int upsample_factor = 160;      // product of strides
};

struct VocoderW {
    VocConfig cfg;
    VocConvW conv_pre;                       // 128 -> init_ch, k7
    VocConvW ups[6];                         // ConvTranspose1d per stage
    VocAMPW resblocks[18];                   // 6 stages x 3 AMPBlock1
    VocActW act_post;                        // Activation1d(SnakeBeta) at final ch
    VocConvW conv_post;                      // final_ch -> out_ch, k7
    // BWE-only (empty for base):
    VaeRef stft_fwd_basis;                   // (n_freqs*2, 1, n_fft)
    VaeRef mel_basis;                        // (n_mels, n_freqs)
    std::vector<uint16_t> resample_filter;   // hann UpSample1d(ratio) bf16 — host-computed (persistent=False)
    int stft_hop = 0, stft_nfft = 0, stft_nfreqs = 0, stft_nmel = 0;
    int bwe_ratio = 0;                       // out_rate / in_rate
    bool is_bwe = false;

    // Load base vocoder (prefix "vocoder.vocoder."). Returns OK or ERR_INVALID_SHAPE.
    ErrorCode load(const SafetensorsFile& st);
    // Load BWE generator (prefix "vocoder.bwe_generator.") + mel_stft bases + hann resampler.
    ErrorCode load_bwe(const SafetensorsFile& st);
};

struct VocoderScratch {
    // Activation scratch buffers (channel-first [C,T] bf16), sized generously by the caller.
    // Roles are assigned in vocoder_forward (see AUDIO_VAE_ARCHITECTURE.md buffer plan).
    uint16_t* buf[16] = {};
    size_t buf_numel[16] = {};
    uint16_t* wtile = nullptr; size_t wtile_numel = 0;   // conv weight tile (H2D per conv)
    uint16_t* btile = nullptr; size_t btile_numel = 0;   // conv bias tile
};

// Base vocoder forward: mel_in CT [2, n_mel, Tm] (bf16) -> wav_out CT [2, Tm*factor].
// n_mel = in_ch/2. Tm = mel time. Output time = Tm * cfg.upsample_factor.
ErrorCode vocoder_forward(const VocoderW& w, VocoderScratch& sc,
                          const uint16_t* mel_in, size_t n_mel, size_t Tm,
                          uint16_t* wav_out);

// Output wav time for a base-vocoder forward.
inline size_t vocoder_out_len(const VocConfig& c, size_t Tm) { return Tm * (size_t)c.upsample_factor; }

// ---------------- BWE stages (channel-first [C,T] bf16) ----------------
// Causal log-mel from waveform: wav16 [C,T] -> mel_out [C, n_mel, F],
//   F = (T - hop)/hop + 1  (left pad = nfft - hop, conv stride hop, kernel nfft).
ErrorCode bwe_mel_forward(const VocoderW& w, VocoderScratch& sc,
                          const uint16_t* wav16, int C, int T, uint16_t* mel_out);
// Hann UpSample1d resampler: wav16 [C,T] -> skip_out [C, T*bwe_ratio].
//   replicate pad(w) -> convT_dw(k, stride=ratio, scale=ratio) -> crop[pad_left:-pad_right].
ErrorCode bwe_resampler_forward(const VocoderW& w, VocoderScratch& sc,
                                const uint16_t* wav16, int C, int T, uint16_t* skip_out);

} // namespace ltx_strata