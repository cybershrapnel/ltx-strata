#pragma once
// ltx-strata :: vae.hpp — Step 6: LTX-2.3 Video VAE decoder (CausalVideoAutoencoder).
// Production-faithful single-chunk decode, bf16, position-last [T,H,W,C] activations.
// Geometry (verified vs production vae_ref 2026-12-23):
//   latent [1,128,T,H,W] -> video [1,3,8T-7,32H,32W]   (16/16/24 -> 121/512/768)
// Weights: 84 bf16 safetensors tensors (decoder.* + per_channel_statistics), flat
// buffers, direct H2D (no quantization). See VAE_ARCHITECTURE.md for the full map.

#include "arena.hpp"
#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

// One bf16 safetensors tensor, zero-copy host reference.
struct VaeRef {
    const uint16_t* data = nullptr; // bf16 bit patterns
    size_t numel = 0;
    bool valid() const { return data != nullptr && numel > 0; }
};

struct VaeW {
    VaeRef conv_in_w, conv_in_b;    // (1024,128,3,3,3) flat / (1024,)
    VaeRef conv_out_w, conv_out_b;  // (48,128,3,3,3) flat / (48,)
    VaeRef std_means, mean_means;   // per_channel_statistics (128,)

    static const int kRes = 18;     // ub0:2 ub2:2 ub4:4 ub6:6 ub8:4
    VaeRef res_c1w[kRes], res_c1b[kRes], res_c2w[kRes], res_c2b[kRes];

    static const int kD2S = 4;      // ub1,ub3,ub5,ub7
    VaeRef d2s_w[kD2S], d2s_b[kD2S];

    // ---- encoder (I2V image->latent path; T=1; config from safetensors __metadata__) ----
    VaeRef enc_conv_in_w, enc_conv_in_b;    // (128,48,3,3,3) / (128,)
    VaeRef enc_conv_out_w, enc_conv_out_b;  // (129,1024,3,3,3) / (129,)
    static const int kEncRes = 18;          // db0:4@128 db2:6@256 db4:4@512 db6:2 db8:2 @1024
    VaeRef enc_res_c1w[kEncRes], enc_res_c1b[kEncRes], enc_res_c2w[kEncRes], enc_res_c2b[kEncRes];
    static const int kEncS2D = 4;           // db1 sp(1,2,2)G2  db3 time(2,1,1)G1
                                            // db5 all(2,2,2)G4 db7 all(2,2,2)G8
    VaeRef enc_s2d_w[kEncS2D], enc_s2d_b[kEncS2D];

    // Resolve every tensor from an open safetensors file. Fails on any missing key.
    ErrorCode load(const SafetensorsFile& st);
};

struct VaeScratch {
    uint16_t* act = nullptr;    // current activation PL [T,H,W,C] bf16 (x / final)
    size_t act_numel = 0;
    uint16_t* act2 = nullptr;   // h1 / conv-output buffer
    size_t act2_numel = 0;
    uint16_t* act3 = nullptr;   // h2 buffer (conv2 must be out-of-place: residual keeps x)
    size_t act3_numel = 0;
    uint16_t* col = nullptr;    // im2col tile [batch*H*W, 27*Cin] bf16
    size_t col_numel = 0;
    uint16_t* wtile = nullptr;  // conv weight flat (Cout, K) bf16
    size_t wtile_numel = 0;
    uint16_t* btile = nullptr;  // conv bias (Cout,) bf16
    size_t btile_numel = 0;

    // Bind device pointers + capacities. All buffers must be non-null for decode.
    ErrorCode bind(uint16_t* act, size_t act_numel,
                   uint16_t* act2, size_t act2_numel,
                   uint16_t* act3, size_t act3_numel,
                   uint16_t* col, size_t col_numel,
                   uint16_t* wtile, size_t wtile_numel,
                   uint16_t* btile, size_t btile_numel);
};

// Output geometry: Tout = 8T-7, Hout = 32H, Wout = 32W.
void vae_decode_output_shape(size_t T, size_t H, size_t W,
                             size_t* Tout, size_t* Hout, size_t* Wout);

// Max activation elements over all stages for a given latent geometry (arena sizing).
size_t vae_max_act_numel(size_t T, size_t H, size_t W);

// Decode latent CT [1,128,T,H,W] (bf16 bits, channel-first as dumped) into
// out CT [1,3,Tout,Hout,Wout]. Returns OK or an ERR_* code.
ErrorCode vae_video_decode(const VaeW& w, VaeScratch& sc,
                           const uint16_t* latent_ct, size_t T, size_t H, size_t W,
                           uint16_t* out_ct);

// Encode a single image (I2V v1, T=1): pixels PL [H,W,3] bf16 bits in [-1,1] (device)
// -> latent CT [1,128,1,H/32,W/32] bf16 bits (device). H,W must be multiples of 32.
ErrorCode vae_video_encode(const VaeW& w, VaeScratch& sc,
                           const uint16_t* pixels_pl, size_t H, size_t W,
                           uint16_t* latent_ct);

// Arena sizing for the encode path (per act buffer; col = one-frame im2col tile).
size_t vae_encode_max_act_numel(size_t H, size_t W);
size_t vae_encode_max_col_numel(size_t H, size_t W);

} // namespace ltx_strata