#pragma once
// ltx-strata :: latent_upsampler.hpp — Step 8a: LTX-2.3 spatial latent upscaler (x2).
// Production-faithful forward, bf16, position-last [T,H,W,C] activations (mirrors vae.hpp).
// Geometry (verified vs production dump8a 2026-12-24):
//   latent [1,128,T,H,W] -> [1,128,T,2H,2W]   (16/8/12 -> 16/16/24)
// Architecture (comfy/ldm/lightricks/latent_upsampler.py, LatentUpsampler dims=3,
//   spatial_upsample=True, temporal_upsample=False, spatial_scale=2.0, mid=1024):
//   initial_conv Conv3d(128->1024,k3,p1) -> GroupNorm(32,1024,eps 1e-5,affine) -> SiLU
//   -> 4x ResBlock(1024)  [conv1->GN->SiLU->conv2->GN->SiLU(+residual)]
//   -> per-frame Conv2d(1024->4096,k3,p1) + PixelShuffle x2 (== d2s_shuffle p1=1,p2=2,p3=2)
//   -> 4x ResBlock(1024) -> final_conv Conv3d(1024->128,k3,p1)
// Node wrapper (nodes_lt_upsampler.py): per_channel_statistics un_normalize -> model ->
//   normalize. The gate feeds the DUMPED model input (already un-normalized), so the
//   normalize/un_normalize is not part of this forward (it is for 8c end-to-end).
// Weights: 72 bf16 safetensors tensors (ltx-2.3-spatial-upscaler-x2-1.1.safetensors).

#include "vae.hpp"        // VaeRef + VaeScratch (reused)
#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

struct UpsW {
    VaeRef initial_conv_w, initial_conv_b;    // (1024,128,3,3,3) flat / (1024,)
    VaeRef initial_norm_w, initial_norm_b;    // (1024,) GroupNorm affine

    static const int kBlocks = 4;
    // pre-upsample res_blocks[i]
    VaeRef r_c1w[kBlocks], r_c1b[kBlocks], r_c2w[kBlocks], r_c2b[kBlocks];
    VaeRef r_n1w[kBlocks], r_n1b[kBlocks], r_n2w[kBlocks], r_n2b[kBlocks];
    // post-upsample res_blocks[i]
    VaeRef p_c1w[kBlocks], p_c1b[kBlocks], p_c2w[kBlocks], p_c2b[kBlocks];
    VaeRef p_n1w[kBlocks], p_n1b[kBlocks], p_n2w[kBlocks], p_n2b[kBlocks];

    VaeRef up_w, up_b;                        // upsampler.0 Conv2d (4096,1024,3,3) / (4096,)
    VaeRef final_conv_w, final_conv_b;        // (128,1024,3,3,3) / (128,)

    // Resolve every tensor from an open safetensors file. Fails on any missing key.
    ErrorCode load(const SafetensorsFile& st);
};

// Max activation elements over all stages (arena sizing) = post-upsample [T,2H,2W,1024].
size_t ups_max_act_numel(size_t T, size_t H, size_t W);

// Max im2col elements over all stages = conv2d(1024->4096) M*K = T*H*W*9*1024
// (dominates for T>=2; post-upsample/final conv3d needs (2H*2W)*27*1024).
size_t ups_max_col_numel(size_t T, size_t H, size_t W);

// Upsample latent CT [1,128,T,H,W] (bf16 bits, channel-first as dumped) into
// out CT [1,128,T,2H,2W]. Scratch: VaeScratch with act/act2/act3 >= ups_max_act_numel,
// col >= T*H*W*9*1024, wtile >= 4096*1024*9, btile >= 4096. Returns OK or ERR_*.
ErrorCode latent_upsampler_forward(const UpsW& w, VaeScratch& sc,
                                   const uint16_t* in_ct, size_t T, size_t H, size_t W,
                                   uint16_t* out_ct);

} // namespace ltx_strata