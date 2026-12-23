#pragma once
// ltx-strata :: nvfp4.hpp — NVFP4 dequantization for comfy_kitchen
// TensorCoreNVFP4Layout weights (gemma_3_12B_it_fp4_mixed.safetensors).
//
// Format (reversed from comfy_kitchen/backends/eager/quantization.py):
//   weight:        U8 [out, in/2], E2M1 fp4 nibble-packed, hi_first=True
//                  (even elements = HIGH nibble of each byte)
//   weight_scale:  F8_E4M3 [out, in/16], cuBLAS "blocked" (to_blocked) layout
//   weight_scale_2: F32 scalar global scale
//   comfy_quant:   U8[19] = json {"format": "nvfp4"}
// Dequant math (bf16 semantics, two RNE roundings — mirrors torch exactly):
//   total = bf16( bf16(global) * bf16(block_scale) )
//   val   = bf16( E2M1_LUT[nib] * total )

#include <cstddef>
#include <cstdint>

namespace ltx_strata {

enum class Nvfp4Status : int { OK = 0, ERR_ARG = -1, ERR_SIZE = -2 };

// E2M1 decode table (index = nibble 0..15; index 8 is -0.0).
float nvfp4_e2m1_lut(int nib) noexcept;

// F8_E4M3FN (no inf; NaN = 0x7F/0xFF; max 448) -> f32 (exact).
float f8_e4m3_to_f32(uint8_t b) noexcept;

// cuBLAS blocked-layout index for unswizzled (row r, block-col c):
//   ncb = ceil(num_cols / 4); num_cols = in_cols / 16.
size_t nvfp4_blocked_index(size_t r, size_t c, size_t ncb) noexcept;

// Dequantize a full [out_rows, in_cols] NVFP4 weight matrix.
// in_cols must be a multiple of 16. out: float* or uint16_t* (bf16) when to_bf16.
Nvfp4Status nvfp4_dequantize(const uint8_t* qx, const uint8_t* blocked_scales,
                             float global_scale, size_t out_rows, size_t in_cols,
                             void* out, bool to_bf16);

} // namespace ltx_strata