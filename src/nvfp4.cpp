// ltx-strata :: nvfp4.cpp — NVFP4 dequantization (comfy_kitchen reference math).

#include "nvfp4.hpp"
#include "kernels.hpp"  // f32_to_bf16_rne / bf16_to_f32_host

#include <cstring>

namespace ltx_strata {

float nvfp4_e2m1_lut(int nib) noexcept {
    static const float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15];
}

float f8_e4m3_to_f32(uint8_t b) noexcept {
    uint32_t sign = ((uint32_t)(b & 0x80)) << 24;
    uint32_t exp = (b >> 3) & 0xF;
    uint32_t man = b & 0x7;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign; // ±0
        } else {
            // subnormal: value = man * 2^-9; normalize to 1.m * 2^e
            int k = 0;
            uint32_t t = man;
            while (t > 1) { t >>= 1; ++k; } // 2^k <= man < 2^(k+1)
            int e = k - 9;
            uint32_t frac = (man - (1u << k)) << (23 - k);
            bits = sign | ((uint32_t)(127 + e) << 23) | frac;
        }
    } else if (exp == 0xF && man == 0x7) {
        bits = sign | 0x7F800000u | (0x7u << 20); // NaN
    } else {
        // normal: (1 + man/8) * 2^(exp-7)
        bits = sign | ((exp + 120u) << 23) | (man << 20);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

size_t nvfp4_blocked_index(size_t r, size_t c, size_t ncb) noexcept {
    // Inverse of comfy_kitchen to_blocked (cuBLAS d-block-scaling layout):
    //   group g = (r/128)*ncb + c/4; within group (512 elems):
    //   offset = (r%32)*16 + ((r%128)/32)*4 + (c%4)
    return ((r / 128) * ncb + (c / 4)) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (c % 4);
}

Nvfp4Status nvfp4_dequantize(const uint8_t* qx, const uint8_t* blocked_scales,
                             float global_scale, size_t out_rows, size_t in_cols,
                             void* out, bool to_bf16) {
    if (!qx || !blocked_scales || !out) return Nvfp4Status::ERR_ARG;
    if (out_rows == 0 || in_cols == 0 || (in_cols & 15) != 0) return Nvfp4Status::ERR_ARG;

    const size_t num_cols = in_cols / 16;        // block columns per row
    const size_t ncb = (num_cols + 3) / 4;       // cuBLAS column tiles (4 blocks wide)
    const size_t packed_row_bytes = in_cols / 2; // qx bytes per row

    // Global scale -> bf16 (rounding #0), held as exact f32 value.
    const float ts_bf = bf16_to_f32_host(f32_to_bf16_rne(global_scale));

    for (size_t r = 0; r < out_rows; ++r) {
        const uint8_t* qrow = qx + r * packed_row_bytes;
        for (size_t e = 0; e < in_cols; ++e) {
            const uint8_t byte = qrow[e >> 1];
            // hi_first=True: even element index -> HIGH nibble
            const int nib = (e & 1) == 0 ? (byte >> 4) : (byte & 0x0F);

            const size_t c = e >> 4; // block column
            const size_t bidx = nvfp4_blocked_index(r, c, ncb);
            // block scale f8 -> f32 (exact) -> bf16 (exact)
            const float bs_bf = bf16_to_f32_host(f32_to_bf16_rne(f8_e4m3_to_f32(blocked_scales[bidx])));
            // bf16 rounding #1: total = bf16(ts_bf * bs_bf)
            const float total_bf = bf16_to_f32_host(f32_to_bf16_rne(ts_bf * bs_bf));
            // bf16 rounding #2: val = bf16(lut * total)
            const float val_bf = bf16_to_f32_host(f32_to_bf16_rne(nvfp4_e2m1_lut(nib) * total_bf));

            const size_t o = r * in_cols + e;
            if (to_bf16) {
                ((uint16_t*)out)[o] = f32_to_bf16_rne(val_bf); // exact (already bf16-valued)
            } else {
                ((float*)out)[o] = val_bf;
            }
        }
    }
    return Nvfp4Status::OK;
}

} // namespace ltx_strata