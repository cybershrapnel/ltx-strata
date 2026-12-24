// ============================================================================
// dit_rng.cpp — bit-exact reproduction of torch CPU randn (initial noise).
//
// Verified BIT-EXACT vs torch 2.12.1+cu130 on 2026-12-24 (16/16 values,
// build/rngref/cpu_small42.f32). Recipe (all f32 ops, exact order):
//   MT19937 init_genrand(seed) -> twist/temper -> u = (w & 0xFFFFFF) * 2^-24
//   (torch uniform_real_distribution<float>, low-24 bits — verified against
//    torch.rand), then NormalFill16 per 16 elements (torch size>=16 path):
//      u1 = 1 - data[j]; u2 = data[j+8]
//      r  = sqrtf(-2 * log256(u1))            [cephes log256_ps, avx_mathfun]
//      th = f32(2pi) * u2                     [f32 mul, const 0x40C90FDB]
//      out[j] = r*cos; out[j+8] = r*sin       [cephes sincos256_ps]
//   sizes 196608/16128 are multiples of 16 -> no tail redraw.
// The cephes polynomials are ported scalar-f32 from avx_mathfun.h (v2.5.0);
// per-lane IEEE f32 ops make the scalar port bit-identical to the AVX2 lanes.
// ============================================================================
#include "dit_rng.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace ltx {

// ---------------------------------------------------------------- MT19937 --
void mt_seed(MtState& s, uint32_t seed) {
    s.mt[0] = seed;
    for (int i = 1; i < 624; i++)
        s.mt[i] = 1812433253u * (s.mt[i - 1] ^ (s.mt[i - 1] >> 30)) + (uint32_t)i;
    s.idx = 624;
}

static void mt_twist(MtState& s) {
    for (int i = 0; i < 624; i++) {
        uint32_t y = (s.mt[i] & 0x80000000u) + (s.mt[(i + 1) % 624] & 0x7fffffffu);
        s.mt[i] = s.mt[(i + 397) % 624] ^ (y >> 1);
        if (y & 1u) s.mt[i] ^= 2567483615u;
    }
    s.idx = 0;
}

uint32_t mt_next(MtState& s) {
    if (s.idx >= 624) mt_twist(s);
    uint32_t y = s.mt[s.idx++];
    y ^= y >> 11;
    y ^= (y << 7) & 2636928640u;
    y ^= (y << 15) & 4022730752u;
    y ^= y >> 18;
    return y;
}

// ------------------------------------------------------------ bit helpers --
static inline uint32_t f2b(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static inline float  b2f(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }
static inline uint16_t f2bf_rne(float v) {
    uint32_t u = f2b(v);
    u += ((u >> 16) & 1u) + 0x7FFFu;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; return b2f(u); }

uint16_t f32_to_bf16_rne(float v) { return f2bf_rne(v); }
float bf16_to_f32_bits(uint16_t b) { return bf16_to_f32(b); }

// ------------------------------------------------- cephes log256 (avx_mathfun)
static const float LP[9] = {
    7.0376836292E-2f,  -1.1514610310E-1f, 1.1676998740E-1f,  -1.2420140846E-1f,
    1.4249322787E-1f,  -1.6668057665E-1f, 2.0000714765E-1f,  -2.4999993993E-1f,
    3.3333331174E-1f,
};
static const float LQ1 = -2.12194440e-4f;
static const float LQ2 = 0.693359375f;
static const float LSQRTHF = 0.707106781186547524f;
static const uint32_t LMIN_NORM = 0x00800000u;  // smallest normal f32

static float log256(float x) {
    if (x <= 0.0f) return b2f(0xFFFFFFFFu);  // invalid -> NaN (OR w/ all-ones in source)
    uint32_t xb = f2b(x);
    if (xb < LMIN_NORM) xb = LMIN_NORM;       // _mm256_max_ps(x, min_norm_pos)
    x = b2f(xb);
    uint32_t imm0 = xb >> 23;
    x = b2f((xb & 0x807FFFFFu) | 0x3F000000u);  // mantissa | 0.5
    float e = (float)(int)(imm0 - 0x7Fu);
    e = e + 1.0f;
    float x0 = x;
    if (x < LSQRTHF) {
        x = (x - 1.0f) + x0;
        e = e - 1.0f;
    } else {
        x = x - 1.0f;
    }
    float z = x * x;
    float y = LP[0];
    for (int i = 1; i < 9; i++) { y = y * x; y = y + LP[i]; }
    y = y * x;
    y = y * z;
    float tmp = e * LQ1;
    y = y + tmp;
    tmp = z * 0.5f;
    y = y - tmp;
    tmp = e * LQ2;
    x = (x + y) + tmp;
    return x;
}

// ---------------------------------------------- cephes sincos256 (avx_mathfun)
static const float FOPI = 1.27323954473516f;  // 4/pi
static const float DP1 = -0.78515625f;
static const float DP2 = -2.4187564849853515625e-4f;
static const float DP3 = -3.77489497744594108e-8f;
static const float COSP[3] = { 2.443315711809948E-005f, -1.388731625493765E-003f, 4.166664568298827E-002f };
static const float SINP[3] = { -1.9515295891E-4f, 8.3321608736E-3f, -1.6666654611E-1f };

static void sincos256(float x, float* s_out, float* c_out) {
    uint32_t sign_sin = f2b(x) & 0x80000000u;
    float xa = b2f(f2b(x) & 0x7FFFFFFFu);  // clear sign bit
    float y = xa * FOPI;
    int imm2 = (int)y;                      // cvttps: trunc toward zero (y >= 0)
    imm2 = (imm2 + 1) & ~1;                 // j = (j+1) & ~1
    y = (float)imm2;
    uint32_t imm0 = ((uint32_t)(imm2 & 4)) << 29;
    uint32_t poly = ((imm2 & 2) == 0) ? 0xFFFFFFFFu : 0u;
    // extended-precision modular reduction
    x = ((xa + y * DP1) + y * DP2) + y * DP3;
    uint32_t imm4 = (uint32_t)(imm2 - 2);
    imm4 = ((~imm4) & 4u) << 29;
    uint32_t sign_cos = imm4;
    sign_sin ^= imm0;
    float z = x * x;
    // cos polynomial
    float yc = COSP[0];
    yc = yc * z; yc = yc + COSP[1];
    yc = yc * z; yc = yc + COSP[2];
    yc = yc * z; yc = yc * z;
    float tmp = z * 0.5f;
    yc = yc - tmp;
    yc = yc + 1.0f;
    // sin polynomial
    float ys = SINP[0];
    ys = ys * z; ys = ys + SINP[1];
    ys = ys * z; ys = ys + SINP[2];
    ys = ys * z; ys = ys * x;
    ys = ys + x;
    // select: poly set -> sin = ys, cos = yc; else swap
    float sp, cp;
    if (poly) { sp = ys; cp = yc; } else { sp = yc; cp = ys; }
    *s_out = b2f(f2b(sp) ^ sign_sin);
    *c_out = b2f(f2b(cp) ^ sign_cos);
}

// ------------------------------------------------------------ NormalFill16 --
void normal_fill16(float* data) {
    const float TWO_PI = (float)(2.0 * 3.141592653589793);  // set1_ps(2.0f * c10::pi<double>)
    for (int j = 0; j < 8; j++) {
        float u1 = 1.0f - data[j];
        float u2 = data[j + 8];
        float lg = log256(u1);
        float radius = sqrtf(-2.0f * lg);
        float theta = TWO_PI * u2;
        float s, c;
        sincos256(theta, &s, &c);
        data[j] = radius * c;        // fma(rad, 1.0f, 0.0f) == rad*c
        data[j + 8] = radius * s;
    }
}

// -------------------------------------------------------- torch CPU randn --
void torch_cpu_randn_f32(MtState& s, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t w = mt_next(s);
        out[i] = (float)(w & 0xFFFFFFu) * (1.0f / 16777216.0f);
    }
    for (size_t i = 0; i + 16 <= n; i += 16) normal_fill16(out + i);
    if (n % 16 != 0) {  // torch redraws the last 16 with fresh uniforms
        float* tail = out + n - 16;
        for (int j = 0; j < 16; j++)
            tail[j] = (float)(mt_next(s) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        normal_fill16(tail);
    }
}

// ------------------------------------------------------- initial noise ------
void initial_noise_bf16(uint16_t* out_v, uint16_t* out_a, uint32_t seed) {
    MtState s;
    mt_seed(s, seed);
    std::vector<float> buf(196608);
    torch_cpu_randn_f32(s, buf.data(), 196608);
    for (size_t i = 0; i < 196608; i++) out_v[i] = f2bf_rne(buf[i]);
    torch_cpu_randn_f32(s, buf.data(), 16128);
    for (size_t i = 0; i < 16128; i++) out_a[i] = f2bf_rne(buf[i]);
}

void initial_noise_packed_f32_sz(float* x_init, size_t nv, size_t na, uint32_t seed) {
    MtState s;
    mt_seed(s, seed);
    std::vector<float> buf(nv > na ? nv : na);
    torch_cpu_randn_f32(s, buf.data(), nv);
    std::memcpy(x_init, buf.data(), nv * 4);
    torch_cpu_randn_f32(s, buf.data(), na);
    std::memcpy(x_init + nv, buf.data(), na * 4);
}

void initial_noise_packed_f32(float* x_init, uint32_t seed) {
    initial_noise_packed_f32_sz(x_init, 196608, 16128, seed);
}

}  // namespace ltx