// ltx-strata :: kernels.cu — Step 4 compute kernels.
//
// Bit-exactness strategy: every quant-math path uses explicit round-to-nearest
// intrinsics (__fmul_rn/__fsub_rn/__fadd_rn) so --use_fast_math cannot contract
// operations into FMA and diverge from the SSE2 CPU reference. Integer unpacks
// are exact; int->float conversions of small integers are exact.

#include "kernels.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstring>
#include <cmath>

namespace ltx_strata {

// ---------------------------------------------------------- conversions ----

uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounded = u + 0x7FFFu + lsb; // RNE
    return (uint16_t)(rounded >> 16);
}

float bf16_to_f32_host(uint16_t h) noexcept {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// -------------------------------------------------------- device helpers ----

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    int32_t exp = (int32_t)((h >> 10) & 0x1F);
    uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) { man <<= 1; --exp; }
            man &= 0x3FF;
            bits = sign | ((uint32_t)exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

__device__ __forceinline__ void d_get_scale_min(const uint8_t* s, float* sc, float* mn) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t dd = s[j];
        uint8_t mm = s[4 + j];
        uint8_t mdd = s[8 + j];
        sc[j]     = (float)(dd & 0x3F);
        sc[4 + j] = (float)((mdd & 0x0F) | ((dd >> 2) & 0x30));
        mn[j]     = (float)(mm & 0x3F);
        mn[4 + j] = (float)((mdd >> 4) | ((mm >> 2) & 0x30));
    }
}

__device__ __forceinline__ uint16_t d_rd16(const uint8_t* p) {
    return (uint16_t)(p[0] | (p[1] << 8));
}

template <bool TO_BF16>
__device__ __forceinline__ void d_write(void* out, size_t idx, float val) {
    if (TO_BF16) {
        ((__nv_bfloat16*)out)[idx] = __float2bfloat16_rn(val);
    } else {
        ((float*)out)[idx] = val;
    }
}

// Round an f32 value to f16 (RNE) and back to f32 (exact) — emulates storing the
// value in a float16 intermediate. Used to reproduce ComfyUI-GGUF's f16-chain
// dequant (dequantize_blocks_Q{4,5,6}_K with dtype=None) exactly: production keeps
// d, dmin, scales and every intermediate product in float16, so each step must be
// rounded to f16 before the next. Built from __float2half_rn/__half2float (explicit
// RNE, immune to --use_fast_math) combined with __fmul_rn/__fsub_rn (never contracted
// into FMA). PROVEN bit-exact vs production: --dequant GPU dump of block5 attn1.to_q
// == prod W16 (0/16,777,216 elems differ, compare_tile.py 2026-12-25), and the
// in-forward pre-merge tile == prod W16 bit-exactly (LTX_TILE_DUMP).
__device__ __forceinline__ float d_round_f16(float x) {
    return __half2float(__float2half_rn(x));
}

// ------------------------------------------------------- dequant kernels ----
// One thread per element; block geometry mirrors gguf.cpp CPU references.

template <bool TO_BF16>
__global__ void k_dequant_q4_k(const uint8_t* __restrict__ raw, size_t n_elements, void* out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    size_t blk = idx >> 8;
    int e = (int)(idx & 255);
    const uint8_t* b = raw + blk * 144;
    float d = d_f16_to_f32(d_rd16(b));
    float dmin = d_f16_to_f32(d_rd16(b + 2));
    float sc[8], mn[8];
    d_get_scale_min(b + 4, sc, mn);
    const uint8_t* qs = b + 16;
    int R = e >> 5, k = e & 31;
    int g = R >> 1, h = R & 1;
    float nib = (float)((qs[g * 32 + k] >> (4 * h)) & 0xF);
    // f16 chain (ComfyUI dequantize_blocks_Q4_K, dtype=None): d*sc, *nib and dmin*m
    // are all kept in float16, then subtracted in float16. Emulated with f32 _rn ops
    // + explicit f16 rounding (d_round_f16) so --use_fast_math cannot contract.
    float dsc = d_round_f16(__fmul_rn(d, sc[R]));
    float p   = d_round_f16(__fmul_rn(dsc, nib));
    float dm  = d_round_f16(__fmul_rn(dmin, mn[R]));
    float val = d_round_f16(__fsub_rn(p, dm));
    d_write<TO_BF16>(out, idx, val);
}

template <bool TO_BF16>
__global__ void k_dequant_q5_k(const uint8_t* __restrict__ raw, size_t n_elements, void* out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    size_t blk = idx >> 8;
    int e = (int)(idx & 255);
    const uint8_t* b = raw + blk * 176;
    float d = d_f16_to_f32(d_rd16(b));
    float dmin = d_f16_to_f32(d_rd16(b + 2));
    float sc[8], mn[8];
    d_get_scale_min(b + 4, sc, mn);
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    int R = e >> 5, k = e & 31;
    int g = R >> 1, h = R & 1;
    int nib = (qs[g * 32 + k] >> (4 * h)) & 0xF;
    int hb = (qh[k] >> R) & 1;
    int val = nib | (hb << 4);
    float vf = (float)val;
    // f16 chain (ComfyUI dequantize_blocks_Q5_K, dtype=None): d*sc, *q and dmin*m
    // kept in float16; subtract in float16. f32 _rn ops + d_round_f16 emulate it.
    float dsc = d_round_f16(__fmul_rn(d, sc[R]));
    float p   = d_round_f16(__fmul_rn(dsc, vf));
    float dm  = d_round_f16(__fmul_rn(dmin, mn[R]));
    float res = d_round_f16(__fsub_rn(p, dm));
    d_write<TO_BF16>(out, idx, res);
}

template <bool TO_BF16>
__global__ void k_dequant_q6_k(const uint8_t* __restrict__ raw, size_t n_elements, void* out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    size_t blk = idx >> 8;
    int e = (int)(idx & 255);
    const uint8_t* b = raw + blk * 210;
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc8 = reinterpret_cast<const int8_t*>(b + 192);
    float d = d_f16_to_f32(d_rd16(b + 208));
    int R = e >> 5, k = e & 31;
    int g = R >> 2;
    int h = (R >> 1) & 1;
    int j = R & 3;
    int low4 = (ql[g * 64 + (R & 1) * 32 + k] >> (4 * h)) & 0xF;
    int high2 = (qh[g * 32 + k] >> (2 * j)) & 3;
    int val6 = low4 | (high2 << 4);
    int q = (int)(int8_t)(uint8_t)val6 - 32;
    int grp = ((R * 32 + k) >> 4);
    // f16 chain (ComfyUI dequantize_blocks_Q6_K, dtype=None): d*scales and *q kept in
    // float16 (Q6_K has no dmin term). f32 _rn ops + d_round_f16 emulate it.
    float ds = d_round_f16(__fmul_rn(d, (float)sc8[grp]));
    float res = d_round_f16(__fmul_rn(ds, (float)q));
    d_write<TO_BF16>(out, idx, res);
}

// LTX-2.5 GGUF family (UD-Q4_K_XL). One thread per element; same f16-chain
// emulation as Q4_K/Q5_K/Q6_K above (ComfyUI dequant.py with dtype=None keeps
// d*scale and products in float16; f32 _rn ops + d_round_f16 reproduce it).

template <bool TO_BF16>
__global__ void k_dequant_q8_0(const uint8_t* __restrict__ raw, size_t n_elements, void* out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    size_t blk = idx >> 5;
    int e = (int)(idx & 31);
    const uint8_t* b = raw + blk * 34;
    float d = d_f16_to_f32(d_rd16(b));
    int8_t x = (int8_t)b[2 + e];
    float res = d_round_f16(__fmul_rn(d, (float)x));
    d_write<TO_BF16>(out, idx, res);
}

template <bool TO_BF16>
__global__ void k_dequant_q2_k(const uint8_t* __restrict__ raw, size_t n_elements, void* out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    size_t blk = idx >> 8;
    int e = (int)(idx & 255);
    const uint8_t* b = raw + blk * 84;
    uint8_t sc = b[e >> 4];
    const uint8_t* qs = b + 16;
    float d = d_f16_to_f32(d_rd16(b + 80));
    float dmin = d_f16_to_f32(d_rd16(b + 82));
    int v = (qs[e >> 2] >> ((e & 3) * 2)) & 3;
    float dl = d_round_f16(__fmul_rn(d, (float)(sc & 0xF)));
    float ml = d_round_f16(__fmul_rn(dmin, (float)(sc >> 4)));
    float p  = d_round_f16(__fmul_rn(dl, (float)v));
    float res = d_round_f16(__fsub_rn(p, ml));
    d_write<TO_BF16>(out, idx, res);
}

template <bool TO_BF16>
__global__ void k_dequant_q3_k(const uint8_t* __restrict__ raw, size_t n_elements, void* out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;
    size_t blk = idx >> 8;
    int e = (int)(idx & 255);
    const uint8_t* b = raw + blk * 110;
    const uint8_t* hmask = b;
    const uint8_t* qs = b + 32;
    const uint8_t* scb = b + 96;
    float d = d_f16_to_f32(d_rd16(b + 108));
    int s = e >> 4;
    int ls = (s < 8) ? (scb[s] & 0xF) : ((scb[s - 8] >> 4) & 0xF);
    int hs = (scb[8 + (s >> 2)] >> (2 * (s & 3))) & 3;
    int sc6 = (ls & 0xF) | ((hs & 3) << 4);
    float scf = (float)(int)(unsigned)sc6 - 32.0f;
    int ql = (qs[e >> 2] >> ((e & 3) * 2)) & 3;
    int hb = (hmask[e >> 3] >> (e & 7)) & 1;
    int q = ql - 4 * (1 - hb);   // [-4, 3]
    float dl = d_round_f16(__fmul_rn(d, scf));
    float res = d_round_f16(__fmul_rn(dl, (float)q));
    d_write<TO_BF16>(out, idx, res);
}

// Plain-type cast kernels (defined after the bf16 helpers below).
template <bool TO_BF16> __global__ void k_cast_f32(const float* __restrict__ x, size_t n, void* out);
template <bool TO_BF16> __global__ void k_cast_bf16(const uint16_t* __restrict__ x, size_t n, void* out);

void dequant_gguf_gpu(const void* raw, uint32_t type, size_t n_elements,
                      void* out, bool to_bf16, cudaStream_t stream) {
    if (!raw || !out || n_elements == 0) return;
    const int threads = 256;
    const size_t blocks = (n_elements + threads - 1) / threads;
    const uint8_t* r = (const uint8_t*)raw;
    switch (type) {
        case GGUF_Q4_K:
            if (to_bf16) k_dequant_q4_k<true><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            else         k_dequant_q4_k<false><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            break;
        case GGUF_Q5_K:
            if (to_bf16) k_dequant_q5_k<true><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            else         k_dequant_q5_k<false><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            break;
        case GGUF_Q6_K:
            if (to_bf16) k_dequant_q6_k<true><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            else         k_dequant_q6_k<false><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            break;
        case GGUF_Q8_0:
            if (to_bf16) k_dequant_q8_0<true><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            else         k_dequant_q8_0<false><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            break;
        case GGUF_Q2_K:
            if (to_bf16) k_dequant_q2_k<true><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            else         k_dequant_q2_k<false><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            break;
        case GGUF_Q3_K:
            if (to_bf16) k_dequant_q3_k<true><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            else         k_dequant_q3_k<false><<<blocks, threads, 0, stream>>>(r, n_elements, out);
            break;
        case GGUF_F32:
            if (to_bf16) k_cast_f32<true><<<blocks, threads, 0, stream>>>((const float*)r, n_elements, out);
            else         k_cast_f32<false><<<blocks, threads, 0, stream>>>((const float*)r, n_elements, out);
            break;
        case GGUF_BF16:
            if (to_bf16) k_cast_bf16<true><<<blocks, threads, 0, stream>>>((const uint16_t*)r, n_elements, out);
            else         k_cast_bf16<false><<<blocks, threads, 0, stream>>>((const uint16_t*)r, n_elements, out);
            break;
        default:
            break; // other plain types: caller converts directly
    }
}

// ------------------------------------------------------------- layernorm ----

__global__ void k_layernorm(const float* __restrict__ x, float* __restrict__ out,
                            int rows, int cols, float eps,
                            const float* __restrict__ gamma, const float* __restrict__ beta) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * cols;
    float* orow = out + (size_t)row * cols;

    float s = 0.f, s2 = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        s += v;
        s2 += v * v;
    }
    // warp reduce
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, o);
        s2 += __shfl_down_sync(0xffffffffu, s2, o);
    }
    __shared__ float sh_s[32], sh_s2[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sh_s[wid] = s; sh_s2[wid] = s2; }
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        s = (lane < nw) ? sh_s[lane] : 0.f;
        s2 = (lane < nw) ? sh_s2[lane] : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, o);
            s2 += __shfl_down_sync(0xffffffffu, s2, o);
        }
        if (lane == 0) { sh_s[0] = s; sh_s2[0] = s2; }
    }
    __syncthreads();
    float mean = sh_s[0] / (float)cols;
    float var = sh_s2[0] / (float)cols - mean * mean;
    float inv = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float t = (xr[i] - mean) * inv;
        orow[i] = t * gamma[i] + beta[i];
    }
}

void layernorm_f32_gpu(const float* x, float* out, int rows, int cols, float eps,
                       const float* gamma, const float* beta, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    int threads = cols <= 256 ? 256 : ((cols + 255) / 256) * 256;
    if (threads > 1024) threads = 1024;
    k_layernorm<<<rows, threads, 0, stream>>>(x, out, rows, cols, eps, gamma, beta);
}

void layernorm_f32_cpu(const float* x, float* out, int rows, int cols, float eps,
                       const float* gamma, const float* beta) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * cols;
        float* orow = out + (size_t)r * cols;
        double s = 0, s2 = 0; // CPU ref in double for a stable expectation
        for (int i = 0; i < cols; ++i) { s += xr[i]; s2 += (double)xr[i] * xr[i]; }
        float mean = (float)(s / cols);
        float var = (float)(s2 / cols) - mean * mean;
        float inv = 1.0f / sqrtf(var + eps);
        for (int i = 0; i < cols; ++i) {
            float t = (xr[i] - mean) * inv;
            orow[i] = t * gamma[i] + beta[i];
        }
    }
}

// ------------------------------------------------------- adaLN modulation ----

__global__ void k_adaln(const float* __restrict__ x, float* __restrict__ out,
                        const float* __restrict__ scale, const float* __restrict__ shift,
                        int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i % c;
    float s1 = __fadd_rn(1.0f, scale[j]);
    out[i] = __fadd_rn(__fmul_rn(x[i], s1), shift[j]);
}

void adaln_modulate_gpu(const float* x, float* out, const float* scale, const float* shift,
                        int n, int c, cudaStream_t stream) {
    if (n <= 0 || c <= 0) return;
    int threads = 256;
    size_t blocks = ((size_t)n + threads - 1) / threads;
    k_adaln<<<(unsigned)blocks, threads, 0, stream>>>(x, out, scale, shift, n, c);
}

void adaln_modulate_cpu(const float* x, float* out, const float* scale, const float* shift,
                        int n, int c) {
    for (int i = 0; i < n; ++i) {
        int j = i % c;
        float s1 = 1.0f + scale[j];
        out[i] = x[i] * s1 + shift[j];
    }
}

// ------------------------------------------------------------- cuBLASLt ----

namespace {
cublasLtHandle_t g_lt = nullptr;
void* g_ws = nullptr;
size_t g_ws_size = 0;
} // namespace

KernelStatus lt_init_workspace(size_t bytes) {
    if (!g_lt) {
        cublasStatus_t st = cublasLtCreate(&g_lt);
        if (st != CUBLAS_STATUS_SUCCESS) return KernelStatus::ERR_CUBLASLT;
    }
    if (bytes > g_ws_size) {
        if (g_ws) cudaFree(g_ws);
        cudaError_t rc = cudaMalloc(&g_ws, bytes);
        if (rc != cudaSuccess) { g_ws = nullptr; g_ws_size = 0; return KernelStatus::ERR_CUDA; }
        g_ws_size = bytes;
    }
    return KernelStatus::OK;
}

void lt_destroy_workspace() {
    if (g_ws) { cudaFree(g_ws); g_ws = nullptr; }
    g_ws_size = 0;
    if (g_lt) { cublasLtDestroy(g_lt); g_lt = nullptr; }
}

KernelStatus gemm_bf16_f32out(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
                              int M, int K, int N, cudaStream_t stream) {
    if (!g_lt || !A || !B || !C || M <= 0 || K <= 0 || N <= 0) return KernelStatus::ERR_ARG;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    KernelStatus result = KernelStatus::OK;

    // Row-major trick: C_row(M,N) = A_row(M,K) . B_row(K,N)
    //   == col-major D(N,M) = B'(N,K) . A'(K,M), all ld = row length.
    do {
        cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasOperation_t tN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tN, sizeof(tN));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));

        st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, N, K, N); // A operand = B_row
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K); // B operand = A_row
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, N); // D = C_row
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }

        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = g_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws, sizeof(ws));
        st = cublasLtMatmulAlgoGetHeuristic(g_lt, op, la, lb, lc, lc, pref, 1, &heur, &nres);
        if (st != CUBLAS_STATUS_SUCCESS || nres < 1) { result = KernelStatus::ERR_CUBLASLT; break; }

        float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(g_lt, op, &alpha,
                            (const void*)B, la,
                            (const void*)A, lb,
                            &beta,
                            (const void*)C, lc,
                            (void*)C, lc,
                            &heur.algo, g_ws, g_ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) result = KernelStatus::ERR_CUBLASLT;
    } while (0);

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
    return result;
}

KernelStatus gemm_bf16_f32out_bt(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
                                 int M, int K, int N, cudaStream_t stream) {
    if (!g_lt || !A || !B || !C || M <= 0 || K <= 0 || N <= 0) return KernelStatus::ERR_ARG;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    KernelStatus result = KernelStatus::OK;
    // C_row(M,N) = A_row(M,K) . B_row(N,K)^T
    //   col-major: D(N,M) = B'(K,N)^T . A'(K,M);  la = (K,N) ld=K with TRANSA=T
    do {
        cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));
        st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K); // B operand = B_row (N,K), transposed
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K); // A operand = A_row (M,K)
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, N);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = g_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        st = cublasLtMatmulAlgoGetHeuristic(g_lt, op, la, lb, lc, lc, pref, 1, &heur, &nres);
        if (st != CUBLAS_STATUS_SUCCESS || nres < 1) { result = KernelStatus::ERR_CUBLASLT; break; }
        float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(g_lt, op, &alpha, (const void*)B, la, (const void*)A, lb,
                            &beta, (const void*)C, lc, (void*)C, lc, &heur.algo, g_ws, g_ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) result = KernelStatus::ERR_CUBLASLT;
    } while (0);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
    return result;
}

KernelStatus gemm_bf16_bf16out(const __nv_bfloat16* A, const __nv_bfloat16* B, uint16_t* C,
                               int M, int K, int N, cudaStream_t stream) {
    if (!g_lt || !A || !B || !C || M <= 0 || K <= 0 || N <= 0) return KernelStatus::ERR_ARG;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    KernelStatus result = KernelStatus::OK;
    // Same row-major trick as gemm_bf16_f32out; output layout/dtype -> CUDA_R_16BF.
    do {
        cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasOperation_t tN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tN, sizeof(tN));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));
        st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, N, K, N);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N); // bf16 out
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = g_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws, sizeof(ws));
        st = cublasLtMatmulAlgoGetHeuristic(g_lt, op, la, lb, lc, lc, pref, 1, &heur, &nres);
        if (st != CUBLAS_STATUS_SUCCESS || nres < 1) { result = KernelStatus::ERR_CUBLASLT; break; }
        float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(g_lt, op, &alpha, (const void*)B, la, (const void*)A, lb,
                            &beta, (const void*)C, lc, (void*)C, lc, &heur.algo, g_ws, g_ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) result = KernelStatus::ERR_CUBLASLT;
    } while (0);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
    return result;
}

// C(M,N) = A(M,K).B(K,N) + bias[N] — cuBLASLt BIAS epilogue: f32 acc + f32(bias) rounded
// ONCE to bf16 (torch addmm epilogue semantics). bias = bf16 bits [N].
KernelStatus gemm_bf16_bias_bf16out(const __nv_bfloat16* A, const __nv_bfloat16* B, const uint16_t* bias,
                                    uint16_t* C, int M, int K, int N, cudaStream_t stream) {
    if (!g_lt || !A || !B || !bias || !C || M <= 0 || K <= 0 || N <= 0) return KernelStatus::ERR_ARG;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    KernelStatus result = KernelStatus::OK;
    do {
        cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasOperation_t tN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tN, sizeof(tN));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
        const void* bp = (const void*)bias;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp));
        cudaDataType_t bt = CUDA_R_16BF;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt));
        st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, N, K, N);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K);
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = g_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws, sizeof(ws));
        st = cublasLtMatmulAlgoGetHeuristic(g_lt, op, la, lb, lc, lc, pref, 1, &heur, &nres);
        if (st != CUBLAS_STATUS_SUCCESS || nres < 1) { result = KernelStatus::ERR_CUBLASLT; break; }
        float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(g_lt, op, &alpha, (const void*)B, la, (const void*)A, lb,
                            &beta, (const void*)C, lc, (void*)C, lc, &heur.algo, g_ws, g_ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) result = KernelStatus::ERR_CUBLASLT;
    } while (0);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
    return result;
}

// C[N,K] += alpha * lora_B[N,r] @ lora_A[r,K] — Step 8d-4 LoRA merge (see kernels.hpp).
// C6 formula (production bit-exact, proven 2026-12-25 via the WD effective-weight dump):
//   W' = bf16( f32(W) + f32(bf16(alpha * B@A)) )
// Production (comfy/weight_adapter/lora.py calculate_weight, applied at forward time by
// ComfyUI-GGUF ops.get_weight) rounds the delta to the weight dtype BEFORE the add:
//   weight += ((strength*alpha) * lora_diff).type(weight.dtype)
// The old single-call beta=1 merge kept the delta in f32 (one rounding at store) = C5:
// 3.19e-4 from production on block5 attn1.to_q — the dominant term of the 2.01e-3
// traj step-0 gap (the no-LoRA raw control passes at 4.3e-5, proving the rest clean).
// Two-pass now:
//   (1) cuBLASLt beta=0, bf16 store -> delta = RNE_bf16(alpha * f32(B@A));
//   (2) residual add, f32 accumulation + one RNE bf16 rounding (torch add_ semantics).
// Row-major trick mirrored from gemm_bf16_bf16out with M=N_out, K=r, N=K_in:
//   operand1 (la) = lora_A (r,K_in) row-major == col-major [K_in, r], la = (K, r, K)
//   operand2 (lb) = lora_B (N_out,r) row-major == col-major [r, N_out], lb = (r, N, r)
//   D_col[K_in, N_out] (lc = (K, N, K)) == row[N_out, K_in].
// Delta scratch: process-wide singleton (merges are single-threaded), grows to the
// largest layer (adaln_single 36864x4096 -> ~302 MB), never shrinks. All call sites
// use stream 0, so the pass-2 add on the default stream is correctly ordered.
// 8d-6: production (ComfyUI lora.py calculate_weight, intermediate_dtype=float32) upcasts
// the LoRA matrices to f32 before torch.mm; the engine fed bf16 straight into cuBLASLt.
// Upcast A/B to f32 so the delta GEMM matches production's input precision (f32 operands,
// f32 accumulate, alpha applied in f32, one RNE bf16 store). bf16->f32 is lossless.
__global__ void k_bf16_to_f32(const uint16_t* in, float* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(*((__nv_bfloat16*)in + i));
}
static void ltx_upcast_bf16_f32(const uint16_t* in, float* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    const int threads = 256;
    const size_t blocks = (n + threads - 1) / threads;
    k_bf16_to_f32<<<(unsigned)blocks, threads, 0, stream>>>(in, out, n);
}
// 8d-6: cuBLASLt has no algo for f32 operands -> bf16 output, so pass 1 stores the delta
// in f32 and this kernel applies production's pre-add rounding
// (lora.py: ((strength*alpha) * lora_diff).type(weight.dtype)) — RNE f32 -> bf16.
__global__ void k_f32_to_bf16_rn(const float* in, uint16_t* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ((__nv_bfloat16*)out)[i] = __float2bfloat16_rn(in[i]);
}
static void ltx_round_f32_bf16(const float* in, uint16_t* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    const int threads = 256;
    const size_t blocks = (n + threads - 1) / threads;
    k_f32_to_bf16_rn<<<(unsigned)blocks, threads, 0, stream>>>(in, out, n);
}

static void*  g_lora_delta = nullptr;
static size_t g_lora_delta_bytes = 0;
static float* g_lora_a32 = nullptr;      // r*K  f32 (upcast lora_A)
static size_t g_lora_a32_bytes = 0;
static float* g_lora_b32 = nullptr;      // N*r  f32 (upcast lora_B)
static size_t g_lora_b32_bytes = 0;
static float* g_lora_delta32 = nullptr;  // N*K  f32 (pass-1 GEMM output, 8d-6)
static size_t g_lora_delta32_bytes = 0;
KernelStatus gemm_bf16_lora_merge(const __nv_bfloat16* lora_B, const __nv_bfloat16* lora_A,
                                  uint16_t* C, int N, int r, int K, float alpha,
                                  cudaStream_t stream) {
    if (!g_lt || !lora_B || !lora_A || !C || N <= 0 || r <= 0 || K <= 0) return KernelStatus::ERR_ARG;
    const size_t need = (size_t)N * (size_t)K * 2;
    if (need > g_lora_delta_bytes) {
        void* nb = nullptr;
        if (cudaMalloc(&nb, need) != cudaSuccess) return KernelStatus::ERR_CUDA;
        if (g_lora_delta) cudaFree(g_lora_delta);
        g_lora_delta = nb;
        g_lora_delta_bytes = need;
    }
    // 8d-6: f32 scratch for upcast operands (grow-only singletons, mirrors g_lora_delta).
    const size_t needA = (size_t)r * (size_t)K * sizeof(float);
    const size_t needB = (size_t)N * (size_t)r * sizeof(float);
    const size_t need32 = (size_t)N * (size_t)K * sizeof(float);
    if (needA > g_lora_a32_bytes) {
        float* nb = nullptr;
        if (cudaMalloc((void**)&nb, needA) != cudaSuccess) return KernelStatus::ERR_CUDA;
        if (g_lora_a32) cudaFree(g_lora_a32);
        g_lora_a32 = nb;
        g_lora_a32_bytes = needA;
    }
    if (needB > g_lora_b32_bytes) {
        float* nb = nullptr;
        if (cudaMalloc((void**)&nb, needB) != cudaSuccess) return KernelStatus::ERR_CUDA;
        if (g_lora_b32) cudaFree(g_lora_b32);
        g_lora_b32 = nb;
        g_lora_b32_bytes = needB;
    }
    if (need32 > g_lora_delta32_bytes) {
        float* nb = nullptr;
        if (cudaMalloc((void**)&nb, need32) != cudaSuccess) return KernelStatus::ERR_CUDA;
        if (g_lora_delta32) cudaFree(g_lora_delta32);
        g_lora_delta32 = nb;
        g_lora_delta32_bytes = need32;
    }
    ltx_upcast_bf16_f32((const uint16_t*)lora_A, g_lora_a32, (size_t)r * (size_t)K, stream);
    ltx_upcast_bf16_f32((const uint16_t*)lora_B, g_lora_b32, (size_t)N * (size_t)r, stream);
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    KernelStatus result = KernelStatus::OK;
    do {
        cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasOperation_t tN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tN, sizeof(tN));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));
        st = cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, K, r, K);   // operand1 = lora_A (f32)
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, r, N, r); // operand2 = lora_B (f32)
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, K, N, K); // D = delta (N,K) row-major f32 (8d-6)
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = g_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws, sizeof(ws));
        st = cublasLtMatmulAlgoGetHeuristic(g_lt, op, la, lb, lc, lc, pref, 1, &heur, &nres);
        if (st != CUBLAS_STATUS_SUCCESS || nres < 1) { result = KernelStatus::ERR_CUBLASLT; break; }
        // pass 1: delta32 = alpha * f32(lora_A @ lora_B), f32 store; beta=0 -> C unread
        float beta = 0.0f;
        st = cublasLtMatmul(g_lt, op, &alpha, (const void*)g_lora_a32, la,
                            (const void*)g_lora_b32, lb, &beta,
                            g_lora_delta32, lc, g_lora_delta32, lc,
                            &heur.algo, g_ws, g_ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) result = KernelStatus::ERR_CUBLASLT;
    } while (0);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
    if (result != KernelStatus::OK) return result;
    // 8d-6: production rounds the scaled delta to the weight dtype before the add — RNE f32 -> bf16.
    ltx_round_f32_bf16(g_lora_delta32, (uint16_t*)g_lora_delta, (size_t)N * (size_t)K, stream);
    // pass 2: C = bf16(f32(C) + f32(delta)) — one RNE rounding (torch add_ semantics).
    residual_add_bf16_gpu(C, (const uint16_t*)g_lora_delta, (size_t)N * K);
    return KernelStatus::OK;
}

// C(M,N) = A(M,K).B(N,K)^T + bias[N] — B = GGUF flat buffer in the ORIGINAL (out,in)
// row-major order (declared (in,out) shape is a converter mislabel; verified 2026-12-23
// against production ca_* dumps: prod F.linear(x, flat_as_(out,in)) = x @ flat.T).
// Same cuBLASLt BIAS epilogue semantics as the NN variant (f32 acc, one bf16 rounding).
KernelStatus gemm_bf16_bias_bf16out_bt(const __nv_bfloat16* A, const __nv_bfloat16* B, const uint16_t* bias,
                                       uint16_t* C, int M, int K, int N, cudaStream_t stream) {
    if (!g_lt || !A || !B || !bias || !C || M <= 0 || K <= 0 || N <= 0) return KernelStatus::ERR_ARG;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    KernelStatus result = KernelStatus::OK;
    // C_row(M,N) = A_row(M,K) . B_row(N,K)^T
    //   col-major: D(N,M) = B'(K,N)^T . A'(K,M);  la = (K,N) ld=K with TRANSA=T
    do {
        cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
        const void* bp = (const void*)bias;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp));
        cudaDataType_t bt = CUDA_R_16BF;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt));
        st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K); // B operand = B_row (N,K), transposed
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K); // A operand = A_row (M,K)
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N);
        if (st != CUBLAS_STATUS_SUCCESS) { result = KernelStatus::ERR_CUBLASLT; break; }
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = g_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws, sizeof(ws));
        st = cublasLtMatmulAlgoGetHeuristic(g_lt, op, la, lb, lc, lc, pref, 1, &heur, &nres);
        if (st != CUBLAS_STATUS_SUCCESS || nres < 1) { result = KernelStatus::ERR_CUBLASLT; break; }
        float alpha = 1.0f, beta = 0.0f;
        st = cublasLtMatmul(g_lt, op, &alpha, (const void*)B, la, (const void*)A, lb,
                            &beta, (const void*)C, lc, (void*)C, lc, &heur.algo, g_ws, g_ws_size, stream);
        if (st != CUBLAS_STATUS_SUCCESS) result = KernelStatus::ERR_CUBLASLT;
    } while (0);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
    return result;
}

// ------------------------------------------------- Step 5b stateless ops ----

__device__ __forceinline__ float d_bf2f(uint16_t h) {
    __nv_bfloat16 b;
    std::memcpy(&b, &h, 2);
    return __bfloat162float(b);
}
__device__ __forceinline__ uint16_t d_f2bf(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}
// round f32 -> bf16 -> f32 (exact value, bf16-representable)
__device__ __forceinline__ float d_rne(float f) { return d_bf2f(d_f2bf(f)); }

template <bool TO_BF16> __global__ void k_cast_f32(const float* __restrict__ x, size_t n, void* out) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (TO_BF16) ((uint16_t*)out)[i] = d_f2bf(x[i]);
        else         ((float*)out)[i] = x[i];
    }
}
template <bool TO_BF16> __global__ void k_cast_bf16(const uint16_t* __restrict__ x, size_t n, void* out) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (TO_BF16) ((uint16_t*)out)[i] = x[i];
        else         ((float*)out)[i] = d_bf2f(x[i]);
    }
}

__device__ float d_block_sum(float acc) {
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) red[wid] = acc;
    __syncthreads();
    const int nw = ((int)blockDim.x + 31) >> 5;
    if (wid == 0) {
        acc = (lane < nw) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) red[0] = acc;
    }
    __syncthreads();
    return red[0];
}

// r = rsqrt(mean(x^2) + eps) computed f32-through (torch fused rms_norm:
// single bf16 rounding at the store, no intermediate rounding)
__device__ __forceinline__ float d_rms_r(float acc, float Df, float eps) {
    return rsqrtf(acc / Df + eps);
}

__global__ void k_rms_norm(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                           const uint16_t* __restrict__ w, size_t D, float eps, int weighted) {
    const size_t row = blockIdx.x;
    const uint16_t* xr = x + row * D;
    float acc = 0.f;
    for (size_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = d_bf2f(xr[i]);
        acc = fmaf(v, v, acc);
    }
    const float r = d_rms_r(d_block_sum(acc), (float)D, eps);
    for (size_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = d_bf2f(xr[i]) * r;
        if (weighted) v = v * d_bf2f(w[i]);
        out[row * D + i] = d_f2bf(v); // single rounding at store
    }
}

__global__ void k_rms_adaln(const uint16_t* __restrict__ x, const uint16_t* __restrict__ scale,
                            const uint16_t* __restrict__ shift, uint16_t* __restrict__ out,
                            size_t D, float eps) {
    const size_t row = blockIdx.x;
    const uint16_t* xr = x + row * D;
    float acc = 0.f;
    for (size_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = d_bf2f(xr[i]);
        acc = fmaf(v, v, acc);
    }
    const float r = d_rms_r(d_block_sum(acc), (float)D, eps);
    for (size_t i = threadIdx.x; i < D; i += blockDim.x) {
        const size_t o = row * D + i;
        // Production dispatch chain (comfy_kitchen CUDA fused kernel, identified
        // empirically): all-f32-through, SINGLE bf16 rounding at store.
        // Explicit intrinsics prevent FMA contraction from skipping f32 roundings.
        const float t1 = d_bf2f(xr[i]) * r;
        const float t2 = __fmul_rn(t1, __fadd_rn(1.0f, d_bf2f(scale[o])));
        const float t3 = __fadd_rn(t2, d_bf2f(shift[o]));
        out[o] = d_f2bf(t3);
    }
}

__global__ void k_gelu(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = d_bf2f(x[i]);
        out[i] = d_f2bf(0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)));
    }
}

__global__ void k_gate2(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = d_bf2f(x[i]);
        const float s = d_rne(1.0f / (1.0f + expf(-v)));
        out[i] = d_f2bf(2.0f * s); // ×2 exact in bf16
    }
}

void rms_norm_bf16_gpu(const uint16_t* x, uint16_t* out, size_t rows, size_t D, float eps) {
    k_rms_norm<<<(unsigned)rows, 256>>>(x, out, nullptr, D, eps, 0);
}
void rms_norm_weighted_bf16_gpu(const uint16_t* x, const uint16_t* w, uint16_t* out, size_t rows, size_t D, float eps) {
    k_rms_norm<<<(unsigned)rows, 256>>>(x, out, w, D, eps, 1);
}
void rms_adaln_bf16_gpu(const uint16_t* x, const uint16_t* scale, const uint16_t* shift,
                        uint16_t* out, size_t rows, size_t D, float eps) {
    k_rms_adaln<<<(unsigned)rows, 256>>>(x, scale, shift, out, D, eps);
}
void gelu_erf_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n) {
    k_gelu<<<(unsigned)((n + 255) / 256), 256>>>(x, out, n);
}
void gate2_sigmoid_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n) {
    k_gate2<<<(unsigned)((n + 255) / 256), 256>>>(x, out, n);
}

__global__ void k_rope_split_half(const uint16_t* __restrict__ x, const uint16_t* __restrict__ rot,
                                  uint16_t* __restrict__ out, size_t R, size_t D, size_t p) {
    const size_t total = R * p;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t r = idx / p;
        const size_t j = idx % p;
        const uint16_t* rp = rot + (r * p + j) * 4;   // [[rm00, rm01], [rm10, rm11]] row-major
        const float rm00 = d_bf2f(rp[0]);
        const float rm01 = d_bf2f(rp[1]);
        const float rm10 = d_bf2f(rp[2]);
        const float rm11 = d_bf2f(rp[3]);
        const float f = d_bf2f(x[r * D + j]);
        const float s = d_bf2f(x[r * D + p + j]);
        // PRODUCTION semantics (model.py apply_rotary_emb in_training ref, derived via
        // reshape(2,-1)/movedim(-2,-1)/unsqueeze(-2) + rm[...,0]*t[...,0] + rm[...,1]*t[...,1]
        // + movedim(-1,-2)): out0 = rm00*x0 + rm01*x1 ; out1 = rm10*x0 + rm11*x1
        // each product rounded to bf16, then one bf16 add (torch bf16 elementwise semantics)
        const float o0 = d_rne(d_rne(rm00 * f) + d_rne(rm01 * s));
        const float o1 = d_rne(d_rne(rm10 * f) + d_rne(rm11 * s));
        out[r * D + j] = d_f2bf(o0);
        out[r * D + p + j] = d_f2bf(o1);
    }
}

void rope_split_half_bf16_gpu(const uint16_t* x, const uint16_t* rot, uint16_t* out,
                              size_t rows, size_t D) {
    const size_t p = D / 2;
    const size_t total = rows * p;
    k_rope_split_half<<<(unsigned)((total + 255) / 256), 256>>>(x, rot, out, rows, D, p);
}

// ---- attention helpers ----

__global__ void k_softmax_scale_bf16out(const float* __restrict__ S, uint16_t* __restrict__ P,
                                        size_t cols, float scale) {
    const size_t row = blockIdx.x;
    const float* sr = S + row * cols;
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nw = ((int)blockDim.x + 31) >> 5;

    float m = -3.4e38f;
    for (size_t i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, sr[i] * scale);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (wid == 0) {
        m = (lane < nw) ? red[lane] : -3.4e38f;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[0] = m;
    }
    __syncthreads();
    const float rowmax = red[0];

    float sum = 0.f;
    for (size_t i = threadIdx.x; i < cols; i += blockDim.x) sum += expf(sr[i] * scale - rowmax);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nw) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) red[0] = sum;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];

    uint16_t* pr = P + row * cols;
    for (size_t i = threadIdx.x; i < cols; i += blockDim.x)
        pr[i] = d_f2bf(expf(sr[i] * scale - rowmax) * inv);
}

void softmax_scale_bf16out_gpu(const float* S, uint16_t* P, size_t rows, size_t cols, float scale) {
    k_softmax_scale_bf16out<<<(unsigned)rows, 256>>>(S, P, cols, scale);
}

__global__ void k_gather_head(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                              size_t T, size_t HD, size_t D, size_t h) {
    const size_t total = T * D;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const size_t t = i / D, j = i % D;
        out[i] = x[t * HD + h * D + j];
    }
}
void gather_head_bf16_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t H, size_t D, size_t h) {
    const size_t total = T * D;
    k_gather_head<<<(unsigned)((total + 255) / 256), 256>>>(x, out, T, H * D, D, h);
}

__global__ void k_scatter_head_f32(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                   size_t T, size_t HD, size_t D, size_t h) {
    const size_t total = T * D;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const size_t t = i / D, j = i % D;
        dst[t * HD + h * D + j] = d_f2bf(src[i]);
    }
}
void scatter_head_f32_gpu(const float* src, uint16_t* dst, size_t T, size_t H, size_t D, size_t h) {
    const size_t total = T * D;
    k_scatter_head_f32<<<(unsigned)((total + 255) / 256), 256>>>(src, dst, T, H * D, D, h);
}

// ---- dit_block support kernels (Step 5b assembly) ----

__global__ void k_gelu_tanh(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = d_bf2f(x[i]);
        const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        out[i] = d_f2bf(0.5f * v * (1.0f + tanhf(inner)));
    }
}
void gelu_tanh_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n) {
    k_gelu_tanh<<<(unsigned)((n + 255) / 256), 256>>>(x, out, n);
}

__global__ void k_ctx_modulate(const uint16_t* __restrict__ base, const uint16_t* __restrict__ scale,
                               const uint16_t* __restrict__ shift, uint16_t* __restrict__ out, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float t1 = d_rne(1.0f + d_bf2f(scale[i]));   // bf16(1+scale)
        const float t2 = d_rne(d_bf2f(base[i]) * t1);      // bf16(base*t1)
        out[i] = d_f2bf(t2 + d_bf2f(shift[i]));            // bf16(t2+shift) — d_f2bf, NOT d_rne (float->u16 truncation bug)
    }
}
void ctx_modulate_bf16_gpu(const uint16_t* base, const uint16_t* scale, const uint16_t* shift,
                           uint16_t* out, size_t n) {
    k_ctx_modulate<<<(unsigned)((n + 255) / 256), 256>>>(base, scale, shift, out, n);
}

__global__ void k_gated_res_add(uint16_t* __restrict__ x, const uint16_t* __restrict__ y,
                                const uint16_t* __restrict__ gate, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = __fadd_rn(d_bf2f(x[i]), __fmul_rn(d_bf2f(y[i]), d_bf2f(gate[i])));
        x[i] = d_f2bf(v);
    }
}
void gated_residual_add_bf16_gpu(uint16_t* x, const uint16_t* y, const uint16_t* gate, size_t n) {
    k_gated_res_add<<<(unsigned)((n + 255) / 256), 256>>>(x, y, gate, n);
}

__global__ void k_res_add(uint16_t* __restrict__ x, const uint16_t* __restrict__ y, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        x[i] = d_f2bf(__fadd_rn(d_bf2f(x[i]), d_bf2f(y[i])));
    }
}
void residual_add_bf16_gpu(uint16_t* x, const uint16_t* y, size_t n) {
    k_res_add<<<(unsigned)((n + 255) / 256), 256>>>(x, y, n);
}

__global__ void k_attn_gate_mul(uint16_t* __restrict__ out, const uint16_t* __restrict__ gate,
                                size_t T, size_t H, size_t D) {
    const size_t n = T * H * D;
    const size_t HD = H * D;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t t = i / HD;
        const size_t h = (i % HD) / D;
        const float g = d_bf2f(gate[t * H + h]);
        out[i] = d_f2bf(d_bf2f(out[i]) * g);
    }
}
void attn_gate_mul_bf16_gpu(uint16_t* out, const uint16_t* gate, size_t T, size_t H, size_t D) {
    k_attn_gate_mul<<<(unsigned)((T * H * D + 255) / 256), 256>>>(out, gate, T, H, D);
}

__global__ void k_elem_mul(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                           uint16_t* __restrict__ out, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = d_f2bf(d_bf2f(a[i]) * d_bf2f(b[i]));
}
void elem_mul_bf16_gpu(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    k_elem_mul<<<(unsigned)((n + 255) / 256), 256>>>(a, b, out, n);
}

// ---- Step 5c scheduler kernels ----
__global__ void k_sinusoidal(const float* __restrict__ t, uint16_t* __restrict__ out, size_t N,
                             float neg_ln) {
    const size_t n = N * 128;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t nn = i / 128, j = i % 128;
        float ex = neg_ln * (float)j;
        ex = ex / 128.0f;
        const float v = t[nn] * expf(ex);
        out[nn * 256 + j] = d_f2bf(cosf(v));
        out[nn * 256 + 128 + j] = d_f2bf(sinf(v));
    }
}
void sinusoidal_bf16_gpu(const float* t, uint16_t* out, size_t N) {
    // neg_ln computed on HOST (same libm as python's -math.log(10000)); device log could differ.
    const float neg_ln = (float)(-std::log(10000.0));
    const size_t n = N * 128;
    k_sinusoidal<<<(unsigned)((n + 255) / 256), 256>>>(t, out, N, neg_ln);
}

__global__ void k_silu(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = d_bf2f(x[i]);
        const float s = 1.0f / (1.0f + expf(-v));
        out[i] = d_f2bf(v * s);
    }
}
void silu_bf16_gpu(const uint16_t* x, uint16_t* out, size_t n) {
    k_silu<<<(unsigned)((n + 255) / 256), 256>>>(x, out, n);
}

__global__ void k_ada_expand(const uint16_t* __restrict__ emb, const uint16_t* __restrict__ table,
                             uint16_t* __restrict__ out, size_t C, size_t E, size_t dim,
                             size_t tbl_rows, size_t emb_rows, size_t ppf, size_t T) {
    const size_t n = T * dim;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t feat = emb_rows * dim;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t t = i / dim, d = i % dim;
        const float tv = d_bf2f(table[C * dim + d]);   // (rows, dim) row-major raw layout
        const float ev = d_bf2f(emb[(t / ppf) * feat + E * dim + d]);
        out[i] = d_f2bf(tv + ev);
    }
}
void ada_expand_bf16_gpu(const uint16_t* emb, const uint16_t* table, uint16_t* out,
                         size_t C, size_t E, size_t dim, size_t tbl_rows, size_t emb_rows,
                         size_t ppf, size_t T) {
    const size_t n = T * dim;
    k_ada_expand<<<(unsigned)((n + 255) / 256), 256>>>(emb, table, out, C, E, dim, tbl_rows, emb_rows, ppf, T);
}

__global__ void k_pe_build(const float* __restrict__ freqs, uint16_t* __restrict__ out,
                           size_t N, size_t F_real, size_t H, size_t pad) {
    const size_t p = (F_real + pad) / H;
    const size_t n = N * H * p;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t j = i % p;
        const size_t rh = i / p;            // row = s*H + h
        const size_t s = rh / H;
        const size_t k = (rh % H) * p + j;  // position in padded freq axis
        float c, sn;
        if (k < pad) {
            c = 1.0f; sn = 0.0f;            // identity pad pairs (front of the freq axis)
        } else {
            const float fr = freqs[s * F_real + (k - pad)];
            c = cosf(fr); sn = sinf(fr);
        }
        uint16_t* o = out + i * 4;
        o[0] = d_f2bf(c);
        o[1] = d_f2bf(-sn);
        o[2] = d_f2bf(sn);
        o[3] = d_f2bf(c);
    }
}
void pe_build_bf16_gpu(const float* freqs, uint16_t* out, size_t N, size_t F_real, size_t H, size_t pad) {
    const size_t n = N * H * ((F_real + pad) / H);
    k_pe_build<<<(unsigned)((n + 255) / 256), 256>>>(freqs, out, N, F_real, H, pad);
}

// ---------------- Step 6: video VAE kernels ------------------------------------

__global__ void k_im2col_k3(const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
                            size_t T, size_t H, size_t W, size_t C, size_t t0, size_t tcount) {
    const size_t K27C = 27 * C;
    const size_t total = tcount * H * W * K27C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t k = idx % K27C;
        const size_t m = idx / K27C;
        const size_t hw = m % (H * W);
        const size_t t = t0 + m / (H * W);
        const size_t h = hw / W;
        const size_t w = hw % W;
        const size_t c = k / 27;
        const size_t r = k % 27;           // r = dt*9 + dh*3 + dw
        const int dt = (int)(r / 9), dh = (int)((r / 3) % 3), dw = (int)(r % 3);
        int tt = (int)t + dt - 1;          // temporal: replicate edge frames
        tt = tt < 0 ? 0 : (tt >= (int)T ? (int)T - 1 : tt);
        const int hh = (int)h + dh - 1;    // spatial: zero pad
        const int ww = (int)w + dw - 1;
        uint16_t v = 0;
        if (hh >= 0 && hh < (int)H && ww >= 0 && ww < (int)W)
            v = x[((tt * H + hh) * W + ww) * C + c];
        col[m * K27C + k] = v;
    }
}

void im2col_conv3d_k3_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C,
                             size_t t0, size_t tcount) {
    const size_t total = tcount * H * W * 27 * C;
    const int blocks = (int)((total + 255) / 256);
    k_im2col_k3<<<blocks < 65535 ? blocks : 65535, 256>>>(x, col, T, H, W, C, t0, tcount);
}

// ------------------------------------------------- VAE ENCODE (I2V) ----------
// Causal im2col: taps look at (t-2, t-1, t); the past is filled by replicating the
// FIRST frame (CausalConv3d parity: pieces=[f0,f0,x...] then k3 conv, no future pad).
__global__ void k_im2col_k3_causal(const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
                                   size_t T, size_t H, size_t W, size_t C, size_t t0, size_t tcount) {
    const size_t K27C = 27 * C;
    const size_t total = tcount * H * W * K27C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t k = idx % K27C;
        const size_t m = idx / K27C;
        const size_t hw = m % (H * W);
        const size_t t = t0 + m / (H * W);
        const size_t h = hw / W;
        const size_t w = hw % W;
        const size_t c = k / 27;
        const size_t r = k % 27;           // r = dt*9 + dh*3 + dw
        const int dt = (int)(r / 9), dh = (int)((r / 3) % 3), dw = (int)(r % 3);
        int tt = (int)t + dt - 2;          // causal: window (t-2, t-1, t)
        tt = tt < 0 ? 0 : tt;              // replicate FIRST frame into the past
        const int hh = (int)h + dh - 1;    // spatial: zero pad
        const int ww = (int)w + dw - 1;
        uint16_t v = 0;
        if (hh >= 0 && hh < (int)H && ww >= 0 && ww < (int)W)
            v = x[((tt * H + hh) * W + ww) * C + c];
        col[m * K27C + k] = v;
    }
}

void im2col_conv3d_k3_causal_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C,
                                    size_t t0, size_t tcount) {
    const size_t total = tcount * H * W * 27 * C;
    const int blocks = (int)((total + 255) / 256);
    k_im2col_k3_causal<<<blocks < 65535 ? blocks : 65535, 256>>>(x, col, T, H, W, C, t0, tcount);
}

// patchify 4x4 (encoder front end): x PL [H,W,3] -> out PL [H/4,W/4,48].
// rearrange "b c (h q) (w r) -> b (c r q) h w":  ch = c*16 + r*4 + q
// (r = column offset inside the patch, q = row offset).
__global__ void k_patchify4(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t H, size_t W) {
    const size_t Hp = H / 4, Wp = W / 4;
    const size_t total = Hp * Wp * 48;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t ch = idx % 48;
        const size_t pw = (idx / 48) % Wp;
        const size_t ph = idx / (48 * Wp);
        const size_t c = ch / 16, r = (ch / 4) % 4, q = ch % 4;
        out[idx] = x[(((ph * 4 + q) * W) + (pw * 4 + r)) * 3 + c];
    }
}

void patchify4_pl_gpu(const uint16_t* x, uint16_t* out, size_t H, size_t W) {
    const size_t total = (H / 4) * (W / 4) * 48;
    const int blocks = (int)((total + 255) / 256);
    k_patchify4<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, H, W);
}

// SpaceToDepthDownsample (single chunk): out[to,ho,wo,k] =
//     mean_G( fold(x)[k*G .. k*G+G-1] )  +  fold(conv_y)[k]
// fold index f = ((c*p1 + ti)*p2 + hi)*p3 + wi  ->  t=to*p1+ti, h=ho*p2+hi, w=wo*p3+wi.
// conv branch: k = cc*P + ti*(p2*p3) + hi*p3 + wi over conv_y (Cconv channels).
// Rounding matches torch: mean -> bf16 store, conv output already bf16, add -> bf16.
__global__ void k_s2d_down(const uint16_t* __restrict__ x, const uint16_t* __restrict__ conv_y,
                           uint16_t* __restrict__ out, size_t T, size_t H, size_t W,
                           size_t Cin, size_t Cconv, int p1, int p2, int p3, size_t G) {
    const size_t To = T / (size_t)p1, Ho = H / (size_t)p2, Wo = W / (size_t)p3;
    const size_t P = (size_t)p1 * p2 * p3;
    const size_t Cout = Cconv * P;
    const size_t p2p3 = (size_t)p2 * p3;
    const size_t total = To * Ho * Wo * Cout;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t k = idx % Cout;
        const size_t wo = (idx / Cout) % Wo;
        const size_t ho = (idx / Cout / Wo) % Ho;
        const size_t to = idx / (Cout * Ho * Wo);
        float acc = 0.f;
        for (size_t g = 0; g < G; ++g) {
            const size_t f = k * G + g;
            const size_t c = f / P;
            const size_t rem = f % P;
            const size_t ti = rem / p2p3;
            const size_t rem2 = rem % p2p3;
            const size_t hi = rem2 / p3;
            const size_t wi = rem2 % p3;
            const size_t t = to * p1 + ti, h = ho * p2 + hi, w = wo * p3 + wi;
            acc += d_bf2f(x[((t * H + h) * W + w) * Cin + c]);
        }
        acc = d_bf2f(d_f2bf(acc / (float)G));       // torch mean stores bf16
        const size_t cc = k / P;
        const size_t rem = k % P;
        const size_t ti = rem / p2p3;
        const size_t rem2 = rem % p2p3;
        const size_t hi = rem2 / p3;
        const size_t wi = rem2 % p3;
        const size_t t = to * p1 + ti, h = ho * p2 + hi, w = wo * p3 + wi;
        acc += d_bf2f(conv_y[((t * H + h) * W + w) * Cconv + cc]);
        out[idx] = d_f2bf(acc);
    }
}

void s2d_down_pl_gpu(const uint16_t* x, const uint16_t* conv_y, uint16_t* out,
                     size_t T, size_t H, size_t W, size_t Cin, size_t Cconv,
                     int p1, int p2, int p3, size_t G) {
    const size_t total = (T / (size_t)p1) * (H / (size_t)p2) * (W / (size_t)p3)
                       * Cconv * (size_t)(p1 * p2 * p3);
    const int blocks = (int)((total + 255) / 256);
    k_s2d_down<<<blocks < 65535 ? blocks : 65535, 256>>>(x, conv_y, out, T, H, W, Cin, Cconv, p1, p2, p3, G);
}

// Encoder tail: PL [T,H,W,129] (raw conv_out) -> normalized CT [1,128,T,H,W] bf16 bits.
// normalize: (x - mean[c]) / std[c] in f32, single bf16 rounding.
__global__ void k_norm_pl_ct129(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                                const uint16_t* __restrict__ dmean, const uint16_t* __restrict__ dstd,
                                size_t T, size_t H, size_t W) {
    const size_t HW = H * W;
    const size_t total = 128 * T * HW;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t c = idx % 128;
        const size_t hw = (idx / 128) % HW;
        const size_t t = idx / (128 * HW);
        const float v = d_bf2f(x[(t * HW + hw) * 129 + c]);
        const float m = d_bf2f(dmean[c]);
        const float s = d_bf2f(dstd[c]);
        out[(c * T + t) * HW + hw] = d_f2bf((v - m) / s);
    }
}

void normalize_pl_ct129_gpu(const uint16_t* x, uint16_t* out_ct, const uint16_t* dmean, const uint16_t* dstd,
                            size_t T, size_t H, size_t W) {
    const size_t total = 128 * T * H * W;
    const int blocks = (int)((total + 255) / 256);
    k_norm_pl_ct129<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out_ct, dmean, dstd, T, H, W);
}

// ------------------------------------------------- Step 8a: upscaler ops -------

// Block reduction of TWO values at once (one barrier pair; avoids the d_block_sum
// reuse race when a kernel needs both sum and sum-of-squares, e.g. GroupNorm).
__device__ __forceinline__ void d_block_sum2(float& a, float& b) {
    __shared__ float ra[32], rb[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, o);
        b += __shfl_down_sync(0xffffffffu, b, o);
    }
    if (lane == 0) { ra[wid] = a; rb[wid] = b; }
    __syncthreads();
    const int nw = ((int)blockDim.x + 31) >> 5;
    if (wid == 0) {
        a = (lane < nw) ? ra[lane] : 0.f;
        b = (lane < nw) ? rb[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, o);
            b += __shfl_down_sync(0xffffffffu, b, o);
        }
        if (lane == 0) { ra[0] = a; rb[0] = b; }
    }
    __syncthreads();
    a = ra[0]; b = rb[0];
}

// GroupNorm (affine) on position-last x [N, C] (N = T*H*W positions), G groups of
// C/G channels; one block per group. torch F.group_norm parity: biased variance,
// eps inside rsqrt, f32-through, single bf16 rounding at the store.
__global__ void k_groupnorm(const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight,
                            const uint16_t* __restrict__ bias, uint16_t* __restrict__ out,
                            size_t N, size_t C, int G, float eps) {
    const int g = blockIdx.x;
    const size_t Cg = C / (size_t)G;
    const size_t base_c = (size_t)g * Cg;
    const size_t count = Cg * N;
    float s = 0.f, ss = 0.f;
    for (size_t e = threadIdx.x; e < count; e += blockDim.x) {
        const size_t pos = e / Cg, ci = e % Cg;
        const float v = d_bf2f(x[pos * C + base_c + ci]);
        s += v;
        ss = fmaf(v, v, ss);
    }
    d_block_sum2(s, ss);
    const float mean = s / (float)count;
    const float var = fmaxf(ss / (float)count - mean * mean, 0.f);
    const float rstd = rsqrtf(var + eps);
    for (size_t e = threadIdx.x; e < count; e += blockDim.x) {
        const size_t pos = e / Cg, ci = e % Cg;
        const size_t gi = pos * C + base_c + ci;
        const float v = d_bf2f(x[gi]);
        const float w = d_bf2f(weight[base_c + ci]);
        const float b = d_bf2f(bias[base_c + ci]);
        out[gi] = d_f2bf(w * ((v - mean) * rstd) + b);
    }
}

void groupnorm_bf16_gpu(const uint16_t* x, const uint16_t* weight, const uint16_t* bias,
                        uint16_t* out, size_t N, size_t C, int G, float eps) {
    k_groupnorm<<<(unsigned)G, 256>>>(x, weight, bias, out, N, C, G, eps);
}

// im2col for Conv2d k3 pad1 on position-last x [T,H,W,C] (per-frame, spatial zero pad):
// col [T*H*W, 9*C], k = c*9 + (kh*3+kw) — matches the (out,in,kh,kw) row-major weight.
__global__ void k_im2col2d_k3(const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
                              size_t T, size_t H, size_t W, size_t C) {
    const size_t K9C = 9 * C;
    const size_t total = T * H * W * K9C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t k = idx % K9C;
        const size_t m = idx / K9C;              // m = t*(H*W) + h*W + w
        const size_t hw = m % (H * W);
        const size_t t = m / (H * W);
        const size_t h = hw / W;
        const size_t w = hw % W;
        const size_t c = k / 9;
        const size_t r = k % 9;                  // r = kh*3 + kw
        const int kh = (int)(r / 3), kw = (int)(r % 3);
        const int hh = (int)h + kh - 1;          // zero pad
        const int ww = (int)w + kw - 1;
        uint16_t v = 0;
        if (hh >= 0 && hh < (int)H && ww >= 0 && ww < (int)W)
            v = x[((t * H + hh) * W + ww) * C + c];
        col[m * K9C + k] = v;
    }
}

void im2col2d_k3_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C) {
    const size_t total = T * H * W * 9 * C;
    const int blocks = (int)((total + 255) / 256);
    k_im2col2d_k3<<<blocks < 65535 ? blocks : 65535, 256>>>(x, col, T, H, W, C);
}

// Conv3d k3 im2col with ZERO temporal padding (torch Conv3d(padding=1) parity). The VAE's
// im2col_conv3d_k3_pl_gpu uses temporal replicate-edge (causal); the latent upscaler's plain
// Conv3d needs zero padding on all dims. Same k = c*27 + (dt*9+dh*3+dw) layout.
__global__ void k_im2col_k3_zt(const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
                               size_t T, size_t H, size_t W, size_t C, size_t t0, size_t tcount) {
    const size_t K27C = 27 * C;
    const size_t total = tcount * H * W * K27C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t k = idx % K27C;
        const size_t m = idx / K27C;
        const size_t hw = m % (H * W);
        const size_t t = t0 + m / (H * W);
        const size_t h = hw / W;
        const size_t w = hw % W;
        const size_t c = k / 27;
        const size_t r = k % 27;           // r = dt*9 + dh*3 + dw
        const int dt = (int)(r / 9), dh = (int)((r / 3) % 3), dw = (int)(r % 3);
        const int tt = (int)t + dt - 1;    // temporal: ZERO pad
        const int hh = (int)h + dh - 1;    // spatial: zero pad
        const int ww = (int)w + dw - 1;
        uint16_t v = 0;
        if (tt >= 0 && tt < (int)T && hh >= 0 && hh < (int)H && ww >= 0 && ww < (int)W)
            v = x[((tt * H + hh) * W + ww) * C + c];
        col[m * K27C + k] = v;
    }
}

void im2col_conv3d_k3_zt_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t H, size_t W, size_t C,
                                size_t t0, size_t tcount) {
    const size_t total = tcount * H * W * 27 * C;
    const int blocks = (int)((total + 255) / 256);
    k_im2col_k3_zt<<<blocks < 65535 ? blocks : 65535, 256>>>(x, col, T, H, W, C, t0, tcount);
}

__global__ void k_unpatchify4(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                              size_t T, size_t H, size_t W) {
    // production unpatchify (p=1,q=4,r=4): out(to,ho,wo,c) = x(to, ho/4, wo/4, 16c+4*(wo%4)+(ho%4))
    const size_t Ho = 4 * H, Wo = 4 * W;
    const size_t total = T * Ho * Wo * 3;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        size_t k = idx;
        const size_t c = k % 3; k /= 3;
        const size_t wo = k % Wo; k /= Wo;
        const size_t ho = k % Ho; k /= Ho;
        const size_t to = k;
        const size_t h = ho / 4, w = wo / 4;
        const size_t o = 16 * c + 4 * (wo % 4) + (ho % 4);
        out[idx] = x[((to * H + h) * W + w) * 48 + o];
    }
}

void unpatchify4_pl_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t H, size_t W) {
    const size_t total = T * 4 * H * 4 * W * 3;
    const int blocks = (int)((total + 255) / 256);
    k_unpatchify4<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, T, H, W);
}

__global__ void k_unnormalize(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t n,
                              size_t C, const uint16_t* __restrict__ stdm,
                              const uint16_t* __restrict__ meanm) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t c = i % C;
        const float t1 = d_bf2f(d_f2bf(d_bf2f(x[i]) * d_bf2f(stdm[c])));
        out[i] = d_f2bf(t1 + d_bf2f(meanm[c]));
    }
}

void unnormalize_pl_gpu(const uint16_t* x, uint16_t* out, size_t n, size_t C,
                        const uint16_t* std_means, const uint16_t* mean_means) {
    const int blocks = (int)((n + 255) / 256);
    k_unnormalize<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, n, C, std_means, mean_means);
}

// ---------------------------------------------------------------------------
// 8c-2: per-channel normalize/un_normalize for the CT layout [C,T,H,W] flat
// (channel first). The production upscaler node wrapper applies the video
// VAE's PerChannelStatistics on the CT latent (nodes_lt_upsampler.py):
//   un_normalize(x) = (x * std.to(x)) + mean.to(x)   (bf16 stats, 2 roundings)
//   normalize(x)    = (x - mean.to(x)) / std.to(x)   (bf16 stats, 2 roundings)
// (causal_video_autoencoder.py:1145-1149). Channel index for flat CT position
// i: c = (i / (T*H*W)) % C. kernels.cu is compiled with --use_fast_math, so
// the division uses __fdiv_rn (IEEE RN) to match torch bit-for-bit.
// ---------------------------------------------------------------------------
__global__ void k_normalize_ct(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t n,
                               size_t C, size_t THW, const uint16_t* __restrict__ stdm,
                               const uint16_t* __restrict__ meanm) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t c = (i / THW) % C;
        const float t1 = d_f2bf(d_bf2f(x[i]) - d_bf2f(meanm[c]));
        out[i] = d_f2bf(__fdiv_rn(d_bf2f(t1), d_bf2f(stdm[c])));
    }
}

void normalize_ct_gpu(const uint16_t* x, uint16_t* out, size_t n, size_t C, size_t THW,
                      const uint16_t* std_means, const uint16_t* mean_means) {
    const int blocks = (int)((n + 255) / 256);
    k_normalize_ct<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, n, C, THW, std_means, mean_means);
}

__global__ void k_unnormalize_ct(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, size_t n,
                                 size_t C, size_t THW, const uint16_t* __restrict__ stdm,
                                 const uint16_t* __restrict__ meanm) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t c = (i / THW) % C;
        const float t1 = d_bf2f(d_f2bf(d_bf2f(x[i]) * d_bf2f(stdm[c])));
        out[i] = d_f2bf(t1 + d_bf2f(meanm[c]));
    }
}

void unnormalize_ct_gpu(const uint16_t* x, uint16_t* out, size_t n, size_t C, size_t THW,
                        const uint16_t* std_means, const uint16_t* mean_means) {
    const int blocks = (int)((n + 255) / 256);
    k_unnormalize_ct<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, n, C, THW, std_means, mean_means);
}

// ---------------------------------------------------------------------------
// 8c-3: tiled video-VAE decode blend (comfy.utils.tiled_scale_multidim). Two
// W-overlapping decoded tiles -> one f32 output. For output column w:
//   w <  seam        : out = t1[w]                       (mask1=1, mask2=0)
//   seam <= w < W1   : overlap; mask1=(W1-w)/feather, mask2=(w-seam+1)/feather
//   w >= W1          : out = t2[w-seam]                  (mask1=0, mask2=1)
// where seam = W1 - feather. f32 accumulate with IEEE mul/add/div to mirror the
// production tiler (its output tensor is f32; tiles are bf16).
// ---------------------------------------------------------------------------
__global__ void k_tile_blend_w(const uint16_t* __restrict__ t1, const uint16_t* __restrict__ t2,
                               float* __restrict__ out, size_t total, size_t Wout, size_t W1,
                               size_t W2, size_t seam, int feather) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const size_t w = i % Wout;
        const size_t rest = i / Wout;
        float v;
        if (w < seam) {
            v = d_bf2f(t1[rest * W1 + w]);
        } else if (w < W1) {
            const size_t w2 = w - seam;
            const float m1 = __fdiv_rn((float)(W1 - w), (float)feather);
            const float m2 = __fdiv_rn((float)(w2 + 1), (float)feather);
            const float a = d_bf2f(t1[rest * W1 + w]);
            const float b = d_bf2f(t2[rest * W2 + w2]);
            v = __fdiv_rn(__fadd_rn(__fmul_rn(a, m1), __fmul_rn(b, m2)), __fadd_rn(m1, m2));
        } else {
            v = d_bf2f(t2[rest * W2 + (w - seam)]);
        }
        out[i] = v;
    }
}

void tile_blend_w_gpu(const uint16_t* t1, const uint16_t* t2, float* out,
                      size_t total, size_t Wout, size_t W1, size_t W2,
                      size_t seam, int feather) {
    const int blocks = (int)((total + 255) / 256);
    k_tile_blend_w<<<blocks < 65535 ? blocks : 65535, 256>>>(t1, t2, out, total, Wout, W1, W2, seam, feather);
}

__global__ void k_pixel_norm(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                             size_t N, size_t C, float eps) {
    const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const uint16_t* xp = x + warp * C;
    uint16_t* op = out + warp * C;
    float acc = 0.f;
    for (size_t i = lane; i < C; i += 32) {
        const float v = d_bf2f(xp[i]);
        acc += d_bf2f(d_f2bf(v * v));     // torch rounds x^2 to bf16 per element
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    acc = __shfl_sync(0xffffffffu, acc, 0);
    // production chain: mean(bf16) -> +eps(bf16) -> sqrt(bf16) -> divide(bf16)
    const float mean = d_bf2f(d_f2bf(acc / (float)C));
    const float s = d_bf2f(d_f2bf(sqrtf(d_bf2f(d_f2bf(mean + eps)))));
    for (size_t i = lane; i < C; i += 32) {
        const float v = d_bf2f(xp[i]);
        op[i] = d_f2bf(v / s);
    }
}

void pixel_norm_pl_gpu(const uint16_t* x, uint16_t* out, size_t N, size_t C, float eps) {
    const size_t warps = N;
    const int blocks = (int)((warps * 32 + 255) / 256);
    k_pixel_norm<<<blocks, 256>>>(x, out, N, C, eps);
}

// ---- audio VAE: 2D causal conv im2col (time-front zero-pad 2, freq zero-pad 1),
//      position-last [T,F,C] -> col [T*F, C*9]; col[(t*F+f), c*9+dt*3+df] = x[t+dt-2, f+df-1, c]
__global__ void k_im2col2d_causal(const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
                                  size_t T, size_t F, size_t C) {
    const size_t total = T * F * C * 9;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t m = i / (C * 9);
        const size_t rem = i % (C * 9);
        const size_t c = rem / 9;
        const size_t k9 = rem % 9;                 // dt*3 + df
        const size_t dt = k9 / 3, df = k9 % 3;
        const size_t t = m / F, f = m % F;
        const int64_t ti = (int64_t)t + (int64_t)dt - 2;   // time front-pad 2
        const int64_t fi = (int64_t)f + (int64_t)df - 1;   // freq pad 1
        float v = 0.f;
        if (ti >= 0 && ti < (int64_t)T && fi >= 0 && fi < (int64_t)F)
            v = d_bf2f(x[((size_t)ti * F + fi) * C + c]);
        col[i] = d_f2bf(v);
    }
}
void im2col2d_causal_pl_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t F, size_t C) {
    const size_t total = T * F * C * 9;
    const int blocks = (int)((total + 255) / 256);
    k_im2col2d_causal<<<blocks < 65535 ? blocks : 65535, 256>>>(x, col, T, F, C);
}

// Audio VAE ENCODE Downsample: stride-2 causal im2col. Downsample pads time FRONT 2 +
// freq RIGHT 1 (HEIGHT causality), then Conv2d k3 s2 on BOTH axes. Output positions
// T_out=(T-1)/2+1, F_out=(F-2)/2+1. Same k-order as the stride-1 kernel (c*9+dt*3+df):
//   col[(t_out*F_out+f_out), c*9+dt*3+df] = x[2*t_out+dt-2, 2*f_out+df, c]  (0 outside).
// time: ti=2*t_out+dt-2 (front-pad 2). freq: fi=2*f_out+df (right-pad 1 -> fi==F is 0).
__global__ void k_im2col2d_causal_s2(const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
                                     size_t T, size_t F, size_t C, size_t T_out, size_t F_out) {
    const size_t total = T_out * F_out * C * 9;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t m = i / (C * 9);
        const size_t rem = i % (C * 9);
        const size_t c = rem / 9;
        const size_t k9 = rem % 9;                 // dt*3 + df
        const size_t dt = k9 / 3, df = k9 % 3;
        const size_t t_out = m / F_out, f_out = m % F_out;
        const int64_t ti = (int64_t)2 * t_out + (int64_t)dt - 2;   // time front-pad 2, stride 2
        const int64_t fi = (int64_t)2 * f_out + (int64_t)df;        // freq right-pad 1, stride 2
        float v = 0.f;
        if (ti >= 0 && ti < (int64_t)T && fi >= 0 && fi < (int64_t)F)
            v = d_bf2f(x[((size_t)ti * F + fi) * C + c]);
        col[i] = d_f2bf(v);
    }
}
void im2col2d_causal_s2_gpu(const uint16_t* x, uint16_t* col, size_t T, size_t F, size_t C,
                            size_t T_out, size_t F_out) {
    const size_t total = T_out * F_out * C * 9;
    const int blocks = (int)((total + 255) / 256);
    k_im2col2d_causal_s2<<<blocks < 65535 ? blocks : 65535, 256>>>(x, col, T, F, C, T_out, F_out);
}

// nearest x2 upsample, position-last [T,F,C] -> [2T,2F,C]  (out[2t+a,2f+b] = x[t,f])
__global__ void k_nearest_up2d(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                               size_t T, size_t F, size_t C) {
    const size_t total = 2 * T * 2 * F * C;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t c = i % C;
        const size_t tmp = i / C;
        const size_t fo = tmp % (2 * F);
        const size_t to = tmp / (2 * F);
        out[i] = x[((to >> 1) * F + (fo >> 1)) * C + c];
    }
}
void nearest_upsample2d_pl_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t F, size_t C) {
    const size_t total = 2 * T * 2 * F * C;
    const int blocks = (int)((total + 255) / 256);
    k_nearest_up2d<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, T, F, C);
}

// Audio VAE denormalize + transpose: lat CT [C=8,T,F] -> PL [T,F,8] with per-patch-channel
// stats (patch_idx = c*F + f). out[(t*F+f)*8+c] = bf16(bf16(f2b(lat[(c*T+t)*F+f])*f2b(std)) + f2b(mean)).
__global__ void k_denorm_patch_pl(const uint16_t* __restrict__ lat, uint16_t* __restrict__ out,
                                  size_t T, size_t F, const uint16_t* __restrict__ stdm,
                                  const uint16_t* __restrict__ meanm) {
    const size_t total = 8 * T * F;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t c = i % 8;
        const size_t tf = i / 8;
        const size_t f = tf % F;
        const size_t t = tf / F;
        const size_t pidx = c * F + f;
        const uint16_t v = lat[(c * T + t) * F + f];
        const float t1 = d_bf2f(d_f2bf(d_bf2f(v) * d_bf2f(stdm[pidx])));
        out[i] = d_f2bf(t1 + d_bf2f(meanm[pidx]));
    }
}
void denorm_patch_pl_gpu(const uint16_t* lat, uint16_t* out, size_t T, size_t F,
                         const uint16_t* stdm, const uint16_t* meanm) {
    const size_t total = 8 * T * F;
    const int blocks = (int)((total + 255) / 256);
    k_denorm_patch_pl<<<blocks < 65535 ? blocks : 65535, 256>>>(lat, out, T, F, stdm, meanm);
}

// Audio VAE ENCODE tail (fused mode+normalize+transpose): encoder conv_out PL [T,F,16]
// (mean+logvar, double_z) -> normalized latent CT [8,T,F]. mode() = mean = first 8 ch
// (DiagonalGaussian chunk(dim=1)); normalize = (x-mean)/std per patch (pidx=c*F+f),
// per-op bf16 rounding mirroring processor.normalize on bf16 + k_denorm_patch_pl:
//   t1 = bf16(x - mean);  out = bf16(t1 / std)  (IEEE div). Exact inverse of denorm.
__global__ void k_enc_mode_norm_pl_ct(const uint16_t* __restrict__ x_pl, uint16_t* __restrict__ out_ct,
                                      size_t T, size_t F, const uint16_t* __restrict__ stdm,
                                      const uint16_t* __restrict__ meanm) {
    const size_t total = 8 * T * F;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t c = i / (T * F);            // out CT [8,T,F]: i = (c*T+t)*F+f
        const size_t tf = i % (T * F);
        const size_t t = tf / F;
        const size_t f = tf % F;
        const size_t pidx = c * F + f;
        const uint16_t v = x_pl[(t * F + f) * 16 + c];   // mode: channel c (0..7) = mean
        const float xv = d_bf2f(v), mu = d_bf2f(meanm[pidx]), sd = d_bf2f(stdm[pidx]);
        const uint16_t t1 = d_f2bf(xv - mu);             // bf16(x - mean)
        out_ct[i] = d_f2bf(__fdiv_rn(d_bf2f(t1), sd));   // bf16(t1 / std)
    }
}
void enc_mode_norm_pl_ct_gpu(const uint16_t* x_pl, uint16_t* out_ct, size_t T, size_t F,
                             const uint16_t* stdm, const uint16_t* meanm) {
    const size_t total = 8 * T * F;
    const int blocks = (int)((total + 255) / 256);
    k_enc_mode_norm_pl_ct<<<blocks < 65535 ? blocks : 65535, 256>>>(x_pl, out_ct, T, F, stdm, meanm);
}

// ===================== BigVGAN vocoder kernels (channel-first [C,T], bf16, fp32 accum) ====
// conv1d regular (dilated, symmetric zero pad, stride 1, bias): y[co,t]=b[co]+Σ_{ci,ki} x[ci,t+ki*d-pad]*w[co,ci,ki]
// x [Ci,T], w [Co,Ci,k] flat (co*Ci*k+ci*k+ki), b [Co], y [Co,T] (same length).
__global__ void k_conv1d_cf(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                            const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
                            int Co, int Ci, int T, int k, int d, int pad) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)Co * T;
    if (idx >= total) return;
    const int co = (int)(idx / T), t = (int)(idx % T);
    float acc = b ? d_bf2f(b[co]) : 0.f;
    for (int ci = 0; ci < Ci; ++ci) {
        const uint16_t* xr = x + (size_t)ci * T;
        const uint16_t* wr = w + ((size_t)co * Ci + ci) * k;
        for (int ki = 0; ki < k; ++ki) {
            const int tt = t + ki * d - pad;
            if (tt < 0 || tt >= T) continue;
            acc += d_bf2f(xr[tt]) * d_bf2f(wr[ki]);
        }
    }
    y[idx] = d_f2bf(acc);
}
void conv1d_cf_gpu(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y,
                   int Co, int Ci, int T, int k, int d, int pad) {
    const size_t total = (size_t)Co * T;
    const int blocks = (int)((total + 255) / 256);
    k_conv1d_cf<<<blocks < 65535 ? blocks : 65535, 256>>>(x, w, b, y, Co, Ci, T, k, d, pad);
}

// ConvTranspose1d regular (groups=1): w [Ci,Co,k] flat (ci*Co*k+co*k+ki), stride s, pad p, bias [Co].
// Tout=(T-1)*s-2p+k. y[co,o]=b[co]+Σ_{ki: t=(o+p-ki), t%s==0, 0<=t/s<T} Σ_ci x[ci,t]*w[ci,co,ki].
__global__ void k_convT_cf(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                           const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
                           int Ci, int Co, int T, int k, int s, int p) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int Tout = (T - 1) * s - 2 * p + k;
    const size_t total = (size_t)Co * Tout;
    if (idx >= total) return;
    const int co = (int)(idx / Tout), o = (int)(idx % Tout);
    float acc = b ? d_bf2f(b[co]) : 0.f;
    for (int ki = 0; ki < k; ++ki) {
        const int num = o + p - ki;
        if (num < 0 || (num % s) != 0) continue;
        const int t = num / s;
        if (t < 0 || t >= T) continue;
        for (int ci = 0; ci < Ci; ++ci)
            acc += d_bf2f(x[(size_t)ci * T + t]) * d_bf2f(w[((size_t)ci * Co + co) * k + ki]);
    }
    y[idx] = d_f2bf(acc);
}
void convT_cf_gpu(const uint16_t* x, const uint16_t* w, const uint16_t* b, uint16_t* y,
                  int Ci, int Co, int T, int k, int s, int p) {
    const int Tout = (T - 1) * s - 2 * p + k;
    const size_t total = (size_t)Co * Tout;
    const int blocks = (int)((total + 255) / 256);
    k_convT_cf<<<blocks < 65535 ? blocks : 65535, 256>>>(x, w, b, y, Ci, Co, T, k, s, p);
}

// Depthwise ConvT (groups=C, pad 0, scale): UpSample1d. filter [k] SHARED (1,1,k expanded to C).
// y[c,o] = scale * Σ_{ki: t=(o-ki), 0<=t<T} x[c,t]*filter[ki].  Tout=(T-1)*s+k.
__global__ void k_convT_dw(const uint16_t* __restrict__ x, const uint16_t* __restrict__ f,
                           uint16_t* __restrict__ y, int C, int T, int k, int s, float scale) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int Tout = (T - 1) * s + k;
    const size_t total = (size_t)C * Tout;
    if (idx >= total) return;
    const int c = (int)(idx / Tout), o = (int)(idx % Tout);
    float acc = 0.f;
    const uint16_t* xr = x + (size_t)c * T;
    for (int ki = 0; ki < k; ++ki) {
        const int t = o - ki;
        if (t < 0 || (t % s) != 0) continue;
        acc += d_bf2f(xr[t / s]) * d_bf2f(f[ki]);
    }
    y[idx] = d_f2bf(acc * scale);
}
void convT_dw_gpu(const uint16_t* x, const uint16_t* f, uint16_t* y, int C, int T, int k, int s, float scale) {
    const int Tout = (T - 1) * s + k;
    const size_t total = (size_t)C * Tout;
    const int blocks = (int)((total + 255) / 256);
    k_convT_dw<<<blocks < 65535 ? blocks : 65535, 256>>>(x, f, y, C, T, k, s, scale);
}

// Depthwise grouped conv1d (groups=C, pad 0, stride s): LowPassFilter1d. filter [k] SHARED.
// y[c,o] = Σ_{ki} x[c, o*s+ki]*filter[ki].  Tout=(Tin-k)/s+1.
__global__ void k_conv1d_dw(const uint16_t* __restrict__ x, const uint16_t* __restrict__ f,
                            uint16_t* __restrict__ y, int C, int Tin, int k, int s) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int Tout = (Tin - k) / s + 1;
    const size_t total = (size_t)C * Tout;
    if (idx >= total) return;
    const int c = (int)(idx / Tout), o = (int)(idx % Tout);
    float acc = 0.f;
    const uint16_t* xr = x + (size_t)c * Tin;
    for (int ki = 0; ki < k; ++ki)
        acc += d_bf2f(xr[o * s + ki]) * d_bf2f(f[ki]);
    y[idx] = d_f2bf(acc);
}
void conv1d_dw_gpu(const uint16_t* x, const uint16_t* f, uint16_t* y, int C, int Tin, int k, int s) {
    const int Tout = (Tin - k) / s + 1;
    const size_t total = (size_t)C * Tout;
    const int blocks = (int)((total + 255) / 256);
    k_conv1d_dw<<<blocks < 65535 ? blocks : 65535, 256>>>(x, f, y, C, Tin, k, s);
}

// Replicate 1D pad (channel-first [C,T] -> [C, T+L+R]): edges replicate.
__global__ void k_replicate_pad1d(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                  int C, int T, int L, int R) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int Tp = T + L + R;
    const size_t total = (size_t)C * Tp;
    if (idx >= total) return;
    const int c = (int)(idx / Tp), tp = (int)(idx % Tp);
    int t = tp - L;
    if (t < 0) t = 0; else if (t >= T) t = T - 1;
    y[idx] = x[(size_t)c * T + t];
}
void replicate_pad1d_gpu(const uint16_t* x, uint16_t* y, int C, int T, int L, int R) {
    const size_t total = (size_t)C * (T + L + R);
    const int blocks = (int)((total + 255) / 256);
    k_replicate_pad1d<<<blocks < 65535 ? blocks : 65535, 256>>>(x, y, C, T, L, R);
}

// SnakeBeta (channel-first [C,T]): y = x + sin(x*a)^2 / b, a=exp(alpha[c]), b=exp(beta[c]).
__global__ void k_snake_beta(const uint16_t* __restrict__ x, const uint16_t* __restrict__ alpha,
                             const uint16_t* __restrict__ beta, uint16_t* __restrict__ y,
                             int C, int T) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)C * T;
    if (idx >= total) return;
    const int c = (int)(idx / T);
    const float xv = d_bf2f(x[idx]);
    const float a = expf(d_bf2f(alpha[c]));
    const float b = expf(d_bf2f(beta[c]));
    const float sv = sinf(xv * a);
    y[idx] = d_f2bf(xv + (sv * sv) / (b + 1e-9f));
}
void snake_beta_gpu(const uint16_t* x, const uint16_t* alpha, const uint16_t* beta, uint16_t* y, int C, int T) {
    const size_t total = (size_t)C * T;
    const int blocks = (int)((total + 255) / 256);
    k_snake_beta<<<blocks < 65535 ? blocks : 65535, 256>>>(x, alpha, beta, y, C, T);
}

// clamp to [lo,hi] (bf16).
__global__ void k_clamp_bf16(const uint16_t* __restrict__ x, uint16_t* __restrict__ y, size_t n, float lo, float hi) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = d_bf2f(x[i]);
    v = v < lo ? lo : (v > hi ? hi : v);
    y[i] = d_f2bf(v);
}
void clamp_bf16_gpu(const uint16_t* x, uint16_t* y, size_t n, float lo, float hi) {
    const int blocks = (int)((n + 255) / 256);
    k_clamp_bf16<<<blocks < 65535 ? blocks : 65535, 256>>>(x, y, n, lo, hi);
}

// Channel-first time crop: y[c,t] = x[c, t+start], t in [0,Tout). (UpSample1d crop.)
__global__ void k_crop1d_cf(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                            int C, int Tin, int Tout, int start) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)C * Tout;
    if (idx >= total) return;
    const int c = (int)(idx / Tout), t = (int)(idx % Tout);
    y[idx] = x[(size_t)c * Tin + (t + start)];
}
void crop1d_cf_gpu(const uint16_t* x, uint16_t* y, int C, int Tin, int Tout, int start) {
    const size_t total = (size_t)C * Tout;
    const int blocks = (int)((total + 255) / 256);
    k_crop1d_cf<<<blocks < 65535 ? blocks : 65535, 256>>>(x, y, C, Tin, Tout, start);
}

// out = a + b (bf16, elementwise). For resblock averaging accumulate.
__global__ void k_add_bf16(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                           uint16_t* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = d_f2bf(d_bf2f(a[i]) + d_bf2f(b[i]));
}
void add_bf16_gpu(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    const int blocks = (int)((n + 255) / 256);
    k_add_bf16<<<blocks < 65535 ? blocks : 65535, 256>>>(a, b, out, n);
}

// y = x * s (bf16). For resblock /num_kernels average.
__global__ void k_scale_bf16(const uint16_t* __restrict__ x, uint16_t* __restrict__ y, size_t n, float s) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = d_f2bf(d_bf2f(x[i]) * s);
}
void scale_bf16_gpu(const uint16_t* x, uint16_t* y, size_t n, float s) {
    const int blocks = (int)((n + 255) / 256);
    k_scale_bf16<<<blocks < 65535 ? blocks : 65535, 256>>>(x, y, n, s);
}

// ---------------- BWE kernels ----------------

// Causal STFT as strided conv with loaded DFT×Hann bases (in=1, out=n_out, groups=1).
// x [C,T]; basis [n_out, nfft] row-major; y [C, n_out, n_frames]:
//   y[c,f,o] = Σ_k basis[f,k] · xp[c, o*hop+k], xp = zero LEFT pad (left_pad). f32 accum.
__global__ void k_stft_conv(const uint16_t* __restrict__ x, const uint16_t* __restrict__ basis,
                            uint16_t* __restrict__ y, int C, int T, int n_frames,
                            int hop, int nfft, int left_pad, int n_out) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)C * n_out * n_frames;
    if (idx >= total) return;
    const int o = (int)(idx % n_frames);
    const int f = (int)((idx / n_frames) % n_out);
    const int c = (int)(idx / ((size_t)n_frames * n_out));
    float acc = 0.f;
    const uint16_t* xr = x + (size_t)c * T;
    const uint16_t* br = basis + (size_t)f * nfft;
    const int base = o * hop;
    for (int k = 0; k < nfft; ++k) {
        const int t = base + k;
        if (t < left_pad) continue;                 // causal zero left pad
        acc += d_bf2f(br[k]) * d_bf2f(xr[t - left_pad]);
    }
    y[idx] = d_f2bf(acc);
}
void stft_conv_gpu(const uint16_t* x, const uint16_t* basis, uint16_t* y,
                   int C, int T, int n_frames, int hop, int nfft, int left_pad, int n_out) {
    const size_t total = (size_t)C * n_out * n_frames;
    const int blocks = (int)((total + 255) / 256);
    k_stft_conv<<<blocks < 65535 ? blocks : 65535, 256>>>(x, basis, y, C, T, n_frames, hop, nfft, left_pad, n_out);
}

// mag[c,f,o] = sqrt(re²+im²); re=spec[c,f,o], im=spec[c,f+n_freqs,o] (layout [C, 2*n_freqs, F]).
// Per-op bf16 rounding to match torch bf16 elementwise semantics (round after mul/add/sqrt).
__global__ void k_magnitude(const uint16_t* __restrict__ spec, uint16_t* __restrict__ mag,
                            int C, int n_freqs, int n_frames) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)C * n_freqs * n_frames;
    if (idx >= total) return;
    const int o = (int)(idx % n_frames);
    const int f = (int)((idx / n_frames) % n_freqs);
    const int c = (int)(idx / ((size_t)n_frames * n_freqs));
    const size_t row = (size_t)c * (2 * n_freqs) * n_frames;
    const float re = d_bf2f(spec[row + (size_t)f * n_frames + o]);
    const float im = d_bf2f(spec[row + (size_t)(f + n_freqs) * n_frames + o]);
    const float r2 = d_bf2f(d_f2bf(re * re));
    const float i2 = d_bf2f(d_f2bf(im * im));
    const float s  = d_bf2f(d_f2bf(r2 + i2));
    mag[idx] = d_f2bf(sqrtf(s));
}
void magnitude_gpu(const uint16_t* spec, uint16_t* mag, int C, int n_freqs, int n_frames) {
    const size_t total = (size_t)C * n_freqs * n_frames;
    const int blocks = (int)((total + 255) / 256);
    k_magnitude<<<blocks < 65535 ? blocks : 65535, 256>>>(spec, mag, C, n_freqs, n_frames);
}

// out[c,m,o] = log(max(mel, 1e-5)); mel = Σ_f mel_basis[m,f]·mag[c,f,o] (f32 accum -> bf16).
// mag [C, n_freqs, F]; mel_basis [n_mel, n_freqs]; out [C, n_mel, F].
__global__ void k_mel_proj_log(const uint16_t* __restrict__ mag, const uint16_t* __restrict__ basis,
                               uint16_t* __restrict__ out, int C, int n_mel, int n_freqs, int n_frames) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)C * n_mel * n_frames;
    if (idx >= total) return;
    const int o = (int)(idx % n_frames);
    const int m = (int)((idx / n_frames) % n_mel);
    const int c = (int)(idx / ((size_t)n_frames * n_mel));
    float acc = 0.f;
    const uint16_t* mr = mag + (size_t)c * n_freqs * n_frames;
    const uint16_t* br = basis + (size_t)m * n_freqs;
    for (int f = 0; f < n_freqs; ++f)
        acc += d_bf2f(br[f]) * d_bf2f(mr[(size_t)f * n_frames + o]);
    float mel = d_bf2f(d_f2bf(acc));               // matmul output rounds to bf16
    if (mel < 1e-5f) mel = 1e-5f;                  // clamp(min=1e-5)
    out[idx] = d_f2bf(logf(mel));
}
void mel_proj_log_gpu(const uint16_t* mag, const uint16_t* mel_basis, uint16_t* out,
                      int C, int n_mel, int n_freqs, int n_frames) {
    const size_t total = (size_t)C * n_mel * n_frames;
    const int blocks = (int)((total + 255) / 256);
    k_mel_proj_log<<<blocks < 65535 ? blocks : 65535, 256>>>(mag, mel_basis, out, C, n_mel, n_freqs, n_frames);
}

// ---------------- text projection kernels ----------------

// rstd[(b*S+s)*L + l] = rsqrt(mean_d(hidden[b,l,s,d]^2) + 1e-6); mean rounded to bf16
// (torch bf16 mean semantics), rsqrt result rounded to bf16 then held as f32.
// hidden [B, L, S, D] layer-major (L=49 taps). One thread per (b,s,l), serial D-reduction.
__global__ void k_text_rstd(const uint16_t* __restrict__ hidden, float* __restrict__ rstd,
                            int B, int L, int S, int D) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)B * S * L;
    if (idx >= total) return;
    const int l = (int)(idx % L);
    const int s = (int)((idx / L) % S);
    const int b = (int)(idx / ((size_t)L * S));
    const size_t base = (((size_t)b * L + l) * S + s) * D;
    float sum = 0.f;
    for (int d = 0; d < D; ++d) {
        const float v = d_bf2f(hidden[base + d]);
        const float sq = d_bf2f(d_f2bf(v * v));   // x**2 -> bf16 (torch opmath semantics)
        sum += sq;
    }
    const float mean = sum / (float)D;
    const float mean_bf = d_bf2f(d_f2bf(mean));
    rstd[idx] = d_bf2f(d_f2bf(rsqrtf(mean_bf + 1e-6f)));
}
void text_rstd_gpu(const uint16_t* hidden, float* rstd, int B, int L, int S, int D) {
    const size_t total = (size_t)B * S * L;
    const int blocks = (int)((total + 255) / 256);
    k_text_rstd<<<blocks < 65535 ? blocks : 65535, 256>>>(hidden, rstd, B, L, S, D);
}

// Aggregate scatter: agg[bs, p] with p = d*L + l (flatten of [D, L] after movedim).
//   nv  = bf16(hidden[b,l,s,d] * rstd[bs,l])            (per-token-per-tap RMS norm)
//   agg_v[bs,p] = bf16(nv * scale_v);  agg_a[bs,p] = bf16(nv * scale_a)
// hidden [B,L,S,D]; rstd [B*S, L] f32; agg_v/agg_a [B*S, D*L]. Grid-stride.
__global__ void k_text_agg_scatter(const uint16_t* __restrict__ hidden, const float* __restrict__ rstd,
                                   uint16_t* __restrict__ agg_v, uint16_t* __restrict__ agg_a,
                                   int B, int L, int S, int D, float scale_v, float scale_a) {
    const size_t DL = (size_t)D * L;
    const size_t total = (size_t)B * S * DL;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x; q < total; q += stride) {
        const size_t bs = q / DL;
        const size_t p = q % DL;
        const int s = (int)(bs % (size_t)S);
        const int b = (int)(bs / (size_t)S);
        const int l = (int)(p % (size_t)L);
        const int d = (int)(p / (size_t)L);
        const size_t hidx = (((size_t)b * L + l) * S + s) * D + d;
        const float r = rstd[bs * L + l];
        const float nv = d_bf2f(d_f2bf(d_bf2f(hidden[hidx]) * r));   // round 1: normalize
        agg_v[q] = d_f2bf(nv * scale_v);                              // round 2: scale
        agg_a[q] = d_f2bf(nv * scale_a);
    }
}
void text_agg_scatter_gpu(const uint16_t* hidden, const float* rstd, uint16_t* agg_v, uint16_t* agg_a,
                          int B, int L, int S, int D, float scale_v, float scale_a) {
    const size_t total = (size_t)B * S * D * L;
    int blocks = (int)((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    k_text_agg_scatter<<<blocks, 256>>>(hidden, rstd, agg_v, agg_a, B, L, S, D, scale_v, scale_a);
}

__global__ void k_d2s_shuffle(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                              size_t T, size_t H, size_t W, size_t Ctot,
                              size_t p1, size_t p2, size_t p3, int drop) {
    const size_t C = Ctot / (p1 * p2 * p3);
    const size_t To = T * p1 - (drop ? 1 : 0);
    const size_t Ho = H * p2, Wo = W * p3;
    const size_t total = To * Ho * Wo * C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        size_t k = idx;
        const size_t c = k % C; k /= C;
        const size_t wo = k % Wo; k /= Wo;
        const size_t ho = k % Ho; k /= Ho;
        const size_t to = k;
        const size_t sf = to + (drop ? 1 : 0);   // shuffled-frame index
        const size_t t = sf / p1, dt = sf % p1;
        const size_t h = ho / p2, dh = ho % p2;
        const size_t w = wo / p3, dw = wo % p3;
        const size_t o = ((c * p1 + dt) * p2 + dh) * p3 + dw;
        out[idx] = x[((t * H + h) * W + w) * Ctot + o];
    }
}

void d2s_shuffle_pl_gpu(const uint16_t* x, uint16_t* out, size_t T, size_t H, size_t W,
                        size_t Ctot, size_t p1, size_t p2, size_t p3, bool drop_first) {
    const size_t To = T * p1 - (drop_first && p1 == 2 ? 1 : 0);
    const size_t total = To * H * p2 * W * p3 * (Ctot / (p1 * p2 * p3));
    const int blocks = (int)((total + 255) / 256);
    k_d2s_shuffle<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, T, H, W, Ctot, p1, p2, p3,
                                                            (drop_first && p1 == 2) ? 1 : 0);
}

__global__ void k_transpose_ct_pl(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                                  size_t C, size_t T, size_t H, size_t W) {
    const size_t total = T * H * W * C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        size_t k = idx;                       // out index PL: ((t*H+h)*W+w)*C + c
        const size_t c = k % C; k /= C;
        const size_t w = k % W; k /= W;
        const size_t h = k % H; k /= H;
        const size_t t = k;
        out[idx] = x[((c * T + t) * H + h) * W + w];
    }
}

void transpose_ct_pl_gpu(const uint16_t* x, uint16_t* out, size_t C, size_t T, size_t H, size_t W) {
    const size_t total = T * H * W * C;
    const int blocks = (int)((total + 255) / 256);
    k_transpose_ct_pl<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, C, T, H, W);
}

__global__ void k_transpose_pl_ct(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                                  size_t C, size_t T, size_t H, size_t W) {
    const size_t total = T * H * W * C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        size_t k = idx;                       // out index CT: ((c*T+t)*H+h)*W + w
        const size_t w = k % W; k /= W;
        const size_t h = k % H; k /= H;
        const size_t t = k % T; k /= T;
        const size_t c = k;
        out[idx] = x[((t * H + h) * W + w) * C + c];
    }
}

void transpose_pl_ct_gpu(const uint16_t* x, uint16_t* out, size_t C, size_t T, size_t H, size_t W) {
    const size_t total = T * H * W * C;
    const int blocks = (int)((total + 255) / 256);
    k_transpose_pl_ct<<<blocks < 65535 ? blocks : 65535, 256>>>(x, out, C, T, H, W);
}

} // namespace ltx_strata