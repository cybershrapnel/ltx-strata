// flux2_dit_gpu.cu — FLUX.2 Klein DiT FORWARD (GPU, S6-2).
//
// GPU mirror of the S3-gated CPU port (flux2_dit.cpp): identical contract
// (latent [128,H,W] + emb [T,7680] + raw sigma -> vpred [N,128] token-major)
// with bf16 activations + f32-accumulate cuBLASLt gemm.
//
// Fidelity decisions (vs the CPU port, which is f32 end-to-end):
//   - CONDITIONING is CPU-exact: temb / global modulation / final adaLN are
//     M=1 gemms on f32-upcast weight slices with the CPU port's exact loop
//     order -> bit-identical vec / mod chunks / ada. All conditioning noise
//     that the CPU port has vs comfy is preserved, none added.
//   - RoPE angles are built HOST-side with the CPU port's fp64 formula
//     (build_pe) -> bit-identical c/s tables; the fused qkv kernel applies
//     interleaved R(+angle) (spy-verified convention) in f32.
//   - Per-head q/k RMSNorm eps = finfo(float32).eps, weights shared [128].
//   - Adaln = affine-free LN(eps 1e-6) * (1+scale) + shift, f32 in-kernel.
//   - Attention: NO mask (oracle-proven), scale 128^-0.5, composed from
//     existing kernels: per-head scores gemm_bt (f32) -> softmax_scale (bf16
//     P) -> PV gemm (f32) -> scatter_head. Joint sequence = cat(txt, img),
//     txt rows first (offset 0), img at T.
//   - bf16 rounding boundaries (vs CPU f32): qkv store, Q/K/V head-major,
//     P, attn_out, each linear store — the same class S6-1 gated at corr
//     >= 0.9999 on real rows.
//
// Weights: plain BF16 zero-copy refs, streamed per-linear through a resident
// 176 MB device ring (max linear = single linear1 [27648,3072] = 170 MB);
// ~7.3 GB/step PCIe at 1024^2 (~1 s), peak VRAM ~1.6 GB incl. activations.

#include "flux2_dit_gpu.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <thread>
#include <vector>

namespace ltx_strata {
namespace {

// ---- constants (identical to flux2_dit.cpp) ----
constexpr int HIDDEN = 3072;
constexpr int HEADS = 24;
constexpr int HEAD_DIM = 128;
constexpr int MLP_H = 9216;
constexpr int SINGLE_MLP_FIRST = 18432;
constexpr int CTX_DIM = 7680;
constexpr int LAT_C = 128;
constexpr int QKV_DIM = 9216;
constexpr double TF = 1000.0;
constexpr double ROPE_THETA = 2000.0;
constexpr float EPS_QK = 1.19209290e-07f;   // finfo(float32).eps
constexpr float ATTN_SCALE = 0.08838834764831845f;   // 1/sqrt(128) — literal: nvcc's CUDA pass sees no constexpr sqrt(float)

// ---- device bf16 helpers (file-local) ----
__device__ __forceinline__ float fd_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ uint16_t fd_f32_to_bf16(float f) {  // RNE
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

#define FG_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "flux2-dit-gpu CUDA err %s @ %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    return false; } } while (0)

// ---- host parallel-for (conditioning gemms) ----
void par_for_g(int n, const std::function<void(int, int)>& f) {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw < 1) hw = 4;
    int nt = (int)std::min<unsigned>(hw, (unsigned)n);
    if (nt <= 1) { f(0, n); return; }
    std::vector<std::thread> ts;
    int chunk = (n + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        int a = t * chunk, b = std::min(n, a + chunk);
        if (a >= b) break;
        ts.emplace_back([&, a, b]() { f(a, b); });
    }
    for (auto& th : ts) th.join();
}

// Y[o] = sum_i X[i]*W[o*I+i] — the CPU port's gemm_nt restricted to M=1,
// same loop order -> bit-identical conditioning vectors.
void gemm_nt1(const float* X, const float* W, float* Y, int O, int I) {
    par_for_g(O, [&](int a, int b) {
        for (int o = a; o < b; o++) {
            const float* wr = W + (size_t)o * I;
            float acc = 0.f;
            for (int i = 0; i < I; i++) acc += X[i] * wr[i];
            Y[o] = acc;
        }
    });
}

// RoPE cos/sin tables [NJ, 64] f32 — the CPU port's build_pe formula exactly
// (fp64 freqs, f32 cos/sin). pair index = axis*16 + p.
void build_fcfs(int T, int H, int W, std::vector<float>& fc, std::vector<float>& fs) {
    const int NJ = T + H * W;
    fc.assign((size_t)NJ * 64, 0.f);
    fs.assign((size_t)NJ * 64, 0.f);
    double omega[4][16];
    for (int ax = 0; ax < 4; ax++)
        for (int p = 0; p < 16; p++) {
            double scale = (double)p * ((32.0 - 2.0) / 32.0) / (double)(16 - 1);
            omega[ax][p] = 1.0 / std::pow(ROPE_THETA, scale);
        }
    for (int n = 0; n < NJ; n++) {
        float pos[4];
        if (n < T) { pos[0] = 0.f; pos[1] = 0.f; pos[2] = 0.f; pos[3] = (float)n; }
        else {
            int m = n - T;
            pos[0] = 0.f; pos[1] = (float)(m / W); pos[2] = (float)(m - (m / W) * W); pos[3] = 0.f;
        }
        for (int ax = 0; ax < 4; ax++)
            for (int p = 0; p < 16; p++) {
                double fr = (double)pos[ax] * omega[ax][p];
                fc[(size_t)n * 64 + ax * 16 + p] = (float)std::cos(fr);
                fs[(size_t)n * 64 + ax * 16 + p] = (float)std::sin(fr);
            }
    }
}

void upcast_bf16_f32(const uint16_t* src, std::vector<float>& dst, size_t n) {
    dst.resize(n);
    par_for_g((int)n, [&](int a, int b) {
        for (size_t i = (size_t)a; i < (size_t)b; i++) dst[i] = bf16_to_f32_host(src[i]);
    });
}

// ---------------------------------------------------------------------------
// adaln: y = (x - mean) * rsqrt(var + 1e-6) * (1 + scale) + shift   (affine-free LN)
// one block per row. x is the F32 residual stream (like the CPU port's f32 x —
// bf16 rounding is confined to branch activations; rounding the accumulating
// stream at every gated add random-walks it and the 4-step chain drifts).
// scale/shift: f32 [3072] (chunk ptrs). Output bf16 (gemm input).
// ---------------------------------------------------------------------------
__global__ void flux2_adaln_kernel(const float* __restrict__ x,
                                   const float* __restrict__ scale,
                                   const float* __restrict__ shift,
                                   uint16_t* __restrict__ y, int rows) {
    const int H = 3072;
    int n = blockIdx.x;
    if (n >= rows) return;
    const float* xr = x + (size_t)n * H;
    uint16_t* yr = y + (size_t)n * H;
    __shared__ float red[64];
    float ls = 0.f, lss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = xr[i];
        ls += v; lss += v * v;
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        ls += __shfl_down_sync(~0u, ls, o);
        lss += __shfl_down_sync(~0u, lss, o);
    }
    if (lane == 0) { red[warp] = ls; red[warp + 32] = lss; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.f, b = 0.f;
        int nw = (int)(blockDim.x >> 5);
        for (int i = 0; i < nw; i++) { a += red[i]; b += red[i + 32]; }
        red[0] = a; red[1] = b;
    }
    __syncthreads();
    float mean = red[0] / H;
    float var = red[1] / H - mean * mean;
    if (var < 0.f) var = 0.f;
    float r = rsqrtf(var + 1e-6f);
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        yr[i] = fd_f32_to_bf16((xr[i] - mean) * r * (1.f + scale[i]) + shift[i]);
}

// ---------------------------------------------------------------------------
// gated residual on the f32 stream: x += gate[u] * add   (u = channel, gate f32
// [3072] row-invariant, add bf16 branch output). f32 accumulate, NO rounding.
// ---------------------------------------------------------------------------
__global__ void flux2_gated_add_kernel(float* __restrict__ x, const uint16_t* __restrict__ add,
                                       const float* __restrict__ gate, size_t n) {
    const int H = 3072;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int u = (int)(i % H);
    x[i] += gate[u] * fd_bf16_to_f32(add[i]);
}

// ---------------------------------------------------------------------------
// fused per-head q/k RMSNorm + interleaved RoPE + head-major scatter (+ v copy).
// Block per (source row, head), 128 threads. qkv [rows, 9216] bf16 layout per
// row: [q(24*128) | k(24*128) | v(24*128)]. Output Q/K/V head-major [24, NJ, 128].
// rope: out[2p] = c*x0 - s*x1; out[2p+1] = s*x0 + c*x1  (R(+angle), spy-verified).
// ---------------------------------------------------------------------------
__global__ void flux2_qkv_norm_rope_kernel(const uint16_t* __restrict__ qkv, int qkv_rows,
                                           const uint16_t* __restrict__ qn,
                                           const uint16_t* __restrict__ kn,
                                           const float* __restrict__ fc,
                                           const float* __restrict__ fs,
                                           int row_offset, int NJ,
                                           uint16_t* __restrict__ Q,
                                           uint16_t* __restrict__ K,
                                           uint16_t* __restrict__ V) {
    const int H = 3072, HD = 128, HEADS = 24, QKV = 9216, PAIRS = 64;
    int blk = blockIdx.x;
    int n = blk / HEADS;
    int h = blk - n * HEADS;
    if (n >= qkv_rows) return;
    int jn = row_offset + n;
    int d = threadIdx.x;                       // 0..127
    const uint16_t* row = qkv + (size_t)n * QKV;
    float qv = fd_bf16_to_f32(row[h * HD + d]);
    float kv = fd_bf16_to_f32(row[H + h * HD + d]);
    float vv = fd_bf16_to_f32(row[2 * H + h * HD + d]);
    // block-reduce ss(q), ss(k) — 128 threads = 4 warps
    float ssq = qv * qv, ssk = kv * kv;
    __shared__ float red[8];
    int lane = d & 31, warp = d >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        ssq += __shfl_down_sync(~0u, ssq, o);
        ssk += __shfl_down_sync(~0u, ssk, o);
    }
    if (lane == 0) { red[warp] = ssq; red[warp + 4] = ssk; }
    __syncthreads();
    __shared__ float s_r[2];
    if (d == 0) {
        s_r[0] = red[0] + red[1] + red[2] + red[3];
        s_r[1] = red[4] + red[5] + red[6] + red[7];
    }
    __syncthreads();
    float rq = rsqrtf(s_r[0] / HD + EPS_QK);
    float rk = rsqrtf(s_r[1] / HD + EPS_QK);
    float qnd = fd_bf16_to_f32(qn[d]);
    float knd = fd_bf16_to_f32(kn[d]);
    __shared__ float sq[HD], sk[HD];
    sq[d] = qv * rq * qnd;
    sk[d] = kv * rk * knd;
    __syncthreads();
    int p = d >> 1;
    float c = fc[(size_t)jn * PAIRS + p];
    float s = fs[(size_t)jn * PAIRS + p];
    float qo, ko;
    if ((d & 1) == 0) { qo = c * sq[d] - s * sq[d + 1]; ko = c * sk[d] - s * sk[d + 1]; }
    else              { qo = s * sq[d - 1] + c * sq[d]; ko = s * sk[d - 1] + c * sk[d]; }
    size_t o = ((size_t)h * NJ + jn) * HD + d;
    Q[o] = fd_f32_to_bf16(qo);
    K[o] = fd_f32_to_bf16(ko);
    V[o] = fd_f32_to_bf16(vv);
}

// ---------------------------------------------------------------------------
// silu_mul_split: out[row*HALF + j] = silu(in[row*STRIDE + j]) * in[row*STRIDE + HALF + j]
// (the mlp_silu of the CPU port: fused linear1/mlp0 produce [*, 2*HALF] rows)
// ---------------------------------------------------------------------------
__global__ void flux2_silu_mul_split_kernel(const uint16_t* __restrict__ in,
                                            uint16_t* __restrict__ out,
                                            size_t n, int stride, int half) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t row = i / half;
    int j = (int)(i % half);
    float g = fd_bf16_to_f32(in[row * stride + j]);
    float u = fd_bf16_to_f32(in[row * stride + half + j]);
    float sg = g / (1.f + expf(-g));
    out[i] = fd_f32_to_bf16(sg * u);
}

// ---- resident weight ring (max linear = single linear1 [27648,3072] = 170 MB) ----
uint16_t* g_ring = nullptr;
size_t g_ring_n = 0;

bool ring_ensure(size_t bytes) {
    if (bytes <= g_ring_n) return false;
    size_t want = std::max(bytes, (size_t)176 * 1024 * 1024);
    if (g_ring) cudaFree(g_ring);
    if (cudaMalloc(&g_ring, want) != cudaSuccess) { g_ring = nullptr; g_ring_n = 0; return true; }
    g_ring_n = want;
    return false;
}

// Stream one [out,in] bf16 weight (or sub-slice) host->ring and gemm
// A(M,K) @ B(N,K)^T + zero bias -> C(M,N) bf16. Returns true on failure.
bool dit_lin_fwd(const uint16_t* w_host, size_t w_n, const uint16_t* A, uint16_t* C,
                 int M, int K, int N, const uint16_t* zero_bias) {
    if (ring_ensure(w_n * 2)) { std::fprintf(stderr, "flux2-dit-gpu: ring alloc failed\n"); return true; }
    cudaMemcpy(g_ring, w_host, w_n * 2, cudaMemcpyHostToDevice);
    KernelStatus ks = gemm_bf16_bias_bf16out_bt(
        (const __nv_bfloat16*)A, (const __nv_bfloat16*)g_ring, zero_bias, C, M, K, N, 0);
    cudaError_t ce = cudaGetLastError();
    if (ks != KernelStatus::OK || ce != cudaSuccess) {
        std::fprintf(stderr, "flux2-dit-gpu lin_fwd FAIL ks=%d M=%d K=%d N=%d cuda=%s\n",
                     (int)ks, M, K, N, cudaGetErrorString(ce));
        return true;
    }
    return false;
}

void launch_silu_mul_split(const uint16_t* in, uint16_t* out, size_t rows, int stride, int half) {
    size_t n = rows * (size_t)half;
    int grid = (int)((n + 255) / 256);
    flux2_silu_mul_split_kernel<<<grid, 256>>>(in, out, n, stride, half);
}

void launch_gated_add(float* x, const uint16_t* add, const float* gate, size_t n) {
    int grid = (int)((n + 255) / 256);
    flux2_gated_add_kernel<<<grid, 256>>>(x, add, gate, n);
}

} // namespace

bool flux2_dit_gpu_available() {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { cached = 0; return false; }
    if (cudaFree(0) != cudaSuccess) { cached = 0; return false; }  // context init
    cached = 1;
    return true;
}

bool flux2_dit_gpu_load(SafetensorsFile& st, Flux2DitGpuWeights& w, std::string* err) {
    int nd = 0, ns = 0;
    for (size_t i = 0; i < st.tensor_count(); ++i) {
        const std::string& nm = st.tensor_info(i).name;
        if (nm.rfind("double_blocks.", 0) == 0) {
            int bi = std::atoi(nm.c_str() + strlen("double_blocks."));
            if (bi + 1 > nd) nd = bi + 1;
        }
        if (nm.rfind("single_blocks.", 0) == 0) {
            int bi = std::atoi(nm.c_str() + strlen("single_blocks."));
            if (bi + 1 > ns) ns = bi + 1;
        }
    }
    if (nd < 1 || ns < 1) { *err = "no blocks found"; return false; }
    w.n_dbl = nd; w.n_sgl = ns;
    w.d_qkv.resize((size_t)nd * 2); w.d_proj.resize((size_t)nd * 2);
    w.d_mlp0.resize((size_t)nd * 2); w.d_mlp2.resize((size_t)nd * 2);
    w.d_qn.resize((size_t)nd * 2); w.d_kn.resize((size_t)nd * 2);
    w.s_lin1.resize((size_t)ns); w.s_lin2.resize((size_t)ns);
    w.s_qn.resize((size_t)ns); w.s_kn.resize((size_t)ns);

    auto add = [&](const std::string& name, const uint16_t*& dst, size_t expect) -> bool {
        const STTensorInfo* t = st.find_tensor(name);
        if (!t) { *err = "missing tensor: " + name; return false; }
        if (t->dtype != STDType::BF16) { *err = name + ": dtype != BF16"; return false; }
        if (t->byte_size != expect * 2) { *err = name + ": numel mismatch"; return false; }
        dst = (const uint16_t*)st.tensor_data(*t);
        return true;
    };
    auto add_lin = [&](const std::string& name, Flux2DitGpuLinear& lin, int eout, int ein) -> bool {
        const uint16_t* p = nullptr;
        if (!add(name, p, (size_t)eout * ein)) return false;
        lin.w = p; lin.out = eout; lin.in = ein;
        return true;
    };
    auto add_up = [&](const std::string& name, std::vector<float>& dst, size_t expect) -> bool {
        const uint16_t* p = nullptr;
        if (!add(name, p, expect)) return false;
        upcast_bf16_f32(p, dst, expect);
        return true;
    };

    if (!add_lin("img_in.weight", w.img_in, HIDDEN, LAT_C)) return false;
    if (!add_lin("txt_in.weight", w.txt_in, HIDDEN, CTX_DIM)) return false;
    if (!add_up("time_in.in_layer.weight", w.t_in_f, (size_t)HIDDEN * 256)) return false;
    if (!add_up("time_in.out_layer.weight", w.t_out_f, (size_t)HIDDEN * HIDDEN)) return false;
    if (!add_up("double_stream_modulation_img.lin.weight", w.mod_img_f, (size_t)6 * HIDDEN * HIDDEN)) return false;
    if (!add_up("double_stream_modulation_txt.lin.weight", w.mod_txt_f, (size_t)6 * HIDDEN * HIDDEN)) return false;
    if (!add_up("single_stream_modulation.lin.weight", w.mod_sgl_f, (size_t)3 * HIDDEN * HIDDEN)) return false;
    if (!add_up("final_layer.adaLN_modulation.1.weight", w.fin_ada_f, (size_t)2 * HIDDEN * HIDDEN)) return false;
    if (!add_lin("final_layer.linear.weight", w.fin_lin, LAT_C, HIDDEN)) return false;

    const char* sn[2] = { "img", "txt" };
    for (int i = 0; i < nd; i++) {
        for (int s = 0; s < 2; s++) {
            char p[128];
            int idx = i * 2 + s;
            std::snprintf(p, sizeof p, "double_blocks.%d.%s_attn.", i, sn[s]);
            std::string a(p);
            if (!add_lin(a + "qkv.weight", w.d_qkv[(size_t)idx], QKV_DIM, HIDDEN)) return false;
            if (!add_lin(a + "proj.weight", w.d_proj[(size_t)idx], HIDDEN, HIDDEN)) return false;
            std::string b(a + "norm.");
            if (!add(b + "query_norm.scale", w.d_qn[(size_t)idx], HEAD_DIM)) return false;
            if (!add(b + "key_norm.scale", w.d_kn[(size_t)idx], HEAD_DIM)) return false;
            std::snprintf(p, sizeof p, "double_blocks.%d.%s_mlp.", i, sn[s]);
            std::string m(p);
            if (!add_lin(m + "0.weight", w.d_mlp0[(size_t)idx], SINGLE_MLP_FIRST, HIDDEN)) return false;
            if (!add_lin(m + "2.weight", w.d_mlp2[(size_t)idx], HIDDEN, MLP_H)) return false;
        }
    }
    for (int i = 0; i < ns; i++) {
        char p[128];
        std::snprintf(p, sizeof p, "single_blocks.%d.", i);
        std::string s(p);
        if (!add_lin(s + "linear1.weight", w.s_lin1[(size_t)i], 9 * HIDDEN, HIDDEN)) return false;
        if (!add_lin(s + "linear2.weight", w.s_lin2[(size_t)i], HIDDEN, 4 * HIDDEN)) return false;
        std::string n2(s + "norm.");
        if (!add(n2 + "query_norm.scale", w.s_qn[(size_t)i], HEAD_DIM)) return false;
        if (!add(n2 + "key_norm.scale", w.s_kn[(size_t)i], HEAD_DIM)) return false;
    }
    return true;
}

bool flux2_dit_gpu_forward(const Flux2DitGpuWeights& w, const float* lat, int H, int W,
                           const float* emb, int T, double sigma, std::vector<float>& vpred) {
    const int N = H * W;
    const int NJ = T + N;
    if (!lat || !emb || N <= 0 || T <= 0 || w.n_dbl <= 0 || w.n_sgl <= 0) return false;

    if (lt_init_workspace(64ull * 1024 * 1024) != KernelStatus::OK) {
        std::fprintf(stderr, "flux2-dit-gpu: lt workspace init failed\n");
        return false;
    }

    // ---- CPU-exact conditioning (bit-identical vs the CPU port) ----
    std::vector<float> temb(256), vec(HIDDEN), vt(HIDDEN), silu_vec(HIDDEN),
        dmod_img((size_t)6 * HIDDEN), dmod_txt((size_t)6 * HIDDEN),
        smod((size_t)3 * HIDDEN), ada((size_t)2 * HIDDEN);
    {
        const float t = (float)(TF * sigma);
        const float lm = -std::log(10000.0f);
        for (int k = 0; k < 128; k++) {
            float e = std::exp(lm * (float)k / 128.0f);
            temb[(size_t)k] = std::cos(t * e);
            temb[128 + k] = std::sin(t * e);
        }
        gemm_nt1(temb.data(), w.t_in_f.data(), vt.data(), HIDDEN, 256);
        for (int i = 0; i < HIDDEN; i++) vec[i] = vt[i] / (1.f + std::exp(-vt[i]));
        gemm_nt1(vec.data(), w.t_out_f.data(), vt.data(), HIDDEN, HIDDEN);
        vec = vt;
        for (int i = 0; i < HIDDEN; i++) silu_vec[i] = vec[i] / (1.f + std::exp(-vec[i]));
        gemm_nt1(silu_vec.data(), w.mod_img_f.data(), dmod_img.data(), 6 * HIDDEN, HIDDEN);
        gemm_nt1(silu_vec.data(), w.mod_txt_f.data(), dmod_txt.data(), 6 * HIDDEN, HIDDEN);
        gemm_nt1(silu_vec.data(), w.mod_sgl_f.data(), smod.data(), 3 * HIDDEN, HIDDEN);
        gemm_nt1(silu_vec.data(), w.fin_ada_f.data(), ada.data(), 2 * HIDDEN, HIDDEN);
    }

    // ---- host prep ----
    std::vector<uint16_t> img_patch((size_t)N * LAT_C);
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            int n = r * W + c;
            for (int ch = 0; ch < LAT_C; ch++)
                img_patch[(size_t)n * LAT_C + ch] =
                    f32_to_bf16_rne(lat[(size_t)ch * H * W + (size_t)r * W + c]);
        }
    std::vector<uint16_t> emb_bf((size_t)T * CTX_DIM);
    for (size_t i = 0; i < emb_bf.size(); i++) emb_bf[i] = f32_to_bf16_rne(emb[i]);
    std::vector<float> fc, fs;
    build_fcfs(T, H, W, fc, fs);
    // packed q/k norm scales (bf16, device-friendly single uploads)
    std::vector<uint16_t> dqn((size_t)w.n_dbl * 2 * HEAD_DIM), dkn((size_t)w.n_dbl * 2 * HEAD_DIM),
        sqn((size_t)w.n_sgl * HEAD_DIM), skn((size_t)w.n_sgl * HEAD_DIM);
    // pack the per-block [128] q/k norm scales elementwise for single device uploads
    for (size_t i = 0; i < (size_t)w.n_dbl * 2; i++)
        for (int d = 0; d < HEAD_DIM; d++) {
            dqn[i * HEAD_DIM + d] = w.d_qn[i][d];
            dkn[i * HEAD_DIM + d] = w.d_kn[i][d];
        }
    for (size_t i = 0; i < (size_t)w.n_sgl; i++)
        for (int d = 0; d < HEAD_DIM; d++) {
            sqn[i * HEAD_DIM + d] = w.s_qn[i][d];
            skn[i * HEAD_DIM + d] = w.s_kn[i][d];
        }

    // ---- device buffers ----
    std::vector<void*> bufs;
    auto alloc = [&](size_t bytes)->void* { void* p = nullptr; if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr; bufs.push_back(p); return p; };
    auto alloc16 = [&](size_t elems)->uint16_t* { return (uint16_t*)alloc(elems * 2); };
    auto allocf = [&](size_t n)->float* { return (float*)alloc(n * 4); };
    auto free_all = [&]() { for (void* p : bufs) if (p) cudaFree(p); };

    uint16_t *img_p = alloc16((size_t)N * LAT_C), *emb_p = alloc16((size_t)T * CTX_DIM);
    float *img = allocf((size_t)N * HIDDEN), *txt = allocf((size_t)T * HIDDEN);   // f32 residual stream
    uint16_t *h_img = alloc16((size_t)N * HIDDEN), *h_txt = alloc16((size_t)T * HIDDEN);
    uint16_t *qkv_img = alloc16((size_t)N * QKV_DIM), *qkv_txt = alloc16((size_t)T * QKV_DIM);
    uint16_t *Q = alloc16((size_t)HEADS * NJ * HEAD_DIM), *K = alloc16((size_t)HEADS * NJ * HEAD_DIM),
             *V = alloc16((size_t)HEADS * NJ * HEAD_DIM);
    float* scores = allocf((size_t)NJ * NJ);
    uint16_t* P = alloc16((size_t)NJ * NJ);
    float* pv = allocf((size_t)NJ * HEAD_DIM);
    uint16_t* attn_out = alloc16((size_t)NJ * HIDDEN);
    uint16_t *proj = alloc16((size_t)N * HIDDEN), *proj_t = alloc16((size_t)T * HIDDEN);
    uint16_t *m0 = alloc16((size_t)N * SINGLE_MLP_FIRST), *ma = alloc16((size_t)N * MLP_H), *m2 = alloc16((size_t)N * HIDDEN);
    uint16_t *m0_t = alloc16((size_t)T * SINGLE_MLP_FIRST), *ma_t = alloc16((size_t)T * MLP_H), *m2_t = alloc16((size_t)T * HIDDEN);
    float* jx = allocf((size_t)NJ * HIDDEN);   // f32 residual stream
    uint16_t *h = alloc16((size_t)NJ * HIDDEN);
    uint16_t *qkv_s = alloc16((size_t)NJ * QKV_DIM), *mlp_in = alloc16((size_t)NJ * SINGLE_MLP_FIRST);
    uint16_t *mlp_act = alloc16((size_t)NJ * MLP_H), *cat_buf = alloc16((size_t)NJ * 4 * HIDDEN);
    uint16_t *lin2_out = alloc16((size_t)NJ * HIDDEN), *hf_img = alloc16((size_t)N * HIDDEN);
    uint16_t *zero_bias = alloc16(SINGLE_MLP_FIRST);
    float *fc_d = allocf((size_t)NJ * 64), *fs_d = allocf((size_t)NJ * 64);
    float *dmi_d = allocf((size_t)6 * HIDDEN), *dmt_d = allocf((size_t)6 * HIDDEN);
    float *smd_d = allocf((size_t)3 * HIDDEN), *ada_d = allocf((size_t)2 * HIDDEN);
    uint16_t *dqn_d = alloc16(dqn.size()), *dkn_d = alloc16(dkn.size());
    uint16_t *sqn_d = alloc16(sqn.size()), *skn_d = alloc16(skn.size());
    float* vp_d = allocf((size_t)N * LAT_C);
    if (!img_p||!emb_p||!img||!txt||!h_img||!h_txt||!qkv_img||!qkv_txt||!Q||!K||!V||!scores||!P||!pv||
        !attn_out||!proj||!proj_t||!m0||!ma||!m2||!m0_t||!ma_t||!m2_t||!jx||!h||!qkv_s||!mlp_in||
        !mlp_act||!cat_buf||!lin2_out||!hf_img||!zero_bias||!fc_d||!fs_d||!dmi_d||!dmt_d||!smd_d||
        !ada_d||!dqn_d||!dkn_d||!sqn_d||!skn_d||!vp_d) {
        free_all(); std::fprintf(stderr, "flux2-dit-gpu: alloc failed\n"); return false;
    }
    cudaMemcpy(img_p, img_patch.data(), (size_t)N * LAT_C * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(emb_p, emb_bf.data(), (size_t)T * CTX_DIM * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(fc_d, fc.data(), (size_t)NJ * 64 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(fs_d, fs.data(), (size_t)NJ * 64 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dmi_d, dmod_img.data(), (size_t)6 * HIDDEN * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dmt_d, dmod_txt.data(), (size_t)6 * HIDDEN * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(smd_d, smod.data(), (size_t)3 * HIDDEN * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ada_d, ada.data(), (size_t)2 * HIDDEN * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dqn_d, dqn.data(), dqn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkn_d, dkn.data(), dkn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(sqn_d, sqn.data(), sqn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(skn_d, skn.data(), skn.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(zero_bias, 0, (size_t)SINGLE_MLP_FIRST * 2);
    FG_CHECK(cudaDeviceSynchronize());

    // modulation chunk pointers (layout: [shift1|scale1|gate1|shift2|scale2|gate2] x 3072)
    const float *img_shift1 = dmi_d, *img_scale1 = dmi_d + HIDDEN, *img_gate1 = dmi_d + 2 * HIDDEN;
    const float *img_shift2 = dmi_d + 3 * HIDDEN, *img_scale2 = dmi_d + 4 * HIDDEN, *img_gate2 = dmi_d + 5 * HIDDEN;
    const float *txt_shift1 = dmt_d, *txt_scale1 = dmt_d + HIDDEN, *txt_gate1 = dmt_d + 2 * HIDDEN;
    const float *txt_shift2 = dmt_d + 3 * HIDDEN, *txt_scale2 = dmt_d + 4 * HIDDEN, *txt_gate2 = dmt_d + 5 * HIDDEN;
    const float *sgl_shift = smd_d, *sgl_scale = smd_d + HIDDEN, *sgl_gate = smd_d + 2 * HIDDEN;
    const float *fin_shift = ada_d, *fin_scale = ada_d + HIDDEN;

    // ---- composed joint attention (no mask; scale 128^-0.5) ----
    auto attention = [&]() -> bool {
        for (int h = 0; h < HEADS; h++) {
            const uint16_t* Qh = Q + (size_t)h * NJ * HEAD_DIM;
            const uint16_t* Kh = K + (size_t)h * NJ * HEAD_DIM;
            const uint16_t* Vh = V + (size_t)h * NJ * HEAD_DIM;
            if (gemm_bf16_f32out_bt((const __nv_bfloat16*)Qh, (const __nv_bfloat16*)Kh, scores,
                                    NJ, HEAD_DIM, NJ) != KernelStatus::OK) return false;
            softmax_scale_bf16out_gpu(scores, P, (size_t)NJ, (size_t)NJ, ATTN_SCALE);
            if (gemm_bf16_f32out((const __nv_bfloat16*)P, (const __nv_bfloat16*)Vh, pv,
                                 NJ, NJ, HEAD_DIM) != KernelStatus::OK) return false;
            scatter_head_f32_gpu(pv, attn_out, (size_t)NJ, HEADS, HEAD_DIM, h);
        }
        return true;
    };
    auto launch_qkv_rope = [&](const uint16_t* qkv, int rows, const uint16_t* qn, const uint16_t* kn,
                               int offset) -> bool {
        flux2_qkv_norm_rope_kernel<<<rows * HEADS, HEAD_DIM>>>(qkv, rows, qn, kn, fc_d, fs_d,
                                                               offset, NJ, Q, K, V);
        FG_CHECK(cudaGetLastError());
        return true;
    };

    // ---- input projections (f32 out: the residual stream starts f32) ----
    if (ring_ensure((size_t)HIDDEN * CTX_DIM * 2)) { free_all(); std::fprintf(stderr, "flux2-dit-gpu: ring alloc failed\n"); return false; }
    cudaMemcpy(g_ring, w.img_in.w, (size_t)HIDDEN * LAT_C * 2, cudaMemcpyHostToDevice);
    if (gemm_bf16_f32out_bt((const __nv_bfloat16*)img_p, (const __nv_bfloat16*)g_ring, img,
                            N, LAT_C, HIDDEN) != KernelStatus::OK) { free_all(); return false; }
    cudaMemcpy(g_ring, w.txt_in.w, (size_t)HIDDEN * CTX_DIM * 2, cudaMemcpyHostToDevice);
    if (gemm_bf16_f32out_bt((const __nv_bfloat16*)emb_p, (const __nv_bfloat16*)g_ring, txt,
                            T, CTX_DIM, HIDDEN) != KernelStatus::OK) { free_all(); return false; }

    // ---- double blocks ----
    for (int i = 0; i < w.n_dbl; i++) {
        // img stream: adaln -> qkv
        flux2_adaln_kernel<<<N, 256>>>(img, img_scale1, img_shift1, h_img, N);
        FG_CHECK(cudaGetLastError());
        if (dit_lin_fwd(w.d_qkv[(size_t)(i * 2)].w, (size_t)QKV_DIM * HIDDEN, h_img, qkv_img, N, HIDDEN, QKV_DIM, zero_bias)) { free_all(); return false; }
        // txt stream: adaln -> qkv
        flux2_adaln_kernel<<<T, 256>>>(txt, txt_scale1, txt_shift1, h_txt, T);
        FG_CHECK(cudaGetLastError());
        if (dit_lin_fwd(w.d_qkv[(size_t)(i * 2 + 1)].w, (size_t)QKV_DIM * HIDDEN, h_txt, qkv_txt, T, HIDDEN, QKV_DIM, zero_bias)) { free_all(); return false; }
        // joint fill: txt rows first (offset 0), then img (offset T)
        if (!launch_qkv_rope(qkv_txt, T, dqn_d + (size_t)(i * 2 + 1) * HEAD_DIM, dkn_d + (size_t)(i * 2 + 1) * HEAD_DIM, 0)) { free_all(); return false; }
        if (!launch_qkv_rope(qkv_img, N, dqn_d + (size_t)(i * 2) * HEAD_DIM, dkn_d + (size_t)(i * 2) * HEAD_DIM, T)) { free_all(); return false; }
        if (!attention()) { free_all(); return false; }
        // img post: proj -> gated -> adaln -> mlp -> gated
        if (dit_lin_fwd(w.d_proj[(size_t)(i * 2)].w, (size_t)HIDDEN * HIDDEN, attn_out + (size_t)T * HIDDEN,
                        proj, N, HIDDEN, HIDDEN, zero_bias)) { free_all(); return false; }
        launch_gated_add(img, proj, img_gate1, (size_t)N * HIDDEN);
        FG_CHECK(cudaGetLastError());
        flux2_adaln_kernel<<<N, 256>>>(img, img_scale2, img_shift2, h_img, N);
        FG_CHECK(cudaGetLastError());
        if (dit_lin_fwd(w.d_mlp0[(size_t)(i * 2)].w, (size_t)SINGLE_MLP_FIRST * HIDDEN, h_img, m0, N, HIDDEN, SINGLE_MLP_FIRST, zero_bias)) { free_all(); return false; }
        launch_silu_mul_split(m0, ma, (size_t)N, SINGLE_MLP_FIRST, MLP_H);
        FG_CHECK(cudaGetLastError());
        if (dit_lin_fwd(w.d_mlp2[(size_t)(i * 2)].w, (size_t)HIDDEN * MLP_H, ma, m2, N, MLP_H, HIDDEN, zero_bias)) { free_all(); return false; }
        launch_gated_add(img, m2, img_gate2, (size_t)N * HIDDEN);
        FG_CHECK(cudaGetLastError());
        // txt post (same pattern)
        if (dit_lin_fwd(w.d_proj[(size_t)(i * 2 + 1)].w, (size_t)HIDDEN * HIDDEN, attn_out,
                        proj_t, T, HIDDEN, HIDDEN, zero_bias)) { free_all(); return false; }
        launch_gated_add(txt, proj_t, txt_gate1, (size_t)T * HIDDEN);
        FG_CHECK(cudaGetLastError());
        flux2_adaln_kernel<<<T, 256>>>(txt, txt_scale2, txt_shift2, h_txt, T);
        FG_CHECK(cudaGetLastError());
        if (dit_lin_fwd(w.d_mlp0[(size_t)(i * 2 + 1)].w, (size_t)SINGLE_MLP_FIRST * HIDDEN, h_txt, m0_t, T, HIDDEN, SINGLE_MLP_FIRST, zero_bias)) { free_all(); return false; }
        launch_silu_mul_split(m0_t, ma_t, (size_t)T, SINGLE_MLP_FIRST, MLP_H);
        FG_CHECK(cudaGetLastError());
        if (dit_lin_fwd(w.d_mlp2[(size_t)(i * 2 + 1)].w, (size_t)HIDDEN * MLP_H, ma_t, m2_t, T, MLP_H, HIDDEN, zero_bias)) { free_all(); return false; }
        launch_gated_add(txt, m2_t, txt_gate2, (size_t)T * HIDDEN);
        FG_CHECK(cudaGetLastError());
    }

    // ---- jx = cat(txt, img) ----
    cudaMemcpy(jx, txt, (size_t)T * HIDDEN * 4, cudaMemcpyDeviceToDevice);
    cudaMemcpy(jx + (size_t)T * HIDDEN, img, (size_t)N * HIDDEN * 4, cudaMemcpyDeviceToDevice);

    // ---- single blocks ----
    for (int i = 0; i < w.n_sgl; i++) {
        flux2_adaln_kernel<<<NJ, 256>>>(jx, sgl_scale, sgl_shift, h, NJ);
        FG_CHECK(cudaGetLastError());
        const size_t l1 = (size_t)w.s_lin1[(size_t)i].out * w.s_lin1[(size_t)i].in;
        // fused linear1 split: qkv = first QKV_DIM rows, mlp_in = remaining rows
        if (dit_lin_fwd(w.s_lin1[(size_t)i].w, (size_t)QKV_DIM * HIDDEN, h, qkv_s, NJ, HIDDEN, QKV_DIM, zero_bias)) { free_all(); return false; }
        if (dit_lin_fwd(w.s_lin1[(size_t)i].w + (size_t)QKV_DIM * HIDDEN, l1 - (size_t)QKV_DIM * HIDDEN,
                        h, mlp_in, NJ, HIDDEN, SINGLE_MLP_FIRST, zero_bias)) { free_all(); return false; }
        if (!launch_qkv_rope(qkv_s, NJ, sqn_d + (size_t)i * HEAD_DIM, skn_d + (size_t)i * HEAD_DIM, 0)) { free_all(); return false; }
        launch_silu_mul_split(mlp_in, mlp_act, (size_t)NJ, SINGLE_MLP_FIRST, MLP_H);
        FG_CHECK(cudaGetLastError());
        if (!attention()) { free_all(); return false; }
        // cat_buf = cat(attn_out [*,3072], mlp_act [*,9216]) pitch 12288
        cudaMemcpy2D(cat_buf, (size_t)4 * HIDDEN * 2, attn_out, (size_t)HIDDEN * 2,
                     (size_t)HIDDEN * 2, (size_t)NJ, cudaMemcpyDeviceToDevice);
        cudaMemcpy2D(cat_buf + HIDDEN, (size_t)4 * HIDDEN * 2, mlp_act, (size_t)MLP_H * 2,
                     (size_t)MLP_H * 2, (size_t)NJ, cudaMemcpyDeviceToDevice);
        if (dit_lin_fwd(w.s_lin2[(size_t)i].w, (size_t)w.s_lin2[(size_t)i].out * w.s_lin2[(size_t)i].in,
                        cat_buf, lin2_out, NJ, 4 * HIDDEN, HIDDEN, zero_bias)) { free_all(); return false; }
        launch_gated_add(jx, lin2_out, sgl_gate, (size_t)NJ * HIDDEN);
        FG_CHECK(cudaGetLastError());
    }

    // ---- final: adaln(img rows of jx) -> fin_lin -> vpred [N,128] ----
    flux2_adaln_kernel<<<N, 256>>>(jx + (size_t)T * HIDDEN, fin_scale, fin_shift, hf_img, N);
    FG_CHECK(cudaGetLastError());
    if (ring_ensure((size_t)LAT_C * HIDDEN * 2)) { free_all(); std::fprintf(stderr, "flux2-dit-gpu: ring alloc failed\n"); return false; }
    cudaMemcpy(g_ring, w.fin_lin.w, (size_t)LAT_C * HIDDEN * 2, cudaMemcpyHostToDevice);
    if (gemm_bf16_f32out_bt((const __nv_bfloat16*)hf_img, (const __nv_bfloat16*)g_ring, vp_d,
                            N, HIDDEN, LAT_C) != KernelStatus::OK) { free_all(); return false; }
    vpred.resize((size_t)N * LAT_C);
    FG_CHECK(cudaMemcpy(vpred.data(), vp_d, (size_t)N * LAT_C * 4, cudaMemcpyDeviceToHost));
    free_all();
    return true;
}

int flux2_dit_gpu_try_cli(int argc, char** argv) {
    // argv: [2]=st [3]=latent [4]=emb [5]=sigma [6]=out [7]=W  (same layout as --flux2-dit)
    std::string st_path = argv[2], lat_path = argv[3], emb_path = argv[4], out_path = argv[6];
    int W = (argc > 7) ? std::atoi(argv[7]) : 0;

    std::ifstream lf(lat_path, std::ios::binary);
    if (!lf) { std::printf("flux2-dit: cannot open latent %s\n", lat_path.c_str()); return 2; }
    lf.seekg(0, std::ios::end);
    size_t ls = (size_t)lf.tellg();
    lf.seekg(0);
    if (ls % (4 * LAT_C) != 0) { std::printf("flux2-dit: bad latent size %zu\n", ls); return 2; }
    size_t HW = ls / (4 * LAT_C);
    int H = 0;
    if (W > 0 && HW % (size_t)W == 0) H = (int)(HW / (size_t)W);
    else {
        int s = (int)std::sqrt((double)HW);
        if ((size_t)s * s != HW) { std::printf("flux2-dit: latent not square\n"); return 2; }
        H = s;
        if (W <= 0) W = s;
    }
    std::vector<float> lat(HW * LAT_C);
    lf.read((char*)lat.data(), (std::streamsize)(lat.size() * 4));
    lf.close();

    std::ifstream ef(emb_path, std::ios::binary);
    if (!ef) { std::printf("flux2-dit: cannot open embeddings %s\n", emb_path.c_str()); return 2; }
    ef.seekg(0, std::ios::end);
    size_t es = (size_t)ef.tellg();
    ef.seekg(0);
    if (es % (4 * CTX_DIM) != 0) { std::printf("flux2-dit: bad embeddings size %zu\n", es); return 2; }
    size_t T = es / (4 * CTX_DIM);
    std::vector<float> emb(T * CTX_DIM);
    ef.read((char*)emb.data(), (std::streamsize)(emb.size() * 4));
    ef.close();

    double sigma = std::strtod(argv[5], nullptr);

    SafetensorsFile st;
    Flux2DitGpuWeights gw;
    std::string gerr;
    if (st.open(st_path) != ErrorCode::OK) {
        std::printf("flux2-dit: GPU cannot open %s — falling back to CPU\n", st_path.c_str());
        return 1;
    }
    if (!flux2_dit_gpu_load(st, gw, &gerr)) {
        std::printf("flux2-dit: GPU load failed (%s) — falling back to CPU\n", gerr.c_str());
        return 1;
    }
    std::vector<float> vpred;
    auto t0 = std::chrono::steady_clock::now();
    if (!flux2_dit_gpu_forward(gw, lat.data(), H, W, emb.data(), (int)T, sigma, vpred)) {
        std::printf("flux2-dit: GPU forward failed — falling back to CPU\n");
        return 1;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    double sum = 0, sum2 = 0;
    for (float v : vpred) { sum += v; sum2 += (double)v * v; }
    double mean = sum / vpred.size();
    double var = sum2 / vpred.size() - mean * mean;
    std::ofstream of(out_path, std::ios::binary);
    of.write((const char*)vpred.data(), (std::streamsize)(vpred.size() * sizeof(float)));
    of.close();
    std::printf("flux2-dit: GPU vpred [N=%zu, 128] sigma=%.4f -> %s (mean %.4f std %.4f) total %.1fs\n",
                vpred.size() / LAT_C, sigma, out_path.c_str(), mean, std::sqrt(var < 0 ? 0 : var), secs);
    return 0;
}

} // namespace ltx_strata