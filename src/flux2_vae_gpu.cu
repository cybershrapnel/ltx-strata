// flux2_vae_gpu.cu — FLUX.2 Klein VAE decode (GPU, S6-3).
//
// GPU mirror of the S4-gated CPU port (flux2_vae.cpp): identical pipeline and
// contract (latent [128,Hl,Hl] fp32 -> raw [3,16Hl,16Hl] fp32 NCHW), bf16
// activations + f32-accumulate cuBLASLt gemm.
//
// Design notes:
//   - Conv bias FOLDED into weights: im2col emits a ones tail row (K' = C*9+1,
//     W' = [w | bias]) so bias joins the f32 accumulation -> ONE bf16 rounding,
//     matching the CPU port's bias-first f32 accumulation. (The cuBLASLt bias
//     epilogue is per-COLUMN; conv bias is per-ROW of the [O,HW] output.)
//   - 3x3 conv = im2col [C*9+1, HW] + gemm_bf16_bf16out (M=O, K=C*9+1, N=HW).
//     1x1 conv = copy x + ones tail + gemm. conv_out emits f32 (gemm_bf16_f32out)
//     so the raw output keeps f32 precision.
//   - GroupNorm: one block per group (32), 2-pass f32 stats (deterministic —
//     no atomics), channel-major layout makes each group contiguous.
//   - Mid attention (single head, C=512, HW=H2^2 tokens): qkv via 1x1 convs,
//     transpose to token-major, scores gemm_bt (f32), softmax_scale (bf16 P),
//     PV gemm (f32 out), transpose back, out-proj 1x1, residual. The attention
//     scratch block (incl. the f32 score matrix) is one carve-out allocation,
//     freed after mid, before the conv-heavy up-block stages.
//   - Weights are F32 on disk (336 MB) -> bf16 device-RESIDENT at load
//     (~170 MB); no streaming ring needed.
//   - Buffer sizing (elements): h ping-pong 256*FP (ub3 input + us2 output),
//     t1 256*FP, t2/t3/tsc 128*FP, col_big (256*9+1)*FP (ub3 resnet0 conv1),
//     col_med (512*9+1)*HW2 (mid 3x3), col1 513*HW2 (1x1 scratch), up 256*FP.
//     Peak ~8 GB at 1024^2; allocation failure -> graceful CPU fallback.
//
// CLI contract identical to the CPU port: --flux2-vae <st> <latent.bin> <out.bin>

#include "flux2_vae_gpu.hpp"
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
#include <vector>

namespace ltx_strata {
namespace {

constexpr int GN_GROUPS = 32;
constexpr float GN_EPS = 1e-6f;
constexpr float BN_EPS = 1e-4f;
constexpr int LAT_C = 128;
constexpr int Z_C = 32;
constexpr int PS = 2;
constexpr float ATTN_SCALE_VAE = 0.04419417382415922f;   // 1/sqrt(512) — literal (no constexpr sqrt in nvcc's CUDA pass)

// ---- device bf16 helpers (file-local) ----
__device__ __forceinline__ float fv_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ uint16_t fv_f32_to_bf16(float f) {  // RNE
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

#define FG_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "flux2-vae-gpu CUDA err %s @ %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    return false; } } while (0)

// ---------------------------------------------------------------------------
// im2col 3x3 pad1 + ones tail row: col [C*9+1, HW]; last row = 1.0 (bias ch).
// col[(c*9+kh*3+kw)*HW + p] = x[c, oh+kh-1, ow+kw-1] (0 outside).
// ---------------------------------------------------------------------------
__global__ void flux2_im2col3x3_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
                                       int C, int H, int W) {
    const int HW = H * W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)(C * 9 + 1) * HW;
    if (idx >= total) return;
    if (idx >= (size_t)C * 9 * HW) { col[idx] = 0x3F80u; return; }   // bf16 1.0
    int p = (int)(idx % HW);
    int ckw = (int)(idx / HW);
    int c = ckw / 9;
    int k = ckw - c * 9;
    int kh = k / 3, kw = k - kh * 3;
    int oh = p / W, ow = p - oh * W;
    int ih = oh + kh - 1, iw = ow + kw - 1;
    if ((unsigned)ih < (unsigned)H && (unsigned)iw < (unsigned)W)
        col[idx] = x[(size_t)c * HW + (size_t)ih * W + iw];
    else
        col[idx] = 0u;
}

// fill n bf16 elements with 1.0 (conv1x1 ones tail)
__global__ void flux2_fill_ones_kernel(uint16_t* p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0x3F80u;
}

// ---------------------------------------------------------------------------
// GroupNorm (32 groups, affine, eps 1e-6): one block per group, 2-pass f32
// stats (deterministic). Channel-major [C,HW]: each group = contiguous
// channels [gi*cpg, gi*cpg+cpg). Output bf16.
// ---------------------------------------------------------------------------
__global__ void flux2_groupnorm_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                       const uint16_t* __restrict__ g, const uint16_t* __restrict__ b,
                                       int C, int HW, int cpg) {
    int gi = blockIdx.x;
    if (gi >= GN_GROUPS) return;
    const int GS = cpg * HW;
    const uint16_t* xp = x + (size_t)gi * GS;
    float ls = 0.f, lss = 0.f;
    for (int i = threadIdx.x; i < GS; i += blockDim.x) {
        float v = fv_bf16_to_f32(xp[i]);
        ls += v; lss += v * v;
    }
    __shared__ float red[64];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        ls += __shfl_down_sync(~0u, ls, o);
        lss += __shfl_down_sync(~0u, lss, o);
    }
    if (lane == 0) { red[warp] = ls; red[warp + 32] = lss; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.f, s2 = 0.f;
        int nw = (int)(blockDim.x >> 5);
        for (int i = 0; i < nw; i++) { a += red[i]; s2 += red[i + 32]; }
        red[0] = a; red[1] = s2;
    }
    __syncthreads();
    float mean = red[0] / GS;
    float var = red[1] / GS - mean * mean;
    if (var < 0.f) var = 0.f;
    float r = rsqrtf(var + GN_EPS);
    for (int i = threadIdx.x; i < GS; i += blockDim.x) {
        int c = gi * cpg + i / HW;
        float v = fv_bf16_to_f32(xp[i]);
        y[(size_t)gi * GS + i] = fv_f32_to_bf16((v - mean) * r * fv_bf16_to_f32(g[c]) + fv_bf16_to_f32(b[c]));
    }
}

// nearest x2 upsample: [C,H,W] -> [C,2H,2W] (out[2i+p,2j+q] = in[i,j])
__global__ void flux2_upsample2x_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ up,
                                        int C, int H, int W) {
    const int H2 = H * 2, W2 = W * 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * H2 * W2;
    if (idx >= total) return;
    int ow = (int)(idx % W2);
    size_t r1 = idx / W2;
    int oh = (int)(r1 % H2);
    int c = (int)(r1 / H2);
    up[idx] = x[(size_t)c * H * W + (size_t)(oh >> 1) * W + (ow >> 1)];
}

// [C, HW] bf16 -> [HW, C] bf16 (attention qkv to token-major)
__global__ void flux2_cm2tm_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int C, int HW) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * HW) return;
    int c = (int)(idx / HW);
    int p = (int)(idx % HW);
    y[(size_t)p * C + c] = x[idx];
}

// [HW, C] f32 -> [C, HW] bf16 (attention out back to channel-major)
__global__ void flux2_tm2cm_f32bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int C, int HW) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * HW) return;
    int c = (int)(idx / HW);
    int p = (int)(idx % HW);
    y[idx] = fv_f32_to_bf16(x[(size_t)p * C + c]);
}

// ---- launch helpers ----
void launch_im2col(const uint16_t* x, uint16_t* col, int C, int H, int W) {
    size_t total = (size_t)(C * 9 + 1) * H * W;
    flux2_im2col3x3_kernel<<<(int)((total + 255) / 256), 256>>>(x, col, C, H, W);
}

void launch_gn(const uint16_t* x, uint16_t* y, const uint16_t* g, const uint16_t* b, int C, int HW) {
    flux2_groupnorm_kernel<<<GN_GROUPS, 1024>>>(x, y, g, b, C, HW, C / GN_GROUPS);
}

void launch_up2x(const uint16_t* x, uint16_t* up, int C, int H, int W) {
    size_t total = (size_t)C * H * 2 * W * 2;
    flux2_upsample2x_kernel<<<(int)((total + 255) / 256), 256>>>(x, up, C, H, W);
}

// 3x3 conv (bias folded in W'): im2col + gemm. W' [O, C*9+1], col [C*9+1, HW], out [O, HW].
bool conv3x3_gpu(const uint16_t* Wf, const uint16_t* x, uint16_t* col, uint16_t* out,
                 int C, int H, int W, int O) {
    launch_im2col(x, col, C, H, W);
    FG_CHECK(cudaGetLastError());
    KernelStatus ks = gemm_bf16_bf16out((const __nv_bfloat16*)Wf, (const __nv_bfloat16*)col, out,
                                        O, C * 9 + 1, H * W);
    cudaError_t ce = cudaGetLastError();
    if (ks != KernelStatus::OK || ce != cudaSuccess) {
        std::fprintf(stderr, "flux2-vae-gpu conv3x3 FAIL ks=%d O=%d K=%d N=%d cuda=%s\n",
                     (int)ks, O, C * 9 + 1, H * W, cudaGetErrorString(ce));
        return true;
    }
    return false;
}

// 1x1 conv (bias folded in W'): copy x + ones tail + gemm. W' [O, C+1], out [O, HW].
bool conv1x1_gpu(const uint16_t* Wf, const uint16_t* x, uint16_t* col, uint16_t* out,
                 int C, size_t HW, int O) {
    cudaMemcpy(col, x, (size_t)C * HW * 2, cudaMemcpyDeviceToDevice);
    flux2_fill_ones_kernel<<<(int)((HW + 255) / 256), 256>>>(col + (size_t)C * HW, HW);
    FG_CHECK(cudaGetLastError());
    KernelStatus ks = gemm_bf16_bf16out((const __nv_bfloat16*)Wf, (const __nv_bfloat16*)col, out,
                                        O, C + 1, (int)HW);
    cudaError_t ce = cudaGetLastError();
    if (ks != KernelStatus::OK || ce != cudaSuccess) {
        std::fprintf(stderr, "flux2-vae-gpu conv1x1 FAIL ks=%d O=%d K=%d N=%zu cuda=%s\n",
                     (int)ks, O, C + 1, HW, cudaGetErrorString(ce));
        return true;
    }
    return false;
}

// ResnetBlock (mirrors the CPU port): gn1 -> silu -> conv1 -> gn2 -> silu -> conv2
// -> (+ shortcut 1x1 if cin!=cout, else + x). x/out are distinct buffers (ping-pong).
bool resnet_gpu(const Flux2VaeGpuRS& rs, const uint16_t* x, uint16_t* out,
                uint16_t* t1, uint16_t* t2, uint16_t* t3, uint16_t* tsc, uint16_t* col,
                int H, int W) {
    const size_t HW = (size_t)H * W;
    launch_gn(x, t1, rs.n1w, rs.n1b, rs.cin, (int)HW);
    silu_bf16_gpu(t1, t1, (size_t)rs.cin * HW);
    if (conv3x3_gpu(rs.c1w, t1, col, t2, rs.cin, H, W, rs.cout)) return true;
    launch_gn(t2, t3, rs.n2w, rs.n2b, rs.cout, (int)HW);
    silu_bf16_gpu(t3, t3, (size_t)rs.cout * HW);
    if (conv3x3_gpu(rs.c2w, t3, col, out, rs.cout, H, W, rs.cout)) return true;
    if (rs.has_sc) {
        if (conv1x1_gpu(rs.scw, x, col, tsc, rs.cin, HW, rs.cout)) return true;
        residual_add_bf16_gpu(out, tsc, (size_t)rs.cout * HW);
    } else {
        residual_add_bf16_gpu(out, x, (size_t)rs.cout * HW);
    }
    return false;
}

// ---- weight loading helpers (F32 disk -> bf16 device) ----
void f32_to_bf16_vec(SafetensorsFile& st, const STTensorInfo* t, std::vector<uint16_t>& dst) {
    dst.resize(t->byte_size / 4);
    const float* src = (const float*)st.tensor_data(*t);
    for (size_t i = 0; i < dst.size(); i++) dst[i] = f32_to_bf16_rne(src[i]);
}

const uint16_t* dev_upload(Flux2VaeGpuWeights& w, const std::vector<uint16_t>& host) {
    uint16_t* d = nullptr;
    if (cudaMalloc(&d, host.size() * 2) != cudaSuccess) return nullptr;
    cudaMemcpy(d, host.data(), host.size() * 2, cudaMemcpyHostToDevice);
    w.dev_bufs.push_back(d);
    return d;
}

// conv weight [O, K] f32 + bias [O] -> folded [O, K+1] bf16 (bias column)
bool load_folded_conv(Flux2VaeGpuWeights& w, SafetensorsFile& st, const std::string& wname,
                      const std::string& bname, int O, int K, const uint16_t** dst) {
    const STTensorInfo* tw = st.find_tensor(wname);
    const STTensorInfo* tb = st.find_tensor(bname);
    if (!tw || !tb) return false;
    if (tw->dtype != STDType::F32 || tb->dtype != STDType::F32) return false;
    if (tw->byte_size != (size_t)O * K * 4 || tb->byte_size != (size_t)O * 4) return false;
    const float* wf = (const float*)st.tensor_data(*tw);
    const float* bf = (const float*)st.tensor_data(*tb);
    std::vector<uint16_t> folded((size_t)O * (K + 1));
    for (int o = 0; o < O; o++) {
        for (int k = 0; k < K; k++) folded[(size_t)o * (K + 1) + k] = f32_to_bf16_rne(wf[(size_t)o * K + k]);
        folded[(size_t)o * (K + 1) + K] = f32_to_bf16_rne(bf[o]);
    }
    *dst = dev_upload(w, folded);
    return *dst != nullptr;
}

bool load_vec(Flux2VaeGpuWeights& w, SafetensorsFile& st, const std::string& name,
              const uint16_t** dst, size_t expect) {
    const STTensorInfo* t = st.find_tensor(name);
    if (!t || t->dtype != STDType::F32 || t->byte_size != expect * 4) return false;
    std::vector<uint16_t> hv;
    f32_to_bf16_vec(st, t, hv);
    *dst = dev_upload(w, hv);
    return *dst != nullptr;
}

} // namespace

bool flux2_vae_gpu_available() {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { cached = 0; return false; }
    if (cudaFree(0) != cudaSuccess) { cached = 0; return false; }
    cached = 1;
    return true;
}

bool flux2_vae_gpu_load(SafetensorsFile& st, Flux2VaeGpuWeights& w, std::string* err) {
    auto add_host = [&](const std::string& name, std::vector<float>& dst, size_t expect) -> bool {
        const STTensorInfo* t = st.find_tensor(name);
        if (!t || t->dtype != STDType::F32 || t->byte_size != expect * 4) { *err = "bad tensor: " + name; return false; }
        const float* src = (const float*)st.tensor_data(*t);
        dst.assign(src, src + expect);
        return true;
    };
    if (!add_host("bn.running_mean", w.bn_mean, LAT_C)) return false;
    if (!add_host("bn.running_var", w.bn_var, LAT_C)) return false;

    if (!load_folded_conv(w, st, "post_quant_conv.weight", "post_quant_conv.bias", Z_C, Z_C, &w.pqc_w)) { *err = "post_quant_conv"; return false; }
    if (!load_folded_conv(w, st, "decoder.conv_in.weight", "decoder.conv_in.bias", 512, Z_C * 9, &w.cin_w)) { *err = "conv_in"; return false; }
    if (!load_folded_conv(w, st, "decoder.conv_out.weight", "decoder.conv_out.bias", 3, 128 * 9, &w.cout_w)) { *err = "conv_out"; return false; }
    if (!load_vec(w, st, "decoder.conv_norm_out.weight", &w.normout_w, 128)) { *err = "normout_w"; return false; }
    if (!load_vec(w, st, "decoder.conv_norm_out.bias", &w.normout_b, 128)) { *err = "normout_b"; return false; }
    if (!load_vec(w, st, "decoder.mid_block.attentions.0.group_norm.weight", &w.m_gnw, 512)) { *err = "m_gnw"; return false; }
    if (!load_vec(w, st, "decoder.mid_block.attentions.0.group_norm.bias", &w.m_gnb, 512)) { *err = "m_gnb"; return false; }
    if (!load_folded_conv(w, st, "decoder.mid_block.attentions.0.to_q.weight", "decoder.mid_block.attentions.0.to_q.bias", 512, 512, &w.m_qw)) { *err = "to_q"; return false; }
    if (!load_folded_conv(w, st, "decoder.mid_block.attentions.0.to_k.weight", "decoder.mid_block.attentions.0.to_k.bias", 512, 512, &w.m_kw)) { *err = "to_k"; return false; }
    if (!load_folded_conv(w, st, "decoder.mid_block.attentions.0.to_v.weight", "decoder.mid_block.attentions.0.to_v.bias", 512, 512, &w.m_vw)) { *err = "to_v"; return false; }
    if (!load_folded_conv(w, st, "decoder.mid_block.attentions.0.to_out.0.weight", "decoder.mid_block.attentions.0.to_out.0.bias", 512, 512, &w.m_pw)) { *err = "to_out"; return false; }

    auto load_res = [&](const std::string& pfx, int cin, int cout, Flux2VaeGpuRS& rs) -> bool {
        rs.cin = cin; rs.cout = cout;
        if (!load_vec(w, st, pfx + "norm1.weight", &rs.n1w, cin)) return false;
        if (!load_vec(w, st, pfx + "norm1.bias", &rs.n1b, cin)) return false;
        if (!load_folded_conv(w, st, pfx + "conv1.weight", pfx + "conv1.bias", cout, cin * 9, &rs.c1w)) return false;
        if (!load_vec(w, st, pfx + "norm2.weight", &rs.n2w, cout)) return false;
        if (!load_vec(w, st, pfx + "norm2.bias", &rs.n2b, cout)) return false;
        if (!load_folded_conv(w, st, pfx + "conv2.weight", pfx + "conv2.bias", cout, cout * 9, &rs.c2w)) return false;
        if (cin != cout) {
            rs.has_sc = true;
            if (!load_folded_conv(w, st, pfx + "conv_shortcut.weight", pfx + "conv_shortcut.bias", cout, cin, &rs.scw)) return false;
        }
        return true;
    };

    w.mid_res.resize(2);
    for (int i = 0; i < 2; i++) {
        char p[96]; std::snprintf(p, sizeof p, "decoder.mid_block.resnets.%d.", i);
        if (!load_res(p, 512, 512, w.mid_res[(size_t)i])) { *err = "mid_res " + std::to_string(i); return false; }
    }
    const int ub_cin[4][3] = { {512,512,512}, {512,512,512}, {512,256,256}, {256,128,128} };
    const int ub_cout[4][3] = { {512,512,512}, {512,512,512}, {256,256,256}, {128,128,128} };
    w.up_res.resize(12);
    for (int ub = 0; ub < 4; ub++)
        for (int rb = 0; rb < 3; rb++) {
            char p[112]; std::snprintf(p, sizeof p, "decoder.up_blocks.%d.resnets.%d.", ub, rb);
            if (!load_res(p, ub_cin[ub][rb], ub_cout[ub][rb], w.up_res[(size_t)(ub * 3 + rb)])) {
                *err = "up_res " + std::to_string(ub * 3 + rb); return false;
            }
        }
    const int upsv_c[3] = { 512, 512, 256 };
    w.up_us.resize(3);
    for (int ub = 0; ub < 3; ub++) {
        int c = upsv_c[ub];
        w.up_us[(size_t)ub].c = c;
        std::string pfx = "decoder.up_blocks." + std::to_string(ub) + ".upsamplers.0.conv.";
        if (!load_folded_conv(w, st, pfx + "weight", pfx + "bias", c, c * 9, &w.up_us[(size_t)ub].w)) {
            *err = "upsampler " + std::to_string(ub); return false;
        }
    }
    return true;
}

void flux2_vae_gpu_free(Flux2VaeGpuWeights& w) {
    for (void* p : w.dev_bufs) if (p) cudaFree(p);
    w.dev_bufs.clear();
}

bool flux2_vae_gpu_forward(const Flux2VaeGpuWeights& w, const float* lat, int Hl,
                           std::vector<float>& raw) {
    if (!lat || Hl <= 0) return false;
    if (lt_init_workspace(64ull * 1024 * 1024) != KernelStatus::OK) {
        std::fprintf(stderr, "flux2-vae-gpu: lt workspace init failed\n");
        return false;
    }
    const int H2 = Hl * PS, W2 = Hl * PS;          // post-shuffle resolution
    const size_t HW2 = (size_t)H2 * W2;             // mid-resolution pixels
    const int HIMG = H2 * 8;                        // final image size (3 upsamples)
    const size_t FP = (size_t)HIMG * HIMG;          // final pixels

    // ---- host: bn de-norm + pixel_shuffle (f32-exact mirror of the CPU port) ----
    std::vector<float> s(LAT_C);
    for (int c = 0; c < LAT_C; c++) s[c] = std::sqrt(w.bn_var[c] + BN_EPS);
    std::vector<uint16_t> zsh((size_t)Z_C * H2 * W2);
    for (int c = 0; c < Z_C; c++)
        for (int p = 0; p < PS; p++)
            for (int q = 0; q < PS; q++) {
                int ic = 4 * c + 2 * p + q;
                for (int i = 0; i < Hl; i++)
                    for (int j = 0; j < Hl; j++) {
                        float v = lat[(size_t)ic * Hl * Hl + (size_t)i * Hl + j] * s[ic] + w.bn_mean[ic];
                        zsh[((size_t)c * H2 + i * PS + p) * W2 + j * PS + q] = f32_to_bf16_rne(v);
                    }
            }

    // ---- device buffers (sizes in elements; see header comment) ----
    std::vector<void*> bufs, abufs;
    auto alloc = [&](size_t bytes)->void* { void* p = nullptr; if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr; bufs.push_back(p); return p; };
    auto alloc16 = [&](size_t elems)->uint16_t* { return (uint16_t*)alloc(elems * 2); };
    auto allocf = [&](size_t n)->float* { return (float*)alloc(n * 4); };
    auto free_all = [&]() { for (void* p : bufs) if (p) cudaFree(p); for (void* p : abufs) if (p) cudaFree(p); };

    uint16_t *zpq = alloc16((size_t)Z_C * HW2);
    uint16_t *hA = alloc16(256 * FP), *hB = alloc16(256 * FP);
    uint16_t *t1 = alloc16(256 * FP), *t2 = alloc16(128 * FP), *t3 = alloc16(128 * FP);
    uint16_t *tsc = alloc16(128 * FP);
    uint16_t *col1 = alloc16(513 * HW2);
    uint16_t *col_med = alloc16((size_t)(512 * 9 + 1) * HW2);
    uint16_t *zsh_d = alloc16(zsh.size());
    // mid-attention scratch: one carve-out block, freed after mid (before col_big)
    size_t attn_bytes = (size_t)9 * 512 * HW2 * 2 + (size_t)HW2 * HW2 * 4 + (size_t)HW2 * HW2 * 2 + (size_t)HW2 * 512 * 4;
    char* abuf = (char*)nullptr;
    { void* p = nullptr; if (cudaMalloc(&p, attn_bytes) == cudaSuccess) { abuf = (char*)p; abufs.push_back(p); } }
    if (!zpq||!hA||!hB||!t1||!t2||!t3||!tsc||!col1||!col_med||!zsh_d||!abuf) {
        free_all(); std::fprintf(stderr, "flux2-vae-gpu: alloc failed (VRAM?)\n"); return false;
    }
    uint16_t *an = (uint16_t*)abuf;
    uint16_t *aq = an + 512 * HW2, *ak = aq + 512 * HW2, *av = ak + 512 * HW2;
    uint16_t *qt = av + 512 * HW2, *kt = qt + 512 * HW2, *vt = kt + 512 * HW2;
    uint16_t *ao_cm = vt + 512 * HW2, *aop = ao_cm + 512 * HW2;
    float* S = (float*)(aop + 512 * HW2);
    uint16_t* P = (uint16_t*)(S + HW2 * HW2);
    float* Oat = (float*)(P + HW2 * HW2);
    cudaMemcpy(zsh_d, zsh.data(), zsh.size() * 2, cudaMemcpyHostToDevice);

    // ---- (3) post_quant_conv + (4) conv_in ----
    if (conv1x1_gpu(w.pqc_w, zsh_d, col1, zpq, Z_C, HW2, Z_C)) { free_all(); return false; }
    if (conv3x3_gpu(w.cin_w, zpq, col_med, hA, Z_C, H2, W2, 512)) { free_all(); return false; }
    uint16_t* h = hA;
    uint16_t* h_other = hB;
    int Hc = H2, Wc = W2;

    // ---- mid: resnet0 ----
    if (resnet_gpu(w.mid_res[0], h, h_other, t1, t2, t3, tsc, col_med, Hc, Wc)) { free_all(); return false; }
    std::swap(h, h_other);

    // ---- mid: single-head attention (C=512, HW2 tokens) ----
    launch_gn(h, an, w.m_gnw, w.m_gnb, 512, (int)HW2);
    if (conv1x1_gpu(w.m_qw, an, col1, aq, 512, HW2, 512)) { free_all(); return false; }
    if (conv1x1_gpu(w.m_kw, an, col1, ak, 512, HW2, 512)) { free_all(); return false; }
    if (conv1x1_gpu(w.m_vw, an, col1, av, 512, HW2, 512)) { free_all(); return false; }
    {
        size_t n = (size_t)512 * HW2;
        flux2_cm2tm_kernel<<<(int)((n + 255) / 256), 256>>>(aq, qt, 512, (int)HW2);
        flux2_cm2tm_kernel<<<(int)((n + 255) / 256), 256>>>(ak, kt, 512, (int)HW2);
        flux2_cm2tm_kernel<<<(int)((n + 255) / 256), 256>>>(av, vt, 512, (int)HW2);
        FG_CHECK(cudaGetLastError());
    }
    if (gemm_bf16_f32out_bt((const __nv_bfloat16*)qt, (const __nv_bfloat16*)kt, S,
                            (int)HW2, 512, (int)HW2) != KernelStatus::OK) { free_all(); return false; }
    softmax_scale_bf16out_gpu(S, P, HW2, HW2, ATTN_SCALE_VAE);
    if (gemm_bf16_f32out((const __nv_bfloat16*)P, (const __nv_bfloat16*)vt, Oat,
                         (int)HW2, (int)HW2, 512) != KernelStatus::OK) { free_all(); return false; }
    {
        size_t n = (size_t)512 * HW2;
        flux2_tm2cm_f32bf16_kernel<<<(int)((n + 255) / 256), 256>>>(Oat, ao_cm, 512, (int)HW2);
        FG_CHECK(cudaGetLastError());
    }
    if (conv1x1_gpu(w.m_pw, ao_cm, col1, aop, 512, HW2, 512)) { free_all(); return false; }
    residual_add_bf16_gpu(h, aop, (size_t)512 * HW2);

    // ---- mid: resnet1 ----
    if (resnet_gpu(w.mid_res[1], h, h_other, t1, t2, t3, tsc, col_med, Hc, Wc)) { free_all(); return false; }
    std::swap(h, h_other);

    // ---- mid attention scratch is dead: free it before the conv-heavy stages ----
    for (void* p : abufs) if (p) cudaFree(p);
    abufs.clear();

    // ---- conv-stage buffers ----
    uint16_t *col_big = alloc16((size_t)(256 * 9 + 1) * FP);   // ub3 resnet0 conv1 (C=256 @ final)
    uint16_t *up = alloc16(256 * FP);                           // us2 upsample output
    uint16_t *tn = alloc16(128 * FP);
    float* raw_d = allocf((size_t)3 * FP);
    if (!col_big||!up||!tn||!raw_d) { free_all(); std::fprintf(stderr, "flux2-vae-gpu: conv-stage alloc failed\n"); return false; }

    // ---- up_blocks ----
    auto run_res3 = [&](int ub, int HH, int WW) -> bool {
        for (int rb = 0; rb < 3; rb++) {
            const Flux2VaeGpuRS& rs = w.up_res[(size_t)(ub * 3 + rb)];
            if (resnet_gpu(rs, h, h_other, t1, t2, t3, tsc, col_big, HH, WW)) return true;
            std::swap(h, h_other);
        }
        return false;
    };
    auto run_upsample = [&](int ub, int HH, int WW) -> bool {
        int c = w.up_us[(size_t)ub].c;
        launch_up2x(h, up, c, HH, WW);
        FG_CHECK(cudaGetLastError());
        if (conv3x3_gpu(w.up_us[(size_t)ub].w, up, col_big, h_other, c, HH * 2, WW * 2, c)) return true;
        std::swap(h, h_other);
        return false;
    };

    if (run_res3(0, Hc, Wc)) { free_all(); return false; }                 // ub0 512 @ H2
    if (run_upsample(0, Hc, Wc)) { free_all(); return false; }             // -> 2H2
    Hc *= 2; Wc *= 2;
    if (run_res3(1, Hc, Wc)) { free_all(); return false; }                 // ub1 512 @ 2H2
    if (run_upsample(1, Hc, Wc)) { free_all(); return false; }             // -> 4H2
    Hc *= 2; Wc *= 2;
    if (run_res3(2, Hc, Wc)) { free_all(); return false; }                 // ub2 512->256 @ 4H2
    if (run_upsample(2, Hc, Wc)) { free_all(); return false; }             // -> 8H2 = final
    Hc *= 2; Wc *= 2;
    if (run_res3(3, Hc, Wc)) { free_all(); return false; }                 // ub3 256->128 @ final

    // ---- norm_out GN -> SiLU -> conv_out (f32 out) ----
    launch_gn(h, tn, w.normout_w, w.normout_b, 128, Hc * Wc);
    silu_bf16_gpu(tn, tn, (size_t)128 * Hc * Wc);
    launch_im2col(tn, col_big, 128, Hc, Wc);
    FG_CHECK(cudaGetLastError());
    if (gemm_bf16_f32out((const __nv_bfloat16*)w.cout_w, (const __nv_bfloat16*)col_big, raw_d,
                         3, 128 * 9 + 1, Hc * Wc) != KernelStatus::OK) { free_all(); return false; }
    raw.resize((size_t)3 * Hc * Wc);
    FG_CHECK(cudaMemcpy(raw.data(), raw_d, (size_t)3 * Hc * Wc * 4, cudaMemcpyDeviceToHost));
    free_all();
    return true;
}

int flux2_vae_gpu_try_cli(int argc, char** argv) {
    // argv: [2]=st [3]=latent [4]=out  (same layout as --flux2-vae)
    std::string st_path = argv[2], lat_path = argv[3], out_path = argv[4];
    std::ifstream lf(lat_path, std::ios::binary | std::ios::ate);
    if (!lf) { std::printf("flux2-vae: cannot open latent %s\n", lat_path.c_str()); return 2; }
    size_t ln = (size_t)lf.tellg() / 4;
    lf.close();
    if (ln % LAT_C != 0) { std::printf("flux2-vae: latent numel %zu not /%d\n", ln, LAT_C); return 2; }
    int HWl = (int)(ln / LAT_C);
    int Hl = (int)std::lround(std::sqrt((double)HWl));
    if (Hl * Hl != HWl) { std::printf("flux2-vae: latent not square (H=%d)\n", Hl); return 2; }
    std::vector<float> lat((size_t)LAT_C * Hl * Hl);
    { std::ifstream f(lat_path, std::ios::binary); f.read((char*)lat.data(), (std::streamsize)(lat.size() * 4)); }

    SafetensorsFile st;
    Flux2VaeGpuWeights gw;
    std::string gerr;
    auto t0 = std::chrono::steady_clock::now();
    if (st.open(st_path) != ErrorCode::OK) {
        std::printf("flux2-vae: GPU cannot open %s — falling back to CPU\n", st_path.c_str());
        return 1;
    }
    if (!flux2_vae_gpu_load(st, gw, &gerr)) {
        std::printf("flux2-vae: GPU load failed (%s) — falling back to CPU\n", gerr.c_str());
        flux2_vae_gpu_free(gw);
        return 1;
    }
    std::vector<float> raw;
    bool ok = flux2_vae_gpu_forward(gw, lat.data(), Hl, raw);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    flux2_vae_gpu_free(gw);
    if (!ok) {
        std::printf("flux2-vae: GPU forward failed — falling back to CPU\n");
        return 1;
    }
    float mn = raw[0], mx = raw[0];
    for (float v : raw) { if (v < mn) mn = v; if (v > mx) mx = v; }
    std::ofstream of(out_path, std::ios::binary);
    of.write((const char*)raw.data(), (std::streamsize)(raw.size() * 4));
    of.close();
    std::printf("flux2-vae: GPU decode latent [%d,%d,%d] -> [%d,%d] raw [%.3f, %.3f] in %.1fs -> %s\n",
                LAT_C, Hl, Hl, 16 * Hl, 16 * Hl, mn, mx, secs, out_path.c_str());
    return 0;
}

} // namespace ltx_strata