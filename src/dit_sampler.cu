// ============================================================================
// dit_sampler.cu — Step 7c-2: torch-CUDA-randn reproduction + RF flow step.
// See dit_sampler.hpp for the traced contract.
// ============================================================================
#include "dit_sampler.hpp"

#include <curand_kernel.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace ltx_strata {

namespace {

struct DevProps {
    int multiprocessor_count;
    int max_threads_per_sm;
    bool valid;
};

DevProps query_props() {
    static DevProps p = [] {
        DevProps r{};
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            r.multiprocessor_count = prop.multiProcessorCount;
            r.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
            r.valid = true;
        }
        return r;
    }();
    return p;
}

// torch calc_execution_policy: block=256, grid=min(SMs*(maxThr/256), ceil(numel/256))
void calc_grid(size_t numel, uint32_t& grid_x, uint32_t& block) {
    block = 256;
    uint64_t ceil_blocks = (static_cast<uint64_t>(numel) + block - 1) / block;
    DevProps p = query_props();
    uint64_t sm_blocks = 0;
    if (p.valid) {
        uint32_t blocks_per_sm = static_cast<uint32_t>(p.max_threads_per_sm) / block;
        sm_blocks = static_cast<uint64_t>(p.multiprocessor_count) * blocks_per_sm;
    }
    grid_x = static_cast<uint32_t>(std::min<uint64_t>(sm_blocks, ceil_blocks));
    if (grid_x == 0) grid_x = 1;
}

__global__ void ltx_randn_kernel(int numel, unsigned long long seed,
                                 unsigned long long offset, float* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, static_cast<unsigned long long>(idx), offset, &state);
    int BG = blockDim.x * gridDim.x;
    int rounded = ((numel - 1) / (BG * 4) + 1) * BG * 4;
    for (int li = idx; li < rounded; li += BG * 4) {
        float4 r = curand_normal4(&state);
        int l0 = li;
        int l1 = li + BG;
        int l2 = li + 2 * BG;
        int l3 = li + 3 * BG;
        if (l0 < numel) out[l0] = r.x;
        if (l1 < numel) out[l1] = r.y;
        if (l2 < numel) out[l2] = r.z;
        if (l3 < numel) out[l3] = r.w;
    }
}

__global__ void ltx_copy_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void ltx_rf_step_kernel(float* __restrict__ x, const float* __restrict__ x0,
                                   const float* __restrict__ noise, float sig, float sig_next,
                                   float eta, float s_noise, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // torch op order (sample_euler_ancestral_RF, eta=1, s_noise=1.0).
    // torch runs each op as a SEPARATE kernel (each rounded to f32) — so every
    // op here uses an explicit _rn intrinsic (immune to FMA contraction and
    // fast-math). This TU is compiled WITHOUT --use_fast_math so curand's
    // logf/sqrtf match torch's precise versions.
    float t_div = __fdiv_rn(sig_next, sig);          // sigmas[i+1] / sigmas[i]
    float t_sub = __fsub_rn(t_div, 1.0f);            // - 1
    float t_mul = __fmul_rn(t_sub, eta);             // * eta
    float downstep_ratio = __fadd_rn(1.0f, t_mul);   // 1 + ...
    float sigma_down = __fmul_rn(sig_next, downstep_ratio);
    float alpha_ip1 = __fsub_rn(1.0f, sig_next);
    float alpha_down = __fsub_rn(1.0f, sigma_down);
    float p_sq = __fmul_rn(sig_next, sig_next);      // **2 -> base*base
    float q_sq = __fmul_rn(sigma_down, sigma_down);
    float a_sq = __fmul_rn(alpha_ip1, alpha_ip1);
    float ad_sq = __fmul_rn(alpha_down, alpha_down);
    float qr = __fmul_rn(q_sq, a_sq);
    float qrad = __fdiv_rn(qr, ad_sq);
    float rc = __fsqrt_rn(__fsub_rn(p_sq, qrad));   // **0.5 -> sqrt_kernel_cuda
    float ratio = __fdiv_rn(sigma_down, sig);
    float t1 = __fmul_rn(ratio, x[i]);
    float omr = __fsub_rn(1.0f, ratio);
    float t2 = __fmul_rn(omr, x0[i]);
    float xi = __fadd_rn(t1, t2);
    float coeff = __fdiv_rn(alpha_ip1, alpha_down);
    float cx = __fmul_rn(coeff, xi);
    float ns = __fmul_rn(noise[i], s_noise);
    float nrc = __fmul_rn(ns, rc);
    x[i] = __fadd_rn(cx, nrc);
}

}  // namespace

uint64_t ltx_noise_counter_offset(size_t numel) {
    uint32_t grid_x = 0, block = 0;
    calc_grid(numel, grid_x, block);
    uint64_t denom = static_cast<uint64_t>(block) * grid_x * 4;
    return ((static_cast<uint64_t>(numel) - 1) / denom + 1) * 4;
}

int ltx_noise_cuda(float* out_dev, size_t numel, uint64_t seed, uint64_t draw_index) {
    if (!out_dev || numel == 0) return 1;
    uint32_t grid_x = 0, block = 0;
    calc_grid(numel, grid_x, block);
    uint64_t counter_offset = ltx_noise_counter_offset(numel);
    unsigned long long offset = static_cast<unsigned long long>(draw_index) * counter_offset;
    ltx_randn_kernel<<<grid_x, block, 0, nullptr>>>(
        static_cast<int>(numel), static_cast<unsigned long long>(seed), offset, out_dev);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ltx_noise_cuda: %s\n", cudaGetErrorString(err));
        return 2;
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 3;
}

int ltx_rf_step(float* x_dev, const float* x0_dev, const float* noise_dev, float sig,
                float sig_next, float eta, float s_noise, size_t n) {
    if (!x_dev || !x0_dev || !noise_dev || n == 0) return 1;
    if (sig_next == 0.0f) {  // final step: x = denoised
        int block = 256;
        int grid = static_cast<int>((n + block - 1) / block);
        ltx_copy_kernel<<<grid, block>>>(x_dev, x0_dev, static_cast<int>(n));
        return cudaDeviceSynchronize() == cudaSuccess ? 0 : 3;
    }
    int block = 256;
    int grid = static_cast<int>((n + block - 1) / block);
    ltx_rf_step_kernel<<<grid, block>>>(x_dev, x0_dev, noise_dev, sig, sig_next, eta, s_noise,
                                        static_cast<int>(n));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ltx_rf_step: %s\n", cudaGetErrorString(err));
        return 2;
    }
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 3;
}

void ltx_denoise_f32(const float* x, const uint16_t* v_bf16, float sigma, float* x0, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u = static_cast<uint32_t>(v_bf16[i]) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        x0[i] = x[i] - v * sigma;
    }
}

}  // namespace ltx_strata