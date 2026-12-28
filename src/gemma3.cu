// ltx-strata :: gemma3.cu — gemma3-12B text encoder FORWARD (T2V front-end).
//
// Implements the 48-layer TransformerBlockGemma2 forward + 49-tap capture that
// comfy.text_encoders.llama.Llama2_.forward(intermediate_output="all") produces
// and lt.LTXAVTEModel.encode_token_weights feeds to DualLinearProjection.
//
// Strategy (host has 256 GB RAM, GPU 11 GB): gemma3_load(dequant_all=true) has
// already materialized every linear as owned bf16 in HOST RAM. The forward keeps
// the whole model in host RAM and streams ONE layer's 7 weights to a device ring
// buffer per layer, so peak device weight memory is ~450 MB regardless of size.
// This is a one-time-per-prompt encode, so PCIe streaming cost is acceptable.
//
// Tap order (pinned vs llama.py:1137-1198 + sd1_clip.py:283, layer_norm_hidden_state
// =False so final_layer_norm_intermediate is skipped):
//   tap 0        = embedding (input to layer 0)
//   tap i (1..47)= output of layer i-1  (captured BEFORE layer i runs)
//   tap 48       = norm(output of layer 47)   <- the only normalized tap
// Output: hidden_out [49, S, 3840] bf16 (device), the DualLinearProjection input.
//
// Numerics mirror comfy: bf16 activations, f32 accumulate GEMM (one rounding),
// RMSNorm weight+1.0 folded at load, split-half RoPE (dual theta), GQA 16q/8kv
// (head h -> kv h/2), causal mask (+ sliding window for S>1024 on sliding layers).
#include "gemma3.hpp"
#include "kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

namespace ltx_strata {

// ---- device-side bf16<->f32 ----
__device__ __forceinline__ float d_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {  // RNE
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

#define GA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "gemma3 fwd CUDA err %s @ %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    return Gemma3Status::ERR_CUDA; } } while (0)

// ---------------------------------------------------------------------------
// Fused GQA causal attention. One block per query head. q [S,16,256],
// k/v [S,8,256] (bf16, head-major within the row: row s, head h at s*H*256+h*256).
// out [S,16,256]. scale = 1/sqrt(256). Causal (j<=i); if sliding_window>0 and
// S>window, also j>=i-window. Computed in f32, single bf16 rounding on store.
// ---------------------------------------------------------------------------
__global__ void gemma3_gqa_attention_kernel(const uint16_t* __restrict__ q,
                                            const uint16_t* __restrict__ k,
                                            const uint16_t* __restrict__ v,
                                            uint16_t* __restrict__ out,
                                            int S, int sliding_window, int pad_start) {
    const int NH = 16, NKV = 8, HD = 256;
    int h = blockIdx.x;                 // query head 0..15
    int kv = h / (NH / NKV);            // GQA: h -> h/2 (matches SDPA enable_gqa repeat)
    const float scale = rsqrtf((float)HD);  // 1/sqrt(head_dim), matches SDPA

    // ONE row of scores [S] is enough: each query row's softmax is independent and
    // rows are processed sequentially below. (A previous version allocated S*S floats
    // = 4 MB of dynamic shared memory, which exceeds any GPU's per-block limit and
    // made the launch fail SILENTLY — no cudaFuncSetAttribute opt-in, no error check.)
    extern __shared__ float scores[];   // [S]

    int tid = threadIdx.x;
    for (int i = 0; i < S; i++) {
        // q row i for head h (read straight from global; L1/L2 caches it across j).
        const uint16_t* qp = q + (size_t)i * NH * HD + (size_t)h * HD;
        // scores[j] for j in 0..S-1, parallel over j.
        for (int j = tid; j < S; j += blockDim.x) {
            // causal (j<=i) AND key is a real token (j>=pad_start): comfy masks the
            // left-pad tokens out of attention via attention_mask (llama.py:1097).
            bool ok = (j <= i) && (j >= pad_start);
            if (sliding_window > 0 && S > sliding_window) ok = ok && (j >= i - sliding_window);
            if (!ok) { scores[j] = -1e30f; continue; }
            const uint16_t* kp = k + (size_t)j * NKV * HD + (size_t)kv * HD;
            float acc = 0.f;
            #pragma unroll
            for (int d = 0; d < HD; d++) acc += d_bf16_to_f32(qp[d]) * d_bf16_to_f32(kp[d]);
            scores[j] = acc * scale;
        }
        __syncthreads();
        // softmax over the row (single thread; S=1024 -> cheap vs the dot products)
        if (tid == 0) {
            float mx = -1e30f;
            for (int j = 0; j < S; j++) mx = fmaxf(mx, scores[j]);
            float sum = 0.f;
            for (int j = 0; j < S; j++) { scores[j] = __expf(scores[j] - mx); sum += scores[j]; }
            float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
            for (int j = 0; j < S; j++) scores[j] *= inv;
        }
        __syncthreads();
        // out[i, h, :] = sum_j P[j] * v[j, kv, :]
        for (int d = tid; d < HD; d += blockDim.x) {
            float acc = 0.f;
            for (int j = 0; j < S; j++) {
                float p = scores[j];
                if (p != 0.f) acc += p * d_bf16_to_f32(v[(size_t)j * NKV * HD + (size_t)kv * HD + d]);
            }
            out[(size_t)i * NH * HD + (size_t)h * HD + d] = d_f32_to_bf16(acc);
        }
        __syncthreads();
    }
}

// host RNE bf16
static uint16_t d_f32_to_bf16_host(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// ---------------------------------------------------------------------------
// Host: build the split-half RoPE rotation matrices for one theta group.
// matrix[s, j] = [[cos, -sin], [sin, cos]] with ang = s * inv_freq[j],
// inv_freq[j] = 1 / (theta^(2j/HD)) / rope_scale. Stored row-major [S, HD/2, 2, 2].
// Returns a host vector sized (rows * HD/2 * 4) where rows = S * n_heads_out
// (each head row repeats the position's matrix — rope_split_half is per-row).
// ---------------------------------------------------------------------------
static std::vector<uint16_t> build_rope_rot(int S, int n_heads_out, double theta, double rope_scale, int HD) {
    int half = HD / 2;                       // 128
    std::vector<double> inv_freq(half);
    for (int j = 0; j < half; j++)
        inv_freq[j] = 1.0 / std::pow(theta, (2.0 * j) / (double)HD) / rope_scale;
    std::vector<uint16_t> rot((size_t)S * n_heads_out * half * 4);
    for (int s = 0; s < S; s++) {
        for (int j = 0; j < half; j++) {
            double ang = (double)s * inv_freq[j];
            float c = (float)std::cos(ang), sn = (float)std::sin(ang);
            // [[c, -sn], [sn, c]] row-major
            uint16_t m[4] = { d_f32_to_bf16_host(c), d_f32_to_bf16_host(-sn),
                              d_f32_to_bf16_host(sn), d_f32_to_bf16_host(c) };
            for (int hh = 0; hh < n_heads_out; hh++) {
                size_t base = (((size_t)s * n_heads_out + hh) * half + j) * 4;
                memcpy(&rot[base], m, sizeof(m));
            }
        }
    }
    return rot;
}

// Forward a single weight [out,in] bf16 (host) -> device via A(M,K)@B(N,K)^T.
// Uses gemm_bf16_bias_bf16out_bt with a zero bias (gemma3 linears are bias-free).
static bool lin_fwd(const uint16_t* w_host, size_t w_n,  // true = error
                    const uint16_t* A, uint16_t* C,
                    int M, int K, int N, uint16_t* zero_bias, cudaStream_t stream) {
    // copy weight to a device buffer
    uint16_t* w_dev = nullptr;
    cudaMalloc(&w_dev, w_n * 2);
    cudaMemcpy(w_dev, w_host, w_n * 2, cudaMemcpyHostToDevice);
    KernelStatus ks = gemm_bf16_bias_bf16out_bt(
        (const __nv_bfloat16*)A, (const __nv_bfloat16*)w_dev, zero_bias,
        C, M, K, N, stream);
    cudaError_t ce = cudaGetLastError();
    cudaFree(w_dev);
    if (ks != KernelStatus::OK) {
        std::fprintf(stderr, "gemma3 lin_fwd gemm FAIL ks=%d M=%d K=%d N=%d cuda=%s\n",
                     (int)ks, M, K, N, cudaGetErrorString(ce));
    }
    return ks != KernelStatus::OK;
}

Gemma3Status gemma3_forward(const Gemma3Weights& w, const int32_t* tokens, int S,
                            uint16_t* hidden_out, cudaStream_t stream, int pad_start) {
    if (S <= 0 || !tokens || !hidden_out) return Gemma3Status::ERR_ARG;
    const int H = w.hidden, I = w.intermediate, NL = w.n_layers;
    const int NH = w.n_heads, NKV = w.n_kv_heads, HD = w.head_dim;
    const int QO = NH * HD;    // 4096
    const int KVO = NKV * HD;  // 2048

    // ---- host embedding gather: x [S, H] (already sqrt(H)-scaled at load) ----
    std::vector<uint16_t> x_host((size_t)S * H);
    for (int s = 0; s < S; s++) {
        int32_t t = tokens[s];
        if (t < 0 || t >= w.vocab) t = 0;
        memcpy(&x_host[(size_t)s * H], &w.embed[(size_t)t * H], H * 2);
    }

    // ---- device activation buffers (tracked in bufs so free_all releases them) ----
    uint16_t *x=nullptr,*h=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*attn=nullptr,
             *gate=nullptr,*up=nullptr,*m=nullptr,*down=nullptr,*o=nullptr,*zero_bias=nullptr;
    uint16_t *rot_q0=nullptr,*rot_k0=nullptr,*rot_q1=nullptr,*rot_k1=nullptr;
    std::vector<void*> bufs;
    auto alloc16 = [&](size_t elems)->uint16_t*{ uint16_t* p=nullptr; cudaMalloc(&p, elems*2); if(p) bufs.push_back(p); return p; };
    auto free_all = [&](){ for (void* p : bufs) if(p) cudaFree(p); };
    x    = alloc16((size_t)S*H);
    h    = alloc16((size_t)S*H);
    q    = alloc16((size_t)S*QO);
    k    = alloc16((size_t)S*KVO);
    v    = alloc16((size_t)S*KVO);
    attn = alloc16((size_t)S*QO);
    gate = alloc16((size_t)S*I);
    up   = alloc16((size_t)S*I);
    m    = alloc16((size_t)S*I);
    down = alloc16((size_t)S*H);
    o    = alloc16((size_t)S*H);
    zero_bias = alloc16(I); cudaMemset(zero_bias, 0, I*2);  // largest N across linears is I

    cudaMemcpy(x, x_host.data(), (size_t)S*H*2, cudaMemcpyHostToDevice);

    // ---- RoPE rot matrices: group0 theta=1e6 scale=8 (non-sliding), group1 theta=1e4 scale=1 (sliding)
    {
        auto r0q = build_rope_rot(S, NH, 1e6, 8.0, HD);
        auto r0k = build_rope_rot(S, NKV, 1e6, 8.0, HD);
        auto r1q = build_rope_rot(S, NH, 1e4, 1.0, HD);
        auto r1k = build_rope_rot(S, NKV, 1e4, 1.0, HD);
        rot_q0 = alloc16(r0q.size()); cudaMemcpy(rot_q0, r0q.data(), r0q.size()*2, cudaMemcpyHostToDevice);
        rot_k0 = alloc16(r0k.size()); cudaMemcpy(rot_k0, r0k.data(), r0k.size()*2, cudaMemcpyHostToDevice);
        rot_q1 = alloc16(r1q.size()); cudaMemcpy(rot_q1, r1q.data(), r1q.size()*2, cudaMemcpyHostToDevice);
        rot_k1 = alloc16(r1k.size()); cudaMemcpy(rot_k1, r1k.data(), r1k.size()*2, cudaMemcpyHostToDevice);
    }
    GA_CHECK(cudaDeviceSynchronize());  // isolate: all setup uploads done

    // ---- Copy all norm weights to device (tiny ~1.5MB; GPU kernels need device ptrs,
    //      but gemma3_load leaves them as HOST bf16 pointers). ----
    std::vector<uint16_t*> d_input_ln(NL), d_q_norm(NL), d_k_norm(NL),
                          d_post_attn_ln(NL), d_pre_ff_ln(NL), d_post_ff_ln(NL);
    auto copy_norm = [&](const uint16_t* host, size_t n)->uint16_t*{
        uint16_t* d=nullptr; cudaMalloc(&d, n*2); cudaMemcpy(d, host, n*2, cudaMemcpyHostToDevice);
        if(d) bufs.push_back(d); return d;
    };
    for (int i = 0; i < NL; i++) {
        d_input_ln[i]     = copy_norm(w.layers[i].input_ln, H);
        d_q_norm[i]       = copy_norm(w.layers[i].q_norm, HD);
        d_k_norm[i]       = copy_norm(w.layers[i].k_norm, HD);
        d_post_attn_ln[i] = copy_norm(w.layers[i].post_attn_ln, H);
        d_pre_ff_ln[i]    = copy_norm(w.layers[i].pre_ff_ln, H);
        d_post_ff_ln[i]   = copy_norm(w.layers[i].post_ff_ln, H);
    }
    uint16_t* d_final_norm = copy_norm(w.final_norm, H);

    // ---- per-layer scratch for weight streaming (reuse one buffer per linear) ----
    // We stream each linear's host bf16 weight straight through lin_fwd (malloc/copy/free
    // inside), which keeps device peak low. zero_bias sized for the largest N (QO).

    size_t shmem = (size_t)S * sizeof(float);  // ONE row of scores (was S*S = 4 MB -> silent launch failure)
    for (int i = 0; i < NL; i++) {
        const Gemma3LayerW& L = w.layers[i];
        // tap i = x BEFORE layer i
        cudaMemcpy(&hidden_out[(size_t)i * S * H], x, (size_t)S*H*2, cudaMemcpyDeviceToDevice);

        // input_layernorm
        rms_norm_weighted_bf16_gpu(x, d_input_ln[i], h, S, H, w.rms_eps);
        // qkv projections (no bias)
        if (lin_fwd(L.q.bf16, (size_t)L.q.out*L.q.in, h, q, S, H, QO, zero_bias, stream)) { free_all(); return Gemma3Status::ERR_CUDA; }
        if (lin_fwd(L.k.bf16, (size_t)L.k.out*L.k.in, h, k, S, H, KVO, zero_bias, stream)) { free_all(); return Gemma3Status::ERR_CUDA; }
        if (lin_fwd(L.v.bf16, (size_t)L.v.out*L.v.in, h, v, S, H, KVO, zero_bias, stream)) { free_all(); return Gemma3Status::ERR_CUDA; }
        // q/k norm over head_dim (rows = S*heads, D = HD)
        rms_norm_weighted_bf16_gpu(q, d_q_norm[i], q, (size_t)S*NH, HD, w.rms_eps);
        rms_norm_weighted_bf16_gpu(k, d_k_norm[i], k, (size_t)S*NKV, HD, w.rms_eps);
        // rope: sliding layers use group1 (theta 1e4), others group0 (theta 1e6 x8)
        const uint16_t* rq = (L.sliding_window > 0) ? rot_q1 : rot_q0;
        const uint16_t* rk = (L.sliding_window > 0) ? rot_k1 : rot_k0;
        {
            uint16_t* tq=nullptr; cudaMalloc(&tq, (size_t)S*QO*2);
            rope_split_half_bf16_gpu(q, rq, tq, (size_t)S*NH, HD);
            cudaMemcpy(q, tq, (size_t)S*QO*2, cudaMemcpyDeviceToDevice); cudaFree(tq);
            uint16_t* tk=nullptr; cudaMalloc(&tk, (size_t)S*KVO*2);
            rope_split_half_bf16_gpu(k, rk, tk, (size_t)S*NKV, HD);
            cudaMemcpy(k, tk, (size_t)S*KVO*2, cudaMemcpyDeviceToDevice); cudaFree(tk);
        }
        // GQA causal attention (+ pad-key mask)
        gemma3_gqa_attention_kernel<<<NH, 256, shmem, stream>>>(q, k, v, attn, S,
            (L.sliding_window > 0) ? L.sliding_window : 0, pad_start);
        { cudaError_t lerr = cudaGetLastError();
          if (lerr != cudaSuccess) {
              std::fprintf(stderr, "gemma3 attn kernel launch FAIL (layer %d): %s\n",
                           i, cudaGetErrorString(lerr));
              free_all(); return Gemma3Status::ERR_CUDA; } }
        // o projection
        if (lin_fwd(L.o.bf16, (size_t)L.o.out*L.o.in, attn, o, S, QO, H, zero_bias, stream)) { free_all(); return Gemma3Status::ERR_CUDA; }
        rms_norm_weighted_bf16_gpu(o, d_post_attn_ln[i], o, S, H, w.rms_eps);
        residual_add_bf16_gpu(x, o, (size_t)S*H);
        // MLP
        rms_norm_weighted_bf16_gpu(x, d_pre_ff_ln[i], h, S, H, w.rms_eps);
        if (lin_fwd(L.gate.bf16, (size_t)L.gate.out*L.gate.in, h, gate, S, H, I, zero_bias, stream)) { free_all(); return Gemma3Status::ERR_CUDA; }
        if (lin_fwd(L.up.bf16, (size_t)L.up.out*L.up.in, h, up, S, H, I, zero_bias, stream)) { free_all(); return Gemma3Status::ERR_CUDA; }
        gelu_tanh_bf16_gpu(gate, gate, (size_t)S*I);
        elem_mul_bf16_gpu(gate, up, m, (size_t)S*I);
        if (lin_fwd(L.down.bf16, (size_t)L.down.out*L.down.in, m, down, S, I, H, zero_bias, stream)) { free_all(); return Gemma3Status::ERR_CUDA; }
        rms_norm_weighted_bf16_gpu(down, d_post_ff_ln[i], down, S, H, w.rms_eps);
        residual_add_bf16_gpu(x, down, (size_t)S*H);
    }
    // tap 48 = norm(output of layer 47)
    cudaMemcpy(&hidden_out[(size_t)NL * S * H], x, (size_t)S*H*2, cudaMemcpyDeviceToDevice);
    rms_norm_weighted_bf16_gpu(x, d_final_norm, &hidden_out[(size_t)NL * S * H], S, H, w.rms_eps);

    cudaDeviceSynchronize();
    free_all();
    return Gemma3Status::OK;
}

} // namespace ltx_strata