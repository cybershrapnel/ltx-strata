// ltx-strata :: gemma4.cu — gemma4-12B-LTX text encoder FORWARD (LTX-2.5 front-end).
//
// Mirrors gemma3.cu's structure (host-weight streaming, 49-tap capture,
// split-half dual-theta RoPE, GQA causal attention) with the gemma4-12B deltas
// (full spec in gemma4.hpp):
//   - per-layer attention geometry: sliding 16/8/256 (+v_proj, window 1024)
//     vs global 16/1/512 (NO v_proj — k_eq_v: V = weightless RMSNorm(raw K
//     projection), gemma4.py:219-222; partial rotary RoPE theta 1e6, 64 of
//     256 pairs rotated, rest identity)
//   - per-layer `layer_scalar` bf16 multiplied into the block OUTPUT after both
//     residuals (gemma4.py:362-363) — captured taps include it
//   - norms applied AS-IS (comfy llama.py RMSNorm add=False; NO +1 folding)
// Weights are zero-copy refs into the mapped safetensors (gemma4.cpp); each
// linear streams host->device per use (lin_fwd), so device peak stays ~120 MB.
// Numerics mirror comfy: bf16 activations, f32-accumulate GEMM (one rounding),
// f32 attention math with one bf16 store rounding, split-half RoPE.
#include "gemma4.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

namespace ltx_strata {

// ---- device-side bf16<->f32 (same helpers as gemma3.cu) ----
__device__ __forceinline__ float d_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ uint16_t d_f32_to_bf16(float f) {  // RNE
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static uint16_t d_f32_to_bf16_host(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

#define GA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "gemma4 fwd CUDA err %s @ %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    return Gemma4Status::ERR_CUDA; } } while (0)

// layer_scalar (gemma4.py:362-363): x[i] = bf16(f32(x[i]) * f32(scalar[0])) —
// torch mul semantics (f32 compute, single rounding).
__global__ void k_layer_scalar_mul(uint16_t* __restrict__ x, const uint16_t* __restrict__ scalar, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = d_bf16_to_f32(scalar[0]);
        x[i] = d_f32_to_bf16(d_bf16_to_f32(x[i]) * s);
    }
}

// Fused GQA causal attention — gemma3's kernel generalized to per-layer
// geometry (NH/NKV/HD as runtime args). One block per query head.
// q [S,NH,HD], k/v [S,NKV,HD], out [S,NH,HD], all bf16. Causal (j<=i,
// j>=pad_start); sliding_window>0 && S>window adds j>=i-window. f32 math,
// one bf16 rounding on store.
__global__ void gemma4_gqa_attention_kernel(const uint16_t* __restrict__ q,
                                            const uint16_t* __restrict__ k,
                                            const uint16_t* __restrict__ v,
                                            uint16_t* __restrict__ out,
                                            int S, int NH, int NKV, int HD,
                                            int sliding_window, int pad_start, float qk_scale) {
    int h = blockIdx.x;
    int kv = h / (NH / NKV);            // GQA repeat (sliding 16/8 -> h/2; global 16/1 -> 0)
    const float scale = qk_scale;       // 1.0 — HF/comfy gemma4 attention is unscaled
    extern __shared__ float scores[];   // ONE row [S] (S*S would exceed shmem -> silent fail)
    int tid = threadIdx.x;
    for (int i = 0; i < S; i++) {
        const uint16_t* qp = q + (size_t)i * NH * HD + (size_t)h * HD;
        for (int j = tid; j < S; j += blockDim.x) {
            bool ok = (j <= i) && (j >= pad_start);
            if (sliding_window > 0 && S > sliding_window) ok = ok && (j >= i - sliding_window);
            if (!ok) { scores[j] = -1e30f; continue; }
            const uint16_t* kp = k + (size_t)j * NKV * HD + (size_t)kv * HD;
            float acc = 0.f;
            for (int d = 0; d < HD; d++) acc += d_bf16_to_f32(qp[d]) * d_bf16_to_f32(kp[d]);
            scores[j] = acc * scale;
        }
        __syncthreads();
        if (tid == 0) {
            float mx = -1e30f;
            for (int j = 0; j < S; j++) mx = fmaxf(mx, scores[j]);
            float sum = 0.f;
            for (int j = 0; j < S; j++) { scores[j] = __expf(scores[j] - mx); sum += scores[j]; }
            float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
            for (int j = 0; j < S; j++) scores[j] *= inv;
        }
        __syncthreads();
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

// build_rope_rot — gemma3's builder + n_angles for PARTIAL rotary: pairs j >=
// n_angles get inv_freq 0 -> identity rotation (gemma4 global layers rotate
// only int(partial_rotary_factor * HD / 2) pairs; gemma4.py:398-407).
static std::vector<uint16_t> build_rope_rot(int S, int n_heads_out, double theta, double rope_scale, int HD, int n_angles) {
    int half = HD / 2;
    std::vector<double> inv_freq(half);
    for (int j = 0; j < half; j++)
        inv_freq[j] = (j < n_angles) ? 1.0 / std::pow(theta, (2.0 * j) / (double)HD) / rope_scale : 0.0;
    std::vector<uint16_t> rot((size_t)S * n_heads_out * half * 4);
    for (int s = 0; s < S; s++) {
        for (int j = 0; j < half; j++) {
            double ang = (double)s * inv_freq[j];
            float c = (float)std::cos(ang), sn = (float)std::sin(ang);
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
// gemm_bf16_bias_bf16out_bt with a zero bias (gemma4 linears are bias-free).
static bool lin_fwd(const uint16_t* w_host, size_t w_n,
                    const uint16_t* A, uint16_t* C,
                    int M, int K, int N, uint16_t* zero_bias, cudaStream_t stream) {
    uint16_t* w_dev = nullptr;
    cudaMalloc(&w_dev, w_n * 2);
    cudaMemcpy(w_dev, w_host, w_n * 2, cudaMemcpyHostToDevice);
    KernelStatus ks = gemm_bf16_bias_bf16out_bt(
        (const __nv_bfloat16*)A, (const __nv_bfloat16*)w_dev, zero_bias,
        C, M, K, N, stream);
    cudaError_t ce = cudaGetLastError();
    cudaFree(w_dev);
    if (ks != KernelStatus::OK) {
        std::fprintf(stderr, "gemma4 lin_fwd gemm FAIL ks=%d M=%d K=%d N=%d cuda=%s\n",
                     (int)ks, M, K, N, cudaGetErrorString(ce));
    }
    return ks != KernelStatus::OK;
}

Gemma4Status gemma4_forward(const Gemma4Weights& w, const int32_t* tokens, int S,
                            uint16_t* hidden_out, cudaStream_t stream, int pad_start) {
    if (S <= 0 || !tokens || !hidden_out) return Gemma4Status::ERR_ARG;
    const int H = w.hidden, I = w.intermediate, NL = w.n_layers;

    // ---- host embedding gather, sqrt(H)-scaled (comfy _make_scaled_embedding /
    //      HF ScaledWordEmbedding: embed_scale is cast to the weight dtype first
    //      -> bf16(sqrt(3840)) = 62.0 exactly; f32 mul, one RNE rounding)
    const float escale = bf16_to_f32_host(f32_to_bf16_rne(std::sqrt((float)H)));
    std::vector<uint16_t> x_host((size_t)S * H);
    for (int s = 0; s < S; s++) {
        int32_t t = tokens[s];
        if (t < 0 || t >= w.vocab) t = 0;
        for (int d = 0; d < H; d++) {
            float f = bf16_to_f32_host(w.embed[(size_t)t * H + d]);
            x_host[(size_t)s * H + d] = f32_to_bf16_rne(f * escale);
        }
    }

    // ---- device buffers (max geometry: q/attn 16*512=8192, k/v 8*256=2048) ----
    const int QO_MAX = 16 * 512;
    const int KVO_MAX = 8 * 256;
    uint16_t *x=nullptr,*h=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*attn=nullptr,
             *gate=nullptr,*up=nullptr,*m=nullptr,*down=nullptr,*o=nullptr,*zero_bias=nullptr;
    uint16_t *rot_sl_q=nullptr,*rot_sl_k=nullptr,*rot_gl_q=nullptr,*rot_gl_k=nullptr;
    std::vector<void*> bufs;
    auto alloc16 = [&](size_t elems)->uint16_t*{ uint16_t* p=nullptr; cudaMalloc(&p, elems*2); if(p) bufs.push_back(p); return p; };
    auto free_all = [&](){ for (void* p : bufs) if(p) cudaFree(p); };
    x    = alloc16((size_t)S*H);
    h    = alloc16((size_t)S*H);
    q    = alloc16((size_t)S*QO_MAX);
    k    = alloc16((size_t)S*KVO_MAX);
    v    = alloc16((size_t)S*KVO_MAX);
    attn = alloc16((size_t)S*QO_MAX);
    gate = alloc16((size_t)S*I);
    up   = alloc16((size_t)S*I);
    m    = alloc16((size_t)S*I);
    down = alloc16((size_t)S*H);
    o    = alloc16((size_t)S*H);
    zero_bias = alloc16(I); cudaMemset(zero_bias, 0, I*2);  // largest N across linears is I

    cudaMemcpy(x, x_host.data(), (size_t)S*H*2, cudaMemcpyHostToDevice);

    // ---- RoPE rot matrices (gemma4.py:398-407) ----
    // sliding: theta 1e4, scale 1, HD 256, FULL (128 pairs)
    // global:  theta 1e6, scale 1, HD 512, PARTIAL int(0.25*512/2)=64 pairs
    const int gHD = 512;
    const int g_angles = (int)(w.partial_rotary_factor * (double)gHD / 2.0);
    {
        auto rq = build_rope_rot(S, 16, w.rope_theta_sliding, 1.0, 256, 128);
        auto rk = build_rope_rot(S, 8, w.rope_theta_sliding, 1.0, 256, 128);
        auto gq = build_rope_rot(S, 16, w.rope_theta_global, 1.0, gHD, g_angles);
        auto gk = build_rope_rot(S, 1, w.rope_theta_global, 1.0, gHD, g_angles);
        rot_sl_q = alloc16(rq.size()); cudaMemcpy(rot_sl_q, rq.data(), rq.size()*2, cudaMemcpyHostToDevice);
        rot_sl_k = alloc16(rk.size()); cudaMemcpy(rot_sl_k, rk.data(), rk.size()*2, cudaMemcpyHostToDevice);
        rot_gl_q = alloc16(gq.size()); cudaMemcpy(rot_gl_q, gq.data(), gq.size()*2, cudaMemcpyHostToDevice);
        rot_gl_k = alloc16(gk.size()); cudaMemcpy(rot_gl_k, gk.data(), gk.size()*2, cudaMemcpyHostToDevice);
    }
    GA_CHECK(cudaDeviceSynchronize());

    // ---- norm weights -> device (AS-IS, no +1 folding; tiny) ----
    std::vector<uint16_t*> d_input_ln(NL), d_q_norm(NL), d_k_norm(NL),
                          d_post_attn_ln(NL), d_pre_ff_ln(NL), d_post_ff_ln(NL),
                          d_layer_scalar(NL);
    auto copy_norm = [&](const uint16_t* host, size_t n)->uint16_t*{
        uint16_t* d=nullptr; cudaMalloc(&d, n*2); cudaMemcpy(d, host, n*2, cudaMemcpyHostToDevice);
        if(d) bufs.push_back(d); return d;
    };
    for (int i = 0; i < NL; i++) {
        const Gemma4LayerW& L = w.layers[i];
        d_input_ln[i]     = copy_norm(L.input_ln, H);
        d_q_norm[i]       = copy_norm(L.q_norm, L.head_dim);
        d_k_norm[i]       = copy_norm(L.k_norm, L.head_dim);
        d_post_attn_ln[i] = copy_norm(L.post_attn_ln, H);
        d_pre_ff_ln[i]    = copy_norm(L.pre_ff_ln, H);
        d_post_ff_ln[i]   = copy_norm(L.post_ff_ln, H);
        d_layer_scalar[i] = copy_norm(L.layer_scalar, 1);
    }
    uint16_t* d_final_norm = copy_norm(w.final_norm, H);  // tap 48 = norm(L47 out)

    size_t shmem = (size_t)S * sizeof(float);  // ONE row of scores
    for (int i = 0; i < NL; i++) {
        const Gemma4LayerW& L = w.layers[i];
        const int NH = L.n_heads, NKV = L.n_kv_heads, HD = L.head_dim;
        const int QO = NH * HD, KVO = NKV * HD;
        const bool sliding = (L.sliding_window > 0);

        // tap i = x BEFORE layer i (includes layer i-1's layer_scalar scaling —
        // gemma4.py:567-569 captures at the top of the layer loop)
        cudaMemcpy(&hidden_out[(size_t)i * S * H], x, (size_t)S*H*2, cudaMemcpyDeviceToDevice);

        // input_layernorm
        rms_norm_weighted_bf16_gpu(x, d_input_ln[i], h, S, H, w.rms_eps);
        // q/k projections (bias-free)
        if (lin_fwd(L.q.w, (size_t)QO*H, h, q, S, H, QO, zero_bias, stream)) { free_all(); return Gemma4Status::ERR_CUDA; }
        if (lin_fwd(L.k.w, (size_t)KVO*H, h, k, S, H, KVO, zero_bias, stream)) { free_all(); return Gemma4Status::ERR_CUDA; }
        if (sliding) {
            if (lin_fwd(L.v.w, (size_t)KVO*H, h, v, S, H, KVO, zero_bias, stream)) { free_all(); return Gemma4Status::ERR_CUDA; }
            // v_norm (ALL layers, comfy `xv = rms_norm(xv)` == HF value_states =
            // self.v_norm(...)): sliding V = weightless RMSNorm(v_proj output).
            rms_norm_bf16_gpu(v, v, (size_t)S*NKV, HD, w.rms_eps);
        } else {
            // k_eq_v (gemma4.py:219-222, HF :411-418): V = weightless RMSNorm(raw
            // K projection), computed BEFORE k_norm overwrites the raw K.
            // rows = S*NKV (NKV=1), D = HD.
            rms_norm_bf16_gpu(k, v, (size_t)S*NKV, HD, w.rms_eps);
        }
        // q/k norm over head_dim (rows = S*heads, D = HD), in place
        rms_norm_weighted_bf16_gpu(q, d_q_norm[i], q, (size_t)S*NH, HD, w.rms_eps);
        rms_norm_weighted_bf16_gpu(k, d_k_norm[i], k, (size_t)S*NKV, HD, w.rms_eps);
        // rope: sliding -> theta 1e4 full HD256; global -> theta 1e6 partial HD512
        {
            const uint16_t* rq = sliding ? rot_sl_q : rot_gl_q;
            const uint16_t* rk = sliding ? rot_sl_k : rot_gl_k;
            uint16_t* tq=nullptr; cudaMalloc(&tq, (size_t)S*QO*2);
            rope_split_half_bf16_gpu(q, rq, tq, (size_t)S*NH, HD);
            cudaMemcpy(q, tq, (size_t)S*QO*2, cudaMemcpyDeviceToDevice); cudaFree(tq);
            uint16_t* tk=nullptr; cudaMalloc(&tk, (size_t)S*KVO*2);
            rope_split_half_bf16_gpu(k, rk, tk, (size_t)S*NKV, HD);
            cudaMemcpy(k, tk, (size_t)S*KVO*2, cudaMemcpyDeviceToDevice); cudaFree(tk);
        }
        // GQA causal attention (+ pad-key mask), per-layer geometry
        gemma4_gqa_attention_kernel<<<NH, 256, shmem, stream>>>(q, k, v, attn, S, NH, NKV, HD,
            sliding ? L.sliding_window : 0, pad_start, w.attn_scale);
        { cudaError_t lerr = cudaGetLastError();
          if (lerr != cudaSuccess) {
              std::fprintf(stderr, "gemma4 attn kernel launch FAIL (layer %d): %s\n",
                           i, cudaGetErrorString(lerr));
              free_all(); return Gemma4Status::ERR_CUDA; } }
        // o projection
        if (lin_fwd(L.o.w, (size_t)H*QO, attn, o, S, QO, H, zero_bias, stream)) { free_all(); return Gemma4Status::ERR_CUDA; }
        rms_norm_weighted_bf16_gpu(o, d_post_attn_ln[i], o, S, H, w.rms_eps);
        residual_add_bf16_gpu(x, o, (size_t)S*H);
        // MLP (gelu-tanh gated)
        rms_norm_weighted_bf16_gpu(x, d_pre_ff_ln[i], h, S, H, w.rms_eps);
        if (lin_fwd(L.gate.w, (size_t)I*H, h, gate, S, H, I, zero_bias, stream)) { free_all(); return Gemma4Status::ERR_CUDA; }
        if (lin_fwd(L.up.w, (size_t)I*H, h, up, S, H, I, zero_bias, stream)) { free_all(); return Gemma4Status::ERR_CUDA; }
        gelu_tanh_bf16_gpu(gate, gate, (size_t)S*I);
        elem_mul_bf16_gpu(gate, up, m, (size_t)S*I);
        if (lin_fwd(L.down.w, (size_t)H*I, m, down, S, I, H, zero_bias, stream)) { free_all(); return Gemma4Status::ERR_CUDA; }
        rms_norm_weighted_bf16_gpu(down, d_post_ff_ln[i], down, S, H, w.rms_eps);
        residual_add_bf16_gpu(x, down, (size_t)S*H);
        // layer_scalar (gemma4.py:362-363): block output *= per-layer scalar
        {
            size_t n = (size_t)S*H;
            int blocks = (int)((n + 255) / 256);
            k_layer_scalar_mul<<<blocks, 256, 0, stream>>>(x, d_layer_scalar[i], n);
            cudaError_t lerr = cudaGetLastError();
            if (lerr != cudaSuccess) {
                std::fprintf(stderr, "gemma4 layer_scalar FAIL (layer %d): %s\n", i, cudaGetErrorString(lerr));
                free_all(); return Gemma4Status::ERR_CUDA;
            }
        }
    }
    // tap 48 = norm(output of layer 47, after its layer_scalar) — the reference
    // 49-tuple's last entry IS the final-normed hidden state (== last_hidden_state);
    // verified by the HF parity run (raw tap48 relL2 ~1.0 vs normed at noise level).
    cudaMemcpy(&hidden_out[(size_t)NL * S * H], x, (size_t)S*H*2, cudaMemcpyDeviceToDevice);
    rms_norm_weighted_bf16_gpu(x, d_final_norm, &hidden_out[(size_t)NL * S * H], S, H, w.rms_eps);

    cudaDeviceSynchronize();
    free_all();
    return Gemma4Status::OK;
}

} // namespace ltx_strata
