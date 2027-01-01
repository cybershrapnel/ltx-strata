// flux2_te_gpu.cu — FLUX.2 Klein Qwen3-4B text encoder FORWARD (GPU, S6-1).
//
// GPU mirror of the S2-gated CPU port (flux2_te.cpp): identical contract
// (tokens int64 [T] -> fp32 [T,7680] = per-token [tap9|tap18|tap27]) with
// bf16 activations + f32-accumulate cuBLASLt gemm — the numerical class the
// gemma3/gemma4 encoder ports proved against production.
//
// Exact semantics mirrored from the CPU port:
//   - RIGHT-pad mask by TOKEN IDENTITY: key ok iff tokens[j] != 151643 (plus
//     causal j<=i) — NOT gemma3's positional left-pad mask.
//   - GQA 32 q / 8 kv heads, head_dim 128, kv = q/4, scale 1/sqrt(128),
//     f32 scores/softmax, single bf16 rounding on store.
//   - per-head q/k RMSNorm eps 1e-6, weights AS-IS (comfy add=False).
//   - split-half RoPE theta 1e6, f32 cos/sin table (the CPU port's exact
//     formula — closer parity than gemma3's bf16 rotation matrices).
//   - SiLU MLP: m = silu(gate) * up; residuals x += branch (llama pre-norm,
//     2 norms/layer — NOT gemma2's 4-norm structure).
//   - raw (unscaled) embedding gather; taps = hidden BEFORE layers 9/18/27, raw.
//
// Weights: plain BF16 -> zero-copy refs into the mapped safetensors file
// (gemma4 pattern); each linear streams host->device per use (peak VRAM =
// activations, ~55 MB at T=512). One-time-per-prompt encode; PCIe cost OK.

#include "flux2_te_gpu.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ltx_strata {
namespace {

// ---- device bf16 helpers (file-local; other TUs have their own copies) ----
__device__ __forceinline__ float fg_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ uint16_t fg_f32_to_bf16(float f) {  // RNE
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u; u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

#define FG_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "flux2-te-gpu CUDA err %s @ %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    return false; } } while (0)

// ---------------------------------------------------------------------------
// Fused GQA causal attention + token-identity pad mask. One block per query
// head. q [S,32,128], k/v [S,8,128] bf16 (row s, head h at s*H*128+h*128),
// out [S,32,128]. scale = rsqrt(128) (sdpa default). Causal (j<=i) AND
// key_ok[j] (RIGHT-pad: pad tokens masked by identity, exactly like the CPU
// port's mask). f32 math, single bf16 rounding on store. key_ok: [S] uint8.
// ---------------------------------------------------------------------------
__global__ void flux2_qwen3_attn_kernel(const uint16_t* __restrict__ q,
                                        const uint16_t* __restrict__ k,
                                        const uint16_t* __restrict__ v,
                                        uint16_t* __restrict__ out,
                                        const uint8_t* __restrict__ key_ok,
                                        int S) {
    const int NH = 32, NKV = 8, HD = 128;
    const int h = blockIdx.x;
    const int kv = h / 4;                       // GQA: enable_gqa repeat (q head / 4)
    const float scale = rsqrtf((float)HD);
    extern __shared__ float scores[];           // ONE row [S] (see gemma3.cu note)
    const int tid = threadIdx.x;
    for (int i = 0; i < S; i++) {
        const uint16_t* qp = q + (size_t)i * NH * HD + (size_t)h * HD;
        for (int j = tid; j < S; j += blockDim.x) {
            bool ok = (j <= i) && key_ok[j];    // causal AND real-token key
            if (!ok) { scores[j] = -1e30f; continue; }
            const uint16_t* kp = k + (size_t)j * NKV * HD + (size_t)kv * HD;
            float acc = 0.f;
            #pragma unroll
            for (int d = 0; d < HD; d++) acc += fg_bf16_to_f32(qp[d]) * fg_bf16_to_f32(kp[d]);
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
                if (p != 0.f) acc += p * fg_bf16_to_f32(v[(size_t)j * NKV * HD + (size_t)kv * HD + d]);
            }
            out[(size_t)i * NH * HD + (size_t)h * HD + d] = fg_f32_to_bf16(acc);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Split-half RoPE IN PLACE with an f32 cos/sin table (CPU-port formula):
// row r of x [rows,128] belongs to position s = r / NH;
//   out[kk]    = c*x[kk] - s*x[kk+64]
//   out[kk+64] = c*x[kk+64] + s*x[kk]        (c,s from table[s*64+kk])
// One thread per (row, kk) pair — each thread owns both elements exclusively.
// ---------------------------------------------------------------------------
__global__ void flux2_rope_kernel(uint16_t* __restrict__ x,
                                  const float* __restrict__ cos_t,
                                  const float* __restrict__ sin_t,
                                  int rows, int NH) {
    const int HD = 128, HALF = 64;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * HALF) return;
    int r = (int)(idx / HALF);
    int kk = (int)(idx % HALF);
    int s = r / NH;
    float c = cos_t[(size_t)s * HALF + kk];
    float sn = sin_t[(size_t)s * HALF + kk];
    uint16_t* xp = x + (size_t)r * HD;
    float a = fg_bf16_to_f32(xp[kk]);
    float b = fg_bf16_to_f32(xp[kk + HALF]);
    xp[kk] = fg_f32_to_bf16(c * a - sn * b);
    xp[kk + HALF] = fg_f32_to_bf16(c * b + sn * a);
}

// Stream one [out,in] bf16 weight host->device and gemm A(M,K) @ B(N,K)^T.
// Bias-free linears via a zero bias (the gemma3-proven path).
bool lin_fwd(const uint16_t* w_host, size_t w_n, const uint16_t* A, uint16_t* C,
             int M, int K, int N, const uint16_t* zero_bias) {
    uint16_t* w_dev = nullptr;
    if (cudaMalloc(&w_dev, w_n * 2) != cudaSuccess) return true;
    cudaMemcpy(w_dev, w_host, w_n * 2, cudaMemcpyHostToDevice);
    KernelStatus ks = gemm_bf16_bias_bf16out_bt(
        (const __nv_bfloat16*)A, (const __nv_bfloat16*)w_dev, zero_bias, C, M, K, N, 0);
    cudaError_t ce = cudaGetLastError();
    cudaFree(w_dev);
    if (ks != KernelStatus::OK || ce != cudaSuccess) {
        std::fprintf(stderr, "flux2-te-gpu lin_fwd FAIL ks=%d M=%d K=%d N=%d cuda=%s\n",
                     (int)ks, M, K, N, cudaGetErrorString(ce));
        return true;
    }
    return false;
}

} // namespace

bool flux2_te_gpu_available() {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { cached = 0; return false; }
    if (cudaFree(0) != cudaSuccess) { cached = 0; return false; }  // context init
    cached = 1;
    return true;
}

bool flux2_te_gpu_load(SafetensorsFile& st, Flux2TeGpuWeights& w, std::string* err) {
    const int VOCAB = 151936, H = 2560, I = 9728, HD = 128, QO = 4096, KVO = 1024;
    int nl = 0;
    for (size_t i = 0; i < st.tensor_count(); ++i) {
        const std::string& nm = st.tensor_info(i).name;
        if (nm.rfind("model.layers.", 0) == 0) {
            int li = std::atoi(nm.c_str() + strlen("model.layers."));
            if (li + 1 > nl) nl = li + 1;
        }
    }
    if (nl < 28) { *err = "need >=28 layers (taps 9/18/27), found " + std::to_string(nl); return false; }
    w.n_layers = nl;
    w.layers.resize((size_t)nl);
    auto add_lin = [&](const std::string& name, Flux2TeGpuLinear& lin, int eout, int ein) -> bool {
        const STTensorInfo* t = st.find_tensor(name);
        if (!t) { *err = "missing tensor: " + name; return false; }
        if (t->dtype != STDType::BF16) { *err = name + ": dtype != BF16"; return false; }
        if (t->byte_size != (size_t)eout * (size_t)ein * 2) { *err = name + ": shape mismatch"; return false; }
        lin.w = (const uint16_t*)st.tensor_data(*t);
        lin.out = eout; lin.in = ein;
        return true;
    };
    auto add_vec = [&](const std::string& name, const uint16_t*& dst, size_t expect) -> bool {
        const STTensorInfo* t = st.find_tensor(name);
        if (!t) { *err = "missing tensor: " + name; return false; }
        if (t->dtype != STDType::BF16) { *err = name + ": dtype != BF16"; return false; }
        if (t->byte_size != expect * 2) { *err = name + ": numel mismatch"; return false; }
        dst = (const uint16_t*)st.tensor_data(*t);
        return true;
    };
    if (!add_vec("model.embed_tokens.weight", w.embed, (size_t)VOCAB * H)) return false;
    for (int i = 0; i < nl; ++i) {
        char p[96];
        std::snprintf(p, sizeof p, "model.layers.%d.", i);
        const std::string s(p);
        Flux2TeGpuLayerW& L = w.layers[(size_t)i];
        if (!add_vec(s + "input_layernorm.weight", L.ln1, H)) return false;
        if (!add_vec(s + "post_attention_layernorm.weight", L.ln2, H)) return false;
        if (!add_vec(s + "self_attn.q_norm.weight", L.qn, HD)) return false;
        if (!add_vec(s + "self_attn.k_norm.weight", L.kn, HD)) return false;
        if (!add_lin(s + "self_attn.q_proj.weight", L.q, QO, H)) return false;
        if (!add_lin(s + "self_attn.k_proj.weight", L.k, KVO, H)) return false;
        if (!add_lin(s + "self_attn.v_proj.weight", L.v, KVO, H)) return false;
        if (!add_lin(s + "self_attn.o_proj.weight", L.o, H, QO)) return false;
        if (!add_lin(s + "mlp.gate_proj.weight", L.gate, I, H)) return false;
        if (!add_lin(s + "mlp.up_proj.weight", L.up, I, H)) return false;
        if (!add_lin(s + "mlp.down_proj.weight", L.down, H, I)) return false;
    }
    return true;
}

bool flux2_te_gpu_forward(const Flux2TeGpuWeights& w, const int64_t* tokens, int T,
                          std::vector<float>& out) {
    const int H = 2560, I = 9728, NL = w.n_layers;
    const int NH = 32, NKV = 8, HD = 128, QO = 4096, KVO = 1024;
    const int VOCAB = 151936, PAD_ID = 151643;
    const float EPS = 1e-6f;
    if (T <= 0 || !tokens || NL < 28 || !w.embed) return false;

    if (lt_init_workspace(64ull * 1024 * 1024) != KernelStatus::OK) {
        std::fprintf(stderr, "flux2-te-gpu: lt workspace init failed\n");
        return false;
    }

    // ---- host prep ----
    std::vector<uint16_t> x_host((size_t)T * H);
    for (int t = 0; t < T; t++) {
        int64_t id = tokens[t];
        if (id < 0 || id >= VOCAB) id = PAD_ID;
        std::memcpy(&x_host[(size_t)t * H], &w.embed[(size_t)id * H], (size_t)H * 2);
    }
    std::vector<uint8_t> key_ok((size_t)T);
    for (int t = 0; t < T; t++) key_ok[t] = (tokens[t] != PAD_ID) ? 1 : 0;
    std::vector<float> fc((size_t)T * 64), fs((size_t)T * 64);
    {
        float inv[64];
        for (int kk = 0; kk < 64; kk++) inv[kk] = 1.0f / std::pow(1e6f, (float)(2 * kk) / (float)HD);
        for (int t = 0; t < T; t++)
            for (int kk = 0; kk < 64; kk++) {
                float fr = (float)t * inv[kk];
                fc[(size_t)t * 64 + kk] = std::cos(fr);
                fs[(size_t)t * 64 + kk] = std::sin(fr);
            }
    }

    // ---- device buffers ----
    std::vector<void*> bufs;
    auto alloc = [&](size_t bytes)->void*{ void* p = nullptr; if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr; bufs.push_back(p); return p; };
    auto alloc16 = [&](size_t elems)->uint16_t*{ return (uint16_t*)alloc(elems * 2); };
    auto free_all = [&](){ for (void* p : bufs) if (p) cudaFree(p); };

    uint16_t *x=alloc16((size_t)T*H), *h=alloc16((size_t)T*H),
             *q=alloc16((size_t)T*QO), *k=alloc16((size_t)T*KVO), *v=alloc16((size_t)T*KVO),
             *attn=alloc16((size_t)T*QO), *gate=alloc16((size_t)T*I), *up=alloc16((size_t)T*I),
             *m=alloc16((size_t)T*I), *o=alloc16((size_t)T*H), *taps=alloc16((size_t)3*T*H),
             *zero_bias=alloc16(I);
    float* cos_d = (float*)alloc((size_t)T * 64 * 4);
    float* sin_d = (float*)alloc((size_t)T * 64 * 4);
    uint8_t* keyok_d = (uint8_t*)alloc((size_t)T);
    std::vector<uint16_t*> d_ln1((size_t)NL), d_ln2((size_t)NL), d_qn((size_t)NL), d_kn((size_t)NL);
    if (!x||!h||!q||!k||!v||!attn||!gate||!up||!m||!o||!taps||!zero_bias||!cos_d||!sin_d||!keyok_d) {
        free_all(); std::fprintf(stderr, "flux2-te-gpu: alloc failed\n"); return false;
    }
    cudaMemcpy(x, x_host.data(), (size_t)T*H*2, cudaMemcpyHostToDevice);
    cudaMemcpy(cos_d, fc.data(), (size_t)T*64*4, cudaMemcpyHostToDevice);
    cudaMemcpy(sin_d, fs.data(), (size_t)T*64*4, cudaMemcpyHostToDevice);
    cudaMemcpy(keyok_d, key_ok.data(), (size_t)T, cudaMemcpyHostToDevice);
    cudaMemset(zero_bias, 0, I*2);
    for (int i = 0; i < NL; i++) {
        const Flux2TeGpuLayerW& L = w.layers[(size_t)i];
        auto cp = [&](const uint16_t* src, size_t n)->uint16_t*{
            uint16_t* d = alloc16(n); if (!d) return nullptr;
            cudaMemcpy(d, src, n*2, cudaMemcpyHostToDevice); return d; };
        d_ln1[(size_t)i]=cp(L.ln1,H); d_ln2[(size_t)i]=cp(L.ln2,H);
        d_qn[(size_t)i]=cp(L.qn,HD);  d_kn[(size_t)i]=cp(L.kn,HD);
        if (!d_ln1[(size_t)i]||!d_ln2[(size_t)i]||!d_qn[(size_t)i]||!d_kn[(size_t)i]) { free_all(); return false; }
    }
    FG_CHECK(cudaDeviceSynchronize());

    // ---- layer loop (llama pre-norm, 2 norms; taps 9/18/27 raw before-layer) ----
    const size_t shmem = (size_t)T * sizeof(float);
    for (int i = 0; i < NL; i++) {
        const Flux2TeGpuLayerW& L = w.layers[(size_t)i];
        if (i == 9 || i == 18 || i == 27) {
            int slot = (i == 9) ? 0 : (i == 18) ? 1 : 2;
            FG_CHECK(cudaMemcpy(&taps[(size_t)slot*T*H], x, (size_t)T*H*2, cudaMemcpyDeviceToDevice));
        }
        rms_norm_weighted_bf16_gpu(x, d_ln1[(size_t)i], h, (size_t)T, H, EPS);
        if (lin_fwd(L.q.w, (size_t)L.q.out*L.q.in, h, q, T, H, QO, zero_bias)) { free_all(); return false; }
        if (lin_fwd(L.k.w, (size_t)L.k.out*L.k.in, h, k, T, H, KVO, zero_bias)) { free_all(); return false; }
        if (lin_fwd(L.v.w, (size_t)L.v.out*L.v.in, h, v, T, H, KVO, zero_bias)) { free_all(); return false; }
        rms_norm_weighted_bf16_gpu(q, d_qn[(size_t)i], q, (size_t)T*NH, HD, EPS);
        rms_norm_weighted_bf16_gpu(k, d_kn[(size_t)i], k, (size_t)T*NKV, HD, EPS);
        {
            int rows = T*NH; int grid = (rows*64 + 255) / 256;
            flux2_rope_kernel<<<grid, 256>>>(q, cos_d, sin_d, rows, NH);
            FG_CHECK(cudaGetLastError());
            rows = T*NKV; grid = (rows*64 + 255) / 256;
            flux2_rope_kernel<<<grid, 256>>>(k, cos_d, sin_d, rows, NKV);
            FG_CHECK(cudaGetLastError());
        }
        flux2_qwen3_attn_kernel<<<NH, 256, shmem>>>(q, k, v, attn, keyok_d, T);
        FG_CHECK(cudaGetLastError());
        if (lin_fwd(L.o.w, (size_t)L.o.out*L.o.in, attn, o, T, QO, H, zero_bias)) { free_all(); return false; }
        residual_add_bf16_gpu(x, o, (size_t)T*H);
        rms_norm_weighted_bf16_gpu(x, d_ln2[(size_t)i], h, (size_t)T, H, EPS);
        if (lin_fwd(L.gate.w, (size_t)L.gate.out*L.gate.in, h, gate, T, H, I, zero_bias)) { free_all(); return false; }
        if (lin_fwd(L.up.w, (size_t)L.up.out*L.up.in, h, up, T, H, I, zero_bias)) { free_all(); return false; }
        silu_bf16_gpu(gate, gate, (size_t)T*I);
        elem_mul_bf16_gpu(gate, up, m, (size_t)T*I);
        if (lin_fwd(L.down.w, (size_t)L.down.out*L.down.in, m, o, T, I, H, zero_bias)) { free_all(); return false; }
        residual_add_bf16_gpu(x, o, (size_t)T*H);
    }
    FG_CHECK(cudaDeviceSynchronize());

    // ---- taps -> host, interleave per token [tap9|tap18|tap27], upcast f32 ----
    std::vector<uint16_t> th((size_t)3*T*H);
    FG_CHECK(cudaMemcpy(th.data(), taps, (size_t)3*T*H*2, cudaMemcpyDeviceToHost));
    out.assign((size_t)T*3*H, 0.f);
    for (int t = 0; t < T; t++)
        for (int slot = 0; slot < 3; slot++)
            for (int u = 0; u < H; u++)
                out[(size_t)(t*3+slot)*H + u] = bf16_to_f32_host(th[(size_t)slot*T*H + (size_t)t*H + u]);
    free_all();
    return true;
}

} // namespace ltx_strata