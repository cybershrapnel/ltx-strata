// flux2_dit.cpp — FLUX.2 Klein DiT forward (S3 gate).
//
// Contract (all read from comfy source; provenance in docs/FLUX2_KLEIN_PLAN.md):
//   model: comfy/ldm/flux/model.py Flux + ldm/flux/layers.py blocks + ldm/flux/math.py
//   config (model_detection.py:274-328, flux2 branch; num_heads OVERRIDDEN at :325
//   = hidden // sum(axes_dim) = 24): hidden 3072, 24 heads x head_dim 128,
//   5 double + 20 single blocks, mlp_ratio 3.0 (MLP hidden 9216, SiLU-fused),
//   patch 1, in/out 128, context_in 7680 (= TE taps), theta 2000,
//   axes_dim [32,32,32,32], txt_ids_dims [3], global_modulation, mlp_silu_act,
//   all biases False, guidance_embed False, vec_in None, txt_norm False.
//   Weights: 149 BF16 tensors -> fp32 compute (same story as the TE).
//
//   timestep: sigma x 1000 -> 256-dim sinusoidal (max_period 10000, layers.py:42
//   time_factor=1000) -> time_in MLP 256->3072->3072 (SiLU).
//   Global modulation once (model.py:236-237/286-287): lin(silu(vec)) ->
//   double img/txt 6 chunks (shift,scale,gate x2), single 3 chunks; shared by
//   all blocks of their type.
//   Pre-norms: affine-free LayerNorm eps 1e-6; modulated_norm == LN(x)*(1+scale)+shift
//   (layers.py:172-175, ck.adaln equivalence via the modulation_dims path).
//   QK norm: per-head F.rms_norm over head_dim, eps = finfo(float32).eps =
//   1.1920929e-07 (torch RMSNorm default eps None -> finfo.eps, runtime-verified;
//   weight = the .scale tensor).
//   RoPE (math.py:20-43): per-axis fp64 freqs, omega = theta^(-linspace(0,(d-2)/d,d/2));
//   INTERLEAVED pairs: out[2p] = c*x[2p] + s*x[2p+1]; out[2p+1] = c*x[2p+1] - s*x[2p].
//   EmbedND: pe = cat over 4 axes (16 pairs each = 64 pairs/token), [N,64,2,2],
//   matrix [[c,-s],[s,c]]. img ids [0,row,col,0]; txt ids [0,0,0,linspace(0,T-1)].
//   Double block: joint attention over cat(txt|img) (seq T+N), 24 heads, scale
//   128^-0.5, NO mask (oracle-proven); per-stream gated attn + gated MLP residuals,
//   per-stream QK norms (img_attn.norm / txt_attn.norm).
//   Single block (parallel-linear, arxiv 2302.05442): linear1 [27648,3072] =
//   qkv(9216)|mlp_in(18432) (split by OUTPUT rows); mlp_act = silu(first half)*second
//   half; joint attention; linear2 [3072,12288] on cat(attn, mlp_act); gated residual.
//   final_layer: shift,scale = chunk(Linear(silu(vec_orig)))[6144]; LN*(1+scale)+shift
//   -> linear [128,3072] -> vpred [N,128] token-major (forward_orig output shape).
//
// CLI: --flux2-dit <file.safetensors> <latent.bin> <embeddings.bin> <timestep> <out.bin> [W]
//   latent.bin: raw fp32 [128, H, W] (noisy latent, B=1 stripped; H=W by default)
//   embeddings.bin: raw fp32 [T, 7680] (TE taps)
//   timestep: raw sigma (decimal string)
//   out.bin: raw fp32 [N, 128] (vpred, token-major)

#include "flux2.hpp"
#include "flux2_dit_gpu.hpp"

#include "safetensors.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

namespace ltx_strata {
namespace {

constexpr int HIDDEN = 3072;
constexpr int HEADS = 24;
constexpr int HEAD_DIM = 128;
constexpr int MLP_H = 9216;             // double-block MLP hidden (= single mlp half)
constexpr int SINGLE_MLP_FIRST = 18432; // single linear1 mlp part (2 x MLP_H)
constexpr int CTX_DIM = 7680;
constexpr int LAT_C = 128;
constexpr int QKV_DIM = 3 * HIDDEN;     // 9216
constexpr int AXIS_PAIRS = 16;          // axes_dim 32 -> 16 interleaved pairs per axis
constexpr int PE_PAIRS = 4 * AXIS_PAIRS; // 64 pairs per token
constexpr float ROPE_THETA = 2000.0f;
constexpr float EPS_LN = 1e-6f;
constexpr float TF = 1000.0f;           // timestep_embedding time_factor
const float EPS_QK = std::numeric_limits<float>::epsilon(); // 1.1920929e-07
const float ATTN_SCALE = (float)(1.0 / std::sqrt(128.0));

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t(v)) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <typename F>
void par_for(int n, F&& fn) {
    int nt = (int)std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if (nt > n) nt = n;
    if (nt <= 1) {
        fn(0, n);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t)nt);
    for (int p = 0; p < nt; ++p) {
        int a = (int)((long long)n * p / nt);
        int b = (int)((long long)n * (p + 1) / nt);
        if (a >= b) continue;
        th.emplace_back([&, a, b]() { fn(a, b); });
    }
    for (auto& t : th) t.join();
}

// Y[T, O] = X[T, I] @ W[O, I]^T — parallel over output rows
void gemm_nt(const float* X, const float* W, float* Y, int T, int O, int I) {
    par_for(O, [&](int o0, int o1) {
        for (int o = o0; o < o1; ++o) {
            const float* wr = W + (size_t)o * I;
            for (int t = 0; t < T; ++t) {
                const float* xr = X + (size_t)t * I;
                float acc = 0.f;
                for (int i = 0; i < I; ++i) acc += xr[i] * wr[i];
                Y[(size_t)t * O + o] = acc;
            }
        }
    });
}

// y = x * rsqrt(mean(x^2) + eps) * w  (F.rms_norm)
void rmsnorm_row_eps(const float* x, const float* w, float* y, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i];
        ss += d * d;
    }
    float r = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

// affine-free LayerNorm eps 1e-6 + modulated_norm: y = LN(x) * (1 + scale) + shift
void adaln_row(const float* x, const float* scale, const float* shift, float* y, int n) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += (double)x[i];
    mean /= (double)n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    float r = 1.0f / std::sqrt((float)var + EPS_LN);
    for (int i = 0; i < n; ++i)
        y[i] = ((float)x[i] - (float)mean) * r * (1.0f + scale[i]) + shift[i];
}

struct DiTWeights {
    std::vector<float> img_in;        // [HIDDEN * LAT_C]
    std::vector<float> txt_in;        // [HIDDEN * CTX_DIM]
    std::vector<float> t_in, t_out;   // [HIDDEN * 256], [HIDDEN * HIDDEN]
    std::vector<float> mod_img, mod_txt, mod_sgl; // [6*H*H], [6*H*H], [3*H*H]
    std::vector<float> d_qkv, d_proj, d_qn, d_kn, d_mlp0, d_mlp2; // double, x2 streams
    std::vector<float> s_lin1, s_lin2, s_qn, s_kn;                // single
    std::vector<float> fin_ada, fin_lin; // [2*H*H], [LAT_C*H]
    int n_dbl = 5, n_sgl = 20;

    bool load(const std::string& path, std::string* err) {
        SafetensorsFile st;
        if (st.open(path) != ErrorCode::OK) {
            *err = "safetensors open failed: " + path;
            return false;
        }
        int nd = 0, ns = 0;
        for (size_t i = 0; i < st.tensor_count(); ++i) {
            const std::string& nm = st.tensor_info(i).name;
            if (nm.rfind("double_blocks.", 0) == 0) {
                int li = std::atoi(nm.c_str() + 14);
                if (li + 1 > nd) nd = li + 1;
            } else if (nm.rfind("single_blocks.", 0) == 0) {
                int li = std::atoi(nm.c_str() + 14);
                if (li + 1 > ns) ns = li + 1;
            }
        }
        if (nd < 1 || ns < 1) {
            *err = "no double/single blocks — not a Klein DiT file";
            return false;
        }
        n_dbl = nd;
        n_sgl = ns;

        img_in.assign((size_t)HIDDEN * LAT_C, 0.f);
        txt_in.assign((size_t)HIDDEN * CTX_DIM, 0.f);
        t_in.assign((size_t)HIDDEN * 256, 0.f);
        t_out.assign((size_t)HIDDEN * HIDDEN, 0.f);
        mod_img.assign((size_t)6 * HIDDEN * HIDDEN, 0.f);
        mod_txt.assign((size_t)6 * HIDDEN * HIDDEN, 0.f);
        mod_sgl.assign((size_t)3 * HIDDEN * HIDDEN, 0.f);
        d_qkv.assign((size_t)nd * 2 * QKV_DIM * HIDDEN, 0.f);
        d_proj.assign((size_t)nd * 2 * HIDDEN * HIDDEN, 0.f);
        d_qn.assign((size_t)nd * 2 * HEAD_DIM, 0.f);
        d_kn.assign((size_t)nd * 2 * HEAD_DIM, 0.f);
        d_mlp0.assign((size_t)nd * 2 * SINGLE_MLP_FIRST * HIDDEN, 0.f);
        d_mlp2.assign((size_t)nd * 2 * HIDDEN * MLP_H, 0.f);
        s_lin1.assign((size_t)ns * (QKV_DIM + SINGLE_MLP_FIRST) * HIDDEN, 0.f);
        s_lin2.assign((size_t)ns * HIDDEN * (HIDDEN + MLP_H), 0.f);
        s_qn.assign((size_t)ns * HEAD_DIM, 0.f);
        s_kn.assign((size_t)ns * HEAD_DIM, 0.f);
        fin_ada.assign((size_t)2 * HIDDEN * HIDDEN, 0.f);
        fin_lin.assign((size_t)LAT_C * HIDDEN, 0.f);

        struct Job {
            const uint16_t* src;
            float* dst;
            size_t n;
        };
        std::vector<Job> jobs;
        auto add = [&](const std::string& name, float* dst, size_t expect) -> bool {
            const STTensorInfo* t = st.find_tensor(name);
            if (!t) {
                *err = "missing tensor: " + name;
                return false;
            }
            if (t->dtype != STDType::BF16) {
                *err = name + ": dtype != BF16";
                return false;
            }
            size_t n = t->byte_size / 2;
            if (n != expect) {
                *err = name + ": numel mismatch";
                return false;
            }
            jobs.push_back({(const uint16_t*)st.tensor_data(*t), dst, n});
            return true;
        };

        if (!add("img_in.weight", img_in.data(), (size_t)HIDDEN * LAT_C)) return false;
        if (!add("txt_in.weight", txt_in.data(), (size_t)HIDDEN * CTX_DIM)) return false;
        if (!add("time_in.in_layer.weight", t_in.data(), (size_t)HIDDEN * 256)) return false;
        if (!add("time_in.out_layer.weight", t_out.data(), (size_t)HIDDEN * HIDDEN)) return false;
        if (!add("double_stream_modulation_img.lin.weight", mod_img.data(), (size_t)6 * HIDDEN * HIDDEN)) return false;
        if (!add("double_stream_modulation_txt.lin.weight", mod_txt.data(), (size_t)6 * HIDDEN * HIDDEN)) return false;
        if (!add("single_stream_modulation.lin.weight", mod_sgl.data(), (size_t)3 * HIDDEN * HIDDEN)) return false;
        if (!add("final_layer.adaLN_modulation.1.weight", fin_ada.data(), (size_t)2 * HIDDEN * HIDDEN)) return false;
        if (!add("final_layer.linear.weight", fin_lin.data(), (size_t)LAT_C * HIDDEN)) return false;

        for (int i = 0; i < nd; ++i) {
            for (int s = 0; s < 2; ++s) { // 0 = img, 1 = txt
                const char* strm = s == 0 ? "img" : "txt";
                char p[128];
                std::snprintf(p, sizeof p, "double_blocks.%d.%s_attn.", i, strm);
                const std::string a(p);
                size_t o = (size_t)(i * 2 + s);
                if (!add(a + "qkv.weight", &d_qkv[o * QKV_DIM * HIDDEN], (size_t)QKV_DIM * HIDDEN)) return false;
                if (!add(a + "proj.weight", &d_proj[o * HIDDEN * HIDDEN], (size_t)HIDDEN * HIDDEN)) return false;
                if (!add(a + "norm.query_norm.scale", &d_qn[o * HEAD_DIM], HEAD_DIM)) return false;
                if (!add(a + "norm.key_norm.scale", &d_kn[o * HEAD_DIM], HEAD_DIM)) return false;
                std::snprintf(p, sizeof p, "double_blocks.%d.%s_mlp.", i, strm);
                const std::string m(p);
                if (!add(m + "0.weight", &d_mlp0[o * SINGLE_MLP_FIRST * HIDDEN], (size_t)SINGLE_MLP_FIRST * HIDDEN)) return false;
                if (!add(m + "2.weight", &d_mlp2[o * HIDDEN * MLP_H], (size_t)HIDDEN * MLP_H)) return false;
            }
        }
        for (int i = 0; i < ns; ++i) {
            char p[96];
            std::snprintf(p, sizeof p, "single_blocks.%d.", i);
            const std::string s(p);
            if (!add(s + "linear1.weight", &s_lin1[(size_t)i * (QKV_DIM + SINGLE_MLP_FIRST) * HIDDEN],
                     (size_t)(QKV_DIM + SINGLE_MLP_FIRST) * HIDDEN)) return false;
            if (!add(s + "linear2.weight", &s_lin2[(size_t)i * HIDDEN * (HIDDEN + MLP_H)],
                     (size_t)HIDDEN * (HIDDEN + MLP_H))) return false;
            if (!add(s + "norm.query_norm.scale", &s_qn[(size_t)i * HEAD_DIM], HEAD_DIM)) return false;
            if (!add(s + "norm.key_norm.scale", &s_kn[(size_t)i * HEAD_DIM], HEAD_DIM)) return false;
        }

        par_for((int)jobs.size(), [&](int a, int b) {
            for (int j = a; j < b; ++j) {
                const uint16_t* src = jobs[(size_t)j].src;
                float* dst = jobs[(size_t)j].dst;
                size_t n = jobs[(size_t)j].n;
                for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
            }
        });
        return true;
    }
};

struct RopeAxes {
    double omega[4][AXIS_PAIRS];
    RopeAxes() {
        for (int ax = 0; ax < 4; ++ax)
            for (int p = 0; p < AXIS_PAIRS; ++p) {
                // torch.linspace(0, (dim-2)/dim, dim//2) in fp64
                double scale = (double)p * ((32.0 - 2.0) / 32.0) / (double)(AXIS_PAIRS - 1);
                omega[ax][p] = 1.0 / std::pow((double)ROPE_THETA, scale);
            }
    }
};

// pe[token, pair, 2][2] = [[c,-s],[s,c]]; txt rows first (axis3 = pos), then img [0,row,col,0]
void build_pe(int T, int H, int W, const RopeAxes& ra, std::vector<float>& pe) {
    int NJ = T + H * W;
    pe.assign((size_t)NJ * PE_PAIRS * 4, 0.f);
    for (int n = 0; n < NJ; ++n) {
        float pos[4];
        if (n < T) {
            pos[0] = pos[1] = pos[2] = 0.f;
            pos[3] = (float)n;
        } else {
            int m = n - T;
            pos[0] = 0.f;
            pos[1] = (float)(m / W);
            pos[2] = (float)(m - (m / W) * W);
            pos[3] = 0.f;
        }
        for (int ax = 0; ax < 4; ++ax)
            for (int p = 0; p < AXIS_PAIRS; ++p) {
                double fr = (double)pos[ax] * ra.omega[ax][p];
                float c = (float)std::cos(fr);
                float s = (float)std::sin(fr);
                float* m = &pe[((size_t)n * PE_PAIRS + ax * AXIS_PAIRS + p) * 4];
                m[0] = c; m[1] = -s; m[2] = s; m[3] = c;
            }
    }
}

// src [src_rows, QKV_DIM] projection -> joint Q/K/V [HEADS][NJ][HEAD_DIM] at
// row_offset, with per-head QK rmsnorm (eps finfo) + interleaved split rope.
void fill_qkv_rope(const float* src, int src_rows, int row_offset, const float* qn,
                   const float* kn, const float* pe, int NJ, float* Q, float* K, float* V) {
    par_for(src_rows, [&](int a, int b) {
        std::vector<float> qrow(HEAD_DIM), krow(HEAD_DIM);
        for (int n = a; n < b; ++n) {
            const float* row = src + (size_t)n * QKV_DIM;
            int jn = row_offset + n;
            for (int h = 0; h < HEADS; ++h) {
                const float* qp = row + h * HEAD_DIM;
                const float* kp = row + HIDDEN + h * HEAD_DIM;
                const float* vp = row + 2 * HIDDEN + h * HEAD_DIM;
                rmsnorm_row_eps(qp, qn, qrow.data(), HEAD_DIM, EPS_QK);
                rmsnorm_row_eps(kp, kn, krow.data(), HEAD_DIM, EPS_QK);
                for (int p = 0; p < PE_PAIRS; ++p) {
                    const float* m = pe + ((size_t)jn * PE_PAIRS + p) * 4;
                    float c = m[0], s = m[2];
                    // R(+angle): out[2p] = c*x0 - s*x1 ; out[2p+1] = s*x0 + c*x1
                    // (pe[p] = [[c,-s],[s,c]]; _apply_rope1 / ck.apply_rope both apply this)
                    float q0 = qrow[2 * p], q1 = qrow[2 * p + 1];
                    qrow[2 * p] = c * q0 - s * q1;
                    qrow[2 * p + 1] = s * q0 + c * q1;
                    float k0 = krow[2 * p], k1 = krow[2 * p + 1];
                    krow[2 * p] = c * k0 - s * k1;
                    krow[2 * p + 1] = s * k0 + c * k1;
                }
                float* qh = Q + ((size_t)h * NJ + jn) * HEAD_DIM;
                float* kh = K + ((size_t)h * NJ + jn) * HEAD_DIM;
                float* vh = V + ((size_t)h * NJ + jn) * HEAD_DIM;
                std::memcpy(qh, qrow.data(), HEAD_DIM * 4);
                std::memcpy(kh, krow.data(), HEAD_DIM * 4);
                std::memcpy(vh, vp, HEAD_DIM * 4);
            }
        }
    });
}

// full (unmasked) attention: Out[NJ, HEADS*HEAD_DIM] token-major, heads packed
void attn_full(const float* Q, const float* K, const float* V, float* Out, int NJ) {
    par_for(HEADS * NJ, [&](int r0, int r1) {
        std::vector<float> sc((size_t)NJ);
        for (int r = r0; r < r1; ++r) {
            int h = r / NJ;
            int n = r - h * NJ;
            const float* q = Q + ((size_t)h * NJ + n) * HEAD_DIM;
            float* out = Out + (size_t)n * (HEADS * HEAD_DIM) + h * HEAD_DIM;
            float m = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < NJ; ++j) {
                const float* kj = K + ((size_t)h * NJ + j) * HEAD_DIM;
                float d = 0.f;
                for (int u = 0; u < HEAD_DIM; ++u) d += q[u] * kj[u];
                float sv = d * ATTN_SCALE;
                sc[(size_t)j] = sv;
                if (sv > m) m = sv;
            }
            double sum = 0.0;
            for (int j = 0; j < NJ; ++j) {
                float p = std::exp(sc[(size_t)j] - m);
                sc[(size_t)j] = p;
                sum += (double)p;
            }
            float inv = (float)(1.0 / sum);
            for (int u = 0; u < HEAD_DIM; ++u) out[u] = 0.f;
            for (int j = 0; j < NJ; ++j) {
                float p = sc[(size_t)j] * inv;
                const float* vj = V + ((size_t)h * NJ + j) * HEAD_DIM;
                for (int u = 0; u < HEAD_DIM; ++u) out[u] += p * vj[u];
            }
        }
    });
}

// silu(g)*u elementwise over n elems
void silu_mul(const float* g, const float* u, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float gv = g[i];
        out[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
    }
}

// ---- debug stage dumps (env FLUX2_DIT_DBG = directory) ----
std::string g_dbg_dir;
void dbg_save(const std::string& name, const float* data, size_t n) {
    if (g_dbg_dir.empty()) return;
    std::ofstream f(g_dbg_dir + "/dbg_" + name + ".bin", std::ios::binary);
    if (f) f.write((const char*)data, (std::streamsize)n * 4);
}

} // namespace

int flux2_dit_cmd(int argc, char** argv) {
    if (argc < 7) {
        std::printf("usage: --flux2-dit <file.safetensors> <latent.bin> <embeddings.bin> <timestep> <out.bin> [W]\n");
        return 2;
    }
    auto t_start = std::chrono::steady_clock::now();
    if (const char* d = std::getenv("FLUX2_DIT_DBG")) g_dbg_dir = d;

    // GPU path (default when CUDA is present): bf16 activations + f32-accumulate
    // cuBLASLt gemm, CPU-exact conditioning, streamed zero-copy weights — seconds
    // instead of ~6-10 min per step, same contract. FLUX2_DIT_FORCE_CPU=1 forces
    // the CPU port. Any GPU failure prints and falls through to the CPU path.
    const char* force_cpu = std::getenv("FLUX2_DIT_FORCE_CPU");
    if ((!force_cpu || force_cpu[0] == '0') && flux2_dit_gpu_available()) {
        int rc = flux2_dit_gpu_try_cli(argc, argv);
        if (rc != 1) return rc;   // 0 = done; 2 = hard refusal (same as CPU path)
        std::printf("flux2-dit: GPU path failed — falling back to CPU\n");
    }

    if (g_flux2_no_cpu_fallback.load()) {
        std::printf("flux2-dit: GPU path failed or unavailable — CPU fallback disabled (--no-cpu-fallback)\n");
        return 1;
    }

    DiTWeights w;
    std::string err;
    if (!w.load(argv[2], &err)) {
        std::printf("flux2-dit: load failed: %s\n", err.c_str());
        return 1;
    }
    auto t_loaded = std::chrono::steady_clock::now();
    std::printf("flux2-dit: %d dbl + %d sgl blocks upcast in %.1fs\n", w.n_dbl, w.n_sgl,
                std::chrono::duration<double>(t_loaded - t_start).count());

    // latent [LAT_C, H, W] (B=1 stripped)
    std::ifstream lf(argv[3], std::ios::binary | std::ios::ate);
    if (!lf) { std::printf("flux2-dit: cannot open latent %s\n", argv[3]); return 2; }
    size_t lsz = (size_t)lf.tellg();
    lf.seekg(0);
    if (lsz == 0 || lsz % (sizeof(float) * LAT_C) != 0) { std::printf("flux2-dit: bad latent size %zu\n", lsz); return 2; }
    size_t HW = lsz / (sizeof(float) * LAT_C);
    int W = 0, H = 0;
    if (argc > 7) {
        W = std::atoi(argv[7]);
        if (W > 0 && HW % (size_t)W == 0) H = (int)(HW / (size_t)W);
    }
    if (H == 0) {
        H = (int)std::sqrt((double)HW);
        W = (int)std::sqrt((double)HW);
        if ((size_t)H * W != HW) { std::printf("flux2-dit: latent not square (%zu)\n", HW); return 2; }
    }
    std::vector<float> lat((size_t)LAT_C * HW);
    lf.read((char*)lat.data(), (std::streamsize)lsz);
    lf.close();
    int N = H * W;

    // embeddings [T, CTX_DIM]
    std::ifstream ef(argv[4], std::ios::binary | std::ios::ate);
    if (!ef) { std::printf("flux2-dit: cannot open embeddings %s\n", argv[4]); return 2; }
    size_t esz = (size_t)ef.tellg();
    ef.seekg(0);
    if (esz == 0 || esz % (sizeof(float) * CTX_DIM) != 0) { std::printf("flux2-dit: bad embeddings size %zu\n", esz); return 2; }
    int T = (int)(esz / (sizeof(float) * CTX_DIM));
    std::vector<float> emb((size_t)T * CTX_DIM);
    ef.read((char*)emb.data(), (std::streamsize)esz);
    ef.close();

    double sigma = std::strtod(argv[5], nullptr);
    int NJ = T + N;
    std::printf("flux2-dit: sigma=%g T=%d N=%d (%dx%d) NJ=%d\n", sigma, T, N, H, W, NJ);

    // ---- timestep embedding: sigma*1000 -> 256 sinusoidal -> time_in MLP ----
    std::vector<float> temb(256), vec(HIDDEN), vec_tmp(HIDDEN);
    {
        const float lm = -9.210340371976182f; // -log(10000)
        float t = TF * (float)sigma; // fp32 scalar mult, matches torch time_factor*timesteps
        for (int j = 0; j < 128; ++j) {
            float f = std::exp((lm * (float)j) / 128.0f);
            float args = t * f;
            temb[j] = std::cos(args);
            temb[128 + j] = std::sin(args);
        }
    }
    gemm_nt(temb.data(), w.t_in.data(), vec_tmp.data(), 1, HIDDEN, 256);
    for (int i = 0; i < HIDDEN; ++i) {
        float g = vec_tmp[i];
        // MLPEmbedder uses nn.SiLU (layers.py: self.silu = nn.SiLU()) — verified in source
        vec[i] = g / (1.0f + std::exp(-g));
    }
    gemm_nt(vec.data(), w.t_out.data(), vec_tmp.data(), 1, HIDDEN, HIDDEN);
    std::memcpy(vec.data(), vec_tmp.data(), HIDDEN * 4);
    dbg_save("vec", vec.data(), HIDDEN);

    // ---- input projections (patch 1: token (r,c) = latent[:, r, c]) ----
    std::vector<float> img_patch((size_t)N * LAT_C);
    par_for(N, [&](int a, int b) {
        for (int n = a; n < b; ++n) {
            int r = n / W, c = n - r * W;
            for (int ch = 0; ch < LAT_C; ++ch)
                img_patch[(size_t)n * LAT_C + ch] = lat[(size_t)ch * HW + (size_t)r * W + c];
        }
    });
    std::vector<float> img((size_t)N * HIDDEN), txt((size_t)T * HIDDEN);
    gemm_nt(img_patch.data(), w.img_in.data(), img.data(), N, HIDDEN, LAT_C);
    gemm_nt(emb.data(), w.txt_in.data(), txt.data(), T, HIDDEN, CTX_DIM);
    dbg_save("img_proj", img.data(), (size_t)N * HIDDEN);
    dbg_save("txt_proj", txt.data(), (size_t)T * HIDDEN);

    // ---- global modulation (once): lin(silu(vec)) ----
    std::vector<float> silu_vec(HIDDEN);
    for (int i = 0; i < HIDDEN; ++i) {
        float g = vec[i];
        silu_vec[i] = g / (1.0f + std::exp(-g));
    }
    std::vector<float> dmod_img(6 * HIDDEN), dmod_txt(6 * HIDDEN), smod(3 * HIDDEN);
    gemm_nt(silu_vec.data(), w.mod_img.data(), dmod_img.data(), 1, 6 * HIDDEN, HIDDEN);
    dbg_save("mod_img", dmod_img.data(), 6 * HIDDEN);
    const float* img_shift1 = dmod_img.data();
    const float* img_scale1 = dmod_img.data() + HIDDEN;
    const float* img_gate1 = dmod_img.data() + 2 * HIDDEN;
    const float* img_shift2 = dmod_img.data() + 3 * HIDDEN;
    const float* img_scale2 = dmod_img.data() + 4 * HIDDEN;
    const float* img_gate2 = dmod_img.data() + 5 * HIDDEN;
    gemm_nt(silu_vec.data(), w.mod_txt.data(), dmod_txt.data(), 1, 6 * HIDDEN, HIDDEN);
    dbg_save("mod_txt", dmod_txt.data(), 6 * HIDDEN);
    const float* txt_shift1 = dmod_txt.data();
    const float* txt_scale1 = dmod_txt.data() + HIDDEN;
    const float* txt_gate1 = dmod_txt.data() + 2 * HIDDEN;
    const float* txt_shift2 = dmod_txt.data() + 3 * HIDDEN;
    const float* txt_scale2 = dmod_txt.data() + 4 * HIDDEN;
    const float* txt_gate2 = dmod_txt.data() + 5 * HIDDEN;
    gemm_nt(silu_vec.data(), w.mod_sgl.data(), smod.data(), 1, 3 * HIDDEN, HIDDEN);
    dbg_save("mod_sgl", smod.data(), 3 * HIDDEN);
    const float* s_shift = smod.data();
    const float* s_scale = smod.data() + HIDDEN;
    const float* s_gate = smod.data() + 2 * HIDDEN;

    // ---- rope pe ----
    RopeAxes ra;
    std::vector<float> pe;
    build_pe(T, H, W, ra, pe);
    dbg_save("pe", pe.data(), (size_t)NJ * PE_PAIRS * 4);

    // ---- shared buffers ----
    std::vector<float> Q((size_t)HEADS * NJ * HEAD_DIM), K(Q.size()), V(Q.size());
    std::vector<float> qkv((size_t)NJ * QKV_DIM);
    std::vector<float> attn_out((size_t)NJ * HIDDEN);
    std::vector<float> jx((size_t)NJ * HIDDEN);   // joint stream (single blocks)
    std::vector<float> h((size_t)NJ * HIDDEN);    // adaln scratch
    std::vector<float> mlp_in((size_t)NJ * SINGLE_MLP_FIRST);
    std::vector<float> mlp_act((size_t)NJ * MLP_H);
    std::vector<float> cat_buf((size_t)NJ * (HIDDEN + MLP_H));
    std::vector<float> lin2_out((size_t)NJ * HIDDEN);
    // double-block scratch
    std::vector<float> h_img((size_t)N * HIDDEN), h_txt((size_t)T * HIDDEN);
    std::vector<float> qkv_img((size_t)N * QKV_DIM), qkv_txt((size_t)T * QKV_DIM);
    std::vector<float> proj((size_t)N * HIDDEN), proj_t((size_t)T * HIDDEN);
    std::vector<float> m0((size_t)N * SINGLE_MLP_FIRST), ma((size_t)N * MLP_H), m2((size_t)N * HIDDEN);
    std::vector<float> m0_t((size_t)T * SINGLE_MLP_FIRST), ma_t((size_t)T * MLP_H), m2_t((size_t)T * HIDDEN);

    auto gated_add = [](float* x, int rows, const float* add_buf, const float* gate) {
        par_for(rows, [&](int a, int b) {
            for (int n = a; n < b; ++n)
                for (int u = 0; u < HIDDEN; ++u)
                    x[(size_t)n * HIDDEN + u] += gate[u] * add_buf[(size_t)n * HIDDEN + u];
        });
    };
    auto mlp_silu = [](const float* in, float* act, int rows) {
        par_for(rows, [&](int a, int b) {
            for (int n = a; n < b; ++n)
                silu_mul(in + (size_t)n * SINGLE_MLP_FIRST,
                         in + (size_t)n * SINGLE_MLP_FIRST + MLP_H,
                         act + (size_t)n * MLP_H, MLP_H);
        });
    };

    // ---- double blocks ----
    for (int i = 0; i < w.n_dbl; ++i) {
        size_t oi = (size_t)i * 2;         // img stream index
        size_t ot = (size_t)i * 2 + 1;     // txt stream index
        // img: adaln -> qkv
        par_for(N, [&](int a, int b) {
            for (int n = a; n < b; ++n)
                adaln_row(&img[(size_t)n * HIDDEN], img_scale1, img_shift1, &h_img[(size_t)n * HIDDEN], HIDDEN);
        });
        gemm_nt(h_img.data(), &w.d_qkv[oi * QKV_DIM * HIDDEN], qkv_img.data(), N, QKV_DIM, HIDDEN);
        if (i == 0) dbg_save("dbl0_img_qkv", qkv_img.data(), (size_t)N * QKV_DIM);
        // txt: adaln -> qkv
        par_for(T, [&](int a, int b) {
            for (int n = a; n < b; ++n)
                adaln_row(&txt[(size_t)n * HIDDEN], txt_scale1, txt_shift1, &h_txt[(size_t)n * HIDDEN], HIDDEN);
        });
        gemm_nt(h_txt.data(), &w.d_qkv[ot * QKV_DIM * HIDDEN], qkv_txt.data(), T, QKV_DIM, HIDDEN);
        if (i == 0) dbg_save("dbl0_txt_qkv", qkv_txt.data(), (size_t)T * QKV_DIM);
        // joint q/k/v with per-stream norms + rope (txt rows first, then img)
        fill_qkv_rope(qkv_txt.data(), T, 0, &w.d_qn[ot * HEAD_DIM], &w.d_kn[ot * HEAD_DIM],
                      pe.data(), NJ, Q.data(), K.data(), V.data());
        fill_qkv_rope(qkv_img.data(), N, T, &w.d_qn[oi * HEAD_DIM], &w.d_kn[oi * HEAD_DIM],
                      pe.data(), NJ, Q.data(), K.data(), V.data());
        if (i == 0) {
            dbg_save("dbl0_Q", Q.data(), (size_t)HEADS * NJ * HEAD_DIM);
            dbg_save("dbl0_K", K.data(), (size_t)HEADS * NJ * HEAD_DIM);
            dbg_save("dbl0_V", V.data(), (size_t)HEADS * NJ * HEAD_DIM);
        }
        attn_full(Q.data(), K.data(), V.data(), attn_out.data(), NJ);
        if (i == 0) {
            dbg_save("dbl0_attn_img", attn_out.data() + (size_t)T * HIDDEN, (size_t)N * HIDDEN);
            dbg_save("dbl0_attn_txt", attn_out.data(), (size_t)T * HIDDEN);
        }
        // img: attn proj -> gated residual -> mlp -> gated residual
        gemm_nt(attn_out.data() + (size_t)T * HIDDEN, &w.d_proj[oi * HIDDEN * HIDDEN],
                proj.data(), N, HIDDEN, HIDDEN);
        gated_add(img.data(), N, proj.data(), img_gate1);
        par_for(N, [&](int a, int b) {
            for (int n = a; n < b; ++n)
                adaln_row(&img[(size_t)n * HIDDEN], img_scale2, img_shift2, &h_img[(size_t)n * HIDDEN], HIDDEN);
        });
        gemm_nt(h_img.data(), &w.d_mlp0[oi * SINGLE_MLP_FIRST * HIDDEN], m0.data(), N, SINGLE_MLP_FIRST, HIDDEN);
        mlp_silu(m0.data(), ma.data(), N);
        gemm_nt(ma.data(), &w.d_mlp2[oi * HIDDEN * MLP_H], m2.data(), N, HIDDEN, MLP_H);
        gated_add(img.data(), N, m2.data(), img_gate2);
        // txt: same
        gemm_nt(attn_out.data(), &w.d_proj[ot * HIDDEN * HIDDEN], proj_t.data(), T, HIDDEN, HIDDEN);
        gated_add(txt.data(), T, proj_t.data(), txt_gate1);
        par_for(T, [&](int a, int b) {
            for (int n = a; n < b; ++n)
                adaln_row(&txt[(size_t)n * HIDDEN], txt_scale2, txt_shift2, &h_txt[(size_t)n * HIDDEN], HIDDEN);
        });
        gemm_nt(h_txt.data(), &w.d_mlp0[ot * SINGLE_MLP_FIRST * HIDDEN], m0_t.data(), T, SINGLE_MLP_FIRST, HIDDEN);
        mlp_silu(m0_t.data(), ma_t.data(), T);
        gemm_nt(ma_t.data(), &w.d_mlp2[ot * HIDDEN * MLP_H], m2_t.data(), T, HIDDEN, MLP_H);
        gated_add(txt.data(), T, m2_t.data(), txt_gate2);
        if (i == 0) {
            dbg_save("dbl0_img", img.data(), (size_t)N * HIDDEN);
            dbg_save("dbl0_txt", txt.data(), (size_t)T * HIDDEN);
        }
        if (i == w.n_dbl - 1) {
            dbg_save("dbl4_img", img.data(), (size_t)N * HIDDEN);
            dbg_save("dbl4_txt", txt.data(), (size_t)T * HIDDEN);
        }
    }

    // ---- joint stream for single blocks: cat(txt, img) ----
    std::memcpy(jx.data(), txt.data(), (size_t)T * HIDDEN * 4);
    std::memcpy(jx.data() + (size_t)T * HIDDEN, img.data(), (size_t)N * HIDDEN * 4);

    // ---- single blocks ----
    for (int i = 0; i < w.n_sgl; ++i) {
        par_for(NJ, [&](int a, int b) {
            for (int n = a; n < b; ++n)
                adaln_row(&jx[(size_t)n * HIDDEN], s_scale, s_shift, &h[(size_t)n * HIDDEN], HIDDEN);
        });
        // linear1 split by OUTPUT rows: qkv = first QKV_DIM rows, mlp = rest
        gemm_nt(h.data(), &w.s_lin1[(size_t)i * (QKV_DIM + SINGLE_MLP_FIRST) * HIDDEN],
                qkv.data(), NJ, QKV_DIM, HIDDEN);
        gemm_nt(h.data(), &w.s_lin1[(size_t)i * (QKV_DIM + SINGLE_MLP_FIRST) * HIDDEN + (size_t)QKV_DIM * HIDDEN],
                mlp_in.data(), NJ, SINGLE_MLP_FIRST, HIDDEN);
        fill_qkv_rope(qkv.data(), NJ, 0, &w.s_qn[(size_t)i * HEAD_DIM], &w.s_kn[(size_t)i * HEAD_DIM],
                      pe.data(), NJ, Q.data(), K.data(), V.data());
        mlp_silu(mlp_in.data(), mlp_act.data(), NJ);
        attn_full(Q.data(), K.data(), V.data(), attn_out.data(), NJ);
        // cat(attn, mlp_act) -> linear2 -> gated residual
        par_for(NJ, [&](int a, int b) {
            for (int n = a; n < b; ++n) {
                std::memcpy(&cat_buf[(size_t)n * (HIDDEN + MLP_H)],
                            attn_out.data() + (size_t)n * HIDDEN, HIDDEN * 4);
                std::memcpy(&cat_buf[(size_t)n * (HIDDEN + MLP_H) + HIDDEN],
                            mlp_act.data() + (size_t)n * MLP_H, MLP_H * 4);
            }
        });
        gemm_nt(cat_buf.data(), &w.s_lin2[(size_t)i * HIDDEN * (HIDDEN + MLP_H)],
                lin2_out.data(), NJ, HIDDEN, HIDDEN + MLP_H);
        gated_add(jx.data(), NJ, lin2_out.data(), s_gate);
        if (i == 0) dbg_save("sgl0", jx.data(), (size_t)NJ * HIDDEN);
        if (i == w.n_sgl - 1) dbg_save("sgl19", jx.data(), (size_t)NJ * HIDDEN);
    }

    // ---- crop img rows + final layer ----
    std::vector<float> img_f((size_t)N * HIDDEN);
    std::memcpy(img_f.data(), jx.data() + (size_t)T * HIDDEN, (size_t)N * HIDDEN * 4);
    std::vector<float> ada(2 * HIDDEN);
    gemm_nt(silu_vec.data(), w.fin_ada.data(), ada.data(), 1, 2 * HIDDEN, HIDDEN);
    const float* fin_shift = ada.data();
    const float* fin_scale = ada.data() + HIDDEN;
    par_for(N, [&](int a, int b) {
        for (int n = a; n < b; ++n)
            adaln_row(&img_f[(size_t)n * HIDDEN], fin_scale, fin_shift, &h[(size_t)n * HIDDEN], HIDDEN);
    });
    std::vector<float> vpred((size_t)N * LAT_C);
    gemm_nt(h.data(), w.fin_lin.data(), vpred.data(), N, LAT_C, HIDDEN);

    std::ofstream of(argv[6], std::ios::binary);
    if (!of) {
        std::printf("flux2-dit: cannot write %s\n", argv[6]);
        return 1;
    }
    of.write((const char*)vpred.data(), (std::streamsize)vpred.size() * 4);
    of.close();

    double mean = 0.0, var = 0.0;
    for (float f : vpred) mean += (double)f;
    mean /= (double)vpred.size();
    for (float f : vpred) var += ((double)f - mean) * ((double)f - mean);
    var /= (double)vpred.size();
    auto t_end = std::chrono::steady_clock::now();
    std::printf("flux2-dit: vpred [N=%d, %d] -> %s (mean %.4f std %.4f) total %.1fs\n",
                N, LAT_C, argv[6], mean, std::sqrt(var),
                std::chrono::duration<double>(t_end - t_start).count());
    return 0;
}

} // namespace ltx_strata