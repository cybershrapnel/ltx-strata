// flux2_te.cpp — FLUX.2 Klein text encoder forward (Qwen3-4B TE) — S2 gate.
//
// Contract (all read from comfy source; provenance in docs/FLUX2_KLEIN_PLAN.md):
//   CLIPLoader type=flux2 + qwen_3_4b -> supported_models.py:830 flux2_te()
//   -> flux.py:181 Qwen3_4BModel (layer=[9,18,27], model_class=llama.Qwen3_4B,
//      layer_norm_hidden_state=False, pad id 151643)
//   -> llama.py:1544 Qwen3_4B(BaseLlama...) -> Llama2_ core with Qwen3_4BConfig
//      (llama.py:408): hidden 2560, inter 9728, 36 layers, 32 Q / 8 KV heads,
//      head_dim 128, rope_theta 1e6, rms eps 1e-6, silu MLP, no biases,
//      q_norm/k_norm = "gemma3" (per-head RMSNorm over head_dim).
//   Embeddings + transformer run fp32 (sd1_clip.py:216/283 out_dtype/dtype=fp32;
//   comfy/ops.py casts bf16 weights to the activation dtype per op) -> the golden
//   embeddings are fp32 compute on bf16-rounded weights.
//   Taps: hidden states BEFORE layers 9/18/27 (llama.py:1137-1140), raw (no final
//   norm); flux.py:122-128 stacks per token -> [1, T, 7680] = [tap9|tap18|tap27].
//   Attention: additive mask, pad+causal entries = finfo(float32).min / 4
//   (llama.py:1095-1106); sdpa scale = 1/sqrt(head_dim), GQA kv_head = q_head/4
//   (attention.py:610-651, enable_gqa).
//   RoPE: split-half rotation, probe-verified bitexact (scratch/probe_rope.py):
//     out[k] = c[k]*x[k] - s[k]*x[k+64];  out[k+64] = c[k]*x[k+64] + s[k]*x[k]
//     c[k] = cos(t * inv[k]), s[k] = sin(t * inv[k]), inv[k] = theta^(-2k/128).
//
// CLI: --flux2-te <file.safetensors> <tokens.bin> <out.bin>
//   tokens.bin: raw int64 [T] (golden dtype); out.bin: raw fp32 [1, T, 7680].

#include "flux2.hpp"
#include "flux2_te_gpu.hpp"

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

constexpr int VOCAB = 151936;
constexpr int HIDDEN = 2560;
constexpr int INTER = 9728;
constexpr int Q_HEADS = 32;
constexpr int KV_HEADS = 8;
constexpr int HEAD_DIM = 128;
constexpr int KV_PER_Q = Q_HEADS / KV_HEADS; // 4
constexpr int Q_DIM = Q_HEADS * HEAD_DIM;    // 4096
constexpr int KV_DIM = KV_HEADS * HEAD_DIM;  // 1024
constexpr float EPS = 1e-6f;
constexpr int PAD_ID = 151643;
constexpr int TAP0 = 9, TAP1 = 18, TAP2 = 27;
// additive attention mask fill: torch.finfo(torch.float32).min / 4 (llama.py:1098-1102)
const float MASK_NEG = -3.4028234663852886e38f / 4.0f; // -FLT_MAX / 4
// sdpa default scale = 1/sqrt(head_dim) (attention.py:631, scale not passed)
const float ATTN_SCALE = (float)(1.0 / std::sqrt(128.0));

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t(v)) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// parallel-for over [0, n): fn(a, b) handles rows [a, b)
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

struct TEWeights {
    std::vector<float> embed;        // [VOCAB * HIDDEN]
    std::vector<float> ln1, ln2;     // [LAYERS * HIDDEN]
    std::vector<float> qn, kn;       // [LAYERS * HEAD_DIM]
    std::vector<float> q, k, v;      // [LAYERS * Q_DIM * HIDDEN] / [LAYERS * KV_DIM * HIDDEN]
    std::vector<float> o;            // [LAYERS * HIDDEN * Q_DIM]
    std::vector<float> gate, up;     // [LAYERS * INTER * HIDDEN]
    std::vector<float> down;         // [LAYERS * HIDDEN * INTER]
    int n_layers = 0;

    bool load(const std::string& path, std::string* err) {
        SafetensorsFile st;
        if (st.open(path) != ErrorCode::OK) {
            *err = "safetensors open failed: " + path;
            return false;
        }
        int nl = 0;
        for (size_t i = 0; i < st.tensor_count(); ++i) {
            const std::string& nm = st.tensor_info(i).name;
            if (nm.rfind("model.layers.", 0) == 0) {
                int li = std::atoi(nm.c_str() + strlen("model.layers."));
                if (li + 1 > nl) nl = li + 1;
            }
        }
        if (nl < 1) {
            *err = "no model.layers.* tensors — not a Qwen3 TE file";
            return false;
        }
        n_layers = nl;
        embed.assign((size_t)VOCAB * HIDDEN, 0.f);
        ln1.assign((size_t)nl * HIDDEN, 0.f);
        ln2.assign((size_t)nl * HIDDEN, 0.f);
        qn.assign((size_t)nl * HEAD_DIM, 0.f);
        kn.assign((size_t)nl * HEAD_DIM, 0.f);
        q.assign((size_t)nl * Q_DIM * HIDDEN, 0.f);
        k.assign((size_t)nl * KV_DIM * HIDDEN, 0.f);
        v.assign((size_t)nl * KV_DIM * HIDDEN, 0.f);
        o.assign((size_t)nl * HIDDEN * Q_DIM, 0.f);
        gate.assign((size_t)nl * INTER * HIDDEN, 0.f);
        up.assign((size_t)nl * INTER * HIDDEN, 0.f);
        down.assign((size_t)nl * HIDDEN * INTER, 0.f);

        // resolve + validate every tensor, then upcast in parallel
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

        if (!add("model.embed_tokens.weight", embed.data(), (size_t)VOCAB * HIDDEN)) return false;
        for (int i = 0; i < nl; ++i) {
            char p[96];
            std::snprintf(p, sizeof p, "model.layers.%d.", i);
            const std::string s(p);
            if (!add(s + "input_layernorm.weight", &ln1[(size_t)i * HIDDEN], HIDDEN)) return false;
            if (!add(s + "post_attention_layernorm.weight", &ln2[(size_t)i * HIDDEN], HIDDEN)) return false;
            if (!add(s + "self_attn.q_norm.weight", &qn[(size_t)i * HEAD_DIM], HEAD_DIM)) return false;
            if (!add(s + "self_attn.k_norm.weight", &kn[(size_t)i * HEAD_DIM], HEAD_DIM)) return false;
            if (!add(s + "self_attn.q_proj.weight", &q[(size_t)i * Q_DIM * HIDDEN], (size_t)Q_DIM * HIDDEN)) return false;
            if (!add(s + "self_attn.k_proj.weight", &k[(size_t)i * KV_DIM * HIDDEN], (size_t)KV_DIM * HIDDEN)) return false;
            if (!add(s + "self_attn.v_proj.weight", &v[(size_t)i * KV_DIM * HIDDEN], (size_t)KV_DIM * HIDDEN)) return false;
            if (!add(s + "self_attn.o_proj.weight", &o[(size_t)i * HIDDEN * Q_DIM], (size_t)HIDDEN * Q_DIM)) return false;
            if (!add(s + "mlp.gate_proj.weight", &gate[(size_t)i * INTER * HIDDEN], (size_t)INTER * HIDDEN)) return false;
            if (!add(s + "mlp.up_proj.weight", &up[(size_t)i * INTER * HIDDEN], (size_t)INTER * HIDDEN)) return false;
            if (!add(s + "mlp.down_proj.weight", &down[(size_t)i * HIDDEN * INTER], (size_t)HIDDEN * INTER)) return false;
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

// Y[T, O] = X[T, I] @ W[O, I]^T — parallel over output rows; W rows stream once.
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

// y = x * rsqrt(mean(x^2) + eps) * w   (torch F.rms_norm, fp32)
void rmsnorm_row(const float* x, const float* w, float* y, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i];
        ss += d * d;
    }
    float r = 1.0f / std::sqrt((float)(ss / (double)n) + EPS);
    for (int i = 0; i < n; ++i) y[i] = x[i] * r * w[i];
}

// split-half rotation, in place (probe-verified formula)
inline void rope_row(float* x, const float* c, const float* s) {
    float tmp[HEAD_DIM];
    for (int kk = 0; kk < HEAD_DIM / 2; ++kk) {
        float a = x[kk];
        float b = x[kk + HEAD_DIM / 2];
        tmp[kk] = c[kk] * a - s[kk] * b;
        tmp[kk + HEAD_DIM / 2] = c[kk] * b + s[kk] * a;
    }
    std::memcpy(x, tmp, sizeof(tmp));
}

// c/s[t*64 + kk] = cos/sin(t * inv[kk]), inv[kk] = theta^(-2k/128)
void build_freqs(int T, std::vector<float>& c, std::vector<float>& s) {
    c.assign((size_t)T * 64, 0.f);
    s.assign((size_t)T * 64, 0.f);
    float inv[64];
    for (int kk = 0; kk < 64; ++kk) {
        float e = (float)(2 * kk) / (float)HEAD_DIM;
        inv[kk] = 1.0f / std::pow(1e6f, e);
    }
    for (int t = 0; t < T; ++t) {
        for (int kk = 0; kk < 64; ++kk) {
            float fr = (float)t * inv[kk];
            c[(size_t)t * 64 + kk] = std::cos(fr);
            s[(size_t)t * 64 + kk] = std::sin(fr);
        }
    }
}

// causal+pad masked GQA attention; Out[T, Q_DIM]; scores buf [Q_HEADS*T*T]
void attn_layer(const float* Q, const float* K, const float* V, const float* mask,
                float* Out, int T, std::vector<float>& scores) {
    par_for(Q_HEADS * T, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            int h = r / T;
            int t = r - h * T;
            int kv = h / KV_PER_Q;
            const float* q = Q + (size_t)t * Q_DIM + h * HEAD_DIM;
            float* out = Out + (size_t)t * Q_DIM + h * HEAD_DIM;
            float* sc = scores.data() + (size_t)r * T;
            const float* mt = mask + (size_t)t * T;
            float m = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= t; ++j) {
                const float* kj = K + (size_t)j * KV_DIM + kv * HEAD_DIM;
                float d = 0.f;
                for (int u = 0; u < HEAD_DIM; ++u) d += q[u] * kj[u];
                float sv = d * ATTN_SCALE + mt[j];
                sc[j] = sv;
                if (sv > m) m = sv;
            }
            float sum = 0.f;
            for (int j = 0; j <= t; ++j) {
                float p = std::exp(sc[j] - m);
                sc[j] = p;
                sum += p;
            }
            float inv = 1.0f / sum;
            for (int u = 0; u < HEAD_DIM; ++u) out[u] = 0.f;
            for (int j = 0; j <= t; ++j) {
                float p = sc[j] * inv;
                if (p == 0.f) continue; // masked columns contribute exactly 0
                const float* vj = V + (size_t)j * KV_DIM + kv * HEAD_DIM;
                for (int u = 0; u < HEAD_DIM; ++u) out[u] += p * vj[u];
            }
        }
    });
}

} // namespace

int flux2_te_cmd(int argc, char** argv) {
    if (argc < 5) {
        std::printf("usage: --flux2-te <file.safetensors> <tokens.bin> <out.bin>\n");
        return 2;
    }
    const char* st_path = argv[2];
    const char* tok_path = argv[3];
    const char* out_path = argv[4];

    auto t_start = std::chrono::steady_clock::now();

    // tokens: raw int64 [T]
    std::ifstream tf(tok_path, std::ios::binary | std::ios::ate);
    if (!tf) {
        std::printf("flux2-te: cannot open tokens %s\n", tok_path);
        return 2;
    }
    size_t fsz = (size_t)tf.tellg();
    tf.seekg(0);
    if (fsz == 0 || fsz % 8 != 0) {
        std::printf("flux2-te: bad tokens file size %zu\n", fsz);
        return 2;
    }
    size_t T = fsz / 8;
    std::vector<int64_t> tokens(T);
    tf.read((char*)tokens.data(), (std::streamsize)fsz);
    tf.close();

    // GPU path (default when CUDA is present): bf16 activations + f32-accumulate
    // cuBLASLt gemm, zero-copy streamed weights — seconds instead of ~45 s, same
    // output contract. FLUX2_TE_FORCE_CPU=1 forces the CPU port. Any GPU failure
    // prints and falls through to the CPU path (never silent).
    const char* force_cpu = std::getenv("FLUX2_TE_FORCE_CPU");
    if ((!force_cpu || force_cpu[0] == '0') && flux2_te_gpu_available()) {
        SafetensorsFile gst;   // must outlive gw (zero-copy weight refs)
        Flux2TeGpuWeights gw;
        std::string gerr;
        if (gst.open(st_path) == ErrorCode::OK && flux2_te_gpu_load(gst, gw, &gerr)) {
            std::vector<float> gout;
            auto tg0 = std::chrono::steady_clock::now();
            if (flux2_te_gpu_forward(gw, tokens.data(), (int)T, gout)) {
                std::ofstream of(out_path, std::ios::binary);
                of.write((const char*)gout.data(), (std::streamsize)(gout.size() * sizeof(float)));
                of.close();
                std::printf("flux2-te: GPU forward T=%zu in %.1fs -> %s\n", T,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count(),
                            out_path);
                return 0;
            }
            std::printf("flux2-te: GPU forward failed — falling back to CPU\n");
        } else {
            std::printf("flux2-te: GPU load failed (%s) — falling back to CPU\n", gerr.c_str());
        }
    }

    if (g_flux2_no_cpu_fallback.load()) {
        std::printf("flux2-te: GPU path failed or unavailable — CPU fallback disabled (--no-cpu-fallback)\n");
        return 1;
    }

    TEWeights w;
    std::string err;
    if (!w.load(st_path, &err)) {
        std::printf("flux2-te: load failed: %s\n", err.c_str());
        return 1;
    }
    auto t_loaded = std::chrono::steady_clock::now();
    int L = w.n_layers;
    std::printf("flux2-te: %d layers upcast in %.1fs\n", L,
                std::chrono::duration<double>(t_loaded - t_start).count());

    std::vector<float> fc, fs;
    build_freqs((int)T, fc, fs);

    // additive mask: pad+causal -> finfo(float32).min/4, else 0 (llama.py:1095-1106)
    std::vector<float> mask((size_t)T * T, 0.f);
    for (int t = 0; t < (int)T; ++t)
        for (int j = 0; j < (int)T; ++j)
            if (j > t || tokens[(size_t)j] == PAD_ID) mask[(size_t)t * T + j] = MASK_NEG;

    std::vector<float> x((size_t)T * HIDDEN), h((size_t)T * HIDDEN);
    std::vector<float> qb((size_t)T * Q_DIM), kb((size_t)T * KV_DIM), vb((size_t)T * KV_DIM);
    std::vector<float> ab((size_t)T * Q_DIM), ob((size_t)T * HIDDEN);
    std::vector<float> gateb((size_t)T * INTER), upb((size_t)T * INTER), mb((size_t)T * INTER);
    std::vector<float> taps((size_t)3 * T * HIDDEN);
    std::vector<float> scores((size_t)Q_HEADS * T * T);

    // embedding gather (fp32 rows of the bf16 table)
    par_for((int)T, [&](int a, int b) {
        for (int t = a; t < b; ++t) {
            int64_t id = tokens[(size_t)t];
            if (id < 0 || id >= VOCAB) id = PAD_ID;
            std::memcpy(&x[(size_t)t * HIDDEN], &w.embed[(size_t)id * HIDDEN], (size_t)HIDDEN * 4);
        }
    });

    for (int i = 0; i < L; ++i) {
        // taps = hidden state BEFORE layer i (llama.py:1137-1140), raw
        if (i == TAP0 || i == TAP1 || i == TAP2) {
            int slot = (i == TAP0) ? 0 : (i == TAP1) ? 1 : 2;
            std::memcpy(&taps[(size_t)slot * T * HIDDEN], x.data(), (size_t)T * HIDDEN * 4);
        }

        par_for((int)T, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                rmsnorm_row(&x[(size_t)t * HIDDEN], &w.ln1[(size_t)i * HIDDEN],
                            &h[(size_t)t * HIDDEN], HIDDEN);
        });
        gemm_nt(h.data(), &w.q[(size_t)i * Q_DIM * HIDDEN], qb.data(), (int)T, Q_DIM, HIDDEN);
        gemm_nt(h.data(), &w.k[(size_t)i * KV_DIM * HIDDEN], kb.data(), (int)T, KV_DIM, HIDDEN);
        gemm_nt(h.data(), &w.v[(size_t)i * KV_DIM * HIDDEN], vb.data(), (int)T, KV_DIM, HIDDEN);

        // per-head q/k RMSNorm (gemma3) + split-half rope
        par_for((int)T, [&](int a, int b) {
            for (int t = a; t < b; ++t) {
                for (int hh = 0; hh < Q_HEADS; ++hh) {
                    float* qp = &qb[(size_t)t * Q_DIM + hh * HEAD_DIM];
                    rmsnorm_row(qp, &w.qn[(size_t)i * HEAD_DIM], qp, HEAD_DIM);
                    rope_row(qp, &fc[(size_t)t * 64], &fs[(size_t)t * 64]);
                }
                for (int hh = 0; hh < KV_HEADS; ++hh) {
                    float* kp = &kb[(size_t)t * KV_DIM + hh * HEAD_DIM];
                    rmsnorm_row(kp, &w.kn[(size_t)i * HEAD_DIM], kp, HEAD_DIM);
                    rope_row(kp, &fc[(size_t)t * 64], &fs[(size_t)t * 64]);
                }
            }
        });

        attn_layer(qb.data(), kb.data(), vb.data(), mask.data(), ab.data(), (int)T, scores);
        gemm_nt(ab.data(), &w.o[(size_t)i * HIDDEN * Q_DIM], ob.data(), (int)T, HIDDEN, Q_DIM);
        par_for((int)T, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                for (int u = 0; u < HIDDEN; ++u)
                    x[(size_t)t * HIDDEN + u] += ob[(size_t)t * HIDDEN + u];
        });

        par_for((int)T, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                rmsnorm_row(&x[(size_t)t * HIDDEN], &w.ln2[(size_t)i * HIDDEN],
                            &h[(size_t)t * HIDDEN], HIDDEN);
        });
        gemm_nt(h.data(), &w.gate[(size_t)i * INTER * HIDDEN], gateb.data(), (int)T, INTER, HIDDEN);
        gemm_nt(h.data(), &w.up[(size_t)i * INTER * HIDDEN], upb.data(), (int)T, INTER, HIDDEN);
        par_for((int)T * INTER, [&](int a, int b) {
            for (int r = a; r < b; ++r) {
                float g = gateb[(size_t)r];
                float sig = 1.0f / (1.0f + std::exp(-g));
                mb[(size_t)r] = g * sig * upb[(size_t)r];
            }
        });
        gemm_nt(mb.data(), &w.down[(size_t)i * HIDDEN * INTER], ob.data(), (int)T, HIDDEN, INTER);
        par_for((int)T, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                for (int u = 0; u < HIDDEN; ++u)
                    x[(size_t)t * HIDDEN + u] += ob[(size_t)t * HIDDEN + u];
        });
    }

    // output [1, T, 7680]: per token [tap9 | tap18 | tap27] (flux.py:122-128)
    std::vector<float> out((size_t)T * 3 * HIDDEN);
    par_for((int)T, [&](int a, int b) {
        for (int t = a; t < b; ++t)
            for (int slot = 0; slot < 3; ++slot)
                std::memcpy(&out[((size_t)t * 3 + slot) * HIDDEN],
                            &taps[(size_t)slot * T * HIDDEN + (size_t)t * HIDDEN],
                            (size_t)HIDDEN * 4);
    });

    std::ofstream of(out_path, std::ios::binary);
    if (!of) {
        std::printf("flux2-te: cannot write %s\n", out_path);
        return 1;
    }
    of.write((const char*)out.data(), (std::streamsize)out.size() * 4);
    of.close();

    double mean = 0.0, var = 0.0;
    for (float f : out) mean += (double)f;
    mean /= (double)out.size();
    for (float f : out) var += ((double)f - mean) * ((double)f - mean);
    var /= (double)out.size();
    auto t_end = std::chrono::steady_clock::now();
    std::printf("flux2-te: T=%zu layers=%d out=%zu fp32 -> %s (mean %.4f std %.4f) total %.1fs\n",
                T, L, out.size(), out_path, mean, std::sqrt(var),
                std::chrono::duration<double>(t_end - t_start).count());
    return 0;
}

} // namespace ltx_strata