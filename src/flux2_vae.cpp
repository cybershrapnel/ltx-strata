// flux2_vae.cpp — FLUX.2 Klein VAE decode (S4 gate).
//
// Contract (comfy source; oracle-probed 2026-12-31; ground truth scratch/vae_oracle/ —
// 19 intermediates in execution order). comfy runs the VAE in fp16 -> the image_tensor
// golden (sha c5e1b630) is fp16-compute; gate corr-based (like the DiT bf16 case).
//
// DECODE: z [1,128,64,64]
//   (1) bn de-norm z = z*sqrt(running_var+1e-4)+running_mean (per-channel, affine=False)
//   (2) pixel_shuffle r=2 -> [1,32,128,128]; out[c,2i+p,2j+q]=in[4c+2p+q,i,j]
//   (3) post_quant_conv 1x1 32->32 (+bias)
//   (4) Decoder: conv_in 3x3 32->512 @128^2; mid.block_1/attn_1/block_2 (512);
//       up_blocks.0(=up.3) 3x resnet512 + upsample ->256^2; up_blocks.1(=up.2) 3x resnet512
//       + upsample ->512^2; up_blocks.2(=up.1) resnet512->256(sc) + 2x resnet256 + upsample
//       ->1024^2; up_blocks.3(=up.0) resnet256->128(sc) + 2x resnet128 (no upsample);
//       norm_out GroupNorm(32,128,eps1e-6,affine) -> SiLU -> conv_out 3x3 128->3.
//   raw out [1,3,1024,1024] NCHW ~[-1.48,1.21]. golden = (clamp(raw,-1,1)+1)/2 NCHW->NHWC (BITEXACT).
//   ResnetBlock: conv2(silu(norm2(conv1(silu(norm1(x)))))) + (conv_shortcut 1x1 if in!=out else x).
//   AttnBlock: x + proj_out(attn(q(norm x),k,v)); single-head scale 1/sqrt(C). GroupNorm 32 grp.
//
// CLI: --flux2-vae <file.safetensors> <latent.bin> <out.bin>
//   latent.bin fp32 [128,H,W] (64 -> 1024). out.bin fp32 [3,16H,16W] NCHW (raw decoder out).

#include "flux2.hpp"
#include "flux2_vae_gpu.hpp"

#include "safetensors.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

namespace ltx_strata {
namespace {

constexpr int GN_GROUPS = 32;
constexpr float GN_EPS = 1e-6f;
constexpr float BN_EPS = 1e-4f;
constexpr int LAT_C = 128;
constexpr int Z_C = 32;
constexpr int PS = 2;

template <typename F>
void par_for(int n, F&& fn) {
    int nt = (int)std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if (nt > n) nt = n;
    if (nt <= 1) { fn(0, n); return; }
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

// 3x3 conv stride1 pad1 B=1. x [C,H,W], wt [O,C,3,3], bs [O] -> out [O,H,W].
// Accumulate form: per output channel o, fill bias then scatter-add w*x over (c,kh,kw)
// with contiguous ow access (cache-friendly; the gather form strides HW per channel).
void conv3x3(const float* x, int C, int H, int W, const float* wt, const float* bs, int O, float* out) {
    const int HW = H * W;
    par_for(O, [&](int o0, int o1) {
        for (int o = o0; o < o1; ++o) {
            const float* w = wt + (size_t)o * C * 9;
            float* orow = out + (size_t)o * HW;
            for (int p = 0; p < HW; ++p) orow[p] = bs[o];
            for (int c = 0; c < C; ++c) {
                const float* xc = x + (size_t)c * HW;
                const float* wc = w + (size_t)c * 9;
                for (int kh = 0; kh < 3; ++kh) {
                    int oh_lo = (kh == 0) ? 1 : 0;        // ih=oh+kh-1 in [0,H)
                    int oh_hi = (kh == 2) ? H - 1 : H;
                    for (int kw = 0; kw < 3; ++kw) {
                        float wv = wc[kh * 3 + kw];
                        int ow_lo = (kw == 0) ? 1 : 0;    // iw=ow+kw-1 in [0,W)
                        int ow_hi = (kw == 2) ? W - 1 : W;
                        for (int oh = oh_lo; oh < oh_hi; ++oh) {
                            const float* xr = xc + (size_t)(oh + kh - 1) * W;
                            float* oR = orow + (size_t)oh * W;
                            for (int ow = ow_lo; ow < ow_hi; ++ow)
                                oR[ow] += wv * xr[ow + kw - 1];
                        }
                    }
                }
            }
        }
    });
}

// 1x1 conv B=1. x [C,H,W] channel-first, wt [O,C] 2D, bs [O] -> out [O,H,W].
// out[o,p] = bs[o] + sum_c wt[o,c]*x[c,p]. Cache-friendly: contiguous over pixels p.
void conv1x1(const float* x, int C, int H, int W, const float* wt, const float* bs, int O, float* out) {
    const int HW = H * W;
    par_for(O, [&](int o0, int o1) {
        std::vector<float> acc((size_t)HW);
        for (int o = o0; o < o1; ++o) {
            const float* w = wt + (size_t)o * C;
            for (int p = 0; p < HW; ++p) acc[p] = bs[o];
            for (int c = 0; c < C; ++c) {
                float wc = w[c];
                const float* xc = x + (size_t)c * HW;
                for (int p = 0; p < HW; ++p) acc[p] += wc * xc[p];
            }
            float* orow = out + (size_t)o * HW;
            for (int p = 0; p < HW; ++p) orow[p] = acc[p];
        }
    });
}

void groupnorm(const float* x, int C, int H, int W, const float* g, const float* b, float* out) {
    const int HW = H * W;
    const int cpg = C / GN_GROUPS;
    const int gs = cpg * HW;
    std::vector<double> mean(GN_GROUPS), rstd(GN_GROUPS);
    par_for(GN_GROUPS, [&](int g0, int g1) {
        for (int gi = g0; gi < g1; ++gi) {
            const float* xp = x + (size_t)gi * cpg * HW;
            double s = 0.0, ss = 0.0;
            for (size_t i = 0; i < (size_t)gs; ++i) { double d = xp[i]; s += d; ss += d * d; }
            double m = s / gs;
            double var = ss / gs - m * m;
            if (var < 0) var = 0;
            mean[gi] = m;
            rstd[gi] = 1.0 / std::sqrt((float)var + GN_EPS);
        }
    });
    par_for(C, [&](int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            int gi = c / cpg;
            double m = mean[gi];
            float r = (float)rstd[gi];
            float gw = g[c], gb = b[c];
            const float* xr = x + (size_t)c * HW;
            float* orow = out + (size_t)c * HW;
            for (int i = 0; i < HW; ++i) orow[i] = ((float)xr[i] - (float)m) * r * gw + gb;
        }
    });
}

void silu_(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) { float v = x[i]; x[i] = v / (1.0f + std::exp(-v)); }
}

// single-head scaled-dot attention B=1. q/k/v [C,HW] channel-major -> out [C,HW].
// Token-major transpose for contiguous dots; per-thread scores buffer (no race).
void attn_single(const float* q, const float* k, const float* v, int C, int HW, float* out) {
    const float scale = 1.0f / std::sqrt((float)C);
    std::vector<float> qt((size_t)HW * C), kt((size_t)HW * C), vt((size_t)HW * C), ot((size_t)HW * C);
    for (int c = 0; c < C; ++c) {
        const float* qp = q + (size_t)c * HW;
        const float* kp = k + (size_t)c * HW;
        const float* vp = v + (size_t)c * HW;
        for (int p = 0; p < HW; ++p) {
            qt[(size_t)p * C + c] = qp[p];
            kt[(size_t)p * C + c] = kp[p];
            vt[(size_t)p * C + c] = vp[p];
        }
    }
    par_for(HW, [&](int i0, int i1) {
        std::vector<float> scores((size_t)HW);   // per-thread (shared buffer would race)
        for (int i = i0; i < i1; ++i) {
            const float* qi = qt.data() + (size_t)i * C;
            double mx = -1e30;
            for (int j = 0; j < HW; ++j) {
                const float* kj = kt.data() + (size_t)j * C;
                double d = 0.0;
                for (int c = 0; c < C; ++c) d += (double)qi[c] * kj[c];
                d *= scale;
                scores[j] = (float)d;
                if (d > mx) mx = d;
            }
            double sum = 0.0;
            for (int j = 0; j < HW; ++j) { float e = std::exp(scores[j] - (float)mx); scores[j] = e; sum += e; }
            float inv = 1.0f / (float)sum;
            for (int j = 0; j < HW; ++j) scores[j] *= inv;
            float* oi = ot.data() + (size_t)i * C;
            for (int c = 0; c < C; ++c) oi[c] = 0.0f;
            for (int j = 0; j < HW; ++j) {
                float s = scores[j];
                const float* vj = vt.data() + (size_t)j * C;
                for (int c = 0; c < C; ++c) oi[c] += s * vj[c];
            }
        }
    });
    for (int c = 0; c < C; ++c) {
        float* op = out + (size_t)c * HW;
        for (int p = 0; p < HW; ++p) op[p] = ot[(size_t)p * C + c];
    }
}

struct RS {  // resnet slot
    int cin = 0, cout = 0;
    std::vector<float> n1w, n1b, c1w, c1b, n2w, n2b, c2w, c2b;
    std::vector<float> scw, scb;  // conv_shortcut 1x1 (empty when cin==cout)
    const float* p_n1w() const { return n1w.data(); }
};

struct US {  // upsampler slot
    int c = 0;
    std::vector<float> w, b;
};

// ResnetBlock B=1. x [cin,H,W] -> out [cout,H,W]. t1[cin], t2[cout], t3[cout], tsc[cout].
void resnet_block(const float* x, const RS& rw, int H, int W,
                  float* out, float* t1, float* t2, float* t3, float* tsc) {
    const int HW = H * W;
    groupnorm(x, rw.cin, H, W, rw.n1w.data(), rw.n1b.data(), t1);
    silu_(t1, (size_t)rw.cin * HW);
    conv3x3(t1, rw.cin, H, W, rw.c1w.data(), rw.c1b.data(), rw.cout, t2);
    groupnorm(t2, rw.cout, H, W, rw.n2w.data(), rw.n2b.data(), t3);
    silu_(t3, (size_t)rw.cout * HW);
    conv3x3(t3, rw.cout, H, W, rw.c2w.data(), rw.c2b.data(), rw.cout, out);
    if (!rw.scw.empty()) {
        conv1x1(x, rw.cin, H, W, rw.scw.data(), rw.scb.data(), rw.cout, tsc);
        for (size_t i = 0; i < (size_t)rw.cout * HW; ++i) out[i] += tsc[i];
    } else {
        for (size_t i = 0; i < (size_t)rw.cout * HW; ++i) out[i] += x[i];
    }
}

// Upsample: nearest x2 then conv3x3 (pad 1). x [C,H,W] -> up [C,2H,2W] -> out [C,2H,2W].
void upsample(const float* x, int C, int H, int W, const float* cw, const float* cb,
              float* up, float* out) {
    const int H2 = H * 2, W2 = W * 2;
    par_for(C * H, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            int c = r / H, h = r % H;
            const float* xr = x + (size_t)c * H * W + (size_t)h * W;
            float* u0 = up + (size_t)c * H2 * W2 + (size_t)(h * 2) * W2;
            float* u1 = u0 + W2;
            for (int w = 0; w < W; ++w) {
                u0[w * 2] = u0[w * 2 + 1] = u1[w * 2] = u1[w * 2 + 1] = xr[w];
            }
        }
    });
    conv3x3(up, C, H2, W2, cw, cb, C, out);
}

struct VAEWeights {
    std::vector<float> bn_mean, bn_var;
    std::vector<float> pqc_w, pqc_b;
    std::vector<float> cin_w, cin_b, cout_w, cout_b, normout_w, normout_b;
    std::vector<RS> mid_res;   // 2 (512->512)
    std::vector<float> m_gnw, m_gnb, m_qw, m_qb, m_kw, m_kb, m_vw, m_vb, m_pw, m_pb;
    std::vector<RS> up_res;    // 12 = ub*3+rb
    std::vector<US> up_us;     // 3 (ub0,1,2)

    bool load(const std::string& path, std::string* err) {
        SafetensorsFile st;
        if (st.open(path) != ErrorCode::OK) { *err = "safetensors open failed: " + path; return false; }
        auto add = [&](const std::string& name, float* dst, size_t expect) -> bool {
            const STTensorInfo* t = st.find_tensor(name);
            if (!t) { *err = "missing tensor: " + name; return false; }
            if (t->dtype != STDType::F32) { *err = name + ": dtype != F32"; return false; }
            size_t n = t->byte_size / 4;
            if (n != expect) { *err = name + ": numel " + std::to_string(n) + " != " + std::to_string(expect); return false; }
            std::memcpy(dst, st.tensor_data(*t), n * 4);
            return true;
        };
        auto load_res = [&](const std::string& pfx, int cin, int cout, RS& rs) -> bool {
            rs.cin = cin; rs.cout = cout;
            rs.n1w.assign(cin, 0.f); rs.n1b.assign(cin, 0.f);
            rs.c1w.assign((size_t)cout * cin * 9, 0.f); rs.c1b.assign(cout, 0.f);
            rs.n2w.assign(cout, 0.f); rs.n2b.assign(cout, 0.f);
            rs.c2w.assign((size_t)cout * cout * 9, 0.f); rs.c2b.assign(cout, 0.f);
            if (cin != cout) { rs.scw.assign((size_t)cout * cin, 0.f); rs.scb.assign(cout, 0.f); }
            if (!add(pfx + "norm1.weight", rs.n1w.data(), cin)) return false;
            if (!add(pfx + "norm1.bias", rs.n1b.data(), cin)) return false;
            if (!add(pfx + "conv1.weight", rs.c1w.data(), (size_t)cout * cin * 9)) return false;
            if (!add(pfx + "conv1.bias", rs.c1b.data(), cout)) return false;
            if (!add(pfx + "norm2.weight", rs.n2w.data(), cout)) return false;
            if (!add(pfx + "norm2.bias", rs.n2b.data(), cout)) return false;
            if (!add(pfx + "conv2.weight", rs.c2w.data(), (size_t)cout * cout * 9)) return false;
            if (!add(pfx + "conv2.bias", rs.c2b.data(), cout)) return false;
            if (cin != cout) {
                if (!add(pfx + "conv_shortcut.weight", rs.scw.data(), (size_t)cout * cin)) return false;
                if (!add(pfx + "conv_shortcut.bias", rs.scb.data(), cout)) return false;
            }
            return true;
        };

        bn_mean.assign(LAT_C, 0.f); bn_var.assign(LAT_C, 0.f);
        if (!add("bn.running_mean", bn_mean.data(), LAT_C)) return false;
        if (!add("bn.running_var", bn_var.data(), LAT_C)) return false;
        pqc_w.assign((size_t)Z_C * Z_C, 0.f); pqc_b.assign(Z_C, 0.f);
        if (!add("post_quant_conv.weight", pqc_w.data(), (size_t)Z_C * Z_C)) return false;
        if (!add("post_quant_conv.bias", pqc_b.data(), Z_C)) return false;
        cin_w.assign((size_t)512 * Z_C * 9, 0.f); cin_b.assign(512, 0.f);
        if (!add("decoder.conv_in.weight", cin_w.data(), (size_t)512 * Z_C * 9)) return false;
        if (!add("decoder.conv_in.bias", cin_b.data(), 512)) return false;
        cout_w.assign((size_t)3 * 128 * 9, 0.f); cout_b.assign(3, 0.f);
        if (!add("decoder.conv_out.weight", cout_w.data(), (size_t)3 * 128 * 9)) return false;
        if (!add("decoder.conv_out.bias", cout_b.data(), 3)) return false;
        normout_w.assign(128, 0.f); normout_b.assign(128, 0.f);
        if (!add("decoder.conv_norm_out.weight", normout_w.data(), 128)) return false;
        if (!add("decoder.conv_norm_out.bias", normout_b.data(), 128)) return false;

        mid_res.resize(2);
        for (int i = 0; i < 2; ++i) {
            char p[96]; std::snprintf(p, sizeof p, "decoder.mid_block.resnets.%d.", i);
            if (!load_res(p, 512, 512, mid_res[i])) return false;
        }
        m_gnw.assign(512, 0.f); m_gnb.assign(512, 0.f);
        m_qw.assign((size_t)512 * 512, 0.f); m_qb.assign(512, 0.f);
        m_kw.assign((size_t)512 * 512, 0.f); m_kb.assign(512, 0.f);
        m_vw.assign((size_t)512 * 512, 0.f); m_vb.assign(512, 0.f);
        m_pw.assign((size_t)512 * 512, 0.f); m_pb.assign(512, 0.f);
        if (!add("decoder.mid_block.attentions.0.group_norm.weight", m_gnw.data(), 512)) return false;
        if (!add("decoder.mid_block.attentions.0.group_norm.bias", m_gnb.data(), 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_q.weight", m_qw.data(), (size_t)512 * 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_q.bias", m_qb.data(), 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_k.weight", m_kw.data(), (size_t)512 * 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_k.bias", m_kb.data(), 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_v.weight", m_vw.data(), (size_t)512 * 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_v.bias", m_vb.data(), 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_out.0.weight", m_pw.data(), (size_t)512 * 512)) return false;
        if (!add("decoder.mid_block.attentions.0.to_out.0.bias", m_pb.data(), 512)) return false;

        const int ub_cin[4][3] = { {512,512,512}, {512,512,512}, {512,256,256}, {256,128,128} };
        const int ub_cout[4][3] = { {512,512,512}, {512,512,512}, {256,256,256}, {128,128,128} };
        up_res.resize(12);
        for (int ub = 0; ub < 4; ++ub)
            for (int rb = 0; rb < 3; ++rb) {
                char p[112]; std::snprintf(p, sizeof p, "decoder.up_blocks.%d.resnets.%d.", ub, rb);
                if (!load_res(p, ub_cin[ub][rb], ub_cout[ub][rb], up_res[ub * 3 + rb])) return false;
            }
        const int upsv_c[3] = { 512, 512, 256 };
        up_us.resize(3);
        for (int ub = 0; ub < 3; ++ub) {
            int c = upsv_c[ub];
            up_us[ub].c = c;
            up_us[ub].w.assign((size_t)c * c * 9, 0.f);
            up_us[ub].b.assign(c, 0.f);
            char p[112]; std::snprintf(p, sizeof p, "decoder.up_blocks.%d.upsamplers.0.conv.", ub);
            const std::string a(p);
            if (!add(a + "weight", up_us[ub].w.data(), (size_t)c * c * 9)) return false;
            if (!add(a + "bias", up_us[ub].b.data(), c)) return false;
        }
        return true;
    }
};

} // namespace

int flux2_vae_cmd(int argc, char** argv) {
    if (argc < 5) { std::printf("usage: --flux2-vae <file.safetensors> <latent.bin> <out.bin>\n"); return 2; }
    // GPU path first (S6-3): same contract, ~30-100x faster at 1024^2.
    // FLUX2_VAE_FORCE_CPU=1 opts out; failures print and fall through to CPU.
    const char* force_cpu = std::getenv("FLUX2_VAE_FORCE_CPU");
    if ((!force_cpu || force_cpu[0] == '0') && flux2_vae_gpu_available()) {
        int rc = flux2_vae_gpu_try_cli(argc, argv);
        if (rc != 1) return rc;
        std::printf("flux2-vae: GPU path unavailable — using CPU port\n");
    }
    if (g_flux2_no_cpu_fallback.load()) {
        std::printf("flux2-vae: GPU path failed or unavailable — CPU fallback disabled (--no-cpu-fallback)\n");
        return 1;
    }
    VAEWeights w;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    auto el = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    if (!w.load(argv[2], &err)) { std::printf("flux2-vae: load failed: %s\n", err.c_str()); return 2; }
    std::printf("flux2-vae: weights loaded %.1fs\n", el());

    std::ifstream lf(argv[3], std::ios::binary | std::ios::ate);
    if (!lf) { std::printf("flux2-vae: cannot open latent %s\n", argv[3]); return 2; }
    size_t ln = (size_t)lf.tellg() / 4;
    lf.close();
    if (ln % LAT_C != 0) { std::printf("flux2-vae: latent numel %zu not /%d\n", ln, LAT_C); return 2; }
    int HWl = (int)(ln / LAT_C);
    int Hl = (int)std::lround(std::sqrt((double)HWl));
    if (Hl * Hl != HWl) { std::printf("flux2-vae: latent not square (H=%d)\n", Hl); return 2; }
    std::vector<float> z((size_t)LAT_C * Hl * Hl);
    { std::ifstream f(argv[3], std::ios::binary); f.read((char*)z.data(), (std::streamsize)(z.size() * 4)); }
    const int H2 = Hl * PS, W2 = Hl * PS;
    std::printf("flux2-vae: latent [%d,%d,%d] -> image [%d,%d]\n", LAT_C, Hl, Hl, H2 * 8, W2 * 8);

    // (1) bn de-norm
    std::vector<float> zden((size_t)LAT_C * Hl * Hl);
    {
        std::vector<float> s(LAT_C);
        for (int c = 0; c < LAT_C; ++c) s[c] = std::sqrt(w.bn_var[c] + BN_EPS);
        for (int c = 0; c < LAT_C; ++c)
            for (int i = 0; i < Hl * Hl; ++i)
                zden[(size_t)c * Hl * Hl + i] = z[(size_t)c * Hl * Hl + i] * s[c] + w.bn_mean[c];
    }
    // (2) pixel_shuffle -> [Z_C, H2, W2]
    std::vector<float> zsh((size_t)Z_C * H2 * W2);
    for (int c = 0; c < Z_C; ++c)
        for (int p = 0; p < PS; ++p)
            for (int q = 0; q < PS; ++q) {
                int ic = 4 * c + 2 * p + q;
                for (int i = 0; i < Hl; ++i)
                    for (int j = 0; j < Hl; ++j)
                        zsh[((size_t)c * H2 + i * PS + p) * W2 + j * PS + q] = zden[((size_t)ic * Hl + i) * Hl + j];
            }
    // (3) post_quant_conv
    std::vector<float> zpq((size_t)Z_C * H2 * W2);
    conv1x1(zsh.data(), Z_C, H2, W2, w.pqc_w.data(), w.pqc_b.data(), Z_C, zpq.data());

    // (4) decoder. h = current activation [C, Hc, Wc].
    std::vector<float> h((size_t)512 * H2 * W2);
    conv3x3(zpq.data(), Z_C, H2, W2, w.cin_w.data(), w.cin_b.data(), 512, h.data());
    int Hc = H2, Wc = W2;

    // mid: resnet, attn, resnet (512 @ H2)
    auto T = [&](int C, int H, int W) { return std::vector<float>((size_t)C * H * W); };
    {
        auto t1 = T(512, Hc, Wc), t2 = T(512, Hc, Wc), t3 = T(512, Hc, Wc), tsc = T(512, Hc, Wc);
        // mid_res[0]: ping-pong (read h, write o1, swap) — resnet_block residual needs x preserved
        auto o1 = T(512, Hc, Wc);
        resnet_block(h.data(), w.mid_res[0], Hc, Wc, o1.data(), t1.data(), t2.data(), t3.data(), tsc.data());
        h.swap(o1);
        // attn
        auto q = T(512, Hc, Wc), k = T(512, Hc, Wc), v = T(512, Hc, Wc), a = T(512, Hc, Wc), an = T(512, Hc, Wc), ao = T(512, Hc, Wc);
        groupnorm(h.data(), 512, Hc, Wc, w.m_gnw.data(), w.m_gnb.data(), an.data());
        conv1x1(an.data(), 512, Hc, Wc, w.m_qw.data(), w.m_qb.data(), 512, q.data());
        conv1x1(an.data(), 512, Hc, Wc, w.m_kw.data(), w.m_kb.data(), 512, k.data());
        conv1x1(an.data(), 512, Hc, Wc, w.m_vw.data(), w.m_vb.data(), 512, v.data());
        attn_single(q.data(), k.data(), v.data(), 512, Hc * Wc, a.data());
        conv1x1(a.data(), 512, Hc, Wc, w.m_pw.data(), w.m_pb.data(), 512, ao.data());
        for (size_t i = 0; i < (size_t)512 * Hc * Wc; ++i) h[i] += ao[i];
        // mid_res[1]: ping-pong
        auto o2 = T(512, Hc, Wc);
        resnet_block(h.data(), w.mid_res[1], Hc, Wc, o2.data(), t1.data(), t2.data(), t3.data(), tsc.data());
        h.swap(o2);
    }
    std::printf("flux2-vae: mid done %.1fs\n", el());

    // helper: run the 3 resnets of an up_block. Ping-pong: read h, write a fresh o1, swap
    // h<-o1 each step so the residual (out += x) always sees the preserved input x.
    auto run_res3 = [&](int ub, int C) {
        (void)C;
        for (int rb = 0; rb < 3; ++rb) {
            RS& rw = w.up_res[ub * 3 + rb];
            auto o1 = T(rw.cout, Hc, Wc);
            auto a1 = T(rw.cin, Hc, Wc), b1 = T(rw.cout, Hc, Wc), c1 = T(rw.cout, Hc, Wc), s1 = T(rw.cout, Hc, Wc);
            resnet_block(h.data(), rw, Hc, Wc, o1.data(), a1.data(), b1.data(), c1.data(), s1.data());
            h.swap(o1);
        }
    };

    // up_blocks.0 (512 @ Hc) + upsampler
    run_res3(0, 512);
    std::printf("flux2-vae: up0 res %.1fs\n", el());
    {
        auto up = T(512, Hc * 2, Wc * 2), oh = T(512, Hc * 2, Wc * 2);
        upsample(h.data(), 512, Hc, Wc, w.up_us[0].w.data(), w.up_us[0].b.data(), up.data(), oh.data());
        h.swap(oh); Hc *= 2; Wc *= 2;
    }
    // up_blocks.1 (512) + upsampler
    run_res3(1, 512);
    std::printf("flux2-vae: up1 res %.1fs\n", el());
    {
        auto up = T(512, Hc * 2, Wc * 2), oh = T(512, Hc * 2, Wc * 2);
        upsample(h.data(), 512, Hc, Wc, w.up_us[1].w.data(), w.up_us[1].b.data(), up.data(), oh.data());
        h.swap(oh); Hc *= 2; Wc *= 2;
    }
    std::printf("flux2-vae: up1 upsample %dx%d %.1fs\n", Hc, Wc, el());
    // up_blocks.2 (512->256 + 256) + upsampler
    run_res3(2, 256);
    std::printf("flux2-vae: up2 res %.1fs\n", el());
    {
        auto up = T(256, Hc * 2, Wc * 2), oh = T(256, Hc * 2, Wc * 2);
        upsample(h.data(), 256, Hc, Wc, w.up_us[2].w.data(), w.up_us[2].b.data(), up.data(), oh.data());
        h.swap(oh); Hc *= 2; Wc *= 2;
    }
    std::printf("flux2-vae: up2 upsample %dx%d %.1fs\n", Hc, Wc, el());
    // up_blocks.3 (256->128 + 128), no upsampler
    run_res3(3, 128);
    std::printf("flux2-vae: up3 res %.1fs\n", el());

    // norm_out GroupNorm(32,128) -> SiLU -> conv_out 128->3
    {
        auto tn = T(128, Hc, Wc), oh = T(3, Hc, Wc);
        groupnorm(h.data(), 128, Hc, Wc, w.normout_w.data(), w.normout_b.data(), tn.data());
        silu_(tn.data(), (size_t)128 * Hc * Wc);
        conv3x3(tn.data(), 128, Hc, Wc, w.cout_w.data(), w.cout_b.data(), 3, oh.data());
        h.swap(oh);
    }
    std::printf("flux2-vae: decode done %.1fs out [%d,%d,%d]\n", el(), 3, Hc, Wc);

    std::ofstream of(argv[4], std::ios::binary);
    if (!of) { std::printf("flux2-vae: cannot write %s\n", argv[4]); return 2; }
    of.write((const char*)h.data(), (std::streamsize)(h.size() * 4));
    of.close();
    std::printf("flux2-vae: wrote %s (%zu floats)\n", argv[4], h.size());
    return 0;
}

} // namespace ltx_strata