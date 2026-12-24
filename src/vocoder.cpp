// ltx-strata :: vocoder.cpp — Step 6: BigVGAN v2 vocoder (base, mel->wav16).
// Channel-first [C,T] activations, bf16 in / fp32 accum. See AUDIO_VAE_ARCHITECTURE.md spec.
// Buffer roles (sc.buf): 0,1 stage ping-pong (cur/other); 2 acc; 3 P; 4 Q; 5 A; 6 B; 7 Cb;
//   8 xs (resblock sum); 9 spare; 10-13 Activation1d params (up_filter/down_filter/alpha/beta).
#include "vocoder.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

namespace ltx_strata {

static void vcdump(const char* name, const uint16_t* dev, size_t numel) {
    static std::string dir = []() {
        const char* e = std::getenv("LTX_VOC_STAGES");
        return e ? std::string(e) : std::string();
    }();
    if (dir.empty()) return;
    std::vector<uint16_t> h(numel);
    if (cudaMemcpy(h.data(), dev, numel * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    std::string path = dir + "/" + name + ".u16";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fwrite(h.data(), 2, numel, f);
    std::fclose(f);
    std::printf("  [vocstage] %s (%zu)\n", name, numel);
}

static bool vref(const SafetensorsFile& st, const std::string& name, VaeRef& r) {
    const STTensorInfo* t = st.find_tensor(name.c_str());
    if (!t || t->dtype != STDType::BF16) return false;
    r.data = (const uint16_t*)st.tensor_data(*t);
    r.numel = t->byte_size / 2;
    return true;
}

static int get_padding(int k, int d) { return (k * d - d) / 2; }

// ---------------- weight loading ----------------------------------------------

ErrorCode VocoderW::load(const SafetensorsFile& st) {
    auto need = [&](bool ok, const std::string& n) -> ErrorCode {
        if (!ok) { std::fprintf(stderr, "vocoder: missing tensor %s\n", n.c_str()); return ErrorCode::ERR_INVALID_SHAPE; }
        return ErrorCode::OK;
    };
    // config (confirmed from checkpoint)
    cfg.num_upsamples = 6; cfg.num_kernels = 3; cfg.init_ch = 1536; cfg.in_ch = 128; cfg.out_ch = 2;
    const int rates[6] = {5, 2, 2, 2, 2, 2};
    const int uk[6] = {11, 4, 4, 4, 4, 4};
    const int rbk[3] = {3, 7, 11};
    for (int i = 0; i < 6; ++i) { cfg.up_rates[i] = rates[i]; cfg.up_kernels[i] = uk[i]; }
    for (int j = 0; j < 3; ++j) cfg.rb_kernels[j] = rbk[j];
    for (int j = 0; j < 3; ++j) for (int m = 0; m < 3; ++m) cfg.rb_dilations[j][m] = (j == 0 ? 1 : 1) * (m == 0 ? 1 : m == 1 ? 3 : 5);
    cfg.upsample_factor = 160;
    cfg.use_bias_final = false; cfg.apply_final_act = true;

    const std::string P = "vocoder.vocoder.";
    // conv_pre 128->1536 k7
    if (need(vref(st, P + "conv_pre.weight", conv_pre.w), "conv_pre.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "conv_pre.bias", conv_pre.b), "conv_pre.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    conv_pre.in = 128; conv_pre.out = 1536; conv_pre.k = 7; conv_pre.pad = 3;

    // ups (ConvTranspose1d, weight [in,out,k])
    for (int i = 0; i < 6; ++i) {
        char b[96];
        std::snprintf(b, sizeof(b), "%sups.%d.weight", P.c_str(), i);
        if (need(vref(st, b, ups[i].w), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(b, sizeof(b), "%sups.%d.bias", P.c_str(), i);
        if (need(vref(st, b, ups[i].b), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        ups[i].in = 1536 >> i; ups[i].out = 1536 >> (i + 1); ups[i].k = uk[i];
        ups[i].stride = rates[i]; ups[i].pad = (uk[i] - rates[i]) / 2; ups[i].transposed = true;
    }
    // resblocks (18 AMPBlock1): N = i*3+j, ch = 1536>>(i+1), k = rbk[j]
    const int dil[3] = {1, 3, 5};
    for (int N = 0; N < 18; ++N) {
        int i = N / 3, j = N % 3, ch = 1536 >> (i + 1), k = rbk[j];
        char b[128];
        for (int m = 0; m < 3; ++m) {
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs1.%d.weight", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].c1[m].w), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs1.%d.bias", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].c1[m].b), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            resblocks[N].c1[m].in = ch; resblocks[N].c1[m].out = ch; resblocks[N].c1[m].k = k;
            resblocks[N].c1[m].pad = get_padding(k, dil[m]);
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs2.%d.weight", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].c2[m].w), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs2.%d.bias", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].c2[m].b), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            resblocks[N].c2[m].in = ch; resblocks[N].c2[m].out = ch; resblocks[N].c2[m].k = k;
            resblocks[N].c2[m].pad = get_padding(k, 1);
            // acts1[m]
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.act.alpha", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a1[m].alpha), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.act.beta", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a1[m].beta), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.upsample.filter", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a1[m].up_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.downsample.lowpass.filter", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a1[m].down_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            // acts2[m]
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.act.alpha", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a2[m].alpha), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.act.beta", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a2[m].beta), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.upsample.filter", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a2[m].up_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.downsample.lowpass.filter", P.c_str(), N, m);
            if (need(vref(st, b, resblocks[N].a2[m].down_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        }
    }
    // act_post (ch 24)
    if (need(vref(st, P + "act_post.act.alpha", act_post.alpha), "act_post.alpha") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "act_post.act.beta", act_post.beta), "act_post.beta") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "act_post.upsample.filter", act_post.up_filter), "act_post.up") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "act_post.downsample.lowpass.filter", act_post.down_filter), "act_post.down") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    // conv_post 24->2 k7 (NO bias)
    if (need(vref(st, P + "conv_post.weight", conv_post.w), "conv_post.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    conv_post.in = 24; conv_post.out = 2; conv_post.k = 7; conv_post.pad = 3;
    return ErrorCode::OK;
}

// ---------------- conv helpers (H2D weight + kernel) --------------------------

static ErrorCode conv1d_h2d(const VocConvW& cw, const uint16_t* x, uint16_t* y,
                            int Co, int Ci, int T, int k, int d, int pad, VocoderScratch& sc) {
    if (cw.w.numel > sc.wtile_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (cudaMemcpy(sc.wtile, cw.w.data, cw.w.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    const uint16_t* db = nullptr;
    if (cw.b.valid()) {
        if (cw.b.numel > sc.btile_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
        if (cudaMemcpy(sc.btile, cw.b.data, cw.b.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
        db = sc.btile;
    }
    conv1d_cf_gpu(x, sc.wtile, db, y, Co, Ci, T, k, d, pad);
    return ErrorCode::OK;
}

static ErrorCode convT_h2d(const VocConvW& cw, const uint16_t* x, uint16_t* y,
                           int Ci, int Co, int T, int k, int s, int p, VocoderScratch& sc) {
    if (cw.w.numel > sc.wtile_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (cudaMemcpy(sc.wtile, cw.w.data, cw.w.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    const uint16_t* db = nullptr;
    if (cw.b.valid()) {
        if (cw.b.numel > sc.btile_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
        if (cudaMemcpy(sc.btile, cw.b.data, cw.b.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
        db = sc.btile;
    }
    convT_cf_gpu(x, sc.wtile, db, y, Ci, Co, T, k, s, p);
    return ErrorCode::OK;
}

// Activation1d: UpSample1d(kaiser r2) -> SnakeBeta -> LowPass(k12 s2). x [C,T] -> out [C,T].
// Scratch: A=buf[5] B=buf[6] Cb=buf[7]; params H2D into buf[10..13].
static ErrorCode activation1d(const uint16_t* x, uint16_t* out, int C, int T,
                              const VocActW& a, VocoderScratch& sc) {
    uint16_t* A = sc.buf[5]; uint16_t* B = sc.buf[6]; uint16_t* Cb = sc.buf[7];
    uint16_t* p_up = sc.buf[10]; uint16_t* p_dn = sc.buf[11]; uint16_t* p_al = sc.buf[12]; uint16_t* p_be = sc.buf[13];
    // filters are SHARED (1,1,12) = 12 elems; alpha/beta per-channel [C].
    if (cudaMemcpy(p_up, a.up_filter.data, a.up_filter.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(p_dn, a.down_filter.data, a.down_filter.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(p_al, a.alpha.data, a.alpha.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    if (cudaMemcpy(p_be, a.beta.data, a.beta.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    // UpSample1d: pad(5,5) -> convT_dw(s2, x2) -> crop[15:-15]  => 2T
    replicate_pad1d_gpu(x, A, C, T, 5, 5);                       // A [C, T+10]
    convT_dw_gpu(A, p_up, B, C, T + 10, 12, 2, 2.0f);            // B [C, 2T+30]
    crop1d_cf_gpu(B, Cb, C, 2 * T + 30, 2 * T, 15);              // Cb [C, 2T]
    snake_beta_gpu(Cb, p_al, p_be, Cb, C, 2 * T);                // in-place
    // LowPass(k12,s2): pad(5,6) -> conv1d_dw(s2)  => T
    replicate_pad1d_gpu(Cb, A, C, 2 * T, 5, 6);                  // A [C, 2T+11]
    conv1d_dw_gpu(A, p_dn, out, C, 2 * T + 11, 12, 2);           // out [C, T]
    return ErrorCode::OK;
}

// AMPBlock1 with FROZEN input x (result -> acc). acc starts as copy of x; acc += chain per pair.
static ErrorCode resblock_amp(const VocAMPW& amp, const uint16_t* x, uint16_t* acc,
                              uint16_t* P, uint16_t* Q, int C, int T, int k,
                              const int dil[3], VocoderScratch& sc) {
    if (cudaMemcpyAsync(acc, x, (size_t)C * T * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    for (int m = 0; m < 3; ++m) {
        if (activation1d(acc, P, C, T, amp.a1[m], sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
        if (conv1d_h2d(amp.c1[m], P, Q, C, C, T, k, dil[m], get_padding(k, dil[m]), sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
        if (activation1d(Q, P, C, T, amp.a2[m], sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
        if (conv1d_h2d(amp.c2[m], P, Q, C, C, T, k, 1, get_padding(k, 1), sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
        add_bf16_gpu(acc, Q, acc, (size_t)C * T);                 // acc += xt
    }
    return ErrorCode::OK;
}

// ---------------- forward ------------------------------------------------------

ErrorCode vocoder_forward(const VocoderW& w, VocoderScratch& sc,
                          const uint16_t* mel_in, size_t n_mel, size_t Tm,
                          uint16_t* wav_out) {
    const VocConfig& c = w.cfg;
    uint16_t* curA = sc.buf[0]; uint16_t* curB = sc.buf[1];
    uint16_t* acc = sc.buf[2]; uint16_t* P = sc.buf[3]; uint16_t* Q = sc.buf[4];
    uint16_t* xs = sc.buf[8];
    const int dil[3] = {1, 3, 5};

    // 1) mel_in [2, n_mel, Tm] -> cur [128, Tm] (channel cat == flat copy)
    if (cudaMemcpyAsync(curA, mel_in, 128 * Tm * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    uint16_t* cur = curA; uint16_t* other = curB;
    size_t T = Tm;

    // 2) conv_pre 128->1536 k7 pad3
    if (conv1d_h2d(w.conv_pre, cur, other, 1536, 128, (int)T, 7, 1, 3, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    std::swap(cur, other);
    vcdump("v0_convin", cur, 1536 * T);

    // 3) up stages
    for (int i = 0; i < 6; ++i) {
        int ch = 1536 >> (i + 1), Ci = 1536 >> i;
        int rate = c.up_rates[i], k = c.up_kernels[i], p = (k - rate) / 2;
        if (convT_h2d(w.ups[i], cur, other, Ci, ch, (int)T, k, rate, p, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
        std::swap(cur, other);
        T *= (size_t)rate;
        vcdump(("v1_up" + std::to_string(i)).c_str(), cur, (size_t)ch * T);
        // resblock average: xs = sum resblocks[cur], cur = xs/3
        if (cudaMemsetAsync(xs, 0, (size_t)ch * T * 2) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
        for (int j = 0; j < 3; ++j) {
            if (resblock_amp(w.resblocks[i * 3 + j], cur, acc, P, Q, ch, (int)T, c.rb_kernels[j], dil, sc) != ErrorCode::OK)
                return ErrorCode::ERR_CUDA_OOM;
            add_bf16_gpu(xs, acc, xs, (size_t)ch * T);
        }
        scale_bf16_gpu(xs, cur, (size_t)ch * T, 1.0f / 3.0f);
    }
    vcdump("v2_laststage", cur, 24 * T);

    // 4) act_post Activation1d(SnakeBeta) 24->24
    if (activation1d(cur, other, 24, (int)T, w.act_post, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    std::swap(cur, other);

    // 5) conv_post 24->2 k7 pad3 (no bias)
    if (conv1d_h2d(w.conv_post, cur, other, 2, 24, (int)T, 7, 1, 3, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    std::swap(cur, other);

    // 6) clamp -> wav_out [2, T]
    clamp_bf16_gpu(cur, wav_out, 2 * T, -1.0f, 1.0f);
    vcdump("v3_wav", wav_out, 2 * T);
    return ErrorCode::OK;
}

} // namespace ltx_strata