// ltx-strata :: vocoder.cpp — Step 6: BigVGAN v2 vocoder (base, mel->wav16).
// Channel-first [C,T] activations, bf16 in / fp32 accum. See AUDIO_VAE_ARCHITECTURE.md spec.
// Buffer roles (sc.buf): 0,1 stage ping-pong (cur/other); 2 acc; 3 P; 4 Q; 5 A; 6 B; 7 Cb;
//   8 xs (resblock sum); 9 spare; 10-13 Activation1d params (up_filter/down_filter/alpha/beta).
#include "vocoder.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

// host f32 -> bf16 bits (round-to-nearest-even; matches d_f2bf).
static uint16_t f2bf_host(float v) {
    uint32_t u; std::memcpy(&u, &v, 4);
    u += ((u >> 16) & 1) + 0x7FFF;
    return (uint16_t)(u >> 16);
}

// ---------------- weight loading ----------------------------------------------

// Generic Vocoder weight load. P = key prefix ("vocoder.vocoder." / "vocoder.bwe_generator.").
static ErrorCode load_vocoder(const SafetensorsFile& st, VocoderW& w, const std::string& P,
                              int num_stages, int init_ch, const int rates[], const int uk[],
                              bool apply_final_act) {
    auto need = [&](bool ok, const std::string& n) -> ErrorCode {
        if (!ok) { std::fprintf(stderr, "vocoder: missing tensor %s\n", n.c_str()); return ErrorCode::ERR_INVALID_SHAPE; }
        return ErrorCode::OK;
    };
    w.cfg.num_upsamples = num_stages; w.cfg.num_kernels = 3; w.cfg.init_ch = init_ch;
    w.cfg.in_ch = 128; w.cfg.out_ch = 2;
    int factor = 1;
    for (int i = 0; i < num_stages; ++i) {
        w.cfg.up_rates[i] = rates[i]; w.cfg.up_kernels[i] = uk[i];
        factor *= rates[i];
    }
    const int rbk[3] = {3, 7, 11};
    for (int j = 0; j < 3; ++j) {
        w.cfg.rb_kernels[j] = rbk[j];
        for (int m = 0; m < 3; ++m) w.cfg.rb_dilations[j][m] = (m == 0 ? 1 : m == 1 ? 3 : 5);
    }
    w.cfg.upsample_factor = factor;
    w.cfg.use_bias_final = false; w.cfg.apply_final_act = apply_final_act;
    const int FC = init_ch >> num_stages;    // final channels (24 base / 16 bwe)

    // conv_pre 128 -> init_ch k7 pad3
    if (need(vref(st, P + "conv_pre.weight", w.conv_pre.w), "conv_pre.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "conv_pre.bias", w.conv_pre.b), "conv_pre.bias") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    w.conv_pre.in = 128; w.conv_pre.out = init_ch; w.conv_pre.k = 7; w.conv_pre.pad = 3;

    // ups (ConvTranspose1d, weight [in,out,k])
    for (int i = 0; i < num_stages; ++i) {
        char b[128];
        std::snprintf(b, sizeof(b), "%sups.%d.weight", P.c_str(), i);
        if (need(vref(st, b, w.ups[i].w), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        std::snprintf(b, sizeof(b), "%sups.%d.bias", P.c_str(), i);
        if (need(vref(st, b, w.ups[i].b), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        w.ups[i].in = init_ch >> i; w.ups[i].out = init_ch >> (i + 1); w.ups[i].k = uk[i];
        w.ups[i].stride = rates[i]; w.ups[i].pad = (uk[i] - rates[i]) / 2; w.ups[i].transposed = true;
    }
    // resblocks (num_stages*3 AMPBlock1): N = i*3+j, ch = init_ch>>(i+1), k = rbk[j]
    const int dil[3] = {1, 3, 5};
    for (int N = 0; N < num_stages * 3; ++N) {
        int i = N / 3, j = N % 3, ch = init_ch >> (i + 1), k = rbk[j];
        char b[160];
        for (int m = 0; m < 3; ++m) {
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs1.%d.weight", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].c1[m].w), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs1.%d.bias", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].c1[m].b), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            w.resblocks[N].c1[m].in = ch; w.resblocks[N].c1[m].out = ch; w.resblocks[N].c1[m].k = k;
            w.resblocks[N].c1[m].pad = get_padding(k, dil[m]);
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs2.%d.weight", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].c2[m].w), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.convs2.%d.bias", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].c2[m].b), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            w.resblocks[N].c2[m].in = ch; w.resblocks[N].c2[m].out = ch; w.resblocks[N].c2[m].k = k;
            w.resblocks[N].c2[m].pad = get_padding(k, 1);
            // acts1[m]
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.act.alpha", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a1[m].alpha), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.act.beta", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a1[m].beta), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.upsample.filter", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a1[m].up_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts1.%d.downsample.lowpass.filter", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a1[m].down_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            // acts2[m]
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.act.alpha", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a2[m].alpha), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.act.beta", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a2[m].beta), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.upsample.filter", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a2[m].up_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
            std::snprintf(b, sizeof(b), "%sresblocks.%d.acts2.%d.downsample.lowpass.filter", P.c_str(), N, m);
            if (need(vref(st, b, w.resblocks[N].a2[m].down_filter), b) != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
        }
    }
    // act_post (FC ch)
    if (need(vref(st, P + "act_post.act.alpha", w.act_post.alpha), "act_post.alpha") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "act_post.act.beta", w.act_post.beta), "act_post.beta") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "act_post.upsample.filter", w.act_post.up_filter), "act_post.up") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    if (need(vref(st, P + "act_post.downsample.lowpass.filter", w.act_post.down_filter), "act_post.down") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    // conv_post FC->2 k7 (NO bias; use_bias_at_final=false for both base and bwe)
    if (need(vref(st, P + "conv_post.weight", w.conv_post.w), "conv_post.weight") != ErrorCode::OK) return ErrorCode::ERR_INVALID_SHAPE;
    w.conv_post.in = FC; w.conv_post.out = 2; w.conv_post.k = 7; w.conv_post.pad = 3;
    return ErrorCode::OK;
}

ErrorCode VocoderW::load(const SafetensorsFile& st) {
    const int rates[6] = {5, 2, 2, 2, 2, 2};
    const int uk[6] = {11, 4, 4, 4, 4, 4};
    is_bwe = false;
    return load_vocoder(st, *this, "vocoder.vocoder.", 6, 1536, rates, uk, /*apply_final_act*/ true);
}

ErrorCode VocoderW::load_bwe(const SafetensorsFile& st) {
    const int rates[5] = {6, 5, 2, 2, 2};
    const int uk[5] = {12, 11, 4, 4, 4};
    ErrorCode rc = load_vocoder(st, *this, "vocoder.bwe_generator.", 5, 512, rates, uk, /*apply_final_act*/ false);
    if (rc != ErrorCode::OK) return rc;
    // mel_stft bases (loaded from ckpt so the BWE mel is bit-identical to training).
    if (!vref(st, "vocoder.mel_stft.stft_fn.forward_basis", stft_fwd_basis)) {
        std::fprintf(stderr, "bwe: missing vocoder.mel_stft.stft_fn.forward_basis\n"); return ErrorCode::ERR_INVALID_SHAPE;
    }
    if (!vref(st, "vocoder.mel_stft.mel_basis", mel_basis)) {
        std::fprintf(stderr, "bwe: missing vocoder.mel_stft.mel_basis\n"); return ErrorCode::ERR_INVALID_SHAPE;
    }
    stft_hop = 80; stft_nfft = 512; stft_nfreqs = 257; stft_nmel = 64;
    bwe_ratio = 3;                      // 48000 / 16000
    is_bwe = true;
    // hann UpSample1d(ratio=3) filter — persistent=False, computed as in vocoder.py:
    //   rolloff 0.99, lowpass_filter_width 6, width = ceil(6/0.99) = 7, k = 2*width*ratio+1 = 43
    //   t = (i/ratio - width)*rolloff; window = cos(clamp(t,±6)*pi/6/2)^2
    //   filter = sinc(t)*window*rolloff/ratio   (NO sum-normalization; f32 -> bf16 buffer)
    const float rolloff = 0.99f, lpw = 6.0f;
    constexpr float PI = 3.14159265358979323846f;
    const int width = (int)std::ceil(lpw / rolloff);
    const int k = 2 * width * bwe_ratio + 1;
    resample_filter.resize((size_t)k);
    for (int i = 0; i < k; ++i) {
        const float t = ((float)i / (float)bwe_ratio - (float)width) * rolloff;
        const float tc = t < -lpw ? -lpw : (t > lpw ? lpw : t);
        float window = std::cos(tc * PI / lpw / 2.0f);
        window *= window;
        const float pt = PI * t;
        const float sinc_t = (t == 0.0f) ? 1.0f : std::sin(pt) / pt;
        resample_filter[(size_t)i] = f2bf_host(sinc_t * window * rolloff / (float)bwe_ratio);
    }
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
    const int NS = c.num_upsamples;          // 6 base / 5 bwe
    const int IC = c.init_ch;                // 1536 base / 512 bwe
    const int FC = IC >> NS;                 // 24 base / 16 bwe
    if (2 * n_mel != (size_t)c.in_ch) { std::fprintf(stderr, "vocoder: expected %d mel bins (in_ch %d), got n_mel %zu\n", c.in_ch / 2, c.in_ch, n_mel); return ErrorCode::ERR_INVALID_SHAPE; }
    uint16_t* curA = sc.buf[0]; uint16_t* curB = sc.buf[1];
    uint16_t* acc = sc.buf[2]; uint16_t* P = sc.buf[3]; uint16_t* Q = sc.buf[4];
    uint16_t* xs = sc.buf[8];
    const int dil[3] = {1, 3, 5};

    // 1) mel_in [2, n_mel, Tm] -> cur [128, Tm] (channel cat == flat copy)
    if (cudaMemcpyAsync(curA, mel_in, c.in_ch * Tm * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    uint16_t* cur = curA; uint16_t* other = curB;
    size_t T = Tm;

    // 2) conv_pre 128->IC k7 pad3
    if (conv1d_h2d(w.conv_pre, cur, other, IC, c.in_ch, (int)T, 7, 1, 3, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    std::swap(cur, other);
    vcdump("v0_convin", cur, IC * T);

    // 3) up stages
    for (int i = 0; i < NS; ++i) {
        int ch = IC >> (i + 1), Ci = IC >> i;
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
    vcdump("v2_laststage", cur, FC * T);

    // 4) act_post Activation1d(SnakeBeta) FC->FC
    if (activation1d(cur, other, FC, (int)T, w.act_post, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    std::swap(cur, other);

    // 5) conv_post FC->2 k7 pad3 (no bias)
    if (conv1d_h2d(w.conv_post, cur, other, 2, FC, (int)T, 7, 1, 3, sc) != ErrorCode::OK) return ErrorCode::ERR_CUDA_OOM;
    std::swap(cur, other);

    // 6) final: base clamps(-1,1); bwe_generator does NOT (BWE clamps after adding skip)
    if (c.apply_final_act) {
        clamp_bf16_gpu(cur, wav_out, 2 * T, -1.0f, 1.0f);
    } else {
        if (cudaMemcpyAsync(wav_out, cur, 2 * T * 2, cudaMemcpyDeviceToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    }
    vcdump("v3_wav", wav_out, 2 * T);
    return ErrorCode::OK;
}

// ---------------- BWE stages --------------------------------------------------

// Causal log-mel: wav16 [C,T] -> mel_out [C, n_mel, F], F = (T-hop)/hop + 1.
//   spec = stft_conv (zero LEFT pad nfft-hop, stride hop) [C, 2*nfreqs, F]
//   mag  = sqrt(re^2+im^2) (per-op bf16 rounding) [C, nfreqs, F]
//   mel  = log(clamp(mel_basis @ mag, 1e-5)) [C, n_mel, F]
// Scratch roles: wtile=basis H2D, buf[13]=mel_basis H2D, buf[14]=spec, buf[15]=mag.
ErrorCode bwe_mel_forward(const VocoderW& w, VocoderScratch& sc,
                          const uint16_t* wav16, int C, int T, uint16_t* mel_out) {
    const int hop = w.stft_hop, nfft = w.stft_nfft, nf = w.stft_nfreqs, nm = w.stft_nmel;
    const int left_pad = nfft - hop;
    const int n_out = 2 * nf;                       // 514
    const int F = (T - hop) / hop + 1;
    if (F <= 0) return ErrorCode::ERR_INVALID_SHAPE;
    if ((size_t)C * n_out * F > sc.buf_numel[14]) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if ((size_t)C * nf * F > sc.buf_numel[15]) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if (w.stft_fwd_basis.numel > sc.wtile_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
    uint16_t* spec = sc.buf[14];
    uint16_t* mag = sc.buf[15];
    uint16_t* mb = sc.buf[13];
    if (cudaMemcpy(sc.wtile, w.stft_fwd_basis.data, w.stft_fwd_basis.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    stft_conv_gpu(wav16, sc.wtile, spec, C, T, F, hop, nfft, left_pad, n_out);
    magnitude_gpu(spec, mag, C, nf, F);
    if (cudaMemcpy(mb, w.mel_basis.data, w.mel_basis.numel * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    mel_proj_log_gpu(mag, mb, mel_out, C, nm, nf, F);
    return ErrorCode::OK;
}

// Hann UpSample1d resampler: wav16 [C,T] -> skip_out [C, T*bwe_ratio].
//   replicate pad(width) -> convT_dw(k=2*width*ratio+1, stride=ratio, scale=ratio)
//   -> crop[pad_left=2*width*ratio, len=T*ratio]  (drops pad_right=k-ratio tail).
// Scratch roles: btile=filter H2D, buf[11]=padded, buf[10]=convT out.
ErrorCode bwe_resampler_forward(const VocoderW& w, VocoderScratch& sc,
                                const uint16_t* wav16, int C, int T, uint16_t* skip_out) {
    const int ratio = w.bwe_ratio;
    const int k = (int)w.resample_filter.size();
    if (k <= 0) return ErrorCode::ERR_INVALID_SHAPE;
    const int width = (k - 1) / (2 * ratio);
    const int pad = width;
    const int pad_left = 2 * width * ratio;
    const int Tp = T + 2 * pad;
    const int Tout = (Tp - 1) * ratio + k;          // 3T + 82 for ratio 3
    const int So = T * ratio;
    if (k > sc.btile_numel) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if ((size_t)C * Tp > sc.buf_numel[11]) return ErrorCode::ERR_ARENA_EXHAUSTED;
    if ((size_t)C * Tout > sc.buf_numel[10]) return ErrorCode::ERR_ARENA_EXHAUSTED;
    uint16_t* padbuf = sc.buf[11];
    uint16_t* ct = sc.buf[10];
    if (cudaMemcpy(sc.btile, w.resample_filter.data(), (size_t)k * 2, cudaMemcpyHostToDevice) != cudaSuccess) return ErrorCode::ERR_CUDA_OOM;
    replicate_pad1d_gpu(wav16, padbuf, C, T, pad, pad);
    convT_dw_gpu(padbuf, sc.btile, ct, C, Tp, k, ratio, (float)ratio);
    crop1d_cf_gpu(ct, skip_out, C, Tout, So, pad_left);
    return ErrorCode::OK;
}

} // namespace ltx_strata