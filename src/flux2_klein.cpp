// flux2_klein.cpp — S5: native FLUX.2 Klein image generation (zero-Python backend).
// Chains the gate-proven stage ports IN-PROCESS:
//   tokenize -> Qwen3-4B TE -> (seeded noise) -> euler DiT loop -> VAE decode -> BMP.
// Emits a klein_gen.py-compatible JSON line so the server's Klein-premake plumbing
// (parse "image", pin <path>|1.0|first) works unchanged for the native backend.
//
// CLI: --flux2-klein <te.st> <dit.st> <vae.st> <tokdir> <prompt_file> <seed> <steps> <W> <H> <out.bmp> [noise.bin]
//   prompt_file : UTF-8 prompt (file avoids argv escaping).
//   noise.bin   : optional raw fp32 [128*H/16*W/16] latent noise (oracle-exact repro);
//                 omitted -> seeded standard-normal noise (any valid Klein image).
#include "flux2.hpp"
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <random>

namespace ltx_strata {
namespace {

// ---- minimal 24-bit BMP writer (bottom-up BGR; ffmpeg + browsers read it) ----
void put_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back((uint8_t)(v & 0xFF)); b.push_back((uint8_t)((v >> 8) & 0xFF));
}
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back((uint8_t)(v & 0xFF)); b.push_back((uint8_t)((v >> 8) & 0xFF));
    b.push_back((uint8_t)((v >> 16) & 0xFF)); b.push_back((uint8_t)((v >> 24) & 0xFF));
}
bool write_bmp24(const std::string& path, const uint8_t* rgb, int W, int H) {
    const int row_bytes = W * 3;
    const int row_pad = (4 - (row_bytes % 4)) % 4;
    const int img_size = (row_bytes + row_pad) * H;
    const int data_offset = 54;
    std::vector<uint8_t> b;
    b.reserve((size_t)(data_offset + img_size) + 4);
    b.push_back('B'); b.push_back('M');
    put_u32(b, (uint32_t)(data_offset + img_size));
    put_u32(b, 0);                       // reserved
    put_u32(b, (uint32_t)data_offset);   // pixel offset
    put_u32(b, 40);                      // DIB header size
    put_u32(b, (uint32_t)W);
    put_u32(b, (uint32_t)H);             // positive = bottom-up
    put_u16(b, 1);                       // planes
    put_u16(b, 24);                      // bit count
    put_u32(b, 0);                       // compression = BI_RGB
    put_u32(b, (uint32_t)img_size);
    put_u32(b, 0); put_u32(b, 0);        // ppm
    put_u32(b, 0); put_u32(b, 0);        // colors used / important
    std::vector<uint8_t> row((size_t)(row_bytes + row_pad), 0);
    for (int y = H - 1; y >= 0; --y) {   // bottom-up
        for (int x = 0; x < W; ++x) {
            const uint8_t* p = rgb + ((size_t)y * W + (size_t)x) * 3;
            row[(size_t)x * 3 + 0] = p[2];   // B
            row[(size_t)x * 3 + 1] = p[1];   // G
            row[(size_t)x * 3 + 2] = p[0];   // R
        }
        b.insert(b.end(), row.begin(), row.end());
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*)b.data(), (std::streamsize)b.size());
    return (bool)f;
}

// call a stage cmd in-process with a synthesized argv (argv[0]=tag, argv[1]=mode, argv[2:]=payload)
int call_cmd(int (*fn)(int, char**), const std::vector<std::string>& args) {
    std::vector<char*> av;
    av.reserve(args.size());
    for (const auto& s : args) av.push_back(const_cast<char*>(s.c_str()));
    return fn((int)av.size(), av.data());
}

bool read_file_all(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss; ss << f.rdbuf(); out = ss.str();
    return true;
}
template <typename T>
bool read_bin(const std::string& path, std::vector<T>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    size_t n = (size_t)f.tellg();
    f.seekg(0);
    out.resize(n / sizeof(T));
    if (n) f.read((char*)out.data(), (std::streamsize)n);
    return (bool)f;
}
template <typename T>
bool write_bin(const std::string& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (!v.empty()) f.write((const char*)v.data(), (std::streamsize)(v.size() * sizeof(T)));
    return (bool)f;
}

} // namespace

int flux2_klein_cmd(int argc, char** argv) {
    if (argc < 12) {
        std::printf("usage: --flux2-klein <te.st> <dit.st> <vae.st> <tokdir> <prompt_file> <seed> <steps> <W> <H> <out.bmp> [noise.bin] [--no-cpu-fallback]\n");
        return 2;
    }
    std::string te_st = argv[2], dit_st = argv[3], vae_st = argv[4], tokdir = argv[5];
    std::string prompt_file = argv[6];
    long long seed = std::atoll(argv[7]);
    int steps = std::atoi(argv[8]);
    int W = std::atoi(argv[9]), H = std::atoi(argv[10]);
    std::string out_path = argv[11];
    // The VAE decode paths infer the latent shape as sqrt(numel) — square only.
    // For non-square requests, generate the next square that covers W x H and
    // center-crop to the target. W == H is byte-identical to before (all
    // goldens/gates keep their exact outputs); only non-square changes.
    const int side = ((std::max(W, H) + 15) / 16) * 16;
    const int oy = (side - H) / 2, ox = (side - W) / 2;
    std::string noise_path;
    for (int i = 12; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--no-cpu-fallback") g_flux2_no_cpu_fallback.store(true);
        else if (noise_path.empty()) noise_path = a;
        else { std::printf("flux2-klein: unrecognized trailing argument '%s'\n", a.c_str()); return 2; }
    }

    auto fail = [&](const char* m) { std::printf("flux2-klein: %s\n", m); return 1; };

    std::string prompt;
    if (!read_file_all(prompt_file, prompt)) return fail("cannot read prompt file");

    // temp files next to the output (prefix .kw_), removed at the end
    std::string base = out_path;
    size_t dot = base.find_last_of('.');
    size_t sep = base.find_last_of("\\/");
    if (sep != std::string::npos && dot != std::string::npos && dot < sep) dot = std::string::npos;
    std::string stem = (dot == std::string::npos) ? base : base.substr(0, dot);
    std::string tok_path = stem + ".kw_tokens.bin";
    std::string emb_path = stem + ".kw_emb.bin";
    std::string lat_path = stem + ".kw_latent.bin";
    std::string vp_path  = stem + ".kw_vpred.bin";
    std::string img_path = stem + ".kw_image.bin";
    std::vector<std::string> temps = { tok_path, emb_path, lat_path, vp_path, img_path };
    auto cleanup = [&]() { for (auto& t : temps) std::remove(t.c_str()); };

    // 1. tokenize (Klein chat template + BPE, pad to >=512)
    KleinTokenizer tk;
    std::string err;
    if (!tk.load(tokdir, &err)) { std::printf("flux2-klein: tokenizer: %s\n", err.c_str()); cleanup(); return 1; }
    std::vector<int32_t> tokens = tk.encode(prompt);
    std::vector<int64_t> tok64(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) tok64[i] = (int64_t)tokens[i];
    if (!write_bin(tok_path, tok64)) { cleanup(); return fail("write tokens"); }
    std::printf("flux2-klein: %zu tokens\n", tokens.size());

    // 2. TE forward -> embeddings [1,T,7680]
    if (call_cmd(flux2_te_cmd, { "ltx-strata", "--flux2-te", te_st, tok_path, emb_path }) != 0) {
        cleanup(); return fail("TE forward failed");
    }

    // 3. scheduler sigmas [steps+1] (square generation grid)
    std::vector<double> sig = flux2_schedule(steps, side, side);
    if ((int)sig.size() != steps + 1) { cleanup(); return fail("scheduler produced bad sigma count"); }

    // 4. latent geometry + noise (square: lh == lw)
    const int lh = side / 16, lw = side / 16;
    if (lh <= 0 || lw <= 0) { cleanup(); return fail("image too small for the 16x VAE downscale"); }
    const size_t lat_n = (size_t)128 * (size_t)lh * (size_t)lw;
    std::vector<float> x(lat_n);
    if (!noise_path.empty()) {
        std::vector<float> nz;
        if (!read_bin(noise_path, nz)) { cleanup(); return fail("cannot read noise.bin"); }
        if (nz.size() != lat_n) { cleanup(); return fail("noise.bin size mismatch"); }
        x = nz;
    } else {
        std::mt19937 rng((uint32_t)seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < lat_n; ++i) x[i] = nd(rng);
    }
    if (!write_bin(lat_path, x)) { cleanup(); return fail("write latent"); }

    // 5. euler DiT loop: x += (sigma[i+1]-sigma[i]) * v2l(vpred)
    char lwstr[32]; std::snprintf(lwstr, sizeof lwstr, "%d", lw);
    for (int i = 0; i < steps; ++i) {
        char tstr[40]; std::snprintf(tstr, sizeof tstr, "%.17g", sig[i]);
        std::vector<std::string> dargs = { "ltx-strata", "--flux2-dit", dit_st, lat_path, emb_path, tstr, vp_path, lwstr };
        if (call_cmd(flux2_dit_cmd, dargs) != 0) { cleanup(); return fail("DiT step failed"); }
        std::vector<float> vp;
        if (!read_bin(vp_path, vp)) { cleanup(); return fail("read vpred"); }
        if (vp.size() != (size_t)lh * (size_t)lw * 128) { cleanup(); return fail("vpred size mismatch"); }
        const double delta = sig[i + 1] - sig[i];
        for (int r = 0; r < lh; ++r) {
            for (int c = 0; c < lw; ++c) {
                const size_t n = (size_t)r * (size_t)lw + (size_t)c;   // token index (row-major)
                for (int ch = 0; ch < 128; ++ch) {
                    const size_t k = (size_t)ch * (size_t)lh * (size_t)lw + n;   // latent [128,lh,lw] channel-first
                    x[k] += (float)delta * vp[n * 128 + ch];                     // v2l: latent[ch,n]=vpred[n,ch]
                }
            }
        }
        if (!write_bin(lat_path, x)) { cleanup(); return fail("write latent"); }
        std::printf("flux2-klein: step %d/%d done (sigma %.4f -> %.4f)\n", i + 1, steps, sig[i], sig[i + 1]);
    }

    // 6. VAE decode -> raw [3,H,W] NCHW
    if (call_cmd(flux2_vae_cmd, { "ltx-strata", "--flux2-vae", vae_st, lat_path, img_path }) != 0) {
        cleanup(); return fail("VAE decode failed");
    }
    std::vector<float> raw;
    if (!read_bin(img_path, raw)) { cleanup(); return fail("read decoded image"); }
    if (raw.size() != (size_t)3 * (size_t)side * (size_t)side) { cleanup(); return fail("decoded image size mismatch"); }

    // 7. raw NCHW [3,side,side] -> center-crop W x H -> clamp(-1,1) -> (v+1)/2
    //    -> [0,1] NHWC RGB8 -> BMP
    std::vector<uint8_t> rgb((size_t)H * (size_t)W * 3);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            for (int ch = 0; ch < 3; ++ch) {
                float v = raw[(size_t)ch * (size_t)side * (size_t)side +
                              (size_t)(r + oy) * (size_t)side + (size_t)(c + ox)];
                v = std::min(1.0f, std::max(-1.0f, v));
                v = (v + 1.0f) * 0.5f;
                rgb[((size_t)r * (size_t)W + (size_t)c) * 3 + (size_t)ch] = (uint8_t)(v * 255.0f + 0.5f);
            }
        }
    }
    if (!write_bmp24(out_path, rgb.data(), W, H)) { cleanup(); return fail("write BMP"); }

    cleanup();
    std::printf("{\"image\": \"%s\", \"seed\": %lld, \"steps\": %d, \"size\": [%d, %d], \"backend\": \"native\"}\n",
                out_path.c_str(), seed, steps, W, H);
    return 0;
}

} // namespace ltx_strata