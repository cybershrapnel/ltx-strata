// flux2.hpp — FLUX.2 Klein image generation (scheduler + tokenizer), see docs/FLUX2_KLEIN_PLAN.md.
#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <memory>
#include <atomic>

namespace ltx_strata {

// Set by --flux2-klein --no-cpu-fallback: a GPU failure must be a hard error,
// never a silent multi-minute CPU burn (owner rule: if the GPU isn't working
// there is no reason to offload to CPU). Each stage checks this before starting
// its CPU port — covers both the GPU-failed and the no-CUDA cases.
inline std::atomic<bool> g_flux2_no_cpu_fallback{false};

// ---- Scheduler: ComfyUI Flux2Scheduler (comfy_extras/nodes_flux.py:185-234) ----
// sigmas = generalized_time_snr_shift(linspace(1,0,steps+1), mu, 1.0), mu = empirical fit
// over seq_len = round(W*H/256). Golden: scratch/klein_goldens/sigmas.bin (float64).
double flux2_empirical_mu(int image_seq_len, int num_steps);
std::vector<double> flux2_schedule(int num_steps, int width, int height);

// ---- Klein tokenizer: Qwen2 byte-level BPE + chat template + pad-to-min ----
// Mirrors comfy/text_encoders/flux.py KleinTokenizer + transformers tokenization_qwen2:
//   template (thinking=False): "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n\n\n"
//   added tokens (26, ids 151643-151668) literal-matched longest-first;
//   NFC normalizer skipped (inputs are NFC in practice — documented limitation);
//   GPT-2-style regex pre-tokenizer with contraction alternative (ASCII-exact,
//   major unicode blocks best-effort); ByteLevel bytes_to_unicode; BPE merges.
//   Right-pad to >= 512 with pad id 151643; mask 1=real, 0=pad.
class KleinTokenizer {
public:
    KleinTokenizer();
    ~KleinTokenizer();
    // tokenizer_dir must contain vocab.json + merges.txt (comfy qwen25_tokenizer).
    bool load(const std::string& tokenizer_dir, std::string* err);
    bool loaded() const;
    // Encode prompt with the Klein chat template; optionally fill mask (1=real, 0=pad).
    std::vector<int32_t> encode(const std::string& prompt, std::vector<int32_t>* mask = nullptr);
    static int32_t pad_id() { return 151643; }
    static int min_length() { return 512; }
    // debug: merge-rank probes for gate diagnosis
    size_t merge_count() const;
    int merge_probe(const std::string& pair) const;   // rank or -1

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- test commands (dispatched from main.cpp) ----
// --flux2-sched <steps> <width> <height> [out.bin]   writes float64 sigmas
// --flux2-tokenize <prompt> [tokdir] [out.bin]       writes int64 ids (golden dtype)
int flux2_sched_cmd(int argc, char** argv);
int flux2_tokenize_cmd(int argc, char** argv);
// --flux2-te <file.st> <tokens.bin> <out.bin>   Qwen3-4B TE forward -> [1,T,7680] fp32
int flux2_te_cmd(int argc, char** argv);
// --flux2-dit <file.st> <latent.bin> <embeddings.bin> <timestep> <out.bin> [W]
int flux2_dit_cmd(int argc, char** argv);
// --flux2-vae <file.safetensors> <latent.bin> <out.bin>  Klein VAE decode -> raw [3,16H,16W]
int flux2_vae_cmd(int argc, char** argv);
// --flux2-klein <te.st> <dit.st> <vae.st> <tokdir> <prompt_file> <seed> <steps> <W> <H> <out.bmp> [noise.bin]
int flux2_klein_cmd(int argc, char** argv);

} // namespace ltx_strata