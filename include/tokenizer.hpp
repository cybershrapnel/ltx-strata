// ltx-strata :: tokenizer.hpp — gemma3 SentencePiece tokenizer (C++ bridge).
// Loads the spiece_model proto embedded in the gemma3 safetensors and encodes
// prompts to token ids. Matches ComfyUI's Gemma3_12BTokenizer (lt.py): the
// SPieceTokenizer is built with add_bos=True, add_eos=False, so a BOS (id 2)
// is prepended and no EOS is appended. Optional LTX chat template.
// Pimpl keeps sentencepiece/abseil headers out of this header.
#pragma once
#include "safetensors.hpp"
#include <string>
#include <vector>
#include <cstdint>
#include <memory>

namespace ltx_strata {

class Gemma3Tokenizer {
public:
    Gemma3Tokenizer();
    ~Gemma3Tokenizer();
    Gemma3Tokenizer(const Gemma3Tokenizer&) = delete;
    Gemma3Tokenizer& operator=(const Gemma3Tokenizer&) = delete;

    // Load the spiece_model proto from an open safetensors file.
    bool load(const SafetensorsFile& st, std::string* err);
    bool loaded() const;

    // Encode a prompt to token ids. BOS (id 2) prepended (add_bos=True).
    // chat_template wraps the prompt in the LTX gemma3 system/user/model turns.
    std::vector<int32_t> encode(const std::string& prompt, bool chat_template = false);

    // Raw sentencepiece encode WITHOUT the BOS prepend (debug/parity only).
    std::vector<int32_t> encode_raw(const std::string& text);

    int bos_id() const { return 2; }
    int vocab_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ltx_strata