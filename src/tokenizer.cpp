// ltx-strata :: tokenizer.cpp — gemma3 SentencePiece tokenizer implementation.
#include "tokenizer.hpp"
#include <sentencepiece_processor.h>
#include <cstdio>

namespace ltx_strata {

struct Gemma3Tokenizer::Impl {
    sentencepiece::SentencePieceProcessor processor;
    bool loaded = false;
};

Gemma3Tokenizer::Gemma3Tokenizer() : impl_(std::make_unique<Impl>()) {}
Gemma3Tokenizer::~Gemma3Tokenizer() = default;

bool Gemma3Tokenizer::load(const SafetensorsFile& st, std::string* err) {
    const STTensorInfo* t = st.find_tensor("spiece_model");
    if (!t) { if (err) *err = "spiece_model tensor not found"; return false; }
    const uint8_t* data = (const uint8_t*)st.tensor_data(*t);
    if (!data) { if (err) *err = "spiece_model data null"; return false; }
    std::string proto((const char*)data, t->byte_size);
    auto status = impl_->processor.LoadFromSerializedProto(proto);
    if (!status.ok()) { if (err) *err = "LoadFromSerializedProto: " + status.ToString(); return false; }
    impl_->loaded = true;
    return true;
}

bool Gemma3Tokenizer::loaded() const { return impl_ && impl_->loaded; }

std::vector<int32_t> Gemma3Tokenizer::encode_raw(const std::string& text) {
    std::vector<int32_t> ids;
    if (!impl_ || !impl_->loaded) return ids;
    std::vector<int> sp_ids;
    auto status = impl_->processor.Encode(text, &sp_ids);
    if (!status.ok()) { std::fprintf(stderr, "tokenizer encode FAIL: %s\n", status.ToString().c_str()); return ids; }
    for (int id : sp_ids) ids.push_back((int32_t)id);
    return ids;
}

std::vector<int32_t> Gemma3Tokenizer::encode(const std::string& prompt, bool chat_template) {
    std::string text = prompt;
    if (chat_template) {
        text = "<start_of_turn>system\nYou are a helpful assistant.<end_of_turn>\n"
               "<start_of_turn>user\n" + prompt + "<end_of_turn>\n<start_of_turn>model\n";
    }
    std::vector<int32_t> ids = encode_raw(text);
    // ComfyUI SPieceTokenizer(add_bos=True): prepend BOS id 2. The C++ Encode
    // does not add it, so we do. add_eos=False -> no EOS appended.
    if (!ids.empty() || true) ids.insert(ids.begin(), (int32_t)bos_id());
    return ids;
}

int Gemma3Tokenizer::vocab_size() const {
    if (!impl_ || !impl_->loaded) return 0;
    return impl_->processor.GetPieceSize();
}

} // namespace ltx_strata