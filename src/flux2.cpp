// flux2.cpp — FLUX.2 Klein scheduler + Qwen2 BPE tokenizer (CPU side).
// Contract decoded from ComfyUI source; goldens in scratch/klein_goldens/ (oracle 2026-12-31).
// See docs/FLUX2_KLEIN_PLAN.md for the full pipeline contract.
#include "flux2.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <algorithm>

namespace ltx_strata {

// ============================= scheduler =============================

double flux2_empirical_mu(int image_seq_len, int num_steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927,     b2 = 0.45666666;
    if (image_seq_len > 4300) return a2 * image_seq_len + b2;
    double m_200 = a2 * image_seq_len + b2;
    double m_10  = a1 * image_seq_len + b1;
    double a = (m_200 - m_10) / 190.0;
    double b = m_200 - 200.0 * a;
    return a * num_steps + b;
}

std::vector<double> flux2_schedule(int num_steps, int width, int height) {
    long long seq_ll = (long long)width * (long long)height;
    int seq_len = (int)llround((double)seq_ll / (16.0 * 16.0));
    double mu = flux2_empirical_mu(seq_len, num_steps);
    // torch computes this schedule in FLOAT32 (torch.linspace default dtype; the
    // python-double mu is cast down by the tensor ops) — match exactly:
    float emu = (float)std::exp(mu);
    std::vector<double> out;
    out.reserve(num_steps + 1);
    for (int i = 0; i <= num_steps; ++i) {
        // torch.linspace(1, 0, num_steps + 1) in float32
        float t = 1.0f - (float)i / (float)num_steps;
        if (t <= 0.0f) { out.push_back(0.0); continue; }   // 1/t - 1 -> inf -> sigma 0
        // generalized_time_snr_shift(t, mu, 1.0) = e^mu / (e^mu + (1/t - 1)^1), all f32
        float inv = 1.0f / t - 1.0f;
        out.push_back((double)(emu / (emu + inv)));
    }
    return out;
}

// ============================= tokenizer =============================

namespace {

// ---- minimal JSON string/value parsing for vocab.json (flat {str: int}) ----
struct JsonReader {
    const std::string& s;
    size_t p = 0;
    explicit JsonReader(const std::string& str) : s(str) {}
    void ws() { while (p < s.size() && (s[p]==' '||s[p]=='\t'||s[p]=='\n'||s[p]=='\r')) ++p; }
    bool eat(char c) { ws(); if (p < s.size() && s[p]==c) { ++p; return true; } return false; }
    // Parse a JSON string; handles \" \\ \/ \b \f \n \r \t \uXXXX (BMP -> UTF-8).
    bool string(std::string* out) {
        ws();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out->clear();
        while (p < s.size()) {
            char c = s[p];
            if (c == '"') { ++p; return true; }
            if (c == '\\') {
                ++p;
                if (p >= s.size()) return false;
                char e = s[p++];
                switch (e) {
                    case '"':  out->push_back('"');  break;
                    case '\\': out->push_back('\\'); break;
                    case '/':  out->push_back('/');  break;
                    case 'b':  out->push_back('\b'); break;
                    case 'f':  out->push_back('\f'); break;
                    case 'n':  out->push_back('\n'); break;
                    case 'r':  out->push_back('\r'); break;
                    case 't':  out->push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > s.size()) return false;
                        unsigned cp = (unsigned)strtoul(s.substr(p, 4).c_str(), nullptr, 16);
                        p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p]=='\\' && s[p+1]=='u') {
                            unsigned lo = (unsigned)strtoul(s.substr(p+2, 4).c_str(), nullptr, 16);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
                        }
                        // UTF-8 encode
                        if (cp < 0x80) out->push_back((char)cp);
                        else if (cp < 0x800) { out->push_back((char)(0xC0 | (cp >> 6))); out->push_back((char)(0x80 | (cp & 0x3F))); }
                        else if (cp < 0x10000) { out->push_back((char)(0xE0 | (cp >> 12))); out->push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out->push_back((char)(0x80 | (cp & 0x3F))); }
                        else { out->push_back((char)(0xF0 | (cp >> 18))); out->push_back((char)(0x80 | ((cp >> 12) & 0x3F))); out->push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out->push_back((char)(0x80 | (cp & 0x3F))); }
                        break;
                    }
                    default: return false;
                }
            } else {
                out->push_back(c);
                ++p;
            }
        }
        return false;
    }
    bool integer(long long* out) {
        ws();
        char* end = nullptr;
        long long v = strtoll(s.c_str() + p, &end, 10);
        if (end == s.c_str() + p) return false;
        p += (size_t)(end - (s.c_str() + p));
        *out = v;
        return true;
    }
};

// ---- GPT-2 bytes_to_unicode table ----
const std::string& byte_to_unichar_table() {
    static std::string tbl;   // 256 entries, each = UTF-8 of the mapped codepoint
    static bool init = false;
    if (init) return tbl;
    init = true;
    std::vector<int> bs, cs;
    for (int b = 33; b <= 126; ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 161; b <= 172; ++b) { bs.push_back(b); cs.push_back(b); }
    for (int b = 174; b <= 255; ++b) { bs.push_back(b); cs.push_back(b); }
    int n = 0;
    std::vector<bool> seen(256, false);
    for (int b : bs) seen[b] = true;
    for (int b = 0; b < 256; ++b) if (!seen[b]) { bs.push_back(b); cs.push_back(256 + n); ++n; }
    tbl.assign(256 * 4, '\0');
    for (size_t k = 0; k < bs.size(); ++k) {
        int i = bs[k];          // byte value (scatter by value, NOT insertion index)
        int cp = cs[k];         // its mapped codepoint
        std::string u;
        if (cp < 0x80) u.push_back((char)cp);
        else if (cp < 0x800) { u.push_back((char)(0xC0 | (cp >> 6))); u.push_back((char)(0x80 | (cp & 0x3F))); }
        else { u.push_back((char)(0xE0 | (cp >> 12))); u.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); u.push_back((char)(0x80 | (cp & 0x3F))); }
        memcpy(&tbl[i * 4], u.data(), u.size());
    }
    return tbl;
}

std::string byte_to_unichar(int b) {
    const std::string& tbl = byte_to_unichar_table();
    return std::string(&tbl[b * 4], strnlen(&tbl[b * 4], 4));
}

// ---- unicode class ranges (ASCII/Latin exact; major blocks best-effort) ----
struct Range { uint32_t lo, hi; };
bool in_ranges(const std::vector<Range>& rs, uint32_t cp) {
    // binary search
    int lo = 0, hi = (int)rs.size() - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < rs[mid].lo) hi = mid - 1;
        else if (cp > rs[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

const std::vector<Range>& letter_ranges() {
    static std::vector<Range> r = {
        {0x41,0x5A},{0x61,0x7A},                                    // ASCII
        {0xAA,0xAA},{0xB5,0xB5},{0xBA,0xBA},                        // ª µ º
        {0xC0,0xD6},{0xD8,0xF6},{0xF8,0xFF},                        // Latin-1 (no × ÷)
        {0x100,0x2AF},                                              // Latin Ext-A/B + IPA + modifiers
        {0x370,0x3FF},{0x1F00,0x1FFF},                              // Greek
        {0x400,0x52F},                                              // Cyrillic + supplement
        {0x531,0x58F},{0x5D0,0x5EA},{0x5F0,0x5F4},                  // Armenian / Hebrew
        {0x620,0x64A},{0x66E,0x66F},{0x671,0x6D3},{0x6D5,0x6D5},    // Arabic (digits excluded)
        {0x6E5,0x6E6},{0x6EE,0x6EF},{0x6FA,0x6FC},{0x6FF,0x6FF},
        {0x710,0x710},{0x712,0x72F},{0x750,0x77F},                  // Syriac/Arabic ext
        {0x780,0x7B1},                                              // Arabic ext-B
        {0x840,0x85B},{0x8A0,0x8B4},{0x8B6,0x8C7},                  // Arabic ext-A
        {0x904,0x939},{0x93E,0x940},{0x945,0x961},{0x966,0x96F},    // Devanagari letters (966-96F are digits — removed below)
        {0x904,0x939},{0x93E,0x940},{0x945,0x961},                  // (dedup guard below)
        {0x985,0x985},{0x98C,0x98C},                                // placeholder (Bengali etc. covered by broad ranges below)
        {0x9E6,0x9EF},                                              // Bengali digits placeholder — removed (digits)
        {0xA05,0xA0A},{0xA10,0xA10},                                // placeholder
        {0x3041,0x3096},{0x30A1,0x30FA},{0x3105,0x312F},            // Hiragana / Katakana / Bopomofo
        {0x3400,0x4DBF},{0x4E00,0x9FFF},{0xF900,0xFAFF},            // CJK + compat
        {0xAC00,0xD7A3},{0x1100,0x11FF},{0xA330,0xABBF},            // Hangul
        {0x1E00,0x1EFF},                                            // Latin Ext Additional (Vietnamese)
        {0x2C60,0x2C7F},{0xA720,0xA7FF},                            // Latin Ext-C / modifier tones
        {0xFB00,0xFB06},{0xFF21,0xFF3A},{0xFF41,0xFF5A},{0xFF66,0xFF9D}, // presentation / halfwidth
        {0x10400,0x1044F},                                          // Deseret (sample of BMP+ planes skipped)
    };
    // Remove digit ranges mistakenly included (they are \p{N}, checked separately).
    static bool fixed = false;
    if (!fixed) {
        fixed = true;
        std::vector<Range> out;
        for (auto& rg : r) {
            if (rg.lo == 0x966 && rg.hi == 0x96F) continue;   // Devanagari digits
            if (rg.lo == 0x9E6 && rg.hi == 0x9EF) continue;   // Bengali digits
            out.push_back(rg);
        }
        std::sort(out.begin(), out.end(), [](const Range&a, const Range&b){ return a.lo < b.lo; });
        r = out;
    }
    return r;
}

const std::vector<Range>& digit_ranges() {
    static std::vector<Range> r = {
        {0x30,0x39},                                              // ASCII
        {0xB2,0xB3},{0xB9,0xB9},                                  // superscripts (No)
        {0x660,0x669},{0x6F0,0x6F9},                              // Arabic-Indic / Extended
        {0x966,0x96F},{0x9E6,0x9EF},{0xA66,0xA6F},{0xAE6,0xAEF},  // Indic digits
        {0xB66,0xB6F},{0xBE6,0xBEF},{0xC66,0xC6F},{0xCE6,0xCEF},
        {0xD66,0xD6F},{0xE50,0xE59},                              // Thai
        {0xED0,0xED9},{0xF20,0xF29},                              // Himalayan
        {0x2070,0x2070},{0x2074,0x2079},{0x2080,0x2089},          // super/subscripts
        {0x2160,0x2183},                                          // Roman numerals (Nl)
        {0x2460,0x24FF},{0x2776,0x2793},                          // circled / dingbat digits
        {0x3007,0x3007},{0x3021,0x3029},{0x3038,0x303A},          // CJK numerals
        {0xFF10,0xFF19},                                          // fullwidth
    };
    static bool sorted = false;
    if (!sorted) { sorted = true; std::sort(r.begin(), r.end(), [](const Range&a, const Range&b){ return a.lo < b.lo; }); }
    return r;
}

const std::vector<Range>& space_ranges() {
    static std::vector<Range> r = {
        {0x9,0xD},{0x1C,0x1F},{0x20,0x20},{0x85,0x85},{0xA0,0xA0},
        {0x1680,0x1680},{0x2000,0x200A},{0x2028,0x2029},{0x202F,0x202F},
        {0x205F,0x205F},{0x3000,0x3000},
    };
    static bool sorted = false;
    if (!sorted) { sorted = true; }
    return r;
}

bool is_letter_cp(uint32_t cp) { return in_ranges(letter_ranges(), cp); }
bool is_digit_cp(uint32_t cp)  { return in_ranges(digit_ranges(), cp); }
bool is_space_cp(uint32_t cp)  { return in_ranges(space_ranges(), cp); }
bool is_nl_cp(uint32_t cp)     { return cp == '\r' || cp == '\n'; }

// ---- UTF-8 decode ----
std::vector<uint32_t> utf8_decode(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp; int extra;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
        else { cp = c; extra = 0; }   // defensive: invalid byte -> own codepoint
        if (i + extra >= s.size()) extra = (int)s.size() - 1 - i;
        for (int k = 1; k <= extra; ++k) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        out.push_back(cp);
        i += extra + 1;
    }
    return out;
}

// ---- pre-tokenizer: GPT-2-style ordered alternation (nodes/transformers regex) ----
// (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} |
//  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Returns [start, end) codepoint spans, or {} if no alternative matches.
struct Span { size_t lo, hi; };

std::vector<Span> pretokenize(const std::vector<uint32_t>& cps) {
    std::vector<Span> spans;
    size_t n = cps.size(), i = 0;
    auto push = [&](size_t lo, size_t hi) { if (hi > lo) spans.push_back({lo, hi}); };
    while (i < n) {
        Span sp{0, 0};
        bool matched = false;
        // alt 1: contractions (ordered list, case-insensitive letters)
        if (cps[i] == '\'' && i + 1 < n) {
            static const char* contr[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            for (const char* c : contr) {
                size_t len = strlen(c);
                if (i + 1 + len <= n) {
                    bool ok = true;
                    for (size_t k = 0; k < len; ++k) {
                        uint32_t a = cps[i + 1 + k], b = (uint32_t)(unsigned char)c[k];
                        if (a != b && a != (b >= 'A' && b <= 'Z' ? b + 32 : b)) { ok = false; break; }
                    }
                    if (ok) { sp = {i, i + 1 + len}; matched = true; break; }
                }
            }
        }
        // alt 2: [^\r\n L N]? L+
        if (!matched) {
            size_t start = i;
            if (is_letter_cp(cps[i])) {
                size_t k = i;
                while (k < n && is_letter_cp(cps[k])) ++k;
                sp = {start, k}; matched = true;
            } else if (!is_nl_cp(cps[i]) && !is_letter_cp(cps[i]) && !is_digit_cp(cps[i]) && i + 1 < n && is_letter_cp(cps[i + 1])) {
                size_t k = i + 1;
                while (k < n && is_letter_cp(cps[k])) ++k;
                sp = {start, k}; matched = true;
            }
        }
        // alt 3: \p{N}
        if (!matched && is_digit_cp(cps[i])) { sp = {i, i + 1}; matched = true; }
        // alt 4: ' ?[^\s L N]+ [\r\n]*
        if (!matched) {
            for (int with_space = 1; with_space >= 0 && !matched; --with_space) {
                size_t p = i;
                if (with_space && cps[i] == ' ') ++p;
                size_t run0 = p;
                while (p < n && !is_space_cp(cps[p]) && !is_letter_cp(cps[p]) && !is_digit_cp(cps[p])) ++p;
                if (p > run0) {
                    size_t q = p;
                    while (q < n && is_nl_cp(cps[q])) ++q;
                    sp = {i, q}; matched = true;
                }
            }
        }
        // alt 5: \s*[\r\n]+
        if (!matched) {
            size_t k = i;
            while (k < n && is_space_cp(cps[k])) ++k;
            for (long long j = (long long)k; j >= (long long)i && !matched; --j) {
                if (is_nl_cp(cps[(size_t)j])) {
                    size_t m = j;
                    while (m < n && is_nl_cp(cps[m])) ++m;
                    sp = {i, m}; matched = true;
                }
            }
        }
        // alt 6: \s+(?!\S)
        if (!matched) {
            size_t k = i;
            while (k < n && is_space_cp(cps[k])) ++k;
            size_t L = k - i;
            if (L > 0) {
                if (k >= n) { sp = {i, k}; matched = true; }              // EOF after run
                else if (L >= 2) { sp = {i, i + L - 1}; matched = true; } // run minus last char
                // else: single space before non-space -> alt 6 fails (regex backtracks to nothing)
            }
        }
        // alt 7: \s+
        if (!matched) {
            size_t k = i;
            while (k < n && is_space_cp(cps[k])) ++k;
            if (k > i) { sp = {i, k}; matched = true; }
        }
        if (!matched) { sp = {i, i + 1}; }   // defensive: never happens with full coverage
        push(sp.lo, sp.hi);
        i = sp.hi;
        if (i == sp.lo) ++i;
    }
    return spans;
}

// lowercase codepoint helper (ASCII only needed for contractions)
uint32_t tolower_cp_safe(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    return cp;
}

// ---- added (special) tokens: tokenizer_config.json added_tokens_decoder 151643-151668 ----
struct AddedTok { const char* text; int32_t id; };
const AddedTok kAddedTokens[] = {
    {"<|endoftext|>", 151643}, {"<|im_start|>", 151644}, {"<|im_end|>", 151645},
    {"<|object_ref_start|>", 151646}, {"<|object_ref_end|>", 151647},
    {"<|box_start|>", 151648}, {"<|box_end|>", 151649},
    {"<|quad_start|>", 151650}, {"<|quad_end|>", 151651},
    {"<|vision_start|>", 151652}, {"<|vision_end|>", 151653}, {"<|vision_pad|>", 151654},
    {"<|image_pad|>", 151655}, {"<|video_pad|>", 151656},
    {"\74tool_call\76", 151657}, {"\74/tool_call\76", 151658},   // octal escapes (\74='<', \76='>'): literal tags get corrupted in source generation
    {"<|fim_prefix|>", 151659}, {"<|fim_middle|>", 151660}, {"<|fim_suffix|>", 151661}, {"<|fim_pad|>", 151662},
    {"<|repo_name|>", 151663}, {"<|file_sep|>", 151664},
    {"\74tool_response\76", 151665}, {"\74/tool_response\76", 151666},
    {"\74think\76", 151667}, {"\74/think\76", 151668},
};
// longest-first match order
const std::vector<AddedTok>& added_sorted() {
    static std::vector<AddedTok> v;
    static bool init = false;
    if (!init) {
        init = true;
        for (auto& t : kAddedTokens) v.push_back(t);
        std::sort(v.begin(), v.end(), [](const AddedTok& a, const AddedTok& b) {
            return strlen(a.text) > strlen(b.text);
        });
    }
    return v;
}

} // namespace

// ============================= KleinTokenizer =============================

struct KleinTokenizer::Impl {
    bool ok = false;
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, int> merge_rank;   // "a b" -> rank
    std::vector<int> max_len;                          // unused placeholder
};

KleinTokenizer::KleinTokenizer() : impl_(std::make_unique<Impl>()) {}
KleinTokenizer::~KleinTokenizer() = default;
bool KleinTokenizer::loaded() const { return impl_ && impl_->ok; }

size_t KleinTokenizer::merge_count() const { return (impl_ && impl_->ok) ? impl_->merge_rank.size() : 0; }
int KleinTokenizer::merge_probe(const std::string& pair) const {
    if (!impl_ || !impl_->ok) return -1;
    auto it = impl_->merge_rank.find(pair);
    return it == impl_->merge_rank.end() ? -1 : it->second;
}

bool KleinTokenizer::load(const std::string& dir, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    // vocab.json
    {
        std::ifstream f(dir + "/vocab.json", std::ios::binary);
        if (!f) return fail("vocab.json not found in " + dir);
        std::stringstream ss; ss << f.rdbuf();
        std::string js = ss.str();
        JsonReader jr(js);
        if (!jr.eat('{')) return fail("vocab.json: expected '{'");
        bool first = true;
        for (;;) {
            jr.ws();
            if (jr.p >= js.size()) return fail("vocab.json: truncated");
            if (js[jr.p] == '}') { ++jr.p; break; }
            if (!first) { if (!jr.eat(',')) return fail("vocab.json: expected ','"); jr.ws(); }
            first = false;
            std::string key;
            if (!jr.string(&key)) return fail("vocab.json: bad key");
            if (!jr.eat(':')) return fail("vocab.json: expected ':'");
            long long v;
            if (!jr.integer(&v)) return fail("vocab.json: bad value for key");
            impl_->vocab.emplace(std::move(key), (int32_t)v);
        }
    }
    // merges.txt
    {
        std::ifstream f(dir + "/merges.txt", std::ios::binary);
        if (!f) return fail("merges.txt not found in " + dir);
        std::string line;
        int rank = 0;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string key = line.substr(0, sp) + " " + line.substr(sp + 1);
            if (!impl_->merge_rank.count(key)) impl_->merge_rank[key] = rank++;
        }
    }
    impl_->ok = !impl_->vocab.empty() && !impl_->merge_rank.empty();
    if (!impl_->ok) return fail("vocab/merges empty");
    return true;
}

std::vector<int32_t> KleinTokenizer::encode(const std::string& prompt, std::vector<int32_t>* mask) {
    std::vector<int32_t> ids;
    if (!impl_ || !impl_->ok) return ids;
    // chat template — EXACT from comfy/text_encoders/flux.py:162 (od-verified):
    // "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n\n\n"
    // (thinking=True removesuffix("\n\n")). Golden tail: "assistant" + \n(198) +
    // (151667) + \n\n(271) + (151668) + \n\n(271)
    const std::string text = std::string("<|im_start|>user\n") + prompt +
        "<|im_end|>\n<|im_start|>assistant\n" "\74think\76" "\n\n" "\74/think\76" "\n\n";

    // --- pass 1: literal added-token matching (longest first), split into segments ---
    struct Seg { bool special; std::string s; int32_t id; };
    std::vector<Seg> segs;
    {
        size_t i = 0;
        const auto& added = added_sorted();
        while (i < text.size()) {
            bool hit = false;
            for (const auto& at : added) {
                size_t len = strlen(at.text);
                if (i + len <= text.size() && memcmp(text.data() + i, at.text, len) == 0) {
                    if (!segs.empty() && !segs.back().special) {} // noop
                    segs.push_back({true, at.text, at.id});
                    i += len;
                    hit = true;
                    break;
                }
            }
            if (!hit) {
                // consume one UTF-8 char into the pending normal segment
                size_t adv = 1;
                unsigned char c = (unsigned char)text[i];
                if ((c & 0xF0) == 0xF0) adv = 4; else if ((c & 0xE0) == 0xE0) adv = 3; else if ((c & 0xC0) == 0xC0) adv = 2;
                if (segs.empty() || segs.back().special) segs.push_back({false, "", 0});
                segs.back().s.append(text, i, adv);
                i += adv;
            }
        }
    }

    // --- pass 2: per normal segment -> regex pretokenize -> byte-level BPE ---
    const bool dbg = getenv("FLUX2_DBG") != nullptr;
    auto bpe_segment = [&](const std::string& seg, std::vector<int32_t>& out) {
        std::vector<uint32_t> cps = utf8_decode(seg);
        std::vector<Span> spans = pretokenize(cps);
        if (dbg) std::printf("DBG seg [%s] npieces=%zu\n", seg.c_str(), spans.size());
        for (const Span& sp : spans) {
            // rebuild the piece's UTF-8 bytes from codepoints
            std::string piece;
            for (size_t k = sp.lo; k < sp.hi; ++k) {
                uint32_t cp = cps[k];
                if (cp < 0x80) piece.push_back((char)cp);
                else if (cp < 0x800) { piece.push_back((char)(0xC0 | (cp >> 6))); piece.push_back((char)(0x80 | (cp & 0x3F))); }
                else if (cp < 0x10000) { piece.push_back((char)(0xE0 | (cp >> 12))); piece.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); piece.push_back((char)(0x80 | (cp & 0x3F))); }
                else { piece.push_back((char)(0xF0 | (cp >> 18))); piece.push_back((char)(0x80 | ((cp >> 12) & 0x3F))); piece.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); piece.push_back((char)(0x80 | (cp & 0x3F))); }
            }
            // byte-level encode: each UTF-8 byte -> mapped unichar string
            std::vector<std::string> toks;
            toks.reserve(piece.size());
            for (unsigned char b : piece) toks.push_back(byte_to_unichar(b));
            if (dbg) {
                std::printf("DBG piece [%s] toks0:", piece.c_str());
                for (auto& t2 : toks) std::printf(" [%s]", t2.c_str());
                std::printf("\n");
            }
            // BPE: repeatedly merge the lowest-rank adjacent pair (all occurrences)
            for (;;) {
                int best = INT32_MAX; size_t best_i = SIZE_MAX;
                std::string best_key;
                for (size_t t = 0; t + 1 < toks.size(); ++t) {
                    std::string key = toks[t] + " " + toks[t + 1];
                    auto it = impl_->merge_rank.find(key);
                    if (it != impl_->merge_rank.end() && it->second < best) { best = it->second; best_i = t; best_key = key; }
                }
                if (best_i == SIZE_MAX) break;
                size_t sp2 = best_key.find(' ');
                std::string a = best_key.substr(0, sp2), b = best_key.substr(sp2 + 1);
                std::vector<std::string> merged;
                merged.reserve(toks.size());
                size_t t = 0;
                while (t < toks.size()) {
                    if (t + 1 < toks.size() && toks[t] == a && toks[t + 1] == b) { merged.push_back(a + b); t += 2; }
                    else { merged.push_back(toks[t]); ++t; }
                }
                toks.swap(merged);
            }
            if (dbg) {
                std::printf("DBG merged %zu:", toks.size());
                for (auto& t2 : toks) {
                    auto it2 = impl_->vocab.find(t2);
                    std::printf(" [%s->%d]", t2.c_str(), it2 != impl_->vocab.end() ? it2->second : -1);
                }
                std::printf("\n");
            }
            for (const std::string& tk : toks) {
                auto it = impl_->vocab.find(tk);
                if (it == impl_->vocab.end()) {
                    std::fprintf(stderr, "flux2 tokenizer: token not in vocab (len %zu) — skipping\n", tk.size());
                    continue;
                }
                out.push_back(it->second);
            }
        }
    };

    std::vector<int32_t> real;
    for (const Seg& sg : segs) {
        if (sg.special) real.push_back(sg.id);
        else bpe_segment(sg.s, real);
    }

    // --- pass 3: right-pad to >= min_length with pad id; mask 1=real, 0=pad ---
    size_t n_real = real.size();
    ids = real;
    while (ids.size() < (size_t)min_length()) ids.push_back(pad_id());
    if (mask) {
        mask->assign(ids.size(), 0);
        for (size_t i = 0; i < n_real; ++i) (*mask)[i] = 1;
    }
    return ids;
}

// ============================= test commands =============================

int flux2_sched_cmd(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: --flux2-sched <steps> <width> <height> [out.bin]\n"); return 2; }
    int steps = atoi(argv[2]), w = atoi(argv[3]), h = argc > 4 ? atoi(argv[4]) : 1024;
    auto sig = flux2_schedule(steps, w, h);
    long long seq_ll = (long long)w * h;
    int seq_len = (int)llround((double)seq_ll / 256.0);
    std::printf("steps=%d %dx%d seq_len=%d mu=%.17g\n", steps, w, h, seq_len, flux2_empirical_mu(seq_len, steps));
    for (size_t i = 0; i < sig.size(); ++i) std::printf("sigma[%zu]=%.17g\n", i, sig[i]);
    if (argc > 5) {
        std::FILE* f = std::fopen(argv[5], "wb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[5]); return 2; }
        std::fwrite(sig.data(), sizeof(double), sig.size(), f);
        std::fclose(f);
        std::printf("wrote %s (%zu float64)\n", argv[5], sig.size());
    }
    return 0;
}

int flux2_tokenize_cmd(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: --flux2-tokenize <prompt> [tokdir] [out.bin]\n"); return 2; }
    std::string prompt = argv[2];
    std::string tokdir = argc > 3 ? argv[3]
        : "J:/ComfyUI-Dekstop/ComfyUI/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
    KleinTokenizer tk;
    std::string err;
    if (!tk.load(tokdir, &err)) { std::fprintf(stderr, "tokenizer load FAIL: %s\n", err.c_str()); return 1; }
    std::vector<int32_t> mask;
    auto ids = tk.encode(prompt, &mask);
    int n_real = 0; for (int m : mask) n_real += m;
    std::printf("n=%zu real=%d first12=", ids.size(), n_real);
    for (int i = 0; i < 12 && i < (int)ids.size(); ++i) std::printf("%d%s", ids[i], i + 1 < 12 ? "," : "");
    std::printf(" last3=%d,%d,%d\n", ids.size() > 2 ? ids[ids.size()-3] : -1, ids.size() > 1 ? ids[ids.size()-2] : -1, ids.empty() ? -1 : ids.back());
    if (argc > 4) {
        std::FILE* f = std::fopen(argv[4], "wb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[4]); return 2; }
        std::vector<int64_t> wide(ids.begin(), ids.end());
        std::fwrite(wide.data(), sizeof(int64_t), wide.size(), f);
        std::fclose(f);
        std::printf("wrote %s (int64 x %zu)\n", argv[4], wide.size());
    }
    return 0;
}

} // namespace ltx_strata