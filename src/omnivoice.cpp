// omnivoice.cpp - Core OmniVoice C++ inference implementation using ggml
//
// Model: OmniVoice (Qwen3-0.6B backbone + audio embedding/head layers)
// Inference: Iterative masked decoding with Classifier-Free Guidance

#include "omnivoice.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

static const uint32_t OMNIVOICE_FILE_MAGIC = 0x6f6d6e69; // "omni"

#define OMNIVOICE_MAX_CODEBOOKS 8

// ---------------------------------------------------------------------------
// Internal structures
// ---------------------------------------------------------------------------

struct omnivoice_hparams {
    int32_t n_vocab            = 0;     // text tokenizer vocab size
    int32_t hidden_size        = 0;     // e.g., 1024 for Qwen3-0.6B
    int32_t n_head             = 0;     // e.g., 16
    int32_t n_kv_head          = 0;     // e.g., 8 (GQA)
    int32_t n_layer            = 0;     // e.g., 28
    int32_t intermediate_size  = 0;     // e.g., 3072
    int32_t audio_vocab_size   = 1025;  // 1024 + 1 mask
    int32_t audio_mask_id      = 1024;
    int32_t num_audio_codebook = 8;
    float   rope_theta         = 1000000.0f;
    float   rms_norm_eps       = 1e-6f;
    int32_t ftype              = 1;     // 0=f32, 1=f16

    int32_t head_dim() const { return hidden_size / n_head; }
};

// Qwen3 transformer layer
struct omnivoice_layer {
    // attention norm (RMSNorm)
    struct ggml_tensor * attn_norm = nullptr;   // [hidden_size]

    // self-attention
    struct ggml_tensor * wq     = nullptr;      // [hidden_size, hidden_size]
    struct ggml_tensor * wk     = nullptr;      // [hidden_size, n_kv_head * head_dim]
    struct ggml_tensor * wv     = nullptr;      // [hidden_size, n_kv_head * head_dim]
    struct ggml_tensor * wo     = nullptr;      // [n_head * head_dim, hidden_size]
    struct ggml_tensor * q_norm = nullptr;      // [head_dim] (QK-norm, Qwen3-specific)
    struct ggml_tensor * k_norm = nullptr;      // [head_dim]

    // FFN norm (RMSNorm)
    struct ggml_tensor * ffn_norm = nullptr;    // [hidden_size]

    // MLP
    struct ggml_tensor * w_gate = nullptr;      // [hidden_size, intermediate_size]
    struct ggml_tensor * w_up   = nullptr;      // [hidden_size, intermediate_size]
    struct ggml_tensor * w_down = nullptr;      // [intermediate_size, hidden_size]
};

struct omnivoice_model {
    omnivoice_hparams hparams;

    // text embeddings
    struct ggml_tensor * tok_embd = nullptr;    // [n_vocab, hidden_size]

    // transformer layers
    std::vector<omnivoice_layer> layers;

    // final norm
    struct ggml_tensor * output_norm = nullptr; // [hidden_size]

    // audio-specific
    struct ggml_tensor * audio_embd = nullptr;  // [num_codebook * audio_vocab_size, hidden_size]
    struct ggml_tensor * audio_head = nullptr;  // [num_codebook * audio_vocab_size, hidden_size]

    // ggml contexts
    struct ggml_context * ctx_w = nullptr;      // weights context

    // backend
    ggml_backend_buffer_t buf_w = nullptr;

    // tensor name -> tensor pointer mapping (for loading)
    std::map<std::string, struct ggml_tensor *> tensors;
};

// BPE tokenizer
struct omnivoice_vocab {
    int32_t n_vocab = 0;

    std::vector<std::string> id_to_token;
    std::map<std::string, int32_t> token_to_id;

    // BPE merge rules: (pair -> merged token string, priority)
    std::vector<std::pair<std::string, std::string>> merges;

    // special token IDs
    int32_t token_text_start     = -1;
    int32_t token_text_end       = -1;
    int32_t token_denoise        = -1;
    int32_t token_lang_start     = -1;
    int32_t token_lang_end       = -1;
    int32_t token_instruct_start = -1;
    int32_t token_instruct_end   = -1;
};

// Duration estimator (port of RuleDurationEstimator)
struct omnivoice_duration_estimator {
    // Unicode range -> weight type mapping
    struct range_entry {
        uint32_t end_codepoint;
        float weight;
    };

    std::vector<range_entry> ranges;
    float weight_space       = 0.2f;
    float weight_punctuation = 0.5f;
    float weight_digit       = 3.5f;
    float weight_mark        = 0.0f;
    float weight_default     = 1.0f;

    void init();
    float get_char_weight(uint32_t codepoint) const;
    float calculate_total_weight(const std::string & text) const;
    int estimate_target_tokens(
        const std::string & text,
        const std::string & ref_text,
        int ref_tokens,
        float speed,
        int frame_rate) const;
};

struct omnivoice_context {
    omnivoice_model model;
    omnivoice_vocab vocab;
    omnivoice_duration_estimator duration_est;

    ggml_backend_t backend = nullptr;

    int n_threads = 4;

    // timing
    int64_t t_load_us    = 0;
    int64_t t_compute_us = 0;
};

// ---------------------------------------------------------------------------
// UTF-8 utilities
// ---------------------------------------------------------------------------

static uint32_t utf8_decode(const char * s, int * len) {
    uint8_t c = (uint8_t)s[0];
    if (c < 0x80) { *len = 1; return c; }
    if (c < 0xC0) { *len = 1; return 0xFFFD; }
    if (c < 0xE0) { *len = 2; return ((c & 0x1F) << 6) | (s[1] & 0x3F); }
    if (c < 0xF0) { *len = 3; return ((c & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F); }
    *len = 4;
    return ((c & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);
}

static std::vector<uint32_t> utf8_to_codepoints(const std::string & text) {
    std::vector<uint32_t> result;
    const char * s = text.c_str();
    while (*s) {
        int len;
        result.push_back(utf8_decode(s, &len));
        s += len;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Duration estimator implementation
// ---------------------------------------------------------------------------

void omnivoice_duration_estimator::init() {
    // Based on OmniVoice/omnivoice/utils/duration.py
    // format: (end_codepoint, weight)
    struct { uint32_t end; float weight; } raw_ranges[] = {
        {0x02AF, 1.0f},  // Latin
        {0x03FF, 1.0f},  // Greek
        {0x052F, 1.0f},  // Cyrillic
        {0x058F, 1.0f},  // Armenian
        {0x05FF, 1.5f},  // Hebrew
        {0x077F, 1.5f},  // Arabic
        {0x089F, 1.5f},  // Arabic Extended-B
        {0x08FF, 1.5f},  // Arabic Extended-A
        {0x097F, 1.8f},  // Devanagari
        {0x09FF, 1.8f},  // Bengali
        {0x0A7F, 1.8f},  // Gurmukhi
        {0x0AFF, 1.8f},  // Gujarati
        {0x0B7F, 1.8f},  // Oriya
        {0x0BFF, 1.8f},  // Tamil
        {0x0C7F, 1.8f},  // Telugu
        {0x0CFF, 1.8f},  // Kannada
        {0x0D7F, 1.8f},  // Malayalam
        {0x0DFF, 1.8f},  // Sinhala
        {0x0EFF, 1.5f},  // Thai & Lao
        {0x0FFF, 1.8f},  // Tibetan
        {0x109F, 1.8f},  // Myanmar
        {0x10FF, 1.0f},  // Georgian
        {0x11FF, 2.5f},  // Hangul Jamo
        {0x137F, 3.0f},  // Ethiopic
        {0x139F, 3.0f},  // Ethiopic Supplement
        {0x309F, 2.2f},  // Hiragana (after misc blocks)
        {0x30FF, 2.2f},  // Katakana
        {0x312F, 3.0f},  // Bopomofo
        {0x318F, 2.5f},  // Hangul Compat Jamo
        {0x9FFF, 3.0f},  // CJK Unified Ideographs
        {0xA4CF, 3.0f},  // Yi Syllables
        {0xD7AF, 2.5f},  // Hangul Syllables
        {0xFAFF, 3.0f},  // CJK Compatibility
        {0xFDFF, 1.5f},  // Arabic Presentation Forms-A
        {0xFEFF, 1.5f},  // Arabic Presentation Forms-B
        {0xFFEF, 1.0f},  // Fullwidth Latin
    };

    ranges.clear();
    for (auto & r : raw_ranges) {
        ranges.push_back({r.end, r.weight});
    }
}

float omnivoice_duration_estimator::get_char_weight(uint32_t cp) const {
    // Fast ASCII Latin check
    if ((cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122)) return 1.0f;
    if (cp == 32) return weight_space;

    // Arabic Tatweel
    if (cp == 0x0640) return weight_mark;

    // Check Unicode general category heuristic
    // Digits
    if (cp >= '0' && cp <= '9') return weight_digit;

    // Binary search in ranges
    int lo = 0, hi = (int)ranges.size() - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp <= ranges[mid].end_codepoint) {
            if (mid == 0 || cp > ranges[mid - 1].end_codepoint) {
                return ranges[mid].weight;
            }
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    // Upper planes CJK
    if (cp > 0x20000) return 3.0f;

    return weight_default;
}

float omnivoice_duration_estimator::calculate_total_weight(const std::string & text) const {
    float total = 0.0f;
    auto cps = utf8_to_codepoints(text);
    for (auto cp : cps) {
        total += get_char_weight(cp);
    }
    return total;
}

int omnivoice_duration_estimator::estimate_target_tokens(
    const std::string & text,
    const std::string & ref_text,
    int ref_tokens,
    float speed,
    int frame_rate) const
{
    if (ref_tokens <= 0 || ref_text.empty()) {
        // Fallback heuristic
        float ref_w = calculate_total_weight("Nice to meet you.");
        float target_w = calculate_total_weight(text);
        if (ref_w <= 0) return 25;
        int est = (int)(target_w / ref_w * 25.0f);
        if (speed > 0 && speed != 1.0f) est = (int)(est / speed);
        return std::max(1, est);
    }

    float ref_weight = calculate_total_weight(ref_text);
    if (ref_weight <= 0) return 25;

    float speed_factor = ref_weight / (float)ref_tokens;
    float target_weight = calculate_total_weight(text);
    float estimated = target_weight / speed_factor;

    if (speed > 0 && speed != 1.0f) estimated /= speed;

    // Boost short durations (low_threshold=50, boost_strength=3)
    if (estimated < 50.0f) {
        float alpha = 1.0f / 3.0f;
        estimated = 50.0f * std::pow(estimated / 50.0f, alpha);
    }

    return std::max(1, (int)estimated);
}

// ---------------------------------------------------------------------------
// BPE tokenizer implementation
// ---------------------------------------------------------------------------

// Simple BPE tokenizer for Qwen3 vocabulary
// Handles special tokens as exact matches, then applies BPE merges

static int32_t vocab_find_token(const omnivoice_vocab & vocab, const std::string & token) {
    auto it = vocab.token_to_id.find(token);
    if (it != vocab.token_to_id.end()) return it->second;
    return -1;
}

// Check if text starts with a special token, return length if so
static int check_special_token(const omnivoice_vocab & vocab, const char * text, int32_t * token_id) {
    // List of special token patterns to check
    static const char * special_patterns[] = {
        "<|text_start|>", "<|text_end|>", "<|denoise|>",
        "<|lang_start|>", "<|lang_end|>",
        "<|instruct_start|>", "<|instruct_end|>",
        nullptr
    };

    for (int i = 0; special_patterns[i]; i++) {
        int len = strlen(special_patterns[i]);
        if (strncmp(text, special_patterns[i], len) == 0) {
            int32_t id = vocab_find_token(vocab, special_patterns[i]);
            if (id >= 0) {
                *token_id = id;
                return len;
            }
        }
    }

    // Check non-verbal tags like [laughter], [sigh], etc.
    if (text[0] == '[') {
        const char * end = strchr(text + 1, ']');
        if (end) {
            std::string tag(text, end - text + 1);
            int32_t id = vocab_find_token(vocab, tag);
            if (id >= 0) {
                *token_id = id;
                return (int)tag.size();
            }
        }
    }
    return 0;
}

// Simple byte-level BPE tokenization
static std::vector<int32_t> tokenize_bpe(const omnivoice_vocab & vocab, const std::string & text) {
    std::vector<int32_t> result;

    const char * s = text.c_str();
    while (*s) {
        // Try special tokens first
        int32_t special_id;
        int special_len = check_special_token(vocab, s, &special_id);
        if (special_len > 0) {
            result.push_back(special_id);
            s += special_len;
            continue;
        }

        // Collect a "word" (up to next special token or whitespace boundary)
        std::string word;
        while (*s && *s != '<' && *s != '[') {
            int clen;
            utf8_decode(s, &clen);
            word.append(s, clen);
            s += clen;
            // Break at whitespace boundaries (include the space with the next word)
            if (*s == ' ' || *s == '\n' || *s == '\t') {
                break;
            }
        }

        if (word.empty()) {
            // Single char fallback
            int clen;
            utf8_decode(s, &clen);
            word.append(s, clen);
            s += clen;
        }

        // Try to find the whole word as a single token
        int32_t wid = vocab_find_token(vocab, word);
        if (wid >= 0) {
            result.push_back(wid);
            continue;
        }

        // Byte-level BPE: start with individual bytes/chars as tokens
        std::vector<std::string> symbols;
        for (size_t i = 0; i < word.size(); ) {
            int clen;
            utf8_decode(word.c_str() + i, &clen);
            std::string ch = word.substr(i, clen);
            symbols.push_back(ch);
            i += clen;
        }

        // Apply BPE merges in priority order
        for (size_t m = 0; m < vocab.merges.size() && symbols.size() > 1; m++) {
            const auto & merge = vocab.merges[m];
            bool found = true;
            while (found) {
                found = false;
                for (size_t i = 0; i + 1 < symbols.size(); i++) {
                    if (symbols[i] == merge.first && symbols[i + 1] == merge.second) {
                        symbols[i] = symbols[i] + symbols[i + 1];
                        symbols.erase(symbols.begin() + i + 1);
                        found = true;
                        break;
                    }
                }
            }
        }

        // Look up each resulting symbol
        for (auto & sym : symbols) {
            int32_t id = vocab_find_token(vocab, sym);
            if (id >= 0) {
                result.push_back(id);
            } else {
                // Fallback: encode as individual bytes
                for (uint8_t byte : sym) {
                    // Try byte token (format varies by tokenizer)
                    char buf[16];
                    snprintf(buf, sizeof(buf), "<0x%02X>", byte);
                    int32_t bid = vocab_find_token(vocab, buf);
                    if (bid >= 0) {
                        result.push_back(bid);
                    } else {
                        fprintf(stderr, "omnivoice: unknown byte token for 0x%02X\n", byte);
                    }
                }
            }
        }
    }

    return result;
}

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------

static bool omnivoice_model_load(const char * fname, omnivoice_context & ctx) {
    fprintf(stderr, "%s: loading model from '%s'\n", __func__, fname);

    auto & model  = ctx.model;
    auto & vocab  = ctx.vocab;
    auto & hparams = model.hparams;

    std::ifstream fin(fname, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open '%s'\n", __func__, fname);
        return false;
    }

    // Read magic
    {
        uint32_t magic;
        fin.read((char *)&magic, sizeof(magic));
        if (magic != OMNIVOICE_FILE_MAGIC) {
            fprintf(stderr, "%s: invalid model file (bad magic: 0x%08x)\n", __func__, magic);
            return false;
        }
    }

    // Read hyperparameters
    {
        fin.read((char *)&hparams.n_vocab,            sizeof(hparams.n_vocab));
        fin.read((char *)&hparams.hidden_size,        sizeof(hparams.hidden_size));
        fin.read((char *)&hparams.n_head,             sizeof(hparams.n_head));
        fin.read((char *)&hparams.n_kv_head,          sizeof(hparams.n_kv_head));
        fin.read((char *)&hparams.n_layer,            sizeof(hparams.n_layer));
        fin.read((char *)&hparams.intermediate_size,  sizeof(hparams.intermediate_size));
        fin.read((char *)&hparams.audio_vocab_size,   sizeof(hparams.audio_vocab_size));
        fin.read((char *)&hparams.audio_mask_id,      sizeof(hparams.audio_mask_id));
        fin.read((char *)&hparams.num_audio_codebook, sizeof(hparams.num_audio_codebook));
        fin.read((char *)&hparams.rope_theta,         sizeof(hparams.rope_theta));
        fin.read((char *)&hparams.rms_norm_eps,       sizeof(hparams.rms_norm_eps));
        fin.read((char *)&hparams.ftype,              sizeof(hparams.ftype));

        fprintf(stderr, "%s: n_vocab           = %d\n", __func__, hparams.n_vocab);
        fprintf(stderr, "%s: hidden_size       = %d\n", __func__, hparams.hidden_size);
        fprintf(stderr, "%s: n_head            = %d\n", __func__, hparams.n_head);
        fprintf(stderr, "%s: n_kv_head         = %d\n", __func__, hparams.n_kv_head);
        fprintf(stderr, "%s: n_layer           = %d\n", __func__, hparams.n_layer);
        fprintf(stderr, "%s: intermediate_size = %d\n", __func__, hparams.intermediate_size);
        fprintf(stderr, "%s: audio_vocab_size  = %d\n", __func__, hparams.audio_vocab_size);
        fprintf(stderr, "%s: num_audio_codebook= %d\n", __func__, hparams.num_audio_codebook);
        fprintf(stderr, "%s: rope_theta        = %.1f\n", __func__, hparams.rope_theta);
        fprintf(stderr, "%s: rms_norm_eps      = %e\n",  __func__, hparams.rms_norm_eps);
        fprintf(stderr, "%s: ftype             = %d\n", __func__, hparams.ftype);
    }

    // Read vocabulary
    {
        int32_t n_vocab;
        fin.read((char *)&n_vocab, sizeof(n_vocab));
        vocab.n_vocab = n_vocab;
        vocab.id_to_token.resize(n_vocab);

        for (int i = 0; i < n_vocab; i++) {
            int32_t len;
            fin.read((char *)&len, sizeof(len));
            std::string token(len, '\0');
            fin.read(&token[0], len);
            vocab.id_to_token[i] = token;
            vocab.token_to_id[token] = i;
        }

        // Read BPE merges
        int32_t n_merges;
        fin.read((char *)&n_merges, sizeof(n_merges));
        vocab.merges.resize(n_merges);
        for (int i = 0; i < n_merges; i++) {
            int32_t len1, len2;
            fin.read((char *)&len1, sizeof(len1));
            std::string s1(len1, '\0');
            fin.read(&s1[0], len1);
            fin.read((char *)&len2, sizeof(len2));
            std::string s2(len2, '\0');
            fin.read(&s2[0], len2);
            vocab.merges[i] = {s1, s2};
        }

        // Resolve special token IDs
        vocab.token_text_start     = vocab_find_token(vocab, "<|text_start|>");
        vocab.token_text_end       = vocab_find_token(vocab, "<|text_end|>");
        vocab.token_denoise        = vocab_find_token(vocab, "<|denoise|>");
        vocab.token_lang_start     = vocab_find_token(vocab, "<|lang_start|>");
        vocab.token_lang_end       = vocab_find_token(vocab, "<|lang_end|>");
        vocab.token_instruct_start = vocab_find_token(vocab, "<|instruct_start|>");
        vocab.token_instruct_end   = vocab_find_token(vocab, "<|instruct_end|>");

        fprintf(stderr, "%s: n_vocab = %d, n_merges = %d\n", __func__, n_vocab, n_merges);
    }

    // Determine ggml type for weights
    ggml_type wtype = GGML_TYPE_F32;
    if (hparams.ftype == 1) wtype = GGML_TYPE_F16;

    // Calculate tensor count and create ggml context
    const int n_layer = hparams.n_layer;

    // Count tensors:
    // tok_embd, output_norm, audio_embd, audio_head = 4
    // per layer: attn_norm, wq, wk, wv, wo, q_norm, k_norm, ffn_norm, w_gate, w_up, w_down = 11
    size_t n_tensors = 4 + n_layer * 11;

    struct ggml_init_params params_ctx = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    model.ctx_w = ggml_init(params_ctx);
    if (!model.ctx_w) {
        fprintf(stderr, "%s: ggml_init() failed\n", __func__);
        return false;
    }

    const int h     = hparams.hidden_size;
    const int kv_h  = hparams.n_kv_head * hparams.head_dim();
    const int inter  = hparams.intermediate_size;
    const int a_total = hparams.num_audio_codebook * hparams.audio_vocab_size;

    // Create tensors
    model.tok_embd    = ggml_new_tensor_2d(model.ctx_w, wtype, h, hparams.n_vocab);
    model.output_norm = ggml_new_tensor_1d(model.ctx_w, GGML_TYPE_F32, h);
    model.audio_embd  = ggml_new_tensor_2d(model.ctx_w, wtype, h, a_total);
    model.audio_head  = ggml_new_tensor_2d(model.ctx_w, wtype, h, a_total);

    ggml_set_name(model.tok_embd,    "llm.embed_tokens.weight");
    ggml_set_name(model.output_norm, "llm.norm.weight");
    ggml_set_name(model.audio_embd,  "audio_embeddings.weight");
    ggml_set_name(model.audio_head,  "audio_heads.weight");

    model.tensors["llm.embed_tokens.weight"]  = model.tok_embd;
    model.tensors["llm.norm.weight"]           = model.output_norm;
    model.tensors["audio_embeddings.weight"]   = model.audio_embd;
    model.tensors["audio_heads.weight"]        = model.audio_head;

    model.layers.resize(n_layer);
    for (int i = 0; i < n_layer; i++) {
        auto & layer = model.layers[i];
        std::string prefix = "llm.layers." + std::to_string(i) + ".";

        layer.attn_norm = ggml_new_tensor_1d(model.ctx_w, GGML_TYPE_F32, h);
        layer.wq        = ggml_new_tensor_2d(model.ctx_w, wtype, h, h);
        layer.wk        = ggml_new_tensor_2d(model.ctx_w, wtype, h, kv_h);
        layer.wv        = ggml_new_tensor_2d(model.ctx_w, wtype, h, kv_h);
        layer.wo        = ggml_new_tensor_2d(model.ctx_w, wtype, h, h);
        layer.q_norm    = ggml_new_tensor_1d(model.ctx_w, GGML_TYPE_F32, hparams.head_dim());
        layer.k_norm    = ggml_new_tensor_1d(model.ctx_w, GGML_TYPE_F32, hparams.head_dim());
        layer.ffn_norm  = ggml_new_tensor_1d(model.ctx_w, GGML_TYPE_F32, h);
        layer.w_gate    = ggml_new_tensor_2d(model.ctx_w, wtype, h, inter);
        layer.w_up      = ggml_new_tensor_2d(model.ctx_w, wtype, h, inter);
        layer.w_down    = ggml_new_tensor_2d(model.ctx_w, wtype, inter, h);

        model.tensors[prefix + "input_layernorm.weight"]           = layer.attn_norm;
        model.tensors[prefix + "self_attn.q_proj.weight"]          = layer.wq;
        model.tensors[prefix + "self_attn.k_proj.weight"]          = layer.wk;
        model.tensors[prefix + "self_attn.v_proj.weight"]          = layer.wv;
        model.tensors[prefix + "self_attn.o_proj.weight"]          = layer.wo;
        model.tensors[prefix + "self_attn.q_norm.weight"]          = layer.q_norm;
        model.tensors[prefix + "self_attn.k_norm.weight"]          = layer.k_norm;
        model.tensors[prefix + "post_attention_layernorm.weight"]  = layer.ffn_norm;
        model.tensors[prefix + "mlp.gate_proj.weight"]             = layer.w_gate;
        model.tensors[prefix + "mlp.up_proj.weight"]               = layer.w_up;
        model.tensors[prefix + "mlp.down_proj.weight"]             = layer.w_down;
    }

    // Allocate backend buffer
    ctx.backend = ggml_backend_cpu_init();
    if (!ctx.backend) {
        fprintf(stderr, "%s: ggml_backend_cpu_init() failed\n", __func__);
        return false;
    }

    model.buf_w = ggml_backend_alloc_ctx_tensors(model.ctx_w, ctx.backend);
    if (!model.buf_w) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        return false;
    }

    size_t total_size = 0;

    // Read tensors from file
    while (true) {
        int32_t n_dims;
        int32_t name_len;
        int32_t ftype_t;

        fin.read((char *)&n_dims,   sizeof(n_dims));
        if (fin.eof()) break;
        fin.read((char *)&name_len, sizeof(name_len));
        fin.read((char *)&ftype_t,  sizeof(ftype_t));

        int64_t ne[4] = {1, 1, 1, 1};
        for (int i = 0; i < n_dims; i++) {
            int32_t dim;
            fin.read((char *)&dim, sizeof(dim));
            ne[i] = dim;
        }

        std::string name(name_len, '\0');
        fin.read(&name[0], name_len);

        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            fprintf(stderr, "%s: unknown tensor '%s' in model file, skipping\n", __func__, name.c_str());
            // Skip data
            size_t bpe = (ftype_t == 1) ? 2 : 4; // f16 or f32
            size_t nbytes = bpe;
            for (int i = 0; i < n_dims; i++) nbytes *= ne[i];
            fin.seekg(nbytes, std::ios::cur);
            continue;
        }

        struct ggml_tensor * tensor = it->second;

        // Verify shape
        if (ggml_nelements(tensor) != ne[0] * ne[1] * ne[2] * ne[3]) {
            fprintf(stderr, "%s: tensor '%s' shape mismatch: expected %ld, got %ld\n",
                __func__, name.c_str(),
                (long)ggml_nelements(tensor),
                (long)(ne[0] * ne[1] * ne[2] * ne[3]));
            return false;
        }

        size_t nbytes = ggml_nbytes(tensor);
        std::vector<uint8_t> buf(nbytes);

        if (ftype_t == 0 && tensor->type == GGML_TYPE_F32) {
            fin.read((char *)buf.data(), nbytes);
        } else if (ftype_t == 1 && tensor->type == GGML_TYPE_F16) {
            fin.read((char *)buf.data(), nbytes);
        } else if (ftype_t == 0 && tensor->type == GGML_TYPE_F16) {
            // File has f32, tensor expects f16: convert
            size_t n = ggml_nelements(tensor);
            std::vector<float> tmp(n);
            fin.read((char *)tmp.data(), n * sizeof(float));
            ggml_fp16_t * dst = (ggml_fp16_t *)buf.data();
            for (size_t i = 0; i < n; i++) {
                dst[i] = ggml_fp32_to_fp16(tmp[i]);
            }
        } else if (ftype_t == 1 && tensor->type == GGML_TYPE_F32) {
            // File has f16, tensor expects f32: convert
            size_t n = ggml_nelements(tensor);
            std::vector<ggml_fp16_t> tmp(n);
            fin.read((char *)tmp.data(), n * sizeof(ggml_fp16_t));
            float * dst = (float *)buf.data();
            for (size_t i = 0; i < n; i++) {
                dst[i] = ggml_fp16_to_fp32(tmp[i]);
            }
        }

        ggml_backend_tensor_set(tensor, buf.data(), 0, nbytes);
        total_size += nbytes;
    }

    fprintf(stderr, "%s: model size = %.2f MB\n", __func__, total_size / 1024.0 / 1024.0);

    return true;
}

// ---------------------------------------------------------------------------
// Compute graph: Qwen3 forward pass
// ---------------------------------------------------------------------------

// Build the compute graph for the OmniVoice forward pass.
// Input shapes:
//   input_ids:  [seq_len, num_codebook, batch]  (int32)
//   audio_mask: [seq_len, batch]                 (f32, 0.0 or 1.0)
//   attn_mask:  [seq_len, seq_len, 1, batch]     (f32, 0.0 or -inf)
//   position_ids: [seq_len, batch]               (int32)
// Output: logits [audio_vocab_size, num_codebook, seq_len, batch]
static struct ggml_cgraph * omnivoice_build_graph(
    omnivoice_context & ctx,
    struct ggml_context * ctx0,
    const int batch_size,
    const int seq_len)
{
    const auto & model  = ctx.model;
    const auto & hparams = model.hparams;

    const int h       = hparams.hidden_size;
    const int n_head  = hparams.n_head;
    const int n_kv    = hparams.n_kv_head;
    const int d_head  = hparams.head_dim();
    const int n_layer = hparams.n_layer;
    const int C       = hparams.num_audio_codebook;
    const int V       = hparams.audio_vocab_size;

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 4096 * n_layer, false);

    // Input tensors (will be set externally before computation)
    // input_ids: [seq_len, C, batch] int32
    struct ggml_tensor * input_ids = ggml_new_tensor_3d(ctx0, GGML_TYPE_I32, seq_len, C, batch_size);
    ggml_set_name(input_ids, "input_ids");
    ggml_set_input(input_ids);

    // audio_mask: [seq_len, batch] f32 (0.0 or 1.0)
    struct ggml_tensor * audio_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, seq_len, batch_size);
    ggml_set_name(audio_mask, "audio_mask");
    ggml_set_input(audio_mask);

    // attention_mask: [seq_len, seq_len, 1, batch] f32 (0.0 or -inf)
    struct ggml_tensor * attn_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, seq_len, seq_len, 1, batch_size);
    ggml_set_name(attn_mask, "attn_mask");
    ggml_set_input(attn_mask);

    // position_ids: [seq_len, batch] int32
    struct ggml_tensor * position_ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, seq_len, batch_size);
    ggml_set_name(position_ids, "position_ids");
    ggml_set_input(position_ids);

    // ---------------------------------------------------------------------------
    // Step 1: Prepare embeddings
    // text_embeds = tok_embd[input_ids[:, 0, :]]  -> [h, seq_len, batch]
    // ---------------------------------------------------------------------------

    // Extract layer 0 IDs for text embedding: input_ids[:, 0, :]
    // input_ids shape: [seq_len, C, batch]
    // We need a view of [:, 0, :] -> stride trick
    // Use ggml_view to get the first codebook slice
    struct ggml_tensor * ids_layer0 = ggml_view_3d(ctx0, input_ids,
        seq_len, 1, batch_size,
        input_ids->nb[1], input_ids->nb[2],
        0);
    ids_layer0 = ggml_reshape_2d(ctx0, ids_layer0, seq_len, batch_size);

    // text_embeds: [h, seq_len, batch]
    struct ggml_tensor * text_embeds = ggml_get_rows(ctx0, model.tok_embd, ids_layer0);

    // Compute audio embeddings: sum over codebooks of audio_embd[shifted_ids]
    // shifted_ids[c] = input_ids[:, c, :] * audio_mask + c * audio_vocab_size
    struct ggml_tensor * audio_embeds = nullptr;

    for (int c = 0; c < C; c++) {
        // Get codebook c IDs
        struct ggml_tensor * ids_c = ggml_view_3d(ctx0, input_ids,
            seq_len, 1, batch_size,
            input_ids->nb[1], input_ids->nb[2],
            c * input_ids->nb[1]);
        ids_c = ggml_reshape_2d(ctx0, ids_c, seq_len, batch_size);

        // shifted = ids_c + c * V  (the offset is applied in the conversion script / at load time)
        // Actually we need: shifted = ids_c * audio_mask + c * V
        // But audio_mask is float. Convert ids to float, multiply, add offset, convert back.
        struct ggml_tensor * ids_f = ggml_cast(ctx0, ids_c, GGML_TYPE_F32);
        struct ggml_tensor * shifted_f = ggml_mul(ctx0, ids_f, audio_mask);
        struct ggml_tensor * offset = ggml_new_f32(ctx0, (float)(c * V));
        shifted_f = ggml_add(ctx0, shifted_f, ggml_repeat(ctx0, offset, shifted_f));
        struct ggml_tensor * shifted_ids = ggml_cast(ctx0, shifted_f, GGML_TYPE_I32);

        // audio_embd[shifted_ids]: [h, seq_len, batch]
        struct ggml_tensor * embd_c = ggml_get_rows(ctx0, model.audio_embd, shifted_ids);

        if (audio_embeds == nullptr) {
            audio_embeds = embd_c;
        } else {
            audio_embeds = ggml_add(ctx0, audio_embeds, embd_c);
        }
    }

    // Blend: embeds = where(audio_mask, audio_embeds, text_embeds)
    // audio_mask is [seq_len, batch], embeds are [h, seq_len, batch]
    // Expand mask to [h, seq_len, batch]
    struct ggml_tensor * mask_3d = ggml_repeat(ctx0,
        ggml_reshape_3d(ctx0, audio_mask, 1, seq_len, batch_size),
        text_embeds);

    // embeds = mask_3d * audio_embeds + (1 - mask_3d) * text_embeds
    struct ggml_tensor * ones = ggml_new_f32(ctx0, 1.0f);
    struct ggml_tensor * inv_mask = ggml_sub(ctx0, ggml_repeat(ctx0, ones, mask_3d), mask_3d);

    struct ggml_tensor * cur = ggml_add(ctx0,
        ggml_mul(ctx0, mask_3d, audio_embeds),
        ggml_mul(ctx0, inv_mask, text_embeds));

    // ---------------------------------------------------------------------------
    // Step 2: Transformer layers
    // cur shape: [h, seq_len, batch]
    // ---------------------------------------------------------------------------

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        struct ggml_tensor * residual = cur;

        // Pre-attention RMSNorm
        cur = ggml_rms_norm(ctx0, cur, hparams.rms_norm_eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);

        // Q, K, V projections
        // cur: [h, seq_len, batch] -> Q: [h, seq_len, batch]
        struct ggml_tensor * Q = ggml_mul_mat(ctx0, layer.wq, cur);  // [h, seq_len, batch]
        struct ggml_tensor * K = ggml_mul_mat(ctx0, layer.wk, cur);  // [kv_h, seq_len, batch]
        struct ggml_tensor * V = ggml_mul_mat(ctx0, layer.wv, cur);  // [kv_h, seq_len, batch]

        // Reshape for multi-head: Q -> [d_head, n_head, seq_len, batch]
        Q = ggml_reshape_4d(ctx0, Q, d_head, n_head, seq_len, batch_size);
        K = ggml_reshape_4d(ctx0, K, d_head, n_kv, seq_len, batch_size);
        V = ggml_reshape_4d(ctx0, V, d_head, n_kv, seq_len, batch_size);

        // QK-norm (Qwen3-specific): apply RMSNorm per-head on Q and K
        Q = ggml_rms_norm(ctx0, Q, hparams.rms_norm_eps);
        Q = ggml_mul(ctx0, Q, layer.q_norm);
        K = ggml_rms_norm(ctx0, K, hparams.rms_norm_eps);
        K = ggml_mul(ctx0, K, layer.k_norm);

        // RoPE (rotary position embeddings)
        // ggml_rope expects: [d_head, n_head, seq_len, batch]
        Q = ggml_rope(ctx0, Q, position_ids, d_head, 0);
        K = ggml_rope(ctx0, K, position_ids, d_head, 0);

        // Attention: use ggml_flash_attn_ext for efficiency
        // Q: [d_head, n_head, seq_len, batch]
        // K: [d_head, n_kv,   seq_len, batch]
        // V: [d_head, n_kv,   seq_len, batch]
        // mask: [seq_len, seq_len, 1, batch]

        // Permute for attention computation
        // Q: [d_head, n_head, seq_len, batch] -> [d_head, seq_len, n_head, batch]
        Q = ggml_permute(ctx0, Q, 0, 2, 1, 3);
        K = ggml_permute(ctx0, K, 0, 2, 1, 3);
        // V needs to be [d_head, seq_len, n_kv, batch] for flash_attn
        V = ggml_permute(ctx0, V, 0, 2, 1, 3);
        // but also needs to be contiguous - make it so
        V = ggml_cont(ctx0, V);

        // Use ggml_flash_attn_ext
        // Q: [d_head, seq_len, n_head, batch]
        // K: [d_head, seq_len, n_kv,   batch]
        // V: [d_head, seq_len, n_kv,   batch]
        // mask: [seq_len, seq_len, 1, batch]
        float scale = 1.0f / sqrtf((float)d_head);
        struct ggml_tensor * attn_out = ggml_flash_attn_ext(ctx0, Q, K, V, attn_mask, scale, 0, 0);
        // attn_out: [d_head, seq_len, n_head, batch]

        // Reshape back: [d_head, seq_len, n_head, batch] -> [d_head * n_head, seq_len, batch] = [h, seq_len, batch]
        attn_out = ggml_permute(ctx0, attn_out, 0, 2, 1, 3);
        attn_out = ggml_cont(ctx0, attn_out);
        attn_out = ggml_reshape_3d(ctx0, attn_out, h, seq_len, batch_size);

        // Output projection
        cur = ggml_mul_mat(ctx0, layer.wo, attn_out);

        // Residual connection
        cur = ggml_add(ctx0, cur, residual);

        residual = cur;

        // Post-attention RMSNorm
        cur = ggml_rms_norm(ctx0, cur, hparams.rms_norm_eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);

        // MLP: SwiGLU
        // gate = cur @ w_gate -> silu(gate)
        // up   = cur @ w_up
        // out  = (silu(gate) * up) @ w_down
        struct ggml_tensor * gate = ggml_mul_mat(ctx0, layer.w_gate, cur);
        gate = ggml_silu(ctx0, gate);

        struct ggml_tensor * up = ggml_mul_mat(ctx0, layer.w_up, cur);

        struct ggml_tensor * ffn_out = ggml_mul(ctx0, gate, up);
        ffn_out = ggml_mul_mat(ctx0, layer.w_down, ffn_out);

        // Residual connection
        cur = ggml_add(ctx0, ffn_out, residual);
    }

    // ---------------------------------------------------------------------------
    // Step 3: Final RMSNorm
    // ---------------------------------------------------------------------------
    cur = ggml_rms_norm(ctx0, cur, hparams.rms_norm_eps);
    cur = ggml_mul(ctx0, cur, model.output_norm);

    // ---------------------------------------------------------------------------
    // Step 4: Audio head projection
    // cur: [h, seq_len, batch] -> logits: [C * V, seq_len, batch]
    // ---------------------------------------------------------------------------
    struct ggml_tensor * logits = ggml_mul_mat(ctx0, model.audio_head, cur);
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);

    ggml_build_forward_expand(gf, logits);

    return gf;
}

// ---------------------------------------------------------------------------
// Iterative masked decoding
// ---------------------------------------------------------------------------

static std::vector<float> compute_timesteps(int num_step, float t_shift) {
    std::vector<float> ts(num_step + 1);
    for (int i = 0; i <= num_step; i++) {
        float t = (float)i / (float)num_step;
        ts[i] = t_shift * t / (1.0f + (t_shift - 1.0f) * t);
    }
    return ts;
}

static std::vector<int> compute_schedule(int total_mask, int num_step, const std::vector<float> & timesteps) {
    std::vector<int> schedule(num_step, 0);
    int remaining = total_mask;
    for (int step = 0; step < num_step; step++) {
        if (step == num_step - 1) {
            schedule[step] = remaining;
        } else {
            int num = (int)std::ceil(total_mask * (timesteps[step + 1] - timesteps[step]));
            num = std::min(num, remaining);
            schedule[step] = num;
        }
        remaining -= schedule[step];
    }
    return schedule;
}

// Log-softmax over the last dimension of a flat array
static void log_softmax(const float * logits, float * out, int n) {
    float max_val = *std::max_element(logits, logits + n);
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        out[i] = logits[i] - max_val;
        sum += std::exp(out[i]);
    }
    float log_sum = std::log(sum);
    for (int i = 0; i < n; i++) {
        out[i] -= log_sum;
    }
}

// Gumbel noise: -log(-log(U)) where U ~ Uniform(0,1)
static float gumbel_noise(std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(1e-10f, 1.0f);
    return -std::log(-std::log(dist(rng)));
}

static int omnivoice_decode_iterative(
    omnivoice_context & ctx,
    const std::vector<int32_t> & style_tokens,
    const std::vector<int32_t> & text_tokens,
    const int32_t * ref_audio_tokens,  // [C, ref_T] or null
    int ref_n_frames,
    int num_target_tokens,
    const omnivoice_params & params,
    std::vector<int32_t> & out_tokens)  // [C * num_target_tokens]
{
    const auto & hparams = ctx.model.hparams;
    const int C = hparams.num_audio_codebook;
    const int V = hparams.audio_vocab_size;
    const int mask_id = hparams.audio_mask_id;
    const int h = hparams.hidden_size;

    // Build conditional sequence: [style_tokens | text_tokens | ref_audio | target_masked]
    // Build unconditional sequence: [target_masked]
    int n_style = (int)style_tokens.size();
    int n_text  = (int)text_tokens.size();
    int n_ref   = ref_audio_tokens ? ref_n_frames : 0;
    int n_target = num_target_tokens;

    int cond_len = n_style + n_text + n_ref + n_target;
    int uncond_len = n_target;
    int max_len = std::max(cond_len, uncond_len);

    int batch_size = 2; // conditional + unconditional

    // Prepare input_ids: [max_len, C, 2]
    std::vector<int32_t> input_ids(max_len * C * batch_size, mask_id);
    // audio_mask: [max_len, 2]
    std::vector<float> audio_mask_data(max_len * batch_size, 0.0f);
    // attention_mask: [max_len, max_len, 1, 2]
    std::vector<float> attn_mask_data(max_len * max_len * 1 * batch_size, -INFINITY);
    // position_ids: [max_len, 2]
    std::vector<int32_t> pos_ids(max_len * batch_size, 0);

    // Fill conditional (batch index 0)
    {
        int offset = 0;
        // Style tokens (text-type, same across all codebooks)
        for (int t = 0; t < n_style; t++) {
            for (int c = 0; c < C; c++) {
                input_ids[(offset + t) + c * max_len + 0 * max_len * C] = style_tokens[t];
            }
            audio_mask_data[(offset + t) + 0 * max_len] = 0.0f; // text region
        }
        offset += n_style;

        // Text tokens (text-type)
        for (int t = 0; t < n_text; t++) {
            for (int c = 0; c < C; c++) {
                input_ids[(offset + t) + c * max_len + 0 * max_len * C] = text_tokens[t];
            }
            audio_mask_data[(offset + t) + 0 * max_len] = 0.0f;
        }
        offset += n_text;

        // Reference audio tokens (audio-type)
        for (int t = 0; t < n_ref; t++) {
            for (int c = 0; c < C; c++) {
                input_ids[(offset + t) + c * max_len + 0 * max_len * C] = ref_audio_tokens[c * ref_n_frames + t];
            }
            audio_mask_data[(offset + t) + 0 * max_len] = 1.0f;
        }
        offset += n_ref;

        // Target tokens (audio-type, initially all masked)
        for (int t = 0; t < n_target; t++) {
            for (int c = 0; c < C; c++) {
                input_ids[(offset + t) + c * max_len + 0 * max_len * C] = mask_id;
            }
            audio_mask_data[(offset + t) + 0 * max_len] = 1.0f;
        }

        // Attention mask for conditional: full causal mask over cond_len
        for (int i = 0; i < cond_len; i++) {
            for (int j = 0; j < cond_len; j++) {
                attn_mask_data[j + i * max_len + 0 * max_len * max_len] = 0.0f;
            }
        }

        // Position IDs for conditional
        for (int i = 0; i < cond_len; i++) {
            pos_ids[i + 0 * max_len] = i;
        }
    }

    // Fill unconditional (batch index 1)
    {
        // Only target tokens (audio-type, all masked)
        for (int t = 0; t < n_target; t++) {
            for (int c = 0; c < C; c++) {
                input_ids[t + c * max_len + 1 * max_len * C] = mask_id;
            }
            audio_mask_data[t + 1 * max_len] = 1.0f;
        }

        // Attention mask for unconditional: full over uncond_len, diagonal for padding
        for (int i = 0; i < uncond_len; i++) {
            for (int j = 0; j < uncond_len; j++) {
                attn_mask_data[j + i * max_len + 1 * max_len * max_len] = 0.0f;
            }
        }
        // Diagonal for padded positions
        for (int i = uncond_len; i < max_len; i++) {
            attn_mask_data[i + i * max_len + 1 * max_len * max_len] = 0.0f;
        }

        // Position IDs for unconditional
        for (int i = 0; i < uncond_len; i++) {
            pos_ids[i + 1 * max_len] = i;
        }
    }

    // Token state: [C, n_target], initially all mask_id
    out_tokens.assign(C * n_target, mask_id);

    // Compute timestep schedule
    auto timesteps = compute_timesteps(params.num_step, params.t_shift);
    int total_mask = n_target * C;
    auto schedule = compute_schedule(total_mask, params.num_step, timesteps);

    std::mt19937 rng(42);

    // Create compute context
    size_t ctx_size = ggml_tensor_overhead() * 4096 * hparams.n_layer + 256 * 1024 * 1024;
    struct ggml_init_params ctx_params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    fprintf(stderr, "omnivoice: starting iterative decoding (%d steps, %d target tokens)\n",
        params.num_step, n_target);

    // Iterative decoding loop
    for (int step = 0; step < params.num_step; step++) {
        int k = schedule[step];
        if (k <= 0) continue;

        // Create graph context
        struct ggml_context * ctx0 = ggml_init(ctx_params);
        if (!ctx0) {
            fprintf(stderr, "omnivoice: failed to create compute context at step %d\n", step);
            return -1;
        }

        // Build graph
        struct ggml_cgraph * gf = omnivoice_build_graph(ctx, ctx0, batch_size, max_len);

        // Allocate compute buffer
        ggml_backend_buffer_t buf_compute = ggml_backend_alloc_ctx_tensors(ctx0, ctx.backend);
        if (!buf_compute) {
            fprintf(stderr, "omnivoice: failed to allocate compute buffer at step %d\n", step);
            ggml_free(ctx0);
            return -1;
        }

        // Set input tensors
        {
            struct ggml_tensor * t_input_ids  = ggml_graph_get_tensor(gf, "input_ids");
            struct ggml_tensor * t_audio_mask = ggml_graph_get_tensor(gf, "audio_mask");
            struct ggml_tensor * t_attn_mask  = ggml_graph_get_tensor(gf, "attn_mask");
            struct ggml_tensor * t_pos_ids    = ggml_graph_get_tensor(gf, "position_ids");

            ggml_backend_tensor_set(t_input_ids,  input_ids.data(),      0, input_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_audio_mask, audio_mask_data.data(), 0, audio_mask_data.size() * sizeof(float));
            ggml_backend_tensor_set(t_attn_mask,  attn_mask_data.data(),  0, attn_mask_data.size() * sizeof(float));
            ggml_backend_tensor_set(t_pos_ids,    pos_ids.data(),         0, pos_ids.size() * sizeof(int32_t));
        }

        // Compute
        ggml_backend_graph_compute(ctx.backend, gf);

        // Read logits
        // logits shape: [C * V, max_len, batch_size]
        struct ggml_tensor * logits_tensor = ggml_graph_get_tensor(gf, "logits");
        std::vector<float> logits_data(C * V * max_len * batch_size);
        ggml_backend_tensor_get(logits_tensor, logits_data.data(), 0, logits_data.size() * sizeof(float));

        // Process logits for this step
        // Extract conditional logits for target region: [C * V, n_target]
        // and unconditional logits: [C * V, n_target]
        int target_start_cond = cond_len - n_target; // start of target in conditional sequence

        std::vector<float> log_probs(C * V);
        std::vector<int32_t> pred_tokens(C * n_target);
        std::vector<float> confidence(C * n_target);

        for (int t = 0; t < n_target; t++) {
            for (int c = 0; c < C; c++) {
                // Get conditional logits for this position/codebook
                // logits layout: [C * V, max_len, batch]
                // For position (target_start_cond + t) in batch 0, codebook c:
                // The logits are reshaped from [C*V, seq, batch] and we need
                // slice [c*V : (c+1)*V] at position (target_start_cond + t), batch 0
                const float * c_logits_ptr = logits_data.data()
                    + (target_start_cond + t) * (C * V)
                    + 0 * max_len * (C * V);  // batch 0
                // Wait - the layout is [C*V, max_len, batch] in ggml row-major
                // ggml stores in column-major (Fortran order), so:
                // element [i, j, k] = data[i + j * (C*V) + k * max_len * (C*V)]
                // where i = vocab index, j = position, k = batch

                std::vector<float> c_log_probs(V);
                std::vector<float> u_log_probs(V);

                // Extract logits for codebook c at position
                std::vector<float> c_logits_slice(V);
                std::vector<float> u_logits_slice(V);
                for (int v = 0; v < V; v++) {
                    c_logits_slice[v] = logits_data[(c * V + v) + (target_start_cond + t) * (C * V) + 0 * max_len * (C * V)];
                    u_logits_slice[v] = logits_data[(c * V + v) + t * (C * V) + 1 * max_len * (C * V)];
                }

                // Log-softmax
                log_softmax(c_logits_slice.data(), c_log_probs.data(), V);
                log_softmax(u_logits_slice.data(), u_log_probs.data(), V);

                // Classifier-Free Guidance
                std::vector<float> guided(V);
                if (params.guidance_scale != 0.0f) {
                    for (int v = 0; v < V; v++) {
                        guided[v] = c_log_probs[v] + params.guidance_scale * (c_log_probs[v] - u_log_probs[v]);
                    }
                    // Re-normalize
                    log_softmax(guided.data(), guided.data(), V);
                } else {
                    std::copy(c_log_probs.begin(), c_log_probs.end(), guided.begin());
                }

                // Mask out the mask token
                guided[mask_id] = -INFINITY;

                // Greedy argmax (class_temperature = 0)
                int best = 0;
                float best_score = guided[0];
                for (int v = 1; v < V; v++) {
                    if (guided[v] > best_score) {
                        best_score = guided[v];
                        best = v;
                    }
                }

                pred_tokens[c * n_target + t] = best;
                confidence[c * n_target + t] = best_score;
            }
        }

        // Apply layer penalty and position temperature for selection
        std::vector<float> scores(C * n_target);
        for (int c = 0; c < C; c++) {
            for (int t = 0; t < n_target; t++) {
                scores[c * n_target + t] = confidence[c * n_target + t]
                    - c * params.layer_penalty_factor;

                // Add Gumbel noise for position selection
                if (params.position_temperature > 0.0f) {
                    scores[c * n_target + t] += gumbel_noise(rng) * params.position_temperature;
                }

                // Already unmasked positions get -inf
                if (out_tokens[c * n_target + t] != mask_id) {
                    scores[c * n_target + t] = -INFINITY;
                }
            }
        }

        // Select top-k positions to unmask
        std::vector<int> indices(C * n_target);
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
            [&](int a, int b) { return scores[a] > scores[b]; });

        for (int i = 0; i < k; i++) {
            int idx = indices[i];
            out_tokens[idx] = pred_tokens[idx];
        }

        // Update input_ids for next step
        // Conditional: update target region
        for (int c = 0; c < C; c++) {
            for (int t = 0; t < n_target; t++) {
                int token = out_tokens[c * n_target + t];
                input_ids[(target_start_cond + t) + c * max_len + 0 * max_len * C] = token;
                // Unconditional
                input_ids[t + c * max_len + 1 * max_len * C] = token;
            }
        }

        ggml_backend_buffer_free(buf_compute);
        ggml_free(ctx0);

        fprintf(stderr, "  step %d/%d: unmasked %d tokens (%d remaining)\n",
            step + 1, params.num_step, k,
            (int)std::count(out_tokens.begin(), out_tokens.end(), mask_id));
    }

    return 0;
}

// ---------------------------------------------------------------------------
// Public API implementation
// ---------------------------------------------------------------------------

struct omnivoice_params omnivoice_default_params(void) {
    struct omnivoice_params params;
    params.num_step              = 32;
    params.guidance_scale        = 2.0f;
    params.t_shift               = 0.1f;
    params.layer_penalty_factor  = 5.0f;
    params.position_temperature  = 5.0f;
    params.class_temperature     = 0.0f;
    params.speed                 = 1.0f;
    params.duration              = 0.0f;
    params.denoise               = true;
    params.n_threads             = 4;
    return params;
}

struct omnivoice_context * omnivoice_init_from_file(const char * path_model, int n_threads) {
    omnivoice_context * ctx = new omnivoice_context();
    ctx->n_threads = n_threads;

    if (!omnivoice_model_load(path_model, *ctx)) {
        delete ctx;
        return nullptr;
    }

    ctx->duration_est.init();

    ggml_backend_cpu_set_n_threads(ctx->backend, n_threads);

    return ctx;
}

void omnivoice_free(struct omnivoice_context * ctx) {
    if (!ctx) return;

    if (ctx->model.buf_w) {
        ggml_backend_buffer_free(ctx->model.buf_w);
    }
    if (ctx->model.ctx_w) {
        ggml_free(ctx->model.ctx_w);
    }
    if (ctx->backend) {
        ggml_backend_free(ctx->backend);
    }

    delete ctx;
}

int omnivoice_tokenize(
    struct omnivoice_context * ctx,
    const char * text,
    int32_t * tokens,
    int n_max_tokens)
{
    auto result = tokenize_bpe(ctx->vocab, text);
    int n = std::min((int)result.size(), n_max_tokens);
    for (int i = 0; i < n; i++) {
        tokens[i] = result[i];
    }
    return n;
}

int omnivoice_load_ref_tokens(
    const char * path,
    int32_t ** tokens,
    int * n_codebooks,
    int * n_frames)
{
    std::ifstream fin(path, std::ios::binary);
    if (!fin) return -1;

    int32_t C, T;
    fin.read((char *)&C, sizeof(C));
    fin.read((char *)&T, sizeof(T));

    *tokens = (int32_t *)malloc(C * T * sizeof(int32_t));
    fin.read((char *)*tokens, C * T * sizeof(int32_t));

    *n_codebooks = C;
    *n_frames = T;
    return 0;
}

void omnivoice_free_ref_tokens(int32_t * tokens) {
    free(tokens);
}

int omnivoice_save_tokens(
    const char * path,
    const int32_t * tokens,
    int n_codebooks,
    int n_frames)
{
    std::ofstream fout(path, std::ios::binary);
    if (!fout) return -1;

    fout.write((const char *)&n_codebooks, sizeof(int32_t));
    fout.write((const char *)&n_frames, sizeof(int32_t));
    fout.write((const char *)tokens, n_codebooks * n_frames * sizeof(int32_t));
    return 0;
}

int omnivoice_generate(
    struct omnivoice_context * ctx,
    const char * text,
    const char * language,
    const char * ref_text,
    const int32_t * ref_tokens,
    int ref_n_codebooks,
    int ref_n_frames,
    const char * instruct,
    struct omnivoice_params params,
    int32_t ** out_tokens,
    int * out_n_codebooks,
    int * out_n_frames)
{
    if (!ctx || !text) return -1;

    const auto & vocab  = ctx->vocab;
    const auto & hparams = ctx->model.hparams;
    const int C = hparams.num_audio_codebook;

    // Build style string
    std::string style_str;
    if (params.denoise && ref_tokens) {
        style_str += "<|denoise|>";
    }
    std::string lang_str = language ? language : "None";
    style_str += "<|lang_start|>" + lang_str + "<|lang_end|>";
    std::string instruct_str = instruct ? instruct : "None";
    style_str += "<|instruct_start|>" + instruct_str + "<|instruct_end|>";

    // Tokenize style
    auto style_tokens = tokenize_bpe(vocab, style_str);

    // Build text string
    std::string ref_text_str = ref_text ? ref_text : "";
    std::string full_text;
    if (!ref_text_str.empty()) {
        full_text = ref_text_str + " " + std::string(text);
    } else {
        full_text = std::string(text);
    }
    std::string wrapped = "<|text_start|>" + full_text + "<|text_end|>";
    auto text_tokens = tokenize_bpe(vocab, wrapped);

    // Estimate target token count
    int num_target_tokens;
    if (params.duration > 0) {
        // Assume frame_rate ~= 75 (Higgs default)
        num_target_tokens = (int)(params.duration * 75.0f);
    } else {
        num_target_tokens = ctx->duration_est.estimate_target_tokens(
            std::string(text),
            ref_text ? std::string(ref_text) : "",
            ref_n_frames,
            params.speed,
            75); // frame_rate
    }

    fprintf(stderr, "omnivoice: style_tokens=%d, text_tokens=%d, target_tokens=%d\n",
        (int)style_tokens.size(), (int)text_tokens.size(), num_target_tokens);

    // Run iterative decoding
    std::vector<int32_t> generated;
    int ret = omnivoice_decode_iterative(
        *ctx,
        style_tokens,
        text_tokens,
        ref_tokens,
        ref_n_frames,
        num_target_tokens,
        params,
        generated);

    if (ret != 0) return ret;

    // Copy output
    *out_n_codebooks = C;
    *out_n_frames = num_target_tokens;
    *out_tokens = (int32_t *)malloc(generated.size() * sizeof(int32_t));
    memcpy(*out_tokens, generated.data(), generated.size() * sizeof(int32_t));

    return 0;
}

int omnivoice_get_sample_rate(struct omnivoice_context * ctx) {
    (void)ctx;
    return 24000; // Higgs tokenizer default
}

const char * omnivoice_print_system_info(void) {
    static std::string info;
    info = "ggml backend: CPU";
    // TODO: add GPU backend info
    return info.c_str();
}
