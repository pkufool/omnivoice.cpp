// omnivoice.cpp - Core OmniVoice C++ inference implementation using ggml
//
// Model: OmniVoice (Qwen3-0.6B backbone + audio embedding/head layers)
// Inference: Iterative masked decoding with Classifier-Free Guidance

#include "omnivoice.h"
#include "audio.h"
#include "backend.h"
#include "higgs.h"
#include "tokenizer.h"
#include "ggml-cpp.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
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
    int32_t ftype              = GGML_TYPE_F16; // preferred transformer matrix type

    int32_t head_dim = 0;  // inferred from Q-norm, independent of hidden_size
};

// Qwen3 transformer layer
struct omnivoice_layer {
    // attention norm (RMSNorm)
    struct ggml_tensor * attn_norm = nullptr;   // [hidden_size]

    // self-attention
    struct ggml_tensor * wq     = nullptr;      // [hidden_size, n_head * head_dim]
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
    std::unique_ptr<higgs_codec> codec;

    // text embeddings
    struct ggml_tensor * tok_embd = nullptr;    // [hidden_size, n_vocab]

    // transformer layers
    std::vector<omnivoice_layer> layers;

    // final norm
    struct ggml_tensor * output_norm = nullptr; // [hidden_size]

    // audio-specific
    struct ggml_tensor * audio_embd = nullptr;  // [hidden_size, num_codebook * audio_vocab_size]
    struct ggml_tensor * audio_head = nullptr;  // [hidden_size, num_codebook * audio_vocab_size]

    // ggml contexts
    struct ggml_context * ctx_w = nullptr;      // weights context
    struct ggml_context * ctx_packed = nullptr;

    // backend
    ggml_backend_buffer_t buf_w = nullptr;
    ggml_backend_buffer_t buf_packed = nullptr;
};

struct omnivoice_context {
    omnivoice_model model;
    omnivoice_vocab vocab;
    ggml_backend_t backend = nullptr;

    ~omnivoice_context() {
        if (model.buf_packed) ggml_backend_buffer_free(model.buf_packed);
        if (model.ctx_packed) ggml_free(model.ctx_packed);
        if (model.buf_w) ggml_backend_buffer_free(model.buf_w);
        if (model.ctx_w) ggml_free(model.ctx_w);
        if (backend) ggml_backend_free(backend);
    }
};

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------

template<class T>
static T read_value(std::istream & input) {
    T value;
    input.read(reinterpret_cast<char *>(&value), sizeof(value));
    return value;
}

static std::string read_string(std::istream & input, int32_t length) {
    if (length < 0 || length > 65536) throw std::runtime_error("invalid string length");
    std::string result(length, '\0');
    input.read(result.data(), length);
    return result;
}

static void read_vocab(std::istream & input, omnivoice_vocab & vocab, int n_embeddings) {
    int n = read_value<int32_t>(input);
    if (n <= 0 || n > n_embeddings) throw std::runtime_error("invalid vocabulary size");
    vocab.ids.reserve(n);
    for (int i = 0; i < n; ++i) {
        auto token = read_string(input, read_value<int32_t>(input));
        if (!token.empty() && !vocab.ids.emplace(token, i).second) {
            throw std::runtime_error("duplicate vocabulary entry");
        }
    }
    vocab.init_bytes();

    int n_merges = read_value<int32_t>(input);
    if (n_merges < 0 || n_merges > n) throw std::runtime_error("invalid BPE merge count");
    if (n_merges == 0 && n >= 151643) {
        throw std::runtime_error("missing Qwen BPE merges, please reconvert the model");
    }
    vocab.merges.reserve(n_merges);
    for (int i = 0; i < n_merges; ++i) {
        auto left = read_string(input, read_value<int32_t>(input));
        auto right = read_string(input, read_value<int32_t>(input));
        vocab.add_merge(left, right, i);
    }
}

// Index and validate the entire file before allocating backend memory. The
// original file format has no head_dim field, but Qwen's Q-norm stores it.
struct tensor_record {
    int32_t dims, type, width, height;
    std::streamoff offset;
};

// Only admit formats supported by the converter.
// Validate before asking ggml for layout information (invalid IDs assert).
static bool supported_weight_type(int32_t type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

// GPU flash attention requires both device support and a compatible head size.
// Probe the operation before committing the model weights to a device.
static bool supports_attention(ggml_backend_dev_t device, int head_dim) {
    ggml_context_ptr ctx(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) return false;
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, head_dim, 1);
    auto * attn = ggml_flash_attn_ext(ctx.get(), x, x, x, nullptr, 1.0f, 0, 0);
    ggml_prec_set_acc(attn, GGML_PREC_F32);
    return ggml_backend_dev_supports_op(device, attn);
}

static ggml_backend_t try_gpu(const char * registry, int head_dim) {
    auto * reg = ggml_backend_reg_by_name(registry);
    if (!reg) return nullptr;
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        auto * device = ggml_backend_reg_dev_get(reg, i);
        try {
            if (!supports_attention(device, head_dim)) continue;
            if (auto * backend = ggml_backend_dev_init(device, nullptr)) return backend;
        } catch (const std::runtime_error & e) {
            // Vulkan can throw while checking a device's kernel capabilities.
            fprintf(stderr, "omnivoice: skipping %s: %s\n", ggml_backend_dev_name(device), e.what());
        }
    }
    return nullptr;
}

static ggml_backend_t init_backend(omnivoice_backend requested, int head_dim) {
    if (requested != OMNIVOICE_BACKEND_CPU) {
        // Try CUDA before Vulkan when both expose the same NVIDIA hardware.
        static constexpr struct {
            omnivoice_backend type;
            const char * registry;
            const char * name;
            const char * option;
        } drivers[] = {
            {OMNIVOICE_BACKEND_METAL,  "MTL",    "Metal",  "GGML_METAL"},
            {OMNIVOICE_BACKEND_CUDA,   "CUDA",   "CUDA",   "GGML_CUDA"},
            {OMNIVOICE_BACKEND_VULKAN, "Vulkan", "Vulkan", "GGML_VULKAN"},
        };
        const bool any_gpu = requested == OMNIVOICE_BACKEND_AUTO || requested == OMNIVOICE_BACKEND_GPU;
        for (const auto & driver : drivers) {
            if (!any_gpu && requested != driver.type) continue;
#if !defined(__APPLE__) || !TARGET_OS_OSX
            if (requested == OMNIVOICE_BACKEND_AUTO && driver.type == OMNIVOICE_BACKEND_METAL) continue;
#endif
            if (auto * gpu = try_gpu(driver.registry, head_dim)) return gpu;
            if (requested == driver.type) {
                throw std::runtime_error(std::string(driver.name) + " unavailable for this model. Rebuild with -D" +
                    driver.option + "=ON and check device access, or select the CPU backend.");
            }
        }
        if (requested == OMNIVOICE_BACKEND_GPU) {
            throw std::runtime_error("GPU unavailable for this model. Enable a compatible Metal, CUDA or Vulkan device.");
        }
    }
    auto * cpu = ggml_backend_cpu_init();
    if (!cpu) throw std::runtime_error("failed to initialize CPU backend");
    return cpu;
}

// Ask the CPU backend for its optional interleaved matrix layout. ggml
// selects a kernel according to the CPU features, format and matrix shape.
static ggml_backend_buffer_type_t cpu_repack_type(ggml_backend_t backend) {
    auto get_types = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(), "ggml_backend_dev_get_extra_bufts"));
    if (get_types) {
        for (auto * it = get_types(ggml_backend_get_device(backend)); it && *it; ++it) {
            if (strcmp(ggml_backend_buft_name(*it), "CPU_REPACK") == 0) return *it;
        }
    }
    return nullptr;
}

static bool can_repack(ggml_backend_t backend, ggml_backend_buffer_t probe,
        ggml_type type, int width, int height) {
    if (!probe) return false;
    ggml_context_ptr ctx(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) return false;
    auto * weight = ggml_new_tensor_2d(ctx.get(), type, width, height);
    weight->buffer = probe;
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 1);
    return ggml_backend_supports_op(backend, ggml_mul_mat(ctx.get(), weight, x));
}

static std::map<std::string, tensor_record> index_tensors(std::istream & input) {
    auto start = input.tellg();
    input.seekg(0, std::ios::end);
    const std::streamoff end = input.tellg();
    input.seekg(start);
    std::map<std::string, tensor_record> tensors;
    while (input.tellg() < end) {
        tensor_record record;
        record.dims = read_value<int32_t>(input);
        int length = read_value<int32_t>(input);
        record.type = read_value<int32_t>(input);
        if ((record.dims != 1 && record.dims != 2) || !supported_weight_type(record.type) ||
                length <= 0 || length > 512) {
            throw std::runtime_error("invalid tensor header");
        }
        record.width = read_value<int32_t>(input);
        record.height = record.dims == 2 ? read_value<int32_t>(input) : 1;
        auto name = read_string(input, length);
        record.offset = input.tellg();
        const auto type = static_cast<ggml_type>(record.type);
        if (record.width < 1 || record.height < 1 || record.width % ggml_blck_size(type) != 0) {
            throw std::runtime_error("invalid dimensions or block alignment: " + name);
        }
        const std::streamoff row_bytes = ggml_row_size(type, record.width);
        if (record.height > (end - record.offset) / row_bytes) {
            throw std::runtime_error("invalid or truncated tensor: " + name);
        }
        if (!tensors.emplace(name, record).second) throw std::runtime_error("duplicate tensor: " + name);
        input.seekg(row_bytes * record.height, std::ios::cur);
    }
    return tensors;
}

// A floating-point checkpoint can mix storage precisions. Convert in blocks
// so a large embedding never needs two full temporary host copies.
template<typename From, typename To, typename Convert>
static void read_converted(std::istream & input, ggml_tensor * tensor, Convert convert) {
    const size_t total = ggml_nelements(tensor);
    const size_t chunk = std::min<size_t>(total, 1024 * 1024);
    std::vector<From> src(chunk);
    std::vector<To> dst(chunk);
    for (size_t start = 0; start < total; start += chunk) {
        const size_t n = std::min(chunk, total - start);
        input.read(reinterpret_cast<char *>(src.data()), n * sizeof(From));
        convert(src.data(), dst.data(), n);
        ggml_backend_tensor_set(tensor, dst.data(), start * sizeof(To), n * sizeof(To));
    }
}

static void omnivoice_model_load(const char * path, omnivoice_context & ctx, omnivoice_backend backend) {
    auto & model = ctx.model;
    auto & hp = model.hparams;
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open model file");
    input.exceptions(std::ios::badbit | std::ios::failbit);
    if (read_value<uint32_t>(input) != OMNIVOICE_FILE_MAGIC) {
        throw std::runtime_error("invalid model magic");
    }

    hp.n_vocab            = read_value<int32_t>(input);
    hp.hidden_size        = read_value<int32_t>(input);
    hp.n_head             = read_value<int32_t>(input);
    hp.n_kv_head          = read_value<int32_t>(input);
    hp.n_layer            = read_value<int32_t>(input);
    hp.intermediate_size  = read_value<int32_t>(input);
    hp.audio_vocab_size   = read_value<int32_t>(input);
    hp.audio_mask_id      = read_value<int32_t>(input);
    hp.num_audio_codebook = read_value<int32_t>(input);
    hp.rope_theta         = read_value<float>(input);
    hp.rms_norm_eps       = read_value<float>(input);
    hp.ftype              = read_value<int32_t>(input);

    if (hp.n_vocab < 1 || hp.n_vocab > 1000000 || hp.hidden_size < 1 || hp.hidden_size > 65536 ||
            hp.n_head < 1 || hp.n_head > 512 || hp.n_kv_head < 1 || hp.n_head % hp.n_kv_head != 0 ||
            hp.n_layer < 1 || hp.n_layer > 256 || hp.intermediate_size < 1 || hp.intermediate_size > 262144 ||
            hp.audio_vocab_size < 2 || hp.audio_vocab_size > 65536 ||
            hp.audio_mask_id < 0 || hp.audio_mask_id >= hp.audio_vocab_size ||
            hp.num_audio_codebook < 1 || hp.num_audio_codebook > OMNIVOICE_MAX_CODEBOOKS ||
            !std::isfinite(hp.rope_theta) || hp.rope_theta <= 0 ||
            !std::isfinite(hp.rms_norm_eps) || hp.rms_norm_eps <= 0 ||
            !supported_weight_type(hp.ftype)) {
        throw std::runtime_error("invalid model hyperparameters");
    }

    read_vocab(input, ctx.vocab, hp.n_vocab);
    const auto records = index_tensors(input);
    auto lookup = [&](const std::string & name) -> const tensor_record & {
        auto it = records.find(name);
        if (it == records.end()) throw std::runtime_error("missing tensor: " + name);
        return it->second;
    };
    hp.head_dim = lookup("llm.layers.0.self_attn.q_norm.weight").width;
    if (hp.head_dim > 1024 || hp.head_dim % 2 != 0) throw std::runtime_error("invalid head dimension");

    const size_t count = records.size();
    model.ctx_w = ggml_init({ggml_tensor_overhead() * count, nullptr, true});
    if (!model.ctx_w) throw std::runtime_error("failed to initialize weight context");
    ctx.backend = init_backend(backend, hp.head_dim);
    // Higgs matrices can be quantized independently of the transformer.
    auto packed_type = ggml_backend_is_cpu(ctx.backend) ? cpu_repack_type(ctx.backend) : nullptr;
    ggml_backend_buffer_ptr probe(packed_type ? ggml_backend_buft_alloc_buffer(packed_type, 0) : nullptr);

    std::vector<std::pair<ggml_tensor *, tensor_record>> weights;
    auto weight = [&](const std::string & name, int width, int height = 0, bool codec = false) {
        const auto & record = lookup(name);
        if (record.dims != (height ? 2 : 1) || record.width != width ||
                record.height != std::max(1, height)) {
            throw std::runtime_error("shape mismatch: " + name);
        }
        const auto file_type = static_cast<ggml_type>(record.type);
        const bool codec_matrix = codec && height && name.find(".codebook.embed") == std::string::npos;
        ggml_type type = hp.ftype && height && !codec ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (codec_matrix) type = file_type;
        auto * storage = model.ctx_w;
        if (ggml_is_quantized(file_type)) {
            const bool valid = codec ? codec_matrix && file_type == GGML_TYPE_Q8_0
                                     : height && record.type == hp.ftype && name.find("llm.") == 0;
            if (!valid) {
                throw std::runtime_error("unexpected quantized tensor: " + name);
            }
            type = file_type;
            // Keep row lookups and HuBERT's grouped convolution in their
            // original layout. The latter uses views into individual groups.
            const bool whole_matrix = codec ? name != "higgs.encoder.semantic_model.encoder.pos_conv_embed.conv.weight"
                                            : name.find("llm.layers.") == 0;
            if (whole_matrix && can_repack(ctx.backend, probe.get(), type, width, height)) {
                if (!model.ctx_packed) {
                    model.ctx_packed = ggml_init({ggml_tensor_overhead() * count, nullptr, true});
                    if (!model.ctx_packed) throw std::runtime_error("cannot initialize packed weights");
                }
                storage = model.ctx_packed;
            }
        }
        auto * tensor = ggml_new_tensor_2d(storage, type, width, record.height);
        ggml_set_name(tensor, name.c_str());
        weights.emplace_back(tensor, record);
        return tensor;
    };

    // A legacy token-only model has no higgs.* records. If any are present,
    // validate the whole decoder before allocating or running either graph.
    auto codec = records.lower_bound("higgs.");
    if (codec != records.end() && codec->first.compare(0, 6, "higgs.") == 0) {
        if (hp.num_audio_codebook != higgs_codec::codebooks ||
                hp.audio_vocab_size != higgs_codec::vocabulary + 1 ||
                hp.audio_mask_id != higgs_codec::vocabulary) {
            throw std::runtime_error("incompatible Higgs audio vocabulary");
        }
        auto load = [&](const std::string & name, int width, int height) {
            return weight(name, width, height, true);
        };
        int channels = lookup("higgs.acoustic_decoder.conv1.bias").width;
        auto encoder = records.lower_bound("higgs.encoder.");
        bool with_encoder = encoder != records.end() && encoder->first.find("higgs.encoder.") == 0;
        model.codec = std::make_unique<higgs_codec>(load, channels, with_encoder);
    }

    const int h = hp.hidden_size;
    const int q = hp.n_head * hp.head_dim;
    const int kv = hp.n_kv_head * hp.head_dim;
    const int inter = hp.intermediate_size;
    const int audio = hp.num_audio_codebook * hp.audio_vocab_size;
    model.tok_embd    = weight("llm.embed_tokens.weight", h, hp.n_vocab);
    model.output_norm = weight("llm.norm.weight", h);
    model.audio_embd  = weight("audio_embeddings.weight", h, audio);
    model.audio_head  = weight("audio_heads.weight", h, audio);

    model.layers.resize(hp.n_layer);
    for (int i = 0; i < hp.n_layer; ++i) {
        auto & layer = model.layers[i];
        std::string prefix = "llm.layers." + std::to_string(i) + ".";
        layer.attn_norm = weight(prefix + "input_layernorm.weight", h);
        layer.wq        = weight(prefix + "self_attn.q_proj.weight", h, q);
        layer.wk        = weight(prefix + "self_attn.k_proj.weight", h, kv);
        layer.wv        = weight(prefix + "self_attn.v_proj.weight", h, kv);
        layer.wo        = weight(prefix + "self_attn.o_proj.weight", q, h);
        layer.q_norm    = weight(prefix + "self_attn.q_norm.weight", hp.head_dim);
        layer.k_norm    = weight(prefix + "self_attn.k_norm.weight", hp.head_dim);
        layer.ffn_norm  = weight(prefix + "post_attention_layernorm.weight", h);
        layer.w_gate    = weight(prefix + "mlp.gate_proj.weight", h, inter);
        layer.w_up      = weight(prefix + "mlp.up_proj.weight", h, inter);
        layer.w_down    = weight(prefix + "mlp.down_proj.weight", inter, h);
    }

    model.buf_w = ggml_backend_alloc_ctx_tensors(model.ctx_w, ctx.backend);
    if (!model.buf_w) throw std::runtime_error("failed to allocate weight buffer");
    if (model.ctx_packed) {
        model.buf_packed = ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_packed, packed_type);
        if (!model.buf_packed) throw std::runtime_error("failed to allocate packed weight buffer");
    }

    // Stream device weights in bounded chunks. CPU repacking needs a whole
    // matrix at once, while ordinary CPU buffers can be read directly.
    std::vector<char> scratch;
    for (const auto & [tensor, record] : weights) {
        input.seekg(record.offset);
        const size_t bytes = ggml_nbytes(tensor);
        if (record.type == tensor->type) {
            if (ggml_backend_buffer_is_host(tensor->buffer) && tensor->buffer != model.buf_packed) {
                input.read(static_cast<char *>(tensor->data), bytes);
                continue;
            }
            const size_t chunk = tensor->buffer == model.buf_packed ? bytes : std::min<size_t>(bytes, 8 * 1024 * 1024);
            if (scratch.size() < chunk) scratch.resize(chunk);
            for (size_t offset = 0; offset < bytes; offset += chunk) {
                const size_t count = std::min(chunk, bytes - offset);
                input.read(scratch.data(), count);
                ggml_backend_tensor_set(tensor, scratch.data(), offset, count);
            }
        } else if (record.type == GGML_TYPE_F32) {
            read_converted<float, ggml_fp16_t>(input, tensor, ggml_fp32_to_fp16_row);
        } else {
            read_converted<ggml_fp16_t, float>(input, tensor, ggml_fp16_to_fp32_row);
        }
    }
}

// ---------------------------------------------------------------------------
// Compute graph: Qwen3 forward pass
// ---------------------------------------------------------------------------

// One unpadded sequence with bidirectional attention. Project only the target
// frames, which always occupy the last n_target positions.
static ggml_tensor * forward(ggml_context * ctx, const omnivoice_model & model,
        ggml_tensor * cur, ggml_tensor * positions, int n_target) {
    const auto & hp = model.hparams;
    const int seq_len = cur->ne[1];
    const int d = hp.head_dim;
    auto norm = [&](ggml_tensor * x, ggml_tensor * w) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.rms_norm_eps), w);
    };
    auto rope = [&](ggml_tensor * x) {
        return ggml_rope_ext(ctx, x, positions, nullptr, d, GGML_ROPE_TYPE_NEOX,
                0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    for (const auto & layer : model.layers) {
        auto * x = norm(cur, layer.attn_norm);
        auto * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.wq, x), d, hp.n_head, seq_len);
        auto * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.wk, x), d, hp.n_kv_head, seq_len);
        auto * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.wv, x), d, hp.n_kv_head, seq_len);
        q = ggml_permute(ctx, rope(norm(q, layer.q_norm)), 0, 2, 1, 3);
        k = ggml_permute(ctx, rope(norm(k, layer.k_norm)), 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        // Flash attention already returns [head_dim, n_head, seq_len].
        auto * attn = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / std::sqrt(float(d)), 0, 0);
        attn = ggml_reshape_2d(ctx, attn, d * hp.n_head, seq_len);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, layer.wo, attn), cur);

        x = norm(cur, layer.ffn_norm);
        auto * gate = ggml_silu(ctx, ggml_mul_mat(ctx, layer.w_gate, x));
        auto * up = ggml_mul_mat(ctx, layer.w_up, x);
        auto * ffn = ggml_mul_mat(ctx, layer.w_down, ggml_mul(ctx, gate, up));
        cur = ggml_add(ctx, ffn, cur);
    }

    cur = ggml_view_2d(ctx, cur, hp.hidden_size, n_target, cur->nb[1], (seq_len - n_target) * cur->nb[1]);
    auto * logits = ggml_mul_mat(ctx, model.audio_head, norm(cur, model.output_norm));
    ggml_set_output(logits);
    return logits;
}

// Build both guidance branches once and share the target embeddings. Separate
// lengths avoid padding, quadratic attention masks and strided batch reshapes.
struct decode_graph {
    ggml_context_ptr metadata;
    ggml_gallocr_ptr allocator;
    ggml_cgraph * graph;
    ggml_tensor * text_ids;
    ggml_tensor * audio_ids;
    ggml_tensor * positions;
    ggml_tensor * conditional;
    ggml_tensor * unconditional = nullptr;

    decode_graph(ggml_backend_t backend, const omnivoice_model & model,
            int n_text, int n_ref, int n_target, bool guidance) {
        const auto & hp = model.hparams;
        const int n_audio = n_ref + n_target;
        const int seq_len = n_text + n_audio;
        const size_t nodes = 128 + 128 * hp.n_layer;
        const size_t bytes = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
        metadata.reset(ggml_init({bytes, nullptr, true}));
        auto * ctx = metadata.get();
        if (!ctx) throw std::runtime_error("cannot allocate graph metadata");
        graph = ggml_new_graph_custom(ctx, nodes, false);

        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
        text_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_text);
        audio_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_audio, hp.num_audio_codebook);
        ggml_set_input(positions);
        ggml_set_input(text_ids);
        ggml_set_input(audio_ids);

        auto * text = ggml_get_rows(ctx, model.tok_embd, text_ids);
        ggml_tensor * audio = nullptr;
        for (int c = 0; c < hp.num_audio_codebook; ++c) {
            auto * ids = ggml_view_1d(ctx, audio_ids, n_audio, c * audio_ids->nb[1]);
            auto * rows = ggml_get_rows(ctx, model.audio_embd, ids);
            audio = audio ? ggml_add(ctx, audio, rows) : rows;
        }

        conditional = forward(ctx, model, ggml_concat(ctx, text, audio, 1), positions, n_target);
        ggml_build_forward_expand(graph, conditional);
        if (guidance) {
            auto * target = ggml_view_2d(ctx, audio, hp.hidden_size, n_target, audio->nb[1], n_ref * audio->nb[1]);
            auto * pos = ggml_view_1d(ctx, positions, n_target, 0);
            unconditional = forward(ctx, model, target, pos, n_target);
            ggml_build_forward_expand(graph, unconditional);
        }

        allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        allocate_graph(backend, allocator.get(), graph);
    }
};

// ---------------------------------------------------------------------------
// Iterative masked decoding
// ---------------------------------------------------------------------------

static std::vector<int> compute_schedule(int total, int steps, double shift) {
    std::vector<int> schedule;
    int remaining = total;
    double previous = 0;
    for (int i = 1; i <= steps && remaining > 0; ++i) {
        double t = shift * i / (steps - i + shift * i);
        int count = i == steps ? remaining : std::min(remaining, (int)std::ceil(total * (t - previous)));
        schedule.push_back(count);
        remaining -= count;
        previous = t;
    }
    return schedule;
}

static float gumbel_noise(std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(1e-10f, 1.0f);
    return -std::log(-std::log(dist(rng)));
}

static int sample_class(const std::vector<float> & logits, std::vector<int> & ids,
        float temperature, std::mt19937 & rng) {
    // Match OmniVoice's top 10% filter followed by Gumbel sampling.
    int k = (int(logits.size()) + 9) / 10;
    std::iota(ids.begin(), ids.end(), 0);
    std::nth_element(ids.begin(), ids.begin() + k, ids.end(),
            [&](int a, int b) { return logits[a] > logits[b]; });
    int best = ids[0];
    double best_score = -INFINITY;
    for (int i = 0; i < k; ++i) {
        double score = logits[ids[i]] + double(temperature) * gumbel_noise(rng);
        if (score > best_score) {
            best = ids[i];
            best_score = score;
        }
    }
    return best;
}

static std::vector<int32_t> decode_iterative(omnivoice_context & ctx,
        const std::vector<int32_t> & text, const int32_t * ref, int n_ref, int n_target,
        const omnivoice_params & params) {
    const auto & hp = ctx.model.hparams;
    const int C = hp.num_audio_codebook;
    const int V = hp.audio_vocab_size;
    const int n_audio = n_ref + n_target;
    const int total = C * n_target;
    decode_graph graph(ctx.backend, ctx.model, (int)text.size(), n_ref, n_target, params.guidance_scale != 0);
    if (ggml_backend_is_cpu(ctx.backend)) ggml_backend_cpu_set_n_threads(ctx.backend, params.n_threads);

    std::vector<float> cond_buffer, uncond_buffer;
    auto read_logits = [](ggml_tensor * tensor, std::vector<float> & buffer) -> const float * {
        if (!tensor) return nullptr;
        if (ggml_backend_buffer_is_host(tensor->buffer)) return static_cast<const float *>(tensor->data);
        buffer.resize(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, buffer.data(), 0, ggml_nbytes(tensor));
        return buffer.data();
    };

    std::vector<int32_t> tokens(total, hp.audio_mask_id);
    std::vector<int32_t> predicted(total);
    std::vector<int32_t> audio(C * n_audio);
    std::vector<int32_t> positions(text.size() + n_audio);
    std::iota(positions.begin(), positions.end(), 0);
    for (int c = 0; c < C; ++c) {
        for (int t = 0; t < n_ref; ++t) {
            audio[c * n_audio + t] = c * V + ref[c * n_ref + t];
        }
    }

    std::mt19937 rng(42);
    std::vector<float> logits(V);
    std::vector<int> classes(V);
    std::vector<double> scores(total);
    std::vector<int> masked(total);
    std::iota(masked.begin(), masked.end(), 0);
    for (int k : compute_schedule(total, params.num_step, params.t_shift)) {
        if (!k) continue;
        for (int c = 0; c < C; ++c) {
            for (int t = 0; t < n_target; ++t) {
                audio[c * n_audio + n_ref + t] = c * V + tokens[c * n_target + t];
            }
        }
        ggml_backend_tensor_set(graph.text_ids, text.data(), 0, ggml_nbytes(graph.text_ids));
        ggml_backend_tensor_set(graph.audio_ids, audio.data(), 0, ggml_nbytes(graph.audio_ids));
        ggml_backend_tensor_set(graph.positions, positions.data(), 0, ggml_nbytes(graph.positions));
        auto status = ggml_backend_graph_compute(ctx.backend, graph.graph);
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error(ggml_status_to_string(status));
        const auto * conditional = read_logits(graph.conditional, cond_buffer);
        const auto * unconditional = read_logits(graph.unconditional, uncond_buffer);

        for (int i : masked) {
            const int c = i / n_target;
            const int t = i % n_target;
            // ggml output is contiguous [V, C, T] with V varying fastest.
            size_t offset = (size_t(t) * C + c) * V;
            const auto * cond = conditional + offset;
            const auto * uncond = unconditional ? unconditional + offset : nullptr;
            for (int v = 0; v < V; ++v) {
                // Log-softmax offsets cancel in the final normalization.
                logits[v] = cond[v] + (uncond ? params.guidance_scale * (cond[v] - uncond[v]) : 0);
                if (!std::isfinite(logits[v])) throw std::runtime_error("non-finite audio logits");
            }
            float maximum = *std::max_element(logits.begin(), logits.end());
            float sum = 0;
            for (float value : logits) sum += std::exp(value - maximum);
            logits[hp.audio_mask_id] = -INFINITY;
            int best = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            predicted[i] = params.class_temperature > 0
                    ? sample_class(logits, classes, params.class_temperature, rng) : best;
            scores[i] = double(logits[best]) - maximum - std::log(sum) - c * double(params.layer_penalty_factor);
            if (params.position_temperature > 0) {
                scores[i] += double(params.position_temperature) * gumbel_noise(rng);
            }
        }

        std::partial_sort(masked.begin(), masked.begin() + k, masked.end(),
                [&](int a, int b) { return scores[a] > scores[b]; });
        for (int j = 0; j < k; ++j) tokens[masked[j]] = predicted[masked[j]];
        masked.erase(masked.begin(), masked.begin() + k);
    }
    return tokens;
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

static constexpr int max_sequence = 40960; // Qwen3 max_position_embeddings
static constexpr int frames_per_second = higgs_codec::sample_rate / higgs_codec::hop;

struct omnivoice_context * omnivoice_init_from_file(const char * path_model, int n_threads) {
    return omnivoice_init_from_file_with_backend(path_model, n_threads, OMNIVOICE_BACKEND_AUTO);
}

struct omnivoice_context * omnivoice_init_from_file_with_backend(
        const char * path_model, int n_threads, omnivoice_backend backend) {
    if (!path_model || n_threads < 1 || n_threads > GGML_MAX_N_THREADS) return nullptr;
    if (backend < OMNIVOICE_BACKEND_CPU || backend > OMNIVOICE_BACKEND_VULKAN) return nullptr;
    try {
        auto ctx = std::make_unique<omnivoice_context>();
        omnivoice_model_load(path_model, *ctx, backend);
        if (ggml_backend_is_cpu(ctx->backend)) ggml_backend_cpu_set_n_threads(ctx->backend, n_threads);
        return ctx.release();
    } catch (const std::exception & e) {
        fprintf(stderr, "omnivoice: cannot load '%s': %s\n", path_model, e.what());
        return nullptr;
    }
}

void omnivoice_free(struct omnivoice_context * ctx) {
    delete ctx;
}

int omnivoice_tokenize(struct omnivoice_context * ctx, const char * text, int32_t * tokens, int n_max_tokens) {
    if (!ctx || !text || n_max_tokens < 0 || (!tokens && n_max_tokens)) return -1;
    try {
        auto result = ctx->vocab.tokenize(text);
        int n = (int)std::min(result.size(), size_t(n_max_tokens));
        if (n) std::copy_n(result.begin(), n, tokens);
        return n;
    } catch (const std::exception & e) {
        fprintf(stderr, "omnivoice: tokenization failed: %s\n", e.what());
        return -1;
    }
}

static bool valid_shape(int codebooks, int frames) {
    return codebooks > 0 && codebooks <= OMNIVOICE_MAX_CODEBOOKS && frames > 0 && frames <= max_sequence;
}

bool omnivoice_has_encoder(const struct omnivoice_context * ctx) {
    return ctx && ctx->model.codec && ctx->model.codec->has_encoder();
}

int omnivoice_encode_audio(struct omnivoice_context * ctx, const float * samples, int n_samples,
        int sample_rate, int32_t ** tokens, int * n_codebooks, int * n_frames) {
    if (!tokens || !n_codebooks || !n_frames) return -1;
    *tokens = nullptr;
    *n_codebooks = *n_frames = 0;
    if (!omnivoice_has_encoder(ctx) || !samples || sample_rate < 1000 || sample_rate > 384000 ||
            n_samples < 1 || n_samples > max_reference_seconds * sample_rate) return -1;
    try {
        for (int i = 0; i < n_samples; ++i) {
            if (!std::isfinite(samples[i])) throw std::runtime_error("non-finite reference audio");
        }
        auto pcm = resample_mono(samples, n_samples, sample_rate, higgs_codec::sample_rate);
        int frames = int(pcm.size() / higgs_codec::hop);
        if (frames < 1) throw std::runtime_error("reference audio is shorter than one 40 ms frame");
        std::unique_ptr<int32_t, decltype(&free)> data(
            static_cast<int32_t *>(malloc(higgs_codec::codebooks * frames * sizeof(int32_t))), free);
        if (!data) return -1;
        ctx->model.codec->encode(ctx->backend, pcm.data(), frames, data.get());
        *tokens = data.release();
        *n_codebooks = higgs_codec::codebooks;
        *n_frames = frames;
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "omnivoice: audio encoding failed: %s\n", e.what());
        return -1;
    }
}

int omnivoice_encode_wav(struct omnivoice_context * ctx, const char * path,
        int32_t ** tokens, int * n_codebooks, int * n_frames) {
    if (!tokens || !n_codebooks || !n_frames) return -1;
    *tokens = nullptr;
    *n_codebooks = *n_frames = 0;
    if (!omnivoice_has_encoder(ctx) || !path) return -1;
    try {
        int rate = 0;
        auto samples = read_wav_mono(path, rate);
        return omnivoice_encode_audio(ctx, samples.data(), int(samples.size()), rate, tokens, n_codebooks, n_frames);
    } catch (const std::exception & e) {
        fprintf(stderr, "omnivoice: cannot read '%s': %s\n", path, e.what());
        return -1;
    }
}

int omnivoice_load_ref_tokens(const char * path, int32_t ** tokens, int * n_codebooks, int * n_frames) {
    if (!tokens || !n_codebooks || !n_frames) return -1;
    *tokens = nullptr;
    *n_codebooks = *n_frames = 0;
    if (!path) return -1;
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto length = input.tellg();
    input.seekg(0);
    int32_t C, T;
    if (!input.read(reinterpret_cast<char *>(&C), sizeof(C)) ||
            !input.read(reinterpret_cast<char *>(&T), sizeof(T)) || !valid_shape(C, T)) return -1;
    size_t bytes = size_t(C) * T * sizeof(int32_t);
    if (length != std::streamoff(2 * sizeof(int32_t) + bytes)) return -1;
    auto * data = static_cast<int32_t *>(malloc(bytes));
    if (!data || !input.read(reinterpret_cast<char *>(data), bytes)) {
        free(data);
        return -1;
    }
    *tokens = data;
    *n_codebooks = C;
    *n_frames = T;
    return 0;
}

void omnivoice_free_ref_tokens(int32_t * tokens) {
    free(tokens);
}

int omnivoice_save_tokens(const char * path, const int32_t * tokens, int n_codebooks, int n_frames) {
    if (!path || !tokens || !valid_shape(n_codebooks, n_frames)) return -1;
    std::ofstream output(path, std::ios::binary);
    int32_t header[] = {n_codebooks, n_frames};
    output.write(reinterpret_cast<const char *>(header), sizeof(header));
    output.write(reinterpret_cast<const char *>(tokens), size_t(n_codebooks) * n_frames * sizeof(int32_t));
    output.close();
    return output ? 0 : -1;
}

static bool valid_params(const omnivoice_params & p) {
    return p.num_step > 0 && p.n_threads > 0 && p.n_threads <= GGML_MAX_N_THREADS &&
           std::isfinite(p.guidance_scale) && std::isfinite(p.layer_penalty_factor) &&
           std::isfinite(p.position_temperature) && p.position_temperature >= 0 &&
           std::isfinite(p.class_temperature) && p.class_temperature >= 0 &&
           std::isfinite(p.t_shift) && p.t_shift > 0 && std::isfinite(p.speed) && p.speed > 0 &&
           std::isfinite(p.duration) && p.duration >= 0;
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
    if (!out_tokens || !out_n_codebooks || !out_n_frames) return -1;
    *out_tokens = nullptr;
    *out_n_codebooks = *out_n_frames = 0;
    if (!ctx || !text || !*text || !valid_params(params)) return -1;
    const auto & hp = ctx->model.hparams;
    const int C = hp.num_audio_codebook;
    if (ref_tokens) {
        if (ref_n_codebooks != C || !valid_shape(C, ref_n_frames)) return -1;
        for (int i = 0; i < C * ref_n_frames; ++i) {
            int id = ref_tokens[i];
            if (id < 0 || id >= hp.audio_vocab_size || id == hp.audio_mask_id) return -1;
        }
    } else if (ref_n_codebooks || ref_n_frames) {
        return -1;
    }

    try {
        std::string style = params.denoise && ref_tokens ? "<|denoise|>" : "";
        style += "<|lang_start|>";
        style += language && *language ? language : "None";
        style += "<|lang_end|><|instruct_start|>";
        style += instruct && *instruct ? instruct : "None";
        style += "<|instruct_end|>";
        auto prompt = ctx->vocab.tokenize(style);

        std::string transcript = ref_text ? ref_text : "";
        auto combined = combine_text(text, transcript);
        if (combined.empty()) return -1;
        auto words = ctx->vocab.tokenize("<|text_start|>" + combined + "<|text_end|>");
        prompt.insert(prompt.end(), words.begin(), words.end());
        // A decimal duration such as 4.2 s can land one float below its
        // exact 105-frame boundary. Preserve truncation for partial frames.
        double frames = params.duration > 0
                ? std::max(1.0f, std::nextafter(params.duration * frames_per_second, INFINITY))
                : estimate_frames(text, transcript, ref_n_frames, params.speed);
        frames = std::floor(frames);
        if (prompt.empty() || frames > max_sequence || prompt.size() + ref_n_frames + (int)frames > max_sequence) {
            throw std::runtime_error("invalid or excessive sequence length");
        }

        auto generated = decode_iterative(*ctx, prompt, ref_tokens, ref_n_frames, (int)frames, params);
        size_t bytes = generated.size() * sizeof(int32_t);
        *out_tokens = static_cast<int32_t *>(malloc(bytes));
        if (!*out_tokens) return -1;
        memcpy(*out_tokens, generated.data(), bytes);
        *out_n_codebooks = C;
        *out_n_frames = (int)frames;
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "omnivoice: generation failed: %s\n", e.what());
        return -1;
    }
}

bool omnivoice_has_decoder(const struct omnivoice_context * ctx) {
    return ctx && ctx->model.codec;
}

int omnivoice_decode_audio(struct omnivoice_context * ctx, const int32_t * tokens,
        int n_codebooks, int n_frames, float ** out_samples, int * out_n_samples) {
    if (!out_samples || !out_n_samples) return -1;
    *out_samples = nullptr;
    *out_n_samples = 0;
    if (!omnivoice_has_decoder(ctx) || !tokens || n_codebooks != higgs_codec::codebooks ||
            !valid_shape(n_codebooks, n_frames)) return -1;
    for (int i = 0; i < n_codebooks * n_frames; ++i) {
        if (tokens[i] < 0 || tokens[i] >= higgs_codec::vocabulary) return -1;
    }
    try {
        int n = n_frames * higgs_codec::hop;
        auto pcm = std::make_unique<float[]>(n);
        ctx->model.codec->decode(ctx->backend, tokens, n_frames, pcm.get());
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(pcm[i])) throw std::runtime_error("non-finite decoded audio");
        }
        *out_samples = pcm.release();
        *out_n_samples = n;
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "omnivoice: audio decoding failed: %s\n", e.what());
        return -1;
    }
}

void omnivoice_free_audio(float * samples) {
    delete[] samples;
}

int omnivoice_get_sample_rate(struct omnivoice_context *) {
    return higgs_codec::sample_rate;
}

const char * omnivoice_backend_name(const struct omnivoice_context * ctx) {
    return ctx ? ggml_backend_name(ctx->backend) : nullptr;
}

const char * omnivoice_print_system_info(void) {
    static const std::string info = std::string("ggml ") + ggml_version();
    return info.c_str();
}
