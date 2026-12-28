#pragma once

#include "ggml-backend.h"

#include <array>
#include <functional>
#include <optional>
#include <string>

// Higgs Audio V2. Tensors belong to the parent model's weight context.
struct higgs_codec {
    static constexpr int codebooks = 8;
    static constexpr int vocabulary = 1024;
    static constexpr int sample_rate = 24000;
    static constexpr int hop = 960;
    static constexpr int frames_per_second = sample_rate / hop;

    using weight_loader = std::function<ggml_tensor *(const std::string &, int, int)>;
    higgs_codec(const weight_loader & load, int channels, bool with_encoder);
    bool has_encoder() const { return enc.has_value(); }

    void encode(ggml_backend_t backend, const float * pcm, int frames, int32_t * codes) const;
    void decode(ggml_backend_t backend, const int32_t * codes, int frames, float * pcm) const;

private:
    struct layer {
        ggml_tensor * weight;
        ggml_tensor * bias;
    };
    struct quantizer {
        ggml_tensor * embedding;
        layer projection;
    };
    struct unit {
        ggml_tensor * alpha1;
        layer conv1;
        ggml_tensor * alpha2;
        layer conv2;
    };
    struct block {
        ggml_tensor * alpha;
        layer resample;
        std::array<unit, 3> residuals;
    };

    static constexpr std::array<int, 5> strides = {8, 5, 4, 2, 3};
    std::array<quantizer, codebooks> quantizers;
    layer fc2;
    layer input;
    std::array<block, strides.size()> blocks;
    ggml_tensor * alpha;
    layer output;

    struct hubert_layer {
        layer q, k, v, out;
        layer norm, expand, contract, final_norm;
    };
    struct semantic_block {
        struct residual {
            layer conv1, conv2;
        };
        std::array<residual, 2> units;
        layer conv;
    };
    struct encoder {
        layer input, output;
        std::array<block, strides.size()> blocks;
        ggml_tensor * alpha;
        std::array<layer, 7> features;
        layer group_norm, feature_norm, projection, position, norm;
        std::array<hubert_layer, 12> layers;
        layer semantic_input;
        std::array<semantic_block, 2> semantic_blocks;
        layer fusion;
        std::array<layer, codebooks> project_in;
    };
    std::optional<encoder> enc;

    struct ops {
        ggml_context * ctx;
        ggml_tensor * linear(ggml_tensor * x, const layer & l) const;
        ggml_tensor * snake(ggml_tensor * x, ggml_tensor * alpha) const;
        ggml_tensor * conv(ggml_tensor * x, const layer & l, int stride, int pad, int dilation = 1) const;
        ggml_tensor * residuals(ggml_tensor * x, const block & b) const;
    };

    void load_encoder(const weight_loader & load);
    static void load_residuals(block & b, const weight_loader & load, const std::string & prefix, int channels);
    ggml_tensor * acoustic(ggml_context * ctx, ggml_tensor * pcm) const;
    ggml_tensor * semantic(ggml_context * ctx, ggml_tensor * pcm) const;
    ggml_tensor * forward(ggml_context * ctx, ggml_tensor * ids) const;
};
