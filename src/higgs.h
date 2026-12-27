#pragma once

#include "ggml-backend.h"

#include <array>
#include <functional>
#include <string>

// Higgs Audio V2 decoder. Tensors belong to the parent model's weight context.
struct higgs_decoder {
    static constexpr int codebooks = 8;
    static constexpr int vocabulary = 1024;
    static constexpr int sample_rate = 24000;
    static constexpr int hop = 960;

    using weight_loader = std::function<ggml_tensor *(const std::string &, int, int)>;
    higgs_decoder(const weight_loader & load, int channels);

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
        layer upsample;
        std::array<unit, 3> residuals;
    };

    static constexpr std::array<int, 5> strides = {8, 5, 4, 2, 3};
    std::array<quantizer, codebooks> quantizers;
    layer fc2;
    layer input;
    std::array<block, strides.size()> blocks;
    ggml_tensor * alpha;
    layer output;

    ggml_tensor * forward(ggml_context * ctx, ggml_tensor * ids) const;
};
