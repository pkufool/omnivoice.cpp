#include "higgs.h"
#include "audio.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

void higgs_codec::load_encoder(const weight_loader & load) {
    auto & e = enc.emplace();
    const std::string root = "higgs.encoder.";
    auto affine = [&](const std::string & name, int in, int out, bool bias = true) -> layer {
        return {load(root + name + ".weight", in, out), bias ? load(root + name + ".bias", out ? out : in, 0) : nullptr};
    };
    int channels = 64;
    e.input = affine("acoustic_encoder.conv1", 7, channels);
    for (size_t i = 0; i < e.blocks.size(); ++i) {
        auto prefix = "acoustic_encoder.block." + std::to_string(i) + ".";
        auto & b = e.blocks[i];
        load_residuals(b, load, root + prefix, channels);
        b.alpha = load(root + prefix + "snake1.alpha", channels, 0);
        b.resample = affine(prefix + "conv1", 2 * strides[i] * channels, 2 * channels);
        channels *= 2;
    }
    e.alpha = load(root + "acoustic_encoder.snake1.alpha", channels, 0);
    e.output = affine("acoustic_encoder.conv2", 3 * channels, 256);

    constexpr int kernels[] = {10, 3, 3, 3, 3, 2, 2};
    for (size_t i = 0; i < e.features.size(); ++i) {
        auto prefix = "semantic_model.feature_extractor.conv_layers." + std::to_string(i) + ".";
        e.features[i] = affine(prefix + "conv", (i ? 512 : 1) * kernels[i], 512, false);
        if (!i) e.group_norm = affine(prefix + "layer_norm", 512, 0);
    }
    e.feature_norm = affine("semantic_model.feature_projection.layer_norm", 512, 0);
    e.projection = affine("semantic_model.feature_projection.projection", 512, 768);
    e.position = affine("semantic_model.encoder.pos_conv_embed.conv", 48 * 128, 768);
    e.norm = affine("semantic_model.encoder.layer_norm", 768, 0);
    for (size_t i = 0; i < e.layers.size(); ++i) {
        auto prefix = "semantic_model.encoder.layers." + std::to_string(i) + ".";
        auto & l = e.layers[i];
        l.q = affine(prefix + "attention.q_proj", 768, 768);
        l.k = affine(prefix + "attention.k_proj", 768, 768);
        l.v = affine(prefix + "attention.v_proj", 768, 768);
        l.out = affine(prefix + "attention.out_proj", 768, 768);
        l.norm = affine(prefix + "layer_norm", 768, 0);
        l.expand = affine(prefix + "feed_forward.intermediate_dense", 768, 3072);
        l.contract = affine(prefix + "feed_forward.output_dense", 3072, 768);
        l.final_norm = affine(prefix + "final_layer_norm", 768, 0);
    }
    e.semantic_input = affine("encoder_semantic.conv", 3 * 768, 768, false);
    for (size_t i = 0; i < e.semantic_blocks.size(); ++i) {
        auto prefix = "encoder_semantic.conv_blocks." + std::to_string(i) + ".";
        auto & b = e.semantic_blocks[i];
        for (size_t j = 0; j < b.units.size(); ++j) {
            auto name = prefix + "res_units." + std::to_string(j) + ".";
            b.units[j].conv1 = affine(name + "conv1", 3 * 768, 768, false);
            b.units[j].conv2 = affine(name + "conv2", 768, 768, false);
        }
        b.conv = affine(prefix + "conv", 3 * 768, 768);
    }
    e.fusion = affine("fc", 1024, 1024);
    for (int i = 0; i < codebooks; ++i) {
        e.project_in[i] = affine("quantizer.quantizers." + std::to_string(i) + ".project_in", 1024, 64);
    }
}

ggml_tensor * higgs_codec::acoustic(ggml_context * ctx, ggml_tensor * pcm) const {
    ops op{ctx};
    auto * x = op.conv(pcm, enc->input, 1, 3);
    for (size_t i = 0; i < enc->blocks.size(); ++i) {
        const auto & b = enc->blocks[i];
        x = op.snake(op.residuals(x, b), b.alpha);
        x = op.conv(x, b.resample, strides[i], (strides[i] + 1) / 2);
    }
    return op.conv(op.snake(x, enc->alpha), enc->output, 1, 1);
}

ggml_tensor * higgs_codec::semantic(ggml_context * ctx, ggml_tensor * pcm) const {
    ops op{ctx};
    auto norm = [&](ggml_tensor * x, const layer & n) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), n.weight), n.bias);
    };
    // HuBERT sees 160 samples of padding on either side at 16 kHz.
    auto * x = ggml_pad_ext(ctx, pcm, 0, 0, 160, 160, 0, 0, 0, 0);
    for (size_t i = 0; i < enc->features.size(); ++i) {
        x = op.conv(x, enc->features[i], i == 0 ? 5 : 2, 0);
        if (i == 0) {
            // One group per channel, normalized over the full time axis.
            x = ggml_norm(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), 1e-5f);
            x = ggml_cont(ctx, ggml_transpose(ctx, x));
            x = ggml_add(ctx, ggml_mul(ctx, x, enc->group_norm.weight), enc->group_norm.bias);
        }
        x = ggml_gelu_erf(ctx, x);
    }
    x = op.linear(norm(x, enc->feature_norm), enc->projection);
    const int64_t length = x->ne[1];

    // Grouped positional convolution, dropping the extra rightmost sample
    // produced by symmetric padding with an even kernel.
    ggml_tensor * position = nullptr;
    auto * w = enc->position.weight;
    for (int c = 0; c < 768; c += 48) {
        auto * group = ggml_view_2d(ctx, x, 48, length, x->nb[1], c * x->nb[0]);
        auto * weight = ggml_view_2d(ctx, w, w->ne[0], 48, w->nb[1], c * w->nb[1]);
        auto * y = op.conv(group, {weight, nullptr}, 1, 64);
        y = ggml_view_2d(ctx, y, 48, length, y->nb[1], 0);
        position = position ? ggml_concat(ctx, position, y, 0) : y;
    }
    position = ggml_gelu_erf(ctx, ggml_add(ctx, position, enc->position.bias));
    x = norm(ggml_add(ctx, x, position), enc->norm);

    // Post-norm transformer. The codec averages the input and all 12 layer
    // outputs, then takes every other time step to match the DAC frame rate.
    auto * sum = x;
    for (const auto & l : enc->layers) {
        auto heads = [&](const layer & projection) {
            auto * y = ggml_reshape_3d(ctx, op.linear(x, projection), 64, 12, length);
            return ggml_permute(ctx, y, 0, 2, 1, 3);
        };
        auto * att = ggml_flash_attn_ext(ctx, heads(l.q), heads(l.k), heads(l.v), nullptr, 0.125f, 0, 0);
        auto * y = op.linear(ggml_reshape_2d(ctx, att, 768, length), l.out);
        x = norm(ggml_add(ctx, x, y), l.norm);
        y = op.linear(ggml_gelu_erf(ctx, op.linear(x, l.expand)), l.contract);
        x = norm(ggml_add(ctx, x, y), l.final_norm);
        sum = ggml_add(ctx, sum, x);
    }
    x = ggml_scale(ctx, sum, 1.0f / (1 + enc->layers.size()));
    x = ggml_view_2d(ctx, x, 768, length / 2, x->nb[1] * 2, 0);
    x = op.conv(x, enc->semantic_input, 1, 1);
    for (const auto & b : enc->semantic_blocks) {
        for (const auto & u : b.units) {
            auto * y = op.conv(ggml_elu(ctx, x), u.conv1, 1, 1);
            x = ggml_add(ctx, x, op.linear(ggml_elu(ctx, y), u.conv2));
        }
        x = op.conv(x, b.conv, 1, 1);
    }
    return x;
}

namespace {
struct encoder_graph {
    static constexpr size_t nodes = 2048;
    ggml_context_ptr meta;
    ggml_cgraph * graph;
    ggml_gallocr_ptr alloc;

    encoder_graph() {
        auto bytes = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
        meta.reset(ggml_init({bytes, nullptr, true}));
        alloc.reset(ggml_gallocr_new(ggml_backend_cpu_buffer_type()));
        if (!meta || !alloc) throw std::runtime_error("cannot initialize encoder graph");
        graph = ggml_new_graph_custom(meta.get(), nodes, false);
    }

    void output(ggml_tensor * tensor) {
        ggml_set_output(tensor);
        ggml_build_forward_expand(graph, tensor);
    }

    void run(ggml_backend_t backend, ggml_tensor * input, const float * audio,
            ggml_tensor * features = nullptr, const float * values = nullptr) {
        ggml_set_input(input);
        if (features) ggml_set_input(features);
        if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) throw std::runtime_error("cannot allocate encoder buffers");
        ggml_backend_tensor_set(input, audio, 0, ggml_nbytes(input));
        if (features) ggml_backend_tensor_set(features, values, 0, ggml_nbytes(features));
        auto status = ggml_backend_graph_compute(backend, graph);
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error(ggml_status_to_string(status));
    }
};
} // namespace

void higgs_codec::encode(ggml_backend_t backend, const float * pcm, int frames, int32_t * codes) const {
    // Only DAC is local. Each stage adds 39 residual samples per side
    // plus its strided kernel. Allow 25 frames of context per side after
    // accounting for all five strides. HuBERT sees the complete utterance.
    constexpr int chunk = 96;
    constexpr int context = 25;
    std::vector<float> features(frames * 256);
    for (int start = 0; start < frames; start += chunk) {
        int end = std::min(frames, start + chunk);
        int first = std::max(0, start - context);
        int count = std::min(frames, end + context) - first;
        encoder_graph g;
        auto * ctx = g.meta.get();
        auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, count * hop);
        auto * y = acoustic(ctx, input);
        g.output(y);
        g.run(backend, input, pcm + first * hop);
        ggml_backend_tensor_get(y, features.data() + start * 256, (start - first) * y->nb[1],
                                (end - start) * y->nb[1]);
    }

    auto speech = resample_mono(pcm, frames * hop, sample_rate, 16000);
    encoder_graph g;
    auto * ctx = g.meta.get();
    ops op{ctx};
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, speech.size());
    auto * dac = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, frames);
    auto * combined = ggml_concat(ctx, dac, semantic(ctx, input), 0);
    auto * residual = op.linear(combined, enc->fusion);
    std::array<ggml_tensor *, codebooks> ids;
    for (int i = 0; i < codebooks; ++i) {
        // Maximize 2 x.e - ||e||^2, omitting the constant -||x||^2.
        auto * x = op.linear(residual, enc->project_in[i]);
        auto * table = quantizers[i].embedding;
        auto * dot = ggml_scale(ctx, ggml_mul_mat(ctx, table, x), 2.0f);
        auto * norms = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, table)), vocabulary);
        ids[i] = ggml_argmax(ctx, ggml_sub(ctx, dot, norms));
        g.output(ids[i]);
        if (i + 1 < codebooks) {
            auto * vectors = ggml_get_rows(ctx, table, ids[i]);
            residual = ggml_sub(ctx, residual, op.linear(vectors, quantizers[i].projection));
        }
    }
    g.run(backend, input, speech.data(), dac, features.data());
    for (int i = 0; i < codebooks; ++i) {
        ggml_backend_tensor_get(ids[i], codes + i * frames, 0, frames * sizeof(int32_t));
    }
}
