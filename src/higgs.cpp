#include "higgs.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <stdexcept>

higgs_codec::higgs_codec(const weight_loader & load, int channels, bool with_encoder) {
    if (channels < 32 || channels > 1024 || channels % 32 != 0) {
        throw std::runtime_error("invalid Higgs decoder width");
    }
    auto linear = [&](const std::string & name, int in, int out) -> layer {
        return {load(name + ".weight", in, out), load(name + ".bias", out, 0)};
    };
    for (int i = 0; i < codebooks; ++i) {
        auto prefix = "higgs.quantizer.quantizers." + std::to_string(i) + ".";
        quantizers[i].embedding = load(prefix + "codebook.embed", 64, vocabulary);
        quantizers[i].projection = linear(prefix + "project_out", 64, 1024);
    }
    fc2 = linear("higgs.fc2", 1024, 256);
    input = linear("higgs.acoustic_decoder.conv1", 7 * 256, channels);
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto prefix = "higgs.acoustic_decoder.block." + std::to_string(i) + ".";
        auto & b = blocks[i];
        b.alpha = load(prefix + "snake1.alpha", channels, 0);
        int out = channels / 2;
        b.resample.weight = load(prefix + "conv_t1.weight", channels, 2 * strides[i] * out);
        b.resample.bias = load(prefix + "conv_t1.bias", out, 0);
        load_residuals(b, load, prefix, out);
        channels = out;
    }
    alpha = load("higgs.acoustic_decoder.snake1.alpha", channels, 0);
    output = linear("higgs.acoustic_decoder.conv2", 7 * channels, 1);
    if (with_encoder) load_encoder(load);
}

void higgs_codec::load_residuals(block & b, const weight_loader & load, const std::string & prefix, int channels) {
    for (size_t j = 0; j < b.residuals.size(); ++j) {
        auto name = prefix + "res_unit" + std::to_string(j + 1) + ".";
        auto & u = b.residuals[j];
        u.alpha1 = load(name + "snake1.alpha", channels, 0);
        u.conv1 = {load(name + "conv1.weight", 7 * channels, channels), load(name + "conv1.bias", channels, 0)};
        u.alpha2 = load(name + "snake2.alpha", channels, 0);
        u.conv2 = {load(name + "conv2.weight", channels, channels), load(name + "conv2.bias", channels, 0)};
    }
}

// Activations are [channels, time] in ggml order, so channel-wise parameters
// broadcast directly over time. Matmul outputs and biases stay in F32.
ggml_tensor * higgs_codec::ops::linear(ggml_tensor * x, const layer & l) const {
    auto * y = ggml_mul_mat(ctx, l.weight, x);
    return l.bias ? ggml_add(ctx, y, l.bias) : y;
}

ggml_tensor * higgs_codec::ops::snake(ggml_tensor * x, ggml_tensor * a) const {
    auto * sine = ggml_sin(ctx, ggml_mul(ctx, x, a));
    auto * divisor = ggml_scale_bias(ctx, a, 1.0f, 1e-9f);
    return ggml_add(ctx, x, ggml_div(ctx, ggml_sqr(ctx, sine), divisor));
}

ggml_tensor * higgs_codec::ops::conv(ggml_tensor * x, const layer & l, int stride, int pad, int dilation) const {
    int64_t width = l.weight->ne[0] / x->ne[0];
    // im2col needs only the kernel shape. A Q8_0 row cannot be reshaped
    // into individual taps when the kernel is shorter than a block.
    auto * kernel = ggml_is_quantized(l.weight->type)
        ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, x->ne[0])
        : ggml_reshape_3d(ctx, l.weight, width, x->ne[0], l.weight->ne[1]);
    auto * signal = ggml_cont(ctx, ggml_transpose(ctx, x));
    // ggml's CPU matmul now consumes F32 activations even for F16 weights.
    // Avoid narrowing the columns only to widen them into a second buffer.
    auto * columns = ggml_im2col(ctx, kernel, signal, stride, 0, pad, 0, dilation, 0, false, GGML_TYPE_F32);
    return linear(columns, l);
}

ggml_tensor * higgs_codec::ops::residuals(ggml_tensor * x, const block & b) const {
    int dilation = 1;
    for (const auto & u : b.residuals) {
        auto * y = conv(snake(x, u.alpha1), u.conv1, 1, 3 * dilation, dilation);
        y = linear(snake(y, u.alpha2), u.conv2);
        x = ggml_add(ctx, x, y);
        dilation *= 3;
    }
    return x;
}

ggml_tensor * higgs_codec::forward(ggml_context * ctx, ggml_tensor * ids) const {
    ops op{ctx};
    auto upsample = [&](ggml_tensor * x, const layer & l, int stride) {
        // ConvTranspose1d with kernel 2*stride. Project all kernel taps at
        // once, then add the two overlapping halves shifted by one input step.
        int64_t channels = l.bias->ne[0];
        int64_t half = channels * stride;
        auto * taps = ggml_mul_mat(ctx, l.weight, x);
        auto * left = ggml_view_2d(ctx, taps, half, x->ne[1], taps->nb[1], 0);
        auto * right = ggml_view_2d(ctx, taps, half, x->ne[1], taps->nb[1], half * sizeof(float));
        left = ggml_pad(ctx, left, 0, 1, 0, 0);
        right = ggml_pad_ext(ctx, right, 0, 0, 1, 0, 0, 0, 0, 0);
        auto * sum = ggml_add(ctx, left, right);
        // Padding ceil(stride/2) on the left and floor(stride/2) on the
        // right includes Higgs' extra output sample for odd strides.
        size_t row = channels * sizeof(float);
        auto * cropped = ggml_view_2d(ctx, sum, channels, x->ne[1] * stride, row, (stride + 1) / 2 * row);
        return ggml_add(ctx, cropped, l.bias);
    };

    ggml_tensor * x = nullptr;
    for (int i = 0; i < codebooks; ++i) {
        auto * indices = ggml_view_1d(ctx, ids, ids->ne[0], i * ids->nb[1]);
        auto * embedding = ggml_get_rows(ctx, quantizers[i].embedding, indices);
        auto * projected = op.linear(embedding, quantizers[i].projection);
        x = x ? ggml_add(ctx, x, projected) : projected;
    }
    x = op.conv(op.linear(x, fc2), input, 1, 3);
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto & b = blocks[i];
        x = upsample(op.snake(x, b.alpha), b.resample, strides[i]);
        x = op.residuals(x, b);
    }
    // Higgs removes the standard DAC decoder's final tanh.
    return op.conv(op.snake(x, alpha), output, 1, 3);
}

void higgs_codec::decode(ggml_backend_t backend, const int32_t * codes, int frames, float * pcm) const {
    // Bound the full-rate convolution workspace. Each block adds 3*(1+3+9)
    // samples of context on each side at its own rate. Propagating this back
    // through the five strides and the two outer convolutions needs <= 12 frames.
    constexpr int chunk = 96;
    constexpr int context = 12;
    constexpr size_t nodes = 1024;
    const size_t bytes = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
    ggml_gallocr_ptr allocator(ggml_gallocr_new(ggml_backend_cpu_buffer_type()));
    if (!allocator) throw std::runtime_error("cannot initialize Higgs allocator");
    for (int start = 0; start < frames; start += chunk) {
        int end = std::min(frames, start + chunk);
        int first = std::max(0, start - context);
        int count = std::min(frames, end + context) - first;
        ggml_context_ptr metadata(ggml_init({bytes, nullptr, true}));
        auto * ctx = metadata.get();
        if (!ctx) throw std::runtime_error("cannot allocate Higgs graph");
        auto * graph = ggml_new_graph_custom(ctx, nodes, false);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, count, codebooks);
        ggml_set_input(ids);
        auto * audio = forward(ctx, ids);
        ggml_set_output(audio);
        ggml_build_forward_expand(graph, audio);
        if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) {
            throw std::runtime_error("cannot allocate Higgs buffers");
        }
        for (int i = 0; i < codebooks; ++i) {
            ggml_backend_tensor_set(ids, codes + i * frames + first, i * ids->nb[1], count * sizeof(int32_t));
        }
        auto status = ggml_backend_graph_compute(backend, graph);
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error(ggml_status_to_string(status));
        ggml_backend_tensor_get(audio, pcm + start * hop, (start - first) * hop * sizeof(float),
                                (end - start) * hop * sizeof(float));
    }
}
