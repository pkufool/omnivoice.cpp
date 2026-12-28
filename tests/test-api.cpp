#include "omnivoice.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
        std::exit(1); \
    } \
} while (0)

static const char * model_path = "test-model.bin";
static const char * token_path = "test-tokens.bin";

// Tiny F32 checkpoint with GQA and a query projection twice the hidden width.
// All tests run without external weights, Python, or network access.
static void make_model(bool wrong_shape = false, bool omit_head = false, bool fp16 = false) {
    std::ofstream f(model_path, std::ios::binary);
    auto put = [&](int32_t n) { f.write(reinterpret_cast<const char *>(&n), 4); };
    auto value = [&](float n) { f.write(reinterpret_cast<const char *>(&n), 4); };
    auto string = [&](const std::string & s) { put((int)s.size()); f << s; };
    std::vector<std::string> vocab = {
        "N", "o", "n", "e", "h", "i", "Ġ", "hi", "Ġhi", "Ã", "©", "Ã©",
        "<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>",
        "<|instruct_end|>", "<|text_start|>", "<|text_end|>"
    };
    const int n = (int)vocab.size();
    put(0x6f6d6e69);
    for (int x : {n, 32, 4, 2, 1, 64, 21, 20, 2}) put(x);
    value(1000000);
    value(1e-6f);
    put(fp16);
    put(n);
    for (const auto & token : vocab) string(token);
    put(3);
    for (auto piece : {"h", "i", "Ġ", "hi", "Ã", "©"}) string(piece);

    std::mt19937 rng(7);
    auto weight = [&](const std::string & name, int width, int height = 0) {
        put(height ? 2 : 1);
        put((int)name.size());
        put(fp16 && height);
        put(width);
        if (height) put(height);
        f << name;
        for (int i = 0; i < width * std::max(height, 1); ++i) {
            float x = height ? (int(rng() % 201) - 100) / 512.0f : 1.0f;
            if (fp16 && height) {
                auto half = ggml_fp32_to_fp16(x);
                f.write(reinterpret_cast<const char *>(&half), sizeof(half));
            } else {
                value(x);
            }
        }
    };
    weight("llm.embed_tokens.weight", 32, n);
    weight("llm.norm.weight", 32);
    weight("audio_embeddings.weight", 32, 42);
    weight("llm.layers.0.input_layernorm.weight", 32);
    weight("llm.layers.0.self_attn.q_proj.weight", wrong_shape ? 64 : 32, wrong_shape ? 32 : 64);
    weight("llm.layers.0.self_attn.k_proj.weight", 32, 32);
    weight("llm.layers.0.self_attn.v_proj.weight", 32, 32);
    weight("llm.layers.0.self_attn.o_proj.weight", 64, 32);
    weight("llm.layers.0.self_attn.q_norm.weight", 16);
    weight("llm.layers.0.self_attn.k_norm.weight", 16);
    weight("llm.layers.0.post_attention_layernorm.weight", 32);
    weight("llm.layers.0.mlp.gate_proj.weight", 32, 64);
    weight("llm.layers.0.mlp.up_proj.weight", 32, 64);
    weight("llm.layers.0.mlp.down_proj.weight", 64, 32);
    if (!omit_head) weight("audio_heads.weight", 32, 42);
    f.close();
    CHECK(f);
}

int main() {
    make_model(true);
    CHECK(!omnivoice_init_from_file(model_path, 1));
    make_model(false, true);
    CHECK(!omnivoice_init_from_file(model_path, 1));
    make_model();

    // The exact prediction fixtures below are CPU reference results.
    auto * ctx = omnivoice_init_from_file_with_backend(model_path, 2, OMNIVOICE_BACKEND_CPU);
    CHECK(ctx && omnivoice_get_sample_rate(ctx) == 24000);
    CHECK(std::string(omnivoice_backend_name(ctx)) == "CPU");
    CHECK(!omnivoice_backend_name(nullptr));
    CHECK(!omnivoice_has_decoder(ctx));
    CHECK(!omnivoice_has_encoder(ctx));
    float * samples = nullptr;
    int n_samples = -1;
    int32_t codes[8] = {};
    CHECK(omnivoice_decode_audio(ctx, codes, 8, 1, &samples, &n_samples) != 0);
    CHECK(!samples && n_samples == 0);
    omnivoice_free_audio(samples);
    float invalid[] = {NAN};
    CHECK(omnivoice_save_wav(token_path, invalid, 1) != 0);
    int32_t ids[10];
    CHECK(omnivoice_tokenize(ctx, "<|text_start|>hi hi" "e\xcc\x81", ids, 10) == 4);
    CHECK(ids[0] == 17 && ids[1] == 7 && ids[2] == 8 && ids[3] == 11);
    CHECK(omnivoice_tokenize(ctx, "hi hi", ids, 1) == 1);
    CHECK(omnivoice_tokenize(ctx, "hi", nullptr, 1) < 0);

    auto params = omnivoice_default_params();
    params.n_threads = 2;
    params.num_step = 3;
    params.position_temperature = 0;
    params.duration = 0.2f;
    int32_t * out = nullptr;
    int C, T;
    CHECK(omnivoice_encode_wav(ctx, token_path, &out, &C, &T) != 0 && !out && !C && !T);
    CHECK(omnivoice_encode_audio(ctx, invalid, 1, 24000, &out, &C, &T) != 0 && !out && !C && !T);
    auto generate = [&](const int32_t * ref, int books, int frames) {
        return omnivoice_generate(ctx, "hi", nullptr, ref ? "hi" : nullptr, ref, books, frames,
                nullptr, params, &out, &C, &T);
    };

    int32_t reference[] = {3, 7, 9, 5};
    CHECK(generate(reference, 2, 2) == 0);
    CHECK(C == 2 && T == 5);
    // Greedy tokens from the Python OmniVoice reference on these weights.
    const int32_t expected[] = {17, 17, 17, 17, 17, 7, 7, 7, 7, 7};
    CHECK(std::equal(out, out + C * T, expected));
    CHECK(omnivoice_save_tokens(token_path, out, C, T) == 0);
    int32_t * loaded = nullptr;
    int c, t;
    CHECK(omnivoice_load_ref_tokens(token_path, &loaded, &c, &t) == 0);
    CHECK(c == C && t == T && std::equal(out, out + C * T, loaded));
    omnivoice_free_ref_tokens(loaded);
    omnivoice_free_ref_tokens(out);

    params.num_step = 7;
    params.duration = 1.32f;
    CHECK(generate(reference, 2, 2) == 0 && T == 33);
    const int32_t expected_long[] = {
        17,17,17,17,17,17,17,17,17,17,17,17,17,14,17,17,17,17,14,14,14,17,17,17,14,14,14,17,17,17,17,17,17,
         8, 1, 1, 1,18,18,18,18, 9,18,18,18,18, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,17,17,17, 7, 7, 3,19,19, 0,
    };
    CHECK(std::equal(out, out + C * T, expected_long));
    omnivoice_free_ref_tokens(out);

    CHECK(generate(reference, 1, 2) != 0 && !out && !C && !T);
    reference[0] = 20;
    CHECK(generate(reference, 2, 2) != 0);
    CHECK(generate(nullptr, 2, 2) != 0);
    params.num_step = 0;
    CHECK(generate(nullptr, 0, 0) != 0);
    params.num_step = 32;
    params.duration = INFINITY;
    CHECK(generate(nullptr, 0, 0) != 0);
    params.duration = 0.001f;
    params.guidance_scale = 0;
    params.class_temperature = 1;
    CHECK(generate(nullptr, 0, 0) == 0 && T == 1 && out[0] < 20 && out[1] < 20);
    omnivoice_free_ref_tokens(out);
    params.duration = 4.2f;
    params.num_step = 1;
    CHECK(generate(nullptr, 0, 0) == 0 && T == 105);
    omnivoice_free_ref_tokens(out);
    params.duration = 0;
    params.speed = 2;
    CHECK(generate(nullptr, 0, 0) == 0);
    CHECK(T == 10);
    omnivoice_free_ref_tokens(out);
    omnivoice_free(ctx);

    make_model(false, false, true);
    ctx = omnivoice_init_from_file_with_backend(model_path, 1, OMNIVOICE_BACKEND_CPU);
    CHECK(ctx);
    params = omnivoice_default_params();
    params.num_step = 3;
    params.position_temperature = 0;
    params.duration = 0.2f;
    reference[0] = 3;
    CHECK(generate(reference, 2, 2) == 0 && C == 2 && T == 5);
    CHECK(std::equal(out, out + C * T, expected));
    omnivoice_free_ref_tokens(out);
    omnivoice_free(ctx);

    std::ofstream(token_path, std::ios::binary).write("\2\0\0\0\1\0\0\0", 8);
    CHECK(omnivoice_load_ref_tokens(token_path, &loaded, &c, &t) != 0 && !loaded && !c && !t);
    CHECK(omnivoice_save_tokens(token_path, reference, 2, -1) != 0);
    std::ofstream(model_path, std::ios::binary).write("inmo", 4);
    CHECK(!omnivoice_init_from_file(model_path, 1));
    std::remove(model_path);
    std::remove(token_path);
}
