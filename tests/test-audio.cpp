#include "omnivoice.h"
#include "../src/audio.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
        std::exit(1); \
    } \
} while (0)

static void write_stereo(const char * path, int count) {
    std::ofstream f(path, std::ios::binary);
    auto u16 = [&](uint16_t n) { f.put(char(n)); f.put(char(n >> 8)); };
    auto u32 = [&](uint32_t n) { u16(uint16_t(n)); u16(uint16_t(n >> 16)); };
    f << "RIFF";
    u32(36 + 10 + 4 * count);
    f << "WAVEJUNK";
    u32(1);
    u16(0); // odd-sized chunk with a padding byte
    f << "fmt ";
    u32(16);
    u16(1);
    u16(2);
    u32(48000);
    u32(48000 * 4);
    u16(4);
    u16(16);
    f << "data";
    u32(4 * count);
    for (int i = 0; i < count; ++i) {
        u16((i * 173 % 22001) - 11000);
        u16((i * 109 % 18001) - 9000);
    }
    f.close();
    CHECK(f);
}

static void test_audio() {
    const char * path = "test-audio.wav";
    write_stereo(path, 4801);
    int rate = 0;
    auto wave = read_wav_mono(path, rate);
    CHECK(wave.size() == 4801 && rate == 48000);
    CHECK(wave[0] == -10000 / 32768.0f);
    CHECK(resample_mono(wave.data(), int(wave.size()), rate, 24000).size() == 2401);
    float impulse[60] = {};
    impulse[30] = 1;
    auto down = resample_mono(impulse, 60, 24000, 16000);
    CHECK(down.size() == 40 && std::abs(down[20] - 0.66f) < 1e-6f);
    CHECK(down.front() == 0 && down.back() == 0);
    float pcm[] = {-0.5f, 0, 0.5f};
    CHECK(omnivoice_save_wav(path, pcm, 3) == 0);
    wave = read_wav_mono(path, rate);
    CHECK(wave.size() == 3 && rate == 24000 && wave[1] == 0);
    CHECK(std::abs(wave[0] + 0.9f) < 0.00004f && std::abs(wave[2] - 0.9f) < 0.00004f);
    std::ofstream(path, std::ios::binary).write("RIFF\x40\0\0\0WAVE", 12);
    try {
        read_wav_mono(path, rate);
        CHECK(false);
    } catch (const std::runtime_error &) {
        // The RIFF size exceeds the file length.
    }
    std::remove(path);
}

static void test_encoder(const char * model) {
    const char * path = "test-encoder.wav";
    auto * ctx = omnivoice_init_from_file_with_backend(model, 4, OMNIVOICE_BACKEND_CPU);
    CHECK(ctx && omnivoice_has_encoder(ctx) && omnivoice_has_decoder(ctx));
    // Five complete frames plus a trailing fraction, stereo at 48 kHz.
    // Reference IDs from the k2-fsa/OmniVoice PyTorch Higgs V2 tokenizer.
    write_stereo(path, 5 * 1920 + 47);
    const int32_t expected[] = {
        172, 571, 664, 664, 664, 986, 435, 986, 986, 927,
        733, 718, 698, 802, 718, 509, 482, 247, 87, 901,
        846, 928, 262, 644, 360, 980, 598, 132, 860, 468,
        172, 788, 205, 519, 525, 81, 986, 127, 815, 836,
    };
    int32_t * codes = nullptr;
    int c, t;
    CHECK(omnivoice_encode_wav(ctx, path, &codes, &c, &t) == 0);
    CHECK(c == 8 && t == 5 && std::equal(codes, codes + c * t, expected));
    float * audio = nullptr;
    int count;
    CHECK(omnivoice_decode_audio(ctx, codes, c, t, &audio, &count) == 0);
    CHECK(count == 5 * 960);
    omnivoice_free_ref_tokens(codes);
    CHECK(omnivoice_encode_audio(ctx, audio, 959, 24000, &codes, &c, &t) != 0);
    CHECK(!codes && !c && !t);
    audio[0] = NAN;
    CHECK(omnivoice_encode_audio(ctx, audio, count, 24000, &codes, &c, &t) != 0);
    CHECK(omnivoice_encode_audio(ctx, audio, count, 0, &codes, &c, &t) != 0);
    omnivoice_free_audio(audio);
    omnivoice_free(ctx);
    std::remove(path);
}

static void test_gpu(const char * model, omnivoice_backend backend, const char * device_prefix) {
    // CTest hides only higher-priority devices for each backend's test.
    auto * selected = omnivoice_init_from_file(model, 4);
    CHECK(selected && std::string(omnivoice_backend_name(selected)).find(device_prefix) == 0);
    omnivoice_free(selected);

    auto * cpu = omnivoice_init_from_file_with_backend(model, 4, OMNIVOICE_BACKEND_CPU);
    auto * gpu = omnivoice_init_from_file_with_backend(model, 4, backend);
    CHECK(cpu && std::string(omnivoice_backend_name(cpu)) == "CPU");
    CHECK(gpu && std::string(omnivoice_backend_name(gpu)).find(device_prefix) == 0);

    const char * path = "test-gpu.wav";
    write_stereo(path, 5 * 1920 + 47);
    auto encode = [&](omnivoice_context * ctx) {
        int32_t * ids = nullptr;
        int c, t;
        CHECK(omnivoice_encode_wav(ctx, path, &ids, &c, &t) == 0 && c == 8 && t == 5);
        std::vector<int32_t> result(ids, ids + c * t);
        omnivoice_free_ref_tokens(ids);
        return result;
    };
    auto ref = encode(gpu);
    auto expected = encode(cpu);
    std::remove(path);
    int encoder_matches = 0;
    for (size_t i = 0; i < ref.size(); ++i) encoder_matches += ref[i] == expected[i];

    // Compare a single greedy pass before small backend differences can
    // propagate through later steps. Also exercise guided graph reuse.
    auto generate = [&](omnivoice_context * ctx, bool clone) {
        auto p = omnivoice_default_params();
        p.duration = 0.8f;
        p.num_step = clone ? 3 : 1;
        p.guidance_scale = clone ? 2.0f : 0.0f;
        int32_t * ids = nullptr;
        int c, t;
        CHECK(omnivoice_generate(ctx, "Hello.", "en", clone ? "Hi." : nullptr,
                clone ? ref.data() : nullptr, clone ? 8 : 0, clone ? 5 : 0,
                nullptr, p, &ids, &c, &t) == 0 && c == 8 && t == 20);
        std::vector<int32_t> result(ids, ids + c * t);
        omnivoice_free_ref_tokens(ids);
        return result;
    };
    auto actual = generate(gpu, false);
    expected = generate(cpu, false);
    int matches = 0;
    for (size_t i = 0; i < actual.size(); ++i) matches += actual[i] == expected[i];

    // Give both decoders identical generated indices to isolate PCM error.
    auto ids = generate(gpu, true);
    float * a = nullptr;
    float * b = nullptr;
    int na, nb;
    CHECK(omnivoice_decode_audio(cpu, ids.data(), 8, 20, &a, &na) == 0);
    CHECK(omnivoice_decode_audio(gpu, ids.data(), 8, 20, &b, &nb) == 0);
    CHECK(na == 20 * 960 && nb == na);
    double energy = 0, error = 0;
    for (int i = 0; i < na; ++i) {
        energy += a[i] * a[i];
        error += (a[i] - b[i]) * (a[i] - b[i]);
    }
    fprintf(stderr, "%s encoder %d/%zu, predictions %d/%zu, relative PCM error %.6f\n",
            omnivoice_backend_name(gpu), encoder_matches, ref.size(), matches, actual.size(), std::sqrt(error / energy));
    CHECK(encoder_matches >= 36);
    CHECK(matches >= 120);
    CHECK(energy > 0 && error < 0.01 * energy);
    omnivoice_free_audio(a);
    omnivoice_free_audio(b);
    omnivoice_free(gpu);
    omnivoice_free(cpu);
}

int main(int argc, char ** argv) {
    if (argc == 3) {
        const std::string arg = argv[2];
        if (arg == "--metal") test_gpu(argv[1], OMNIVOICE_BACKEND_METAL, "MTL");
        else if (arg == "--cuda") test_gpu(argv[1], OMNIVOICE_BACKEND_CUDA, "CUDA");
        else if (arg == "--vulkan") test_gpu(argv[1], OMNIVOICE_BACKEND_VULKAN, "Vulkan");
        else return 1;
    } else if (argc > 1) test_encoder(argv[1]);
    else test_audio();
}
