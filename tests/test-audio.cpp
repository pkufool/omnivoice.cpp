#include "omnivoice.h"
#include "../src/audio.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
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
    auto * ctx = omnivoice_init_from_file(model, 4);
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

int main(int argc, char ** argv) {
    if (argc > 1) test_encoder(argv[1]);
    else test_audio();
}
