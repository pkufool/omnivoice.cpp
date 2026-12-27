#include "omnivoice.h"
#include "higgs.h"

#include <algorithm>
#include <cmath>
#include <fstream>

// Write little-endian PCM explicitly so the file never depends on struct padding.
int omnivoice_save_wav(const char * path, const float * samples, int n_samples) {
    if (!path || !samples || n_samples <= 0 || uint32_t(n_samples) > (UINT32_MAX - 36) / 2) return -1;
    float peak = 0;
    for (int i = 0; i < n_samples; ++i) {
        if (!std::isfinite(samples[i])) return -1;
        peak = std::max(peak, std::abs(samples[i]));
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) return -1;
    auto u16 = [&](uint16_t n) {
        out.put(char(n & 0xff));
        out.put(char(n >> 8));
    };
    auto u32 = [&](uint32_t n) {
        u16(uint16_t(n));
        u16(uint16_t(n >> 16));
    };

    const uint32_t bytes = uint32_t(n_samples) * 2;
    out.write("RIFF", 4);
    u32(36 + bytes);
    out.write("WAVEfmt ", 8);
    u32(16);
    u16(1); // PCM
    u16(1); // mono
    u32(higgs_decoder::sample_rate);
    u32(2 * higgs_decoder::sample_rate);
    u16(2);
    u16(16);
    out.write("data", 4);
    u32(bytes);
    for (int i = 0; i < n_samples; ++i) {
        float value = peak > 1e-6f ? samples[i] / peak * 0.9f : samples[i];
        u16(uint16_t(int16_t(std::floor(value * 32768.0f))));
    }
    out.close();
    return out ? 0 : -1;
}
