#include "omnivoice.h"
#include "higgs.h"
#include "audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

// Write little-endian PCM explicitly so the file never depends on struct padding.
int omnivoice_save_wav(const char * path, const float * samples, int n_samples) {
    if (!path || !samples || n_samples <= 0 || uint32_t(n_samples) > (UINT32_MAX - 36) / 2) return -1;
    float peak = 0;
    for (int i = 0; i < n_samples; ++i) {
        if (!std::isfinite(samples[i])) return -1;
        peak = std::max(peak, std::abs(samples[i]));
    }

    std::ofstream out(std::filesystem::u8path(path), std::ios::binary);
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
    u32(higgs_codec::sample_rate);
    u32(2 * higgs_codec::sample_rate);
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

// Hann-windowed sinc interpolation with torchaudio's default rolloff and
// six zero crossings per side. Reuse one kernel for each fractional phase.
std::vector<float> resample_mono(const float * input, int count, int from, int to) {
    if (from == to) return {input, input + count};
    int divisor = std::gcd(from, to);
    from /= divisor;
    to /= divisor;
    float cutoff = 0.99f * std::min(from, to);
    int radius = int(std::ceil(6.0 * from / cutoff));
    constexpr float pi = 3.14159265358979323846f;
    std::vector<float> out((int64_t(count) * to + from - 1) / from);
    std::vector<float> filter(2 * radius + 1);
    for (int phase = 0; phase < to && phase < int(out.size()); ++phase) {
        int center = int(int64_t(phase) * from / to);
        for (int j = -radius; j <= radius; ++j) {
            float t = (float(center + j) / from - float(phase) / to) * cutoff;
            float angle = std::clamp(t, -6.0f, 6.0f) * pi;
            float window = std::cos(angle / 12);
            float sinc = angle == 0 ? 1.0f : std::sin(angle) / angle;
            filter[j + radius] = sinc * (window * window * (cutoff / from));
        }
        for (int i = phase; i < int(out.size()); i += to, center += from) {
            float sample = 0;
            int left = std::max(-radius, -center);
            int right = std::min(radius, count - center - 1);
            for (int j = left; j <= right; ++j) {
                sample += input[center + j] * filter[j + radius];
            }
            out[i] = sample;
        }
    }
    return out;
}

// Read little-endian RIFF/WAVE. Skip metadata and honor word alignment
// instead of assuming that audio begins at byte 44.
std::vector<float> read_wav_mono(const char * path, int & rate) {
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open reference WAV");
    in.exceptions(std::ios::badbit | std::ios::failbit);
    const std::streamoff file_size = in.tellg();
    in.seekg(0);
    auto read = [&](uint8_t * p, size_t size) { in.read(reinterpret_cast<char *>(p), size); };
    auto u16 = [](const uint8_t * p) { return int(p[0]) | (int(p[1]) << 8); };
    auto u32 = [&](const uint8_t * p) { return uint32_t(u16(p)) | (uint32_t(u16(p + 2)) << 16); };
    uint8_t header[40];
    read(header, 12);
    std::streamoff end = 8 + int64_t(u32(header + 4));
    if (memcmp(header, "RIFF", 4) || memcmp(header + 8, "WAVE", 4) || end > file_size) {
        throw std::runtime_error("invalid or truncated RIFF/WAVE file");
    }
    int format = 0, channels = 0, bits = 0, align = 0;
    uint32_t data_size = 0;
    std::streamoff data_start = 0;
    for (std::streamoff off = 12; off + 8 <= end; ) {
        in.seekg(off);
        read(header, 8);
        uint32_t size = u32(header + 4);
        off += 8;
        if (off + size > end) throw std::runtime_error("truncated WAV chunk");
        if (!memcmp(header, "fmt ", 4)) {
            if (size < 16) throw std::runtime_error("invalid WAV format chunk");
            read(header, std::min<size_t>(size, sizeof(header)));
            format = u16(header);
            channels = u16(header + 2);
            rate = int(u32(header + 4));
            align = u16(header + 12);
            bits = u16(header + 14);
            if (format == 0xfffe) {
                const uint8_t suffix[] = {0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113};
                if (size < 40 || u16(header + 16) < 22 || memcmp(header + 26, suffix, sizeof(suffix))) {
                    throw std::runtime_error("invalid WAV extensible format");
                }
                format = u16(header + 24);
            }
        } else if (!memcmp(header, "data", 4)) {
            data_start = off;
            data_size = size;
        }
        off += int64_t(size) + (size & 1);
        if (format && data_start) break;
    }

    bool pcm = format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
    if (!pcm && !(format == 3 && bits == 32)) throw std::runtime_error("expected PCM or float32 WAV");
    if (!channels || channels > 32 || align != channels * (bits / 8) || rate < 1000 || rate > 384000 ||
            !data_size || data_size % align) throw std::runtime_error("invalid WAV sample data");
    if (data_size / align > uint32_t(max_reference_seconds * rate)) {
        throw std::runtime_error("reference WAV exceeds 60 seconds");
    }

    in.seekg(data_start);
    std::vector<float> samples(data_size / align);
    std::vector<uint8_t> buffer(1024 * align);
    for (size_t start = 0; start < samples.size(); start += 1024) {
        size_t count = std::min<size_t>(1024, samples.size() - start);
        read(buffer.data(), count * align);
        auto * p = buffer.data();
        for (size_t i = 0; i < count; ++i) {
            float sum = 0;
            for (int c = 0; c < channels; ++c, p += bits / 8) {
                if (format == 3) {
                    uint32_t word = u32(p);
                    float value;
                    memcpy(&value, &word, sizeof(value));
                    sum += value;
                } else if (bits == 8) {
                    sum += (int(p[0]) - 128) / 128.0f;
                } else {
                    uint32_t word = u16(p);
                    if (bits >= 24) word |= uint32_t(p[2]) << 16;
                    if (bits == 32) word |= uint32_t(p[3]) << 24;
                    sum += int32_t(word << (32 - bits)) / 2147483648.0f;
                }
            }
            samples[start + i] = sum / channels;
        }
    }
    return samples;
}
