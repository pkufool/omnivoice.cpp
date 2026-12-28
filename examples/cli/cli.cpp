// omnivoice-cli -m model.bin -t "Hello world" -o output.wav
// omnivoice-cli -m model.bin --ref-audio ref.wav --ref-text "Hi" -t "Hello" -o clone.wav

#include "common.h"
#include "ggml.h"
#include "omnivoice.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string_view>

using timer = std::chrono::steady_clock;
using token_ptr = std::unique_ptr<int32_t, decltype(&omnivoice_free_ref_tokens)>;

static double seconds(timer::time_point start, timer::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

int omnivoice_cli_main(int argc, char ** argv) {
    omnivoice_cli_params params;
    if (!omnivoice_cli_params_parse(argc, argv, params)) return 1;
    if (params.help) {
        omnivoice_cli_params_print_usage(argv[0]);
        return 0;
    }

    // Keep warnings and errors, without per-kernel or device startup logs.
    ggml_log_set([](ggml_log_level level, const char * message, void *) {
        if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(message, stderr);
    }, nullptr);
    const auto start = timer::now();
    std::unique_ptr<omnivoice_context, decltype(&omnivoice_free)> ctx(
        omnivoice_init_from_file_with_backend(params.model_path.c_str(), params.gen_params.n_threads, params.backend),
        omnivoice_free);
    if (!ctx) return 1;
    const char * device = omnivoice_backend_name(ctx.get());
    fprintf(stderr, "omnivoice-cli: %s backend: %s%s\n", omnivoice_print_system_info(),
            std::string_view(device).substr(0, 3) == "MTL" ? "Metal " : "", device);
    if (!omnivoice_has_decoder(ctx.get())) {
        fprintf(stderr, "Model has no Higgs decoder. Reconvert with the audio_tokenizer directory.\n");
        return 1;
    }
    const auto loaded = timer::now();

    int32_t * ref_data = nullptr;
    int ref_codebooks = 0;
    int ref_frames = 0;
    if (!params.ref_audio_path.empty()) {
        if (!omnivoice_has_encoder(ctx.get())) {
            fprintf(stderr, "Model has no Higgs encoder. Reconvert without --no-encoder for cloning.\n");
            return 1;
        }
        if (params.ref_text.empty()) {
            fprintf(stderr, "Warning: supply --ref-text with the reference transcript for best results.\n");
        }
        if (omnivoice_encode_wav(ctx.get(), params.ref_audio_path.c_str(),
                &ref_data, &ref_codebooks, &ref_frames) != 0) {
            fprintf(stderr, "Failed to encode reference WAV '%s'\n", params.ref_audio_path.c_str());
            return 1;
        }
    }
    token_ptr ref(ref_data, omnivoice_free_ref_tokens);
    const auto encoded = timer::now();

    int32_t * data = nullptr;
    int codebooks = 0;
    int frames = 0;
    if (omnivoice_generate(ctx.get(), params.text.c_str(), params.language.c_str(),
            params.ref_text.c_str(), ref.get(), ref_codebooks, ref_frames, params.instruct.c_str(),
            params.gen_params, &data, &codebooks, &frames) != 0) {
        fprintf(stderr, "Speech generation failed\n");
        return 1;
    }
    token_ptr tokens(data, omnivoice_free_ref_tokens);
    const auto generated = timer::now();

    float * samples = nullptr;
    int count = 0;
    if (omnivoice_decode_audio(ctx.get(), tokens.get(), codebooks, frames, &samples, &count) != 0) {
        fprintf(stderr, "Audio decoding failed\n");
        return 1;
    }
    std::unique_ptr<float, decltype(&omnivoice_free_audio)> audio(samples, omnivoice_free_audio);
    const auto decoded = timer::now();
    if (omnivoice_save_wav(params.output_path.c_str(), audio.get(), count) != 0) {
        fprintf(stderr, "Failed to write '%s'\n", params.output_path.c_str());
        return 1;
    }
    const auto saved = timer::now();
    const double duration = double(count) / omnivoice_get_sample_rate(ctx.get());
    const double inference = seconds(loaded, decoded);
    fprintf(stderr, "Saved '%s' (%.2f s of audio)\n", params.output_path.c_str(), duration);
    fprintf(stderr, "Timing (s): load=%.6f encode=%.6f generate=%.6f decode=%.6f write=%.6f\n",
            seconds(start, loaded), seconds(loaded, encoded), seconds(encoded, generated),
            seconds(generated, decoded), seconds(decoded, saved));
    fprintf(stderr, "Inference: %.6f s, RTF=%.4f\n", inference, inference / duration);
    return 0;
}
