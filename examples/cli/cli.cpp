// omnivoice-cli -m model.bin -t "Hello world" -o output.wav
// omnivoice-cli -m model.bin --ref-audio ref.wav --ref-text "Hi" -t "Hello" -o clone.wav
// omnivoice-cli -m model.bin --encode-audio ref.wav -o tokens.bin
// omnivoice-cli -m model.bin --decode-tokens tokens.bin -o output.wav

#include "common.h"
#include "omnivoice.h"

#include <cstdio>
#include <memory>

static int generate(omnivoice_context * ctx, const omnivoice_cli_params & params,
        int32_t ** tokens, int * codebooks, int * frames) {
    int32_t * ref = nullptr;
    int ref_codebooks = 0;
    int ref_frames = 0;
    if (!params.ref_audio_path.empty()) {
        if (omnivoice_encode_wav(ctx, params.ref_audio_path.c_str(), &ref, &ref_codebooks, &ref_frames) != 0) {
            fprintf(stderr, "Failed to encode reference WAV '%s'\n", params.ref_audio_path.c_str());
            return -1;
        }
    } else if (!params.ref_tokens_path.empty() &&
            omnivoice_load_ref_tokens(params.ref_tokens_path.c_str(), &ref, &ref_codebooks, &ref_frames) != 0) {
        fprintf(stderr, "Failed to read reference tokens from '%s'\n", params.ref_tokens_path.c_str());
        return -1;
    }
    if (ref) {
        fprintf(stderr, "Reference tokens: %d codebooks x %d frames\n", ref_codebooks, ref_frames);
        if (params.ref_text.empty()) {
            fprintf(stderr, "Warning: supply --ref-text with the reference transcript for best results.\n");
        }
    }
    fprintf(stderr, "Generating speech for: \"%s\"\n", params.text.c_str());
    int result = omnivoice_generate(ctx, params.text.c_str(), params.language.c_str(),
            params.ref_text.c_str(), ref, ref_codebooks, ref_frames, params.instruct.c_str(),
            params.gen_params, tokens, codebooks, frames);
    omnivoice_free_ref_tokens(ref);
    return result;
}

int main(int argc, char ** argv) {
    omnivoice_cli_params params;
    if (!omnivoice_cli_params_parse(argc, argv, params)) return 1;
    if (params.help) {
        omnivoice_cli_params_print_usage(argv[0]);
        return 0;
    }

    fprintf(stderr, "omnivoice-cli: %s\n", omnivoice_print_system_info());
    std::unique_ptr<omnivoice_context, decltype(&omnivoice_free)> ctx(
        omnivoice_init_from_file(params.model_path.c_str(), params.gen_params.n_threads), omnivoice_free);
    if (!ctx) return 1;
    if ((!params.ref_audio_path.empty() || !params.encode_path.empty()) && !omnivoice_has_encoder(ctx.get())) {
        fprintf(stderr, "Model has no Higgs encoder. Reconvert with the full audio_tokenizer directory "
                        "or use --ref-tokens for cloning.\n");
        return 1;
    }
    if (params.output_wav && !omnivoice_has_decoder(ctx.get())) {
        fprintf(stderr, "Model has no Higgs decoder. Reconvert with the audio_tokenizer directory "
                        "or use a .bin output for tokens.\n");
        return 1;
    }

    int32_t * data = nullptr;
    int codebooks = 0;
    int frames = 0;
    if (!params.encode_path.empty()) {
        if (omnivoice_encode_wav(ctx.get(), params.encode_path.c_str(), &data, &codebooks, &frames) != 0) {
            fprintf(stderr, "Failed to encode reference WAV '%s'\n", params.encode_path.c_str());
            return 1;
        }
    } else if (params.decode_path.empty()) {
        if (generate(ctx.get(), params, &data, &codebooks, &frames) != 0) {
            fprintf(stderr, "Speech generation failed\n");
            return 1;
        }
    } else if (omnivoice_load_ref_tokens(params.decode_path.c_str(), &data, &codebooks, &frames) != 0) {
        fprintf(stderr, "Failed to read audio tokens from '%s'\n", params.decode_path.c_str());
        return 1;
    }
    std::unique_ptr<int32_t, decltype(&omnivoice_free_ref_tokens)> tokens(data, omnivoice_free_ref_tokens);
    fprintf(stderr, "Audio tokens: %d codebooks x %d frames\n", codebooks, frames);
    const char * path = params.output_path.c_str();
    int result;
    if (params.output_wav) {
        float * samples = nullptr;
        int count = 0;
        if (omnivoice_decode_audio(ctx.get(), tokens.get(), codebooks, frames, &samples, &count) != 0) {
            fprintf(stderr, "Failed to decode audio. Expected 8 codebooks with IDs in [0, 1023].\n");
            return 1;
        }
        fprintf(stderr, "Decoded %d samples at %d Hz\n", count, omnivoice_get_sample_rate(ctx.get()));
        result = omnivoice_save_wav(path, samples, count);
        omnivoice_free_audio(samples);
    } else {
        result = omnivoice_save_tokens(path, tokens.get(), codebooks, frames);
    }
    if (result != 0) {
        fprintf(stderr, "Failed to write '%s'\n", path);
        return 1;
    }
    fprintf(stderr, "Saved '%s'\n", path);
    return 0;
}
