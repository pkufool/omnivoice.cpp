// omnivoice-cli: Command-line tool for OmniVoice text-to-speech inference
//
// Usage:
//   omnivoice-cli -m model.bin -t "Hello world" -o output.bin
//   omnivoice-cli -m model.bin -t "Hello" --ref-tokens ref.bin --ref-text "Hi" -o out.bin

#include "common.h"
#include "omnivoice.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char ** argv) {
    omnivoice_cli_params params;
    if (!omnivoice_cli_params_parse(argc, argv, params)) {
        return 1;
    }

    if (params.help) {
        omnivoice_cli_params_print_usage(argv[0]);
        return 0;
    }

    fprintf(stderr, "omnivoice-cli: %s\n", omnivoice_print_system_info());

    // Load model
    fprintf(stderr, "Loading model from '%s'...\n", params.model_path.c_str());
    struct omnivoice_context * ctx = omnivoice_init_from_file(
        params.model_path.c_str(),
        params.gen_params.n_threads);

    if (!ctx) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }

    // Load reference audio tokens if provided
    int32_t * ref_tokens = nullptr;
    int ref_n_codebooks = 0;
    int ref_n_frames = 0;

    if (!params.ref_tokens_path.empty()) {
        fprintf(stderr, "Loading reference tokens from '%s'...\n", params.ref_tokens_path.c_str());
        if (omnivoice_load_ref_tokens(params.ref_tokens_path.c_str(),
                &ref_tokens, &ref_n_codebooks, &ref_n_frames) != 0) {
            fprintf(stderr, "Failed to load reference tokens\n");
            omnivoice_free(ctx);
            return 1;
        }
        fprintf(stderr, "  ref tokens: %d codebooks x %d frames\n", ref_n_codebooks, ref_n_frames);
    }

    // Generate
    fprintf(stderr, "Generating speech for: \"%s\"\n", params.text.c_str());

    int32_t * out_tokens = nullptr;
    int out_n_codebooks = 0;
    int out_n_frames = 0;

    int ret = omnivoice_generate(
        ctx,
        params.text.c_str(),
        params.language.empty() ? nullptr : params.language.c_str(),
        params.ref_text.empty() ? nullptr : params.ref_text.c_str(),
        ref_tokens,
        ref_n_codebooks,
        ref_n_frames,
        params.instruct.empty() ? nullptr : params.instruct.c_str(),
        params.gen_params,
        &out_tokens,
        &out_n_codebooks,
        &out_n_frames);

    if (ret != 0) {
        fprintf(stderr, "Generation failed (error %d)\n", ret);
        omnivoice_free_ref_tokens(ref_tokens);
        omnivoice_free(ctx);
        return 1;
    }

    fprintf(stderr, "Generated %d codebooks x %d frames\n", out_n_codebooks, out_n_frames);

    // Save output tokens
    fprintf(stderr, "Saving tokens to '%s'...\n", params.output_path.c_str());
    if (omnivoice_save_tokens(params.output_path.c_str(), out_tokens, out_n_codebooks, out_n_frames) != 0) {
        fprintf(stderr, "Failed to save output tokens\n");
        omnivoice_free_ref_tokens(out_tokens);
        omnivoice_free_ref_tokens(ref_tokens);
        omnivoice_free(ctx);
        return 1;
    }

    fprintf(stderr, "\nDone! To decode to audio, run:\n");
    fprintf(stderr, "  python scripts/decode-audio-tokens.py --input %s --output output.wav\n",
        params.output_path.c_str());

    // Cleanup
    omnivoice_free_ref_tokens(out_tokens);
    omnivoice_free_ref_tokens(ref_tokens);
    omnivoice_free(ctx);

    return 0;
}
