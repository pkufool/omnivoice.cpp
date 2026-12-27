#include "common.h"
#include <cstdio>
#include <cerrno>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <filesystem>

void omnivoice_cli_params_print_usage(const char * prog) {
    fprintf(stderr, "\n");
    fprintf(stderr, "usage: %s [options]\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "options:\n");
    fprintf(stderr, "  -h,  --help              show this help message\n");
    fprintf(stderr, "  -m,  --model PATH        path to ggml model file (required)\n");
    fprintf(stderr, "  -t,  --text TEXT         text to synthesize\n");
    fprintf(stderr, "       --encode-audio PATH  encode a reference WAV to a token file\n");
    fprintf(stderr, "       --decode-tokens PATH  decode an existing token file instead of using --text\n");
    fprintf(stderr, "  -o,  --output PATH       .wav for 24 kHz mono audio or .bin for tokens (required)\n");
    fprintf(stderr, "       --ref-audio PATH    reference WAV for voice cloning\n");
    fprintf(stderr, "       --ref-tokens PATH   pre-extracted reference audio tokens\n");
    fprintf(stderr, "       --ref-text TEXT      reference text for voice cloning\n");
    fprintf(stderr, "       --language LANG      language code (e.g., en, zh)\n");
    fprintf(stderr, "       --instruct TEXT      voice design instruction\n");
    fprintf(stderr, "       --num-step INT       iterative decoding steps (default: 32)\n");
    fprintf(stderr, "       --guidance-scale F   CFG scale (default: 2.0)\n");
    fprintf(stderr, "       --speed F            speed factor (default: 1.0)\n");
    fprintf(stderr, "       --duration F         fixed duration in seconds (default: auto)\n");
    fprintf(stderr, "       --t-shift F          time-step shift (default: 0.1)\n");
    fprintf(stderr, "       --layer-penalty F    layer penalty factor (default: 5.0)\n");
    fprintf(stderr, "       --pos-temp F         position temperature (default: 5.0)\n");
    fprintf(stderr, "       --class-temp F       class temperature (default: 0.0)\n");
    fprintf(stderr, "       --no-denoise         disable denoise token\n");
    fprintf(stderr, "       --threads INT        number of threads (default: 4)\n");
    fprintf(stderr, "\n");
}

static bool parse_int(const char * value, int & result) {
    char * end;
    errno = 0;
    long n = std::strtol(value, &end, 10);
    if (errno || end == value || *end || n <= 0 || n > INT_MAX) return false;
    result = (int)n;
    return true;
}

static bool parse_float(const char * value, float & result) {
    char * end;
    errno = 0;
    result = std::strtof(value, &end);
    return !errno && end != value && !*end && std::isfinite(result);
}

bool omnivoice_cli_params_parse(int argc, char ** argv, omnivoice_cli_params & params) {
    params.gen_params = omnivoice_default_params();

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            params.help = true;
            return true;
        }
        auto & p = params.gen_params;
        if (arg == "--no-denoise") {
            p.denoise = false;
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "error: missing value or unknown option: %s\n", arg.c_str());
            return false;
        }

        const char * value = argv[++i];
        bool valid = true;
        if      (arg == "-m" || arg == "--model")  params.model_path = value;
        else if (arg == "-t" || arg == "--text")   params.text = value;
        else if (arg == "-o" || arg == "--output") params.output_path = value;
        else if (arg == "--decode-tokens")  params.decode_path = value;
        else if (arg == "--encode-audio")   params.encode_path = value;
        else if (arg == "--ref-audio")      params.ref_audio_path = value;
        else if (arg == "--ref-tokens")     params.ref_tokens_path = value;
        else if (arg == "--ref-text")       params.ref_text = value;
        else if (arg == "--language")       params.language = value;
        else if (arg == "--instruct")       params.instruct = value;
        else if (arg == "--num-step")       valid = parse_int(value, p.num_step);
        else if (arg == "--threads")        valid = parse_int(value, p.n_threads);
        else if (arg == "--guidance-scale") valid = parse_float(value, p.guidance_scale);
        else if (arg == "--layer-penalty")  valid = parse_float(value, p.layer_penalty_factor);
        else if (arg == "--speed")          valid = parse_float(value, p.speed) && p.speed > 0;
        else if (arg == "--duration")       valid = parse_float(value, p.duration) && p.duration >= 0;
        else if (arg == "--t-shift")        valid = parse_float(value, p.t_shift) && p.t_shift > 0;
        else if (arg == "--pos-temp")       valid = parse_float(value, p.position_temperature) && p.position_temperature >= 0;
        else if (arg == "--class-temp")     valid = parse_float(value, p.class_temperature) && p.class_temperature >= 0;
        else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            return false;
        }
        if (!valid) {
            fprintf(stderr, "error: invalid value for %s: %s\n", arg.c_str(), value);
            return false;
        }
    }

    if (params.model_path.empty()) {
        fprintf(stderr, "error: --model is required\n");
        return false;
    }
    if (!params.text.empty() + !params.decode_path.empty() + !params.encode_path.empty() != 1) {
        fprintf(stderr, "error: provide exactly one of --text, --encode-audio or --decode-tokens\n");
        return false;
    }
    if (!params.ref_audio_path.empty() && !params.ref_tokens_path.empty()) {
        fprintf(stderr, "error: choose either --ref-audio or --ref-tokens\n");
        return false;
    }
    if (params.text.empty() && (!params.ref_audio_path.empty() || !params.ref_tokens_path.empty() ||
                                !params.ref_text.empty())) {
        fprintf(stderr, "error: reference options require --text\n");
        return false;
    }
    if (params.output_path.empty()) {
        fprintf(stderr, "error: --output is required\n");
        return false;
    }
    if (params.output_path.size() >= 4) {
        auto suffix = params.output_path.substr(params.output_path.size() - 4);
        for (char & ch : suffix) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        params.output_wav = suffix == ".wav";
    }
    if (!params.decode_path.empty() && !params.output_wav) {
        fprintf(stderr, "error: --decode-tokens requires a .wav output\n");
        return false;
    }
    if (!params.encode_path.empty() && params.output_wav) {
        fprintf(stderr, "error: use a token output such as ref.bin with --encode-audio\n");
        return false;
    }
    auto same_file = [&](const std::string & input) {
        std::error_code ec;
        return !input.empty() && (input == params.output_path ||
                std::filesystem::equivalent(input, params.output_path, ec));
    };
    if (same_file(params.model_path) || same_file(params.decode_path) || same_file(params.encode_path) ||
            same_file(params.ref_tokens_path) || same_file(params.ref_audio_path)) {
        fprintf(stderr, "error: output must differ from input files\n");
        return false;
    }

    return true;
}
