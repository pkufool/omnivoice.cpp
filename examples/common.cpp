#include "common.h"
#include <cstdio>
#include <cerrno>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string_view>

void omnivoice_cli_params_print_usage(const char * prog) {
    fprintf(stderr, "\n");
    fprintf(stderr, "usage: %s -m MODEL -t TEXT -o OUTPUT.wav [options]\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "options:\n");
    fprintf(stderr, "  -h,  --help              show this help message\n");
    fprintf(stderr, "  -m,  --model PATH        path to ggml model file (required)\n");
    fprintf(stderr, "  -t,  --text TEXT         text to synthesize (required)\n");
    fprintf(stderr, "  -o,  --output PATH       24 kHz mono PCM16 .wav file (required)\n");
    fprintf(stderr, "       --ref-audio PATH    reference WAV for voice cloning\n");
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
    fprintf(stderr, "       --backend NAME       auto (default), cpu, gpu, metal, cuda or vulkan\n");
    fprintf(stderr, "                            auto tries Metal (macOS), CUDA (NVIDIA), Vulkan, then CPU\n");
    fprintf(stderr, "                            gpu requires a compatible Metal, CUDA or Vulkan device\n");
    fprintf(stderr, "       --threads INT        CPU threads (default: 4)\n");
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
        else if (arg == "--ref-audio")      params.ref_audio_path = value;
        else if (arg == "--ref-text")       params.ref_text = value;
        else if (arg == "--language")       params.language = value;
        else if (arg == "--instruct")       params.instruct = value;
        else if (arg == "--backend") {
            const std::string_view name(value);
            if (name == "auto") params.backend = OMNIVOICE_BACKEND_AUTO;
            else if (name == "cpu") params.backend = OMNIVOICE_BACKEND_CPU;
            else if (name == "gpu") params.backend = OMNIVOICE_BACKEND_GPU;
            else if (name == "metal") params.backend = OMNIVOICE_BACKEND_METAL;
            else if (name == "cuda") params.backend = OMNIVOICE_BACKEND_CUDA;
            else if (name == "vulkan") params.backend = OMNIVOICE_BACKEND_VULKAN;
            else valid = false;
        }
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
    if (params.text.empty()) {
        fprintf(stderr, "error: --text is required\n");
        return false;
    }
    if (params.ref_audio_path.empty() && !params.ref_text.empty()) {
        fprintf(stderr, "error: --ref-text requires --ref-audio\n");
        return false;
    }
    auto suffix = std::filesystem::path(params.output_path).extension().string();
    for (char & ch : suffix) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (suffix != ".wav") {
        fprintf(stderr, "error: --output must specify a .wav file\n");
        return false;
    }
    auto same_file = [&](const std::string & input) {
        std::error_code ec;
        return !input.empty() && (input == params.output_path ||
                std::filesystem::equivalent(input, params.output_path, ec));
    };
    if (same_file(params.model_path) || same_file(params.ref_audio_path)) {
        fprintf(stderr, "error: output must differ from input files\n");
        return false;
    }

    return true;
}
