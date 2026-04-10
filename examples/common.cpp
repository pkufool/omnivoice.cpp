#include "common.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>

void omnivoice_cli_params_print_usage(const char * prog) {
    fprintf(stderr, "\n");
    fprintf(stderr, "usage: %s [options]\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "options:\n");
    fprintf(stderr, "  -h,  --help              show this help message\n");
    fprintf(stderr, "  -m,  --model PATH        path to ggml model file (required)\n");
    fprintf(stderr, "  -t,  --text TEXT         text to synthesize (required)\n");
    fprintf(stderr, "  -o,  --output PATH       output token file path (required)\n");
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

bool omnivoice_cli_params_parse(int argc, char ** argv, omnivoice_cli_params & params) {
    params.gen_params = omnivoice_default_params();

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            omnivoice_cli_params_print_usage(argv[0]);
            return false;
        }
        else if (arg == "-m" || arg == "--model")       { params.model_path      = argv[++i]; }
        else if (arg == "-t" || arg == "--text")         { params.text            = argv[++i]; }
        else if (arg == "-o" || arg == "--output")       { params.output_path     = argv[++i]; }
        else if (arg == "--ref-tokens")                  { params.ref_tokens_path = argv[++i]; }
        else if (arg == "--ref-text")                    { params.ref_text        = argv[++i]; }
        else if (arg == "--language")                    { params.language         = argv[++i]; }
        else if (arg == "--instruct")                    { params.instruct        = argv[++i]; }
        else if (arg == "--num-step")                    { params.gen_params.num_step             = std::atoi(argv[++i]); }
        else if (arg == "--guidance-scale")              { params.gen_params.guidance_scale        = std::atof(argv[++i]); }
        else if (arg == "--speed")                       { params.gen_params.speed                 = std::atof(argv[++i]); }
        else if (arg == "--duration")                    { params.gen_params.duration              = std::atof(argv[++i]); }
        else if (arg == "--t-shift")                     { params.gen_params.t_shift               = std::atof(argv[++i]); }
        else if (arg == "--layer-penalty")               { params.gen_params.layer_penalty_factor  = std::atof(argv[++i]); }
        else if (arg == "--pos-temp")                    { params.gen_params.position_temperature  = std::atof(argv[++i]); }
        else if (arg == "--class-temp")                  { params.gen_params.class_temperature     = std::atof(argv[++i]); }
        else if (arg == "--no-denoise")                  { params.gen_params.denoise               = false; }
        else if (arg == "--threads")                     { params.gen_params.n_threads             = std::atoi(argv[++i]); }
        else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            omnivoice_cli_params_print_usage(argv[0]);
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
    if (params.output_path.empty()) {
        fprintf(stderr, "error: --output is required\n");
        return false;
    }

    return true;
}
