#ifndef OMNIVOICE_COMMON_H
#define OMNIVOICE_COMMON_H

#include "omnivoice.h"
#include <string>

struct omnivoice_cli_params {
    bool help = false;
    bool output_wav = false;
    std::string model_path;
    std::string text;
    std::string decode_path;
    std::string encode_path;
    std::string output_path;
    std::string ref_audio_path;
    std::string ref_tokens_path;
    std::string ref_text;
    std::string language;
    std::string instruct;

    struct omnivoice_params gen_params;
};

bool omnivoice_cli_params_parse(int argc, char ** argv, omnivoice_cli_params & params);
void omnivoice_cli_params_print_usage(const char * prog);

#endif // OMNIVOICE_COMMON_H
