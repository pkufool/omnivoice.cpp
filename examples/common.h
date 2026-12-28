#ifndef OMNIVOICE_COMMON_H
#define OMNIVOICE_COMMON_H

#include "omnivoice.h"
#include <string>

struct omnivoice_cli_params {
    bool help = false;
    omnivoice_backend backend = OMNIVOICE_BACKEND_AUTO;
    std::string model_path;
    std::string text;
    std::string output_path;
    std::string ref_audio_path;
    std::string ref_text;
    std::string language;
    std::string instruct;

    struct omnivoice_params gen_params;
};

int omnivoice_cli_main(int argc, char ** argv);
bool omnivoice_cli_params_parse(int argc, char ** argv, omnivoice_cli_params & params);
void omnivoice_cli_params_print_usage(const char * prog);

#endif // OMNIVOICE_COMMON_H
