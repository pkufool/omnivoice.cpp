#pragma once

#include "omnivoice.h"
#include "ggml.h"

#include <cmath>
#include <string_view>

inline bool parse_backend(std::string_view name, omnivoice_backend & backend) {
    if (name == "auto") backend = OMNIVOICE_BACKEND_AUTO;
    else if (name == "cpu") backend = OMNIVOICE_BACKEND_CPU;
    else if (name == "gpu") backend = OMNIVOICE_BACKEND_GPU;
    else if (name == "metal") backend = OMNIVOICE_BACKEND_METAL;
    else if (name == "cuda") backend = OMNIVOICE_BACKEND_CUDA;
    else if (name == "vulkan") backend = OMNIVOICE_BACKEND_VULKAN;
    else return false;
    return true;
}

// Share the C API's validation with bindings that can report the offending field.
inline const char * invalid_parameter(const omnivoice_params & p) {
    if (p.num_step < 1) return "num_step";
    if (p.n_threads < 1 || p.n_threads > GGML_MAX_N_THREADS) return "n_threads";
    if (!std::isfinite(p.guidance_scale)) return "guidance_scale";
    if (!std::isfinite(p.layer_penalty_factor)) return "layer_penalty_factor";
    if (!std::isfinite(p.position_temperature) || p.position_temperature < 0) return "position_temperature";
    if (!std::isfinite(p.class_temperature) || p.class_temperature < 0) return "class_temperature";
    if (!std::isfinite(p.t_shift) || p.t_shift <= 0) return "t_shift";
    if (!std::isfinite(p.speed) || p.speed <= 0) return "speed";
    if (!std::isfinite(p.duration) || p.duration < 0) return "duration";
    return nullptr;
}
