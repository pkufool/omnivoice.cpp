#include "common.h"
#include "omnivoice.h"
#include "../src/higgs.h"
#include "../src/params.h"
#include "../src/tokenizer.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cctype>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace py = pybind11;
namespace fs = std::filesystem;

namespace {

using samples = py::array_t<float, py::array::c_style | py::array::forcecast>;
using audio_source = std::variant<fs::path, std::pair<samples, int>>;
using token_ptr = std::unique_ptr<int32_t, decltype(&omnivoice_free_ref_tokens)>;
using audio_ptr = std::unique_ptr<float, decltype(&omnivoice_free_audio)>;

void check_string(const std::string & value) {
    if (value.find('\0') != std::string::npos) throw std::invalid_argument("embedded null character");
}

int sample_count(const samples & pcm) {
    if (pcm.ndim() != 1 || pcm.size() == 0 || pcm.size() > INT_MAX) {
        throw std::invalid_argument("expected a nonempty one-dimensional mono waveform");
    }
    return static_cast<int>(pcm.size());
}

void save_wav(const fs::path & path, const samples & pcm) {
    const auto filename = path.u8string();
    check_string(filename);
    auto ext = path.extension().u8string();
    for (char & c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext != ".wav") throw std::invalid_argument("output must have a .wav extension");
    const auto count = sample_count(pcm);
    const auto * data = pcm.data();
    py::gil_scoped_release release;
    if (omnivoice_save_wav(filename.c_str(), data, count) != 0) {
        throw std::runtime_error("could not write WAV file: " + filename);
    }
}

struct voice_clone_prompt {
    token_ptr tokens{nullptr, omnivoice_free_ref_tokens};
    int codebooks = 0;
    int frames = 0;
    std::string text;
};

class model {
    std::unique_ptr<omnivoice_context, decltype(&omnivoice_free)> ctx{nullptr, omnivoice_free};
    std::mutex mutex;
    int threads;

    // Release the GIL before waiting for a model in use by another thread.
    // The lock also prevents close() from freeing a context during inference.
    template<typename F> auto run(F fn) {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex);
        if (!ctx) throw std::runtime_error("OmniVoice model is closed");
        return fn(ctx.get());
    }

public:
    model(const fs::path & path, const std::string & backend, int n_threads) : threads(n_threads) {
        const auto filename = path.u8string();
        check_string(filename);
        omnivoice_backend device;
        if (!parse_backend(backend, device)) {
            throw std::invalid_argument("backend must be auto, cpu, gpu, metal, cuda or vulkan");
        }
        if (threads < 1 || threads > GGML_MAX_N_THREADS) throw std::invalid_argument("invalid n_threads");
        py::gil_scoped_release release;
        ctx.reset(omnivoice_init_from_file_with_backend(filename.c_str(), threads, device));
        if (!ctx) throw std::runtime_error("could not load " + filename + " with backend " + backend);
        if (!omnivoice_has_decoder(ctx.get())) throw std::runtime_error("model has no Higgs decoder");
    }

    void close() {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex);
        ctx.reset();
    }

    std::string backend() { return run([](auto * c) { return std::string(omnivoice_backend_name(c)); }); }
    bool has_encoder() { return run(omnivoice_has_encoder); }
    int sample_rate() { return run(omnivoice_get_sample_rate); }

    voice_clone_prompt encode(const audio_source & audio, const std::optional<std::string> & ref_text) {
        voice_clone_prompt prompt;
        prompt.text = ref_text.value_or("");
        check_string(prompt.text);
        std::string filename;
        const float * data = nullptr;
        int count = 0, rate = 0;
        if (const auto * path = std::get_if<fs::path>(&audio)) {
            filename = path->u8string();
            check_string(filename);
        } else {
            const auto & input = std::get<std::pair<samples, int>>(audio);
            count = sample_count(input.first);
            data = input.first.data();
            rate = input.second;
            if (rate < 1000 || rate > 384000) throw std::invalid_argument("invalid reference sample rate");
        }
        run([&](auto * c) {
            if (!omnivoice_has_encoder(c)) throw std::runtime_error("voice cloning requires a Higgs encoder");
            int32_t * raw = nullptr;
            const int status = data
                ? omnivoice_encode_audio(c, data, count, rate, &raw, &prompt.codebooks, &prompt.frames)
                : omnivoice_encode_wav(c, filename.c_str(), &raw, &prompt.codebooks, &prompt.frames);
            prompt.tokens.reset(raw);
            if (status != 0) throw std::runtime_error("could not encode reference audio");
        });
        return prompt;
    }

    py::array_t<float> generate(const std::string & text, const std::optional<std::string> & language,
            const std::optional<std::string> & instruct, const std::optional<audio_source> & ref_audio,
            const std::optional<std::string> & ref_text, const voice_clone_prompt * prompt,
            int num_step, float guidance_scale, float speed, float duration, bool denoise,
            float t_shift, float layer_penalty_factor, float position_temperature, float class_temperature,
            const std::optional<float> & max_duration) {
        check_string(text);
        if (text.empty()) throw std::invalid_argument("text must not be empty");
        if (language) check_string(*language);
        if (instruct) check_string(*instruct);
        if (prompt && (ref_audio || ref_text)) {
            throw std::invalid_argument("voice_clone_prompt already contains the reference audio and transcript");
        }
        if (ref_text && !ref_audio) throw std::invalid_argument("ref_text requires ref_audio");

        omnivoice_params params = omnivoice_default_params();
        params.n_threads = threads;
        params.num_step = num_step;
        params.guidance_scale = guidance_scale;
        params.speed = speed;
        params.duration = duration;
        params.denoise = denoise;
        params.t_shift = t_shift;
        params.layer_penalty_factor = layer_penalty_factor;
        params.position_temperature = position_temperature;
        params.class_temperature = class_temperature;
        if (const char * field = invalid_parameter(params)) {
            throw std::invalid_argument(std::string("invalid value for ") + field);
        }
        if (max_duration && (!std::isfinite(*max_duration) || *max_duration <= 0)) {
            throw std::invalid_argument("invalid value for max_duration");
        }

        std::optional<voice_clone_prompt> encoded;
        if (ref_audio) {
            encoded.emplace(encode(*ref_audio, ref_text));
            prompt = &*encoded;
        }
        int count = 0;
        auto pcm = run([&](auto * c) {
            if (max_duration) {
                const auto frames = generation_frames(text, prompt ? prompt->text : "",
                                                       prompt ? prompt->frames : 0, speed, duration);
                if (float(frames) / higgs_codec::frames_per_second > *max_duration) {
                    throw std::invalid_argument("output exceeds max_duration");
                }
            }
            int32_t * raw = nullptr;
            int books = 0, frames = 0;
            const int status = omnivoice_generate(c, text.c_str(), language ? language->c_str() : nullptr,
                    prompt ? prompt->text.c_str() : nullptr, prompt ? prompt->tokens.get() : nullptr,
                    prompt ? prompt->codebooks : 0, prompt ? prompt->frames : 0,
                    instruct ? instruct->c_str() : nullptr, params, &raw, &books, &frames);
            token_ptr tokens(raw, omnivoice_free_ref_tokens);
            if (status != 0) throw std::runtime_error("speech generation failed");
            float * output = nullptr;
            const int decoded = omnivoice_decode_audio(c, tokens.get(), books, frames, &output, &count);
            audio_ptr result(output, omnivoice_free_audio);
            if (decoded != 0) throw std::runtime_error("audio decoding failed");
            return result;
        });
        // Transfer the native allocation to NumPy. Views stay valid after close().
        py::capsule owner(pcm.get(), [](void * p) { omnivoice_free_audio(static_cast<float *>(p)); });
        float * data = pcm.release();
        return py::array_t<float>({count}, {sizeof(float)}, data, owner);
    }
};

} // namespace

PYBIND11_MODULE(omnivoice_cpp, m) {
    m.doc() = "OmniVoice speech synthesis and voice cloning with ggml.";
    m.def("_cli_main", [] {
        auto args = py::module_::import("sys").attr("argv").cast<std::vector<std::string>>();
        std::vector<char *> argv;
        for (auto & arg : args) {
            check_string(arg);
            argv.push_back(arg.data());
        }
        argv.push_back(nullptr);
        py::gil_scoped_release release;
        return omnivoice_cli_main(static_cast<int>(args.size()), argv.data());
    });
    m.attr("compiled_backends") = py::make_tuple(
        "cpu"
#ifdef GGML_USE_METAL
        , "metal"
#endif
#ifdef GGML_USE_CUDA
        , "cuda"
#endif
#ifdef GGML_USE_VULKAN
        , "vulkan"
#endif
    );
#ifndef GGML_SHARED
    // The wheel has a private copy of ggml. Keep its per-kernel logs quiet.
    ggml_log_set([](ggml_log_level level, const char * message, void *) {
        if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(message, stderr);
    }, nullptr);
#endif
    const auto d = omnivoice_default_params();
    py::class_<voice_clone_prompt>(m, "VoiceClonePrompt", "Encoded reference for repeated synthesis.")
        .def_readonly("ref_text", &voice_clone_prompt::text);

    py::class_<model>(m, "OmniVoice", "A reusable OmniVoice model loaded from a converted .bin file.")
        .def(py::init<const fs::path &, const std::string &, int>(), py::arg("model_path"), py::kw_only(),
             py::arg("backend") = "auto", py::arg("n_threads") = d.n_threads)
        .def_property_readonly("backend", &model::backend, "Selected ggml device name.")
        .def_property_readonly("sample_rate", &model::sample_rate)
        .def_property_readonly("has_encoder", &model::has_encoder)
        .def("close", &model::close, "Release the model and its device memory.")
        .def("__enter__", [](model & self) -> model & { return self; }, py::return_value_policy::reference_internal)
        .def("__exit__", [](model & self, py::object, py::object, py::object) { self.close(); })
        .def("create_voice_clone_prompt", &model::encode, py::arg("ref_audio"), py::arg("ref_text") = py::none(),
             "Encode a reference WAV path or (mono waveform, sample rate) pair.")
        .def("generate", &model::generate, py::arg("text"), py::kw_only(),
             py::arg("language") = py::none(), py::arg("instruct") = py::none(),
             py::arg("ref_audio") = py::none(), py::arg("ref_text") = py::none(),
             py::arg("voice_clone_prompt") = py::none(),
             py::arg("num_step") = d.num_step, py::arg("guidance_scale") = d.guidance_scale,
             py::arg("speed") = d.speed, py::arg("duration") = d.duration, py::arg("denoise") = d.denoise,
             py::arg("t_shift") = d.t_shift, py::arg("layer_penalty_factor") = d.layer_penalty_factor,
             py::arg("position_temperature") = d.position_temperature, py::arg("class_temperature") = d.class_temperature,
             py::arg("max_duration") = py::none(),
             "Generate a 1-D float32 waveform. max_duration rejects longer outputs before decoding.");
    m.def("save_wav", &save_wav, py::arg("path"), py::arg("samples"),
          "Write a peak-normalized 24 kHz mono PCM16 WAV.");
}
