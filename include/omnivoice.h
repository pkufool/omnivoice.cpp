#ifndef OMNIVOICE_H
#define OMNIVOICE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Opaque types
// ---------------------------------------------------------------------------

struct omnivoice_context;

// ---------------------------------------------------------------------------
// Generation parameters
// ---------------------------------------------------------------------------

struct omnivoice_params {
    int   num_step;              // iterative decoding steps (default 32)
    float guidance_scale;        // classifier-free guidance (default 2.0)
    float t_shift;               // time-step shift (default 0.1)
    float layer_penalty_factor;  // penalty for later codebook layers (default 5.0)
    float position_temperature;  // gumbel temperature for position selection (default 5.0)
    float class_temperature;     // token sampling temperature, 0 = greedy (default 0.0)
    float speed;                 // speed factor (default 1.0)
    float duration;              // fixed seconds at 25 frames/s, 0 = auto-estimate
    bool  denoise;               // prepend <|denoise|> token (default true)
    int   n_threads;             // CPU backend threads (default 4)
};

struct omnivoice_params omnivoice_default_params(void);

// ---------------------------------------------------------------------------
// Context lifecycle
// ---------------------------------------------------------------------------

enum omnivoice_backend {
    OMNIVOICE_BACKEND_CPU = 0,
    OMNIVOICE_BACKEND_METAL = 1,
    OMNIVOICE_BACKEND_AUTO = 2,
    OMNIVOICE_BACKEND_GPU = 3,
    OMNIVOICE_BACKEND_CUDA = 4,
    OMNIVOICE_BACKEND_VULKAN = 5,
};

// The default (AUTO) selects Metal on macOS when available and CPU otherwise.
// GPU requires a compatible Metal, CUDA or Vulkan device. Explicit backend
// requests return NULL if the requested backend is unavailable.
struct omnivoice_context * omnivoice_init_from_file(const char * path_model, int n_threads);
struct omnivoice_context * omnivoice_init_from_file_with_backend(
    const char * path_model, int n_threads, enum omnivoice_backend backend);
// Borrowed ggml device name (e.g. "CPU", "MTL0", "CUDA0" or "Vulkan0"), or NULL for a null context.
const char * omnivoice_backend_name(const struct omnivoice_context * ctx);
void omnivoice_free(struct omnivoice_context * ctx);

// ---------------------------------------------------------------------------
// Tokenization
// ---------------------------------------------------------------------------

// Returns the number of IDs written (at most n_max_tokens), or -1 on error.
int omnivoice_tokenize(
    struct omnivoice_context * ctx,
    const char * text,
    int32_t * tokens,
    int n_max_tokens);

// ---------------------------------------------------------------------------
// Reference audio encoding and token I/O
// ---------------------------------------------------------------------------

bool omnivoice_has_encoder(const struct omnivoice_context * ctx);

// Encode up to 60 seconds of mono float PCM. Resamples to 24 kHz and drops
// any incomplete final 40 ms frame. Returns 0 on success and -1 on error.
// Free the codebook-major [8, T] array with omnivoice_free_ref_tokens.
int omnivoice_encode_audio(
    struct omnivoice_context * ctx,
    const float * samples,
    int n_samples,
    int sample_rate,
    int32_t ** tokens,
    int * n_codebooks,
    int * n_frames);

// Read a PCM or float32 WAV, mix channels to mono and encode as above.
int omnivoice_encode_wav(
    struct omnivoice_context * ctx,
    const char * path,
    int32_t ** tokens,
    int * n_codebooks,
    int * n_frames);

// Load pre-extracted reference audio tokens from binary file.
// Format: [num_codebooks(int32), num_frames(int32), tokens(int32 * C * T)]
// Returns 0 on success. Free *tokens with omnivoice_free_ref_tokens.
// On failure valid output arguments are set to NULL and zero.
int omnivoice_load_ref_tokens(
    const char * path,
    int32_t ** tokens,     // output: allocated array [C * T]
    int * n_codebooks,     // output: number of codebooks (should be 8)
    int * n_frames);       // output: number of time frames

void omnivoice_free_ref_tokens(int32_t * tokens);

// Save generated audio tokens to binary file.
int omnivoice_save_tokens(
    const char * path,
    const int32_t * tokens,
    int n_codebooks,
    int n_frames);

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

// Generate audio tokens from text. Pass zero reference dimensions when
// ref_tokens is NULL. Otherwise use the model's codebook count and omit masks.
// Returns 0 on success. Free *out_tokens with omnivoice_free_ref_tokens.
// On failure valid output arguments are set to NULL and zero.
int omnivoice_generate(
    struct omnivoice_context * ctx,
    const char * text,
    const char * language,           // nullable
    const char * ref_text,           // nullable
    const int32_t * ref_tokens,      // nullable, shape [C * T]
    int ref_n_codebooks,
    int ref_n_frames,
    const char * instruct,           // nullable
    struct omnivoice_params params,
    int32_t ** out_tokens,           // output
    int * out_n_codebooks,           // output
    int * out_n_frames);             // output

// ---------------------------------------------------------------------------
// Higgs Audio V2 decoder
// ---------------------------------------------------------------------------

// Older token-only models do not contain the decoder weights.
bool omnivoice_has_decoder(const struct omnivoice_context * ctx);

// Decode codebook-major [8, T] tokens to raw mono float samples at 24 kHz.
// Returns 0 on success. Free the 960*T samples with omnivoice_free_audio.
int omnivoice_decode_audio(
    struct omnivoice_context * ctx,
    const int32_t * tokens,
    int n_codebooks,
    int n_frames,
    float ** out_samples,
    int * out_n_samples);

void omnivoice_free_audio(float * samples);

// Save mono samples as 24 kHz PCM16 WAV, peak-normalized like the Python helper.
int omnivoice_save_wav(const char * path, const float * samples, int n_samples);

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

// Get the model's audio sampling rate (typically 24000).
int omnivoice_get_sample_rate(struct omnivoice_context * ctx);

// Runtime ggml version. Query the selected device with omnivoice_backend_name.
const char * omnivoice_print_system_info(void);

#ifdef __cplusplus
}
#endif

#endif // OMNIVOICE_H
