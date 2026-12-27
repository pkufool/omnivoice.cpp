# omnivoice.cpp

C/C++ inference for [OmniVoice](https://github.com/k2-fsa/OmniVoice) multilingual text-to-speech with voice cloning.

- Plain C/C++ implementation based on [ggml](https://github.com/ggml-org/ggml)
- Native text-to-WAV inference with no Python or PyTorch runtime dependency
- Mixed F16 / F32 precision
- Iterative masked decoding with Classifier-Free Guidance
- Support for CPU inference (GPU backends coming soon)
- [C-style API](include/omnivoice.h)

## Overview

OmniVoice is a transformer TTS model built on Qwen3-0.6B.

- **Voice cloning** — clone a speaker's voice from a short reference audio clip
- **Voice design** — describe the desired voice style with a text instruction
- **Auto voice** — let the model pick a voice automatically
- **Multilingual** — supports 600+ languages

The model uses **iterative masked decoding**. It starts with fully masked audio tokens and progressively unmasks the most confident ones over 32 steps by default. A [Higgs Audio V2](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer) neural codec tokenizer handles conversion between audio waveforms and discrete tokens.

The [C API](include/omnivoice.h) exposes [CPU inference](src/omnivoice.cpp) and a [Qwen byte-level BPE tokenizer](src/tokenizer.cpp). The [Higgs encoder](src/higgs-encoder.cpp) turns a reference WAV into voice tokens. The [Higgs decoder](src/higgs.cpp) converts generated tokens into a waveform on the CPU. The CLI writes 24 kHz mono PCM16 WAV files or saves the tokens for later use.

## Quick Start

### Build

Install CMake, a C++17 compiler, and the ICU development libraries for Unicode normalization and tokenization. On macOS use `brew install cmake icu4c`. On Debian or Ubuntu use `sudo apt install cmake g++ libicu-dev`.

```bash
git clone https://github.com/pkufool/omnivoice.cpp.git
cd omnivoice.cpp

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The CLI binary will be at `build/bin/omnivoice-cli`. The tests use a tiny generated model and run offline. The converter test runs when Python, NumPy, and safetensors are available.

### Convert Model

Run the converter once with a Hugging Face model ID or a local directory. It packages the transformer, text tokenizer, Higgs encoder and decoder in one binary. For local conversion, keep `audio_tokenizer/config.json` and `audio_tokenizer/model.safetensors` under the checkpoint directory, or pass `--codec /path/to/audio_tokenizer`. Reconvert older models to use WAV references. Previously saved token files still work.

```bash
python -m pip install numpy safetensors huggingface_hub

python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice \
    --output models/omnivoice-model.bin
```

- `--ftype 0` for float32 transformer weights. Use this for comparisons with the PyTorch float32 model.
- `--ftype 1` for float16 transformer weights (default). Reduced precision saves memory and can change which tokens are selected.
- `--no-encoder` for text-to-WAV synthesis and voice cloning with saved reference tokens.
- `--no-codec` for a smaller, token-only model. Local checkpoints without an audio tokenizer also produce token-only models by default.

Both codec paths use float32 weights. The decoder adds about 82 MiB and the encoder adds about 618 MiB. The full model with an F16 transformer is about 1.83 GiB.

To check a full conversion against known PyTorch encoder IDs, enable the optional integration test.

```bash
cmake -B build -DOMNIVOICE_TEST_MODEL="$PWD/models/omnivoice-model.bin"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Generate Speech

The [Higgs codec](https://huggingface.co/k2-fsa/OmniVoice/blob/main/audio_tokenizer/config.json) uses 25 frames per second at 24 kHz. For a fixed duration, use `--duration` in seconds. Otherwise, the model estimates duration from text, reference audio length, and `--speed`.

**Auto voice** requires only the target text.

```bash
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    -t "Hello, this is a test of the OmniVoice text-to-speech system." \
    --language en \
    -o output.wav
```

**Voice cloning** runs in one command. Use a clean recording of a single speaker, ideally 3–10 seconds long. Supply the words spoken in the recording as `--ref-text` and the new sentence as `-t`. The CLI does not transcribe the recording.

```bash
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    --ref-audio ref.wav \
    --ref-text "The morning sun was just beginning to shine through the trees." \
    -t "I could hear the birds singing outside my window." \
    --language en \
    -o clone.wav
```

The reader supports 8-, 16-, 24- and 32-bit PCM and 32-bit float WAV. It averages channels to mono, resamples to 24 kHz and drops any incomplete final 40 ms frame, matching `scripts/extract-ref-tokens.py`. Use a recording with little background noise or leading silence. The encoder processes the audio without automatic silence trimming or loudness adjustment.

**Voice design** takes a description of the desired voice.

```bash
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    -t "Hello, this is a test of voice design." \
    --instruct "female, low pitch, british accent" \
    --language en \
    -o output.wav
```

### Save or reuse audio tokens

To reuse a voice, encode its reference clip once. In the cloning command, replace `--ref-audio ref.wav` with `--ref-tokens ref.bin` and keep the same transcript.

```bash
./build/bin/omnivoice-cli -m models/omnivoice-model.bin --encode-audio ref.wav -o ref.bin
```

Use `-o output.bin` to keep the generated codebook IDs. Decode an existing file without running the transformer again with a decoder-equipped model.

```bash
./build/bin/omnivoice-cli -m models/omnivoice-model.bin --decode-tokens output.bin -o output.wav
```

### C API

Check `omnivoice_has_encoder`, then call `omnivoice_encode_wav` for a WAV path or `omnivoice_encode_audio` for mono float PCM. Pass the returned tokens, dimensions and transcript to `omnivoice_generate`. The same reference tokens can be reused across requests.

Check `omnivoice_has_decoder`, then pass the output of `omnivoice_generate` to `omnivoice_decode_audio` for raw mono float samples. Use `omnivoice_save_wav` to normalize the peak to 0.9 and write PCM16. Release the samples with `omnivoice_free_audio` and the tokens with `omnivoice_free_ref_tokens`.

For comparisons with PyTorch, the optional Python scripts accept `--model /path/to/OmniVoice`. They require torch, torchaudio, transformers 5.3 and soundfile.

For deterministic comparisons with greedy decoding, set both `--pos-temp 0` and `--class-temp 0`. A positive class temperature samples from the top 10% of token scores in each codebook.

## Full CLI Usage

```
usage: omnivoice-cli [options]

options:
  -h,  --help              show this help message
  -m,  --model PATH        path to ggml model file (required)
  -t,  --text TEXT         text to synthesize
       --encode-audio PATH  encode a reference WAV to a token file
       --decode-tokens PATH  decode an existing token file instead of using --text
  -o,  --output PATH       .wav for 24 kHz mono audio or .bin for tokens (required)
       --ref-audio PATH    reference WAV for voice cloning
       --ref-tokens PATH   pre-extracted reference audio tokens
       --ref-text TEXT      reference text for voice cloning
       --language LANG      language code (e.g., en, zh)
       --instruct TEXT      voice design instruction
       --num-step INT       iterative decoding steps (default: 32)
       --guidance-scale F   CFG scale (default: 2.0)
       --speed F            speed factor (default: 1.0)
       --duration F         fixed duration in seconds (default: auto)
       --t-shift F          time-step shift (default: 0.1)
       --layer-penalty F    layer penalty factor (default: 5.0)
       --pos-temp F         position temperature (default: 5.0)
       --class-temp F       class temperature (default: 0.0)
       --no-denoise         disable denoise token
       --threads INT        number of threads (default: 4)
```

## Project Structure

```
omnivoice.cpp/
├── CMakeLists.txt                       # Top-level build
├── ggml/                                # ggml backend library
├── include/
│   └── omnivoice.h                      # Public C API
├── src/
│   ├── omnivoice.cpp                    # Model loading, graph, inference
│   ├── higgs.h / higgs.cpp               # Higgs codec and DAC waveform decoder
│   ├── higgs-encoder.cpp                 # DAC, HuBERT and residual vector quantization
│   ├── audio.h / wav.cpp                 # WAV I/O and resampling
│   └── tokenizer.h / tokenizer.cpp       # Unicode BPE and duration estimation
├── tests/                               # Offline API and CLI tests
├── examples/
│   ├── common.h / common.cpp            # CLI argument parsing
│   └── cli/
│       └── cli.cpp                      # omnivoice-cli binary
├── models/
│   └── convert-omnivoice-to-ggml.py     # Safetensors -> ggml conversion
└── scripts/
    ├── extract-ref-tokens.py            # Higgs encode: WAV -> token file
    └── decode-audio-tokens.py           # Higgs decode: token file -> WAV
```

## How It Works

### Architecture

OmniVoice wraps a Qwen3-0.6B transformer with audio-specific layers. Its [model configuration](https://huggingface.co/k2-fsa/OmniVoice/blob/main/config.json) uses 16 query heads of width 128 and a hidden size of 1024.

| Component | Description |
| --- | --- |
| Text Embeddings | Standard LLM token embeddings (Qwen3 vocabulary) |
| Audio Embeddings | Maps 8 codebook x 1025 audio tokens to hidden states |
| Qwen3 Backbone | 28-layer transformer with GQA, QK-norm, RoPE, SwiGLU |
| Audio Head | Projects hidden states to 8 x 1025 audio logits |

### Inference Pipeline

```
Text + optional reference transcript and WAV
       │
       ▼
┌──────────────┐
│  Tokenize    │  BPE text tokenizer + optional Higgs reference encoder
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────────┐
│  Iterative Masked Decoding (32 steps)    │
│                                          │
│  For each step:                          │
│    1. Forward pass (Qwen3 transformer)   │
│    2. Classifier-Free Guidance           │
│    3. Unmask top-k confident tokens      │
└──────┬───────────────────────────────────┘
       │
       ▼
┌──────────────┐
│  Decode      │  Higgs decoder (ggml) -> PCM -> WAV
└──────────────┘
```

### Token File Format

The input and output token files use little-endian 32-bit integers. Token IDs range from 0 to 1023. Each codebook stores all its frames contiguously.

```
[num_codebooks : int32]    # 8
[num_frames    : int32]    # T (time frames)
[tokens        : int32[]]  # C * T values, row-major (codebook-first)
```

### ggml Model Format

The model file uses the following layout. The loader reads the attention head dimension from the query normalization weights.

```
[magic      : uint32]     # 0x6f6d6e69 ("omni")
[hparams    : struct]     # n_vocab, hidden_size, n_head, n_kv_head, n_layer, ...
[vocabulary : ...]        # n_vocab tokens + BPE merges
[tensors    : ...]        # (n_dims, name_len, ftype, dims[], name, data) per tensor
```

The codec uses `higgs.*` tensor records. The optional `higgs.encoder.*` weights include a 24 kHz DAC acoustic encoder and a 16 kHz HuBERT model. HuBERT processes the entire clip, averaging its 13 hidden states and selecting every other time step. The encoder combines both feature streams and quantizes the residual in eight stages using the shared codebooks.

The decoder looks up the eight codebooks, sums the projected embeddings, and runs the DAC waveform decoder in overlapping chunks. Each frame yields 960 samples. Training-only tensors are omitted.

## Limitations

- Reference audio must contain at least one 40 ms frame. The 60-second maximum bounds memory use for HuBERT. Input rates from 1 kHz through 384 kHz and up to 32 channels are supported.
- Inference currently runs on the CPU with F16 or F32 weights.

## Acknowledgements

- [OmniVoice](https://github.com/k2-fsa/OmniVoice) — the original PyTorch model by Xiaomi / k2-fsa
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) — architecture reference for ggml-based inference
- [ggml](https://github.com/ggml-org/ggml) — the tensor computation library powering the inference
- [Higgs Audio V2 Tokenizer](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer) — neural audio codec

## License

[Apache License 2.0](LICENSE)
