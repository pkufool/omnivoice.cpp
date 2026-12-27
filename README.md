# omnivoice.cpp

C/C++ inference for [OmniVoice](https://github.com/k2-fsa/OmniVoice) multilingual text-to-speech with voice cloning.

- Plain C/C++ implementation based on [ggml](https://github.com/ggml-org/ggml)
- No Python or PyTorch dependency for text-to-token inference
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

The [C API](include/omnivoice.h) exposes [CPU inference](src/omnivoice.cpp) and a [Qwen byte-level BPE tokenizer](src/tokenizer.cpp). The CLI writes audio tokens. The Python helpers convert between tokens and WAV files.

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

The converter reads the OmniVoice safetensors checkpoint and its `tokenizer.json`. You can supply a Hugging Face model ID or a local directory. Reconvert older binaries if the loader reports missing BPE merges.

```bash
python -m pip install numpy safetensors huggingface_hub

python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice \
    --output models/omnivoice-model.bin
```

- `--ftype 0` for float32 weights. Use this for comparisons with the PyTorch float32 model.
- `--ftype 1` for float16 weights (default). Reduced precision saves memory and can change which tokens are selected.

### Generate Speech

Install the Python dependencies for WAV decoding and reference audio extraction once. Python 3.12, PyTorch 2.8, and Transformers 5.3 are a tested combination.

```bash
python -m pip install torch torchaudio "transformers>=5.3" soundfile
```

The [Higgs codec](https://huggingface.co/k2-fsa/OmniVoice/blob/main/audio_tokenizer/config.json) uses 25 frames per second at 24 kHz. For a fixed duration, use `--duration` in seconds. Otherwise, the model estimates duration from text, reference audio length, and `--speed`.

**Auto voice** requires only the target text.

```bash
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    -t "Hello, this is a test of the OmniVoice text-to-speech system." \
    --language en \
    -o output.bin
```

**Voice cloning** uses reference audio and its transcript.

```bash
# Step 1: Extract reference audio tokens
python scripts/extract-ref-tokens.py --audio ref.wav --output ref.bin

# Step 2: Generate with voice cloning
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    -t "Hello, this is a test of voice cloning." \
    --ref-tokens ref.bin \
    --ref-text "This is the reference transcript." \
    --language en \
    -o output.bin
```

**Voice design** takes a description of the desired voice.

```bash
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    -t "Hello, this is a test of voice design." \
    --instruct "female, low pitch, british accent" \
    --language en \
    -o output.bin
```

### Decode to Audio

Decode the binary token file to a WAV file. Both Python helpers also accept `--model /path/to/OmniVoice` for a local checkpoint containing the `audio_tokenizer/` directory.

```bash
python scripts/decode-audio-tokens.py --input output.bin --output output.wav
```

For deterministic comparisons with greedy decoding, set both `--pos-temp 0` and `--class-temp 0`. A positive class temperature samples from the top 10% of token scores in each codebook.

## Full CLI Usage

```
usage: omnivoice-cli [options]

options:
  -h,  --help              show this help message
  -m,  --model PATH        path to ggml model file (required)
  -t,  --text TEXT         text to synthesize (required)
  -o,  --output PATH       output token file path (required)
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
Text + Ref Audio
       │
       ▼
┌──────────────┐
│  Tokenize    │  BPE text tokenizer + Higgs audio encoder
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
│  Decode      │  Higgs audio decoder: tokens -> WAV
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

## Limitations

- **Audio decode requires Python**: The Higgs audio tokenizer decode step currently uses a Python script. A future version will implement the Higgs decoder in C++ for fully standalone operation.
- **CPU only**: GPU backends (CUDA, Metal) will be enabled via ggml in future versions.
- **No quantization yet**: Weights are stored as F16 or F32. ggml quantization (Q4, Q8) support is planned.

## Acknowledgements

- [OmniVoice](https://github.com/k2-fsa/OmniVoice) — the original PyTorch model by Xiaomi / k2-fsa
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) — architecture reference for ggml-based inference
- [ggml](https://github.com/ggml-org/ggml) — the tensor computation library powering the inference
- [Higgs Audio V2 Tokenizer](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer) — neural audio codec

## License

[Apache License 2.0](LICENSE)
