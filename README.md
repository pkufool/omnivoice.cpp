# omnivoice.cpp

High-performance C/C++ inference for [OmniVoice](https://github.com/k2-fsa/OmniVoice) multilingual text-to-speech with voice cloning:

- Plain C/C++ implementation based on [ggml](https://github.com/ggml-org/ggml)
- No runtime dependencies on Python or PyTorch
- Mixed F16 / F32 precision
- Iterative masked decoding with Classifier-Free Guidance
- Support for CPU inference (GPU backends coming soon)
- [C-style API](include/omnivoice.h)

## Overview

OmniVoice is a pure-transformer TTS model built on Qwen3-0.6B. It supports:

- **Voice cloning** — clone a speaker's voice from a short reference audio clip
- **Voice design** — describe the desired voice style with a text instruction
- **Auto voice** — let the model pick a voice automatically
- **Multilingual** — supports 600+ languages

The model uses **iterative masked decoding**: rather than generating tokens one by one, it starts with fully masked audio tokens and progressively unmasks the most confident ones over 32 steps. A [Higgs Audio V2](https://huggingface.co/eustlb/higgs-audio-v2-tokenizer) neural codec tokenizer handles conversion between audio waveforms and discrete tokens.

The entire model implementation is contained in [omnivoice.h](include/omnivoice.h) and [omnivoice.cpp](src/omnivoice.cpp).

## Quick Start

### Build

```bash
git clone https://github.com/example/omnivoice.cpp.git
cd omnivoice.cpp

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The CLI binary will be at `build/bin/omnivoice-cli`.

### Convert Model

Convert the OmniVoice PyTorch model to ggml format:

```bash
pip install torch transformers huggingface_hub

python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice \
    --output models/omnivoice-model.bin
```

Options:
- `--ftype 0` for float32 weights (larger, slightly more accurate)
- `--ftype 1` for float16 weights (default, smaller)

### Generate Speech

**Auto voice** (simplest — no reference audio needed):

```bash
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    -t "Hello, this is a test of the OmniVoice text-to-speech system." \
    --language en \
    -o output.bin
```

**Voice cloning** (clone a speaker from reference audio):

```bash
# Step 1: Extract reference audio tokens
pip install torchaudio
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

**Voice design** (describe the voice style):

```bash
./build/bin/omnivoice-cli \
    -m models/omnivoice-model.bin \
    -t "Hello, this is a test of voice design." \
    --instruct "young female, warm and friendly tone" \
    --language en \
    -o output.bin
```

### Decode to Audio

The CLI outputs a binary token file. Decode it to WAV using the Python helper:

```bash
python scripts/decode-audio-tokens.py --input output.bin --output output.wav
```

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
│   └── omnivoice.cpp                    # Core: model loading, graph, inference
├── examples/
│   ├── common.h / common.cpp            # CLI argument parsing
│   └── cli/
│       └── cli.cpp                      # omnivoice-cli binary
├── models/
│   └── convert-omnivoice-to-ggml.py     # PyTorch -> ggml conversion
└── scripts/
    ├── extract-ref-tokens.py            # Higgs encode: WAV -> token file
    └── decode-audio-tokens.py           # Higgs decode: token file -> WAV
```

## How It Works

### Architecture

OmniVoice wraps a Qwen3-0.6B transformer with audio-specific layers:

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

The binary token file used for input (reference tokens) and output:

```
[num_codebooks : int32]    # 8
[num_frames    : int32]    # T (time frames)
[tokens        : int32[]]  # C * T values, row-major (codebook-first)
```

### ggml Model Format

The ggml binary model file contains:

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
- [Higgs Audio V2 Tokenizer](https://huggingface.co/eustlb/higgs-audio-v2-tokenizer) — neural audio codec

## License

MIT
