# omnivoice.cpp

**English** · [简体中文](README.zh-CN.md)

Generate speech locally from UTF-8 text with [OmniVoice](https://github.com/k2-fsa/OmniVoice). One C++17 command handles automatic voice selection, voice design and voice cloning. It writes a **24 kHz mono PCM16 WAV**. For cloning, add a reference WAV and its transcript.

The runtime uses [ggml](https://github.com/ggml-org/ggml) and ICU. It runs on the CPU or a GPU through [Metal](#apple-gpu-metal), [CUDA or Vulkan](#cuda-and-vulkan). After conversion, the standalone CMake CLI runs offline without Python or PyTorch. The [Python package](#python) includes the CLI, an [HTTP server](#http-service) and bindings for the same native engine.

[Build](#build) · [Convert the model](#convert-the-model) · [Generate speech](#generate-speech) · [Python](#python) · [HTTP service](#http-service) · [CLI options](#cli-options) · [Performance](#performance) · [Tests](#tests) · [Troubleshooting](#troubleshooting)

## Build

Install a C++17 compiler, CMake and the ICU development libraries. On macOS, install the Xcode Command Line Tools, then run the following with Homebrew.

```sh
brew install cmake icu4c
```

On Debian or Ubuntu, install the build tools and Python virtual environment support.

```sh
sudo apt update
sudo apt install build-essential cmake git libicu-dev python3-venv
```

Clone with Git to fetch the pinned ggml submodule, then build in Release mode. No separate ggml installation is needed.

```sh
git clone --recurse-submodules https://github.com/pkufool/omnivoice.cpp.git
cd omnivoice.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target omnivoice-cli -j
./build/bin/omnivoice-cli --help
```

For an existing checkout, run `git submodule update --init --recursive` from the repository root before configuring. Repeat it after pulling changes to the ggml pin. GitHub's source ZIP omits the submodule contents.

Run the remaining commands from the repository root. Keep the build directory intact when using the default shared-library build. The executable loads the native libraries from the build tree.

### CUDA and Vulkan

Enable the desired ggml backend at build time. Both options are off by default. The same model file works for CPU and GPU inference, including reference encoding and waveform decoding.

| Backend | Build requirements | CMake option |
| --- | --- | --- |
| NVIDIA CUDA | CUDA Toolkit with `nvcc`, NVIDIA driver and CMake 3.18 or newer. Keep ggml's CUDA flash attention enabled. | `-DGGML_CUDA=ON` |
| Vulkan | Vulkan headers, loader, compatible GPU driver and CMake 3.22.1 or newer. The first build fetches ggml's pinned shader compiler dependencies. | `-DGGML_VULKAN=ON` |

For example, build with CUDA and run an existing converted model. For Vulkan, replace `-DGGML_CUDA=ON` with `-DGGML_VULKAN=ON`. Pass both options to include both backends in one build.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build-gpu --target omnivoice-cli -j
./build-gpu/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en -t "I could hear the birds singing outside my window." -o speech.wav
```

For CUDA 11.8, the wheel builds use GCC 11 on Linux and MSVC 14.38 on Windows. Add `-DCMAKE_CUDA_ARCHITECTURES=75-virtual` to match the standard CUDA 11.8 wheels. Specifying a target avoids a Linux build failure when ggml targets Hopper and calls device functions missing from CUDA 11.8.

The default `--backend auto` tries **Metal on macOS, CUDA on NVIDIA GPUs, then Vulkan**. It selects the first visible device that supports the model's attention operation and initializes successfully. If none qualifies, it uses the CPU. The CLI reports the selected device, such as `Metal MTL0`, `CUDA0`, `Vulkan0` or `CPU`. The weights and each inference graph must fit on that device.

Use `--backend gpu` to require a GPU or `--backend cuda`, `--backend vulkan` or `--backend metal` to require a specific backend. All four options fail if no matching GPU is available. For GPU-only measurements, pass `--cli build-gpu/bin/omnivoice-cli --backend gpu` to the [benchmark script](#reproduce-the-benchmark).

#### Older NVIDIA GPUs

Both standard CUDA wheels require compute capability **7.5 or newer**. For Maxwell, Pascal or Volta GPUs with compute capability **5.2 through 7.2**, you can build a CUDA 11.8 wheel on GitHub. The driver must support CUDA 11.8 PTX.

1. Open [Actions → Older NVIDIA GPU wheels](https://github.com/pkufool/omnivoice.cpp/actions/workflows/legacy-cuda.yml). If you lack write access, open the same workflow in your fork and enable Actions there.
2. Click **Run workflow**, select **Linux**, **Windows** or **Both**, then click **Run workflow** to start the build.
3. When the run finishes, download `wheels-linux-x86_64-cu11-sm52` or `wheels-windows-amd64-cu11-sm52` under **Artifacts**. Unzip it and [install the wheel](#install-a-wheel-from-github-actions) matching your CPython version (3.9–3.15). Look for `+sm52` in the filename.

This manual workflow builds only the selected CUDA 11.8 wheels. It includes PTX for 5.2 and 7.5, checks both targets in each wheel and assembles the Maxwell kernels offline. The hosted runners test synthesis on CPU. Use `--backend cuda` with a [converted model](#convert-the-model) to test your GPU.

To **build locally**, use CUDA Toolkit 11.8 or 12.x. [CUDA 13 dropped compilation for GPUs older than Turing](https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0/).

Look up the GPU in [NVIDIA's legacy GPU table](https://developer.nvidia.com/cuda/gpus/legacy). Use its compute capability without the decimal point. The example targets a GTX 980 (5.2). Replace `52` with `61` for a GTX 1080 or `70` for a V100.

```sh
cmake -S . -B build-legacy -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52-virtual
cmake --build build-legacy --config Release --target omnivoice-cli -j 3
```

For the Python package, CLI and server, run this in a fresh virtual environment from the repository root. The local build uses the system CUDA libraries.

```sh
python -m pip install . -Ccmake.define.GGML_CUDA=ON -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=52-virtual
omnivoice-cli -m models/omnivoice.bin --backend cuda --language en -t "Hello from Maxwell." -o maxwell.wav
```

## Convert the model

If you have a full converted model, skip to [Generate speech](#generate-speech) and substitute its path for `models/omnivoice.bin`.

The [converter](models/convert-omnivoice-to-ggml.py) downloads the required files from [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) and packs the transformer, text tokenizer and both Higgs Audio V2 codec paths into one model. Allow space for the original checkpoint and the converted file.

```sh
python3 -m venv build/venv
build/venv/bin/python -m pip install numpy safetensors huggingface_hub
build/venv/bin/python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice \
    --output models/omnivoice.bin
```

For offline conversion pass `--model /path/to/OmniVoice`. A local checkpoint has this layout. Sharded transformer weights named `model-*-of-*.safetensors` also work.

```text
OmniVoice/
├── config.json
├── tokenizer.json
├── model.safetensors
└── audio_tokenizer/
    ├── config.json
    └── model.safetensors
```

| Converter option | Effect |
| --- | --- |
| `--codec PATH` | Read the two codec files from another local directory. |
| `--ftype f16` / `1` | Default. Store transformer matrices in F16. The full model is about 1.83 GiB. |
| `--ftype f32` / `0` | Store transformer matrices in F32 for precision comparisons. This uses more memory and may change generation. |
| `--codec-ftype f32` / `f16` / `q8_0` | Select Higgs encoder and decoder precision independently of the transformer. Defaults to F32. |
| `--no-encoder` | Omit the reference encoder (about 618 MiB at F32) for automatic voice selection or voice design. This model cannot clone a WAV reference. |

The decoder is always included. The `.bin` file is the model loaded with `-m`. The CLI accepts text and an optional reference WAV, and only writes WAV files.

### Integer quantization

Start with **Q8_0** for a smaller model and faster inference on the CPU tested below. Try Q4_0 or Q4_K to prioritize file size. Other supported values for `--ftype` are `q5_0`, `q5_k` and `q6_k`. Names are case insensitive.

Build the project first. The converter calls the project's ggml quantizers directly on the original checkpoint. This example keeps voice cloning enabled.

```sh
build/venv/bin/python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice --ftype q8_0 \
    --output models/omnivoice-q8_0.bin

./build/bin/omnivoice-cli -m models/omnivoice-q8_0.bin \
    --threads 8 --num-step 8 --language en \
    -t "I could hear the birds singing outside my window." -o quantized.wav
```

The converter locates the shared `ggml-base` library under the default `build` directory. For a custom build pass `--ggml-lib /path/to/libggml-base.so` (use `.dylib` on macOS). For a static runtime build, use a separate `-DBUILD_SHARED_LIBS=ON` build for conversion.

Integer `--ftype` values quantize the Qwen text embedding and layer projections. The audio embedding and prediction head stay in F16 and normalization parameters stay in F32. Matrices whose row width does not fit the block size fall back to F16. On supported CPUs ggml repacks eligible weights at load time for faster matrix multiplication. Other CPUs use the standard quantized kernels. Inference uses the same CLI options as a floating-point model.

### Higgs codec precision

For voice cloning, start with a **Q8_0 transformer and F16 Higgs**. This combination kept about 99% of the reference indices unchanged in the [codec comparison](#higgs-codec-comparison). To reduce the file size further, change `--codec-ftype` to `q8_0`. Use the default `f32` for exact comparisons with the original codec.

```sh
build/venv/bin/python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice --ftype q8_0 --codec-ftype f16 \
    --output models/omnivoice-q8_0-higgs-f16.bin
```

The converter reduces the precision of the decoder convolutions, HuBERT, the semantic encoder and the later acoustic encoder blocks. The acoustic input and first two blocks stay in F32 because rounding there can change many reference indices. The codebooks, their projections, the fusion layers, biases, normalization and Snake parameters also stay in F32. With `--no-encoder`, the setting applies only to the decoder. Rebuild the runtime before loading a reduced-precision codec.

## Generate speech

If you [installed a wheel](#python), activate its environment and replace `./build/bin/omnivoice-cli` with `omnivoice-cli` in the examples below.

### Apple GPU (Metal)

On macOS, `--backend auto` tries Metal first. If Metal is unavailable, it checks [CUDA and Vulkan](#cuda-and-vulkan) before falling back to CPU.

Metal runs the transformer, Higgs reference encoder and waveform decoder. Tokenization, sampling, audio resampling and WAV I/O stay on the CPU. Both backends read the same model files.

```sh
./build/bin/omnivoice-cli -m models/omnivoice-q8_0-higgs-f16.bin \
    --num-step 8 --language en \
    -t "I could hear the birds singing outside my window." -o metal.wav
```

Use `--backend cpu` to force CPU or `--backend metal` to require Metal and fail if unavailable. Automatic selection happens once at model load. If a later operation fails, the CLI reports the error and you can retry with `--backend cpu`.

ggml enables Metal by default on macOS. Initial shader compilation can add several seconds to the first run. To re-enable Metal in a build initially configured without it, run `cmake -S . -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON` and rebuild. Embedding the shaders avoids a dependency on the standalone Metal compiler. To disable Metal, use `-DGGML_METAL=OFF`.

### Automatic voice selection

```sh
./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en -t "Hello, this is my first local speech sample." \
    -o hello.wav

./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language zh -t "你好，欢迎使用本地语音合成。" \
    -o hello-zh.wav
```

### Voice cloning

Use a clean recording of one speaker, ideally 3–10 seconds long. Give the **words in the recording** to `--ref-text` and the **new sentence** to `-t`. The CLI can run without a transcript but has no automatic transcription. An accurate transcript also helps it estimate speaking rate.

To try the full pipeline without recording a speaker, first create a synthetic reference. You can replace this step with your own WAV and matching transcript.

```sh
./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en --duration 4.16 \
    -t "The morning sun was just beginning to shine through the trees." \
    -o reference.wav

./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en \
    --ref-audio reference.wav \
    --ref-text "The morning sun was just beginning to shine through the trees." \
    -t "I could hear the birds singing outside my window." \
    -o clone.wav
```

The WAV reader accepts 8-, 16-, 24- and 32-bit integer PCM and 32-bit float, 1–32 channels, and sample rates from 1 to 384 kHz. It averages channels, resamples to 24 kHz and discards an incomplete final 40 ms frame. References must contain at least one frame and can be up to 60 seconds. Trim long silences and adjust very quiet recordings before use. The encoder does neither automatically.

### Voice design

Describe the desired voice in `--instruct`. Use `-t` for the words to speak.

```sh
./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en --instruct "female, low pitch, british accent" \
    -t "The train will arrive at platform three." \
    -o designed.wav
```

## Python

Every wheel installs the `omnivoice_cpp` module and two commands, **`omnivoice-cli`** and **`omnivoice-server`**. Pip installs NumPy, aiohttp and Pydantic automatically. Both commands use the wheel's Python interpreter and share one native extension. The CLI runs the same C++ code and accepts the same [options](#cli-options) as the standalone executable.

### Install a wheel from GitHub Actions

Open a successful [Python wheels run](https://github.com/pkufool/omnivoice.cpp/actions/workflows/wheels.yml), download the `wheels-<platform>` artifact and unzip it. In your virtual environment, install the file matching your CPython version. For example, on Windows x64 with Python 3.12, run this from the extracted folder.

```sh
python -m pip install ./omnivoice_cpp-0.1.0-cp312-cp312-win_amd64.whl
omnivoice-cli --help
omnivoice-server --help
```

The [workflow](.github/workflows/wheels.yml) builds regular CPython 3.9–3.15 wheels for Linux (glibc 2.28+, x86-64 and Arm64), macOS 15+ (Apple Silicon and Intel) and Windows x64. All include the CPU backend, ggml and ICU. macOS wheels also include Metal. Download or [convert the model](#convert-the-model) separately.

With a converted model, generate a WAV or start the [HTTP service](#http-service) from the activated environment.

```sh
omnivoice-cli -m models/omnivoice.bin -t "Hello from OmniVoice." --language en -o hello.wav
omnivoice-server models/omnivoice.bin --port 8000
```

Linux x86-64 and Windows x64 also have separate GPU artifacts. **Install one variant per virtual environment.** They all provide `import omnivoice_cpp`. Use `pip install` with the chosen wheel file and let pip resolve its dependencies.

| Artifact suffix | Distribution | GPU support |
| --- | --- | --- |
| None | `omnivoice-cpp` | Metal on macOS |
| `-cu11` | `omnivoice-cpp-cu11` | NVIDIA compute capability 7.5+ with a driver supporting CUDA 11.8 PTX |
| `-cu12` | `omnivoice-cpp-cu12` | NVIDIA compute capability 7.5+ with a driver supporting CUDA 12.8 PTX |
| `-vulkan` | `omnivoice-cpp-vulkan` | Vulkan with a compatible GPU driver |

For [older NVIDIA GPUs](#older-nvidia-gpus), use the manual workflow or build locally. For compute capability 7.5 or newer, check the CUDA version reported by `nvidia-smi`. Use `cu12` for CUDA 12.8 or newer (including 13.x), or `cu11` for CUDA 11.8 through 12.7.

The driver compiles PTX at runtime. `cu11` targets 7.5 and `cu12` targets 7.5, 8.0 and 9.0. [Older drivers may lack the required PTX support](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html). Pip installs the matching CUDA runtime and cuBLAS. You don't need a system CUDA Toolkit to use a wheel.

`python -c "import omnivoice_cpp as ov; print(ov.compiled_backends)"` lists the backends in the installed wheel. `model.backend` reports the device actually selected. Use `backend="cuda"` or `backend="vulkan"` to require that backend. The default `auto` can fall back to CPU.

The manual build runs `python .github/wheels/configure.py cu11 --include-sm52` before cibuildwheel in a disposable checkout. The helper rewrites `pyproject.toml` and adds `+sm52` to the wheel version. Standard builds omit this option.

Pushing a `v*` tag or updating the `ci/wheels` branch starts a build. You can also use **Actions → Python wheels → Run workflow**. Before upload, CI installs each wheel, checks both commands and compares the CLI's WAV with the Python API's output on a small synthetic model. The workflow stores artifacts on GitHub and does not publish to PyPI.

### Build from source

From a checkout with the ggml submodule and [build dependencies](#build), use Python 3.9+ with development headers. In a virtual environment, run the following from the repository root.

```sh
python -m pip install .
```

This builds the [pybind11 extension](python/bindings.cpp) and installs both commands. The local wheel includes the native engine and ggml. It uses the system ICU libraries and the same [converted model](#convert-the-model) as the CLI. Metal is enabled by default on macOS. For CUDA or Vulkan, add `-Ccmake.define.GGML_CUDA=ON` or `-Ccmake.define.GGML_VULKAN=ON` to the pip command. The Python build has its own CMake configuration.

### Generate speech in Python

```python
from omnivoice_cpp import OmniVoice, save_wav

with OmniVoice("models/omnivoice.bin", backend="auto", n_threads=4) as model:
    print(model.backend, model.sample_rate)
    audio = model.generate("Good morning, everyone.", language="en", num_step=8)

save_wav("hello.wav", audio)
```

`generate()` returns a one-dimensional NumPy `float32` array of raw mono samples at 24 kHz. It stays valid after the model closes. `save_wav()` uses the CLI's peak normalization and PCM16 writer. Reuse a model for multiple sentences. Inference releases the Python GIL and calls on one model run serially. Use `with` or call `close()` to release the weights.

For a single clone, pass `ref_audio="reference.wav"` and `ref_text="..."` to `generate()`. To reuse the voice, encode it once with a model that has the Higgs encoder. You can also pass `(mono_float_samples, sample_rate)` in place of the WAV path.

```python
from omnivoice_cpp import OmniVoice, save_wav

with OmniVoice("models/omnivoice.bin") as model:
    prompt = model.create_voice_clone_prompt(
        "reference.wav", "The morning sun was just beginning to shine through the trees."
    )
    for i, text in enumerate(["Hello again.", "How was your trip?"]):
        audio = model.generate(text, language="en", voice_clone_prompt=prompt)
        save_wav(f"line-{i}.wav", audio)
```

The [synthesis and voice design example](examples/python/synthesize.py) writes `speech.wav` and `designed.wav`. The [cloning example](examples/python/clone_voice.py) uses the first file as a synthetic reference. Both examples use 8 steps for a quick run. The API defaults to 32. See the [Python signatures](python/omnivoice_cpp.pyi) for all generation controls.

```sh
python examples/python/synthesize.py models/omnivoice.bin
python examples/python/clone_voice.py models/omnivoice.bin speech.wav \
    "The morning sun was just beginning to shine through the trees."
```

## HTTP service

After [installing the Python package](#python), start the server with a converted model.

```sh
omnivoice-server models/omnivoice.bin --backend auto --workers 2 --queue-size 32
```

The [asyncio service](python/omnivoice_server.py) listens on `127.0.0.1:8000` by default. Use `--host` and `--port` to change the address. The service has no built-in authentication or TLS. Keep it on a trusted network or put it behind an authenticated HTTPS proxy.

In another terminal, check readiness and request speech. Each successful response contains a complete 24 kHz mono PCM16 WAV.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"text":"Good morning.","language":"en","num_step":8}' -o greeting.wav
```

### Voices and request options

For repeated cloning, use a model with the encoder and supply `--voice NAME WAV TRANSCRIPT` at startup. Repeat the option for more voices. Each prompt is encoded once and shared across the workers.

```sh
omnivoice-server models/omnivoice.bin --voice host speech.wav \
  "The morning sun was just beginning to shine through the trees."
```

Send `{"text":"Welcome back.","voice":"host"}` to the same endpoint. For a one-off clone, send `ref_audio` as a base64-encoded PCM16 WAV with an optional `ref_text` transcript. The WAV must be mono or stereo, 8–48 kHz and 0.04–15 seconds long. The service accepts audio bytes only and never opens client-supplied paths. Choose either `voice` or `ref_audio`.

| JSON field | Meaning |
| --- | --- |
| `text` or `input` | Required, 1–500 characters. |
| `language`, `instruct` | Optional language code and voice description. |
| `num_step` | 1–64, default 8 for HTTP. Higher values cost more inference time. |
| `duration`, `speed` | Seconds, default 0 for estimation. Speed ranges from 0.5 to 2 and applies to estimates only. |
| `guidance_scale`, `denoise` | Guidance from 0 to 20 (default 2) and reference denoising (default true). |
| `model`, `response_format` | Optional, only `"omnivoice"` and `"wav"` are supported. |

The server accepts uncompressed JSON up to 2 MiB. It rejects invalid fields with HTTP 400 and oversized bodies with 413. `--max-duration` defaults to 30 seconds and applies to fixed and estimated lengths before generation. Python callers can use the same guard with `generate(..., max_duration=30)`.

### Concurrency and load testing

The event loop handles HTTP while worker threads run inference and encode WAVs. Each `--workers` slot loads an independent copy of the model. Start with one (the default) and check memory before adding more. On CPU, `--threads` sets ggml threads **per worker** (default 4). Two workers with four threads each can use eight CPU threads.

`GET /health` reports the selected devices, active and waiting counts, queue size, encoder availability and named voices. The service admits up to `workers + queue_size` requests, counting clients still sending their bodies. By default 32 extra requests can wait up to 30 seconds for a worker. A full queue or expired `--queue-timeout` returns HTTP 503 with `Retry-After: 1`. Use backoff with jitter when retrying. A disconnected waiting request leaves the queue. An active native call keeps its slot until it finishes.

Run the [async client](examples/python/http_client.py) from the checkout to measure your deployment. It reports completed requests per second, p95 latency, busy responses and aggregate RTF (elapsed wall time divided by total audio seconds).

```sh
python examples/python/http_client.py --requests 16 --concurrency 8 --output first.wav
```

On an M4 Pro with a warm Q8_0 transformer and F16 Higgs codec, two Metal workers handled a burst of 128 concurrent one-second requests in 26.35 seconds (8 steps, aggregate RTF 0.206). This run used `--workers 2 --queue-size 126 --queue-timeout 60` and `--requests 128 --concurrency 128`. A longer queue absorbs bursts but increases the wait for the last clients. For latency-sensitive traffic, keep the queue short.

## CLI options

| Option | Default | Meaning |
| --- | --- | --- |
| `-m, --model PATH` | Required | Converted model file. |
| `-t, --text TEXT` | Required | UTF-8 text to synthesize. Quote text with spaces. |
| `-o, --output PATH` | Required | Output file ending in `.wav`, case insensitive. An existing output is overwritten. |
| `--language LANG` | Unspecified | Target language code such as `en` or `zh`. |
| `--ref-audio PATH` | None | Reference WAV for cloning. Requires the full model. |
| `--ref-text TEXT` | None | Transcript of `--ref-audio`. |
| `--instruct TEXT` | None | Voice attributes for voice design. |
| `--duration F` | `0` | Positive values set the output length in seconds, in 40 ms frames. Zero enables estimation. |
| `--speed F` | `1.0` | Positive multiplier for estimated speaking rate. Above 1 produces shorter audio. A fixed duration takes precedence. |
| `--backend NAME` | `auto` | Try Metal (macOS), CUDA (NVIDIA), Vulkan, then CPU. Use `gpu` to require a GPU or select `cpu`, `metal`, `cuda` or `vulkan`. |
| `--threads INT` | `4` | CPU backend threads. Does not tune GPU kernels. |
| `--num-step INT` | `32` | Masked decoding steps. Fewer steps reduce work and can change intelligibility or speaker similarity. |
| `--guidance-scale F` | `2.0` | Classifier-free guidance strength. Zero skips the unconditional pass. |
| `--t-shift F` | `0.1` | Positive shift of the schedule that decides how many positions to fill each step. |
| `--layer-penalty F` | `5.0` | Reduces the selection priority of later codebooks. |
| `--pos-temp F` | `5.0` | Randomness when selecting positions to fill. |
| `--class-temp F` | `0.0` | Zero chooses the highest-scoring class. Positive values sample from the top 10% per codebook. |
| `--no-denoise` | Off | Omit the denoising instruction during cloning. |
| `-h, --help` | | Print usage and exit. |

For a greedy comparison set both temperatures to zero. If a sentence sounds rushed or ends early, increase `--duration` or lower `--speed` with automatic duration. Split long passages at sentence boundaries. The CLI synthesizes a complete utterance before writing the WAV.

## Performance

**Real-time factor (RTF) = elapsed seconds / generated audio seconds.** Lower is faster. An RTF of 0.5 means one second of work produces two seconds of audio.

- **Inference RTF** in the CLI includes reference reading and encoding when used, text processing, transformer generation and waveform decoding. It excludes loading the model and writing the WAV.
- **End-to-end RTF** from [scripts/benchmark.py](scripts/benchmark.py) times a fresh CLI process through exit, including startup, model loading, WAV writing and cleanup. It divides by the measured WAV duration. The reference clip never counts toward output duration.

### CPU vs. Metal

Apple M4 Pro, ggml 1.3.0, Release build, Q8_0 transformer with F16 Higgs. Each process produced 3.60 seconds of English speech. Cloning used a 4.16-second reference. We used 8 CPU threads and took the median of three fresh processes per case after one warm-up. The first Metal launch took 5.76 seconds to initialize and load the model, including shader compilation. Subsequent launches took about 0.30 seconds to load.

| Backend | Steps | Speech inference RTF | Speech end-to-end RTF | Cloning inference RTF | Cloning end-to-end RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8 | 0.3083 | 0.4087 | 0.6642 | 0.7666 |
| Metal | 8 | 0.1611 | 0.2505 | 0.2816 | 0.3736 |
| CPU | 32 | 1.1899 | 1.2978 | 2.0652 | 2.1695 |
| Metal | 32 | 0.5344 | 0.6270 | 0.8248 | 0.9192 |

At 32 steps, Metal reduced end-to-end cloning time from 7.81 to 3.31 seconds. For two 4.16-second references, Metal matched 830/832 CPU encoder indices in English and 829/832 in Mandarin. Small numerical differences can change the generated voice. To reproduce the comparison, use the [benchmark command](#reproduce-the-benchmark) with the Q8_0/F16 model, `--threads 8 --steps 8 32`, and run once with `--backend cpu` and once with `--backend metal`.

### Vulkan on macOS

With the same M4 Pro, Q8_0/F16 model, 8 steps and input lengths, `--backend gpu` selected Vulkan in a build with Metal disabled. Using MoltenVK 1.4.2, the median end-to-end RTF was **0.4278 for synthesis** and **0.5815 for cloning**. The corresponding Metal run measured **0.2559** and **0.3741**. These figures apply to this Mac. Measure CUDA and native Vulkan on the target hardware.

### ggml upgrade

On the M4 Pro, upgrading to ggml v1.3.0 increased end-to-end latency by about 7% for speech and 3% for cloning. Both builds used the same Q8_0 transformer, F16 Higgs codec, 8 threads, 8 steps and 3.60-second output. We alternated builds and took the median of four runs per case after one warm-up.

| ggml revision | Speech RTF | Cloning RTF |
| --- | ---: | ---: |
| 0.9.8 (`15547928`) | 0.4325 | 0.8435 |
| 1.3.0 (`1b7fc2e9`) | 0.4641 | 0.8694 |

The newer CPU backend uses F32 activations for F16 matrix products, so generated samples can differ. On v1.3.0 the F16 encoder matched 831 of 832 F32 indices for the English reference and all 832 for Mandarin. The earlier CPU, transformer and codec measurements below used ggml 0.9.8.

### CPU measurements

Apple M4 Pro, 12 CPU cores, 24 GiB memory, macOS 26.7.3 arm64. Release build, 4 or 8 threads, full F16 transformer and F32 codec, guidance 2.0. Every case produced 3.60 seconds of English speech. Cloning used a 4.16-second synthetic reference. Each column reports the median of three runs after one discarded warm-up per case. The OS file cache was left enabled.

| Mode | Threads | Steps | Inference (s) | End-to-end (s) | Inference RTF | End-to-end RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Speech | 4 | 32 | 19.32 | 19.80 | 5.37 | 5.50 |
| Cloning | 4 | 32 | 32.53 | 33.03 | 9.04 | 9.17 |
| Speech | 4 | 8 | 5.15 | 5.61 | 1.43 | 1.56 |
| Cloning | 4 | 8 | 9.34 | 9.79 | 2.59 | 2.72 |
| Speech | 8 | 32 | 11.77 | 12.24 | 3.27 | 3.40 |
| Cloning | 8 | 32 | 19.73 | 20.22 | 5.48 | 5.62 |
| Speech | 8 | 8 | 3.01 | 3.47 | 0.84 | 0.96 |
| Cloning | 8 | 8 | 5.58 | 6.04 | 1.55 | 1.68 |

With 8 threads and 8 steps, plain synthesis finished just ahead of playback time for this sentence. Cloning took 6.04 seconds, including about 0.81 seconds for reference encoding and 4.50 seconds for transformer generation. The reference also lengthens the transformer's input at every step. These measurements cover speed only. Listen to the output when reducing steps.

### Integer model comparison

This separate run retested F16 alongside six quantized models on the same M4 Pro with 8 threads and 8 steps. The inputs, warm-up and median calculation were unchanged. Sizes include the full F32 Higgs codec. Each RTF cell shows **inference / end-to-end**.

| Format | File size (MiB) | Speech RTF | Cloning RTF |
| --- | ---: | ---: | ---: |
| F16 | 1873.2 | 0.78 / 0.91 | 1.58 / 1.72 |
| Q8_0 | 1340.5 | 0.36 / 0.49 | 0.79 / 0.91 |
| Q6_K | 1203.0 | 0.52 / 0.64 | 1.03 / 1.15 |
| Q5_K | 1127.5 | 0.51 / 0.62 | 1.03 / 1.15 |
| Q5_0 | 1127.5 | 1.07 / 1.15 | 1.93 / 2.01 |
| Q4_K | 1056.5 | 0.44 / 0.54 | 0.91 / 1.00 |
| Q4_0 | 1056.5 | 0.36 / 0.45 | 0.77 / 0.86 |

At the default 32 steps and 8 threads, Q8_0 achieved end-to-end RTFs of 1.26 for speech and 2.27 for cloning. Q4_0 measured 1.23 and 2.46 respectively. In the 8-step English speech sample, Q4_0 repeated “my” once. The Q8_0 sample read the sentence correctly. This was a small listening check. Test your own prompts and references, since quality and CPU kernel performance vary.

### Higgs codec comparison

This run held the transformer at Q8_0 and changed only `--codec-ftype`. It used the same M4 Pro, 8 threads, 8 steps, 3.60-second output and 4.16-second English reference. Times are medians of three runs after one warm-up. The encode and decode columns refer to the cloning run. Both RTF columns include process startup, model loading and WAV writing.

| Higgs | Full model (MiB) | Encode (s) | Decode (s) | Speech RTF | Cloning RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| F32 | 1340.5 | 0.797 | 0.272 | 0.457 | 0.877 |
| F16 | 998.1 | 0.625 | 0.192 | 0.425 | 0.817 |
| Q8_0 | 837.6 | 0.491 | 0.134 | 0.418 | 0.798 |

On two 4.16-second references (English and Mandarin), F16 matched **98.9% and 99.2%** of the F32 encoder's 832 indices per clip. Q8_0 matched **93.6% and 96.4%**. To isolate the decoder, each model decoded the same F32 indices. Signal-to-noise ratios against raw F32 output were 55.6 and 55.4 dB for F16, and 35.2 and 34.0 dB for Q8_0. These checks measure numerical differences. Listen to your own references to judge speaker similarity and pronunciation.

### Reproduce the benchmark

Create `reference.wav` using the cloning example above. The script uses only the Python standard library and writes temporary WAVs. Omit both reference arguments to measure plain synthesis alone. The script defaults to `auto` and reports the selected backend. The command below pins the CPU for comparison with the CPU tables.

```sh
python3 scripts/benchmark.py \
    --cli build/bin/omnivoice-cli -m models/omnivoice.bin \
    --backend cpu --threads 4 --steps 32 8 --warmup 1 --runs 3 \
    --language en --duration 3.6 \
    --text "I could hear the birds singing outside my window." \
    --ref-audio reference.wav \
    --ref-text "The morning sun was just beginning to shine through the trees."
```

For quantized models, substitute the converted model path and use `--threads 8 --steps 8`. Repeat the F16 command with `--threads 8` for the second set of rows. Use `--duration 0` to benchmark estimated lengths. The script prints timings in seconds for loading, reference encoding, generation, decoding and writing, along with each run's RTF and the medians. For comparisons, keep the model, input, reference, output length and thread count fixed.

## How it works

1. The [text tokenizer](src/tokenizer.cpp) normalizes Unicode with ICU, applies Qwen byte-level BPE and estimates duration when needed.
2. For cloning, the [Higgs encoder](src/higgs-encoder.cpp) combines 24 kHz DAC acoustic features with 16 kHz HuBERT features. Residual vector quantization produces eight codebook indices per frame.
3. The [Qwen3-based model](src/omnivoice.cpp) starts with masked output frames and fills the most confident positions over successive steps. Reference audio and text condition these predictions.
4. The [Higgs decoder](src/higgs.cpp) reconstructs a waveform in overlapping chunks. Each frame yields 960 samples at 25 frames per second. The [WAV writer](src/wav.cpp) normalizes the peak to 0.9 for non-silent audio.

### Embedding in a C or C++ program

The [public C API](include/omnivoice.h) exposes the stages separately. See the [CLI implementation](examples/cli/cli.cpp) for error handling and ownership.

- `omnivoice_init_from_file(path, 4)` uses `OMNIVOICE_BACKEND_AUTO`. To require a GPU, call `omnivoice_init_from_file_with_backend(path, 4, OMNIVOICE_BACKEND_GPU)`. To pin a backend, pass `OMNIVOICE_BACKEND_CPU`, `OMNIVOICE_BACKEND_METAL`, `OMNIVOICE_BACKEND_CUDA` or `OMNIVOICE_BACKEND_VULKAN`. Check for a null result before use. `omnivoice_backend_name(ctx)` returns the selected ggml device name. Reuse the context to avoid reloading weights.
- Optionally encode the reference with `omnivoice_encode_wav` or `omnivoice_encode_audio`. Reuse those in-memory values when the speaker stays the same.
- Start with `omnivoice_default_params`, call `omnivoice_generate` and then `omnivoice_decode_audio`. The decoded buffer holds raw mono float samples. Use `omnivoice_save_wav` for PCM16 output.
- Release samples with `omnivoice_free_audio`, both sets of codebook indices with `omnivoice_free_ref_tokens` and the context with `omnivoice_free`.

## Tests

Build all targets for the offline tests. The converter and CLI integration test needs NumPy and safetensors. Add `-DOMNIVOICE_TEST_MODEL="$PWD/models/omnivoice.bin"` to the configure command to also check the full encoder against known PyTorch results. Shared builds test all six quantized formats. For a sanitizer build, set `-DOMNIVOICE_TEST_GGML_LIB=/path/to/release/libggml-base.so` so Python can use an uninstrumented library during conversion.

```sh
cmake -S . -B build -DBUILD_TESTING=ON \
    -DPython3_EXECUTABLE="$PWD/build/venv/bin/python"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To test the Python extension, install `pybind11`, `numpy` and `safetensors` in the selected interpreter and add `-DOMNIVOICE_BUILD_PYTHON=ON` to the configure command (CMake 3.18+). This enables `python-synthesis` with a small offline model. Set `OMNIVOICE_TEST_MODEL` to a full model to enable `python-cloning`.

With `aiohttp` and `pydantic` installed, `python-server` also checks concurrent WAV generation, overload, disconnection and shutdown on loopback. To test an installed wheel directly, install `safetensors` and run `python tests/test-python.py` and `python tests/test-server.py`.

For GPU integration tests, enable the matching ggml backend and configure with `-DOMNIVOICE_TEST_MODEL="$PWD/models/omnivoice.bin"` and one or more of `-DOMNIVOICE_TEST_METAL=ON`, `-DOMNIVOICE_TEST_CUDA=ON` or `-DOMNIVOICE_TEST_VULKAN=ON`. Each test compares reference indices, one-step predictions and decoded samples against CPU results and exercises guided generation. The `gpu-cli` test also runs end-to-end synthesis with `--backend gpu`.

### Updating ggml

To test an upstream release, run `git -C ggml fetch origin --tags` and `git -C ggml switch --detach <tag-or-commit>`. Reconfigure, rebuild and run the tests above. Compare the same synthesis and cloning benchmarks before and after the update. Review the change with `git diff --submodule=log -- ggml`, then stage the tested revision with `git add ggml` and commit it in the parent repository.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| CMake cannot find ICU | Install the development package and configure with `-DICU_ROOT=/path/to/icu`. On Homebrew use `-DICU_ROOT="$(brew --prefix icu4c)"`. |
| GPU unavailable or unsupported operation | Check the build options, GPU driver and device visibility. For CUDA, ensure `GGML_CUDA_FA=ON`. Use `--backend cpu` to run the same model on CPU. |
| Missing Higgs encoder, decoder or BPE merges | Reconvert from a complete checkpoint with the current converter. Leave `--no-encoder` off for cloning. |
| Reference WAV fails to load | Check the format and duration limits above. Convert compressed audio to PCM WAV first. |
| Output cannot be written | Create the parent directory and use a distinct `.wav` path. |
| Inference is slow | Check the Release build, compare thread counts and time fewer decoding steps. Listen to the result before choosing a faster setting. |

## Credits and license

Built on [OmniVoice](https://github.com/k2-fsa/OmniVoice), [ggml](https://github.com/ggml-org/ggml) and [Higgs Audio V2](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer), with [whisper.cpp](https://github.com/ggml-org/whisper.cpp) as a C++ reference. Project code is distributed under the [Apache License 2.0](LICENSE).
