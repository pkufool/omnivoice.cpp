# omnivoice.cpp

[English](README.md) · **简体中文**

用 C++17 在本地运行 [OmniVoice](https://github.com/k2-fsa/OmniVoice)。输入 UTF-8 文本，即可生成 **24 kHz、单声道、16 位 PCM 格式的 WAV 文件**。同一个命令行程序支持自动选择音色、用文字描述音色，以及通过参考录音克隆音色。

推理使用 [ggml](https://github.com/ggml-org/ggml) 和 ICU，支持 CPU 以及 [Metal](#apple-gpumetal)、[CUDA 和 Vulkan](#cuda-和-vulkan) GPU 后端。模型转换完成后，命令行程序可以离线合成语音，无需 Python 或 PyTorch。可选的 [Python 接口](#python) 使用同一套原生推理引擎。

[编译](#编译) · [转换模型](#转换模型) · [合成语音](#合成语音) · [Python](#python) · [命令行参数](#命令行参数) · [性能测试](#性能测试) · [运行测试](#运行测试) · [常见问题](#常见问题)

## 编译

需要支持 C++17 的编译器、CMake 和 ICU 开发库。在 macOS 上先安装 Xcode Command Line Tools，再用 Homebrew 安装依赖。

```sh
brew install cmake icu4c
```

在 Debian 或 Ubuntu 上，可以一起安装编译工具和 Python 虚拟环境支持。

```sh
sudo apt update
sudo apt install build-essential cmake git libicu-dev python3-venv
```

用 Git 克隆仓库并拉取项目指定版本的 ggml 子模块，再使用 Release 配置编译。无需单独安装 ggml。

```sh
git clone --recurse-submodules https://github.com/pkufool/omnivoice.cpp.git
cd omnivoice.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target omnivoice-cli -j
./build/bin/omnivoice-cli --help
```

如果已克隆仓库，请在配置前进入项目根目录，运行 `git submodule update --init --recursive`。后续拉取的提交若更新了 ggml 版本，也要再运行一次该命令。GitHub 提供的源码 ZIP 不包含子模块内容。

下文命令均在项目根目录执行。默认构建方式会生成动态库，运行时程序会从构建目录加载这些库，请保留完整的构建目录。

### CUDA 和 Vulkan

CUDA 和 Vulkan 默认关闭，需要在编译时启用相应的 ggml 后端。CPU 和 GPU 可共用同一个模型文件。参考音频编码、语音生成和波形解码都可以在 GPU 上运行。

| 后端 | 编译与运行环境 | CMake 选项 |
| --- | --- | --- |
| NVIDIA CUDA | 包含 `nvcc` 的 CUDA Toolkit、NVIDIA 驱动及 CMake 3.18 或更高版本。请保留 ggml 默认启用的 CUDA Flash Attention。 | `-DGGML_CUDA=ON` |
| Vulkan | Vulkan 头文件、加载器、兼容的 GPU 驱动及 CMake 3.22.1 或更高版本。首次构建时会下载 ggml 指定版本的着色器编译器及其依赖。 | `-DGGML_VULKAN=ON` |

以下示例启用 CUDA 并使用已转换的模型生成语音。如需 Vulkan，将 `-DGGML_CUDA=ON` 换成 `-DGGML_VULKAN=ON`。也可以同时传入这两个选项，在同一个程序中启用两种后端。

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build-gpu --target omnivoice-cli -j
./build-gpu/bin/omnivoice-cli -m models/omnivoice.bin \
    --language zh -t "推开窗户，我听见了远处的鸟鸣。" -o speech.wav
```

默认使用 `--backend auto`，依次尝试 **Metal（macOS）、CUDA（NVIDIA 显卡）和 Vulkan**，选择第一个支持模型注意力算子且初始化成功的可见设备。如果没有可用的 GPU，就回退到 CPU。命令行会显示实际使用的设备名，例如 `Metal MTL0`、`CUDA0`、`Vulkan0` 或 `CPU`。单个设备需要有足够的可用内存来容纳模型权重和推理计算图。

用 `--backend gpu` 强制使用 GPU，或用 `--backend cuda`、`--backend vulkan`、`--backend metal` 指定后端。这四种选项在找不到符合要求的 GPU 时都会报错退出。如果只想测试 GPU 性能，请向[性能测试脚本](#复现性能测试)传入 `--cli build-gpu/bin/omnivoice-cli --backend gpu`。

## 转换模型

如果已经有转换好的完整模型，可以直接跳到[合成语音](#合成语音)，将示例中的 `models/omnivoice.bin` 换成实际路径。

[转换脚本](models/convert-omnivoice-to-ggml.py) 会从 [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 下载所需文件，把 Transformer、文本分词器、Higgs Audio V2 编码器和解码器打包到一个模型文件中。请预留足够的磁盘空间，以便同时存放原始权重和转换后的模型。

```sh
python3 -m venv build/venv
build/venv/bin/python -m pip install numpy safetensors huggingface_hub
build/venv/bin/python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice \
    --output models/omnivoice.bin
```

如果已下载原始模型，将 `--model` 改成 `--model /path/to/OmniVoice` 即可离线转换。本地目录结构如下，Transformer 也支持文件名为 `model-*-of-*.safetensors` 的分片权重。

```text
OmniVoice/
├── config.json
├── tokenizer.json
├── model.safetensors
└── audio_tokenizer/
    ├── config.json
    └── model.safetensors
```

| 转换参数 | 用途 |
| --- | --- |
| `--codec PATH` | 从指定的本地目录读取音频编解码器的配置和权重。 |
| `--ftype f16` / `1` | 默认选项。Transformer 矩阵使用 F16，完整模型约 1.83 GiB。 |
| `--ftype f32` / `0` | Transformer 矩阵使用 F32，方便对比精度。占用更多内存，生成结果也可能不同。 |
| `--codec-ftype f32` / `f16` / `q8_0` | 单独设置 Higgs 编码器和解码器的精度，默认使用 F32，不受 Transformer 精度影响。 |
| `--no-encoder` | 只需要自动音色或音色设计时，可省去编码器权重（F32 下约 618 MiB）。该模型无法用参考录音克隆音色。 |

转换时始终保留解码器。`.bin` 是通过 `-m` 加载的模型文件。命令行程序接收文本和可选的参考 WAV，只输出 WAV 文件。

### 整数量化

建议先试 **Q8_0**。它能减小模型体积，在下方的 CPU 测试中也能缩短推理时间。若要进一步缩小文件，可以试 Q4_0 或 Q4_K。支持的 `--ftype` 取值还包括 `q5_0`、`q5_k` 和 `q6_k`，格式名大小写均可。

转换脚本直接调用当前项目编译出的 ggml 量化函数。先按上文编译，再从原始权重转换。下面的命令会保留完整的音色克隆功能。

```sh
build/venv/bin/python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice --ftype q8_0 \
    --output models/omnivoice-q8_0.bin

./build/bin/omnivoice-cli -m models/omnivoice-q8_0.bin \
    --threads 8 --num-step 8 --language en \
    -t "I could hear the birds singing outside my window." -o quantized.wav
```

转换脚本会在默认的 `build` 目录查找 `ggml-base` 动态库。如果使用自定义目录，可传入 `--ggml-lib /path/to/libggml-base.so`（macOS 使用 `.dylib`）。若只构建了静态库，请另用 `-DBUILD_SHARED_LIBS=ON` 构建转换所需的动态库。

将 `--ftype` 设为整数量化格式时，量化范围包括 Qwen 文本嵌入和各层投影矩阵。音频嵌入和输出头保留 F16，归一化参数保留 F32。矩阵行宽与块大小不兼容时回退到 F16。加载时，ggml 会在支持的 CPU 上重排符合条件的权重以加速矩阵乘法，其他平台使用常规量化内核。推理命令与浮点模型相同。

### Higgs 编解码器精度

音色克隆建议先试 **Q8_0 Transformer 搭配 F16 Higgs**。在下方的[编解码器对比](#higgs-编解码器对比)中，这一组合生成的参考音频码本索引与 F32 的一致率约为 99%。若要进一步减小体积，可将 `--codec-ftype` 改为 `q8_0`。需要与原始编解码器精确对比时，使用默认的 `f32`。

```sh
build/venv/bin/python models/convert-omnivoice-to-ggml.py \
    --model k2-fsa/OmniVoice --ftype q8_0 --codec-ftype f16 \
    --output models/omnivoice-q8_0-higgs-f16.bin
```

转换脚本会降低解码器卷积层、HuBERT、语义编码器和声学编码器后几个模块的权重精度。声学编码器的输入层及前两个模块对舍入误差敏感，降低精度会改变大量参考音频索引，因此保留 F32。码本及其投影层、融合层、偏置、归一化和 Snake 激活函数参数也保留 F32。使用 `--no-encoder` 时，精度设置只作用于解码器。加载低精度编解码器前，请重新编译推理程序。

## 合成语音

### Apple GPU（Metal）

在 macOS 上，`--backend auto` 优先尝试 Metal。如果 Metal 不可用，程序会依次尝试 [CUDA 和 Vulkan](#cuda-和-vulkan)，最后回退到 CPU。

使用 Metal 时，Transformer、Higgs 参考音频编码器和波形解码器在 GPU 上运行。分词、采样、音频重采样及 WAV 读写仍由 CPU 完成。两种后端可共用同一个模型文件。

```sh
./build/bin/omnivoice-cli -m models/omnivoice-q8_0-higgs-f16.bin \
    --num-step 8 --language zh \
    -t "推开窗户，我听见了远处的鸟鸣。" -o metal.wav
```

可用 `--backend cpu` 强制使用 CPU，或用 `--backend metal` 强制使用 Metal，此时若 Metal 不可用，程序会报错退出。自动选择只在加载模型时进行一次。如果后续推理出错，可根据报错信息改用 `--backend cpu` 重试。

ggml 在 macOS 上默认启用 Metal。首次运行时，编译着色器可能会多花几秒。若最初配置时禁用了 Metal，请执行 `cmake -S . -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON` 并重新编译。内嵌着色器后，构建时无需独立的 Metal 编译器。可用 `-DGGML_METAL=OFF` 禁用 Metal。

### 自动选择音色

```sh
./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language zh -t "你好，欢迎使用本地语音合成。" \
    -o hello-zh.wav

./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en -t "Hello, this is my first local speech sample." \
    -o hello.wav
```

### 音色克隆

建议使用 3 到 10 秒的清晰单人录音。将**录音中实际说过的话**填入 `--ref-text`，将**希望生成的新句子**填入 `-t`。程序允许省略参考文本，但不会自动识别录音内容。准确的参考文本有助于估算目标语速。

如果手边没有录音，可以先合成一句话作为参考，再用相同音色合成另一句话。使用自己的录音时，跳过第一条命令，替换第二条命令中的参考文件和对应文本即可。

```sh
./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language zh --duration 4.16 \
    -t "清晨的阳光穿过树叶，照在窗前的书桌上。" \
    -o reference-zh.wav

./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language zh \
    --ref-audio reference-zh.wav \
    --ref-text "清晨的阳光穿过树叶，照在窗前的书桌上。" \
    -t "推开窗户，我听见了远处的鸟鸣。" \
    -o clone-zh.wav
```

支持 8、16、24、32 位整数 PCM 和 32 位浮点 WAV，采样率范围为 1 至 384 kHz，声道数为 1 至 32。程序会对各声道取平均值，重采样到 24 kHz，并舍弃末尾不足 40 毫秒的一帧。参考音频至少需要一帧，最长 60 秒。编码器不会自动去除静音或调整响度，建议提前剪掉过长的停顿，并适当提高音量过低的录音电平。

### 音色设计

通过 `--instruct` 描述需要的音色，`-t` 中只填写朗读内容。下面的示例使用偏低的女声和英式口音。

```sh
./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en --instruct "female, low pitch, british accent" \
    -t "The train will arrive at platform three." \
    -o designed.wav
```

## Python

### 从 GitHub Actions 安装 wheel

打开一次成功的 [Python wheels 构建](https://github.com/pkufool/omnivoice.cpp/actions/workflows/wheels.yml)，下载对应平台的 `wheels-<platform>` 构建产物并解压。激活虚拟环境后，选择与 CPython 版本匹配的文件。例如，在 Windows x64 上使用 Python 3.12 时，在解压目录中运行以下命令。

```sh
python -m pip install ./omnivoice_cpp-0.1.0-cp312-cp312-win_amd64.whl
```

[构建工作流](.github/workflows/wheels.yml) 支持标准版 CPython 3.9–3.15，覆盖 Linux（glibc 2.28 及以上，x86-64 和 Arm64）、macOS 15 及以上（Apple 芯片和 Intel）以及 Windows x64。所有 wheel 都包含 CPU 后端、ggml 和 ICU，macOS 版本还包含 Metal。模型权重需要另行下载或[转换](#转换模型)。

Linux x86-64 和 Windows x64 还可选择单独的 GPU 构建产物。**每个虚拟环境只安装一种版本**，因为它们都使用 `import omnivoice_cpp`。用 `pip install` 安装选中的 wheel 文件，依赖库会自动安装。

| 构建产物后缀 | 包名 | GPU 支持 |
| --- | --- | --- |
| 无 | `omnivoice-cpp` | macOS 支持 Metal |
| `-cu12` | `omnivoice-cpp-cu12` | NVIDIA 计算能力 7.5 及以上，驱动需支持 CUDA 12.8 PTX。pip 会安装 CUDA 12 运行库和 cuBLAS。 |
| `-vulkan` | `omnivoice-cpp-vulkan` | 需要兼容的 Vulkan 显卡驱动 |

运行 `python -c "import omnivoice_cpp as ov; print(ov.compiled_backends)"` 可查看已编译的后端，`model.backend` 则显示实际选中的设备。需要指定 GPU 时，传入 `backend="cuda"` 或 `backend="vulkan"`。默认的 `auto` 模式可回退到 CPU。CI 会检查已编译的后端并测试 CPU 语音合成，验证 GPU 推理还需要兼容的设备。

推送 `v*` 标签或更新 `ci/wheels` 分支会触发构建。工作流合入默认分支后，也可以在 **Actions → Python wheels → Run workflow** 手动启动。每个 wheel 在上传前都会安装到独立环境中，并用小型合成模型测试语音合成。构建产物保存在 GitHub，工作流不会发布到 PyPI。

### 从源码编译

请先拉取 ggml 子模块，安装[编译依赖](#编译)，并准备 Python 3.9 或更高版本及对应的开发头文件。激活虚拟环境后，在仓库根目录执行以下命令。

```sh
python -m pip install .
```

安装时会编译 [pybind11 扩展](python/bindings.cpp) 并安装 NumPy。生成的 wheel 包含原生推理引擎和 ggml，运行时使用系统 ICU 库，与命令行程序共用[转换后的模型](#转换模型)。macOS 默认启用 Metal。若要使用 CUDA 或 Vulkan，请在 pip 命令后添加 `-Ccmake.define.GGML_CUDA=ON` 或 `-Ccmake.define.GGML_VULKAN=ON`。Python 扩展使用独立的 CMake 构建配置。

### 在 Python 中合成语音

```python
from omnivoice_cpp import OmniVoice, save_wav

with OmniVoice("models/omnivoice.bin", backend="auto", n_threads=4) as model:
    print(model.backend, model.sample_rate)
    audio = model.generate("大家早上好。", language="zh", num_step=8)

save_wav("hello.wav", audio)
```

`generate()` 返回一维的 NumPy `float32` 数组，内容为 24 kHz 单声道原始波形。关闭模型后仍可使用该数组。`save_wav()` 使用与命令行程序相同的峰值归一化和 PCM16 写入逻辑。批量生成时可复用同一个模型。推理期间会释放 Python 的 GIL，同一模型上的调用会串行执行。使用 `with` 或调用 `close()` 即可释放模型权重。

单次克隆时，可直接向 `generate()` 传入 `ref_audio="reference.wav"` 和 `ref_text="..."`。多次复用同一音色时，可用含 Higgs 编码器的模型预先编码参考音频。除了 WAV 文件路径，接口也接受 `(单声道浮点采样数组, 采样率)`。

```python
from omnivoice_cpp import OmniVoice, save_wav

with OmniVoice("models/omnivoice.bin") as model:
    prompt = model.create_voice_clone_prompt(
        "reference-zh.wav", "清晨的阳光穿过树叶，照在窗前的书桌上。"
    )
    for i, text in enumerate(["好久不见。", "这次旅行怎么样？"]):
        audio = model.generate(text, language="zh", voice_clone_prompt=prompt)
        save_wav(f"line-{i}.wav", audio)
```

[语音合成和音色设计示例](examples/python/synthesize.py) 会写入 `speech.wav` 和 `designed.wav`。[音色克隆示例](examples/python/clone_voice.py) 使用第一个文件作为合成的参考录音。两个脚本默认使用 8 步，便于快速试用。API 默认使用 32 步，完整参数见 [Python 类型声明](python/omnivoice_cpp.pyi)。

```sh
python examples/python/synthesize.py models/omnivoice.bin
python examples/python/clone_voice.py models/omnivoice.bin speech.wav \
    "The morning sun was just beginning to shine through the trees."
```

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-m, --model PATH` | 必填 | 转换后的模型文件。 |
| `-t, --text TEXT` | 必填 | 待合成的 UTF-8 文本。含空格时请使用引号。 |
| `-o, --output PATH` | 必填 | 输出文件名须以 `.wav` 结尾，大小写均可。已有的输出文件会被覆盖。 |
| `--language LANG` | 未指定 | 目标语言代码，例如 `zh` 或 `en`。 |
| `--ref-audio PATH` | 无 | 克隆音色的参考 WAV，需要完整模型。 |
| `--ref-text TEXT` | 无 | `--ref-audio` 对应的文字。 |
| `--instruct TEXT` | 无 | 用于音色设计的文字描述。 |
| `--duration F` | `0` | 正数指定时长，单位为秒，按 40 毫秒一帧生成。零表示自动估算。 |
| `--speed F` | `1.0` | 自动估算时使用的语速倍率，必须大于零。大于 1 时语音更短。指定时长后此项不生效。 |
| `--backend NAME` | `auto` | 依次尝试 Metal（macOS）、CUDA（NVIDIA）、Vulkan 和 CPU。用 `gpu` 强制使用 GPU，或指定 `cpu`、`metal`、`cuda`、`vulkan`。 |
| `--threads INT` | `4` | CPU 后端的推理线程数，不影响 GPU 内核。 |
| `--num-step INT` | `32` | 迭代解码步数。减少步数可以缩短推理时间，也可能影响清晰度和音色相似度。 |
| `--guidance-scale F` | `2.0` | 无分类器引导强度。设为零时跳过无条件分支。 |
| `--t-shift F` | `0.1` | 正数，调整每一步填充位置的数量分布。 |
| `--layer-penalty F` | `5.0` | 降低靠后码本的填充优先级。 |
| `--pos-temp F` | `5.0` | 选择填充位置时的随机程度。 |
| `--class-temp F` | `0.0` | 零表示选择最高分的类别，正数表示在每个码本得分前 10% 的类别中采样。 |
| `--no-denoise` | 关闭 | 克隆时省略降噪指令。 |
| `-h, --help` | | 显示帮助并退出。 |

需要对比贪心解码结果时，可以把两个温度参数都设为零。若语速过快或句尾被截断，可以增加 `--duration`，或在自动估算时降低 `--speed`。程序会合成完整的一段语音，再写入 WAV。长文建议按句切分。

## 性能测试

**实时率（RTF）= 处理耗时 ÷ 生成音频时长**。两个时间都用秒计算，数值越小越快。RTF 为 0.5 表示耗时 1 秒可以生成 2 秒的音频。

- **推理 RTF** 由命令行程序输出。计时涵盖读取和编码参考音频（如有）、文本处理、Transformer 生成和波形解码，不含加载模型及写入 WAV 的时间。
- **端到端 RTF** 由 [scripts/benchmark.py](scripts/benchmark.py) 测量。每次启动新的进程，计时从启动开始，直到进程退出，包含加载模型、写入 WAV 和释放资源。分母取输出 WAV 的实际时长，参考音频时长不计入分母。

### CPU 与 Metal 对比

测试使用 Apple M4 Pro、ggml 1.3.0、Release 构建、Q8_0 Transformer 和 F16 Higgs。每次生成 3.60 秒英文语音，克隆时使用 4.16 秒的参考音频。CPU 使用 8 个线程。每组预热一次，再启动三个独立进程，取三次结果的中位数。Metal 首次初始化和加载模型共用时 5.76 秒，其中包含着色器编译。后续启动的加载时间约为 0.30 秒。

| 后端 | 步数 | 合成推理 RTF | 合成端到端 RTF | 克隆推理 RTF | 克隆端到端 RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8 | 0.3083 | 0.4087 | 0.6642 | 0.7666 |
| Metal | 8 | 0.1611 | 0.2505 | 0.2816 | 0.3736 |
| CPU | 32 | 1.1899 | 1.2978 | 2.0652 | 2.1695 |
| Metal | 32 | 0.5344 | 0.6270 | 0.8248 | 0.9192 |

在 32 步设置下，使用 Metal 将音色克隆的端到端耗时从 7.81 秒缩短到 3.31 秒。另用两段 4.16 秒的录音比较编码结果，Metal 与 CPU 一致的码本索引在英语录音中有 830/832 个，在普通话录音中有 829/832 个。微小的数值差异可能改变生成音色。要复测，请在[性能测试命令](#复现性能测试)中使用 Q8_0/F16 模型和 `--threads 8 --steps 8 32`，分别指定 `--backend cpu` 和 `--backend metal` 各运行一次。

### macOS 上的 Vulkan 实测

沿用上面的 M4 Pro、Q8_0/F16 模型、8 步设置和输入时长。在禁用 Metal 的构建中，`--backend gpu` 选中了 Vulkan。通过 MoltenVK 1.4.2 运行时，端到端 RTF 中位数为**普通合成 0.4278，音色克隆 0.5815**。同轮 Metal 测试分别为 **0.2559** 和 **0.3741**。这些数据只反映这台 Mac 的性能，CUDA 和原生 Vulkan 的速度需在目标硬件上实测。

### ggml 升级对比

在 M4 Pro 上升级到 ggml v1.3.0 后，普通合成的端到端耗时增加约 7%，音色克隆增加约 3%。两个版本均使用相同的 Q8_0 Transformer 和 F16 Higgs 编解码器，8 线程、8 步，输出时长 3.60 秒。两个版本交替运行，每组预热一次，再测四次取中位数。

| ggml 版本 | 普通合成 RTF | 音色克隆 RTF |
| --- | ---: | ---: |
| 0.9.8（`15547928`） | 0.4325 | 0.8435 |
| 1.3.0（`1b7fc2e9`） | 0.4641 | 0.8694 |

新版 CPU 后端在 F16 权重的矩阵乘法中使用 F32 激活值，因此合成结果可能略有不同。在 v1.3.0 上，F16 编码器与 F32 编码器的码本索引在英语参考音频中有 831 个一致（共 832 个），在普通话参考音频中 832 个全部一致。下文的 CPU、Transformer 和编解码器测试使用 ggml 0.9.8。

### CPU 实测

测试机器为 Apple M4 Pro，12 核 CPU、24 GiB 内存，运行 macOS 26.7.3 arm64。使用 Release 构建和完整模型，Transformer 使用 F16，编解码器使用 F32，引导强度为 2.0。每次生成 3.60 秒英文语音，克隆时使用 4.16 秒的合成参考音频。每组先预热一次，再测三次，表中各列分别取中位数。未清空系统文件缓存。

| 模式 | 线程数 | 步数 | 推理耗时（秒） | 端到端耗时（秒） | 推理 RTF | 端到端 RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通合成 | 4 | 32 | 19.32 | 19.80 | 5.37 | 5.50 |
| 音色克隆 | 4 | 32 | 32.53 | 33.03 | 9.04 | 9.17 |
| 普通合成 | 4 | 8 | 5.15 | 5.61 | 1.43 | 1.56 |
| 音色克隆 | 4 | 8 | 9.34 | 9.79 | 2.59 | 2.72 |
| 普通合成 | 8 | 32 | 11.77 | 12.24 | 3.27 | 3.40 |
| 音色克隆 | 8 | 32 | 19.73 | 20.22 | 5.48 | 5.62 |
| 普通合成 | 8 | 8 | 3.01 | 3.47 | 0.84 | 0.96 |
| 音色克隆 | 8 | 8 | 5.58 | 6.04 | 1.55 | 1.68 |

在这组输入上，使用 8 个线程、8 步解码时，普通合成的端到端耗时为 3.47 秒，略快于音频播放速度。克隆耗时为 6.04 秒，其中参考音频编码约需 0.81 秒，Transformer 生成约需 4.50 秒。参考音频还会增加 Transformer 每一步的上下文长度。测试没有对音质打分，减少步数后请试听并对比。

### 整数量化对比

在同一台 M4 Pro 上，用 8 个线程和 8 步解码重新测量了 F16 基线及六种量化模型。输入、预热和取中位数的方法同上。文件大小包含完整的 F32 Higgs 编解码器。每个 RTF 单元格按**推理 / 端到端**排列。

| 格式 | 文件大小 (MiB) | 普通合成 RTF | 音色克隆 RTF |
| --- | ---: | ---: | ---: |
| F16 | 1873.2 | 0.78 / 0.91 | 1.58 / 1.72 |
| Q8_0 | 1340.5 | 0.36 / 0.49 | 0.79 / 0.91 |
| Q6_K | 1203.0 | 0.52 / 0.64 | 1.03 / 1.15 |
| Q5_K | 1127.5 | 0.51 / 0.62 | 1.03 / 1.15 |
| Q5_0 | 1127.5 | 1.07 / 1.15 | 1.93 / 2.01 |
| Q4_K | 1056.5 | 0.44 / 0.54 | 0.91 / 1.00 |
| Q4_0 | 1056.5 | 0.36 / 0.45 | 0.77 / 0.86 |

默认 32 步、8 线程时，Q8_0 的普通合成和克隆端到端 RTF 分别为 1.26 和 2.27，Q4_0 分别为 1.23 和 2.46。8 步测试中，Q4_0 的英文普通合成样本重复了一次 “my”，同一输入的 Q8_0 样本没有这个问题。这只是少量样本的试听结果。不同 CPU 的内核支持和性能会有差异，请使用自己的文本和参考录音复测。

### Higgs 编解码器对比

本组测试固定使用 Q8_0 Transformer，只改变 `--codec-ftype`。在同一台 M4 Pro 上使用 8 个线程和 8 步解码，输出时长 3.60 秒，英文参考音频时长 4.16 秒。每组预热一次，再测三次取中位数。编码和解码耗时取自音色克隆测试。两列 RTF 均包含进程启动、模型加载和 WAV 写入时间。

| Higgs | 完整模型 (MiB) | 编码（秒） | 解码（秒） | 普通合成 RTF | 音色克隆 RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| F32 | 1340.5 | 0.797 | 0.272 | 0.457 | 0.877 |
| F16 | 998.1 | 0.625 | 0.192 | 0.425 | 0.817 |
| Q8_0 | 837.6 | 0.491 | 0.134 | 0.418 | 0.798 |

另用英语和普通话各一段 4.16 秒的参考录音对比精度，每段包含 832 个码本索引。F16 编码结果与 F32 的一致率分别为 **98.9% 和 99.2%**，Q8_0 分别为 **93.6% 和 96.4%**。单独评估解码器时，各模型使用相同的 F32 编码结果。以 F32 解码的原始波形为基准，F16 的信噪比分别为 55.6 和 55.4 dB，Q8_0 分别为 35.2 和 34.0 dB。这些指标衡量数值差异，音色相似度和发音仍需用自己的录音试听判断。

### 复现性能测试

为了和表格中的英文输入保持一致，先生成英文参考音频。测试脚本仅依赖 Python 标准库，输出 WAV 保存在临时目录中。只测普通语音合成时，去掉两个参考音频参数即可。脚本默认使用 `auto` 并显示实际使用的后端。下面的命令指定 CPU，便于与 CPU 测试结果对照。

```sh
./build/bin/omnivoice-cli -m models/omnivoice.bin \
    --language en --duration 4.16 \
    -t "The morning sun was just beginning to shine through the trees." \
    -o reference.wav

python3 scripts/benchmark.py \
    --cli build/bin/omnivoice-cli -m models/omnivoice.bin \
    --backend cpu --threads 4 --steps 32 8 --warmup 1 --runs 3 \
    --language en --duration 3.6 \
    --text "I could hear the birds singing outside my window." \
    --ref-audio reference.wav \
    --ref-text "The morning sun was just beginning to shine through the trees."
```

测试量化模型时，请替换模型路径，使用 `--threads 8 --steps 8`。测试 F16 时，将 `--threads 4` 改为 `--threads 8` 再运行一次，即可复现后四行的测试配置。将 `--duration` 设为 `0` 可以测量自动估算时长时的性能。脚本会分别显示模型加载、参考音频编码、语音生成、波形解码和写入文件的耗时（秒），同时输出每次的 RTF 及各项中位数。比较两组结果时，建议只改变一个参数。

## 实现原理

1. [文本分词器](src/tokenizer.cpp) 使用 ICU 进行 Unicode 规范化，再使用 Qwen 的字节级 BPE 分词。未指定时长时，会根据文本及参考音频估算目标帧数。
2. 克隆时，[Higgs 编码器](src/higgs-encoder.cpp) 融合 24 kHz DAC 声学特征与 16 kHz HuBERT 语义特征，通过残差向量量化为每帧生成八个码本索引。
3. [基于 Qwen3 的模型](src/omnivoice.cpp) 先遮盖全部目标位置，再依据文本和参考音频，逐步填充置信度最高的位置。
4. [Higgs 解码器](src/higgs.cpp) 按带重叠区域的分块还原波形。每秒 25 帧，每帧对应 960 个采样点。[WAV 写入模块](src/wav.cpp) 将非静音音频的峰值归一化到 0.9。

### 集成到 C 或 C++ 程序

[公共 C API](include/omnivoice.h) 提供分阶段调用接口。可参考[命令行实现](examples/cli/cli.cpp) 中的错误处理和资源管理方式。

- `omnivoice_init_from_file(path, 4)` 默认使用 `OMNIVOICE_BACKEND_AUTO`。如需强制使用 GPU，调用 `omnivoice_init_from_file_with_backend(path, 4, OMNIVOICE_BACKEND_GPU)`。也可传入 `OMNIVOICE_BACKEND_CPU`、`OMNIVOICE_BACKEND_METAL`、`OMNIVOICE_BACKEND_CUDA` 或 `OMNIVOICE_BACKEND_VULKAN` 指定后端。使用前请检查返回值是否为空。可通过 `omnivoice_backend_name(ctx)` 查询实际使用的 ggml 设备名。复用上下文可以避免重复加载模型。
- 如需克隆，使用 `omnivoice_encode_wav` 读取文件，或用 `omnivoice_encode_audio` 传入单声道浮点采样。多次使用同一参考录音时可以复用内存中的编码结果。
- 调用 `omnivoice_default_params` 获取默认参数，依次执行 `omnivoice_generate` 和 `omnivoice_decode_audio`。解码得到单声道浮点波形，调用 `omnivoice_save_wav` 可保存为 PCM16 WAV。
- 使用 `omnivoice_free_audio` 释放波形，使用 `omnivoice_free_ref_tokens` 分别释放参考和生成的码本索引，最后调用 `omnivoice_free` 释放上下文。

## 运行测试

构建全部目标后可以离线运行测试。转换脚本与命令行程序的集成测试需要 NumPy 和 safetensors。若要用 PyTorch 的已知结果验证完整编码器，在配置命令中加入 `-DOMNIVOICE_TEST_MODEL="$PWD/models/omnivoice.bin"`。动态库构建会测试六种量化格式。使用 Sanitizer 时，可通过 `-DOMNIVOICE_TEST_GGML_LIB=/path/to/release/libggml-base.so` 指定未经插桩的动态库供 Python 转换脚本使用。

```sh
cmake -S . -B build -DBUILD_TESTING=ON \
    -DPython3_EXECUTABLE="$PWD/build/venv/bin/python"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

测试 Python 扩展时，请在指定的 Python 环境中安装 `pybind11`、`numpy` 和 `safetensors`，并在配置命令中添加 `-DOMNIVOICE_BUILD_PYTHON=ON`（需要 CMake 3.18 或更高版本）。`python-synthesis` 使用本地生成的小模型。将 `OMNIVOICE_TEST_MODEL` 指向完整模型还可以启用 `python-cloning`。

运行 GPU 集成测试时，请启用相应的 ggml 后端，并在配置时传入 `-DOMNIVOICE_TEST_MODEL="$PWD/models/omnivoice.bin"`，再按需添加 `-DOMNIVOICE_TEST_METAL=ON`、`-DOMNIVOICE_TEST_CUDA=ON` 或 `-DOMNIVOICE_TEST_VULKAN=ON`。每项测试都会对比 CPU 和相应 GPU 后端的参考音频索引、单步预测和解码波形，并验证带参考音频的多步引导生成。`gpu-cli` 测试还会使用 `--backend gpu` 执行端到端语音合成。

### 更新 ggml

测试上游新版本时，先运行 `git -C ggml fetch origin --tags`，再用 `git -C ggml switch --detach <tag-or-commit>` 切换到目标标签或提交。按上文重新配置、编译并运行测试，使用相同输入对比更新前后的语音合成和音色克隆性能。用 `git diff --submodule=log -- ggml` 检查变更，确认后在主仓库运行 `git add ggml` 并提交测试通过的版本。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| CMake 找不到 ICU | 安装开发库并指定 `-DICU_ROOT=/path/to/icu`。使用 Homebrew 时可以传入 `-DICU_ROOT="$(brew --prefix icu4c)"`。 |
| GPU 不可用或不支持某个算子 | 检查编译选项、显卡驱动和设备可见性。使用 CUDA 时请确认 `GGML_CUDA_FA=ON`。可用 `--backend cpu` 在 CPU 上运行同一模型。 |
| 缺少 Higgs 编码器、解码器或 BPE 合并规则 | 使用当前转换脚本和完整原始模型重新转换。需要克隆时请省略 `--no-encoder`。 |
| 无法读取参考音频 | 检查格式和时长是否符合要求，压缩音频请先转换为 PCM WAV。 |
| 无法写入输出 | 确保父目录已存在，并使用与输入文件不同的 `.wav` 路径。 |
| 推理速度较慢 | 确认使用 Release 构建，对比不同线程数，并尝试减少解码步数。选择参数前请试听生成结果。 |

## 致谢与许可

本项目基于 [OmniVoice](https://github.com/k2-fsa/OmniVoice)、[ggml](https://github.com/ggml-org/ggml) 和 [Higgs Audio V2](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer)，C++ 实现参考了 [whisper.cpp](https://github.com/ggml-org/whisper.cpp)。项目代码使用 [Apache License 2.0](LICENSE) 许可。
