"""Offline converter and CLI smoke test. Needs NumPy and safetensors."""

import os
from pathlib import Path
import struct
import subprocess
import sys
import wave
from tempfile import TemporaryDirectory

try:
    import numpy as np
    from model_fixture import checkpoint, decoder_fixture
except ImportError:
    sys.exit(77)  # Optional converter dependencies


def check_codec(model, wav, args, expected, storage):
    data = model.read_bytes()
    for name, kind in ((b"llm.embed_tokens.weight", 1),
                       (b"higgs.quantizer.quantizers.0.codebook.embed", 0),
                       (b"higgs.quantizer.quantizers.1.project_out.weight", 0),
                       (b"higgs.fc2.weight", 0),
                       (b"higgs.acoustic_decoder.conv1.weight", storage),
                       (b"higgs.acoustic_decoder.block.0.conv_t1.weight", storage),
                       (b"higgs.acoustic_decoder.block.0.res_unit1.conv1.weight", storage),
                       (b"higgs.acoustic_decoder.block.4.res_unit1.conv1.weight", 1)):
        assert struct.unpack_from("<i", data, data.index(name) - 12)[0] == kind, name
    for name in (b"higgs.acoustic_decoder.snake1.alpha", b"higgs.acoustic_decoder.conv2.bias"):
        assert struct.unpack_from("<i", data, data.index(name) - 8)[0] == 0
    subprocess.run(args, check=True)
    with wave.open(str(wav)) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    assert pcm.shape == expected.shape
    error = np.linalg.norm(pcm - expected) / np.linalg.norm(expected)
    assert error < (0.01 if storage == 1 else 0.05), error


def test_quantized(cli, library):
    converter = Path(__file__).resolve().parents[1] / "models/convert-omnivoice-to-ggml.py"
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        checkpoint(directory, width=256)  # one K block per input row
        expected = decoder_fixture(directory / "audio_tokenizer", 3)
        model = directory / "quantized.bin"
        wav = directory / "test.wav"
        args = [cli, "-m", model, "-o", wav, "-t", "None", "--duration", "0.12", "--num-step", "2",
                "--backend", "cpu"]
        for fmt, type_id in (("q4_0", 2), ("q5_0", 6), ("q8_0", 8), ("Q4_K", 12), ("q5_k", 13), ("q6_k", 14)):
            subprocess.run([sys.executable, converter, "--model", directory, "--no-encoder",
                            "--ggml-lib", library, "--ftype", fmt, "--output", model], check=True)
            data = model.read_bytes()
            for name, storage in ((b"llm.embed_tokens.weight", type_id),
                                  (b"llm.layers.0.self_attn.q_proj.weight", type_id),
                                  (b"audio_heads.weight", 1), (b"higgs.fc2.weight", 0)):
                assert struct.unpack_from("<i", data, data.index(name) - 12)[0] == storage
            subprocess.run(args, check=True)
            with wave.open(str(wav)) as f:
                pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
            np.testing.assert_allclose(pcm, expected, rtol=0, atol=2)

        # Bad types, partial blocks and short rows must fail before ggml can assert.
        index = data.index(b"llm.embed_tokens.weight")
        for offset, bad in ((index - 12, 99), (index - 8, 255)):
            model.write_bytes(data[:offset] + struct.pack("<i", bad) + data[offset + 4:])
            assert subprocess.run(args).returncode == 1
        model.write_bytes(data[:index + len(b"llm.embed_tokens.weight") + 1])
        assert subprocess.run(args).returncode == 1

        # Codec quantization is independent of the F16 transformer. Narrow
        # decoder rows fall back to F16 even in a Q8_0 model.
        subprocess.run([sys.executable, converter, "--model", directory, "--no-encoder",
                        "--ggml-lib", library, "--codec-ftype", "Q8_0", "--output", model], check=True)
        check_codec(model, wav, args, expected, 8)

        # Simulate a correctly sized quantized codebook. The encoder needs F32
        # tables for squared norms, so reject this before constructing a graph.
        name = b"higgs.quantizer.quantizers.0.codebook.embed"
        data_q8 = model.read_bytes()
        index = data_q8.index(name)
        start = index + len(name)
        model.write_bytes(data_q8[:index - 12] + struct.pack("<i", 8) + data_q8[index - 8:start]
                          + bytes(1024 * 2 * 34) + data_q8[start + 1024 * 64 * 4:])
        result = subprocess.run(args, capture_output=True)
        assert result.returncode == 1 and b"unexpected quantized tensor" in result.stderr

        # A model with only narrow rows cannot be converted to K blocks.
        checkpoint(directory, width=32)
        model.write_bytes(data)
        result = subprocess.run([sys.executable, converter, "--model", directory, "--no-encoder",
                                 "--ggml-lib", library, "--ftype", "q4_k", "--output", model],
                                capture_output=True)
        assert result.returncode != 0 and b"No transformer matrices compatible" in result.stderr
        assert model.read_bytes() == data


def main(cli):
    converter = Path(__file__).resolve().parents[1] / "models/convert-omnivoice-to-ggml.py"
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        checkpoint(directory)
        model = directory / "model.bin"
        wav = directory / "speech.WAV"
        convert = [sys.executable, converter, "--model", directory, "--no-encoder", "--output", model]
        base = [cli, "-m", model, "-t", "None", "--num-step", "2", "--duration", "4"]
        args = [*base, "--backend", "cpu"]

        # A conversion must produce a usable WAV decoder or fail before writing.
        result = subprocess.run(convert, capture_output=True)
        assert result.returncode != 0 and b"audio_tokenizer" in result.stderr and not model.exists()
        codec = directory / "audio_tokenizer"
        frames = 100  # exercise the boundary between two decoder chunks
        expected = decoder_fixture(codec, frames)
        for storage in ("0", "1"):
            subprocess.run([*convert, "--ftype", storage], check=True)
            result = subprocess.run([*args, "-o", wav], check=True, capture_output=True)
            assert b"RTF=" in result.stderr and b"4.00 s of audio" in result.stderr
            with wave.open(str(wav)) as f:
                assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 24000, 2)
                assert f.getnframes() == frames * 960
                pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
            np.testing.assert_allclose(pcm, expected, rtol=0, atol=2)
            if storage == "0":
                model.write_bytes(model.read_bytes()[:-1])
                assert subprocess.run([*args, "-o", wav]).returncode == 1

        subprocess.run([*convert, "--codec-ftype", "f16"], check=True)
        check_codec(model, wav, [*args, "-o", wav], expected, 1)

        def reject(options, message):
            result = subprocess.run([*args, *options], capture_output=True)
            assert result.returncode == 1 and message in result.stderr, result.stderr

        # Without a GPU, the default and explicit auto must match forced CPU.
        no_gpu = {**os.environ, "GGML_METAL_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "-1", "GGML_DISABLE_VULKAN": "1"}
        cpu_wav = wav.read_bytes()
        for options in ([], ["--backend", "auto"]):
            wav.unlink()
            result = subprocess.run([*base, *options, "-o", wav], capture_output=True, check=True, env=no_gpu)
            assert b"backend: CPU" in result.stderr and wav.read_bytes() == cpu_wav

        # Explicit GPU requests must never silently fall back to CPU execution.
        for name in ("GPU", "Metal", "CUDA", "Vulkan"):
            disabled = subprocess.run([*base, "--backend", name.lower(), "-o", wav], capture_output=True, env=no_gpu)
            assert disabled.returncode == 1 and f"{name} unavailable".encode() in disabled.stderr, disabled.stderr
            assert wav.read_bytes() == cpu_wav

        old_output = directory / "speech.bin"
        reject(["-o", old_output], b".wav")
        assert not old_output.exists()
        for flag in ("--ref-tokens", "--decode-tokens", "--encode-audio"):
            reject([flag, wav, "-o", wav], b"unknown argument")
        reject(["--ref-text", "None", "-o", wav], b"requires --ref-audio")
        reject(["--ref-audio", wav, "-o", directory / "clone.wav"], b"no Higgs encoder")
        alias = codec / ".." / wav.name
        reject(["--ref-audio", wav, "-o", alias], b"output must differ")

        benchmark = converter.parents[1] / "scripts/benchmark.py"
        result = subprocess.run([sys.executable, benchmark, "--cli", cli, "-m", model, "--language", "None",
                                 "--text", "None", "--steps", "1", "--warmup", "0", "--runs", "1",
                                 "--duration", "0.06"], capture_output=True, check=True, env=no_gpu)
        assert b"requested=auto" in result.stdout and b"backend=cpu" in result.stdout
        # The benchmark measures the actual WAV, including frame rounding.
        assert b"median audio=0.0400" in result.stdout and b"wall_rtf=" in result.stdout

        original = model.read_bytes()
        # Presence of any encoder tensor requires the entire encoder.
        name = b"higgs.encoder.fc.bias"
        with model.open("ab") as f:
            f.write(struct.pack("<4i", 1, len(name), 0, 1024) + name + bytes(4096))
        reject(["-o", wav], b"missing tensor: higgs.encoder.")
        model.write_bytes(original)

        # Invalid decoder weights must not replace a working binary.
        (codec / "model.safetensors").write_bytes(b"truncated")
        assert subprocess.run(convert).returncode != 0
        assert model.read_bytes() == original


if __name__ == "__main__":
    if len(sys.argv) == 3:
        test_quantized(*sys.argv[1:])
    else:
        main(sys.argv[1])
