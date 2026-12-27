"""Offline converter and CLI smoke test. Needs NumPy and safetensors."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import wave
from tempfile import TemporaryDirectory

try:
    import numpy as np
    from safetensors.numpy import save_file
except ImportError:
    sys.exit(77)  # Optional converter dependencies


def checkpoint(directory, with_decoder=False):
    books, vocab = (8, 1025) if with_decoder else (2, 5)
    config = {
        "audio_vocab_size": vocab, "audio_mask_id": vocab - 1, "num_audio_codebook": books,
        "llm_config": {
            "vocab_size": 14, "hidden_size": 32, "num_attention_heads": 2,
            "num_key_value_heads": 1, "num_hidden_layers": 1, "intermediate_size": 64,
        },
    }
    # Include both serialized merge formats and a gap in the added token IDs.
    tags = ["lang_start", "lang_end", "instruct_start", "instruct_end", "text_start", "text_end"]
    tokenizer = {
        "model": {
            "type": "BPE", "vocab": {"N": 0, "o": 1, "n": 2, "e": 3, "No": 4, "ne": 5, "None": 6},
            "merges": ["N o", ["n", "e"], ["No", "ne"]],
        },
        "added_tokens": [{"id": i + 8, "content": f"<|{tag}|>"} for i, tag in enumerate(tags)],
    }
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer))

    weights = {
        "llm.embed_tokens.weight": np.ones((14, 32), np.float32),
        "llm.norm.weight": np.ones(32, np.float32),
        "audio_embeddings.weight": np.ones((books * vocab, 32), np.float32),
        "audio_heads.weight": np.zeros((books * vocab, 32), np.float32),
    }
    # Mask scores dominate but must never be returned.
    for i in range(books):
        weights["audio_heads.weight"][(i + 1) * vocab - 1] = 2
        weights["audio_heads.weight"][i * vocab + 2 * i + 1] = 1
    for name, shape in {
        "input_layernorm": (32,), "post_attention_layernorm": (32,),
        "self_attn.q_norm": (32,), "self_attn.k_norm": (32,),
        "self_attn.q_proj": (64, 32), "self_attn.k_proj": (32, 32),
        "self_attn.v_proj": (32, 32), "self_attn.o_proj": (32, 64),
        "mlp.gate_proj": (64, 32), "mlp.up_proj": (64, 32), "mlp.down_proj": (32, 64),
    }.items():
        weights[f"llm.layers.0.{name}.weight"] = np.zeros(shape, np.float32)
    save_file(weights, str(directory / "model.safetensors"))


def decoder_fixture(directory, frames):
    """Run a single active channel through all five stages, with a NumPy oracle."""
    directory.mkdir()
    channels = 64
    strides = [8, 5, 4, 2, 3]
    config = {
        "model_type": "higgs_audio_v2_tokenizer", "sample_rate": 24000,
        "codebook_size": 1024, "codebook_dim": 64,
        "acoustic_model_config": {"upsampling_ratios": strides, "hidden_size": 256,
                                  "decoder_hidden_size": channels},
    }
    (directory / "config.json").write_text(json.dumps(config))
    weights = {}

    def layer(name, shape, out):
        weights[name + ".bias"] = np.zeros(out, np.float32)
        weights[name + ".weight"] = np.zeros(shape, np.float32)
        return weights[name + ".weight"]

    def snake(name, width, x):
        weights[name + ".alpha"] = np.full((1, width, 1), 0.125, np.float32)
        return x + np.sin(x * 0.125)**2 / 0.125

    for i in range(8):
        prefix = f"quantizer.quantizers.{i}."
        embed = np.zeros((1024, 64), np.float32)
        embed[2 * i + 1, i] = 1 / 32
        weights[prefix + "codebook.embed"] = embed
        layer(prefix + "project_out", (1024, 64), 1024)[1, i] = 1
    layer("fc2", (256, 1024), 256)[2, 1] = 1
    layer("acoustic_decoder.conv1", (channels, 256, 7), channels)[0, 2, 3] = 1
    x = np.full(frames, 8 / 32, np.float32)
    for i, stride in enumerate(strides):
        prefix = f"acoustic_decoder.block.{i}."
        x = snake(prefix + "snake1", channels, x)
        taps = np.linspace(-0.2, 0.8, stride * 2, dtype=np.float32)
        layer(prefix + "conv_t1", (channels, channels // 2, 2 * stride), channels // 2)[0, 0] = taps
        channels //= 2
        # Independent transposed convolution by explicit zero insertion.
        up = np.zeros(len(x) * stride, np.float32)
        up[::stride] = x
        pad = (stride + 1) // 2
        x = np.convolve(up, taps)[pad:pad + len(up)]
        for j, dilation in enumerate((1, 3, 9), 1):
            unit = prefix + f"res_unit{j}."
            y = snake(unit + "snake1", channels, x)
            layer(unit + "conv1", (channels, channels, 7), channels)[0, 0, 4] = 1
            y = np.pad(y, (0, dilation))[dilation:]
            y = snake(unit + "snake2", channels, y)
            layer(unit + "conv2", (channels, channels, 1), channels)[0, 0, 0] = 0.03125
            x += y * 0.03125
    x = snake("acoustic_decoder.snake1", channels, x)
    layer("acoustic_decoder.conv2", (1, channels, 7), 1)[0, 0, 3] = 1
    save_file(weights, str(directory / "model.safetensors"))
    return np.floor(x / np.max(np.abs(x)) * 0.9 * 32768)


def main(cli):
    converter = Path(__file__).resolve().parents[1] / "models/convert-omnivoice-to-ggml.py"
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        checkpoint(directory)
        model = directory / "model.bin"
        tokens = directory / "tokens.bin"
        for storage in ("0", "1"):
            subprocess.run([sys.executable, converter, "--model", directory,
                            "--output", model, "--ftype", storage], check=True)
            args = [cli, "-m", model, "-o", tokens, "-t", "None", "--num-step", "2", "--duration", "1"]
            subprocess.run(args, check=True)
            np.testing.assert_array_equal(np.fromfile(tokens, "<i4"), [2, 25] + [1] * 25 + [3] * 25)
            assert subprocess.run([cli, "-m", model, "-t", "None", "-o", directory / "old.wav"]).returncode == 1
            # A truncated payload must fail cleanly before inference.
            model.write_bytes(model.read_bytes()[:-1])
            assert subprocess.run(args).returncode == 1

        checkpoint(directory, with_decoder=True)
        frames = 100  # exercise the boundary between two decoder chunks
        expected = decoder_fixture(directory / "audio_tokenizer", frames)
        subprocess.run([sys.executable, converter, "--model", directory, "--no-encoder", "--output", model], check=True)
        wav = directory / "speech.wav"
        subprocess.run([cli, "-m", model, "-t", "None", "--num-step", "1",
                        "--duration", "4", "-o", wav], check=True)
        with wave.open(str(wav)) as f:
            assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 24000, 2)
            assert f.getnframes() == frames * 960
            pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        np.testing.assert_allclose(pcm, expected, rtol=0, atol=2)

        data = np.repeat(np.arange(1, 16, 2), frames)
        np.array([8, frames, *data], dtype="<i4").tofile(tokens)
        decoded = directory / "decoded.WAV"
        args = [cli, "-m", model, "--decode-tokens", tokens, "-o", decoded]
        subprocess.run(args, check=True)
        assert decoded.read_bytes() == wav.read_bytes()
        for options in (["--encode-audio", wav], ["-t", "None", "--ref-audio", wav]):
            result = subprocess.run([cli, "-m", model, *options, "-o", directory / "ref.bin"],
                                    capture_output=True)
            assert result.returncode == 1 and b"no Higgs encoder" in result.stderr
        assert subprocess.run([cli, "-m", model, "-t", "None", "--ref-tokens", tokens,
                               "--ref-audio", wav, "-o", decoded]).returncode == 1
        # Reject aliases of an input even when their spelling differs.
        alias = directory / "audio_tokenizer" / ".." / model.name
        assert subprocess.run([cli, "-m", model, "-t", "None", "-o", alias]).returncode == 1
        assert subprocess.run([cli, "-m", model, "--decode-tokens", tokens, "-t", "None",
                               "-o", decoded]).returncode == 1
        data[0] = 1024
        np.array([8, frames, *data], dtype="<i4").tofile(tokens)
        assert subprocess.run(args).returncode == 1

        # Invalid decoder weights must not replace a working binary.
        original = model.read_bytes()
        # Presence of any encoder tensor requires the entire encoder.
        name = b"higgs.encoder.fc.bias"
        with model.open("ab") as f:
            f.write(struct.pack("<4i", 1, len(name), 0, 1024) + name + bytes(4096))
        result = subprocess.run([cli, "-m", model, "-t", "None", "-o", tokens], capture_output=True)
        assert result.returncode == 1 and b"missing tensor: higgs.encoder." in result.stderr
        model.write_bytes(original)
        codec = directory / "audio_tokenizer"
        (codec / "model.safetensors").write_bytes(b"truncated")
        assert subprocess.run([sys.executable, converter, "--model", directory,
                               "--output", model]).returncode != 0
        assert model.read_bytes() == original
        subprocess.run([sys.executable, converter, "--model", directory, "--no-codec",
                        "--output", model], check=True)
        assert b"higgs." not in model.read_bytes()


if __name__ == "__main__":
    main(sys.argv[1])
