#!/usr/bin/env python3
"""Convert OmniVoice PyTorch model to ggml binary format.

Usage:
    python convert-omnivoice-to-ggml.py --model k2-fsa/OmniVoice --output omnivoice-model.bin
    python convert-omnivoice-to-ggml.py --model ./local_model_dir --output omnivoice-model.bin --ftype 0

The output binary can be loaded by the omnivoice.cpp C++ inference engine.
"""

import argparse
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

OMNIVOICE_FILE_MAGIC = 0x6F6D6E69  # "omni"


def get_parser():
    parser = argparse.ArgumentParser(
        description="Convert OmniVoice model to ggml format"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model ID or local path (e.g., k2-fsa/OmniVoice)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output ggml model file path",
    )
    parser.add_argument(
        "--ftype",
        type=int,
        default=1,
        choices=[0, 1],
        help="Transformer precision: 0=float32, 1=float16 (default: 1)",
    )
    codec = parser.add_mutually_exclusive_group()
    codec.add_argument("--codec", type=Path, help="Local Higgs audio_tokenizer directory")
    codec.add_argument("--no-codec", action="store_true", help="Export a token-only model")
    return parser


def write_string(output, value):
    data = value.encode("utf-8")
    output.write(struct.pack("<i", len(data)))
    output.write(data)


def write_tokenizer(output, tokenizer, n_vocab):
    # Fast tokenizers store their merge ranks in tokenizer.json, not in a
    # public Python 'merges' attribute. Added tokens also have explicit IDs.
    model = tokenizer["model"]
    if model["type"] != "BPE" or not model.get("merges"):
        raise ValueError("Expected a Qwen byte-level BPE tokenizer with merge rules")
    vocab = [""] * n_vocab
    entries = list(model["vocab"].items())
    entries.extend((t["content"], t["id"]) for t in tokenizer.get("added_tokens", []))
    for token, index in entries:
        if not 0 <= index < n_vocab or vocab[index] not in ("", token):
            raise ValueError(f"Invalid tokenizer ID {index} for {token!r}")
        vocab[index] = token
    output.write(struct.pack("<i", n_vocab))
    for token in vocab:
        write_string(output, token)

    merges = model["merges"]
    output.write(struct.pack("<i", len(merges)))
    for pair in merges:
        left, right = pair.split(" ", 1) if isinstance(pair, str) else pair
        write_string(output, left)
        write_string(output, right)
    print(f"Vocabulary size: {n_vocab}, BPE merges: {len(merges)}")


def write_header(output, config, ftype):
    llm = config["llm_config"]
    rope = llm.get("rope_parameters") or {}
    output.write(struct.pack(
        "<I9i2fi",
        OMNIVOICE_FILE_MAGIC,
        llm["vocab_size"],
        llm["hidden_size"],
        llm["num_attention_heads"],
        llm.get("num_key_value_heads", llm["num_attention_heads"]),
        llm["num_hidden_layers"],
        llm["intermediate_size"],
        config["audio_vocab_size"],
        config["audio_mask_id"],
        config["num_audio_codebook"],
        rope.get("rope_theta", llm.get("rope_theta", 1000000.0)),
        llm.get("rms_norm_eps", 1e-6),
        ftype,
    ))


def write_tensor(output, name, tensor, ftype):
    if tensor.ndim not in (1, 2):
        raise ValueError(f"Unexpected shape {tensor.shape} for {name}")
    storage = ftype if tensor.ndim == 2 else 0
    data = tensor.astype("<f2" if storage else "<f4", copy=False)
    name_bytes = name.encode("utf-8")
    output.write(struct.pack("<iii", data.ndim, len(name_bytes), storage))
    output.write(struct.pack(f"<{data.ndim}i", *reversed(data.shape)))
    output.write(name_bytes)
    data.tofile(output)


def write_decoder(output, directory, config):
    """Keep the Higgs V2 decode path in F32, including the learned Snake parameters."""
    codec = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    dac = codec["acoustic_model_config"]
    channels = dac["decoder_hidden_size"]
    if (codec["model_type"] != "higgs_audio_v2_tokenizer" or codec["sample_rate"] != 24000
            or codec["codebook_size"] != 1024 or codec["codebook_dim"] != 64
            or dac["upsampling_ratios"] != [8, 5, 4, 2, 3] or dac["hidden_size"] != 256
            or not 32 <= channels <= 1024 or channels % 32 != 0
            or config["num_audio_codebook"] != 8 or config["audio_vocab_size"] != 1025
            or config["audio_mask_id"] != 1024):
        raise ValueError("Expected the 24 kHz, 8-codebook OmniVoice Higgs V2 codec")

    print("Converting Higgs V2 decoder...")
    with safe_open(directory / "model.safetensors", framework="numpy") as checkpoint:
        def emit(name, shape):
            data = checkpoint.get_tensor(name)
            if data.shape != shape:
                raise ValueError(f"Expected {name} shape {shape}, got {data.shape}")
            if name.endswith(".alpha"):
                data = data.reshape(-1)
            elif name.endswith(".conv_t1.weight"):
                # [in, out, kernel] -> [kernel * out, in] for overlap-add.
                data = data.transpose(2, 1, 0).reshape(-1, shape[0])
            elif data.ndim == 3:
                data = data.reshape(shape[0], -1)
            write_tensor(output, "higgs." + name, np.ascontiguousarray(data), 0)

        for i in range(8):
            prefix = f"quantizer.quantizers.{i}."
            emit(prefix + "codebook.embed", (1024, 64))
            emit(prefix + "project_out.weight", (1024, 64))
            emit(prefix + "project_out.bias", (1024,))
        emit("fc2.weight", (256, 1024))
        emit("fc2.bias", (256,))

        emit("acoustic_decoder.conv1.weight", (channels, 256, 7))
        emit("acoustic_decoder.conv1.bias", (channels,))
        for i, stride in enumerate(dac["upsampling_ratios"]):
            prefix = f"acoustic_decoder.block.{i}."
            emit(prefix + "snake1.alpha", (1, channels, 1))
            emit(prefix + "conv_t1.weight", (channels, channels // 2, 2 * stride))
            channels //= 2
            emit(prefix + "conv_t1.bias", (channels,))
            for j in range(1, 4):
                unit = prefix + f"res_unit{j}."
                for layer, kernel in [(1, 7), (2, 1)]:
                    emit(unit + f"snake{layer}.alpha", (1, channels, 1))
                    emit(unit + f"conv{layer}.weight", (channels, channels, kernel))
                    emit(unit + f"conv{layer}.bias", (channels,))
        emit("acoustic_decoder.snake1.alpha", (1, channels, 1))
        emit("acoustic_decoder.conv2.weight", (1, channels, 7))
        emit("acoustic_decoder.conv2.bias", (1,))


def main():
    args = get_parser().parse_args()
    directory = Path(args.model)
    if not directory.is_dir():
        from huggingface_hub import snapshot_download

        patterns = ["config.json", "tokenizer.json", "model*.safetensors"]
        if not args.no_codec and not args.codec:
            patterns += ["audio_tokenizer/config.json", "audio_tokenizer/model.safetensors"]
        directory = Path(snapshot_download(args.model, allow_patterns=patterns))

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    weights = [directory / "model.safetensors"]
    if not weights[0].is_file():
        weights = sorted(directory.glob("model-*-of-*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No OmniVoice safetensors weights in {directory}")

    codec = args.codec or directory / "audio_tokenizer"
    if not args.no_codec and not args.codec and not codec.is_dir():
        print("No audio_tokenizer directory, exporting a token-only model.")
        args.no_codec = True

    # Only replace the requested output after all weights have been validated.
    output_path = Path(args.output)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as temp:
        pending = Path(temp) / "model.bin"
        with pending.open("wb") as output:
            write_header(output, config, args.ftype)
            write_tokenizer(output, tokenizer, config["llm_config"]["vocab_size"])
            if not args.no_codec:
                write_decoder(output, codec, config)
            for path in weights:
                print(f"Converting {path.name}...")
                with safe_open(path, framework="numpy") as checkpoint:
                    for name in checkpoint.keys():
                        if name != "codebook_layer_offsets":
                            write_tensor(output, name, checkpoint.get_tensor(name), args.ftype)
        pending.replace(output_path)
    print(f"Done! Output: {output_path} ({output_path.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
