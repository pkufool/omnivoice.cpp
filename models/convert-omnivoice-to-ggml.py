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
    parser.add_argument("--no-encoder", action="store_true",
                        help="Omit the reference audio encoder and keep the WAV decoder")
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


def write_encoder(checkpoint, codec, emit):
    """Export only the reference encoder, sharing the decoder's RVQ tables."""
    dac = codec["acoustic_model_config"]
    hubert = codec["semantic_model_config"]
    if (dac["downsampling_ratios"] != dac["upsampling_ratios"] or dac["encoder_hidden_size"] != 64
            or codec["semantic_sample_rate"] != 16000 or codec["downsample_factor"] != 320
            or codec["kernel_size"] != 3 or codec["unit_kernel_size"] != 3
            or any(codec[key] != [1, 1] for key in ("strides", "channel_ratios", "block_dilations"))
            or hubert["model_type"] != "hubert" or hubert["hidden_size"] != 768
            or hubert["num_attention_heads"] != 12 or hubert["num_hidden_layers"] != 12
            or hubert["intermediate_size"] != 3072 or hubert["do_stable_layer_norm"]
            or hubert["layer_norm_eps"] != 1e-5 or hubert["hidden_act"] != "gelu"
            or hubert["conv_dim"] != [512] * 7 or hubert["conv_kernel"] != [10, 3, 3, 3, 3, 2, 2]
            or hubert["conv_stride"] != [5, 2, 2, 2, 2, 2, 2] or hubert["conv_bias"]
            or hubert["feat_extract_norm"] != "group" or hubert["feat_extract_activation"] != "gelu"
            or not hubert["feat_proj_layer_norm"] or hubert["num_conv_pos_embedding_groups"] != 16
            or hubert["num_conv_pos_embeddings"] != 128 or hubert["conv_pos_batch_norm"]):
        raise ValueError("Unsupported Higgs encoder configuration")

    def layer(name, shape):
        emit(name + ".weight", shape)
        emit(name + ".bias", (shape[0],))

    print("Converting Higgs V2 reference encoder...")
    channels = 64
    layer("acoustic_encoder.conv1", (channels, 1, 7))
    for i, stride in enumerate(dac["downsampling_ratios"]):
        prefix = f"acoustic_encoder.block.{i}."
        for j in range(1, 4):
            unit = prefix + f"res_unit{j}."
            for n, kernel in [(1, 7), (2, 1)]:
                emit(unit + f"snake{n}.alpha", (1, channels, 1))
                layer(unit + f"conv{n}", (channels, channels, kernel))
        emit(prefix + "snake1.alpha", (1, channels, 1))
        layer(prefix + "conv1", (channels * 2, channels, 2 * stride))
        channels *= 2
    emit("acoustic_encoder.snake1.alpha", (1, channels, 1))
    layer("acoustic_encoder.conv2", (256, channels, 3))

    for i, kernel in enumerate(hubert["conv_kernel"]):
        prefix = f"semantic_model.feature_extractor.conv_layers.{i}."
        emit(prefix + "conv.weight", (512, 512 if i else 1, kernel))
        if i == 0:
            layer(prefix + "layer_norm", (512,))
    layer("semantic_model.feature_projection.layer_norm", (512,))
    layer("semantic_model.feature_projection.projection", (768, 512))

    # Fold HuBERT's weight normalization along the kernel dimension once.
    prefix = "semantic_model.encoder.pos_conv_embed.conv."
    g = checkpoint.get_tensor(prefix + "parametrizations.weight.original0")
    v = checkpoint.get_tensor(prefix + "parametrizations.weight.original1")
    if g.shape != (1, 1, 128) or v.shape != (768, 48, 128):
        raise ValueError("Invalid HuBERT positional convolution weights")
    norm = np.sqrt(np.sum(v.astype(np.float64)**2, axis=(0, 1), keepdims=True))
    if not np.all(norm > 0):
        raise ValueError("Invalid HuBERT positional convolution norm")
    emit(prefix + "weight", v.shape, v * (g / norm).astype(np.float32))
    emit(prefix + "bias", (768,))
    layer("semantic_model.encoder.layer_norm", (768,))
    for i in range(12):
        prefix = f"semantic_model.encoder.layers.{i}."
        for name in ("q", "k", "v", "out"):
            layer(prefix + f"attention.{name}_proj", (768, 768))
        layer(prefix + "layer_norm", (768,))
        layer(prefix + "feed_forward.intermediate_dense", (3072, 768))
        layer(prefix + "feed_forward.output_dense", (768, 3072))
        layer(prefix + "final_layer_norm", (768,))

    emit("encoder_semantic.conv.weight", (768, 768, 3))
    for i in range(2):
        prefix = f"encoder_semantic.conv_blocks.{i}."
        for j in range(2):
            unit = prefix + f"res_units.{j}."
            emit(unit + "conv1.weight", (768, 768, 3))
            emit(unit + "conv2.weight", (768, 768, 1))
        layer(prefix + "conv", (768, 768, 3))
    layer("fc", (1024, 1024))
    for i in range(8):
        layer(f"quantizer.quantizers.{i}.project_in", (64, 1024))


def write_codec(output, directory, config, with_encoder):
    """Keep the codec in F32 to preserve nearest-neighbor decisions."""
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
        group = "higgs."

        def emit(name, shape, data=None):
            if data is None:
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
            write_tensor(output, group + name, np.ascontiguousarray(data), 0)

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

        if with_encoder:
            group = "higgs.encoder."
            write_encoder(checkpoint, codec, emit)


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
                write_codec(output, codec, config, not args.no_encoder)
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
