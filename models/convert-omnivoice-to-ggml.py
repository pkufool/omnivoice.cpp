#!/usr/bin/env python3
"""Convert OmniVoice PyTorch model to ggml binary format.

Usage:
    python convert-omnivoice-to-ggml.py --model k2-fsa/OmniVoice --output omnivoice-model.bin
    python convert-omnivoice-to-ggml.py --model ./local_model_dir --output omnivoice-model.bin --ftype 0
    python convert-omnivoice-to-ggml.py --model ./local_model_dir --output voice-q8.bin --ftype q8_0
    python convert-omnivoice-to-ggml.py --model ./local_model_dir --output voice-small.bin --ftype q8_0 --codec-ftype f16

The output binary can be loaded by the omnivoice.cpp C++ inference engine.
"""

import argparse
import ctypes as ct
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

OMNIVOICE_FILE_MAGIC = 0x6F6D6E69  # "omni"

# File tensor types use the ggml_type IDs from ggml/include/ggml.h.
TYPES = {"f32": 0, "f16": 1, "q4_0": 2, "q5_0": 6, "q8_0": 8, "q4_k": 12, "q5_k": 13, "q6_k": 14}


def precision(value):
    # Keep the original numeric --ftype 0 and 1 interface.
    return {"0": "f32", "1": "f16"}.get(value, value.lower())


class Quantizer:
    """Call the same ggml block quantizers used by the native backend."""

    def __init__(self, name, library):
        if sys.byteorder != "little":
            raise ValueError("Quantization requires a little-endian host")
        if library is None:
            build = Path(__file__).resolve().parents[1] / "build"
            filename = {"darwin": "libggml-base.dylib", "win32": "ggml-base.dll"}.get(
                sys.platform, "libggml-base.so")
            paths = [build / d / filename for d in ("ggml/src", "bin", "bin/Release")]
            library = next((p for p in paths if p.is_file()), None)
        if not library or not library.is_file():
            raise FileNotFoundError("Build ggml-base with -DBUILD_SHARED_LIBS=ON or pass --ggml-lib PATH")
        lib = ct.CDLL(str(library.resolve()))
        lib.ggml_type_name.argtypes = [ct.c_int]
        lib.ggml_type_name.restype = ct.c_char_p
        lib.ggml_blck_size.argtypes = [ct.c_int]
        lib.ggml_blck_size.restype = ct.c_int64
        lib.ggml_row_size.argtypes = [ct.c_int, ct.c_int64]
        lib.ggml_row_size.restype = ct.c_size_t
        lib.ggml_quantize_chunk.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64,
                                            ct.c_int64, ct.c_int64, ct.c_void_p]
        lib.ggml_quantize_chunk.restype = ct.c_size_t
        self.type = TYPES[name]
        if lib.ggml_type_name(self.type).decode().lower() != name:
            raise ValueError(f"Incompatible ggml library for {name}")
        self.block = lib.ggml_blck_size(self.type)
        self.matrices = 0
        self.lib = lib

    def write(self, output, tensor):
        rows, width = tensor.shape
        if not rows or not width or width % self.block:
            raise ValueError(f"Invalid matrix {tensor.shape} for {self.block}-element blocks")
        row_bytes = self.lib.ggml_row_size(self.type, width)
        # Bound scratch memory even for the 150k-row vocabulary matrix.
        batch = max(1, (4 * 1024 * 1024) // width)
        for start in range(0, rows, batch):
            src = np.ascontiguousarray(tensor[start:start + batch], dtype=np.float32)
            if not np.isfinite(src).all():
                raise ValueError("Cannot quantize non-finite weights")
            dst = np.empty((len(src), row_bytes), dtype=np.uint8)
            size = self.lib.ggml_quantize_chunk(self.type, src.ctypes.data, dst.ctypes.data,
                                                0, len(src), width, None)
            if size != dst.nbytes:
                raise ValueError("Unexpected number of bytes from ggml_quantize_chunk")
            dst.tofile(output)
        self.matrices += 1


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
        type=precision,
        default="f16",
        choices=TYPES,
        help="Transformer precision (default f16, 0 and 1 alias f32 and f16)",
    )
    parser.add_argument("--ggml-lib", type=Path, help="Path to a shared ggml-base library for quantization")
    parser.add_argument("--codec", type=Path, help="Local Higgs audio_tokenizer directory")
    parser.add_argument("--codec-ftype", type=precision, choices=("f32", "f16", "q8_0"), default="f32",
                        help="Higgs encoder and decoder weight precision (default f32)")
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


def write_tensor(output, name, tensor, ftype, quantizer=None):
    if tensor.ndim not in (1, 2):
        raise ValueError(f"Unexpected shape {tensor.shape} for {name}")
    # Keep all vectors (normalization, biases and Snake parameters) in F32.
    storage = 0
    if tensor.ndim == 2:
        storage = 1 if ftype else 0
        if quantizer:
            if tensor.shape[1] % quantizer.block == 0:
                storage = quantizer.type
            else:
                print(f"Keeping {name} in F16, width is not a multiple of {quantizer.block}")
    name_bytes = name.encode("utf-8")
    output.write(struct.pack("<iii", tensor.ndim, len(name_bytes), storage))
    output.write(struct.pack(f"<{tensor.ndim}i", *reversed(tensor.shape)))
    output.write(name_bytes)
    if storage > 1:
        quantizer.write(output, tensor)
    else:
        tensor.astype("<f2" if storage else "<f4", copy=False).tofile(output)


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


def write_codec(output, directory, config, with_encoder, ftype, quantizer):
    """Reduce convolution and HuBERT weights, keeping RVQ and fusion in F32."""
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
            # Errors in the first two acoustic blocks change many downstream
            # reference IDs. Keep them and the RVQ/fusion path in F32.
            full = name.startswith(("quantizer.", "fc.", "fc2.", "acoustic_encoder.conv1.",
                                    "acoustic_encoder.block.0.", "acoustic_encoder.block.1."))
            write_tensor(output, group + name, np.ascontiguousarray(data),
                         0 if full else ftype, None if full else quantizer)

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
    ftype = TYPES[args.ftype]
    quantizer = Quantizer(args.ftype, args.ggml_lib) if ftype > 1 else None
    codec_ftype = TYPES[args.codec_ftype]
    codec_quantizer = Quantizer(args.codec_ftype, args.ggml_lib) if codec_ftype > 1 else None
    directory = Path(args.model)
    if not directory.is_dir():
        from huggingface_hub import snapshot_download

        patterns = ["config.json", "tokenizer.json", "model*.safetensors"]
        if not args.codec:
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
    if not (codec / "config.json").is_file() or not (codec / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"Missing Higgs config.json or model.safetensors in {codec}. "
            "Include the audio_tokenizer directory or specify --codec PATH."
        )

    # Only replace the requested output after all weights have been validated.
    output_path = Path(args.output)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as temp:
        pending = Path(temp) / "model.bin"
        with pending.open("wb") as output:
            write_header(output, config, ftype)
            write_tokenizer(output, tokenizer, config["llm_config"]["vocab_size"])
            write_codec(output, codec, config, not args.no_encoder, codec_ftype, codec_quantizer)
            if codec_quantizer:
                print(f"Quantized {codec_quantizer.matrices} Higgs matrices to {args.codec_ftype}")
            for path in weights:
                print(f"Converting {path.name}...")
                with safe_open(path, framework="numpy") as checkpoint:
                    for name in checkpoint.keys():
                        if name != "codebook_layer_offsets":
                            # Audio embeddings and the prediction head stay floating point.
                            write_tensor(output, name, checkpoint.get_tensor(name), ftype,
                                         quantizer if name.startswith("llm.") else None)
        if quantizer:
            if not quantizer.matrices:
                raise ValueError(f"No transformer matrices compatible with {args.ftype}")
            print(f"Quantized {quantizer.matrices} transformer matrices to {args.ftype}")
        pending.replace(output_path)
    print(f"Done! Output: {output_path} ({output_path.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
