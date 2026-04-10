#!/usr/bin/env python3
"""Convert OmniVoice PyTorch model to ggml binary format.

Usage:
    python convert-omnivoice-to-ggml.py --model k2-fsa/OmniVoice --output omnivoice-model.bin
    python convert-omnivoice-to-ggml.py --model ./local_model_dir --output omnivoice-model.bin --ftype 0

The output binary can be loaded by the omnivoice.cpp C++ inference engine.
"""

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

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
        help="Output format: 0=float32, 1=float16 (default: 1)",
    )
    return parser


def main():
    args = get_parser().parse_args()

    print(f"Loading OmniVoice model from '{args.model}'...")

    # Import OmniVoice
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "OmniVoice"))
    from omnivoice.models.omnivoice import OmniVoice

    # Load model in train mode to skip loading Higgs tokenizer
    model = OmniVoice.from_pretrained(
        args.model, train=True, torch_dtype=torch.float32
    )
    model.eval()

    config = model.config
    llm_config = config.llm_config

    # Extract hyperparameters
    hparams = {
        "n_vocab": llm_config.vocab_size,
        "hidden_size": llm_config.hidden_size,
        "n_head": llm_config.num_attention_heads,
        "n_kv_head": getattr(llm_config, "num_key_value_heads", llm_config.num_attention_heads),
        "n_layer": llm_config.num_hidden_layers,
        "intermediate_size": llm_config.intermediate_size,
        "audio_vocab_size": config.audio_vocab_size,
        "audio_mask_id": config.audio_mask_id,
        "num_audio_codebook": config.num_audio_codebook,
        "rope_theta": getattr(llm_config, "rope_theta", 1000000.0),
        "rms_norm_eps": getattr(llm_config, "rms_norm_eps", 1e-6),
        "ftype": args.ftype,
    }

    print("Model hyperparameters:")
    for k, v in hparams.items():
        print(f"  {k}: {v}")

    # Load text tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Get vocabulary
    vocab = tokenizer.get_vocab()
    n_vocab = len(vocab)
    # Sort by ID
    sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])

    print(f"Vocabulary size: {n_vocab}")

    # Get BPE merges
    merges = []
    if hasattr(tokenizer, "bpe_ranks"):
        # tiktoken-style
        merges_data = tokenizer.bpe_ranks
        sorted_merges = sorted(merges_data.items(), key=lambda x: x[1])
        for (a, b), _ in sorted_merges:
            merges.append((a, b))
    elif hasattr(tokenizer, "backend_tokenizer"):
        # HuggingFace tokenizers
        bt = tokenizer.backend_tokenizer
        if hasattr(bt, "model") and hasattr(bt.model, "merges"):
            for merge_str in bt.model.merges:
                parts = merge_str.split(" ", 1)
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))

    print(f"BPE merges: {len(merges)}")

    # Write output file
    fout = open(args.output, "wb")

    # Magic
    fout.write(struct.pack("I", OMNIVOICE_FILE_MAGIC))

    # Hyperparameters
    fout.write(struct.pack("i", hparams["n_vocab"]))
    fout.write(struct.pack("i", hparams["hidden_size"]))
    fout.write(struct.pack("i", hparams["n_head"]))
    fout.write(struct.pack("i", hparams["n_kv_head"]))
    fout.write(struct.pack("i", hparams["n_layer"]))
    fout.write(struct.pack("i", hparams["intermediate_size"]))
    fout.write(struct.pack("i", hparams["audio_vocab_size"]))
    fout.write(struct.pack("i", hparams["audio_mask_id"]))
    fout.write(struct.pack("i", hparams["num_audio_codebook"]))
    fout.write(struct.pack("f", hparams["rope_theta"]))
    fout.write(struct.pack("f", hparams["rms_norm_eps"]))
    fout.write(struct.pack("i", hparams["ftype"]))

    # Vocabulary
    fout.write(struct.pack("i", n_vocab))
    for token_str, token_id in sorted_vocab:
        token_bytes = token_str.encode("utf-8")
        fout.write(struct.pack("i", len(token_bytes)))
        fout.write(token_bytes)

    # BPE merges
    fout.write(struct.pack("i", len(merges)))
    for a, b in merges:
        a_bytes = a.encode("utf-8") if isinstance(a, str) else a
        b_bytes = b.encode("utf-8") if isinstance(b, str) else b
        fout.write(struct.pack("i", len(a_bytes)))
        fout.write(a_bytes)
        fout.write(struct.pack("i", len(b_bytes)))
        fout.write(b_bytes)

    # Tensors
    state_dict = model.state_dict()

    print(f"\nWriting {len(state_dict)} tensors...")

    for name, tensor in state_dict.items():
        # Skip non-weight tensors
        if "codebook_layer_offsets" in name:
            continue

        data = tensor.squeeze().numpy()

        # Determine storage type
        # ftype 0 -> all f32, ftype 1 -> 2d tensors as f16, 1d as f32
        n_dims = len(data.shape)
        ftype_tensor = 0  # f32

        if args.ftype == 1 and n_dims >= 2:
            data = data.astype(np.float16)
            ftype_tensor = 1  # f16
        else:
            data = data.astype(np.float32)
            ftype_tensor = 0

        print(f"  {name}: {data.shape} -> {'f16' if ftype_tensor == 1 else 'f32'}")

        # Write tensor header
        name_bytes = name.encode("utf-8")
        fout.write(struct.pack("iii", n_dims, len(name_bytes), ftype_tensor))

        # Write dimensions (reversed order, matching ggml convention)
        for i in range(n_dims):
            fout.write(struct.pack("i", data.shape[n_dims - 1 - i]))

        # Write name
        fout.write(name_bytes)

        # Write data
        data.tofile(fout)

    fout.close()
    file_size = os.path.getsize(args.output)
    print(f"\nDone! Output: {args.output} ({file_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
