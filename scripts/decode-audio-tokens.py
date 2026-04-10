#!/usr/bin/env python3
"""Decode audio tokens back to a WAV file using the Higgs Audio Tokenizer.

Takes a binary token file produced by omnivoice-cli and decodes it
to an audio waveform.

Usage:
    python decode-audio-tokens.py --input output.bin --output output.wav
    python decode-audio-tokens.py --input output.bin --output output.wav --model k2-fsa/OmniVoice

Input format: binary file with [num_codebooks(int32), num_frames(int32), tokens(int32 * C * T)]
"""

import argparse
import struct
import sys
import os

import numpy as np
import torch
import torchaudio


def get_parser():
    parser = argparse.ArgumentParser(
        description="Decode audio tokens to WAV file"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input binary token file from omnivoice-cli",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output WAV file path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="k2-fsa/OmniVoice",
        help="OmniVoice model path (to locate audio tokenizer)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for tokenizer (cpu, cuda)",
    )
    return parser


def main():
    args = get_parser().parse_args()

    # Load tokens
    print(f"Loading tokens from '{args.input}'...")
    with open(args.input, "rb") as f:
        C, T = struct.unpack("ii", f.read(8))
        tokens = np.fromfile(f, dtype=np.int32, count=C * T).reshape(C, T)

    print(f"Tokens: {C} codebooks x {T} frames")

    # Check for mask tokens (1024)
    mask_count = np.sum(tokens == 1024)
    if mask_count > 0:
        print(f"WARNING: {mask_count} mask tokens found ({mask_count * 100.0 / (C * T):.1f}%). "
              "Generation may have been incomplete.")
        # Replace mask tokens with 0 for decoding
        tokens[tokens == 1024] = 0

    # Load tokenizer
    print(f"Loading audio tokenizer from '{args.model}'...")

    if os.path.isdir(args.model):
        tokenizer_path = os.path.join(args.model, "audio_tokenizer")
        if not os.path.isdir(tokenizer_path):
            tokenizer_path = args.model
    else:
        from huggingface_hub import snapshot_download
        resolved_path = snapshot_download(args.model)
        tokenizer_path = os.path.join(resolved_path, "audio_tokenizer")

    from transformers import HiggsAudioV2TokenizerModel

    tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(tokenizer_path).to(args.device)

    # Decode
    print("Decoding tokens to audio...")
    codes_tensor = torch.from_numpy(tokens).unsqueeze(0).to(args.device)  # [1, C, T]

    with torch.no_grad():
        audio = tokenizer.decode(codes_tensor).audio_values[0]  # [1, samples]

    audio = audio.cpu()
    sample_rate = 24000

    print(f"Audio: {audio.size(-1)} samples ({audio.size(-1) / sample_rate:.2f}s)")

    # Normalize
    peak = audio.abs().max()
    if peak > 1e-6:
        audio = audio / peak * 0.9

    # Save
    torchaudio.save(args.output, audio, sample_rate)
    print(f"Saved to '{args.output}'")


if __name__ == "__main__":
    main()
