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
import os
import struct

import numpy as np
import soundfile as sf
import torch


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
        header = f.read(8)
        if len(header) != 8:
            raise ValueError("Truncated token header")
        C, T = struct.unpack("<ii", header)
        if C != 8 or T <= 0 or os.fstat(f.fileno()).st_size != 8 + 4 * C * T:
            raise ValueError(f"Invalid token file for Higgs Audio V2: {C} codebooks, {T} frames")
        tokens = np.fromfile(f, dtype="<i4", count=C * T).reshape(C, T)
        if tokens.min() < 0 or tokens.max() >= 1024:
            raise ValueError("Audio tokens must be in [0, 1023], with no remaining mask tokens")

    print(f"Tokens: {C} codebooks x {T} frames")

    # Load tokenizer
    print(f"Loading audio tokenizer from '{args.model}'...")

    if os.path.isdir(args.model):
        tokenizer_path = os.path.join(args.model, "audio_tokenizer")
        if not os.path.isdir(tokenizer_path):
            tokenizer_path = args.model
    else:
        from huggingface_hub import snapshot_download
        resolved_path = snapshot_download(args.model, allow_patterns=["audio_tokenizer/*"])
        tokenizer_path = os.path.join(resolved_path, "audio_tokenizer")

    from transformers import HiggsAudioV2TokenizerModel

    tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(tokenizer_path).to(args.device)

    # Decode
    print("Decoding tokens to audio...")
    codes_tensor = torch.from_numpy(tokens).unsqueeze(0).to(args.device, dtype=torch.long)  # [1, C, T]

    with torch.no_grad():
        audio = tokenizer.decode(codes_tensor).audio_values[0]  # [1, samples]

    audio = audio.cpu()
    sample_rate = tokenizer.config.sample_rate

    print(f"Audio: {audio.size(-1)} samples ({audio.size(-1) / sample_rate:.2f}s)")

    # Normalize
    peak = audio.abs().max()
    if peak > 1e-6:
        audio = audio / peak * 0.9

    # Save
    sf.write(args.output, audio.numpy().T, sample_rate)
    print(f"Saved to '{args.output}'")


if __name__ == "__main__":
    main()
