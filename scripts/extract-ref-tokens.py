#!/usr/bin/env python3
"""Extract reference audio tokens using the Higgs Audio Tokenizer.

Encodes a WAV audio file into discrete tokens that can be used
as reference audio input for omnivoice-cli.

Usage:
    python extract-ref-tokens.py --audio ref.wav --output ref.bin
    python extract-ref-tokens.py --audio ref.wav --output ref.bin --model k2-fsa/OmniVoice

Output format: binary file with [num_codebooks(int32), num_frames(int32), tokens(int32 * C * T)]
"""

import argparse
import os
import struct

import soundfile as sf
import torch
import torchaudio


def get_parser():
    parser = argparse.ArgumentParser(
        description="Extract reference audio tokens for omnivoice-cli"
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Input WAV audio file path",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output binary token file path",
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

    print(f"Loading audio tokenizer from '{args.model}'...")

    # Resolve model path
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

    # Load audio
    print(f"Loading audio from '{args.audio}'...")
    samples, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.T)

    # Convert to mono
    if waveform.size(0) > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Resample to 24kHz
    target_sr = tokenizer.config.sample_rate
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    # Align to hop_length
    hop_length = tokenizer.config.hop_length
    if waveform.size(-1) < hop_length:
        raise ValueError("Reference audio must contain at least one codec frame")
    clip_size = int(waveform.size(-1) % hop_length)
    if clip_size > 0:
        waveform = waveform[:, :-clip_size]

    print(f"Audio: {waveform.size(-1)} samples ({waveform.size(-1) / target_sr:.2f}s)")

    # Encode
    with torch.no_grad():
        codes = tokenizer.encode(
            waveform.unsqueeze(0).to(args.device)
        ).audio_codes.squeeze(0)  # [C, T]

    C, T = codes.shape
    print(f"Encoded: {C} codebooks x {T} frames")

    # Save as binary
    tokens = codes.cpu().numpy().astype("<i4")
    with open(args.output, "wb") as f:
        f.write(struct.pack("<ii", C, T))
        tokens.tofile(f)

    print(f"Saved to '{args.output}'")


if __name__ == "__main__":
    main()
