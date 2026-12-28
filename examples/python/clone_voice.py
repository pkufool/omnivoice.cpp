"""Encode one reference WAV and reuse its voice for multiple sentences."""

import argparse
from pathlib import Path

from omnivoice_cpp import OmniVoice, save_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Converted model with the Higgs encoder")
    parser.add_argument("reference", type=Path, help="Reference WAV file")
    parser.add_argument("transcript", help="Words spoken in the reference WAV")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--num-step", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sentences = [
        "I could hear the birds singing outside my window.",
        "In the distance, the mountains were still covered in snow.",
    ]
    with OmniVoice(args.model, backend=args.backend) as model:
        prompt = model.create_voice_clone_prompt(args.reference, args.transcript)
        for index, text in enumerate(sentences, 1):
            output = args.output_dir / f"clone-{index}.wav"
            if output.exists() and output.samefile(args.reference):
                parser.error("Choose an output directory that will not overwrite the reference")
            audio = model.generate(text, language="en", voice_clone_prompt=prompt, num_step=args.num_step)
            save_wav(output, audio)
            print(f"{output} ({len(audio) / model.sample_rate:.2f} s on {model.backend})")


if __name__ == "__main__":
    main()
