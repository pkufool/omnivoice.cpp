"""Generate speech and design a second voice with one model load."""

import argparse
from pathlib import Path

from omnivoice_cpp import OmniVoice, save_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Converted OmniVoice .bin file")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--num-step", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with OmniVoice(args.model, backend=args.backend) as model:
        print(f"Using {model.backend} at {model.sample_rate} Hz")
        speech = model.generate(
            "The morning sun was just beginning to shine through the trees.",
            language="en", num_step=args.num_step,
        )
        designed = model.generate(
            "The train will arrive at platform three.",
            language="en", instruct="female, low pitch, british accent",
            num_step=args.num_step,
        )

    # The NumPy arrays remain usable after the model is closed.
    save_wav(args.output_dir / "speech.wav", speech)
    save_wav(args.output_dir / "designed.wav", designed)


if __name__ == "__main__":
    main()
