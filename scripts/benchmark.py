"""Measure the end-to-end CLI with a fresh process per run. Standard library only."""

import argparse
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import wave


def measure(command, output, *, include_backend=False):
    start = perf_counter()
    result = subprocess.run([*command, "-o", str(output)], capture_output=True)
    elapsed = perf_counter() - start
    log = result.stderr.decode("utf-8", errors="replace")
    if result.returncode:
        raise SystemExit(log or f"CLI exited with status {result.returncode}")
    with wave.open(str(output), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24000, 1, 2):
            raise SystemExit("Expected 24 kHz mono PCM16 output")
        count = wav.getnframes()
        if not count or len(wav.readframes(count)) != count * 2:
            raise SystemExit("Empty or incomplete WAV")
        audio = count / wav.getframerate()
    match = re.search(r"^Timing \(s\): (.+)$", log, re.MULTILINE)
    if not match:
        raise SystemExit("Missing CLI timings. Rebuild omnivoice-cli before benchmarking.")
    times = {key: float(value) for key, value in re.findall(r"(\w+)=([0-9.]+)", match.group(1))}
    inference = times["encode"] + times["generate"] + times["decode"]
    row = dict(audio=audio, **times, inference=inference, wall=elapsed,
               inference_rtf=inference / audio, wall_rtf=elapsed / audio)
    if not include_backend:
        return row
    backend = re.search(r"^omnivoice-cli: .* backend: ([A-Za-z]+)", log, re.MULTILINE)
    if not backend:
        raise SystemExit("Missing CLI backend. Rebuild omnivoice-cli before benchmarking.")
    return backend.group(1).lower(), row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="build/bin/omnivoice-cli")
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu", "metal", "cuda", "vulkan"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", nargs="+", type=int, default=[32, 8])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--language", default="en")
    parser.add_argument("--text", default="I could hear the birds singing outside my window.")
    parser.add_argument("--duration", type=float, default=3.6, help="Target seconds, or 0 for automatic")
    parser.add_argument("--ref-audio", help="Also benchmark cloning with this WAV")
    parser.add_argument("--ref-text", help="Transcript of the reference WAV")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or min(args.steps) < 1 or args.threads < 1:
        parser.error("threads, runs and steps must be positive, and warmup must be nonnegative")
    if bool(args.ref_text) != bool(args.ref_audio):
        parser.error("provide --ref-audio and --ref-text together")

    base = [args.cli, "-m", args.model, "--backend", args.backend, "--threads", str(args.threads),
            "--language", args.language, "-t", args.text, "--duration", str(args.duration)]
    modes = {"tts": []}
    if args.ref_audio:
        modes["clone"] = ["--ref-audio", args.ref_audio, "--ref-text", args.ref_text]
    print(f"requested={args.backend} threads={args.threads} runs={args.runs} warmup={args.warmup} model={args.model}",
          flush=True)
    selected = None
    with TemporaryDirectory() as temp:
        for steps in args.steps:
            for mode, extra in modes.items():
                command = base + ["--num-step", str(steps)] + extra
                rows = []
                for i in range(-args.warmup, args.runs):
                    output = Path(temp) / f"{mode}-{steps}-{i}.wav"
                    backend, row = measure(command, output, include_backend=True)
                    if selected is None:
                        selected = backend
                        print(f"backend={selected}", flush=True)
                    elif selected != backend:
                        raise SystemExit(f"Backend changed from {selected} to {backend} during benchmark")
                    label = "warmup" if i < 0 else f"run={i + 1}"
                    if i >= 0:
                        rows.append(row)
                    print(mode, f"steps={steps}", label,
                          *(f"{k}={v:.4f}" for k, v in row.items()), flush=True)
                print(mode, f"steps={steps}", "median",
                      *(f"{k}={median(r[k] for r in rows):.4f}" for k in rows[0]), flush=True)


if __name__ == "__main__":
    main()
