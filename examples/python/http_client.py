"""Measure concurrent HTTP synthesis and optionally save the first result."""

import argparse
import asyncio
import io
import math
from pathlib import Path
from time import perf_counter
import wave

import aiohttp


async def benchmark(args):
    payload = {"text": args.text, "duration": args.duration, "num_step": args.num_step}
    if args.voice:
        payload["voice"] = args.voice
    url = args.url.rstrip("/") + "/v1/audio/speech"
    pending = iter(range(args.requests))
    latencies = []
    audio_seconds = 0
    rejected = 0
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=args.concurrency)) as session:
        async def worker():
            nonlocal audio_seconds, rejected
            for _ in pending:
                start = perf_counter()
                async with session.post(url, json=payload) as response:
                    if response.status == 503:
                        rejected += 1
                        continue
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status} {await response.text()}")
                    audio = await response.read()
                latencies.append(perf_counter() - start)
                with wave.open(io.BytesIO(audio)) as wav:
                    audio_seconds += wav.getnframes() / wav.getframerate()
                if args.output and len(latencies) == 1:
                    await asyncio.to_thread(args.output.write_bytes, audio)

        start = perf_counter()
        await asyncio.gather(*(worker() for _ in range(min(args.concurrency, args.requests))))
        elapsed = perf_counter() - start
    print(f"{len(latencies)} completed, {rejected} busy, {elapsed:.2f} s elapsed")
    if latencies:
        p95 = sorted(latencies)[math.ceil(len(latencies) * 0.95) - 1]
        print(f"{len(latencies)/elapsed:.2f} requests/s, p95 {p95:.2f} s, aggregate RTF {elapsed/audio_seconds:.3f}")
    if rejected:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--text", default="Good morning.")
    parser.add_argument("--voice", help="A voice configured at server startup")
    parser.add_argument("--num-step", type=int, default=8)
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output", type=Path, help="Save the first WAV response")
    args = parser.parse_args()
    if min(args.requests, args.concurrency) < 1:
        parser.error("requests and concurrency must be positive")
    asyncio.run(benchmark(args))
