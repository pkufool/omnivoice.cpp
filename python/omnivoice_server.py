"""Serve an OmniVoice model over HTTP with a bounded pool of inference workers."""

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
import logging
import math
from pathlib import Path
import struct
from typing import Literal, Optional
import wave

import numpy as np
from aiohttp import web
from omnivoice_cpp import OmniVoice
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError


log = logging.getLogger("omnivoice.server")
MAX_BODY = 2 * 1024 * 1024


class Speech(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)

    text: str = Field(validation_alias=AliasChoices("text", "input"), min_length=1, max_length=500)
    model: Literal["omnivoice"] = "omnivoice"
    response_format: Literal["wav"] = "wav"
    voice: Optional[str] = Field(default=None, min_length=1, max_length=64)
    ref_audio: Optional[str] = Field(default=None, min_length=1)
    ref_text: Optional[str] = Field(default=None, min_length=1, max_length=500)
    language: Optional[str] = Field(default=None, max_length=32)
    instruct: Optional[str] = Field(default=None, max_length=256)
    num_step: int = Field(default=8, ge=1, le=64)
    speed: float = Field(default=1, ge=0.5, le=2)
    duration: float = Field(default=0, ge=0)
    guidance_scale: float = Field(default=2, ge=0, le=20)
    denoise: bool = True


def decode_reference(encoded):
    """Accept audio data only. Clients can't select a path on the host."""
    try:
        data = base64.b64decode(encoded, validate=True)
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels, width, rate, frames = wav.getparams()[:4]
            if (channels not in (1, 2) or width != 2 or not 8000 <= rate <= 48000
                    or frames * 25 < rate or frames > 15 * rate):
                raise ValueError
            pcm = wav.readframes(frames)
            if len(pcm) != frames * width * channels:
                raise ValueError
    except (ValueError, wave.Error, struct.error, EOFError, RuntimeError):
        raise ValueError("ref_audio must be a base64 PCM16 WAV (mono/stereo, 8–48 kHz, 0.04–15 s)") from None
    samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, channels)
    return samples.mean(axis=1, dtype=np.float32) / 32768, rate


def encode_wav(audio, rate):
    """Match the native writer's peak normalization without per-request files."""
    peak = np.abs(audio).max()
    if peak > 1e-6:
        audio = audio / peak * 0.9
    pcm = np.floor(audio * 32768).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def error(status, message):
    headers = {"Retry-After": "1"} if status == 503 else {}
    return web.json_response({"error": message}, status=status, headers=headers)


class SpeechService:
    def __init__(self, model_path, backend, n_threads, workers, queue_size, queue_timeout, max_duration, voices):
        if workers < 1 or n_threads < 1 or queue_size < 0:
            raise ValueError("workers and threads must be positive and queue size nonnegative")
        if not math.isfinite(queue_timeout) or queue_timeout <= 0:
            raise ValueError("queue timeout must be finite and positive")
        if not math.isfinite(max_duration) or max_duration < 0.04:
            raise ValueError("maximum duration must be finite and at least one 40 ms frame")
        self.load = partial(OmniVoice, model_path, backend=backend, n_threads=n_threads)
        self.workers = workers
        self.queue_size = queue_size
        self.queue_timeout = queue_timeout
        self.max_duration = max_duration
        self.voices = voices
        self.prompts = {}
        self.waiting = 0
        self.active = set()

    async def lifecycle(self, app):
        self.idle = asyncio.Queue()
        models = []
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="omnivoice") as self.executor:
            try:
                for _ in range(self.workers):
                    model = await asyncio.to_thread(self.load)
                    models.append(model)
                    self.idle.put_nowait(model)
                # Snapshot these before serving. Property reads also take the model lock.
                self.backends = [model.backend for model in models]
                self.has_encoder = models[0].has_encoder
                self.rate = models[0].sample_rate
                for name, (path, text) in self.voices.items():
                    self.prompts[name] = await asyncio.to_thread(models[0].create_voice_clone_prompt, path, text)
                log.info("Ready on %s with %d named voices", self.backends, len(self.prompts))
                yield
            finally:
                # A disconnected client can leave an uncancellable native call in flight.
                await asyncio.gather(*self.active, return_exceptions=True)
                self.prompts.clear()
                for model in models:
                    await asyncio.to_thread(model.close)

    async def health(self, request):
        return web.json_response({
            "status": "ok", "backends": self.backends, "sample_rate": self.rate,
            "has_encoder": self.has_encoder, "voices": list(self.prompts),
            "workers": self.workers, "active": len(self.active),
            "waiting": self.waiting, "queue_size": self.queue_size,
        })

    def synthesize(self, model, speech):
        options = speech.model_dump(exclude={"model", "response_format", "voice", "ref_audio"})
        if speech.voice is not None:
            options["voice_clone_prompt"] = self.prompts[speech.voice]
        elif speech.ref_audio is not None:
            options["ref_audio"] = decode_reference(speech.ref_audio)
        audio = model.generate(**options, max_duration=self.max_duration)
        return encode_wav(audio, self.rate)

    def release(self, model, work):
        # Only the executor's completion releases capacity, never HTTP cancellation.
        self.active.remove(work)
        self.idle.put_nowait(model)
        if not work.cancelled():
            work.exception()  # Also retrieve exceptions after a disconnect.

    async def speech(self, request):
        if (request.content_type != "application/json"
                or request.headers.get("Content-Encoding", "identity").lower() != "identity"):
            return error(415, "expected uncompressed application/json")
        # Reserve capacity before buffering the body. All counters live on the event loop.
        if self.waiting + len(self.active) >= self.workers + self.queue_size:
            return error(503, "inference queue full")
        self.waiting += 1
        try:
            try:
                body = await asyncio.wait_for(request.read(), timeout=10)
                speech = Speech.model_validate_json(body)
            except asyncio.TimeoutError:
                return error(408, "request body timed out")
            except web.HTTPRequestEntityTooLarge:
                return error(413, "request body exceeds 2 MiB")
            except ValidationError as exc:
                issue = exc.errors(include_input=False)[0]
                field = ".".join(map(str, issue["loc"]))[:64] or "body"
                return error(400, f"{field}: {issue['msg']}")
            if speech.voice is not None and speech.voice not in self.prompts:
                return error(400, "unknown voice")
            if speech.voice is not None and speech.ref_audio is not None:
                return error(400, "choose either voice or ref_audio")
            if speech.ref_text is not None and speech.ref_audio is None:
                return error(400, "ref_text requires ref_audio")
            if speech.ref_audio is not None and not self.has_encoder:
                return error(400, "this model has no reference encoder")
            if speech.duration > self.max_duration:
                return error(400, "output exceeds max_duration")
            try:
                model = await asyncio.wait_for(self.idle.get(), self.queue_timeout)
            except asyncio.TimeoutError:
                return error(503, "inference queue timed out")
            work = asyncio.get_running_loop().run_in_executor(self.executor, self.synthesize, model, speech)
            self.active.add(work)
            work.add_done_callback(partial(self.release, model))
        finally:
            self.waiting -= 1
        try:
            wav = await asyncio.shield(work)
        except ValueError as exc:
            return error(400, str(exc))
        except Exception:
            log.exception("Speech synthesis failed")
            return error(500, "speech synthesis failed")
        return web.Response(body=wav, content_type="audio/wav", headers={"Cache-Control": "no-store"})


def create_app(model_path, *, backend="auto", n_threads=4, workers=1, queue_size=32,
               queue_timeout=30, max_duration=30, voices=None):
    service = SpeechService(model_path, backend, n_threads, workers, queue_size,
                            queue_timeout, max_duration, voices or {})
    app = web.Application(client_max_size=MAX_BODY,
                          handler_args={"handler_cancellation": True, "auto_decompress": False})
    app.cleanup_ctx.append(service.lifecycle)
    app.router.add_get("/health", service.health)
    app.router.add_post("/v1/audio/speech", service.speech)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Converted model file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu", "metal", "cuda", "vulkan"), default="auto")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per model")
    parser.add_argument("--workers", type=int, default=1, help="Independent model copies for parallel inference")
    parser.add_argument("--queue-size", type=int, default=32, help="Additional requests to accept while busy")
    parser.add_argument("--queue-timeout", type=float, default=30, help="Maximum wait for a model in seconds")
    parser.add_argument("--max-duration", type=float, default=30, help="Maximum generated seconds per request")
    parser.add_argument("--voice", action="append", nargs=3, metavar=("NAME", "WAV", "TRANSCRIPT"), default=[],
                        help="Encode a reusable named voice on startup (repeatable)")
    args = parser.parse_args()
    voices = {}
    for name, path, transcript in args.voice:
        if not name.strip() or len(name) > 64 or name != name.strip() or name in voices:
            parser.error("voice names must be unique and 1–64 characters long without surrounding spaces")
        voices[name] = (Path(path), transcript)
    logging.basicConfig(level=logging.INFO)
    try:
        app = create_app(args.model, backend=args.backend, n_threads=args.threads, workers=args.workers,
                         queue_size=args.queue_size, queue_timeout=args.queue_timeout,
                         max_duration=args.max_duration, voices=voices)
    except ValueError as exc:
        parser.error(str(exc))
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
