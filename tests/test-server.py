"""Exercise the HTTP service on loopback with controlled and real inference."""

import asyncio
import base64
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
import wave

if len(sys.argv) == 3 and not sys.argv[1].startswith("-"):
    # CTest supplies the extension and Python source directories.
    sys.path[:0] = sys.argv[1:]
    del sys.argv[1:]
    try:
        import aiohttp
        import pydantic
        import safetensors
    except ImportError:
        sys.exit(77)

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

import omnivoice_server as server
from model_fixture import checkpoint, decoder_fixture

ENDPOINT = "/v1/audio/speech"


class ControlledModel:
    backend = "CPU"
    sample_rate = 24000
    has_encoder = True

    def __init__(self, gate):
        self.gate = gate
        self.calls = []
        self.closed = False
        self.prompt = object()

    def create_voice_clone_prompt(self, path, transcript):
        return self.prompt

    def generate(self, **options):
        self.calls.append(options)
        if not self.gate.wait(5):
            raise RuntimeError("worker blocked too long")
        if options["text"] == "fail":
            raise RuntimeError("internal details")
        return np.ones(960, dtype=np.float32)

    def close(self):
        self.closed = True


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, **options):
        self.gate = threading.Event()
        self.models = [ControlledModel(self.gate) for _ in range(options.get("workers", 1))]
        with patch.object(server, "OmniVoice", side_effect=self.models):
            app = server.create_app("test.bin", **options)
            self.client = TestClient(TestServer(app))
            await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.addCleanup(self.gate.set)

    async def wait_for_load(self, active, waiting):
        async def poll():
            while True:
                async with self.client.get("/health") as response:
                    status = await response.json()
                    if (status["active"], status["waiting"]) == (active, waiting):
                        return status
                await asyncio.sleep(0.01)
        return await asyncio.wait_for(poll(), 2)

    def post(self, text):
        return asyncio.create_task(self.client.post(ENDPOINT, json={"text": text}))

    async def test_parallel_capacity_and_recovery(self):
        await self.start(workers=2, queue_size=2)
        calls = [self.post(str(i)) for i in range(4)]
        await self.wait_for_load(2, 2)
        overflow = await self.post("overflow")
        self.assertEqual(overflow.status, 503)
        self.assertEqual(overflow.headers["Retry-After"], "1")
        self.gate.set()
        for response in await asyncio.gather(*calls):
            self.assertEqual(response.status, 200)
            self.assertEqual(response.content_type, "audio/wav")
        self.assertTrue(all(model.calls for model in self.models))
        with self.assertLogs(server.log, level="ERROR"):
            failed = await self.post("fail")
        self.assertEqual(failed.status, 500)
        self.assertNotIn("internal details", await failed.text())
        self.assertEqual((await self.post("recovered")).status, 200)
        await self.client.close()
        self.assertTrue(all(model.closed for model in self.models))

    async def test_disconnect_and_timeout(self):
        await self.start(queue_size=1, queue_timeout=0.5)
        running = self.post("running")
        await self.wait_for_load(1, 0)
        queued = self.post("queued")
        await self.wait_for_load(1, 1)
        for task in (queued, running):
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        await self.wait_for_load(1, 0)
        timed_out = await self.post("timeout")
        self.assertEqual(timed_out.status, 503)
        self.assertIn("timed out", await timed_out.text())
        self.gate.set()
        await self.wait_for_load(0, 0)
        self.assertEqual((await self.post("next")).status, 200)
        self.assertEqual([c["text"] for c in self.models[0].calls], ["running", "next"])

    async def test_voice_and_request_validation(self):
        await self.start(voices={"host": ("host.wav", "Hello")})
        self.gate.set()
        for bad in ({"text": " "}, {"text": "x", "num_step": True}, {"text": "x", "duration": 31},
                    {"text": "x", "speed": "fast"}, {"text": "x", "injected": 1},
                    {"text": "x", "ref_text": "no audio"}, {"text": "x", "ref_audio": "/etc/passwd"},
                    {"text": "x", "voice": "unknown"}, {"text": "x", "voice": "host", "ref_audio": "a"}):
            self.assertEqual((await self.client.post(ENDPOINT, json=bad)).status, 400, bad)
        self.assertEqual((await self.client.post(ENDPOINT, data="not json")).status, 415)
        large = io.BytesIO(b"x" * (server.MAX_BODY + 1))
        response = await self.client.post(ENDPOINT, data=large, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status, 413)
        self.assertFalse(self.models[0].calls)
        wav = server.encode_wav(np.ones(2400, np.float32), 24000)
        for data in ({"input": "Hi", "voice": "host"},
                     {"text": "Test", "ref_audio": base64.b64encode(wav).decode(), "ref_text": "Hi"}):
            self.assertEqual((await self.client.post(ENDPOINT, json=data)).status, 200)
        named, inline = self.models[0].calls
        self.assertIs(named["voice_clone_prompt"], self.models[0].prompt)
        samples, rate = inline["ref_audio"]
        self.assertEqual((len(samples), rate), (2400, 24000))
        self.assertEqual(inline["ref_text"], "Hi")

    async def test_shutdown_drains_disconnected_inference(self):
        await self.start(queue_size=0)
        task = self.post("running")
        await self.wait_for_load(1, 0)
        self.assertEqual((await self.post("busy")).status, 503)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        closing = asyncio.create_task(self.client.close())
        await asyncio.sleep(0.05)
        self.assertFalse(self.models[0].closed)
        self.gate.set()
        await asyncio.wait_for(closing, 2)
        self.assertTrue(self.models[0].closed)

    async def test_native_concurrent_wavs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint(root)
            expected = decoder_fixture(root / "audio_tokenizer", 3)
            converter = Path(__file__).resolve().parents[1] / "models/convert-omnivoice-to-ggml.py"
            model = root / "model.bin"
            process = await asyncio.create_subprocess_exec(sys.executable, str(converter), "--model", str(root),
                                                           "--no-encoder", "--output", str(model))
            self.assertEqual(await process.wait(), 0)
            app = server.create_app(model, backend="cpu", n_threads=1, workers=2, max_duration=0.12)
            async with TestClient(TestServer(app)) as client:
                async def check():
                    data = {"text": "None", "duration": 0.12, "num_step": 2}
                    async with client.post(ENDPOINT, json=data) as response:
                        self.assertEqual(response.status, 200)
                        with wave.open(io.BytesIO(await response.read())) as wav:
                            self.assertEqual(wav.getparams()[:4], (1, 2, 24000, 2880))
                            pcm = np.frombuffer(wav.readframes(2880), dtype="<i2")
                            np.testing.assert_allclose(pcm, expected, rtol=0, atol=2)
                await asyncio.gather(*(check() for _ in range(8)))
                for data in ({"text": "None"}, {"text": "None", "ref_audio": "x"}):
                    self.assertEqual((await client.post(ENDPOINT, json=data)).status, 400)


if __name__ == "__main__":
    unittest.main()
