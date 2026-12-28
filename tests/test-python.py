"""Exercise the compiled pybind11 module with synthetic or full weights."""

from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import wave

try:
    import numpy as np
except ImportError:
    sys.exit(77)

# CTest passes the build directory. Wheel tests use the installed extension.
installed = len(sys.argv) == 1
if not installed:
    sys.path.insert(0, sys.argv[1])
def trace_step(frame, event, arg):
    if event == "line" and frame.f_code.co_filename == __file__:
        print("Last test:", frame.f_lineno, flush=True)
    return trace_step

sys.settrace(trace_step)
from omnivoice_cpp import OmniVoice, VoiceClonePrompt, compiled_backends, save_wav

if installed:
    from importlib.metadata import version
    expected = {("cpu", "vulkan"): "omnivoice-cpp-vulkan",
                ("cpu", "metal") if sys.platform == "darwin" else ("cpu",): "omnivoice-cpp"}
    if "cuda" in compiled_backends:
        from omnivoice_cpp import _cuda_major
        assert _cuda_major in ("11", "12")
        expected[("cpu", "cuda")] = f"omnivoice-cpp-cu{_cuda_major}"
    print(compiled_backends, version(expected[compiled_backends]))


def check_commands(root, model_path, output):
    # Use the test environment's own launchers, even if another CLI is on PATH.
    scripts = Path(sysconfig.get_path("scripts"))
    suffix = ".exe" if sys.platform == "win32" else ""
    cli = scripts / ("omnivoice-cli" + suffix)
    server = scripts / ("omnivoice-server" + suffix)
    for command, flag in ((cli, b"--ref-audio"), (server, b"--queue-size")):
        help_text = subprocess.check_output([command, "--help"], stderr=subprocess.STDOUT)
        assert flag in help_text
    invalid = subprocess.run([cli, "--backend", "unknown"], capture_output=True)
    assert invalid.returncode == 1 and b"invalid value for --backend" in invalid.stderr

    cli_output = root / "CLI 语音.wav"
    subprocess.run([cli, "-m", model_path, "-t", "None", "-o", cli_output,
                    "--backend", "cpu", "--threads", "2", "--duration", "0.12", "--num-step", "2"],
                   check=True)
    assert cli_output.read_bytes() == output.read_bytes()


def synthesis(root):
    try:
        from model_fixture import checkpoint, decoder_fixture
    except ImportError:
        sys.exit(77)

    checkpoint(root)
    expected = decoder_fixture(root / "audio_tokenizer", 3)
    converter = Path(__file__).resolve().parents[1] / "models/convert-omnivoice-to-ggml.py"
    model_path = root / "模型.bin"
    subprocess.run([sys.executable, converter, "--model", root, "--no-encoder", "--output", model_path],
                   check=True)

    with np.testing.assert_raises(ValueError):
        OmniVoice(model_path, backend="unknown")
    with np.testing.assert_raises(ValueError):
        OmniVoice(model_path, n_threads=0)
    with np.testing.assert_raises(RuntimeError):
        OmniVoice(root / "missing.bin", backend="cpu")

    with OmniVoice(model_path, backend="cpu", n_threads=2) as model:
        assert model.backend == "CPU" and model.sample_rate == 24000 and not model.has_encoder
        with np.testing.assert_raises(RuntimeError):
            model.create_voice_clone_prompt((np.ones(960, np.float32), 24000))
        for options in (dict(ref_text="None"), dict(speed=0), dict(num_step=0), dict(duration=-1),
                        dict(position_temperature=-1), dict(guidance_scale=float("nan")),
                        dict(max_duration=0), dict(max_duration=0.04), dict(max_duration=0.1, duration=0.12)):
            with np.testing.assert_raises(ValueError):
                model.generate("None", **options)
        with np.testing.assert_raises(ValueError):
            model.generate("invalid\0text")
        audio = model.generate("None", language="None", instruct="None", duration=0.12, max_duration=0.12, num_step=2)
        assert audio.dtype == np.float32 and audio.shape == (3 * 960,)
        assert model.generate("None", duration=2.12, max_duration=2.12, num_step=1).shape == (53 * 960,)
        assert np.isfinite(audio).all()
        np.testing.assert_array_equal(audio, model.generate("None", duration=0.12, num_step=2))

    model.close()
    with np.testing.assert_raises(RuntimeError):
        model.generate("None")
    with np.testing.assert_raises(ValueError):
        save_wav(model_path, audio)
    with np.testing.assert_raises(ValueError):
        save_wav(root / "invalid.wav", audio.reshape(2, -1))

    # A slice must own its backing storage even after the model and array are gone.
    view = audio[:]
    del audio, model
    output = root / "语音.wav"
    save_wav(output, view)
    with wave.open(str(output)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    np.testing.assert_allclose(pcm, expected, atol=2, rtol=0)
    if installed:
        check_commands(root, model_path, output)


def cloning(root, model_path):
    with OmniVoice(model_path, backend="cpu") as model:
        assert model.has_encoder
        ref = root / "reference.wav"
        save_wav(ref, 0.2 * np.sin(np.arange(4800) * 0.05))
        with wave.open(str(ref)) as wav:
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2") / 32768.0
        # Test the in-memory path with strided, double-precision samples.
        samples = np.repeat(pcm, 2)[::2]
        prompt = model.create_voice_clone_prompt((samples, model.sample_rate), "Hi.")
        assert isinstance(prompt, VoiceClonePrompt) and prompt.ref_text == "Hi."
        inputs = dict(text="Hello.", language="en", num_step=2, duration=0.4)
        direct = model.generate(**inputs, ref_audio=ref, ref_text="Hi.")
        reused = model.generate(**inputs, voice_clone_prompt=prompt)
        assert direct.shape == (10 * 960,)
        np.testing.assert_array_equal(direct, reused)
        np.testing.assert_array_equal(reused, model.generate(**inputs, voice_clone_prompt=prompt))
        with np.testing.assert_raises(ValueError):
            model.generate(**inputs, voice_clone_prompt=prompt, ref_audio=ref)
        with np.testing.assert_raises(ValueError):
            model.create_voice_clone_prompt((samples.reshape(2, -1), 24000))
        with np.testing.assert_raises(RuntimeError):
            model.create_voice_clone_prompt((samples[:100], 24000))


with TemporaryDirectory() as folder:
    if len(sys.argv) == 3:
        cloning(Path(folder), sys.argv[2])
    else:
        synthesis(Path(folder))
