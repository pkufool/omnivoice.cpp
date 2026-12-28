"""Load the CUDA libraries installed by pip before importing the native module."""

import ctypes as _ctypes
from importlib.metadata import distribution as _distribution
import sys as _sys


def _load_runtime():
    runtime = _distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia/cuda_runtime")
    cublas = _distribution("nvidia-cublas-cu12").locate_file("nvidia/cublas")
    if _sys.platform == "win32":
        paths = (runtime / "bin/cudart64_12.dll", cublas / "bin/cublasLt64_12.dll",
                 cublas / "bin/cublas64_12.dll")
    else:
        paths = (runtime / "lib/libcudart.so.12", cublas / "lib/libcublasLt.so.12",
                 cublas / "lib/libcublas.so.12")
    return [_ctypes.CDLL(str(path)) for path in paths]


_libraries = _load_runtime()
from .omnivoice_cpp import OmniVoice, VoiceClonePrompt, _cli_main, compiled_backends, save_wav

__all__ = ["OmniVoice", "VoiceClonePrompt", "compiled_backends", "save_wav"]
