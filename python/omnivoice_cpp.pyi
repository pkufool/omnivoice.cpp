from os import PathLike
from types import TracebackType
from typing import Literal, Optional, Tuple, Type, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Path = Union[str, PathLike[str]]
_Reference = Union[_Path, Tuple[ArrayLike, int]]
_Backend = Literal["auto", "cpu", "gpu", "metal", "cuda", "vulkan"]

compiled_backends: Tuple[str, ...]

class VoiceClonePrompt:
    @property
    def ref_text(self) -> str: ...

class OmniVoice:
    def __init__(self, model_path: _Path, *, backend: _Backend = "auto", n_threads: int = 4) -> None: ...
    @property
    def backend(self) -> str: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def has_encoder(self) -> bool: ...
    def close(self) -> None: ...
    def __enter__(self) -> "OmniVoice": ...
    def __exit__(self, exc_type: Optional[Type[BaseException]], exc_value: Optional[BaseException],
                 traceback: Optional[TracebackType]) -> None: ...
    def create_voice_clone_prompt(
        self, ref_audio: _Reference, ref_text: Optional[str] = None,
    ) -> VoiceClonePrompt: ...
    def generate(
        self, text: str, *, language: Optional[str] = None, instruct: Optional[str] = None,
        ref_audio: Optional[_Reference] = None, ref_text: Optional[str] = None,
        voice_clone_prompt: Optional[VoiceClonePrompt] = None, num_step: int = 32,
        guidance_scale: float = 2.0, speed: float = 1.0, duration: float = 0.0,
        denoise: bool = True, t_shift: float = 0.1, layer_penalty_factor: float = 5.0,
        position_temperature: float = 5.0, class_temperature: float = 0.0,
        max_duration: Optional[float] = None,
    ) -> NDArray[np.float32]: ...

def save_wav(path: _Path, samples: ArrayLike) -> None: ...
