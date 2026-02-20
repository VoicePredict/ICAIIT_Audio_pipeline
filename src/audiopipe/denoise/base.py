from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from audiopipe.core_types import Audio


class BaseDenoiser(ABC):
    """Base denoiser interface."""
    name: str = "base-denoiser"

    def __init__(self, *, expected_sr: Optional[int] = None, require_mono: bool = True):
        self.expected_sr = expected_sr
        self.require_mono = require_mono

    def process(self, audio: Audio, **kwargs) -> Audio:
        #self._validate_audio(audio)
        out = self._process_audio(audio, **kwargs)
        #self._validate_audio(out, allow_sr_mismatch=True)  # out.sr may match; just ensure dtype/shape sane
        return out

    @abstractmethod
    def _process_audio(self, audio: Audio, **kwargs) -> Audio:
        raise NotImplementedError

    # ---- helpers ----
    def _validate_audio(self, audio: Audio, *, allow_sr_mismatch: bool = False) -> None:
        if not allow_sr_mismatch and self.expected_sr is not None and audio.sr != self.expected_sr:
            raise ValueError(
                f"{self.__class__.__name__} expects {self.expected_sr}Hz audio. Got sr={audio.sr}. "
                "Resample before denoise."
            )
        if self.require_mono and audio.samples.ndim != 1:
            raise ValueError(f"Denoiser expects mono audio shape (n,), got {audio.samples.shape}")
        if audio.samples.dtype != np.float32:
            # keep a single internal dtype policy (Audio should generally be float32)
            pass