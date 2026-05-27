from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Dict, Optional, List, Tuple
import numpy as np

import requests
import soundfile as sf
import soxr



@dataclass
class Audio:
    samples: np.ndarray  # mono float32 [-1..1]
    sr: int

    @property
    def duration_s(self) -> float:
        return float(len(self.samples)) / float(self.sr)

    @staticmethod
    def _to_mono_float32(x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            x = x.mean(axis=1)

        x = x.astype(np.float32)

        mx = float(np.max(np.abs(x))) if x.size else 0.0
        if mx > 1.5:
            x = x / mx

        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def resample(self, target_sr: int, *, quality: str = "HQ") -> "Audio":
        """
        Resample using soxr 
        quality: 'QQ'|'LQ'|'MQ'|'HQ'|'VHQ'  
        """
        target_sr = int(target_sr)
        if self.sr == target_sr:
            return self

        y = soxr.resample(self.samples, self.sr, target_sr, quality=quality)
        y = np.clip(y.astype(np.float32), -1.0, 1.0)
        return Audio(samples=y, sr=target_sr)

    @classmethod
    def from_wav_path(cls, path: str, *, target_sr: int | None = None) -> "Audio":
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        audio = cls(samples=cls._to_mono_float32(data), sr=int(sr))
        return audio.resample(target_sr) if target_sr else audio

    @classmethod
    def from_wav_bytes(cls, wav_bytes: bytes, *, target_sr: int | None = None) -> "Audio":
        with io.BytesIO(wav_bytes) as f:
            data, sr = sf.read(f, dtype="float32", always_2d=False)
        audio = cls(samples=cls._to_mono_float32(data), sr=int(sr))
        return audio.resample(target_sr) if target_sr else audio

    @classmethod
    def from_url(cls, url: str, *, target_sr: int | None = None, timeout: int = 30) -> "Audio":
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return cls.from_wav_bytes(r.content, target_sr=target_sr)


    def save_wav(self, path: str, *, subtype: str = "PCM_16") -> None:
                sf.write(path, self.samples, self.sr, subtype=subtype)


@dataclass
class Segment:
    start_s: float
    end_s: float
    meta: Dict[str, Any] = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class Transcript:
    text: str
    language: Optional[str] = None
    segments: Optional[List[Segment]] = None
    words: Optional[List[Word]] = None
    meta: Dict[str, Any] = None



@dataclass
class Word:
    start_s: float
    end_s: float
    text: str
    prob: Optional[float] = None


@dataclass
class Subtitles:
    entries: List[Tuple[float, float, str]]  # (start_s, end_s, text)

@dataclass
class EvaluationResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int
    hyp_len: int
    meta: Dict[str, Any] = None


@dataclass
class PipelineResult:
    audio_in: Audio
    audio_denoised: Optional[Audio]
    vad_segments: List[Segment]
    transcript: Transcript
    reference_text: str
    evaluation: EvaluationResult
    debug: Dict[str, Any] = None



