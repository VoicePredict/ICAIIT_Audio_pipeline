from __future__ import annotations

import typing
from typing import List
from audiopipe.core_types import Audio, Segment
import numpy as np

import logging
log = logging.getLogger(__name__)



class BaseVAD:
    """
    Base VAD:
      - validates audio format
      - calls implementation-specific inference (_infer_segments)
      - provides shared helpers (merge/extract/concat/mask)

    Child classes implement:
      - _infer_segments(audio) -> List[Segment]
    """
    name: str = "base"
    expected_sr: Optional[int] = None

    def __init__(self, *, expected_sr: Optional[int] = None, require_mono: bool = True):
        if expected_sr is not None:
            self.expected_sr = int(expected_sr)
        self.require_mono = bool(require_mono)

    def get_speech_segments(self, audio: Audio) -> List[Segment]:
        self._validate_audio(audio)
        segs = self._infer_segments(audio)
        segs = sorted([s for s in segs if s.end_s > s.start_s], key=lambda s: s.start_s) # normalize/order
        
        dt_ms = 1000.0 * sum(s.end_s - s.start_s for s in segs)
        log.info( f"VAD={self.name} ({self.__class__.__name__}) sr={audio.sr} dur={audio.duration_s}s -> {len(segs)} segments ({dt_ms:.1f} ms)")  

        return segs

    # ---- to implement in subclasses ----
    def _infer_segments(self, audio: Audio) -> List[Segment]:
        raise NotImplementedError

    # ---- validation ----
    def _validate_audio(self, audio: Audio) -> None:
        if self.expected_sr is not None and audio.sr != self.expected_sr:
            raise ValueError(
                f"{self.__class__.__name__} expects {self.expected_sr}Hz input. "
                f"Got sr={audio.sr}. Resample before VAD."
            )
        x = audio.samples
        if self.require_mono and x.ndim != 1:
            raise ValueError(f"VAD expects mono audio shape (n,), got {x.shape}")
        if x.dtype != np.float32:
            pass

    @staticmethod
    def merge_close_segments(segments: List[Segment], *, gap_s: float = 0.2) -> List[Segment]:
        if not segments:
            return []
        segs = sorted(segments, key=lambda s: s.start_s)
        merged: List[Segment] = [Segment(segs[0].start_s, segs[0].end_s, segs[0].meta)]
        for s in segs[1:]:
            last = merged[-1]
            if s.start_s - last.end_s <= gap_s:
                last.end_s = max(last.end_s, s.end_s)
            else:
                merged.append(Segment(s.start_s, s.end_s, s.meta))
        return merged

    @staticmethod
    def _slice_audio(audio: Audio, seg: Segment) -> Audio:
        a = max(0, int(seg.start_s * audio.sr))
        b = min(len(audio.samples), int(seg.end_s * audio.sr))
        return Audio(samples=audio.samples[a:b].astype(np.float32), sr=audio.sr)

    def extract_segments_audio(self, audio: Audio, segments: List[Segment]) -> List[Audio]:
        return [self._slice_audio(audio, s) for s in segments if s.end_s > s.start_s]

    def concat_segments(self, audio: Audio, segments: List[Segment], *, silence_ms: int = 0) -> Audio:
        pieces = []
        silence = np.zeros(int(audio.sr * silence_ms / 1000), dtype=np.float32) if silence_ms > 0 else None
        for s in segments:
            if s.end_s <= s.start_s:
                continue
            pieces.append(self._slice_audio(audio, s).samples)
            if silence is not None:
                pieces.append(silence)
        if not pieces:
            return Audio(samples=np.zeros(0, dtype=np.float32), sr=audio.sr)
        return Audio(samples=np.concatenate(pieces).astype(np.float32), sr=audio.sr)

    def mask_non_speech(self, audio: Audio, segments: List[Segment]) -> Audio:
        y = np.zeros_like(audio.samples, dtype=np.float32)
        for s in segments:
            if s.end_s <= s.start_s:
                continue
            a = max(0, int(s.start_s * audio.sr))
            b = min(len(audio.samples), int(s.end_s * audio.sr))
            y[a:b] = audio.samples[a:b]
        return Audio(samples=y, sr=audio.sr)
