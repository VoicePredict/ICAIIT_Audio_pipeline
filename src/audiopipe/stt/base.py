from __future__ import annotations

from typing import List, Optional
import numpy as np

from audiopipe.core_types import Audio, Segment, Transcript, Word

import logging
log = logging.getLogger(__name__)


class BaseSTT:
    """
    Base STT interface + shared helpers.
    Concrete classes implement _transcribe_audio(audio, **kwargs) -> Transcript
    """
    name: str = "base-stt"

    def __init__(self, *, expected_sr: Optional[int] = 16000, require_mono: bool = True):
        self.expected_sr = expected_sr
        self.require_mono = require_mono

    def transcribe(
        self,
        audio: Audio,
        *,
        segments: Optional[List[Segment]] = None,
        language: Optional[str] = None,
        task: str = "transcribe",   # or "translate"
        **kwargs,
    ) -> Transcript:
        self._validate_audio(audio)

        # If no segments provided -> transcribe full audio
        if not segments:
            return self._transcribe_audio(audio, language=language, task=task, **kwargs)

        # Otherwise transcribe each segment and stitch
        texts: List[str] = []
        out_words: List[Word] = []
        out_segs: List[Segment] = []

        for seg in segments:
            if seg.end_s <= seg.start_s:
                continue
            chunk = self.slice_audio(audio, seg.start_s, seg.end_s)
            tr = self._transcribe_audio(chunk, language=language, task=task, **kwargs)

            if tr.text:
                texts.append(tr.text.strip())

            # rebase timestamps to global timeline
            if tr.words:
                for w in tr.words:
                    out_words.append(
                        Word(
                            start_s=w.start_s + seg.start_s,
                            end_s=w.end_s + seg.start_s,
                            text=w.text,
                            prob=w.prob,
                        )
                    )

            out_segs.append(Segment(seg.start_s, seg.end_s, meta=seg.meta))

        full_text = " ".join([t for t in texts if t]).strip()

        log.info(f"STT={self.name} ({self.__class__.__name__}) sr={audio.sr} dur={audio.duration_s:.2f}s lang={language} words={len(out_words)}")
        log.debug(f"STT={self.name} ({self.__class__.__name__}) sr={audio.sr} dur={audio.duration_s:.2f}s lang={language} text: {full_text[:50]} words={len(out_words)}")

        return Transcript(
            text=full_text,
            language=language,
            segments=out_segs,
            words=out_words if out_words else None,
            meta={"mode": "by_segments", "stt": self.name},
        )

    def _transcribe_audio(self, audio: Audio, *, language: Optional[str], task: str, **kwargs) -> Transcript:
        raise NotImplementedError

    # ---- helpers ----
    def _validate_audio(self, audio: Audio) -> None:
        if self.expected_sr is not None and audio.sr != self.expected_sr:
            raise ValueError(
                f"{self.__class__.__name__} expects {self.expected_sr}Hz audio. Got sr={audio.sr}. "
                "Resample before STT."
            )
        if self.require_mono and audio.samples.ndim != 1:
            raise ValueError(f"STT expects mono audio shape (n,), got {audio.samples.shape}")
        if audio.samples.dtype != np.float32:
            pass

    @staticmethod
    def slice_audio(audio: Audio, start_s: float, end_s: float) -> Audio:
        a = max(0, int(start_s * audio.sr))
        b = min(len(audio.samples), int(end_s * audio.sr))
        return Audio(samples=audio.samples[a:b].astype(np.float32), sr=audio.sr)
