from __future__ import annotations

from typing import List, Optional
import numpy as np

from audiopipe.core_types import Audio, Segment, Transcript, Word
from audiopipe.stt.base import BaseSTT


class FasterWhisperSTT(BaseSTT):
    name = "faster-whisper"

    def __init__(
        self,
        *,
        model_size: str = "large-v3",
        device: str = "cuda",               # "cuda" or "cpu"
        compute_type: str = "float16",      # "float16"/"int8_float16"/"int8"/"float32"
        expected_sr: int = 16000,
        beam_size: int = 5,
        vad_filter: bool = False,           # мы обычно уже делаем VAD сами
        word_timestamps: bool = True,
        #temperature: float = 0.0,
    ):
        super().__init__(expected_sr=expected_sr, require_mono=True)

        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.beam_size = int(beam_size)
        self.vad_filter = bool(vad_filter)
        self.word_timestamps = bool(word_timestamps)
        #self.temperature = float(temperature)

        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def _transcribe_audio(
        self,
        audio: Audio,
        *,
        language: Optional[str],
        task: str,
        **kwargs,
    ) -> Transcript:
        # faster-whisper принимает np.ndarray float32 16k mono
        x = audio.samples
        if x.dtype != np.float32:
            x = x.astype(np.float32)

        segments_iter, info = self.model.transcribe(
            x,
            language=language,
            task=task,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            word_timestamps=self.word_timestamps,
            #temperature=self.temperature,
            **kwargs,
        )

        text_parts: List[str] = []
        out_words: List[Word] = []
        out_segs: List[Segment] = []

        for seg in segments_iter:
            if seg.text:
                text_parts.append(seg.text.strip())

            out_segs.append(Segment(
                start_s=float(seg.start),
                end_s=float(seg.end),
                meta={"avg_logprob": getattr(seg, "avg_logprob", None)},
            ))

            if self.word_timestamps and getattr(seg, "words", None):
                for w in seg.words:
                    out_words.append(
                        Word(
                            start_s=float(w.start),
                            end_s=float(w.end),
                            text=str(w.word).strip(),
                            prob=float(getattr(w, "probability", 0.0)) if getattr(w, "probability", None) is not None else None,
                        )
                    )

        full_text = " ".join([t for t in text_parts if t]).strip()

        return Transcript(
            text=full_text,
            language=getattr(info, "language", language),
            segments=out_segs,
            words=out_words if out_words else None,
            meta={
                "model": self.model_size,
                "device": self.device,
                "compute_type": self.compute_type,
                "task": task,
                "beam_size": self.beam_size,
                #"temperature": self.temperature,
            },
        )
