from __future__ import annotations

from typing import Optional, List, Iterable, Tuple
import numpy as np
import torch

from audiopipe.core_types import Audio, Segment, Transcript
from audiopipe.stt.base import BaseSTT


class Wav2Vec2STT(BaseSTT):
    """
    Wav2Vec2 CTC STT via HuggingFace transformers.
    - Input: Audio mono float32 @ 16k
    - Output: Transcript(text=..., segments=[...], words=None)

    WHAT CHANGED vs your version:
    - Added chunked inference to avoid OOM on long audio (hour files).
    - Added chunk_s + chunk_overlap_s parameters.
    - Decode each chunk separately and join texts.
    """
    name = "wav2vec2"

    def __init__(
        self,
        *,
        model_id_or_path: str = "facebook/wav2vec2-base-960h",
        device: str = "cuda",            # "cuda" or "cpu"
        expected_sr: int = 16000,
        torch_dtype: str = "float32",    # "float32" or "float16"
        chunk_s: float = 25.0,           # WHAT CHANGED: max chunk length in seconds
        chunk_overlap_s: float = 0.2,    # WHAT CHANGED: overlap between chunks in seconds
        max_seconds: Optional[float] = None,  # optional safety cap for debugging
    ):
        super().__init__(expected_sr=expected_sr, require_mono=True)

        from transformers import AutoProcessor, AutoModelForCTC

        self.model_id_or_path = model_id_or_path
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        # WHAT CHANGED:
        # Keep fp16 optional, but wav2vec2 CTC often behaves better in float32.
        self.torch_dtype = torch_dtype if self.device == "cuda" else "float32"

        self.chunk_s = float(chunk_s)
        self.chunk_overlap_s = float(chunk_overlap_s)
        self.max_seconds = max_seconds

        self.processor = AutoProcessor.from_pretrained(model_id_or_path)
        self.model = AutoModelForCTC.from_pretrained(model_id_or_path)

        # dtype + device
        if self.device == "cuda" and self.torch_dtype == "float16":
            self.model = self.model.half()
        else:
            self.model = self.model.float()

        self.model = self.model.to(self.device)
        self.model.eval()

    def _iter_chunks(self, x: np.ndarray, sr: int) -> Iterable[Tuple[int, int, np.ndarray]]:
        """
        WHAT CHANGED: helper to produce overlapping chunks.
        Yields (start_sample, end_sample, chunk_array).
        """
        assert sr > 0
        n = int(x.shape[0])
        if n == 0:
            return

        chunk_len = max(1, int(round(self.chunk_s * sr)))
        overlap_len = int(round(self.chunk_overlap_s * sr))
        hop = max(1, chunk_len - overlap_len)

        end_cap = n
        if self.max_seconds is not None:
            end_cap = min(end_cap, int(round(self.max_seconds * sr)))

        start = 0
        while start < end_cap:
            end = min(end_cap, start + chunk_len)
            yield start, end, x[start:end]
            start += hop

    @torch.no_grad()
    def _transcribe_one_chunk(self, chunk: np.ndarray, sr: int) -> str:
        """
        WHAT CHANGED: run model on a single chunk to keep memory bounded.
        """
        inputs = self.processor(
            chunk,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )

        input_values = inputs["input_values"].to(self.device)
        # make input dtype match model dtype
        input_values = input_values.to(dtype=next(self.model.parameters()).dtype)

        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        logits = self.model(input_values, attention_mask=attention_mask).logits  # [B, T, V]
        pred_ids = torch.argmax(logits, dim=-1)

        text = self.processor.batch_decode(pred_ids)[0].strip()
        return text

    @torch.no_grad()
    def _transcribe_audio(
        self,
        audio: Audio,
        *,
        language: Optional[str],
        task: str,
        **kwargs,
    ) -> Transcript:
        # wav2vec2 CTC is transcribe-only; ignore task/translate
        x = audio.samples
        if x.dtype != np.float32:
            x = x.astype(np.float32, copy=False)

        # WHAT CHANGED: chunked transcription to avoid OOM on long audio
        texts: List[str] = []
        segs: List[Segment] = []

        for s0, s1, chunk in self._iter_chunks(x, audio.sr):
            # (optional) skip tiny chunks
            if chunk.size < int(0.1 * audio.sr):  # <100ms
                continue

            t = self._transcribe_one_chunk(chunk, audio.sr)
            if t:
                texts.append(t)

            segs.append(
                Segment(
                    start_s=float(s0) / float(audio.sr),
                    end_s=float(s1) / float(audio.sr),
                    meta={"mode": "chunk", "chars": len(t)},
                )
            )

        full_text = " ".join([t for t in texts if t]).strip()

        # If no chunks produced text, fall back to empty.
        return Transcript(
            text=full_text,
            language=language,
            segments=segs if segs else [Segment(0.0, float(audio.duration_s), meta={"mode": "whole-empty"})],
            words=None,
            meta={
                "model": self.model_id_or_path,
                "device": self.device,
                "dtype": self.torch_dtype,
                "task": "transcribe",
                "chunk_s": self.chunk_s,
                "chunk_overlap_s": self.chunk_overlap_s,
            },
        )