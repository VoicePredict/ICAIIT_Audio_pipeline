from __future__ import annotations

from typing import Optional, List
import numpy as np
import torch

from audiopipe.core_types import Audio, Segment, Transcript
from audiopipe.stt.base import BaseSTT


class Wav2Vec2STT(BaseSTT):
    """
    Wav2Vec2 CTC STT via HuggingFace transformers.
    - Input: Audio mono float32 @ 16k
    - Output: Transcript(text=..., segments=[0..dur], words=None)
    """
    name = "wav2vec2"

    def __init__(
        self,
        *,
        model_id_or_path: str = "facebook/wav2vec2-base-960h",
        device: str = "cuda",          # "cuda" or "cpu"
        expected_sr: int = 16000,
        torch_dtype: str = "float32",  # "float32" or "float16" (fp16 only makes sense on cuda)
    ):
        super().__init__(expected_sr=expected_sr, require_mono=True)

        from transformers import AutoProcessor, AutoModelForCTC

        self.model_id_or_path = model_id_or_path
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.torch_dtype = torch_dtype

        self.processor = AutoProcessor.from_pretrained(model_id_or_path)
        self.model = AutoModelForCTC.from_pretrained(model_id_or_path)

        # dtype + device
        if self.device == "cuda" and torch_dtype == "float16":
            self.model = self.model.half()
        self.model = self.model.to(self.device)
        self.model.eval()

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
            x = x.astype(np.float32)

        # Processor expects array + sampling_rate
        inputs = self.processor(
            x,
            sampling_rate=audio.sr,
            return_tensors="pt",
            padding=True,
        )

        input_values = inputs["input_values"].to(self.device)
        input_values = input_values.to(dtype=next(self.model.parameters()).dtype)

        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        logits = self.model(input_values, attention_mask=attention_mask).logits  # [B, T, V]
        pred_ids = torch.argmax(logits, dim=-1)

        text = self.processor.batch_decode(pred_ids)[0].strip()

        segs: List[Segment] = [
            Segment(start_s=0.0, end_s=float(audio.duration_s), meta={"mode": "whole"})
        ]

        return Transcript(
            text=text,
            language=language,
            segments=segs,
            words=None,
            meta={
                "model": self.model_id_or_path,
                "device": self.device,
                "dtype": self.torch_dtype,
                "task": "transcribe",
            },
        )