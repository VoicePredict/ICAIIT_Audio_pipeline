from __future__ import annotations

from pathlib import Path
from typing import List, Optional
import numpy as np

from audiopipe.core_types import Audio, Segment
from audiopipe.vad.base import BaseVAD


import torch


def _silero_repo_or_cache() -> tuple[str, Optional[str]]:
    cache_root = Path(torch.hub.get_dir())
    for name in ("snakers4_silero-vad_master", "snakers4_silero-vad_main"):
        candidate = cache_root / name
        if (candidate / "hubconf.py").exists():
            return str(candidate), "local"
    return "snakers4/silero-vad:master", None

class SileroVAD(BaseVAD):
    name = "silero"

    def __init__(
        self,
        *,
        device: Optional[str] = None,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        window_size_samples: int = 512,
        speech_pad_ms: int = 30,
        return_seconds: bool = True,
        expected_sr: int = 16000,
    ):
        super().__init__(expected_sr=expected_sr, require_mono=True)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = float(threshold)
        self.min_speech_duration_ms = int(min_speech_duration_ms)
        self.min_silence_duration_ms = int(min_silence_duration_ms)
        self.window_size_samples = int(window_size_samples)
        self.speech_pad_ms = int(speech_pad_ms)
        self.return_seconds = bool(return_seconds)

        repo_or_dir, source = _silero_repo_or_cache()
        load_kwargs = {
            "repo_or_dir": repo_or_dir,
            "model": "silero_vad",
            "force_reload": False,
            "trust_repo": True,
        }
        if source is not None:
            load_kwargs["source"] = source
        self.model, self.utils = torch.hub.load(**load_kwargs)
        self.model.to(self.device)
        self.model.eval()

        self.get_speech_timestamps = self.utils[0]

    def _infer_segments(self, audio: Audio) -> List[Segment]:
        x = audio.samples
        if x.dtype != np.float32:
            x = x.astype(np.float32)

        wav = torch.from_numpy(x).to(self.device)  

        ts = self.get_speech_timestamps(
            wav,
            self.model,
            sampling_rate=self.expected_sr,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            window_size_samples=self.window_size_samples,
            speech_pad_ms=self.speech_pad_ms,
            return_seconds=self.return_seconds,
        )
        segs: List[Segment] = []
        for t in ts:
            if self.return_seconds:
                start_s = float(t["start"])
                end_s = float(t["end"])
            else:
                start_s = float(t["start"]) / 16000.0
                end_s = float(t["end"]) / 16000.0

            segs.append(
                Segment(
                    start_s=start_s,
                    end_s=end_s,
                    meta={"threshold": self.threshold},
                )
            )
        return segs
