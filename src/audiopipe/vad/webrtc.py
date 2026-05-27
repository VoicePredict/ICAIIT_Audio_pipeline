from __future__ import annotations

from typing import List, Optional
import numpy as np

from audiopipe.core_types import Audio, Segment
from audiopipe.vad.base import BaseVAD
import webrtcvad

class WebRtcVAD(BaseVAD):
    name = "webrtcvad"

    def __init__(
        self,
        *,
        aggressiveness: int = 2,     # 0..3
        frame_ms: int = 30,          # 10/20/30
        expected_sr: int = 16000,
        require_mono: bool = True,
        speech_ratio: float = 0.6,
        hangover_ms: int = 200,
        pad_ms: int = 200,
    ):
        super().__init__(expected_sr=expected_sr, require_mono=require_mono)

        if aggressiveness not in (0, 1, 2, 3):
            raise ValueError("aggressiveness must be 0..3")
        if frame_ms not in (10, 20, 30):
            raise ValueError("frame_ms must be 10/20/30")

        self.aggressiveness = int(aggressiveness)
        self.vad = webrtcvad.Vad(self.aggressiveness)

        self.frame_ms = int(frame_ms)
        self.speech_ratio = float(speech_ratio)
        self.hangover_ms = int(hangover_ms)
        self.pad_ms = int(pad_ms)

    def _infer_segments(self, audio: Audio) -> List[Segment]:
        pcm16 = self._float32_to_pcm16(audio.samples)
        sr = audio.sr

        frame_len = int(sr * self.frame_ms / 1000)  # samples per frame
        frame_bytes = frame_len * 2
        n_frames = len(pcm16) // frame_bytes
        if n_frames == 0:
            return []

        is_speech = []
        for i in range(n_frames):
            frame = pcm16[i * frame_bytes : (i + 1) * frame_bytes]
            is_speech.append(self.vad.is_speech(frame, sr))

        win = max(1, int(100 / self.frame_ms))  # ~100ms window
        speech_flags = [False] * n_frames
        for i in range(n_frames):
            a = max(0, i - win + 1)
            window = is_speech[a : i + 1]
            if sum(window) / len(window) >= self.speech_ratio:
                speech_flags[i] = True

        hang_frames = int(self.hangover_ms / self.frame_ms)

        segs: List[Segment] = []
        in_speech = False
        start_i = 0
        last_true = -10**9

        for i, flag in enumerate(speech_flags):
            if flag:
                last_true = i
                if not in_speech:
                    in_speech = True
                    start_i = i
            else:
                if in_speech:
                    if i - last_true <= hang_frames:
                        continue
                    end_i = last_true + 1
                    start_s = max(0.0, (start_i * self.frame_ms - self.pad_ms) / 1000.0)
                    end_s = min(audio.duration_s, (end_i * self.frame_ms + self.pad_ms) / 1000.0)
                    segs.append(Segment(
                        start_s=start_s,
                        end_s=end_s,
                        meta={"aggr": self.aggressiveness, "frame_ms": self.frame_ms},
                    ))
                    in_speech = False

        if in_speech:
            end_i = last_true + 1
            start_s = max(0.0, (start_i * self.frame_ms - self.pad_ms) / 1000.0)
            end_s = min(audio.duration_s, (end_i * self.frame_ms + self.pad_ms) / 1000.0)
            segs.append(Segment(
                start_s=start_s,
                end_s=end_s,
                meta={"aggr": self.aggressiveness, "frame_ms": self.frame_ms},
            ))

        return segs

    @staticmethod
    def _float32_to_pcm16(x: np.ndarray) -> bytes:
        x = np.clip(x, -1.0, 1.0)
        pcm = (x * 32767.0).astype(np.int16)
        return pcm.tobytes()
