from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from audiopipe.core_types import Audio, Segment, Transcript
from audiopipe.vad.base import BaseVAD
from audiopipe.stt.base import BaseSTT
from audiopipe.pipeline.results import PipelineConfig, BasePipelineResult

import numpy as np
import logging, time
log = logging.getLogger(__name__)

class BaseDenoiser:
    name: str = "base-denoiser"
    def process(self, audio: Audio) -> Audio:
        raise NotImplementedError


class BasePipeline(ABC):
    """
    Common pipeline skeleton:
      ensure_format -> (optional) denoise -> (optional) vad -> stt
    Subclasses decide what "result" looks like (e.g., with WER).
    """

    def __init__(
        self,
        *,
        stt: BaseSTT,
        vad: Optional[BaseVAD] = None,
        denoiser: Optional[BaseDenoiser] = None,
        config: PipelineConfig = PipelineConfig(),
    ):
        self.stt = stt
        self.vad = vad
        self.denoiser = denoiser
        self.cfg = config

    # Public entrypoint
    def run(
        self,
        audio: Audio,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        segments: Optional[List[Segment]] = None,  # allow manual override
        **stt_kwargs,
    ) -> BasePipelineResult:
        audio_in = audio
        
        t0 = time.perf_counter()
        log.info(f"Pipeline start {self.__class__.__name__}: sr={audio_in.sr} dur={audio_in.duration_s:.2f}s cfg={{target_sr={self.cfg.target_sr} use_vad={self.cfg.use_vad} use_denoiser={self.cfg.use_denoiser} vad_gap_s={self.cfg.vad_gap_s}}}")

        
        debug: Dict[str, Any] = {
            "audio_in_sr": audio_in.sr,
            "audio_in_s": audio_in.duration_s,
        }

        audio_ready = self._ensure_format(audio_in)
        if audio_ready.sr != audio_in.sr:
            log.info("Resample: %d -> %d", audio_in.sr, audio_ready.sr)
        else:
            log.debug("Resample: skipped (sr=%d)", audio_ready.sr)

        debug.update({"audio_ready_sr": audio_ready.sr, "audio_ready_s": audio_ready.duration_s})

        audio_dn = self._maybe_denoise(audio_ready, debug)

        if self.cfg.use_denoiser and self.denoiser is not None:
            log.info("Denoise: %s (dur=%.2fs)", getattr(self.denoiser, "name", None), audio_dn.duration_s)
        else:
            log.debug("Denoise: skipped")

        segs = self._get_segments(audio_dn, debug, segments_override=segments)

        log.info(f"VAD: {debug.get('vad')} segments={len(segs)}")
        log.debug(f"VAD segments (first 5): {[(s.start_s, s.end_s) for s in segs[:5]]}")

        transcript = self.stt.transcribe(
            audio_dn,
            segments=segs,
            language=language,
            task=task,
            **stt_kwargs,
        )
        debug["stt"] = getattr(self.stt, "name", None)
        log.info(f"STT: {debug['stt']} chars={len(transcript.text or '')}")

        # Construct audio_speech from the VAD segments
        parts = []
        for s in segs:
            start = max(0, min(int(s.start_s * audio_dn.sr), len(audio_dn.samples)))
            end = max(0, min(int(s.end_s * audio_dn.sr), len(audio_dn.samples)))
            if end > start:
                parts.append(audio_dn.samples[start:end])

        samples = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        audio_speech = Audio(samples=samples, sr=audio_dn.sr)

        base_result = BasePipelineResult(
            audio_in=audio_in,
            audio_ready=audio_ready,
            audio_speech=audio_speech,
            audio_denoised=(audio_dn if (self.cfg.use_denoiser and self.denoiser is not None) else None),
            vad_segments=segs,
            transcript=transcript,
            debug=debug,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        log.info(f"Pipeline end {self.__class__.__name__}: {dt_ms:.1f} ms")
        debug["t_total_ms"] = float(dt_ms)
        return self._finalize(base_result, audio_dn, language=language, task=task)


    def _ensure_format(self, audio: Audio) -> Audio:
        # Audio already mono float32 by contract; just resample here
        if audio.sr != self.cfg.target_sr:
            return audio.resample(self.cfg.target_sr)
        return audio

    def _maybe_denoise(self, audio: Audio, debug: Dict[str, Any]) -> Audio:
        if self.cfg.use_denoiser and self.denoiser is not None:
            debug["denoiser"] = getattr(self.denoiser, "name", None)
            out = self.denoiser.process(audio)
            debug["audio_dn_s"] = out.duration_s
            return out
        debug["denoiser"] = None
        debug["audio_dn_s"] = audio.duration_s
        return audio

    def _get_segments(
        self,
        audio: Audio,
        debug: Dict[str, Any],
        *,
        segments_override: Optional[List[Segment]],
    ) -> List[Segment]:
        # allow manual override
        if segments_override is not None:
            debug["vad"] = "override"
            debug["vad_segments_n"] = len(segments_override)
            return segments_override

        if self.cfg.use_vad and self.vad is not None:
            segs = self.vad.get_speech_segments(audio)
            segs = self.vad.merge_close_segments(segs, gap_s=self.cfg.vad_gap_s)
            debug["vad"] = getattr(self.vad, "name", None)
            debug["vad_segments_n"] = len(segs)
            return segs

        segs = [Segment(0.0, audio.duration_s)]
        debug["vad"] = None
        debug["vad_segments_n"] = 1
        return segs

    @abstractmethod
    def _finalize(
        self,
        base_result: BasePipelineResult,
        audio_used: Audio,
        *,
        language: Optional[str],
        task: str,
    ) -> BasePipelineResult:
        """
        Subclasses can extend result (e.g. compute WER).
        Must return a (possibly derived) result object.
        """
        raise NotImplementedError