from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Any, Optional

from jiwer import wer as jiwer_wer

from audiopipe.core_types import Audio
from audiopipe.pipeline.base import BasePipeline
from audiopipe.pipeline.results import (
    PipelineConfig,
    BasePipelineResult,
    ExperimentalPipelineResult,
    WerResult,
)


class SubtitleAligner:
    def build_reference_text(
        self,
        subtitles: Any,
        start_s: Optional[float] = None,
        end_s: Optional[float] = None,
    ) -> str:
        raise NotImplementedError


@dataclass
class TextNormConfig:
    lowercase: bool = True
    remove_punct: bool = True
    collapse_spaces: bool = True


def normalize_text(s: str, cfg: TextNormConfig) -> str:
    if not s:
        return ""
    if cfg.lowercase:
        s = s.lower()
    if cfg.remove_punct:
        s = s.translate(str.maketrans("", "", string.punctuation))
    if cfg.collapse_spaces:
        s = re.sub(r"\s+", " ", s).strip()
    return s


def try_process_words(ref_norm: str, hyp_norm: str) -> Optional[dict]:
    """
    Optional detailed stats. Works on newer jiwer.
    If not available in your version -> return None (no crash).
    """
    try:
        from jiwer import process_words
        out = process_words(ref_norm, hyp_norm)
        return {
            "substitutions": int(getattr(out, "substitutions", 0)),
            "deletions": int(getattr(out, "deletions", 0)),
            "insertions": int(getattr(out, "insertions", 0)),
            "hits": int(getattr(out, "hits", 0)),
        }
    except Exception:
        return None


class ExperimentalPipeline(BasePipeline):
    """
    BasePipeline (prepare->denoise?->vad?->stt) + reference + normalize + jiwer WER.
    """

    def __init__(
        self,
        *,
        stt,
        vad=None,
        denoiser=None,
        aligner: SubtitleAligner,
        config: PipelineConfig = PipelineConfig(),
        text_norm: TextNormConfig = TextNormConfig(),
    ):
        super().__init__(stt=stt, vad=vad, denoiser=denoiser, config=config)
        self.aligner = aligner
        self.text_norm = text_norm

    def run(
        self,
        audio: Audio,
        *,
        subtitles: Any,
        language: Optional[str] = None,
        task: str = "transcribe",
        **stt_kwargs,
    ) -> ExperimentalPipelineResult:
        base: BasePipelineResult = super().run(audio, language=language, task=task, **stt_kwargs)

        ref_text = self.aligner.build_reference_text(
            subtitles,
            start_s=0.0,
            end_s=base.audio_ready.duration_s,
        )
        hyp_text = base.transcript.text or ""

        ref_norm = normalize_text(ref_text, self.text_norm)
        hyp_norm = normalize_text(hyp_text, self.text_norm)

        # define behavior for empty reference
        if not ref_norm and not hyp_norm:
            evaluation = WerResult(
                wer=0.0, substitutions=0, deletions=0, insertions=0, hits=0,
                ref_words=0, hyp_words=0,
                meta={"backend": "jiwer", "note": "both empty"},
            )
        elif not ref_norm and hyp_norm:
            evaluation = WerResult(
                wer=1.0, substitutions=0, deletions=0, insertions=len(hyp_norm.split()), hits=0,
                ref_words=0, hyp_words=len(hyp_norm.split()),
                meta={"backend": "jiwer", "note": "empty reference -> set 1.0"},
            )
        else:
            w = float(jiwer_wer(ref_norm, hyp_norm))
            stats = try_process_words(ref_norm, hyp_norm) or {"substitutions": 0, "deletions": 0, "insertions": 0, "hits": 0}
            evaluation = WerResult(
                wer=w,
                substitutions=int(stats["substitutions"]),
                deletions=int(stats["deletions"]),
                insertions=int(stats["insertions"]),
                hits=int(stats["hits"]),
                ref_words=len(ref_norm.split()) if ref_norm else 0,
                hyp_words=len(hyp_norm.split()) if hyp_norm else 0,
                meta={"backend": "jiwer"},
            )

        return ExperimentalPipelineResult(
            **base.__dict__,
            reference_text=ref_text,
            reference_norm=ref_norm,
            hypothesis_norm=hyp_norm,
            evaluation=evaluation,
        )

    def _finalize(
        self,
        base_result: BasePipelineResult,
        audio_used: Audio,
        *,
        language: Optional[str],
        task: str,
    ) -> BasePipelineResult:
        # BasePipeline is ABC; WER needs subtitles, so finalize is done in run()
        return base_result