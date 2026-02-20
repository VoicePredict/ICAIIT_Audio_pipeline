from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from jiwer import wer as jiwer_wer

from audiopipe.core_types import Audio
from audiopipe.pipeline.inference import InferencePipeline
from audiopipe.pipeline.results import (
    PipelineConfig,
    BasePipelineResult,
    ExperimentalPipelineResult,
    WerResult,
)

from audiopipe.augment.noise import mix_speech_and_noise_at_snr  # noqa: F401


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
    Детальные S/D/I/hits. Работает на новых версиях jiwer.
    Если в твоей версии нет — вернём None без крэша.
    """
    try:
        from jiwer import process_words  # type: ignore

        out = process_words(ref_norm, hyp_norm)
        return {
            "substitutions": int(getattr(out, "substitutions", 0)),
            "deletions": int(getattr(out, "deletions", 0)),
            "insertions": int(getattr(out, "insertions", 0)),
            "hits": int(getattr(out, "hits", 0)),
        }
    except Exception:
        return None


class ExperimentalPipeline(InferencePipeline):
    """
    InferencePipeline + (optional) add noise at SNR + (optional) reference + WER (jiwer).
    """

    def __init__(
        self,
        *,
        stt,
        vad=None,
        denoiser=None,
        aligner: Optional[SubtitleAligner] = None,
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
        # --- experimental knobs ---
        apply_noise: bool = False,
        noise: Optional[Audio] = None,
        snr_db: float = 0.0,
        use_oracle_vad: bool = True,
        subtitles: Any = None,
        language: Optional[str] = None,
        task: str = "transcribe",
        **stt_kwargs,
    ) -> ExperimentalPipelineResult:
        # 1) optional: apply noise BEFORE inference
        audio_used = audio
        noise_scaled = None
        measured_snr = None

        if apply_noise:
            if noise is None:
                raise ValueError("apply_noise=True requires `noise=Audio(...)`")
            if self.vad is None:
                raise ValueError("apply_noise=True requires VAD in pipeline (self.vad is None)")

            mix, noise_scaled, measured_snr = mix_speech_and_noise_at_snr(
                speech=audio_used,
                noise=noise,
                snr_db=snr_db,
                vad=self.vad,
                use_oracle_vad=use_oracle_vad,
            )
            audio_used = mix

        # 2) normal inference (denoise + vad + stt happens inside BasePipeline.run depending on config)
        base: BasePipelineResult = super().run(audio_used, language=language, task=task, **stt_kwargs)

        # 3) optional: WER AFTER inference
        evaluation: Optional[WerResult] = None
        ref_text = ""
        ref_norm = ""
        hyp_norm = ""

        if subtitles is not None:
            if self.aligner is None:
                raise ValueError("subtitles provided but aligner is None")

            ref_text = self.aligner.build_reference_text(
                subtitles,
                start_s=0.0,
                end_s=base.audio_ready.duration_s,
            )
            hyp_text = base.transcript.text or ""

            ref_norm = normalize_text(ref_text, self.text_norm)
            hyp_norm = normalize_text(hyp_text, self.text_norm)

            if not ref_norm and not hyp_norm:
                evaluation = WerResult(
                    wer=0.0,
                    substitutions=0,
                    deletions=0,
                    insertions=0,
                    hits=0,
                    ref_words=0,
                    hyp_words=0,
                    meta={"backend": "jiwer", "note": "both empty"},
                )
            elif not ref_norm and hyp_norm:
                evaluation = WerResult(
                    wer=1.0,
                    substitutions=0,
                    deletions=0,
                    insertions=len(hyp_norm.split()),
                    hits=0,
                    ref_words=0,
                    hyp_words=len(hyp_norm.split()),
                    meta={"backend": "jiwer", "note": "empty reference -> set 1.0"},
                )
            else:
                w = float(jiwer_wer(ref_norm, hyp_norm))
                stats = try_process_words(ref_norm, hyp_norm) or {
                    "substitutions": 0,
                    "deletions": 0,
                    "insertions": 0,
                    "hits": 0,
                }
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
            noise_scaled=noise_scaled,
            measured_active_snr_db=measured_snr,
        )