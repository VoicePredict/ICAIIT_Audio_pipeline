from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from audiopipe.core_types import Audio, Segment, Transcript


@dataclass
class PipelineConfig:
    target_sr: int = 16000
    use_denoiser: bool = False
    use_vad: bool = True
    vad_gap_s: float = 0.2


@dataclass
class WerResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    hyp_words: int
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BasePipelineResult:
    audio_in: Audio
    audio_ready: Audio
    audio_speech: Optional[Audio]
    audio_denoised: Optional[Audio]
    vad_segments: List[Segment]
    transcript: Transcript
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentalPipelineResult(BasePipelineResult):
    reference_text: str = ""
    reference_norm: str = ""
    hypothesis_norm: str = ""
    evaluation: Optional[WerResult] = None
    noise_scaled: str = ""
    measured_active_snr_db: float = 0.0