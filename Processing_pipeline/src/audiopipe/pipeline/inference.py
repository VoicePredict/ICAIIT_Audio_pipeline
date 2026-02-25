from __future__ import annotations

from typing import Optional

from audiopipe.core_types import Audio
from audiopipe.pipeline.base import BasePipeline
from audiopipe.pipeline.results import BasePipelineResult


class InferencePipeline(BasePipeline):

    def _finalize(
        self,
        base_result: BasePipelineResult,
        audio_used: Audio,
        *,
        language: Optional[str],
        task: str,
    ) -> BasePipelineResult:
        return base_result