# tests/test_experimental_pipeline.py
from __future__ import annotations

from audiopipe.types import Audio
from audiopipe.vad.silero import SileroVAD
from audiopipe.stt.faster_whisper import FasterWhisperSTT
from audiopipe.pipeline import PipelineConfig
from audiopipe.pipeline.experimental import ExperimentalPipeline


class TxtAligner:
    """For plain .txt reference: subtitles is just a string."""
    def build_reference_text(self, subtitles, start_s=None, end_s=None) -> str:
        return str(subtitles)


def main():
    path_to_models = '/models/'
    # 1) load audio
    audio = Audio.from_wav_path("data/samples/example.wav").resample(16000)

    # 2) VAD
    vad = SileroVAD(device="cpu", threshold=0.35)

    # 3) STT
    stt = FasterWhisperSTT(
        model_size=path_to_models + "faster-whisper-large-v3",
        device="cuda",
        compute_type="float16",
        vad_filter=False,
        word_timestamps=True,
    )

    # 4) config
    cfg = PipelineConfig(
        target_sr=16000,
        use_vad=True,
        use_denoiser=False,
        vad_gap_s=0.3,
    )

    # 5) reference text from .txt
    ref_text = open("data/samples/example.txt", "r", encoding="utf-8").read().strip()

    # 6) run experimental pipeline
    pipe = ExperimentalPipeline(stt=stt, vad=vad, aligner=TxtAligner(), config=cfg)
    res = pipe.run(audio, subtitles=ref_text, language="en")

    print("\n=== HYP ===\n")
    print(res.transcript.text)

    print("\n=== REF ===\n")
    print(res.reference_text)

    if res.evaluation is not None:
        print("\n=== WER ===")
        print("wer:", res.evaluation.wer)
        print("S/D/I:", res.evaluation.substitutions, res.evaluation.deletions, res.evaluation.insertions)
        print("ref_words:", res.evaluation.ref_words, "hyp_words:", res.evaluation.hyp_words)
    else:
        print("\nWER: None (empty reference?)")


if __name__ == "__main__":
    main()
