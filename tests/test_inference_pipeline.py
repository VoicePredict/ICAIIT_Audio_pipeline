from audiopipe.types import Audio
from audiopipe.vad.silero import SileroVAD
from audiopipe.stt.faster_whisper import FasterWhisperSTT
from audiopipe.pipeline import InferencePipeline, PipelineConfig


def main():
    audio = Audio.from_wav_path("data/samples/example.wav").resample(16000)

    vad = SileroVAD(device="cpu", threshold=0.35)

    stt = FasterWhisperSTT(
        model_size="/home/fila/models/faster-whisper-large-v3",
        device="cuda",
        compute_type="float16",
        vad_filter=False,
        word_timestamps=True,
    )
    cfg = PipelineConfig(
        target_sr=16000,
        use_vad=True,
        use_denoiser=False,
        vad_gap_s=0.3,
    )

    pipe = InferencePipeline(stt=stt, vad=vad, config=cfg)
    res = pipe.run(audio, language="en")

    print(res.transcript.text)


if __name__ == "__main__":
    main()