from pathlib import Path

from audiopipe.types import Audio
from audiopipe.vad.silero import SileroVAD


def main():
    in_path = Path("data/samples/example.wav")
    out_dir = Path("data/out")
    out_dir.mkdir(parents=True, exist_ok=True)

    audio = Audio.from_wav_path(str(in_path)).resample(16000)

    vad = SileroVAD(threshold=0.35)
    segs = vad.get_speech_segments(audio)
    segs = vad.merge_close_segments(segs, gap_s=0.2)

    vad_only = vad.concat_segments(audio, segs, silence_ms=120)
    masked = vad.mask_non_speech(audio, segs)

    vad_only.save_wav(str(out_dir / "vad_only.wav"))
    masked.save_wav(str(out_dir / "masked.wav"))

    print("Wrote:")
    print(" -", out_dir / "vad_only.wav")
    print(" -", out_dir / "masked.wav")
    print("Segments:", len(segs))


if __name__ == "__main__":
    main()
