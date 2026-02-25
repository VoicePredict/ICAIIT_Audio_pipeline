from pathlib import Path

from audiopipe.core_types import Audio
from audiopipe.vad.silero import SileroVAD
# если хочешь webrtc позже: from audiopipe.vad.webrtc import WebRtcVAD
from audiopipe.stt.faster_whisper import FasterWhisperSTT


def main():
    # 1) load + resample
    audio = Audio.from_wav_path("data/samples/example.wav").resample(16000)

    # 2) VAD
    vad = SileroVAD(device="cpu", threshold=0.35)
    segs = vad.get_speech_segments(audio)
    segs = vad.merge_close_segments(segs, gap_s=0.2)

    print(f"VAD segments: {len(segs)}")
    for i, s in enumerate(segs[:5]):
        print(f"  {i:02d}: {s.start_s:.2f}..{s.end_s:.2f} ({s.duration_s:.2f}s)")
    if len(segs) > 5:
        print("  ...")

    # 3) STT
    model_size="/home/fila/models/faster-whisper-large-v3"
    stt = FasterWhisperSTT(
        model_size=model_size,
        device="cuda",
        compute_type="float16",
        word_timestamps=True,
        vad_filter=False,
    )

    tr = stt.transcribe(audio, segments=segs, language="en")

    print("\n--- TRANSCRIPT ---\n")
    print(tr.text)
    print("\nwords:", 0 if tr.words is None else len(tr.words))

    # 4) dump
    out_dir = Path("data/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "transcript.txt").write_text(tr.text + "\n", encoding="utf-8")
    print(f"\nWrote: {out_dir / 'transcript.txt'}")


if __name__ == "__main__":
    main()
