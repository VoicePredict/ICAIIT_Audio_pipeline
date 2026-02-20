
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from audiopipe.core_types import Audio
from audiopipe.pipeline import PipelineConfig
from audiopipe.pipeline.inference import InferencePipeline
from audiopipe.pipeline.experimental import ExperimentalPipeline



def norm_none(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    t = str(s).strip().lower()
    return None if t in ("none", "null", "off", "false", "0", "") else s



def make_vad(name: Optional[str], *, device: str = "cpu", threshold: float = 0.35):
    name = norm_none(name)
    if name is None:
        return None
    name = name.lower()
    if name == "silero":
        from audiopipe.vad.silero import SileroVAD
        return SileroVAD(device=device, threshold=threshold)
    if name == "webrtc":
        from audiopipe.vad.webrtc import WebRtcVAD  # if implemented
        return WebRtcVAD()
    raise ValueError(f"Unknown VAD: {name}")


def make_denoiser(name: Optional[str]):
    name = norm_none(name)
    if name is None:
        return None
    name = name.lower()
    if name in ("deepfilternet", "dfn"):
        from audiopipe.denoise.deepfilternet import DeepFilterNetDenoiser  # if implemented
        return DeepFilterNetDenoiser()
    raise ValueError(f"Unknown denoiser: {name}")


def make_stt(name: str, *, model: Optional[str], device: str, compute_type: str, vad_filter: bool, word_ts: bool):
    name = name.lower()
    if name in ("faster-whisper", "faster_whisper", "fw"):
        from audiopipe.stt.faster_whisper import FasterWhisperSTT
        return FasterWhisperSTT(
            model_size=model or "large-v3",  # may be HF id OR local path
            device=device,
            compute_type=compute_type,
            vad_filter=vad_filter,
            word_timestamps=word_ts,
        )
    if name == "vosk":
        from audiopipe.stt.vosk import VoskSTT  # if implemented
        return VoskSTT(model_path=model)
    raise ValueError(f"Unknown STT: {name}")


class TxtAligner:
    def build_reference_text(self, subtitles, start_s=None, end_s=None) -> str:
        return str(subtitles)


def apply_noise(audio: Audio, noise_profile: Optional[str], snr_db: Optional[float]) -> Audio:
    noise_profile = norm_none(noise_profile)
    if noise_profile is None:
        return audio
    if snr_db is None:
        raise ValueError("--snr-db is required when --noise is not none")
    # TODO: implement real mixing
    return audio


# --------- CLI ---------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="audiopipe", description="Run audio pipeline (inference / experimental WER)")

    p.add_argument("--audio", required=True, help="Path to input WAV")
    p.add_argument("--out", default="data/out", help="Output dir")

    p.add_argument("--experimental", action="store_true", help="Compute WER using --ref")
    p.add_argument("--ref", default=None, help="Path to reference .txt (used only with --experimental)")

    p.add_argument("--language", default=None, help="e.g. en/de (default: auto)")
    p.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])

    # STT (required)
    p.add_argument("--stt", required=True, help="faster-whisper | vosk | ...")
    p.add_argument("--stt-model", default=None, help="Model id or local path")
    p.add_argument("--stt-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--stt-compute-type", default="float32")
    p.add_argument("--stt-vad-filter", action="store_true")
    p.add_argument("--stt-word-ts", type=str, default="true", help="true/false (default true)")

    # VAD (single switch via value)
    p.add_argument("--vad", default="none", help="none | silero | webrtc")
    p.add_argument("--vad-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--vad-threshold", type=float, default=0.35)
    p.add_argument("--vad-gap-s", type=float, default=0.3)

    # Denoise
    p.add_argument("--denoise", default="none", help="none | deepfilternet")

    # Noise
    p.add_argument("--noise", default="none", help="none | pink | street | ...")
    p.add_argument("--snr-db", type=float, default=None)

    # Resample
    p.add_argument("--target-sr", type=int, default=16000)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load + resample
    audio = Audio.from_wav_path(args.audio).resample(args.target_sr)

    # optional noise
    audio = apply_noise(audio, args.noise, args.snr_db)

    # build components
    vad = make_vad(args.vad, device=args.vad_device, threshold=args.vad_threshold)
    denoiser = make_denoiser(args.denoise)

    stt_word_ts = norm_none(args.stt_word_ts) not in (None, "false", "0")
    stt = make_stt(
        args.stt,
        model=args.stt_model,
        device=args.stt_device,
        compute_type=args.stt_compute_type,
        vad_filter=bool(args.stt_vad_filter),
        word_ts=stt_word_ts,
    )

    cfg = PipelineConfig(
        target_sr=args.target_sr,
        use_vad=(vad is not None),
        use_denoiser=(denoiser is not None),
        vad_gap_s=args.vad_gap_s,
    )

    if args.experimental:
        if norm_none(args.ref) is None:
            raise SystemExit("--experimental requires --ref path to reference .txt")
        ref_text = Path(args.ref).read_text(encoding="utf-8").strip()

        pipe = ExperimentalPipeline(stt=stt, vad=vad, denoiser=denoiser, aligner=TxtAligner(), config=cfg)
        res = pipe.run(audio, subtitles=ref_text, language=args.language, task=args.task)

        (out_dir / "transcript.txt").write_text(res.transcript.text + "\n", encoding="utf-8")
        (out_dir / "reference.txt").write_text(res.reference_text + "\n", encoding="utf-8")
        if res.evaluation is not None:
            (out_dir / "wer.txt").write_text(f"wer={res.evaluation.wer}\n", encoding="utf-8")

        print(res.transcript.text)
        if res.evaluation is not None:
            print(f"\nWER: {res.evaluation.wer}")
    else:
        pipe = InferencePipeline(stt=stt, vad=vad, denoiser=denoiser, config=cfg)
        res = pipe.run(audio, language=args.language, task=args.task)

        (out_dir / "transcript.txt").write_text(res.transcript.text + "\n", encoding="utf-8")
        print(res.transcript.text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())