from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Any

from audiopipe.core_types import Audio
from audiopipe.pipeline import PipelineConfig
from audiopipe.pipeline.inference import InferencePipeline
from audiopipe.pipeline.experimental import ExperimentalPipeline
import json


def write_report_json(report_path: str, args: Any, res: Any) -> None:
    """
    Write a single JSON report with:
      - argv (argparse params)
      - debug (pipeline debug dict)
      - transcript
      - optional experimental fields (reference, WER, measured SNR)
      - optional pipeline_time_ms from debug
    """
    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "argv": vars(args),
        "debug": getattr(res, "debug", {}) or {},
        "transcript": (getattr(getattr(res, "transcript", None), "text", None) or ""),
    }

    # experimental extras (if present)
    reference_text = getattr(res, "reference_text", None)
    if reference_text is not None:
        report["reference"] = reference_text or ""

    ev = getattr(res, "evaluation", None)
    if ev is not None:
        report["wer"] = float(getattr(ev, "wer", 0.0))
        report["wer_details"] = {
            "substitutions": int(getattr(ev, "substitutions", 0)),
            "deletions": int(getattr(ev, "deletions", 0)),
            "insertions": int(getattr(ev, "insertions", 0)),
            "hits": int(getattr(ev, "hits", 0)),
            "ref_words": int(getattr(ev, "ref_words", 0)),
            "hyp_words": int(getattr(ev, "hyp_words", 0)),
            "meta": getattr(ev, "meta", None),
        }

    measured_snr = getattr(res, "measured_active_snr_db", None)
    if measured_snr is not None:
        report["measured_active_snr_db"] = float(measured_snr)

    # timing
    dbg = report["debug"]
    if isinstance(dbg, dict) and "t_total_ms" in dbg:
        report["pipeline_time_ms"] = float(dbg["t_total_ms"])

    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

def base_stem(path: str) -> str:
    return Path(path).stem

def safe_tag(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s)

def step_name(stem: str, *tags: Optional[str]) -> str:
    parts = [stem] + [safe_tag(t) for t in tags if t]
    return "_".join(parts)

def norm_none(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    t = str(s).strip().lower()
    return None if t in ("none", "null", "off", "false", "0", "") else s


def str2bool(s: str) -> bool:
    t = str(s).strip().lower()
    return t not in ("false", "0", "no", "off", "none", "")


def make_vad(
    name: Optional[str],
    *,
    device: str = "cpu",
    threshold: float = 0.35,
    webrtc_aggressiveness: int = 2,
    webrtc_speech_ratio: float = 0.8,
    webrtc_hangover_ms: int = 200,
    webrtc_pad_ms: int = 200,
    silero_min_speech_ms: int = 250,
    silero_min_silence_ms: int = 100,
):
    name = norm_none(name)
    if name is None:
        return None
    name = name.lower()
    if name == "silero":
        from audiopipe.vad.silero import SileroVAD

        return SileroVAD(
            device=device,
            threshold=threshold,
            min_speech_duration_ms=silero_min_speech_ms,
            min_silence_duration_ms=silero_min_silence_ms
        )
    if name == "webrtc":
        from audiopipe.vad.webrtc import WebRtcVAD

        return WebRtcVAD(aggressiveness=webrtc_aggressiveness, speech_ratio=webrtc_speech_ratio, hangover_ms=webrtc_hangover_ms, pad_ms=webrtc_pad_ms)
    raise ValueError(f"Unknown VAD: {name}")


def make_denoiser(name: Optional[str]):
    name = norm_none(name)
    if name is None:
        return None
    name = name.lower()
    if name in ("deepfilternet", "dfn"):
        from audiopipe.denoise.deepfilternet import DeepFilterNetDenoiser
        return DeepFilterNetDenoiser()
    raise ValueError(f"Unknown denoiser: {name}")


def make_stt(name: str, *, model: Optional[str], device: str, compute_type: str, vad_filter: bool, word_ts: bool):
    name = name.lower()
    if name in ("faster-whisper", "faster_whisper", "fw"):
        from audiopipe.stt.faster_whisper import FasterWhisperSTT
        return FasterWhisperSTT(
            model_size=model or "large-v3",
            device=device,
            compute_type=compute_type,
            vad_filter=vad_filter,
            word_timestamps=word_ts,
        )
    if name in ("wav2vec2", "w2v2"):
        from audiopipe.stt.wav2vec2 import Wav2Vec2STT
        return Wav2Vec2STT(
            model_id_or_path=model or "facebook/wav2vec2-base-960h",
            device=device,
            torch_dtype="float16" if (device == "cuda" and compute_type in ("float16", "fp16")) else "float32",
        )
    raise ValueError(f"Unknown STT: {name}")


class TxtAligner:
    def build_reference_text(self, subtitles, start_s=None, end_s=None) -> str:
        return str(subtitles)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="audiopipe", description="Run audio pipeline (inference / experimental WER)")
    p.add_argument("--audio", required=True, help="Path to input WAV")
    p.add_argument("--out", default="data/out", help="Output dir")
    p.add_argument("--ref", default=None, help="Path to reference .txt (used only with --experimental)")
    p.add_argument("--language", default=None, help="e.g. en/de (default: auto)")
    p.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    # STT (required)
    p.add_argument("--stt", required=True, help="faster-whisper | wav2vec2")
    p.add_argument("--stt-model", default=None, help="Model id or local path")
    p.add_argument("--stt-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--stt-compute-type", default="float32")
    p.add_argument("--stt-vad-filter", action="store_true")
    p.add_argument("--stt-word-ts", type=str, default="true", help="true/false (default true)")
    # VAD
    p.add_argument("--vad", default="none", help="none | silero | webrtc")
    p.add_argument("--vad-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--vad-threshold", type=float, default=0.35)
    p.add_argument("--vad-gap-s", type=float, default=0.3)
    # WebRTC VAD specific
    p.add_argument("--webrtc-aggressiveness", type=int, default=2, help="WebRTC VAD aggressiveness (0-3)")
    p.add_argument("--webrtc-speech-ratio", type=float, default=0.8, help="WebRTC VAD speech ratio (0-1)")
    p.add_argument("--webrtc-hangover-ms", type=int, default=200, help="WebRTC VAD hangover in ms")
    p.add_argument("--webrtc-pad-ms", type=int, default=200, help="WebRTC VAD padding in ms")
    # Silero VAD specific
    p.add_argument("--silero-min-speech-ms", type=int, default=250, help="Silero VAD min speech duration in ms")
    p.add_argument("--silero-min-silence-ms", type=int, default=100, help="Silero VAD min silence duration in ms")
    # Denoise
    p.add_argument("--denoise", default="none", help="none | deepfilternet")
    # Eperimental 
    p.add_argument("--experimental", action="store_true", help="Compute WER using --ref")
    # Noise mixing 
    p.add_argument("--noise-wav", default="none", help="Path to noise WAV (used only with --experimental)")
    p.add_argument("--snr-db", type=float, default=None, help="Target SNR in dB (used only with --experimental + --noise-wav)")
    p.add_argument("--use-oracle-vad", type=str, default="true", help="true/false. If true, use oracle mask from CLEAN speech to set SNR (recommended).")
    # Resample
    p.add_argument("--target-sr", type=int, default=16000)
    p.add_argument("--log-level", default="INFO", help="DEBUG|INFO|WARNING|ERROR")
    p.add_argument("--log-file", default=None, help="Optional path to log file")

    p.add_argument("--save-all-steps", default=None, help="If set, save audio artifacts for each step into this directory")
    p.add_argument("--save-report", default=None, help="If set, write report JSON to this path (e.g. data/out/run1/report.json)")

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from audiopipe.utils.logging import setup_logging
    setup_logging(args.log_level, log_file=args.log_file)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # load + resample speech
    speech = Audio.from_wav_path(args.audio).resample(args.target_sr)
    # build components
    vad = make_vad(
        args.vad,
        device=args.vad_device,
        threshold=args.vad_threshold,
        webrtc_aggressiveness=args.webrtc_aggressiveness,
        webrtc_speech_ratio=args.webrtc_speech_ratio,
        webrtc_hangover_ms=args.webrtc_hangover_ms,
        webrtc_pad_ms=args.webrtc_pad_ms,
        silero_min_speech_ms=args.silero_min_speech_ms,
        silero_min_silence_ms=args.silero_min_silence_ms,
    )
    denoiser = make_denoiser(args.denoise)

    stt_word_ts = str2bool(args.stt_word_ts)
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
        
        save_dir = args.save_all_steps
        stem = base_stem(args.audio)
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

        if norm_none(args.ref) is None:
            raise SystemExit("--experimental requires --ref path to reference .txt")
        ref_text = Path(args.ref).read_text(encoding="utf-8").strip()

        noise_wav = norm_none(args.noise_wav)
        apply_noise = noise_wav is not None
        noise_audio: Optional[Audio] = None

        if apply_noise:
            if args.snr_db is None:
                raise SystemExit("--snr-db is required when --noise-wav is set")
            # load + resample noise
            noise_audio = Audio.from_wav_path(noise_wav).resample(args.target_sr)

        pipe = ExperimentalPipeline(stt=stt, vad=vad, denoiser=denoiser, aligner=TxtAligner(), config=cfg)
        res = pipe.run(
            speech,
            subtitles=ref_text,
            language=args.language,
            task=args.task,
            apply_noise=apply_noise,
            noise=noise_audio,
            snr_db=float(args.snr_db) if args.snr_db is not None else 0.0,
            use_oracle_vad=str2bool(args.use_oracle_vad),
        )

        if save_dir is not None:
            speech.save_wav(str(save_dir / f"{step_name(stem, 'in')}.wav"))
            res.audio_ready.save_wav(str(save_dir / f"{step_name(stem, 'ready', f'{res.audio_ready.sr}hz')}.wav"))
            if res.audio_denoised is not None:
                dn_tag = getattr(denoiser, "name", "denoised") if denoiser is not None else "denoised"
                res.audio_denoised.save_wav(str(save_dir / f"{step_name(stem, dn_tag)}.wav"))
            if getattr(res, "noise_scaled", None) is not None:
                res.noise_scaled.save_wav(str(save_dir / f"{step_name(stem, 'noise_scaled')}.wav"))
                res.audio_in.save_wav(str(save_dir / f"{step_name(stem, 'mix_in')}.wav"))
            if getattr(res, "audio_speech", None) is not None:
                res.audio_speech.save_wav(str(save_dir / f"{step_name(stem, 'speech')}.wav"))

        if args.save_report is not None:
            rp = Path(args.save_report)
            rp.parent.mkdir(parents=True, exist_ok=True)
            report = {"argv": vars(args), "debug": getattr(res, "debug", {}), "transcript": (res.transcript.text or "")}
            write_report_json(args.save_report, args, res)
        print(res.transcript.text or "")
        if res.evaluation is not None:
            print(f"\nWER: {res.evaluation.wer}")
        if apply_noise and getattr(res, "measured_active_snr_db", None) is not None:
            print(f"Measured active SNR(dB): {res.measured_active_snr_db}")

    else:
        pipe = InferencePipeline(stt=stt, vad=vad, denoiser=denoiser, config=cfg)
        res = pipe.run(speech, language=args.language, task=args.task)
        (out_dir / "transcript.txt").write_text((res.transcript.text or "") + "\n", encoding="utf-8")
        print(res.transcript.text or "")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
