#!/usr/bin/env python3
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Optional

import luigi


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
# The project is meant to run with a single command:
#
#     python scripts/luigi_grid_run.py
#
# If your local folder names differ, edit only this block.

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASETS_ROOT = PROJECT_ROOT / "data" / "datasets"
NOISES_ROOT = PROJECT_ROOT / "data" / "noises"
MODELS_ROOT = PROJECT_ROOT / "models"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

TARGET_SR = 16000
REF_EXT = ".txt"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    audio_dir: Path
    language: Optional[str]
    wav2vec2_model: Path


DATASETS: list[DatasetSpec] = [
    DatasetSpec("ami", DATASETS_ROOT / "ami", "en", MODELS_ROOT / "wav2vec2-base-960h"),
    DatasetSpec("gta", DATASETS_ROOT / "gta", "en", MODELS_ROOT / "wav2vec2-base-960h"),
    DatasetSpec("gcsc", DATASETS_ROOT / "gcsc", "de", MODELS_ROOT / "wav2vec2-large-xlsr-53-german"),
]

# Grid used for the experiment. Narrow these tuples for a quick smoke run.
VADS = ("none", "silero", "webrtc")
DENOISES = ("none", "deepfilternet")
STTS = ("faster-whisper", "wav2vec2")
VAD_GAPS = (0.3,)

WEBRTC_AGGRESSIVENESS = (2,)
WEBRTC_SPEECH_RATIOS = (0.8,)
WEBRTC_HANGOVER_MS = (1500,)
WEBRTC_PAD_MS = (400,)

SILERO_MIN_SPEECH_MS = (250,)
SILERO_MIN_SILENCE_MS = (100,)

FASTER_WHISPER_MODEL = MODELS_ROOT / "faster-whisper-large-v3"
STT_DEVICE = "cuda"
STT_COMPUTE_TYPE = "float16"
VAD_DEVICE = "cpu"

# If data/noises/noise.wav exists, the runner uses it at every SNR below.
# If it does not exist, the runner executes clean-audio conditions only.
NOISE_WAV = NOISES_ROOT / "noise.wav"
NOISE_WAVS: tuple[Optional[Path], ...] = (NOISE_WAV,) if NOISE_WAV.exists() else (None,)
SNRS = (0, 2, 4, 7, 10, 14, 20, 70)

SAVE_ALL_STEPS = True
WORKERS = 1

CLI = (sys.executable, "-m", "audiopipe.cli2")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def slug(value: str) -> str:
    return value.replace(" ", "_").replace("/", "_").replace("\\", "_")


def find_wavs(root: Path) -> list[Path]:
    if not root.exists():
        print(f"[WARN] Dataset directory not found: {root}")
        return []
    return sorted(path for path in root.rglob("*.wav") if path.is_file())


def find_ref_for_wav(wav: Path) -> Optional[Path]:
    candidate = wav.with_suffix(REF_EXT)
    return candidate if candidate.exists() else None


def stt_model_for_dataset(stt: str, dataset: DatasetSpec) -> Path:
    if stt == "faster-whisper":
        return FASTER_WHISPER_MODEL
    if stt == "wav2vec2":
        return dataset.wav2vec2_model
    raise ValueError(f"No model configured for STT '{stt}'")


def tag_noise(noise_wav: Optional[str]) -> str:
    return "none" if noise_wav is None else slug(Path(noise_wav).stem)


def tag_snr(snr: Optional[int]) -> str:
    return "none" if snr is None else f"{snr:+03d}dB"


def report_stem(
    wav_path: Path,
    *,
    vad: str,
    vad_gap_s: float,
    denoise: str,
    stt: str,
    noise_wav: Optional[str],
    snr: Optional[int],
    webrtc_aggressiveness: Optional[int],
    webrtc_speech_ratio: Optional[float],
    webrtc_hangover_ms: Optional[int],
    webrtc_pad_ms: Optional[int],
    silero_min_speech_ms: Optional[int],
    silero_min_silence_ms: Optional[int],
) -> str:
    stem = (
        f"{slug(wav_path.stem)}"
        f"_denoise_{slug(denoise)}"
        f"_vad_{slug(vad)}"
    )

    if vad != "none":
        stem += f"_gap={vad_gap_s}"

    if vad == "webrtc":
        if webrtc_aggressiveness is not None:
            stem += f"_agg={webrtc_aggressiveness}"
        if webrtc_speech_ratio is not None:
            stem += f"_ratio={webrtc_speech_ratio:.2f}"
        if webrtc_hangover_ms is not None:
            stem += f"_hangover={webrtc_hangover_ms}"
        if webrtc_pad_ms is not None:
            stem += f"_pad={webrtc_pad_ms}"

    if vad == "silero":
        if silero_min_speech_ms is not None:
            stem += f"_spms={silero_min_speech_ms}"
        if silero_min_silence_ms is not None:
            stem += f"_silms={silero_min_silence_ms}"

    stem += f"_stt_{slug(stt)}"
    stem += f"_noise_{tag_noise(noise_wav)}"
    stem += f"_snr_{tag_snr(snr)}"
    return stem


def vad_param_sets(vad: str) -> list[dict[str, int | float]]:
    if vad == "webrtc":
        return [
            {
                "webrtc_aggressiveness": aggressiveness,
                "webrtc_speech_ratio": ratio,
                "webrtc_hangover_ms": hangover_ms,
                "webrtc_pad_ms": pad_ms,
            }
            for aggressiveness, ratio, hangover_ms, pad_ms in product(
                WEBRTC_AGGRESSIVENESS,
                WEBRTC_SPEECH_RATIOS,
                WEBRTC_HANGOVER_MS,
                WEBRTC_PAD_MS,
            )
        ]

    if vad == "silero":
        return [
            {
                "silero_min_speech_ms": speech_ms,
                "silero_min_silence_ms": silence_ms,
            }
            for speech_ms, silence_ms in product(
                SILERO_MIN_SPEECH_MS,
                SILERO_MIN_SILENCE_MS,
            )
        ]

    return [{}]


# ---------------------------------------------------------------------
# Luigi tasks
# ---------------------------------------------------------------------

class RunOne(luigi.Task):
    dataset = luigi.Parameter()
    language = luigi.OptionalParameter(default=None)
    wav = luigi.Parameter()
    ref = luigi.OptionalParameter(default=None)

    vad = luigi.Parameter()
    stt = luigi.Parameter()
    stt_model = luigi.Parameter()
    denoise = luigi.Parameter()
    vad_gap_s = luigi.FloatParameter()

    noise_wav = luigi.OptionalParameter(default=None)
    snr_db = luigi.OptionalIntParameter(default=None)

    webrtc_aggressiveness = luigi.OptionalIntParameter(default=None)
    webrtc_speech_ratio = luigi.OptionalFloatParameter(default=None)
    webrtc_hangover_ms = luigi.OptionalIntParameter(default=None)
    webrtc_pad_ms = luigi.OptionalIntParameter(default=None)

    silero_min_speech_ms = luigi.OptionalIntParameter(default=None)
    silero_min_silence_ms = luigi.OptionalIntParameter(default=None)

    def output(self):
        wav_path = Path(str(self.wav))
        output_dir = OUTPUTS_ROOT / str(self.dataset)
        output_dir.mkdir(parents=True, exist_ok=True)

        noise_wav = None if self.noise_wav is None else str(self.noise_wav)
        snr = None if self.snr_db is None else int(self.snr_db)
        stem = report_stem(
            wav_path,
            vad=str(self.vad),
            vad_gap_s=float(self.vad_gap_s),
            denoise=str(self.denoise),
            stt=str(self.stt),
            noise_wav=noise_wav,
            snr=snr,
            webrtc_aggressiveness=self.webrtc_aggressiveness,
            webrtc_speech_ratio=self.webrtc_speech_ratio,
            webrtc_hangover_ms=self.webrtc_hangover_ms,
            webrtc_pad_ms=self.webrtc_pad_ms,
            silero_min_speech_ms=self.silero_min_speech_ms,
            silero_min_silence_ms=self.silero_min_silence_ms,
        )
        return luigi.LocalTarget(str(output_dir / f"{stem}.json"))

    def run(self):
        wav_path = Path(str(self.wav))
        report_path = Path(self.output().path)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        run_dir = report_path.parent / f"{report_path.stem}__run"
        run_dir.mkdir(parents=True, exist_ok=True)

        stt_name = str(self.stt)
        stt_model = Path(str(self.stt_model))

        cmd = [
            *CLI,
            "--audio",
            str(wav_path),
            "--out",
            str(run_dir),
            "--target-sr",
            str(TARGET_SR),
            "--stt",
            stt_name,
            "--stt-model",
            str(stt_model),
            "--stt-device",
            STT_DEVICE,
            "--stt-compute-type",
            STT_COMPUTE_TYPE,
            "--stt-word-ts",
            "true",
            "--vad",
            str(self.vad),
            "--vad-device",
            VAD_DEVICE,
            "--vad-threshold",
            "0.35",
            "--vad-gap-s",
            str(self.vad_gap_s),
        ]

        if self.language is not None:
            cmd += ["--language", str(self.language)]

        if self.webrtc_aggressiveness is not None:
            cmd += ["--webrtc-aggressiveness", str(self.webrtc_aggressiveness)]
        if self.webrtc_speech_ratio is not None:
            cmd += ["--webrtc-speech-ratio", str(self.webrtc_speech_ratio)]
        if self.webrtc_hangover_ms is not None:
            cmd += ["--webrtc-hangover-ms", str(self.webrtc_hangover_ms)]
        if self.webrtc_pad_ms is not None:
            cmd += ["--webrtc-pad-ms", str(self.webrtc_pad_ms)]

        if self.silero_min_speech_ms is not None:
            cmd += ["--silero-min-speech-ms", str(self.silero_min_speech_ms)]
        if self.silero_min_silence_ms is not None:
            cmd += ["--silero-min-silence-ms", str(self.silero_min_silence_ms)]

        cmd += [
            "--denoise",
            str(self.denoise),
            "--log-level",
            "INFO",
            "--log-file",
            str(run_dir / "run.log"),
            "--save-report",
            str(report_path),
        ]

        if SAVE_ALL_STEPS:
            cmd += ["--save-all-steps", str(run_dir / "steps")]

        if self.ref is not None:
            cmd += ["--experimental", "--ref", str(self.ref)]

        if self.noise_wav is not None:
            cmd += ["--noise-wav", str(self.noise_wav), "--snr-db", str(self.snr_db)]
            cmd += ["--use-oracle-vad", "true"]

        print("RUN:", " ".join(shlex.quote(part) for part in cmd))

        env = os.environ.copy()
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

        subprocess.run(cmd, check=True, env=env)


class Grid(luigi.WrapperTask):
    def requires(self):
        tasks = []

        for dataset in DATASETS:
            wavs = find_wavs(dataset.audio_dir)
            if not wavs:
                print(f"[WARN] No .wav files found for dataset '{dataset.name}': {dataset.audio_dir}")
                continue

            for wav in wavs:
                ref = find_ref_for_wav(wav)
                ref_arg = str(ref) if ref is not None else None

                for vad, stt, denoise, gap_s in product(VADS, STTS, DENOISES, VAD_GAPS):
                    base_args = {
                        "dataset": dataset.name,
                        "language": dataset.language,
                        "wav": str(wav),
                        "ref": ref_arg,
                        "vad": vad,
                        "stt": stt,
                        "stt_model": str(stt_model_for_dataset(stt, dataset)),
                        "denoise": denoise,
                        "vad_gap_s": gap_s,
                    }

                    for vad_params in vad_param_sets(vad):
                        for noise_wav in NOISE_WAVS:
                            if noise_wav is None:
                                tasks.append(RunOne(**base_args, **vad_params))
                                continue

                            for snr in SNRS:
                                tasks.append(
                                    RunOne(
                                        **base_args,
                                        **vad_params,
                                        noise_wav=str(noise_wav),
                                        snr_db=int(snr),
                                    )
                                )

        if not tasks:
            raise RuntimeError(
                "No Luigi tasks were created. Put WAV files under data/datasets/<dataset_name>/ "
                "or update DATASETS in the CONFIG block."
            )

        print(f"Prepared {len(tasks)} Luigi task(s).")
        return tasks


if __name__ == "__main__":
    luigi.build([Grid()], local_scheduler=True, workers=WORKERS)
