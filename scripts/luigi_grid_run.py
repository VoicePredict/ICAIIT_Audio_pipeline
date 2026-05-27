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
MODELS_ROOT = PROJECT_ROOT / "models"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

TARGET_SR = 16000
REF_EXT = ".txt"
TASK = "transcribe"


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

# Keep the same subset size as the original ICAIIT runner.
# Set to None to process every WAV in each configured dataset folder.
MAX_WAVS_PER_DATASET: Optional[int] = 5

VADS = ("none", "silero", "webrtc")
DENOISES = ("none", "deepfilternet")
STTS = ("faster-whisper", "wav2vec2")

FASTER_WHISPER_MODEL = MODELS_ROOT / "faster-whisper-large-v3"
STT_DEVICE = "cuda"
STT_COMPUTE_TYPE = "float16"

VAD_DEVICE = "cpu"
VAD_THRESHOLD = 0.35
VAD_GAP_S = 0.3

# ICAIIT used the bundled sample noise file by default.
NOISE_WAV = PROJECT_ROOT / "data" / "samples" / "noise.wav"
NOISE_WAVS: tuple[Optional[Path], ...] = (NOISE_WAV,) if NOISE_WAV.exists() else (None,)
SNRS = (0, 2, 4, 7, 10, 14, 20, 70)

SAVE_ALL_STEPS = False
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
    wavs = sorted(path for path in root.rglob("*.wav") if path.is_file())
    if MAX_WAVS_PER_DATASET is not None:
        return wavs[:MAX_WAVS_PER_DATASET]
    return wavs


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
    denoise: str,
    stt: str,
    noise_wav: Optional[str],
    snr: Optional[int],
) -> str:
    return (
        f"{slug(wav_path.stem)}"
        f"_denoise_{slug(denoise)}"
        f"_vad_{slug(vad)}"
        f"_stt_{slug(stt)}"
        f"_noise_{tag_noise(noise_wav)}"
        f"_snr_{tag_snr(snr)}"
    )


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

    noise_wav = luigi.OptionalParameter(default=None)
    snr_db = luigi.OptionalIntParameter(default=None)

    def output(self):
        wav_path = Path(str(self.wav))
        output_dir = OUTPUTS_ROOT / str(self.dataset)
        output_dir.mkdir(parents=True, exist_ok=True)

        noise_wav = None if self.noise_wav is None else str(self.noise_wav)
        snr = None if self.snr_db is None else int(self.snr_db)
        stem = report_stem(
            wav_path,
            vad=str(self.vad),
            denoise=str(self.denoise),
            stt=str(self.stt),
            noise_wav=noise_wav,
            snr=snr,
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
            "--task",
            TASK,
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
            str(VAD_THRESHOLD),
            "--vad-gap-s",
            str(VAD_GAP_S),
            "--denoise",
            str(self.denoise),
            "--log-level",
            "INFO",
            "--log-file",
            str(run_dir / "run.log"),
            "--save-report",
            str(report_path),
        ]

        if self.language is not None:
            cmd += ["--language", str(self.language)]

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

                for vad, stt, denoise, noise_wav in product(VADS, STTS, DENOISES, NOISE_WAVS):
                    base_args = {
                        "dataset": dataset.name,
                        "language": dataset.language,
                        "wav": str(wav),
                        "ref": ref_arg,
                        "vad": vad,
                        "stt": stt,
                        "stt_model": str(stt_model_for_dataset(stt, dataset)),
                        "denoise": denoise,
                    }

                    if noise_wav is None:
                        tasks.append(RunOne(**base_args))
                        continue

                    for snr in SNRS:
                        tasks.append(
                            RunOne(
                                **base_args,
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
