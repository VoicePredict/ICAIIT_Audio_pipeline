#!/usr/bin/env python3
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterable, Optional, List, Tuple

import luigi

working_folder = '/home/fila/'
datasets = working_folder + 'audiodatasets/'
outputs = working_folder + 'outputs/'
models = working_folder + 'models/'
noise = datasets + 'C03_lf_rumble_centroid_im_moving_door_objects_birds_human_hum.wav'
ds1 = datasets + 'gta5_test/'
ds1 = datasets + 'gta5/'
ds1 = datasets + 'gta_packed/'

# ---------------------------
# CONFIG (hardcoded grid)
# ---------------------------

# 3 datasets: (name, audio_dir)
DATASETS: List[Tuple[str, str]] = [
    ("ds1", ds1),  
    #("ds2", "data/datasets/ds2"),
    #("ds3", "data/datasets/ds3"),
]

# how to find reference for a wav:
# same folder, same stem + ".txt"
REF_EXT = ".txt"

# grid
VADS = ["none", "silero", "webrtc"]          # or ["none", "silero", "webrtc"]
DENOISES = ["none", "deepfilternet"]        # or ["none", "deepfilternet"]
STTS = ["faster-whisper", "wav2vec2"]  # or ["faster-whisper", "wav2vec2"]
STT_MODELS = {
    "faster-whisper": models + "faster-whisper-large-v3",
    #"wav2vec2": "facebook/wav2vec2-base-960h",
    "wav2vec2": models + "wav2vec2-base-960h",
}
STT_DEVICE = "cuda"
STT_COMPUTE_TYPE = "float16"

# noise experiments (experimental mode)
NOISE_WAVS = [
   noise, 
]
SNRS = [0, 2, 4, 7, 10, 14, 20, 70] 
#SNRS = [0, 70]  # testing 

TARGET_SR = 16000

OUT_ROOT = Path(outputs)  # root for all results
CLI = ["python", "-m", "audiopipe.cli2"]


def slug(s: str) -> str:
    return s.replace(" ", "_").replace("/", "_").replace("\\", "_")


def find_wavs(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*.wav") if p.is_file()])


def find_ref_for_wav(wav: Path) -> Optional[Path]:
    cand = wav.with_suffix(REF_EXT)
    return cand if cand.exists() else None


def cond_key(vad: str, stt: str, denoise: str, noise_wav: Optional[str], snr: Optional[int]) -> str:
    ntag = "none" if noise_wav is None else slug(Path(noise_wav).stem)
    stag = "none" if snr is None else f"{snr:+03d}dB"
    return f"vad={vad}__stt={stt}__denoise={denoise}__noise={ntag}__snr={stag}"


# ---------------------------
# Luigi tasks
# ---------------------------

class RunOne(luigi.Task):
    dataset = luigi.Parameter()
    wav = luigi.Parameter()
    ref = luigi.OptionalParameter(default=None)

    vad = luigi.Parameter()
    stt = luigi.Parameter()
    denoise = luigi.Parameter()

    noise_wav = luigi.OptionalParameter(default=None)
    snr_db = luigi.OptionalIntParameter(default=None)

    def output(self):
        wav_path = Path(self.wav)
        out_dir = OUT_ROOT / self.dataset
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = report_stem(
            wav_path,
            vad=self.vad,
            denoise=self.denoise,
            stt=self.stt,
            noise_wav=self.noise_wav,
            snr=self.snr_db,
        )
        return luigi.LocalTarget(str(out_dir / f"{stem}.json"))

    def run(self):
        wav_path = Path(self.wav)

        # report path = Luigi output
        report_path = Path(self.output().path)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        run_dir = report_path.parent / (report_path.stem + "__run")
        run_dir.mkdir(parents=True, exist_ok=True)

        cmd = list(CLI)
        cmd += ["--audio", str(wav_path)]
        cmd += ["--out", str(run_dir)]
        cmd += ["--target-sr", str(TARGET_SR)]

        cmd += ["--stt", self.stt]
        cmd += ["--stt-model", STT_MODELS.get(self.stt, "")]
        cmd += ["--stt-device", STT_DEVICE]
        cmd += ["--stt-compute-type", STT_COMPUTE_TYPE]
        cmd += ["--stt-word-ts", "true"]

        cmd += ["--vad", self.vad]
        cmd += ["--vad-device", "cpu"]
        cmd += ["--vad-threshold", "0.35"]
        cmd += ["--vad-gap-s", "0.3"]

        cmd += ["--denoise", self.denoise]

        cmd += ["--log-level", "INFO"]
        cmd += ["--log-file", str(run_dir / "run.log")]

        #cmd += ["--save-all-steps", str(run_dir / "steps")]
        cmd += ["--save-report", str(report_path)]  

        # experimental flags (WER only if ref present)
        if self.ref is not None:
            cmd += ["--experimental", "--ref", str(self.ref)]

        if self.noise_wav is not None:
            cmd += ["--noise-wav", str(self.noise_wav), "--snr-db", str(self.snr_db)]
            cmd += ["--use-oracle-vad", "true"]

        print("RUN:", " ".join(cmd))
        subprocess.run(cmd, check=True)

def report_name(dataset: str, wav_path: Path, key: str) -> str:
    return f"{slug(dataset)}__{slug(wav_path.stem)}__{key}.json"

def tag_noise(noise_wav: Optional[str]) -> str:
    return "none" if noise_wav is None else slug(Path(noise_wav).stem)

def tag_snr(snr: Optional[int]) -> str:
    return "none" if snr is None else f"{snr:+03d}dB"

def report_stem(wav_path: Path, *, vad: str, denoise: str, stt: str, noise_wav: Optional[str], snr: Optional[int]) -> str:
    # file_denoise_none_vad_silero_stt_faster-whisper_noise_traffic_snr_+010dB
    return (
        f"{slug(wav_path.stem)}"
        f"_denoise_{slug(denoise)}"
        f"_vad_{slug(vad)}"
        f"_stt_{slug(stt)}"
        f"_noise_{tag_noise(noise_wav)}"
        f"_snr_{tag_snr(snr)}"
    )

class Grid(luigi.WrapperTask):
    def requires(self):
        tasks = []
        for ds_name, ds_dir in DATASETS:
            wavs = find_wavs(Path(ds_dir))
            for wav in wavs:
                ref = find_ref_for_wav(wav)

                for vad, stt, denoise, noise_wav in product(VADS, STTS, DENOISES, NOISE_WAVS):
                    # if we want WER, require ref; if missing ref, we can still run inference-only
                    ref_arg = str(ref) if (ref is not None) else None

                    if noise_wav is None:
                        tasks.append(
                            RunOne(
                                dataset=ds_name,
                                wav=str(wav),
                                ref=ref_arg,
                                vad=vad,
                                stt=stt,
                                denoise=denoise,
                                noise_wav=None,
                                snr_db=None,
                            )
                        )
                    else:
                        for snr in SNRS:
                            tasks.append(
                                RunOne(
                                    dataset=ds_name,
                                    wav=str(wav),
                                    ref=ref_arg,
                                    vad=vad,
                                    stt=stt,
                                    denoise=denoise,
                                    noise_wav=str(noise_wav),
                                    snr_db=int(snr),
                                )
                            )
        return tasks


if __name__ == "__main__":
    luigi.build([Grid()], local_scheduler=True, workers=1)
