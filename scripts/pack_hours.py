#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import soxr


def load_wav_mono_resample(path: Path, target_sr: int) -> np.ndarray:
    x, sr = sf.read(str(path), always_2d=False)
    if x.ndim == 2:
        x = x.mean(axis=1)  # -> mono
    x = x.astype(np.float32)

    if sr != target_sr:
        x = soxr.resample(x, sr, target_sr).astype(np.float32)

    # clamp to [-1, 1] just in case
    x = np.clip(x, -1.0, 1.0)
    return x


def load_txt_sentence(path: Path) -> str:
    s = path.read_text(encoding="utf-8").strip()
    if not s:
        return ""
    # Keep chunk references readable when several files are joined.
    if s[-1] not in ".!?":
        s += "."
    return s


def find_pairs(in_dir: Path) -> List[Tuple[Path, Path]]:
    wavs = sorted(in_dir.glob("*.wav"))
    pairs = []
    for w in wavs:
        t = w.with_suffix(".txt")
        if t.exists():
            pairs.append((w, t))
    return pairs


def write_chunk(out_dir: Path, idx: int, audio: np.ndarray, sr: int, lines: List[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_out = out_dir / f"chunk_{idx:04d}.wav"
    txt_out = out_dir / f"chunk_{idx:04d}.txt"

    sf.write(str(wav_out), audio, sr, subtype="PCM_16")
    txt_out.write_text("\n".join([ln for ln in lines if ln.strip()]) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Folder with .wav + .txt pairs")
    ap.add_argument("--out-dir", required=True, help="Where to write chunk_XXXX.wav/txt")
    ap.add_argument("--target-sr", type=int, default=16000)
    ap.add_argument("--chunk-seconds", type=float, default=3600.0, help="Default: 3600s (1 hour)")
    ap.add_argument("--gap-seconds", type=float, default=0.2, help="Silence between files")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)

    pairs = find_pairs(in_dir)
    if not pairs:
        raise SystemExit(f"No wav+txt pairs found in {in_dir}")

    sr = int(args.target_sr)
    chunk_lim = float(args.chunk_seconds)
    gap_n = int(round(args.gap_seconds * sr))
    gap = np.zeros(gap_n, dtype=np.float32) if gap_n > 0 else None

    cur_audio_parts: List[np.ndarray] = []
    cur_lines: List[str] = []
    cur_len = 0  # samples
    chunk_idx = 0

    def flush():
        nonlocal chunk_idx, cur_audio_parts, cur_lines, cur_len
        if cur_len <= 0:
            return
        chunk_idx += 1
        audio = np.concatenate(cur_audio_parts, axis=0) if len(cur_audio_parts) > 1 else cur_audio_parts[0]
        write_chunk(out_dir, chunk_idx, audio, sr, cur_lines)
        cur_audio_parts = []
        cur_lines = []
        cur_len = 0

    for wav_path, txt_path in pairs:
        x = load_wav_mono_resample(wav_path, sr)
        line = load_txt_sentence(txt_path)

        # Add a short silence gap between source files inside a chunk.
        add_gap = (cur_len > 0 and gap is not None and len(gap) > 0)

        add_len = len(x) + (len(gap) if add_gap else 0)
        cur_sec = cur_len / sr
        add_sec = add_len / sr

        # If the next file would exceed the chunk limit, close the current chunk.
        if cur_len > 0 and (cur_sec + add_sec) > chunk_lim:
            flush()

        if cur_len > 0 and add_gap:
            cur_audio_parts.append(gap)
            cur_len += len(gap)

        cur_audio_parts.append(x)
        cur_len += len(x)
        if line:
            cur_lines.append(line)

    flush()
    print(f"Done. Wrote {chunk_idx} chunks into {out_dir}")


if __name__ == "__main__":
    main()
