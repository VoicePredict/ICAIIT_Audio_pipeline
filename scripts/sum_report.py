#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def safe_get(d: Dict[str, Any], key: str, default=None):
    return d.get(key, default)


def flatten_report(obj: Dict[str, Any], report_path: Path) -> Dict[str, Any]:
    argv = safe_get(obj, "argv", {}) or {}
    dbg = safe_get(obj, "debug", {}) or {}
    wer_details = safe_get(obj, "wer_details", {}) or {}

    row: Dict[str, Any] = {}

    # file metadata
    row["report_path"] = str(report_path)

    # argv (core)
    row["audio"] = safe_get(argv, "audio")
    row["out"] = safe_get(argv, "out")
    row["ref"] = safe_get(argv, "ref")
    row["experimental"] = safe_get(argv, "experimental")

    row["stt"] = safe_get(argv, "stt")
    row["stt_model"] = safe_get(argv, "stt_model")
    row["stt_device"] = safe_get(argv, "stt_device")
    row["stt_compute_type"] = safe_get(argv, "stt_compute_type")

    row["vad"] = safe_get(argv, "vad")
    row["vad_device"] = safe_get(argv, "vad_device")
    row["vad_threshold"] = safe_get(argv, "vad_threshold")
    row["vad_gap_s"] = safe_get(argv, "vad_gap_s")
    row["webrtc_aggressiveness"] = safe_get(argv, "webrtc_aggressiveness")
    row["webrtc_speech_ratio"] = safe_get(argv, "webrtc_speech_ratio")
    row["webrtc_hangover_ms"] = safe_get(argv, "webrtc_hangover_ms")
    row["silero_min_speech_ms"] = safe_get(argv, "silero_min_speech_ms")
    row["silero_min_silence_ms"] = safe_get(argv, "silero_min_silence_ms")

    row["denoise"] = safe_get(argv, "denoise")

    row["noise_wav"] = safe_get(argv, "noise_wav")
    row["snr_db"] = safe_get(argv, "snr_db")
    row["use_oracle_vad"] = safe_get(argv, "use_oracle_vad")

    row["target_sr"] = safe_get(argv, "target_sr")
    row["task"] = safe_get(argv, "task")
    row["language"] = safe_get(argv, "language")

    # debug
    row["audio_in_s"] = safe_get(dbg, "audio_in_s")
    row["audio_in_sr"] = safe_get(dbg, "audio_in_sr")
    row["vad_name_debug"] = safe_get(dbg, "vad")
    row["vad_segments_n"] = safe_get(dbg, "vad_segments_n")
    row["t_total_ms"] = safe_get(dbg, "t_total_ms")

    # top-level metrics/texts
    row["wer"] = safe_get(obj, "wer")
    row["measured_active_snr_db"] = safe_get(obj, "measured_active_snr_db")
    row["pipeline_time_ms"] = safe_get(obj, "pipeline_time_ms")

    row["transcript"] = safe_get(obj, "transcript")
    row["reference"] = safe_get(obj, "reference")

    # wer details (if present)
    row["substitutions"] = safe_get(wer_details, "substitutions")
    row["deletions"] = safe_get(wer_details, "deletions")
    row["insertions"] = safe_get(wer_details, "insertions")
    row["hits"] = safe_get(wer_details, "hits")
    row["ref_words"] = safe_get(wer_details, "ref_words")
    row["hyp_words"] = safe_get(wer_details, "hyp_words")

    return row


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] skip {path}: {e}")
        return None


def collect_reports(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(root.rglob("*.json")):
        obj = read_json(p)
        if not isinstance(obj, dict):
            continue
        rows.append(flatten_report(obj, p))
    return rows


def write_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_csv.write_text("", encoding="utf-8")
        print(f"Wrote empty CSV: {out_csv}")
        return

    # union of all keys to make sure columns cover everything we found
    keys = sorted({k for r in rows for k in r.keys()})

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter=",")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"Wrote {len(rows)} rows -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Summarize audiopipe JSON reports into CSV")
    ap.add_argument("--root", required=True, help="Root directory with report .json files (e.g. outputs/)")
    ap.add_argument("--out", required=True, help="Output CSV path (e.g. outputs/summary.csv)")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)

    rows = collect_reports(root)
    write_csv(rows, out)


if __name__ == "__main__":
    main()
