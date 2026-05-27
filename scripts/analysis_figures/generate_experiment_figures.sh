#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
elif command -v python >/dev/null 2>&1; then
  PY="python"
else
  echo "python/python3 not found in PATH" >&2
  exit 1
fi

if [[ $# -gt 1 ]]; then
  echo "usage: $(basename "$0") [experiment_dir]" >&2
  exit 2
fi

EXPERIMENT_DIR="${1:-$PWD}"
EXPERIMENT_DIR="$(cd "$EXPERIMENT_DIR" && pwd)"
OUT_ROOT="${OUT_ROOT:-$EXPERIMENT_DIR/analysis}"
SUMMARY_PATHS=()

if [[ -n "${SUMMARY_CSV:-}" ]]; then
  SUMMARY_PATH="$SUMMARY_CSV"
  [[ "$SUMMARY_PATH" = /* ]] || SUMMARY_PATH="$EXPERIMENT_DIR/$SUMMARY_PATH"
  SUMMARY_PATHS+=("$SUMMARY_PATH")
else
  while IFS= read -r candidate; do
    SUMMARY_PATHS+=("$candidate")
  done < <(find "$EXPERIMENT_DIR" -maxdepth 1 -type f -name '*_summary.csv' | sort)
  if [[ "${#SUMMARY_PATHS[@]}" -eq 0 ]]; then
    echo "No *_summary.csv found in $EXPERIMENT_DIR" >&2
    exit 1
  fi
fi

DATASET_FROM_RUN_CONFIG=""
if [[ -f "$EXPERIMENT_DIR/run_config.json" ]]; then
  DATASET_FROM_RUN_CONFIG="$("$PY" - "$EXPERIMENT_DIR/run_config.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
try:
    print(json.loads(path.read_text(encoding="utf-8")).get("dataset_name") or "")
except Exception:
    print("")
PY
)"
fi

mkdir -p "$OUT_ROOT"

for SUMMARY_PATH in "${SUMMARY_PATHS[@]}"; do
  if [[ ! -f "$SUMMARY_PATH" ]]; then
    echo "Summary CSV not found: $SUMMARY_PATH" >&2
    exit 1
  fi

  DATASET=""
  if [[ -n "${DATASET_NAME:-}" && "${#SUMMARY_PATHS[@]}" -eq 1 ]]; then
    DATASET="$DATASET_NAME"
  elif [[ "${#SUMMARY_PATHS[@]}" -eq 1 && -n "$DATASET_FROM_RUN_CONFIG" ]]; then
    DATASET="$DATASET_FROM_RUN_CONFIG"
  fi

  if [[ -z "$DATASET" ]]; then
  DATASET="$(basename "$SUMMARY_PATH" .csv)"
  DATASET="${DATASET%_summary}"
  fi
  DATASET_STEM="$(printf '%s' "$DATASET" | sed 's/[^A-Za-z0-9]/_/g; s/__*/_/g; s/^_//; s/_$//')"

  "$PY" "$SCRIPT_DIR/generate_wer_vs_snr.py" \
  --input-csv "$SUMMARY_PATH" \
  --dataset-name "$DATASET" \
  --out-root "$OUT_ROOT" \
  --artifact-stem "01_${DATASET_STEM}_wer_by_method"

  echo
  echo "Generated WER/SNR figure bundle."
  echo "Summary: $SUMMARY_PATH"
  echo "Dataset: $DATASET"
done

echo
echo "Done."
echo "Experiment: $EXPERIMENT_DIR"
echo "Summaries:  ${#SUMMARY_PATHS[@]}"
echo "Outputs:    $OUT_ROOT"
