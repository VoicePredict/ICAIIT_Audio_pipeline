# WER-vs-SNR Figures

This folder contains the figure generator for WER as a function of SNR.

The scripts do not run ASR. They use summary CSV files produced by
`scripts/sum_report.py`.

## Input

Required columns:

```text
audio, audio_in_s, denoise, snr_db, stt, vad, wer
```

The usual input file name is:

```text
<dataset>_summary.csv
```

## Output

The wrapper writes a small figure bundle under `analysis/` by default:

```text
analysis/
├── figures/
├── datasets/
└── cards/
```

For each dataset it writes:

- a PNG figure;
- cleaned rows used by the figure;
- plot-level aggregate data;
- a Markdown card that records inputs and generated artifacts.

## Run

From the repository root, point the wrapper at a directory containing one or
more `*_summary.csv` files:

```bash
bash scripts/analysis_figures/generate_experiment_figures.sh outputs
```

To process one summary CSV in that directory, set `SUMMARY_CSV`:

```bash
SUMMARY_CSV=gcsc_summary.csv \
bash scripts/analysis_figures/generate_experiment_figures.sh outputs
```

To choose a custom output directory:

```bash
OUT_ROOT=outputs/wer_snr_figures \
bash scripts/analysis_figures/generate_experiment_figures.sh outputs
```
