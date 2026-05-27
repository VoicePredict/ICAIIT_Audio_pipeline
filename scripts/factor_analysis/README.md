# Factor Analysis

`pipeline_analysis.py` performs post-hoc analysis of completed
Noise Suppression -> VAD -> STT experiment runs. It does not run ASR and does
not read raw audio. Its input is one or more summary CSV files produced by
`scripts/sum_report.py`.

## Inputs

Accepted inputs:

- one `*_summary.csv` file;
- several `*_summary.csv` files;
- a glob such as `outputs/*_summary.csv`;
- a directory containing `*_summary.csv` files.

Required summary columns:

```text
audio, audio_in_s, denoise, vad, stt, snr_db, wer
```

For runtime analysis, the script uses `pipeline_time_ms / audio_in_s`.
If `pipeline_time_ms` is unavailable, it falls back to `pipeline_time_s`,
`t_total_ms`, or an existing `rtf` column.

Dataset names are read from a `dataset` column when present. Otherwise they are
inferred from the filename:

```text
gcsc_summary.csv -> gcsc
ami_summary.csv  -> ami
gta_summary.csv  -> gta
```

## Outputs

The main output directory contains:

- `analysis_outputs.xlsx`, when `openpyxl` or `xlsxwriter` is available;
- `tables/*.csv`, as a fallback table export;
- `cards/*_wer_factor_analysis.md`;
- `cards/*_rtf_factor_analysis.md`.

The workbook contains cleaned model data, descriptive cell statistics, ANOVA
tables with partial eta-squared values, and MixedLM/ICC summaries when those
models can be fitted.

## Run

From the repository root:

```bash
python scripts/factor_analysis/pipeline_analysis.py \
  outputs/*_summary.csv \
  --out-dir outputs/factor_analysis
```

For a quick run without MixedLM/ICC:

```bash
python scripts/factor_analysis/pipeline_analysis.py \
  outputs/*_summary.csv \
  --out-dir outputs/factor_analysis \
  --skip-mixedlm
```

If your summaries are in the current directory, run the same script from the
repository root or pass the summary files explicitly:

```bash
python scripts/factor_analysis/pipeline_analysis.py \
  *_summary.csv \
  --out-dir analysis/factor_analysis
```

## Selected Figures

After creating `analysis_outputs.xlsx`, generate factor-analysis figures with:

```bash
python scripts/factor_analysis/Figures/generate_selected_factor_figures.py \
  --analysis-xlsx outputs/factor_analysis/analysis_outputs.xlsx \
  --out-dir outputs/factor_analysis/selected_figures
```

See `scripts/factor_analysis/Figures/README.md` for the figure outputs.

## Notes

- Keep one row per unique configuration run.
- Do not drop failed runs silently. If a run must remain in the analysis, mark
  it explicitly in the summary data and decide how to handle it before modeling.
- MixedLM is sensitive to the number of independent audio files. If there are
  too few files, rely on blocked ANOVA and descriptive cell means.
