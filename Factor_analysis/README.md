# Pipeline Analysis

## Purpose

`pipeline_analysis_fixed.py` performs **post‑hoc analysis** of already-computed pipeline results (Noise Suppression → VAD → STT) across different noise levels and datasets.  
It **does not run ASR** and **does not generate WER/RTF from audio**. It reads your benchmark tables and produces a consolidated Excel workbook with:

- descriptive statistics for **all** factor combinations (no row dropping),
- factorial ANOVA (with repeated-measures blocking by audio file),
- mixed-effects models (MixedLM) where feasible,
- ICC (between-file variance share) summaries.

The main output is:

- `analysis_outputs_fixed.xlsx`

---

## Input format

The script expects one or multiple input Excel files (e.g., `ami_article_results.xlsx`, `gta_article_results.xlsx`, `gcsc_article_results.xlsx`) each containing a worksheet:

- **`Benchmark`**

### Required columns (minimum)

These columns must exist in the `Benchmark` sheet:

- `data` — audio item identifier (string; must be consistent across conditions)
- `NS_mod` — noise suppression method label (string)
- `VAD_mod` — VAD method label (string)
- `STT_mod` — STT method label (string)
- `WER` — recognition error (recommended range: **[0, 1]**)
- `total_time` — total processing time for the pipeline (seconds)
- `file_duration` — original audio duration used for RTF (seconds)

### Strongly recommended columns

- `SNR` — SNR label (e.g., `70dB`, `20dB`, `0dB`, or `base`)
- `dataset` — dataset label (e.g., `AMI`, `GTA-V`, `ASR-GCSC`)
- `folder` — optional fallback source for dataset/SNR extraction

### Notes about `WER`

- The analysis code uses a **logit transform** of WER to keep model outputs meaningful.
- Therefore, `WER` should be bounded in **[0, 1]**.
- If your raw WER computation can exceed 1.0 (because of insertions), clip it to 1.0 **for modeling** (you can still keep unclipped WER separately if needed).

---

## Metrics used

### WER
- The script reads `WER` from input.
- For modeling, it uses:

$$
WER_{\text{logit}} = \log\!\left(\frac{WER}{1 - WER}\right)
$$

with a small epsilon clipping (e.g., `WER ∈ [1e-6, 1-1e-6]`) to avoid infinities.

### RTF
RTF is computed primarily as:

$$
RTF_{\text{raw}} = \frac{\text{total\_time}}{\text{file\_duration}}
$$

- If `total_time` or `file_duration` is missing/invalid, the script may fall back to an existing `RTF` column if present.
- For modeling, it uses:

$$
RTF_{\text{log}} = \log\!\left(RTF_{\text{raw}}\right)
$$

---

## SNR handling (important)

- The script does **not** assume a fixed SNR set.
- It builds SNR categories **dynamically** from values present in the data.
- SNR labels are kept as strings (e.g., `70dB`, `0dB`).  
  Ordering is derived from the numeric part; only levels present in the table appear in plots/tables produced downstream.

---

## Statistical analysis

### 1) Descriptive cell statistics (all combinations)
For each dataset and each combination of factors:

- `dataset × SNR × NS_mod × VAD_mod × STT_mod`

the script computes summary statistics for WER and RTF:
- mean, std, median,
- `n_rows` and `n_files` (unique `data` items).

### 2) Factorial ANOVA with repeated-measures blocking
Because each audio item is processed under many conditions (repeated measures), the script runs ANOVA using a **blocked** model with `data` as a fixed blocking factor:

- DV: `WER_logit` and separately `RTF_log`
- Factors: `SNR * NS_mod * VAD_mod * STT_mod`
- Block: `+ C(data)`

Effect sizes are reported as **partial eta squared** (η²p).

### 3) Mixed-effects model (MixedLM) + ICC (optional)
Where the model is numerically stable, the script fits MixedLM with a random intercept per audio item:

- Random effect: audio item (`data`), grouped within each dataset
- Fixed effects: factors (usually the same as ANOVA specification)

From the fitted variance components, it computes ICC:

$$
ICC = \frac{\sigma^2_{\text{between}}}{\sigma^2_{\text{between}} + \sigma^2_{\text{within}}}
$$

If MixedLM degenerates (common when there are too few unique audio items), the script records a note and does not produce unreliable model-based predictions.

---

## Output workbook: `analysis_outputs_fixed.xlsx`

Typical worksheets:

- `DATA_used_for_models` — merged data with computed columns (`RTF_raw`, `WER_logit`, `RTF_log`, etc.)
- `WER_cell_stats`, `RTF_cell_stats` — descriptive stats per factor combination

Per dataset `X`:
- `WER_anova_X`, `RTF_anova_X` — ANOVA tables + η²p
- `WER_icc_X`, `RTF_icc_X` — ICC summary (if available)
- `WER_mixedlm_*_X`, `RTF_mixedlm_*_X` — MixedLM diagnostics (if fitted)

If multiple datasets are present, some scripts also create `*_ALL` summaries.

---

## How to run

1) Place your input Excel files in the same directory as the script, e.g.:
- `ami_article_results.xlsx`
- `gta_article_results.xlsx`
- `gcsc_article_results.xlsx`

2) Edit the input list near the top of `pipeline_analysis_fixed.py`, e.g.:
```python
INPUT_FILES = [
    "ami_article_results.xlsx",
    "gta_article_results.xlsx",
    "gcsc_article_results.xlsx",
]
```

3) Run:
```bash
python pipeline_analysis_fixed.py
```

The script writes:
- `analysis_outputs_fixed.xlsx`

---

## Practical recommendations

- Ensure every row corresponds to one **unique** configuration run (dataset, audio item, SNR, NS, VAD, STT).
- Do not drop rows. If a run fails, set `WER=1.0`, keep the row, and optionally store a `failed` flag (the analysis can include it later).
- For stable MixedLM results, you need enough unique audio items; otherwise rely primarily on blocked ANOVA + descriptive cell means.

