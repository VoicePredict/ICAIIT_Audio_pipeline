# Factor-Analysis Figures

This folder contains figure generators for the workbook produced by
`scripts/factor_analysis/pipeline_analysis.py`.

The scripts do not run ASR. They read `analysis_outputs.xlsx` and export
publication-ready figures plus the exact plot-level CSV data used to create
them.

## Main Figure Bundle

Recommended command from the repository root:

```bash
python scripts/factor_analysis/Figures/generate_selected_factor_figures.py \
  --analysis-xlsx outputs/factor_analysis/analysis_outputs.xlsx \
  --out-dir outputs/factor_analysis/selected_figures
```

Outputs:

```text
selected_figures/
├── figures/      # PNG and PDF figures
├── datasets/     # plot-level CSV data
├── cards/        # Markdown cards for each figure
└── README.md
```

The selected bundle includes:

- factor influence by partial eta-squared for WER and RTF;
- WER/RTF trade-off plots;
- paired delta plots by dataset and metric;
- optional SNR-inclusive eta-squared figures with `--include-snr-eta2`.

## Additional Factor Influence Charts

Without SNR terms:

```bash
ANALYSIS_OUTPUTS_XLSX=outputs/factor_analysis/analysis_outputs.xlsx \
FACTOR_INFLUENCE_OUTDIR=outputs/factor_analysis/factor_influence \
python scripts/factor_analysis/Figures/make_factor_influence.py
```

With SNR terms:

```bash
python scripts/factor_analysis/Figures/make_factor_influence_withSNR.py \
  --analysis-xlsx outputs/factor_analysis/analysis_outputs.xlsx \
  --out-dir outputs/factor_analysis/factor_influence_withSNR
```
