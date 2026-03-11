#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Make a compact MixedLM/ICC summary for the paper.

Inputs:
  - analysis_outputs.xlsx (produced by pipeline_analysis.py)

Outputs (in outdir):
  - tab_icc.csv            : dataset × {ICC_WER, ICC_RTF}
  - tab_icc.tex            : same table in LaTeX
  - icc_full.csv           : ICC + variance components (between/within) per DV
  - fig_icc_bar.png/.pdf   : grouped bar chart (WER vs RTF ICC by dataset)

Notes:
  - This script reads sheets named:
      WER_icc_<DATASET>, RTF_icc_<DATASET>
    (e.g., WER_icc_AMI).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ICC_SHEET_RE = re.compile(r"^(WER|RTF)_icc_(.+)$")


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s))


def find_datasets(xlsx_path: Path) -> list[str]:
    xls = pd.ExcelFile(xlsx_path)
    ds = set()
    for sh in xls.sheet_names:
        m = ICC_SHEET_RE.match(sh)
        if m:
            ds.add(m.group(2))
    return sorted(ds)


def read_icc_sheet(xlsx_path: Path, dv: str, dataset: str) -> dict | None:
    sheet = f"{dv}_icc_{dataset}"
    try:
        df = pd.read_excel(xlsx_path, sheet_name=sheet)
    except Exception:
        return None
    if df.empty:
        return None
    row = df.iloc[0].to_dict()
    row = {k: row[k] for k in row.keys()}
    return row


def format_latex_table(df: pd.DataFrame, digits: int) -> str:
    # Keep it simple; let pandas escape underscores etc.
    return df.to_latex(
        index=False,
        float_format=lambda x: f"{x:.{digits}f}",
    )


def make_icc_plot(df: pd.DataFrame, out_png: Path, out_pdf: Path, digits: int):
    datasets = df["dataset"].astype(str).tolist()
    wer = pd.to_numeric(df["ICC_WER"], errors="coerce").to_numpy()
    rtf = pd.to_numeric(df["ICC_RTF"], errors="coerce").to_numpy()

    x = np.arange(len(datasets), dtype=float)
    width = 0.35

    # figure width scales a bit with number of datasets
    fig_w = max(6.0, 1.6 * len(datasets))
    fig, ax = plt.subplots(figsize=(fig_w, 3.6))

    b1 = ax.bar(x - width / 2, wer, width, label="WER (MixedLM ICC)")
    b2 = ax.bar(x + width / 2, rtf, width, label="RTF (MixedLM ICC)")

    ax.set_xticks(x, datasets)
    ax.set_ylabel("ICC (between-file variance share)")
    ax.set_title("Between-file variability (ICC) from MixedLM")
    ax.set_ylim(0, max(0.05, np.nanmax([wer, rtf]) * 1.15 if np.isfinite(np.nanmax([wer, rtf])) else 1.0))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    def _annotate(bars):
        for rect in bars:
            h = rect.get_height()
            if np.isfinite(h):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    h,
                    f"{h:.{digits}f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            else:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    0,
                    "NA",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    _annotate(b1)
    _annotate(b2)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="analysis_outputs.xlsx", help="Workbook produced by pipeline_analysis.py")
    ap.add_argument("--outdir", default="mixedlm_icc", help="Output directory")
    ap.add_argument("--digits", type=int, default=3, help="Digits for ICC display")
    args = ap.parse_args()

    xlsx_path = Path(args.xlsx)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = find_datasets(xlsx_path)
    if not datasets:
        raise SystemExit(f"No ICC sheets found in {xlsx_path}. Expected sheets like 'WER_icc_AMI'.")

    rows = []
    for ds in datasets:
        wer = read_icc_sheet(xlsx_path, "WER", ds)
        rtf = read_icc_sheet(xlsx_path, "RTF", ds)

        row = {
            "dataset": ds,
            "ICC_WER": (wer or {}).get("ICC", np.nan),
            "ICC_RTF": (rtf or {}).get("ICC", np.nan),
            "WER_var_between_files": (wer or {}).get("var_between_files", np.nan),
            "WER_var_within": (wer or {}).get("var_within", np.nan),
            "RTF_var_between_files": (rtf or {}).get("var_between_files", np.nan),
            "RTF_var_within": (rtf or {}).get("var_within", np.nan),
        }
        rows.append(row)

    full = pd.DataFrame(rows).sort_values("dataset")
    paper = full[["dataset", "ICC_WER", "ICC_RTF"]].copy()

    full.to_csv(outdir / "icc_full.csv", index=False)
    paper.to_csv(outdir / "tab_icc.csv", index=False)

    tex = format_latex_table(paper, digits=args.digits)
    (outdir / "tab_icc.tex").write_text(tex, encoding="utf-8")

    make_icc_plot(
        paper,
        out_png=outdir / "fig_icc_bar.png",
        out_pdf=outdir / "fig_icc_bar.pdf",
        digits=args.digits,
    )

    print(f"Done. Outputs in: {outdir.resolve()}")


if __name__ == "__main__":
    main()
