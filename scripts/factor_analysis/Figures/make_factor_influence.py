#!/usr/bin/env python3
"""\
Build grouped horizontal bar charts of partial eta-squared (partial η²)
for WER and RTF across multiple datasets.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ====== CONFIG ======
XLSX = os.environ.get("ANALYSIS_OUTPUTS_XLSX", "analysis_outputs.xlsx")
OUTDIR = Path(os.environ.get("FACTOR_INFLUENCE_OUTDIR", "factor_influence"))

TERM_ORDER: List[str] = [
    "ASR",
    "VAD",
    "NS",
    "NS×ASR",
    "VAD×ASR",
    "NS×VAD",
    "NS×VAD×ASR",
]

INTERACTION_FACTOR_ORDER = {
    "NS": 0,
    "VAD": 1,
    "ASR": 2,
    "Dataset": 3,
    "SNR": 4,
}

ANNOT_DECIMALS = 2
ANNOT_FONTSIZE = 11
BASE_FONT = 11
TITLE_FONT = 10

FIG_W = 7.2
ROW_H = 0.62
SAVE_DPI = 200

plt.rcParams.update(
    {
        "font.size": BASE_FONT,
        "axes.titlesize": TITLE_FONT,
        "axes.labelsize": BASE_FONT,
        "xtick.labelsize": BASE_FONT,
        "ytick.labelsize": BASE_FONT,
        "legend.fontsize": BASE_FONT,
        "legend.title_fontsize": BASE_FONT,
    }
)


def _sheet_map(xlsx_path: str) -> List[Tuple[str, str, str]]:
    xls = pd.ExcelFile(xlsx_path)
    out: List[Tuple[str, str, str]] = []
    pat = re.compile(r"^(WER|RTF)_anova_(.+)$")
    for sh in xls.sheet_names:
        m = pat.match(sh)
        if m:
            dv, ds = m.group(1), m.group(2)
            out.append((dv, ds, sh))
    return out


def _pretty_term(term: str) -> str:
    t = str(term)
    t = re.sub(r"C\(([^,]+),\s*Sum\)", r"\1", t)
    t = t.replace(":", "×")
    t = t.replace("NS_mod", "NS")
    t = t.replace("VAD_mod", "VAD")
    t = t.replace("STT_mod", "ASR")
    t = re.sub(r"\bSTT\b", "ASR", t)
    t = re.sub(r"\b([A-Za-z]+)\s*[xX]\s*([A-Za-z]+)\b", r"\1×\2", t)
    t = re.sub(r"\s*×\s*", "×", t).strip()
    return t


def _canonicalize_term(term: str) -> str:
    t = str(term).strip()
    if "×" not in t:
        return t
    parts = [p.strip() for p in t.split("×") if p.strip()]
    parts = sorted(parts, key=lambda p: INTERACTION_FACTOR_ORDER.get(p, 999))
    return "×".join(parts)


def _is_intercept_or_residual(term: str) -> bool:
    tl = str(term).lower()
    return ("intercept" in tl) or ("residual" in tl)


def _read_anova_sheet(xlsx_path: str, sheet: str, dv: str, dataset: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name=sheet).copy()

    df["dv"] = dv
    df["dataset"] = dataset

    df["term_raw"] = df["term"].astype(str)
    df = df[~df["term_raw"].map(_is_intercept_or_residual)].copy()

    df["term"] = df["term_raw"].map(_pretty_term).map(_canonicalize_term)

    df["partial_eta2"] = pd.to_numeric(df["partial_eta2"], errors="coerce")
    df = df[np.isfinite(df["partial_eta2"])].copy()

    return df[["dv", "dataset", "term", "partial_eta2"]]


def _plot_grouped_barh(df: pd.DataFrame, dv: str, outdir: Path) -> None:
    sub = df[df["dv"] == dv].copy()
    if sub.empty:
        return

    sub = sub[sub["term"].isin(TERM_ORDER)].copy()
    if sub.empty:
        return

    datasets = sorted(sub["dataset"].dropna().unique().tolist())
    if not datasets:
        return

    pivot = sub.pivot_table(index="term", columns="dataset", values="partial_eta2", aggfunc="first")
    pivot = pivot.reindex(index=TERM_ORDER, columns=datasets)

    vals = pivot.to_numpy(dtype=float)
    finite = np.isfinite(vals)
    plot_vals = np.where(finite, vals, 0.0)

    max_x = np.nanmax(vals) if np.isfinite(vals).any() else 1.0
    if max_x <= 0:
        max_x = 1.0

    xlim_max = 1.0 if max_x <= 1.0 else max_x * 1.15

    n_terms = len(TERM_ORDER)
    y0 = np.arange(n_terms)

    n_ds = len(datasets)
    group_height = 0.80
    bar_h = group_height / max(n_ds, 1)
    offsets = (np.arange(n_ds) - (n_ds - 1) / 2.0) * bar_h

    fig_h = 1.4 + ROW_H * n_terms
    fig, ax = plt.subplots(figsize=(FIG_W, fig_h))

    for j, ds in enumerate(datasets):
        yy = y0 + offsets[j]
        widths = plot_vals[:, j]

        bars = ax.barh(yy, widths, height=bar_h * 0.92, label=ds)

        # LEFT-ALIGNED VALUE LABELS
        for i, rect in enumerate(bars):
            if not finite[i, j]:
                continue
            v = float(vals[i, j])

            y = rect.get_y() + rect.get_height() / 2.0
            off = xlim_max * 0.01
            x_text = off

            ax.text(
                x_text,
                y,
                f"{v:.{ANNOT_DECIMALS}f}",
                va="center",
                ha="left",
                fontsize=ANNOT_FONTSIZE,
            )

    ax.set_yticks(y0)
    ax.set_yticklabels(TERM_ORDER, fontsize=BASE_FONT)
    ax.invert_yaxis()

    ax.set_xlabel("partial η²", fontsize=BASE_FONT)
    ax.set_xlim(0, xlim_max)

    ax.grid(axis="x", alpha=0.25)
    ax.legend(title="Dataset", loc="best", fontsize=BASE_FONT, title_fontsize=BASE_FONT)

    ax.set_title(f"Effect sizes (partial η²) — {dv}", fontsize=TITLE_FONT)

    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)

    fig.savefig(outdir / f"fig_eta2_influence_{dv}.png", dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(outdir / f"fig_eta2_influence_{dv}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not os.path.exists(XLSX):
        raise SystemExit(f"Cannot find {XLSX!r}.")

    sheets = _sheet_map(XLSX)
    rows = []
    for dv, ds, sh in sheets:
        rows.append(_read_anova_sheet(XLSX, sh, dv=dv, dataset=ds))

    anova_all = pd.concat(rows, ignore_index=True)
    anova_all = anova_all[anova_all["term"].isin(TERM_ORDER)].copy()

    for dv in sorted(anova_all["dv"].dropna().unique().tolist()):
        _plot_grouped_barh(anova_all, dv=dv, outdir=OUTDIR)

    print(f"Done. Outputs are in: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
