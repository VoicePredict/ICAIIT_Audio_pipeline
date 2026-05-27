#!/usr/bin/env python3
"""
Make "factor influence" tables/figures from analysis_outputs.xlsx.

Outputs:
  - factor_influence/tab_eta2_main.csv (+ .tex)
  - factor_influence/tab_eta2_top_interactions.csv
  - factor_influence/fig_eta2_main_heatmap_<DV>.png/.pdf
  - factor_influence/fig_eta2_main_bars_<DV>.png/.pdf (optional, per dataset)

Assumptions:
  - Excel contains sheets named like: WER_anova_<DATASET>, RTF_anova_<DATASET>
  - Each ANOVA sheet has columns: term, partial_eta2, PR(>F) (p-value)

Notes:
  - partial eta squared (η²p) is an effect size, not an additive "variance share".
    Multiplying by 100 gives a percent-like scale for magnitude comparison.
"""

import argparse
import os
import re
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

_CACHE_ROOT = Path(tempfile.gettempdir()) / "audio_pipeline_matplotlib_cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib.pyplot as plt


XLSX = os.environ.get("ANALYSIS_OUTPUTS_XLSX", "analysis_outputs.xlsx")
OUTDIR = Path(os.environ.get("FACTOR_INFLUENCE_WITH_SNR_OUTDIR", "factor_influence_withSNR"))

BASE_FONT = 11
TITLE_FONT = 10
SAVE_DPI = 220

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

# Desired (human) ordering for the main effects
MAIN_EFFECT_ORDER = ["SNR", "NS", "VAD", "ASR", "Dataset"]

DATASET_LABELS = {
    "ami": "AMI",
    "asr-gcsc": "GCSC",
    "gcsc": "GCSC",
    "gta": "GTA-V",
    "gta-v": "GTA-V",
}

DATASET_ORDER = {
    "AMI": 0,
    "GCSC": 1,
    "GTA-V": 2,
}


def _display_dataset(value: str) -> str:
    text = str(value).strip()
    return DATASET_LABELS.get(text.lower(), text.upper())


def _dataset_sort_key(value: str) -> tuple[int, str]:
    label = _display_dataset(value)
    return (DATASET_ORDER.get(label, 99), label)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate SNR-inclusive factor influence figures.")
    parser.add_argument("--analysis-xlsx", default=XLSX, help="Path to analysis_outputs.xlsx.")
    parser.add_argument("--out-dir", default=str(OUTDIR), help="Output directory.")
    return parser.parse_args()


def _sheet_map(xlsx_path: str) -> List[Tuple[str, str, str]]:
    """Return list of (dv, dataset, sheet_name) from workbook."""
    xls = pd.ExcelFile(xlsx_path)
    out = []
    pat = re.compile(r"^(WER|RTF)_anova_(.+)$")
    for sh in xls.sheet_names:
        m = pat.match(sh)
        if m:
            dv, ds = m.group(1), m.group(2)
            out.append((dv, ds, sh))
    return out


def _pretty_term(term: str) -> str:
    # Convert patsy "C(X, Sum)" to plain X and ":" to ×
    t = str(term)
    t = re.sub(r"C\(([^,]+),\s*Sum\)", r"\1", t)
    t = t.replace(":", "×")
    t = t.replace("NS_mod", "NS")
    t = t.replace("VAD_mod", "VAD")
    t = t.replace("STT_mod", "ASR")
    t = t.replace("dataset", "Dataset")
    t = t.replace("SNR", "SNR")
    t = t.replace("data", "AudioFile")
    return t


def _is_intercept_or_residual(term: str) -> bool:
    t = str(term).lower()
    return ("intercept" in t) or ("residual" in t)


def _read_anova_sheet(xlsx_path: str, sheet: str, dv: str, dataset: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name=sheet).copy()
    # Minimal validation
    if "term" not in df.columns or "partial_eta2" not in df.columns:
        raise ValueError(f"Sheet {sheet} is missing required columns (term, partial_eta2).")

    df["dv"] = dv
    df["dataset"] = dataset
    df["term_raw"] = df["term"].astype(str)
    df["term"] = df["term_raw"].map(_pretty_term)

    # Clean up unusable rows
    df = df[~df["term_raw"].map(_is_intercept_or_residual)].copy()

    # Some older outputs may have residual partial_eta2=0.5 due to a helper bug;
    # we already filtered residual above, but keep this as a guard.
    df.loc[df["term"].str.lower().eq("residual"), "partial_eta2"] = np.nan

    # Keep only finite effect sizes
    df["partial_eta2"] = pd.to_numeric(df["partial_eta2"], errors="coerce")
    df["eta2p_pct"] = 100.0 * df["partial_eta2"]

    if "PR(>F)" in df.columns:
        df["p_value"] = pd.to_numeric(df["PR(>F)"], errors="coerce")
    else:
        df["p_value"] = np.nan

    return df


def _extract_main_effects(df: pd.DataFrame) -> pd.DataFrame:
    # Main effects have no × sign
    main = df[~df["term"].str.contains("×")].copy()

    # Drop the blocking "AudioFile" effect (you quantify that via ICC in the paper).
    main = main[~main["term"].str.lower().eq("audiofile")].copy()

    # Keep only pipeline-level main effects if present
    allowed = set(MAIN_EFFECT_ORDER)
    main = main[main["term"].isin(allowed)].copy()

    # Add "relative share among main effects" (sums to 100 within dv+dataset)
    main["rel_share_main_pct"] = (
        main.groupby(["dv", "dataset"])["eta2p_pct"]
        .transform(lambda x: 100.0 * x / x.sum() if float(x.sum()) > 0 else np.nan)
    )

    # Sort
    cat = pd.Categorical(main["term"], categories=MAIN_EFFECT_ORDER, ordered=True)
    main = main.assign(_ord=cat).sort_values(["dv", "dataset", "_ord"]).drop(columns="_ord")
    return main


def _extract_top_interactions(df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    inter = df[df["term"].str.contains("×")].copy()
    inter = inter[~inter["term"].str.contains("AudioFile", na=False)].copy()
    inter = inter.sort_values(["dv", "dataset", "eta2p_pct"], ascending=[True, True, False])
    inter = inter.groupby(["dv", "dataset"], as_index=False).head(top_k)
    return inter


def _save_table_csv_tex(df: pd.DataFrame, csv_path: Path, tex_path: Path, caption: str, label: str):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    # Minimal LaTeX export (no dependencies)
    # We keep a compact subset of columns for the paper.
    cols = [c for c in ["dataset", "dv", "term", "eta2p_pct", "rel_share_main_pct", "p_value"] if c in df.columns]
    t = df[cols].copy()
    # Pretty formatting
    for c in ["eta2p_pct", "rel_share_main_pct"]:
        if c in t.columns:
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
    if "p_value" in t.columns:
        t["p_value"] = t["p_value"].map(lambda v: "" if pd.isna(v) else (f"{v:.2e}" if v < 1e-3 else f"{v:.3f}"))

    tex = t.to_latex(index=False, escape=True, caption=caption, label=label)
    tex_path.write_text(tex, encoding="utf-8")


def _heatmap_main(main: pd.DataFrame, dv: str, outdir: Path):
    sub = main[main["dv"] == dv].copy()
    if sub.empty:
        return

    # Build matrix: rows=effects, cols=datasets
    effects = [e for e in MAIN_EFFECT_ORDER if e in sub["term"].unique().tolist()]
    datasets = sorted(sub["dataset"].unique().tolist(), key=_dataset_sort_key)

    mat = np.full((len(effects), len(datasets)), np.nan, dtype=float)
    for i, eff in enumerate(effects):
        for j, ds in enumerate(datasets):
            v = sub[(sub["term"] == eff) & (sub["dataset"] == ds)]["eta2p_pct"]
            if len(v) > 0:
                mat[i, j] = float(v.iloc[0])

    fig, ax = plt.subplots(figsize=(1.5 + 1.1 * len(datasets), 1.5 + 0.6 * len(effects)))
    im = ax.imshow(mat, aspect="auto")  # default colormap is fine

    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([_display_dataset(d) for d in datasets], rotation=0)
    ax.set_yticks(range(len(effects)))
    ax.set_yticklabels(effects)

    ax.set_title(f"Effect size (partial η², %) — {dv}", fontsize=TITLE_FONT)

    # Annotate values
    for i in range(len(effects)):
        for j in range(len(datasets)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=BASE_FONT)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("partial η² (%)")

    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"fig_eta2_main_heatmap_{dv}.png", dpi=SAVE_DPI)
    fig.savefig(outdir / f"fig_eta2_main_heatmap_{dv}.pdf")
    plt.close(fig)


def _bars_main_per_dataset(main: pd.DataFrame, dv: str, outdir: Path):
    sub = main[main["dv"] == dv].copy()
    if sub.empty:
        return

    datasets = sorted(sub["dataset"].unique().tolist(), key=_dataset_sort_key)
    effects = [e for e in MAIN_EFFECT_ORDER if e in sub["term"].unique().tolist()]

    for ds in datasets:
        d = sub[sub["dataset"] == ds].copy()
        # Ensure order
        d["term"] = pd.Categorical(d["term"], categories=effects, ordered=True)
        d = d.sort_values("term")

        fig, ax = plt.subplots(figsize=(6.5, 3.0))
        ax.barh(d["term"].astype(str), d["eta2p_pct"])
        ax.set_xlabel("partial η² (%)")
        ax.set_title(f"Main-effect influence on {dv} (partial eta-squared) - {_display_dataset(ds)}", fontsize=TITLE_FONT)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()

        outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(outdir / f"fig_eta2_main_bars_{dv}_{ds}.png", dpi=SAVE_DPI)
        fig.savefig(outdir / f"fig_eta2_main_bars_{dv}_{ds}.pdf")
        plt.close(fig)


def _bars_top_interactions(top_int: pd.DataFrame, dv: str, outdir: Path):
    sub = top_int[top_int["dv"] == dv].copy()
    if sub.empty:
        return

    datasets = sorted(sub["dataset"].unique().tolist(), key=_dataset_sort_key)
    for ds in datasets:
        d = sub[sub["dataset"] == ds].copy()
        d = d.sort_values("eta2p_pct", ascending=True)

        fig, ax = plt.subplots(figsize=(8.0, 3.8))
        ax.barh(d["term"].astype(str), d["eta2p_pct"])
        ax.set_xlabel("partial η² (%)")
        ax.set_title(f"Top interactions by effect size (partial eta-squared) - {dv} - {_display_dataset(ds)}", fontsize=TITLE_FONT)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="y", labelsize=BASE_FONT)
        fig.tight_layout()

        outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(outdir / f"fig_eta2_top_interactions_{dv}_{ds}.png", dpi=SAVE_DPI)
        fig.savefig(outdir / f"fig_eta2_top_interactions_{dv}_{ds}.pdf")
        plt.close(fig)


def main():
    args = parse_args()
    xlsx_path = args.analysis_xlsx
    outdir = Path(args.out_dir)
    if not os.path.exists(xlsx_path):
        raise SystemExit(
            f"Cannot find {xlsx_path!r}. Put it next to this script or change XLSX at the top."
        )

    sheets = _sheet_map(xlsx_path)
    if not sheets:
        raise SystemExit("No ANOVA sheets found (expected sheets like WER_anova_<DATASET>).")

    all_rows = []
    for dv, ds, sh in sheets:
        all_rows.append(_read_anova_sheet(xlsx_path, sh, dv=dv, dataset=ds))
    anova_all = pd.concat(all_rows, ignore_index=True)

    main_eff = _extract_main_effects(anova_all)
    top_int = _extract_top_interactions(anova_all, top_k=10)

    outdir.mkdir(parents=True, exist_ok=True)

    # Save tables
    _save_table_csv_tex(
        main_eff,
        outdir / "tab_eta2_main.csv",
        outdir / "tab_eta2_main.tex",
        caption="Main-effect influence measured as partial eta squared (η²p), reported in percent.",
        label="tab:eta2_main",
    )
    top_int.to_csv(outdir / "tab_eta2_top_interactions.csv", index=False)

    # Figures
    for dv in sorted(main_eff["dv"].unique().tolist()):
        _heatmap_main(main_eff, dv=dv, outdir=outdir)
        _bars_main_per_dataset(main_eff, dv=dv, outdir=outdir)
        _bars_top_interactions(top_int, dv=dv, outdir=outdir)

    print(f"Done. Outputs are in: {outdir.resolve()}")


if __name__ == "__main__":
    main()
