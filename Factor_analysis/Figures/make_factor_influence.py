#!/usr/bin/env python3
"""\
Make "factor influence" tables/figures from analysis_outputs.xlsx.

v6 changes (vs v5):
  - Option to completely hide group labels ("main effects" / "interactions").
    Default: hidden.

Outputs (folder: factor_influence/):
  - tab_eta2_main.csv (+ .tex)
  - tab_eta2_top_interactions.csv
  - fig_eta2_main_heatmap_<DV>.png/.pdf
  - fig_eta2_influence_<DV>.png/.pdf

Run:
  python make_factor_influence_v6.py
"""

import os
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


XLSX = "analysis_outputs.xlsx"
OUTDIR = Path("factor_influence")

# --- What to show in the influence report ---
# 1) Main effects
EXCLUDE_SNR_MAIN = True
# 2) Interactions (if False, you can still hide SNR main effect but show SNR×(...) interactions)
EXCLUDE_SNR_INTERACTIONS = True

# Hide the "main effects" / "interactions" labels entirely
SHOW_GROUP_LABELS = False

# Desired (human) ordering for main effects
MAIN_EFFECT_ORDER = ["NS", "VAD", "STT", "Dataset"] if EXCLUDE_SNR_MAIN else ["SNR", "NS", "VAD", "STT", "Dataset"]

# How many interaction terms to show (per dataset)
TOP_K_INTERACTIONS = 6

# How many decimals to print on the bars
ANNOT_DECIMALS = 1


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
    t = str(term)
    t = re.sub(r"C\(([^,]+),\s*Sum\)", r"\1", t)
    t = t.replace(":", "×")
    t = t.replace("NS_mod", "NS")
    t = t.replace("VAD_mod", "VAD")
    t = t.replace("STT_mod", "STT")
    t = t.replace("dataset", "Dataset")
    t = t.replace("data", "AudioFile")
    return t


def _is_intercept_or_residual(term: str) -> bool:
    t = str(term).lower()
    return ("intercept" in t) or ("residual" in t)


def _read_anova_sheet(xlsx_path: str, sheet: str, dv: str, dataset: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name=sheet).copy()
    if "term" not in df.columns or "partial_eta2" not in df.columns:
        raise ValueError(f"Sheet {sheet} is missing required columns (term, partial_eta2).")

    df["dv"] = dv
    df["dataset"] = dataset
    df["term_raw"] = df["term"].astype(str)
    df["term"] = df["term_raw"].map(_pretty_term)

    # Remove intercept/residual
    df = df[~df["term_raw"].map(_is_intercept_or_residual)].copy()
    df = df[~df["term"].str.lower().eq("residual")].copy()

    df["partial_eta2"] = pd.to_numeric(df["partial_eta2"], errors="coerce")
    df["eta2p_pct"] = 100.0 * df["partial_eta2"]

    if "PR(>F)" in df.columns:
        df["p_value"] = pd.to_numeric(df["PR(>F)"], errors="coerce")
    else:
        df["p_value"] = np.nan

    df = df[np.isfinite(df["eta2p_pct"])].copy()
    return df


def _extract_main_effects(df: pd.DataFrame) -> pd.DataFrame:
    main = df[~df["term"].str.contains("×")].copy()
    main = main[~main["term"].str.lower().eq("audiofile")].copy()

    allowed = set(MAIN_EFFECT_ORDER)
    main = main[main["term"].isin(allowed)].copy()

    main["rel_share_main_pct"] = (
        main.groupby(["dv", "dataset"])["eta2p_pct"]
        .transform(lambda x: 100.0 * x / x.sum() if float(x.sum()) > 0 else np.nan)
    )

    cat = pd.Categorical(main["term"], categories=MAIN_EFFECT_ORDER, ordered=True)
    main = main.assign(_ord=cat).sort_values(["dv", "dataset", "_ord"]).drop(columns="_ord")
    return main


def _extract_top_interactions(df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    inter = df[df["term"].str.contains("×")].copy()
    inter = inter[~inter["term"].str.contains("AudioFile", na=False)].copy()

    if EXCLUDE_SNR_INTERACTIONS:
        inter = inter[~inter["term"].str.contains("SNR", na=False)].copy()

    inter = inter.sort_values(["dv", "dataset", "eta2p_pct"], ascending=[True, True, False])
    inter = inter.groupby(["dv", "dataset"], as_index=False).head(top_k)
    return inter


def _save_table_csv_tex(df: pd.DataFrame, csv_path: Path, tex_path: Path, caption: str, label: str):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    cols = [c for c in ["dataset", "dv", "term", "eta2p_pct", "rel_share_main_pct", "p_value"] if c in df.columns]
    t = df[cols].copy()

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

    effects = [e for e in MAIN_EFFECT_ORDER if e in sub["term"].unique().tolist()]
    datasets = sorted(sub["dataset"].unique().tolist())

    mat = np.full((len(effects), len(datasets)), np.nan, dtype=float)
    for i, eff in enumerate(effects):
        for j, ds in enumerate(datasets):
            v = sub[(sub["term"] == eff) & (sub["dataset"] == ds)]["eta2p_pct"]
            if len(v) > 0:
                mat[i, j] = float(v.iloc[0])

    fig, ax = plt.subplots(figsize=(1.5 + 1.1 * len(datasets), 1.5 + 0.6 * len(effects)))
    im = ax.imshow(mat, aspect="auto")

    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets, rotation=0)
    ax.set_yticks(range(len(effects)))
    ax.set_yticklabels(effects)
    ax.set_title(f"Effect size (partial η², %) — {dv}")

    for i in range(len(effects)):
        for j in range(len(datasets)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=9)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("partial η² (%)")

    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"fig_eta2_main_heatmap_{dv}.png", dpi=200)
    fig.savefig(outdir / f"fig_eta2_main_heatmap_{dv}.pdf")
    plt.close(fig)


def _annotate_barh(ax, y: float, v: float, xmax: float):
    if not np.isfinite(v):
        return
    off = xmax * 0.01
    x = v + off
    ha = "left"
    if x > xmax * 0.98:
        x = max(0.0, v - off)
        ha = "right"
    ax.text(x, y, f"{v:.{ANNOT_DECIMALS}f}", va="center", ha=ha, fontsize=9)


def _combined_influence_figure(main: pd.DataFrame, top_int: pd.DataFrame, dv: str, outdir: Path):
    m = main[main["dv"] == dv].copy()
    t = top_int[top_int["dv"] == dv].copy()
    if m.empty and t.empty:
        return

    datasets = sorted(set(m["dataset"].unique().tolist()) | set(t["dataset"].unique().tolist()))
    nrows = max(1, len(datasets))

    max_x = 0.0
    if not m.empty:
        max_x = max(max_x, float(np.nanmax(m["eta2p_pct"].to_numpy())))
    if not t.empty:
        max_x = max(max_x, float(np.nanmax(t["eta2p_pct"].to_numpy())))
    if not np.isfinite(max_x) or max_x <= 0:
        max_x = 1.0
    max_x *= 1.10

    fig, axes = plt.subplots(nrows=nrows, ncols=1, figsize=(11.0, 3.2 * nrows))
    if nrows == 1:
        axes = [axes]

    effects = [e for e in MAIN_EFFECT_ORDER if (not m.empty and e in m["term"].unique().tolist())]

    for r, ds in enumerate(datasets):
        ax = axes[r]

        dm = m[m["dataset"] == ds].copy()
        if not dm.empty:
            dm["term"] = pd.Categorical(dm["term"], categories=effects, ordered=True)
            dm = dm.sort_values("term")

        dt = t[t["dataset"] == ds].copy()
        if not dt.empty:
            dt = dt.sort_values("eta2p_pct", ascending=False)

        n_main = len(dm)
        n_int = len(dt)
        gap = 1

        y_main = np.arange(n_main)
        y_int = np.arange(n_int) + n_main + gap

        main_color = None
        if n_main > 0:
            bars_main = ax.barh(y_main, dm["eta2p_pct"].to_numpy())
            if len(bars_main) > 0:
                main_color = bars_main[0].get_facecolor()
            for yy, vv in zip(y_main, dm["eta2p_pct"].to_numpy()):
                _annotate_barh(ax, float(yy), float(vv), xmax=max_x)

        if n_int > 0:
            ax.barh(y_int, dt["eta2p_pct"].to_numpy(), color=main_color)
            for yy, vv in zip(y_int, dt["eta2p_pct"].to_numpy()):
                _annotate_barh(ax, float(yy), float(vv), xmax=max_x)

        y_all = np.concatenate([y_main, y_int]) if (n_main + n_int) > 0 else np.array([0])
        labels = []
        if n_main > 0:
            labels.extend(dm["term"].astype(str).tolist())
        if n_int > 0:
            labels.extend(dt["term"].astype(str).tolist())

        ax.set_yticks(y_all)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()

        if n_main > 0 and n_int > 0:
            ax.axhline(n_main - 0.5 + gap / 2, color="black", linewidth=0.8, alpha=0.35)

        # Optional group labels (disabled by default)
        if SHOW_GROUP_LABELS:
            x_group = -0.10
            if n_main > 0:
                y_main_center = float((y_main.min() + y_main.max()) / 2.0)
                ax.text(
                    x_group,
                    y_main_center,
                    "main effects",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    alpha=0.75,
                    clip_on=False,
                )
            if n_int > 0:
                y_int_center = float((y_int.min() + y_int.max()) / 2.0)
                ax.text(
                    x_group,
                    y_int_center,
                    "interactions",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    alpha=0.75,
                    clip_on=False,
                )

        ax.set_xlim(0, max_x)
        ax.set_xlabel("partial η² (%)")
        ax.set_title(f"{ds}")
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="y", labelsize=9)

    fig.suptitle(f"Effect sizes (partial η², %) — {dv}")
    rect_left = 0.10 if SHOW_GROUP_LABELS else 0.00
    fig.tight_layout(rect=[rect_left, 0, 1, 0.95])

    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"fig_eta2_influence_{dv}.png", dpi=200)
    fig.savefig(outdir / f"fig_eta2_influence_{dv}.pdf")
    plt.close(fig)


def main():
    if not os.path.exists(XLSX):
        raise SystemExit(f"Cannot find {XLSX!r}. Put it next to this script or change XLSX at the top.")

    sheets = _sheet_map(XLSX)
    if not sheets:
        raise SystemExit("No ANOVA sheets found (expected sheets like WER_anova_<DATASET>).")

    all_rows = []
    for dv, ds, sh in sheets:
        all_rows.append(_read_anova_sheet(XLSX, sh, dv=dv, dataset=ds))
    anova_all = pd.concat(all_rows, ignore_index=True)

    main_eff = _extract_main_effects(anova_all)
    top_int = _extract_top_interactions(anova_all, top_k=TOP_K_INTERACTIONS)

    OUTDIR.mkdir(parents=True, exist_ok=True)

    _save_table_csv_tex(
        main_eff,
        OUTDIR / "tab_eta2_main.csv",
        OUTDIR / "tab_eta2_main.tex",
        caption="Main-effect influence measured as partial eta squared (η²p), reported in percent.",
        label="tab:eta2_main",
    )
    top_int.to_csv(OUTDIR / "tab_eta2_top_interactions.csv", index=False)

    for dv in sorted(main_eff["dv"].unique().tolist()):
        _heatmap_main(main_eff, dv=dv, outdir=OUTDIR)
        _combined_influence_figure(main_eff, top_int, dv=dv, outdir=OUTDIR)

    print(f"Done. Outputs are in: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
