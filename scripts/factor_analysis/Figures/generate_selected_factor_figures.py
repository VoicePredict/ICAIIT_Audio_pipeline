#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the selected factor-analysis figures and cards.

Input is `analysis_outputs.xlsx` produced by `scripts/factor_analysis/pipeline_analysis.py`.

This script intentionally keeps the output set small:
- fig_eta2_influence_WER / fig_eta2_influence_RTF
- fig_tradeoff_ALL
- fig_delta_WER_ALL_<dataset>_lines
- fig_delta_RTF_ALL_<dataset>_lines

It also writes the exact plot-level data used for each figure and one markdown
card per figure.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

_CACHE_ROOT = Path(tempfile.gettempdir()) / "audio_pipeline_matplotlib_cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SCRIPT_PATH = Path(__file__).resolve()
SAVE_DPI = 220
BASE_FONT = 11
FONT_TICK = BASE_FONT
FONT_AXIS_LABEL = BASE_FONT
FONT_LEGEND = BASE_FONT
FONT_TITLE = 10
TRADEOFF_MARKER_SIZE = 76
TRADEOFF_PARETO_MARKER_SIZE = 94
TRADEOFF_MARKER_EDGEWIDTH = 0.85
TRADEOFF_PARETO_EDGEWIDTH = 1.05

plt.rcParams.update(
    {
        "font.size": BASE_FONT,
        "axes.titlesize": FONT_TITLE,
        "axes.labelsize": BASE_FONT,
        "xtick.labelsize": BASE_FONT,
        "ytick.labelsize": BASE_FONT,
        "legend.fontsize": BASE_FONT,
        "legend.title_fontsize": BASE_FONT,
    }
)

TERM_ORDER_NO_SNR = [
    "NS",
    "VAD",
    "ASR",
    "NS x VAD",
    "NS x ASR",
    "VAD x ASR",
    "NS x VAD x ASR",
]

TERM_ORDER_WITH_SNR = [
    "SNR",
    "NS",
    "VAD",
    "ASR",
    "SNR x NS",
    "SNR x VAD",
    "SNR x ASR",
    "NS x VAD",
    "NS x ASR",
    "VAD x ASR",
    "SNR x NS x VAD",
    "SNR x NS x ASR",
    "SNR x VAD x ASR",
    "NS x VAD x ASR",
    "SNR x NS x VAD x ASR",
]

FACTOR_ORDER = {
    "SNR": 0,
    "NS": 1,
    "VAD": 2,
    "ASR": 3,
    "Audio": 99,
}

DISPLAY_FACTOR = {
    "NS_mod": "NS",
    "VAD_mod": "VAD",
    "STT_mod": "ASR",
}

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


@dataclass
class FigureArtifact:
    stem: str
    title: str
    png: Path
    pdf: Path
    data_csv: Path
    insights: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate selected factor-analysis figures, plot data, and markdown cards."
    )
    parser.add_argument(
        "--analysis-xlsx",
        default="analysis_outputs.xlsx",
        help="Path to analysis_outputs.xlsx produced by pipeline_analysis.py.",
    )
    parser.add_argument(
        "--out-dir",
        default="selected_figures",
        help="Output directory for figures, datasets, and cards.",
    )
    parser.add_argument(
        "--include-snr-eta2",
        action="store_true",
        help=(
            "Also generate fig_eta2_influence_withSNR_WER/RTF. The default eta2 figures "
            "exclude SNR and audio-file block terms."
        ),
    )
    return parser.parse_args()


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    paths = {
        "root": out_dir,
        "figures": out_dir / "figures",
        "datasets": out_dir / "datasets",
        "cards": out_dir / "cards",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def clean_snr_label(value) -> str:
    if pd.isna(value):
        return "base"
    text = str(value).strip().replace(" ", "")
    if not text:
        return "base"
    if text.lower() in {"base", "baseline", "clean", "none"}:
        return "base"
    text = text.replace("DB", "dB").replace("db", "dB")
    if text.lower().endswith("db"):
        num_text = text[:-2].replace("+", "")
    else:
        num_text = text.replace("+", "")
    try:
        num = float(num_text)
    except ValueError:
        return text
    if num.is_integer():
        return f"{int(num)}dB"
    return f"{num:g}dB"


def snr_to_num(label: str) -> float:
    text = clean_snr_label(label)
    if text.lower() == "base":
        return float("inf")
    text = text.replace("dB", "").replace("+", "")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def ordered_snr(labels: Iterable[str]) -> list[str]:
    unique = list(dict.fromkeys(clean_snr_label(v) for v in labels if pd.notna(v)))

    def key(label: str) -> tuple[int, float, str]:
        n = snr_to_num(label)
        if math.isinf(n):
            return (1, n, label)
        if math.isnan(n):
            return (2, n, label)
        return (0, n, label)

    return sorted(unique, key=key)


def snr_tick(label: str) -> str:
    label = clean_snr_label(label)
    if label.lower() == "base":
        return "base"
    return label.replace("dB", "")


def normalize_level(value) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def display_level(value) -> str:
    text = str(value).strip()
    norm = normalize_level(text)
    if norm in {"fasterwhisper", "whisper"}:
        return "faster-whisper"
    if norm in {"wav2vec2", "wave2vec", "w2v2"}:
        return "wav2vec2"
    return text


def display_dataset(value) -> str:
    text = str(value).strip()
    key = text.lower()
    return DATASET_LABELS.get(key, text.upper())


def dataset_sort_key(value: str) -> tuple[int, str]:
    label = display_dataset(value)
    return (DATASET_ORDER.get(label, 99), label)


def compact_asr_label(value: str) -> str:
    norm = normalize_level(value)
    if norm in {"fasterwhisper", "fasterwhisperlargev3", "whisper"}:
        return "fasterwhisper"
    if norm in {"wav2vec2", "wave2vec", "w2v2", "wav2vec2bas960h", "wav2vec2largexlsr53german"}:
        return "wave2vec"
    return norm or str(value)


def compact_ns_label(value: str) -> str:
    norm = normalize_level(value)
    if norm == "deepfilternet":
        return "dfn"
    return norm or str(value)


def compact_pipeline_label(ns: str, vad: str, asr: str) -> str:
    return f"{compact_ns_label(ns)}_{normalize_level(vad)}_{compact_asr_label(asr)}"


def find_level(values: Iterable[str], aliases: Iterable[str]) -> str | None:
    values = [str(v) for v in values if pd.notna(v)]
    by_norm = {normalize_level(v): v for v in values}
    for alias in aliases:
        hit = by_norm.get(normalize_level(alias))
        if hit is not None:
            return hit
    return None


def read_model_data(xlsx_path: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name="DATA_used_for_models")
    required = {"dataset", "NS_mod", "VAD_mod", "STT_mod", "SNR", "WER"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"{xlsx_path} DATA_used_for_models is missing columns: {', '.join(missing)}")

    df = df.copy()
    df["dataset"] = df["dataset"].astype(str)
    df["NS_mod"] = df["NS_mod"].astype(str)
    df["VAD_mod"] = df["VAD_mod"].astype(str)
    df["STT_mod"] = df["STT_mod"].astype(str)
    df["SNR"] = df["SNR"].map(clean_snr_label)
    df["SNR_num"] = df["SNR"].map(snr_to_num)
    df["WER"] = pd.to_numeric(df["WER"], errors="coerce")

    if "RTF_raw" not in df.columns:
        if "RTF" in df.columns:
            df["RTF_raw"] = pd.to_numeric(df["RTF"], errors="coerce")
        elif {"total_time", "file_duration"}.issubset(df.columns):
            df["RTF_raw"] = pd.to_numeric(df["total_time"], errors="coerce") / pd.to_numeric(
                df["file_duration"], errors="coerce"
            )
        else:
            raise SystemExit("Cannot compute RTF_raw: no RTF, total_time/file_duration, or RTF_raw columns.")
    else:
        df["RTF_raw"] = pd.to_numeric(df["RTF_raw"], errors="coerce")

    if "data" not in df.columns:
        if "audio" in df.columns:
            df["data"] = df["audio"].astype(str).map(lambda x: Path(x).name)
        else:
            df["data"] = np.arange(len(df)).astype(str)
    else:
        df["data"] = df["data"].astype(str)

    return df


def sheet_map(xlsx_path: Path) -> list[tuple[str, str, str]]:
    xls = pd.ExcelFile(xlsx_path)
    pattern = re.compile(r"^(WER|RTF)_anova_(.+)$")
    out: list[tuple[str, str, str]] = []
    for sheet in xls.sheet_names:
        match = pattern.match(sheet)
        if match:
            out.append((match.group(1), match.group(2), sheet))
    return out


def pretty_term(term: str) -> str:
    text = str(term)
    text = re.sub(r"C\(([^,]+),\s*Sum\)", r"\1", text)
    text = text.replace("NS_mod", "NS")
    text = text.replace("VAD_mod", "VAD")
    text = text.replace("STT_mod", "ASR")
    text = text.replace("data", "Audio")
    text = text.replace(":", " x ")
    text = re.sub(r"\bSTT\b", "ASR", text)
    parts = [p.strip() for p in text.split(" x ") if p.strip()]
    if len(parts) <= 1:
        return parts[0] if parts else text.strip()
    parts = sorted(parts, key=lambda p: FACTOR_ORDER.get(p, 50))
    return " x ".join(parts)


def is_intercept_residual_or_audio(term: str) -> bool:
    low = str(term).lower()
    return "intercept" in low or "residual" in low or "audio" == term


def read_eta2_data(xlsx_path: Path, include_snr: bool = False) -> pd.DataFrame:
    rows = []
    for dv, dataset, sheet in sheet_map(xlsx_path):
        df = pd.read_excel(xlsx_path, sheet_name=sheet).copy()
        if "term" not in df.columns or "partial_eta2" not in df.columns:
            continue
        df["metric"] = dv
        df["dataset"] = dataset
        df["term_raw"] = df["term"].astype(str)
        df["term"] = df["term_raw"].map(pretty_term)
        df = df[~df["term"].map(is_intercept_residual_or_audio)].copy()
        if not include_snr:
            df = df[~df["term"].str.contains(r"\bSNR\b", regex=True, na=False)].copy()
        df["partial_eta2"] = pd.to_numeric(df["partial_eta2"], errors="coerce")
        df["p_value"] = pd.to_numeric(df.get("PR(>F)", np.nan), errors="coerce")
        df = df[np.isfinite(df["partial_eta2"])].copy()
        rows.append(df[["metric", "dataset", "term", "term_raw", "partial_eta2", "p_value"]])
    if not rows:
        return pd.DataFrame(columns=["metric", "dataset", "term", "term_raw", "partial_eta2", "p_value"])
    return pd.concat(rows, ignore_index=True)


def save_figure(fig, png: Path, pdf: Path) -> None:
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)


def plot_eta2(
    eta2: pd.DataFrame,
    metric: str,
    paths: dict[str, Path],
    include_snr: bool = False,
) -> FigureArtifact | None:
    term_order = TERM_ORDER_WITH_SNR if include_snr else TERM_ORDER_NO_SNR
    sub = eta2[(eta2["metric"] == metric) & (eta2["term"].isin(term_order))].copy()
    if sub.empty:
        return None

    sub["term"] = pd.Categorical(sub["term"], categories=term_order, ordered=True)
    sub = sub.sort_values(["term", "dataset"])
    datasets = sorted(sub["dataset"].dropna().unique().tolist(), key=dataset_sort_key)
    pivot = sub.pivot_table(index="term", columns="dataset", values="partial_eta2", aggfunc="first")
    pivot = pivot.reindex(index=term_order, columns=datasets).dropna(how="all")
    if pivot.empty:
        return None

    plot_data = pivot.reset_index().melt(id_vars="term", var_name="dataset", value_name="partial_eta2")
    plot_data = plot_data[np.isfinite(plot_data["partial_eta2"])].copy()

    suffix = f"withSNR_{metric}" if include_snr else metric
    stem = f"fig_eta2_influence_{suffix}"
    data_csv = paths["datasets"] / f"{stem}_plot_data.csv"
    plot_data.to_csv(data_csv, index=False)

    terms = pivot.index.astype(str).tolist()
    y = np.arange(len(terms))
    n_ds = max(len(datasets), 1)
    group_h = 0.78
    bar_h = group_h / n_ds
    offsets = (np.arange(n_ds) - (n_ds - 1) / 2.0) * bar_h

    fig_h = max(4.2, 1.5 + 0.48 * len(terms))
    fig, ax = plt.subplots(figsize=(8.2, fig_h))

    values = pivot.to_numpy(dtype=float)
    finite = np.isfinite(values)
    max_x = float(np.nanmax(values)) if finite.any() else 1.0
    xlim = min(1.0, max(0.05, max_x * 1.22))
    if max_x > 1.0:
        xlim = max_x * 1.15

    for j, dataset in enumerate(datasets):
        vals = pivot[dataset].to_numpy(dtype=float)
        bars = ax.barh(
            y + offsets[j],
            np.nan_to_num(vals, nan=0.0),
            height=bar_h * 0.9,
            label=display_dataset(dataset),
        )
        for i, rect in enumerate(bars):
            if not np.isfinite(vals[i]):
                continue
            ax.text(
                xlim * 0.02,
                rect.get_y() + rect.get_height() / 2.0,
                f"{vals[i]:.3f}",
                va="center",
                ha="left",
                fontsize=BASE_FONT,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(terms, fontsize=BASE_FONT)
    ax.invert_yaxis()
    ax.set_xlabel("partial eta-squared", fontsize=FONT_AXIS_LABEL)
    title_suffix = "including SNR terms" if include_snr else "excluding SNR/audio block terms"
    ax.set_title(f"Factor influence on {metric} ({title_suffix})", fontsize=FONT_TITLE)
    ax.set_xlim(0, xlim)
    ax.grid(axis="x", alpha=0.25)
    if len(datasets) > 1:
        ax.legend(title="Dataset", loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=FONT_LEGEND)

    fig.tight_layout()
    png = paths["figures"] / f"{stem}.png"
    pdf = paths["figures"] / f"{stem}.pdf"
    save_figure(fig, png, pdf)

    top = plot_data.sort_values("partial_eta2", ascending=False).head(5)
    insights = [
        f"The largest plotted effect is `{row.term}` for dataset `{display_dataset(row.dataset)}` "
        f"(partial eta2 = {row.partial_eta2:.4f})."
        for row in top.itertuples(index=False)
    ]
    if include_snr:
        insights.insert(0, "This eta2 variant keeps SNR-related terms in the ranking.")
    else:
        insights.insert(0, "This eta2 variant excludes SNR and audio-file block terms to focus on pipeline choices.")

    return FigureArtifact(
        stem=stem,
        title=f"{metric} factor influence",
        png=png,
        pdf=pdf,
        data_csv=data_csv,
        insights=insights,
    )


def pareto_front(points: pd.DataFrame) -> pd.DataFrame:
    pts = points.sort_values(["RTF", "WER"]).reset_index(drop=True)
    best_wer = float("inf")
    keep = []
    for idx, row in pts.iterrows():
        wer = float(row["WER"])
        if wer < best_wer:
            keep.append(idx)
            best_wer = wer
    return pts.loc[keep].copy()


def baseline_snr_label(df: pd.DataFrame) -> str:
    snr = df[["SNR", "SNR_num"]].dropna(subset=["SNR"]).copy()
    if snr.empty:
        return "unknown"
    snr["sort_num"] = snr["SNR_num"].where(np.isfinite(snr["SNR_num"]) | np.isinf(snr["SNR_num"]), -np.inf)
    idx = snr["sort_num"].idxmax()
    return str(snr.loc[idx, "SNR"])


def pipeline_label(row: pd.Series | dict) -> str:
    return (
        f"NS={display_level(row['NS_mod'])} | "
        f"VAD={display_level(row['VAD_mod'])} | "
        f"ASR={display_level(row['STT_mod'])}"
    )


def short_pipeline_label(ns: str, vad: str, asr: str) -> str:
    return compact_pipeline_label(ns, vad, asr)


def marker_map(keys: list[tuple[str, str, str]]) -> dict[tuple[str, str, str], str]:
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "8", "d", "H"]
    return {key: markers[i % len(markers)] for i, key in enumerate(keys)}


def plot_tradeoff(df: pd.DataFrame, paths: dict[str, Path]) -> FigureArtifact | None:
    rows = []
    pareto_rows = []
    for dataset in sorted(df["dataset"].dropna().unique().tolist(), key=dataset_sort_key):
        sub = df[df["dataset"] == dataset].copy()
        sub_for_tradeoff = sub.copy()
        agg = (
            sub_for_tradeoff.groupby(["dataset", "NS_mod", "VAD_mod", "STT_mod"], observed=True)
            .agg(WER=("WER", "mean"), RTF=("RTF_raw", "mean"), n=("WER", "size"))
            .reset_index()
        )
        agg["snr_scope"] = "all"
        agg["pipeline"] = agg.apply(pipeline_label, axis=1)
        front = pareto_front(agg)
        front_keys = set(zip(front["NS_mod"], front["VAD_mod"], front["STT_mod"]))
        agg["is_pareto"] = [
            (ns, vad, asr) in front_keys for ns, vad, asr in zip(agg["NS_mod"], agg["VAD_mod"], agg["STT_mod"])
        ]
        rows.append(agg)
        pareto_rows.append(front)

    if not rows:
        return None

    plot_data = pd.concat(rows, ignore_index=True)
    stem = "fig_tradeoff_ALL"
    data_csv = paths["datasets"] / f"{stem}_plot_data.csv"
    plot_data.to_csv(data_csv, index=False)

    datasets = sorted(plot_data["dataset"].unique().tolist(), key=dataset_sort_key)
    cmap = plt.get_cmap("tab10")
    dataset_color = {dataset: cmap(i % 10) for i, dataset in enumerate(datasets)}
    pipe_keys = sorted(
        list(
            {
                (str(row.NS_mod), str(row.VAD_mod), str(row.STT_mod))
                for row in plot_data.itertuples(index=False)
            }
        ),
        key=lambda key: (compact_ns_label(key[0]), normalize_level(key[1]), compact_asr_label(key[2])),
    )
    markers = marker_map(pipe_keys)

    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    dataset_handles: list[Line2D] = []
    pipeline_handles: list[Line2D] = []

    for dataset in datasets:
        sub = plot_data[plot_data["dataset"] == dataset].copy()
        color = dataset_color[dataset]
        front = pareto_front(sub)
        ax.plot(front["RTF"], front["WER"], color=color, lw=2.0, alpha=0.9, zorder=2)
        dataset_handles.append(Line2D([0], [0], color=color, lw=2.0, label=display_dataset(dataset)))

        for row in sub.itertuples(index=False):
            key = (str(row.NS_mod), str(row.VAD_mod), str(row.STT_mod))
            ax.scatter(
                row.RTF,
                row.WER,
                s=TRADEOFF_PARETO_MARKER_SIZE if row.is_pareto else TRADEOFF_MARKER_SIZE,
                marker=markers[key],
                facecolors=color,
                edgecolors="black",
                linewidths=TRADEOFF_PARETO_EDGEWIDTH if row.is_pareto else TRADEOFF_MARKER_EDGEWIDTH,
                alpha=0.95,
                zorder=4,
            )

    for ns, vad, asr in pipe_keys:
        pipeline_handles.append(
            Line2D(
                [0],
                [0],
                linestyle="None",
                marker=markers[(ns, vad, asr)],
                color="black",
                markerfacecolor="white",
                markeredgecolor="black",
                markeredgewidth=1.0,
                markersize=7.5,
                label=short_pipeline_label(ns, vad, asr),
            )
        )

    ax.set_xlabel("RTF (mean over SNR)", fontsize=FONT_AXIS_LABEL)
    ax.set_ylabel("WER (mean over SNR)", fontsize=FONT_AXIS_LABEL)
    ax.set_title("Accuracy/runtime trade-off across pipeline configurations", fontsize=FONT_TITLE)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=FONT_TICK)

    handles = [Line2D([], [], linestyle="None", color="none", label="Dataset")]
    handles += dataset_handles
    handles += [Line2D([], [], linestyle="None", color="none", label="Pipeline (marker)")]
    handles += pipeline_handles
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=FONT_LEGEND,
        frameon=True,
        borderpad=0.8,
        handlelength=1.2,
        handletextpad=0.6,
        labelspacing=0.35,
    )
    fig.tight_layout()

    png = paths["figures"] / f"{stem}.png"
    pdf = paths["figures"] / f"{stem}.pdf"
    save_figure(fig, png, pdf)

    best_wer = plot_data.loc[plot_data["WER"].idxmin()]
    fastest = plot_data.loc[plot_data["RTF"].idxmin()]
    pareto_count = int(plot_data["is_pareto"].sum())
    insights = [
        f"Best mean WER: `{pipeline_label(best_wer)}` on `{display_dataset(best_wer['dataset'])}` "
        f"(WER = {best_wer['WER']:.4f}, RTF = {best_wer['RTF']:.4f}).",
        f"Fastest mean RTF: `{pipeline_label(fastest)}` on `{display_dataset(fastest['dataset'])}` "
        f"(RTF = {fastest['RTF']:.4f}, WER = {fastest['WER']:.4f}).",
        f"Pareto-front configurations across datasets: `{pareto_count}`.",
        "Lower-left is better: lower WER and lower RTF.",
    ]

    return FigureArtifact(
        stem=stem,
        title="Accuracy/runtime trade-off",
        png=png,
        pdf=pdf,
        data_csv=data_csv,
        insights=insights,
    )


def paired_effect(
    df: pd.DataFrame,
    factor: str,
    a: str,
    b: str,
    unit_cols: list[str],
    group_cols: list[str],
    y: str,
    kind: str,
) -> pd.DataFrame:
    idx = list(dict.fromkeys(unit_cols + group_cols))
    piv = df.pivot_table(index=idx, columns=factor, values=y, aggfunc="mean", observed=True)
    if a not in piv.columns or b not in piv.columns:
        return pd.DataFrame(columns=group_cols + ["mean", "n", "effect", "factor", "kind", "a", "b"])
    piv = piv[[a, b]].dropna()
    if piv.empty:
        return pd.DataFrame(columns=group_cols + ["mean", "n", "effect", "factor", "kind", "a", "b"])

    if kind == "diff":
        values = piv[a].astype(float) - piv[b].astype(float)
        label = f"{DISPLAY_FACTOR.get(factor, factor)}: {display_level(a)} - {display_level(b)}"
    elif kind == "ratio":
        left = np.clip(piv[a].astype(float), 1e-12, None)
        right = np.clip(piv[b].astype(float), 1e-12, None)
        values = np.log(left) - np.log(right)
        label = f"{DISPLAY_FACTOR.get(factor, factor)}: {display_level(a)} / {display_level(b)}"
    else:
        raise ValueError("kind must be diff or ratio")

    eff = values.reset_index().rename(columns={0: "effect_value"})
    rows = []
    for keys, sub in eff.groupby(group_cols, dropna=False, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        mean = float(np.nanmean(sub["effect_value"]))
        if kind == "ratio":
            mean = float(np.exp(mean))
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "mean": mean,
                "n": int(sub["effect_value"].notna().sum()),
                "effect": label,
                "factor": DISPLAY_FACTOR.get(factor, factor),
                "kind": kind,
                "a": display_level(a),
                "b": display_level(b),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_delta_data(df: pd.DataFrame, dataset: str, metric: str) -> pd.DataFrame:
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return pd.DataFrame()

    ns_base = find_level(sub["NS_mod"].unique(), ["none"])
    ns_alt = find_level(sub["NS_mod"].unique(), ["deepfilternet", "dfn"])
    vad_base = find_level(sub["VAD_mod"].unique(), ["none"])
    vad_alts = [
        v
        for v in [
            find_level(sub["VAD_mod"].unique(), ["silero"]),
            find_level(sub["VAD_mod"].unique(), ["webrtc", "webrtcvad"]),
        ]
        if v is not None and v != vad_base
    ]
    asr_base = find_level(sub["STT_mod"].unique(), ["faster-whisper", "fasterwhisper", "whisper"])
    asr_alt = find_level(sub["STT_mod"].unique(), ["wav2vec2", "wave2vec", "w2v2"])

    pieces = []
    if metric == "WER":
        y = "WER"
        kind = "diff"
    else:
        y = "RTF_raw"
        kind = "ratio"

    if ns_base and ns_alt:
        pieces.append(
            paired_effect(
                sub,
                factor="NS_mod",
                a=ns_alt,
                b=ns_base,
                unit_cols=["data", "VAD_mod", "STT_mod"],
                group_cols=["SNR"],
                y=y,
                kind=kind,
            )
        )

    if asr_base and asr_alt:
        pieces.append(
            paired_effect(
                sub,
                factor="STT_mod",
                a=asr_alt,
                b=asr_base,
                unit_cols=["data", "NS_mod", "VAD_mod"],
                group_cols=["SNR"],
                y=y,
                kind=kind,
            )
        )

    if vad_base:
        for vad_alt in vad_alts:
            pieces.append(
                paired_effect(
                    sub,
                    factor="VAD_mod",
                    a=vad_alt,
                    b=vad_base,
                    unit_cols=["data", "NS_mod", "STT_mod"],
                    group_cols=["SNR"],
                    y=y,
                    kind=kind,
                )
            )

    pieces = [p for p in pieces if p is not None and not p.empty]
    if not pieces:
        return pd.DataFrame()

    out = pd.concat(pieces, ignore_index=True)
    out["dataset"] = dataset
    out["SNR"] = out["SNR"].map(clean_snr_label)
    return out


def plot_delta(df: pd.DataFrame, dataset: str, metric: str, paths: dict[str, Path]) -> FigureArtifact | None:
    plot_data = build_delta_data(df, dataset, metric)
    if plot_data.empty:
        return None

    dataset_label = display_dataset(dataset)
    snr_order = ordered_snr(plot_data["SNR"])
    plot_data["SNR"] = pd.Categorical(plot_data["SNR"], categories=snr_order, ordered=True)
    plot_data = plot_data.sort_values(["effect", "SNR"])

    stem = f"fig_delta_{metric}_ALL_{dataset}_lines"
    data_csv = paths["datasets"] / f"{stem}_plot_data.csv"
    plot_data.to_csv(data_csv, index=False)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    x_lookup = {label: i for i, label in enumerate(snr_order)}

    for effect, sub in plot_data.groupby("effect", sort=False):
        xs = [x_lookup[str(s)] for s in sub["SNR"].astype(str)]
        ax.plot(xs, sub["mean"], marker="o", lw=2.0, label=effect)

    ax.set_xticks(range(len(snr_order)))
    ax.set_xticklabels([snr_tick(s) for s in snr_order], fontsize=FONT_TICK)
    ax.set_xlabel("SNR (dB)", fontsize=FONT_AXIS_LABEL)
    if metric == "WER":
        ax.axhline(0.0, color="black", lw=1.0, alpha=0.6)
        ax.set_ylabel("Delta WER (method - baseline)", fontsize=FONT_AXIS_LABEL)
        ax.set_title(f"Paired effects on WER vs baseline - {dataset_label}", fontsize=FONT_TITLE)
    else:
        ax.axhline(1.0, color="black", lw=1.0, alpha=0.6)
        ax.set_yscale("log")
        ax.set_ylabel("RTF ratio (method / baseline)", fontsize=FONT_AXIS_LABEL)
        ax.set_title(f"Paired effects on RTF vs baseline - {dataset_label}", fontsize=FONT_TITLE)

    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", labelsize=FONT_TICK)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=FONT_LEGEND, frameon=True)
    fig.tight_layout()

    png = paths["figures"] / f"{stem}.png"
    pdf = paths["figures"] / f"{stem}.pdf"
    save_figure(fig, png, pdf)

    if metric == "WER":
        best = plot_data.loc[plot_data["mean"].idxmin()]
        worst = plot_data.loc[plot_data["mean"].idxmax()]
        insights = [
            f"Most WER-improving effect: `{best['effect']}` at `{best['SNR']}` "
            f"(Delta WER = {best['mean']:.4f}; negative is better).",
            f"Largest WER increase: `{worst['effect']}` at `{worst['SNR']}` "
            f"(Delta WER = {worst['mean']:.4f}).",
            "Each line is paired against the baseline level of the same factor while other factors are held within matched cells.",
        ]
    else:
        fastest = plot_data.loc[plot_data["mean"].idxmin()]
        slowest = plot_data.loc[plot_data["mean"].idxmax()]
        insights = [
            f"Fastest relative effect: `{fastest['effect']}` at `{fastest['SNR']}` "
            f"(RTF ratio = {fastest['mean']:.4f}; below 1 is faster).",
            f"Slowest relative effect: `{slowest['effect']}` at `{slowest['SNR']}` "
            f"(RTF ratio = {slowest['mean']:.4f}).",
            "RTF uses ratios rather than raw differences because runtime factors are positive and multiplicative.",
        ]

    return FigureArtifact(
        stem=stem,
        title=f"{metric} paired effects - {dataset_label}",
        png=png,
        pdf=pdf,
        data_csv=data_csv,
        insights=insights,
    )


def relpath(path: Path, start: Path) -> str:
    try:
        return str(path.relative_to(start))
    except ValueError:
        return str(path)


def card_image_path(card_path: Path, image_path: Path) -> str:
    return Path("../figures") / image_path.name


def existing_interpretation(card_path: Path) -> str | None:
    if not card_path.exists():
        return None
    text = card_path.read_text(encoding="utf-8")
    marker = "## Interpretation Draft"
    if marker not in text:
        return None
    body = text.split(marker, 1)[1].strip()
    if not body or "Pending manual interpretation" in body:
        return None
    return body


def write_card(artifact: FigureArtifact, card_dir: Path, analysis_xlsx: Path) -> Path:
    card_path = card_dir / f"{artifact.stem}.md"
    image_rel = card_image_path(card_path, artifact.png)
    data_rel = Path("../datasets") / artifact.data_csv.name
    interpretation = existing_interpretation(card_path)
    if interpretation is None:
        interpretation = (
            "Pending manual interpretation. Review this card, the plotted data, "
            "and the related factor-analysis cards, then replace this paragraph "
            "with a substantive interpretation."
        )
    lines = [
        f"# {artifact.title}",
        "",
        f"![{artifact.title}]({image_rel.as_posix()})",
        "",
        "## Inputs",
        "",
        f"- Analysis workbook: `{analysis_xlsx}`",
        f"- Figure script: `{SCRIPT_PATH}`",
        f"- Plot-level data: `{data_rel.as_posix()}`",
        f"- PNG: `{Path('../figures') / artifact.png.name}`",
        f"- PDF: `{Path('../figures') / artifact.pdf.name}`",
        "",
        "## Insights",
        "",
    ]
    lines.extend(f"- {insight}" for insight in artifact.insights)
    lines.extend(
        [
            "",
            "## Interpretation Draft",
            "",
            interpretation,
            "",
        ]
    )
    card_path.write_text("\n".join(lines), encoding="utf-8")
    return card_path


def main() -> None:
    args = parse_args()
    xlsx_path = Path(args.analysis_xlsx).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not xlsx_path.exists():
        raise SystemExit(f"Analysis workbook not found: {xlsx_path}")

    paths = ensure_dirs(out_dir)
    df = read_model_data(xlsx_path)
    eta2_no_snr = read_eta2_data(xlsx_path, include_snr=False)

    artifacts: list[FigureArtifact] = []
    for metric in ["WER", "RTF"]:
        art = plot_eta2(eta2_no_snr, metric=metric, paths=paths, include_snr=False)
        if art:
            artifacts.append(art)

    if args.include_snr_eta2:
        eta2_with_snr = read_eta2_data(xlsx_path, include_snr=True)
        for metric in ["WER", "RTF"]:
            art = plot_eta2(eta2_with_snr, metric=metric, paths=paths, include_snr=True)
            if art:
                artifacts.append(art)

    tradeoff = plot_tradeoff(df, paths=paths)
    if tradeoff:
        artifacts.append(tradeoff)

    for dataset in sorted(df["dataset"].dropna().unique().tolist()):
        for metric in ["WER", "RTF"]:
            art = plot_delta(df, dataset=dataset, metric=metric, paths=paths)
            if art:
                artifacts.append(art)

    card_paths = [write_card(artifact, paths["cards"], xlsx_path) for artifact in artifacts]

    readme = paths["root"] / "README.md"
    readme_lines = [
        "# Selected Factor Figures",
        "",
        f"Analysis workbook: `{xlsx_path}`",
        f"Figure script: `{SCRIPT_PATH}`",
        "",
        "Generated figures:",
        "",
    ]
    readme_lines.extend(f"- `{artifact.png.relative_to(paths['root'])}`" for artifact in artifacts)
    readme_lines.extend(
        [
            "",
            "Generated cards:",
            "",
        ]
    )
    readme_lines.extend(f"- `{card.relative_to(paths['root'])}`" for card in card_paths)
    readme.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    print(f"Done. Figures/cards are in: {out_dir}")


if __name__ == "__main__":
    main()
