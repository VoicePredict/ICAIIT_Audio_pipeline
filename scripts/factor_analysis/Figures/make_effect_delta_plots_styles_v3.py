import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t


# === Inputs / outputs ===
INPUT_XLSX = "analysis_outputs.xlsx"
OUT_DIR = "paper_figures_styles"

# three variants
CI_STYLES = [
    "lines",      # lines only
    "errorbar",   # lines + vertical error bars
    "band",       # line + CI band
]

# Typography: enlarge all labels/legends/ticks for readability.
# Keep the top-most plot title size unchanged.
FONT_TICK = 12
FONT_AXIS_LABEL = 14
FONT_LEGEND = 11

# SNR axis direction: True => left-to-right increasing SNR (e.g., 0 ... 70)
SNR_ASCENDING = True

# === Baseline definition (paper baseline) ===
BASELINE_NS = "none"
BASELINE_VAD = "none"
BASELINE_STT = "fasterwhisper"

# Paired effects we show:
ALT_NS = "deepfilternet"         # vs NS=none
ALT_STT = "wave2vec"             # vs STT=fasterwhisper
ALT_VADS = ["silero", "webrtc"]  # vs VAD=none


# =========================
# SNR helpers (dynamic order, numeric ticks)
# =========================

def _clean_snr_label(x) -> str:
    s = str(x).strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace("DB", "dB").replace("db", "dB")
    return s


def _snr_to_num(label: str) -> float:
    s = _clean_snr_label(label)
    if s.lower() == "base":
        return float("inf")
    s = s.replace("dB", "")
    s = s.replace("+", "")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def snr_order_from_series(snr_series: pd.Series, ascending: bool = True) -> list[str]:
    s = snr_series.dropna().astype(str).map(_clean_snr_label)
    if s.empty:
        return []

    uniq = s.drop_duplicates().reset_index(drop=True)

    def sort_key(lbl: str):
        c = _clean_snr_label(lbl)
        if c.lower() == "base":
            return (1, float("inf"))
        n = _snr_to_num(c)
        if np.isnan(n):
            return (2, float("inf"))
        return (0, n)

    keys = [sort_key(v) for v in uniq.tolist()]
    tmp = pd.DataFrame({"label": uniq.tolist(), "grp": [k[0] for k in keys], "num": [k[1] for k in keys]})

    if ascending:
        tmp = tmp.sort_values(["grp", "num"], ascending=[True, True], kind="mergesort")
    else:
        tmp_num = tmp[tmp["grp"] == 0].sort_values("num", ascending=False, kind="mergesort")
        tmp_rest = tmp[tmp["grp"] != 0].sort_values(["grp", "num"], ascending=[True, True], kind="mergesort")
        tmp = pd.concat([tmp_num, tmp_rest], ignore_index=True)

    return tmp["label"].tolist()


def snr_tick_text(label: str) -> str:
    s = _clean_snr_label(label)
    if s.lower() == "base":
        return "base"
    return re.sub(r"(?i)db$", "", s)


def set_snr_ticks(ax, snr_order):
    """Set x ticks for SNR using numeric labels only (unit shown once in axis label)."""
    x = np.arange(len(snr_order))
    ax.set_xticks(x)
    rot = 0 if len(snr_order) <= 10 else 45
    ha = "center" if rot == 0 else "right"
    ax.set_xticklabels([snr_tick_text(v) for v in snr_order], rotation=rot, ha=ha, fontsize=FONT_TICK)
    ax.tick_params(axis="both", labelsize=FONT_TICK)
    return rot


# =========================
# Stats helpers
# =========================

def read_data(xlsx=INPUT_XLSX):
    df = pd.read_excel(xlsx, sheet_name="DATA_used_for_models")

    if "dataset" not in df.columns and "folder" in df.columns:
        tok = df["folder"].astype(str).str.split("_").str[0].str.lower()
        m = {"gta": "GTA-V", "ami": "AMI", "gcsc": "ASR-GCSC"}
        df["dataset"] = tok.map(m).fillna(tok)

    if "SNR" in df.columns:
        df["SNR"] = df["SNR"].astype(str).map(_clean_snr_label)

    # ensure we have the precise RTF
    if "RTF_raw" not in df.columns and {"RTF", "total_time", "file_duration"}.issubset(df.columns):
        df["RTF_raw"] = df["total_time"] / df["file_duration"]

    return df


def mean_ci_t(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    m = float(np.mean(x)) if n else np.nan
    if n < 2:
        return m, np.nan, np.nan
    s = float(np.std(x, ddof=1))
    se = s / np.sqrt(n)
    q = float(t.ppf(1 - alpha / 2, df=n - 1))
    return m, m - q * se, m + q * se


def _expit(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p, eps=1e-6):
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def mean_ci_logit(x, alpha=0.05, eps=1e-6):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    z = _logit(x, eps=eps)
    m, lo, hi = mean_ci_t(z, alpha=alpha)
    return float(_expit(m)), float(_expit(lo)) if np.isfinite(lo) else np.nan, float(_expit(hi)) if np.isfinite(hi) else np.nan


def mean_ci_log(x, alpha=0.05, eps=1e-12):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    z = np.log(np.clip(x, eps, None))
    m, lo, hi = mean_ci_t(z, alpha=alpha)
    return float(np.exp(m)), float(np.exp(lo)) if np.isfinite(lo) else np.nan, float(np.exp(hi)) if np.isfinite(hi) else np.nan


# =========================
# Paired effects
# =========================

def paired_effect(
    df,
    factor,
    a,
    b,
    unit_cols,
    group_cols,
    y,
    kind="diff",  # "diff" or "ratio"
):
    """
    Paired effect across within-unit comparisons.
    - diff: y(a) - y(b)
    - ratio: y(a) / y(b)  (computed via log-ratio for CI stability)

    unit_cols define the repeated-measures unit.
    group_cols define the x-axis aggregation (typically SNR).
    """
    idx = list(dict.fromkeys(unit_cols + group_cols))
    piv = df.pivot_table(index=idx, columns=factor, values=y, aggfunc="first", observed=True)
    piv = piv[[a, b]].dropna()

    if kind == "diff":
        eff = piv[a] - piv[b]
        eff_name = f"{factor}: {a} - {b}"
    elif kind == "ratio":
        lr = np.log(piv[a].astype(float)) - np.log(piv[b].astype(float))
        eff = lr
        eff_name = f"{factor}: {a} / {b}"
    else:
        raise ValueError("kind must be 'diff' or 'ratio'")

    out_rows = []
    eff_df = eff.reset_index().rename(columns={0: "eff"})

    for keys, sub in eff_df.groupby(group_cols, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        m, lo, hi = mean_ci_t(sub["eff"].values)

        if kind == "ratio":
            m = float(np.exp(m))
            lo = float(np.exp(lo)) if np.isfinite(lo) else np.nan
            hi = float(np.exp(hi)) if np.isfinite(hi) else np.nan

        row = dict(zip(group_cols, keys))
        row.update(mean=m, lo=lo, hi=hi, n=len(sub))
        out_rows.append(row)

    out = pd.DataFrame(out_rows)
    out["effect"] = eff_name
    out["kind"] = kind
    return out


# =========================
# Plotting
# =========================

def _plot_series(ax, xv, mean, lo, hi, label, ci_style):
    mean = np.asarray(mean, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)

    lo2 = np.where(np.isfinite(lo), lo, mean)
    hi2 = np.where(np.isfinite(hi), hi, mean)

    if ci_style == "lines":
        ax.plot(xv, mean, marker="o", label=label)
        return

    (line,) = ax.plot(xv, mean, marker="o", label=label)
    c = line.get_color()

    if ci_style == "errorbar":
        yerr = np.vstack([mean - lo2, hi2 - mean])
        ax.errorbar(
            xv,
            mean,
            yerr=yerr,
            fmt="none",
            ecolor=c,
            elinewidth=1.0,
            capsize=3,
            alpha=0.9,
        )
    elif ci_style == "band":
        ax.fill_between(
            xv,
            lo2,
            hi2,
            alpha=0.18,
            color=c,
            linewidth=0,
            edgecolor="none",
            zorder=line.get_zorder() - 1,
        )
    else:
        raise ValueError("ci_style must be one of: lines, errorbar, band")


def plot_effect_vs_snr(
    eff_summ,
    snr_order,
    title,
    ylab,
    out_png,
    out_pdf,
    ci_style="band",
    hline=0.0,
    yscale=None,
):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))

    rot = set_snr_ticks(ax, snr_order)

    for eff_name, d in eff_summ.groupby("effect", sort=False):
        d = d.copy()
        d["SNR"] = pd.Categorical(d["SNR"].astype(str), categories=snr_order, ordered=True)
        d = d.sort_values("SNR")
        xv = d["SNR"].cat.codes.to_numpy(dtype=float)

        _plot_series(
            ax,
            xv,
            mean=d["mean"].values,
            lo=d["lo"].values,
            hi=d["hi"].values,
            label=eff_name,
            ci_style=ci_style,
        )

    if hline is not None:
        ax.axhline(hline, linewidth=1.0, alpha=0.7)

    if yscale is not None:
        ax.set_yscale(yscale)

    ax.set_xlabel("SNR (dB)", fontsize=FONT_AXIS_LABEL)
    ax.set_ylabel(ylab, fontsize=FONT_AXIS_LABEL)

    # Title/legend close to the plot to avoid overly tall figures.
    ax.set_title(title + f"  ({ci_style})", pad=10)
    ax.grid(True, linewidth=0.5, alpha=0.35)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ncol = 2 if len(labels) > 2 else 1
        ax.legend(
            handles,
            labels,
            loc="best",
            ncol=ncol,
            fontsize=FONT_LEGEND,
            frameon=True,
        )

    fig.tight_layout()

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def baseline_curve_summary(sub, snr_order, metric="WER"):
    base = sub[
        (sub["NS_mod"].astype(str) == BASELINE_NS)
        & (sub["VAD_mod"].astype(str) == BASELINE_VAD)
        & (sub["STT_mod"].astype(str) == BASELINE_STT)
    ].copy()

    rows = []
    for snr, d in base.groupby("SNR", dropna=False):
        if metric == "WER":
            m, lo, hi = mean_ci_logit(d["WER"].values)
        else:
            m, lo, hi = mean_ci_log(d["RTF_raw"].values)
        rows.append({"SNR": _clean_snr_label(snr), "mean": m, "lo": lo, "hi": hi, "n": len(d)})

    out = pd.DataFrame(rows)
    out["SNR"] = pd.Categorical(out["SNR"].astype(str), categories=snr_order, ordered=True)
    out = out.sort_values("SNR")
    return out


def plot_baseline_curve(summ, snr_order, dataset, metric, ci_style, out_dir):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    rot = set_snr_ticks(ax, snr_order)

    xv = summ["SNR"].cat.codes.to_numpy(dtype=float)
    _plot_series(
        ax,
        xv,
        mean=summ["mean"].values,
        lo=summ["lo"].values,
        hi=summ["hi"].values,
        label="baseline",
        ci_style=ci_style,
    )

    if metric == "WER":
        ax.set_ylabel("WER (mean, 95% CI)", fontsize=FONT_AXIS_LABEL)
        ax.set_ylim(0.0, 1.02)
        title = f"Baseline pipeline — WER vs SNR — {dataset}"
    else:
        ax.set_ylabel("RTF (mean, 95% CI)", fontsize=FONT_AXIS_LABEL)
        ax.set_yscale("log")
        title = f"Baseline pipeline — RTF vs SNR — {dataset}"

    ax.set_xlabel("SNR (dB)", fontsize=FONT_AXIS_LABEL)
    ax.set_title(title + f"  ({ci_style})", pad=10)
    ax.grid(True, linewidth=0.5, alpha=0.35)

    # No legend (baseline is described in the title).
    fig.tight_layout()

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"fig_baseline_{metric}_{dataset}_{ci_style}.png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"fig_baseline_{metric}_{dataset}_{ci_style}.pdf"), bbox_inches="tight")
    plt.close(fig)


# =========================
# Main
# =========================

def main():
    df = read_data(INPUT_XLSX)

    for dataset in sorted(df["dataset"].dropna().unique()):
        sub = df[df["dataset"] == dataset].copy()
        if sub.empty:
            continue

        # SNR order for this dataset (only existing levels). By default: increasing left-to-right.
        snr_order = snr_order_from_series(sub["SNR"], ascending=SNR_ASCENDING)
        if not snr_order:
            continue

        # === Paired effects (method - baseline) ===

        # NS effect: deepfilternet vs none
        eff_ns_wer = paired_effect(
            sub,
            factor="NS_mod",
            a=ALT_NS,
            b=BASELINE_NS,
            unit_cols=["data", "VAD_mod", "STT_mod"],
            group_cols=["SNR"],
            y="WER",
            kind="diff",
        )

        eff_ns_rtf = paired_effect(
            sub,
            factor="NS_mod",
            a=ALT_NS,
            b=BASELINE_NS,
            unit_cols=["data", "VAD_mod", "STT_mod"],
            group_cols=["SNR"],
            y="RTF_raw",
            kind="ratio",
        )

        # STT effect: wave2vec vs fasterwhisper
        eff_stt_wer = paired_effect(
            sub,
            factor="STT_mod",
            a=ALT_STT,
            b=BASELINE_STT,
            unit_cols=["data", "SNR", "VAD_mod", "NS_mod"],
            group_cols=["SNR"],
            y="WER",
            kind="diff",
        )

        eff_stt_rtf = paired_effect(
            sub,
            factor="STT_mod",
            a=ALT_STT,
            b=BASELINE_STT,
            unit_cols=["data", "SNR", "VAD_mod", "NS_mod"],
            group_cols=["SNR"],
            y="RTF_raw",
            kind="ratio",
        )

        # VAD effects: silero/webrtc vs none
        eff_vad_wer = []
        for vad in ALT_VADS:
            e = paired_effect(
                sub,
                factor="VAD_mod",
                a=vad,
                b=BASELINE_VAD,
                unit_cols=["data", "SNR", "NS_mod", "STT_mod"],
                group_cols=["SNR"],
                y="WER",
                kind="diff",
            )
            eff_vad_wer.append(e)
        eff_vad_wer = pd.concat(eff_vad_wer, ignore_index=True)

        # Combined summaries (all on ONE axes)
        eff_all_wer = pd.concat([eff_ns_wer, eff_stt_wer, eff_vad_wer], ignore_index=True)
        eff_all_rtf = pd.concat([eff_ns_rtf, eff_stt_rtf], ignore_index=True)

        for ci_style in CI_STYLES:
            style_dir = os.path.join(OUT_DIR, f"ci_{ci_style}")
            Path(style_dir).mkdir(parents=True, exist_ok=True)

            # Baseline absolute curves
            base_wer = baseline_curve_summary(sub, snr_order=snr_order, metric="WER")
            base_rtf = baseline_curve_summary(sub, snr_order=snr_order, metric="RTF")
            plot_baseline_curve(base_wer, snr_order=snr_order, dataset=dataset, metric="WER", ci_style=ci_style, out_dir=style_dir)
            plot_baseline_curve(base_rtf, snr_order=snr_order, dataset=dataset, metric="RTF", ci_style=ci_style, out_dir=style_dir)

            # Combined effect plots
            plot_effect_vs_snr(
                eff_all_wer,
                snr_order=snr_order,
                title=f"Paired effects on WER (Δ vs baseline) — {dataset}",
                ylab="ΔWER (method − baseline)  (negative = better)",
                out_png=os.path.join(style_dir, f"fig_delta_WER_ALL_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_delta_WER_ALL_{dataset}_{ci_style}.pdf"),
                ci_style=ci_style,
                hline=0.0,
            )

            plot_effect_vs_snr(
                eff_all_rtf,
                snr_order=snr_order,
                title=f"Paired effects on RTF (ratio vs baseline) — {dataset}",
                ylab="RTF ratio (method / baseline)  (>1 = slower)",
                out_png=os.path.join(style_dir, f"fig_ratio_RTF_ALL_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_ratio_RTF_ALL_{dataset}_{ci_style}.pdf"),
                ci_style=ci_style,
                hline=1.0,
                yscale="log",
            )

    print(f"Done. Files are in: {OUT_DIR}")


if __name__ == "__main__":
    main()
