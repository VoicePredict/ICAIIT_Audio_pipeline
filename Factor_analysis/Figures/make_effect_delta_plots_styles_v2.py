import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t

INPUT_XLSX = "analysis_outputs.xlsx"
OUT_DIR = "paper_figures_styles"

# x-axis direction requested by user: 0 dB (left) -> highest SNR (right)
SNR_SORT = "asc"   # "asc" or "desc"

# three variants requested by user
CI_STYLES = [
    "lines",      # lines only
    "errorbar",   # lines + vertical error bars
    "band",       # line + CI band (no visible edges)
]

# baseline pipeline (paper baseline)
BASELINE_NS = "none"
BASELINE_VAD = "none"
BASELINE_STT = "fasterwhisper"

# alternative methods compared against baselines
ALT_NS = "deepfilternet"          # compared to NS=none
ALT_STT = "wave2vec"              # compared to STT=fasterwhisper
ALT_VADS = ["silero", "webrtc"]  # compared to VAD=none


# =========================
# Helpers
# =========================


def _snr_normalize_series(s: pd.Series) -> pd.Series:
    """Normalize SNR labels to a consistent string form (e.g., '70dB')."""
    s = s.astype("string").str.strip()
    s = s.str.replace(" ", "", regex=False)
    s = s.str.replace("DB", "dB", regex=False).str.replace("db", "dB", regex=False)

    has_db = s.str.lower().str.contains("db", na=False)
    num = pd.to_numeric(s.where(~has_db), errors="coerce")
    m = (~has_db) & num.notna()
    s.loc[m] = num.loc[m].round().astype(int).astype(str) + "dB"

    return s.astype(str)


def snr_to_num(label: str) -> float:
    if label is None:
        return np.nan
    s = str(label).strip()
    if not s:
        return np.nan
    if s.lower() == "base":
        return np.inf
    s = s.replace("dB", "").replace("db", "")
    s = s.replace("+", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def snr_order_and_ticks(labels) -> tuple[list[str], list[str]]:
    uniq = []
    seen = set()
    for x in labels:
        x = str(x)
        if x not in seen:
            seen.add(x)
            uniq.append(x)

    pairs = [(lab, snr_to_num(lab)) for lab in uniq]

    def _key(item):
        lab, num = item
        bad = not (np.isfinite(num) or np.isinf(num))
        return (1 if bad else 0, num)

    pairs = sorted(pairs, key=_key, reverse=(SNR_SORT == "desc"))

    order = [lab for lab, _ in pairs]
    tick_labels = []
    for lab, num in pairs:
        if lab.lower() == "base":
            tick_labels.append("base")
        elif np.isfinite(num):
            if abs(num - round(num)) < 1e-9:
                tick_labels.append(str(int(round(num))))
            else:
                tick_labels.append(str(num))
        else:
            tick_labels.append(lab.replace("dB", ""))

    return order, tick_labels


def read_data(xlsx=INPUT_XLSX):
    df = pd.read_excel(xlsx, sheet_name="DATA_used_for_models")

    # normalize SNR labels
    if "SNR" in df.columns:
        df["SNR"] = _snr_normalize_series(df["SNR"])
    else:
        df["SNR"] = "unknown"

    # ensure we have the precise RTF
    if "RTF_raw" not in df.columns and {"total_time", "file_duration"}.issubset(df.columns):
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

    unit_cols define the repeated-measures unit (e.g., file+other factors).
    group_cols define the x-axis aggregation (typically SNR).
    """
    idx = list(dict.fromkeys(unit_cols + group_cols))
    piv = df.pivot_table(index=idx, columns=factor, values=y, aggfunc="first", observed=True)
    piv = piv[[a, b]].dropna()

    if kind == "diff":
        eff = piv[a] - piv[b]
        eff_name = f"{factor}: {a} - {b}"
        eff_scale = "difference"
    elif kind == "ratio":
        lr = np.log(piv[a].astype(float)) - np.log(piv[b].astype(float))
        eff = lr
        eff_name = f"{factor}: {a} / {b}"
        eff_scale = "ratio"
    else:
        raise ValueError("kind must be 'diff' or 'ratio'")

    out_rows = []
    eff_df = eff.reset_index().rename(columns={0: "eff"})

    for keys, sub in eff_df.groupby(group_cols, observed=True):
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
    out["scale"] = eff_scale
    return out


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
    title,
    ylab,
    out_png,
    out_pdf,
    snr_order,
    tick_labels,
    ci_style="band",
    hline=0.0,
    yscale=None,
):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    x = np.arange(len(snr_order))
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, rotation=45)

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

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylab)
    ax.set_title(title + f"  ({ci_style})")
    ax.grid(True, linewidth=0.5, alpha=0.35)
    ax.legend()
    fig.tight_layout()

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    df = read_data(INPUT_XLSX)

    for dataset in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == dataset].copy()
        if sub.empty:
            continue

        snr_order, tick_labels = snr_order_and_ticks(sub["SNR"].astype(str).unique().tolist())

        # Pre-compute all effect summaries once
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

        # STT effect: compare wave2vec against baseline fasterwhisper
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

        for ci_style in CI_STYLES:
            style_dir = os.path.join(OUT_DIR, f"ci_{ci_style}")
            Path(style_dir).mkdir(parents=True, exist_ok=True)

            plot_effect_vs_snr(
                eff_ns_wer,
                title=f"Noise suppression effect on WER (paired Δ) — {dataset}",
                ylab=f"ΔWER ({ALT_NS} − {BASELINE_NS})  (negative = better)",
                out_png=os.path.join(style_dir, f"fig_delta_WER_NS_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_delta_WER_NS_{dataset}_{ci_style}.pdf"),
                snr_order=snr_order,
                tick_labels=tick_labels,
                ci_style=ci_style,
                hline=0.0,
            )

            plot_effect_vs_snr(
                eff_ns_rtf,
                title=f"Noise suppression effect on RTF (paired ratio) — {dataset}",
                ylab=f"RTF ratio ({ALT_NS} / {BASELINE_NS})  (>1 = slower)",
                out_png=os.path.join(style_dir, f"fig_ratio_RTF_NS_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_ratio_RTF_NS_{dataset}_{ci_style}.pdf"),
                snr_order=snr_order,
                tick_labels=tick_labels,
                ci_style=ci_style,
                hline=1.0,
                yscale="log",
            )

            plot_effect_vs_snr(
                eff_stt_wer,
                title=f"STT effect on WER (paired Δ) — {dataset}",
                ylab=f"ΔWER ({ALT_STT} − {BASELINE_STT})  (negative = better)",
                out_png=os.path.join(style_dir, f"fig_delta_WER_STT_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_delta_WER_STT_{dataset}_{ci_style}.pdf"),
                snr_order=snr_order,
                tick_labels=tick_labels,
                ci_style=ci_style,
                hline=0.0,
            )

            plot_effect_vs_snr(
                eff_stt_rtf,
                title=f"STT effect on RTF (paired ratio) — {dataset}",
                ylab=f"RTF ratio ({ALT_STT} / {BASELINE_STT})  (>1 = slower)",
                out_png=os.path.join(style_dir, f"fig_ratio_RTF_STT_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_ratio_RTF_STT_{dataset}_{ci_style}.pdf"),
                snr_order=snr_order,
                tick_labels=tick_labels,
                ci_style=ci_style,
                hline=1.0,
                yscale="log",
            )

            plot_effect_vs_snr(
                eff_vad_wer,
                title=f"VAD effect on WER (paired Δ vs no-VAD) — {dataset}",
                ylab=f"ΔWER (VAD − {BASELINE_VAD})  (negative = better)",
                out_png=os.path.join(style_dir, f"fig_delta_WER_VAD_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_delta_WER_VAD_{dataset}_{ci_style}.pdf"),
                snr_order=snr_order,
                tick_labels=tick_labels,
                ci_style=ci_style,
                hline=0.0,
            )

    print(f"Done. Files are in: {OUT_DIR}")


if __name__ == "__main__":
    main()
