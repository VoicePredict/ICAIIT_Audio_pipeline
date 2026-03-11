import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib.lines import Line2D
from scipy.stats import t
from scipy.special import expit

# =========================
# Config
# =========================

INPUT_XLSX = "analysis_outputs.xlsx"   # produced by pipeline_analysis.py
OUT_DIR = "paper_figures_styles"

# x-axis direction requested by user: 0 dB (left) -> highest SNR (right)
SNR_SORT = "asc"   # "asc" or "desc"

# three variants requested by user
CI_STYLES = [
    "lines",      # lines only
    "errorbar",   # lines + vertical error bars
    "band",       # line + CI band (no visible edges)
]

# Typography: enlarge all labels/legends/ticks for readability.
# NOTE: keep the top-most figure title (suptitle) size unchanged.
FONT_TICK = 12
FONT_AXIS_LABEL = 14
FONT_SUBPLOT_TITLE = 13
FONT_LEGEND = 11.8
FONT_LEGEND_TITLE = 12
FONT_TRADEOFF_ANNOT = 10


# =========================
# Helpers
# =========================


def _snr_normalize_series(s: pd.Series) -> pd.Series:
    """Normalize SNR labels to a consistent string form (e.g., '70dB')."""
    s = s.astype("string").str.strip()
    s = s.str.replace(" ", "", regex=False)
    s = s.str.replace("DB", "dB", regex=False).str.replace("db", "dB", regex=False)

    # If numeric without 'dB', convert to '<int>dB'
    has_db = s.str.lower().str.contains("db", na=False)
    num = pd.to_numeric(s.where(~has_db), errors="coerce")
    m = (~has_db) & num.notna()
    s.loc[m] = num.loc[m].round().astype(int).astype(str) + "dB"

    return s.astype(str)


def snr_to_num(label: str) -> float:
    """Parse SNR label like '70dB', '+5dB', '-10dB', 'base' into a float for ordering."""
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
    """Return ordered unique SNR labels + tick labels without repeating 'dB'."""
    uniq = []
    seen = set()
    for x in labels:
        x = str(x)
        if x not in seen:
            seen.add(x)
            uniq.append(x)

    pairs = [(lab, snr_to_num(lab)) for lab in uniq]

    # sort by numeric value; unknowns at the end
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

    if "dataset" not in df.columns:
        if "folder" in df.columns:
            tok = df["folder"].astype(str).str.split("_").str[0].str.lower()
            df["dataset"] = tok.replace({"gta": "GTA-V", "ami": "AMI", "gcsc": "ASR-GCSC"}).fillna(tok)
        else:
            df["dataset"] = "DATA"

    if "SNR" in df.columns:
        df["SNR"] = _snr_normalize_series(df["SNR"])
    else:
        df["SNR"] = "unknown"

    df["SNR_num"] = df["SNR"].map(snr_to_num)

    if "RTF_raw" not in df.columns and {"total_time", "file_duration"}.issubset(df.columns):
        df["RTF_raw"] = df["total_time"] / df["file_duration"]

    return df


def mean_ci_t(x, alpha=0.05):
    """Two-sided t CI for the mean. Returns (mean, lo, hi). If n<2 -> (mean, nan, nan)."""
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


def summarize_with_ci(df, group_cols, y, space="raw"):
    rows = []
    for keys, sub in df.groupby(group_cols, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        m, lo, hi = mean_ci_t(sub[y].values)

        if space == "logit":
            m_raw = expit(m)
            lo_raw = expit(lo) if np.isfinite(lo) else np.nan
            hi_raw = expit(hi) if np.isfinite(hi) else np.nan
        elif space == "log":
            m_raw = float(np.exp(m))
            lo_raw = float(np.exp(lo)) if np.isfinite(lo) else np.nan
            hi_raw = float(np.exp(hi)) if np.isfinite(hi) else np.nan
        else:
            m_raw, lo_raw, hi_raw = m, lo, hi

        row = dict(zip(group_cols, keys))
        row.update(mean=m_raw, lo=lo_raw, hi=hi_raw, n=len(sub))
        rows.append(row)

    return pd.DataFrame(rows)


def set_common_x(ax, snr_order, tick_labels):
    x = np.arange(len(snr_order))
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, rotation=45, fontsize=FONT_TICK)
    ax.tick_params(axis="both", labelsize=FONT_TICK)
    ax.set_xlim(-0.2, len(snr_order) - 0.8)
    return x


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


def _baseline_snr_label(df_sub: pd.DataFrame) -> str:
    s = df_sub[["SNR", "SNR_num"]].dropna(subset=["SNR"]).copy()
    if s.empty:
        return "unknown"
    s = s.copy()
    s["SNR_num2"] = s["SNR_num"].where(np.isfinite(s["SNR_num"]) | np.isinf(s["SNR_num"]), -np.inf)
    idx = s["SNR_num2"].idxmax()
    return str(s.loc[idx, "SNR"])


def plot_lines_faceted(
    summ,
    dataset,
    ylab,
    title,
    out_png,
    out_pdf,
    ci_style="band",
    y_is_log=False,
    ylim=None,
):
    sub = summ[summ["dataset"] == dataset].copy()
    if sub.empty:
        return

    snr_order, tick_labels = snr_order_and_ticks(sub["SNR"].astype(str).unique().tolist())

    ns_levels = sorted(sub["NS_mod"].dropna().unique().tolist())
    stt_levels = sorted(sub["STT_mod"].dropna().unique().tolist())
    vad_levels = sorted(sub["VAD_mod"].dropna().unique().tolist())

    nrows = len(ns_levels)
    ncols = len(stt_levels)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.2 * ncols, 3.2 * nrows),
        sharex=True,
        sharey=True,
    )

    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])
    elif ncols == 1:
        axes = np.array([[a] for a in axes])

    for i, ns in enumerate(ns_levels):
        for j, stt in enumerate(stt_levels):
            ax = axes[i, j]
            set_common_x(ax, snr_order, tick_labels)

            cell = sub[(sub["NS_mod"] == ns) & (sub["STT_mod"] == stt)]
            for vad in vad_levels:
                d = cell[cell["VAD_mod"] == vad].copy()
                d["SNR"] = pd.Categorical(d["SNR"].astype(str), categories=snr_order, ordered=True)
                d = d.sort_values("SNR")
                if d.empty:
                    continue
                xv = d["SNR"].cat.codes.to_numpy(dtype=float)
                _plot_series(
                    ax,
                    xv,
                    mean=d["mean"].values,
                    lo=d["lo"].values,
                    hi=d["hi"].values,
                    label=vad,
                    ci_style=ci_style,
                )

            ax.set_title(f"NS={ns}, STT={stt}", fontsize=FONT_SUBPLOT_TITLE)
            ax.set_xlabel("SNR (dB)", fontsize=FONT_AXIS_LABEL)
            ax.set_ylabel(ylab, fontsize=FONT_AXIS_LABEL)
            if y_is_log:
                ax.set_yscale("log")
            if ylim is not None:
                ax.set_ylim(*ylim)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if labels:
        fig.legend(
            handles,
            labels,
            title="VAD",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965),
            ncol=len(labels),
            fontsize=FONT_LEGEND,
            title_fontsize=FONT_LEGEND_TITLE,
            frameon=True,
        )

    fig.suptitle(f"{title} — {dataset} ({ci_style})", y=0.995, fontsize=14)
    top_rect = 0.90 if labels else 0.93
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def pareto_front(df_points, x_col, y_col):
    pts = df_points.sort_values(x_col).reset_index(drop=True)
    best = np.inf
    keep = []
    for idx, row in pts.iterrows():
        y = row[y_col]
        if y < best:
            keep.append(idx)
            best = y
    return pts.loc[keep].copy()


def _tradeoff_points(df: pd.DataFrame, dataset: str) -> tuple[str, pd.DataFrame]:
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return "unknown", pd.DataFrame()

    baseline_snr = _baseline_snr_label(sub)
    sub2 = sub[sub["SNR"].astype(str) != baseline_snr].copy()
    if sub2.empty:
        sub2 = sub.copy()

    agg = (
        sub2.groupby(["NS_mod", "VAD_mod", "STT_mod"], observed=True)
        .agg(WER=("WER", "mean"), RTF=("RTF_raw", "mean"))
        .reset_index()
    )
    agg["pipe"] = "NS=" + agg["NS_mod"] + " | VAD=" + agg["VAD_mod"] + " | ASR=" + agg["STT_mod"]
    return baseline_snr, agg


def _make_marker_map(keys: list[tuple[str, str, str]]):
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "H", "p", "8", "d"]
    m = {}
    for i, k in enumerate(keys):
        m[k] = markers[i % len(markers)]
    return m


def plot_tradeoff_all_datasets(
    tradeoff_cache: dict[str, tuple[str, pd.DataFrame]],
    out_png: str,
    out_pdf: str,
    rtf_xlim=None,
):
    """Trade-off: all datasets on one plot; dataset colors fixed; points colored by dataset; unique marker per (NS,VAD,ASR)."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    # --- FIXED COLORS FOR DATASETS (EDIT HERE IF YOU WANT OTHER COLORS) ---
    dataset_color = {
        "AMI": "C0",
        "ASR-GCSC": "C1",
        "GTA-V": "C2",
    }

    # Collect global ASR + pipeline keys (NS,VAD,ASR)
    all_asr = []
    all_pipe_keys = []
    for ds, (_baseline_snr, agg) in tradeoff_cache.items():
        if agg is None or agg.empty:
            continue
        all_asr.extend(agg["STT_mod"].dropna().astype(str).unique().tolist())
        all_pipe_keys.extend(list({(str(r["NS_mod"]), str(r["VAD_mod"]), str(r["STT_mod"])) for _, r in agg.iterrows()}))

    asr_levels = sorted(list(dict.fromkeys(all_asr)))
    pipe_keys = sorted(list(dict.fromkeys(all_pipe_keys)))

    marker_map = _make_marker_map(pipe_keys)

    # (kept, but no longer used for point colors)
    prop_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not prop_colors:
        prop_colors = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]
    asr_color = {a: prop_colors[i % len(prop_colors)] for i, a in enumerate(asr_levels)}

    # Legend handles (single legend)
    legend_handles = []
    legend_labels = []

    def _section(title: str):
        legend_handles.append(Line2D([], [], linestyle="None", marker=None, color="none"))
        legend_labels.append(title)

    # Plot per-dataset
    dataset_line_handles = []
    dataset_line_labels = []

    for dataset, (_baseline_snr, agg) in tradeoff_cache.items():
        if agg is None or agg.empty:
            continue

        front = pareto_front(agg, "RTF", "WER")

        # dataset Pareto line + point color fixed by dataset name
        ds_color = dataset_color.get(dataset, "black")

        ax.plot(front["RTF"].values, front["WER"].values, linewidth=2.0, color=ds_color)
        dataset_line_handles.append(Line2D([0], [0], color=ds_color, lw=2.0))
        dataset_line_labels.append(dataset)

        # scatter all points: marker encodes full pipeline (NS,VAD,ASR), color encodes DATASET
        for _, r in agg.iterrows():
            ns = str(r["NS_mod"])
            vad = str(r["VAD_mod"])
            asr = str(r["STT_mod"])
            mk = marker_map.get((ns, vad, asr), "o")
            ax.scatter(
                [float(r["RTF"])],
                [float(r["WER"])],
                s=55,
                alpha=0.85,
                marker=mk,
                color=ds_color,
                edgecolors="none",
            )

    if rtf_xlim is not None:
        ax.set_xlim(*rtf_xlim)

    ax.set_xlabel("RTF (mean over SNR≠baseline)", fontsize=FONT_AXIS_LABEL)
    ax.set_ylabel("WER (mean over SNR≠baseline)", fontsize=FONT_AXIS_LABEL)
    ax.set_title("Accuracy–Efficiency trade-off (Pareto front) — all datasets")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.tick_params(axis="both", labelsize=FONT_TICK)

    # Build single combined legend (upper right)
    if dataset_line_handles:
        _section("Dataset")
        legend_handles.extend(dataset_line_handles)
        legend_labels.extend(dataset_line_labels)

    # Remove ASR (color) section because color now encodes dataset

    if pipe_keys:
        _section("Pipeline (marker)")
        for (ns, vad, asr) in pipe_keys:
            mk = marker_map.get((ns, vad, asr), "o")
            legend_handles.append(
                Line2D([0], [0], marker=mk, linestyle="None", color="black", markersize=7)
            )

            ns_short = ns.lower().replace("deepfilternet", "dfn")
            vad_short = vad.lower().replace("deepfilternet", "dfn")
            asr_short = asr.lower().replace("deepfilternet", "dfn")
            legend_labels.append(f"{ns_short}_{vad_short}_{asr_short}")

    ax.legend(
        legend_handles,
        legend_labels,
        loc="upper right",
        fontsize=FONT_LEGEND,
        frameon=True,
        handlelength=2.0,
        labelspacing=0.5,
        framealpha=0.4,
        borderpad=0.6,
    )

    fig.tight_layout()

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def export_baseline_table(df, dataset, out_tex, out_csv):
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return None

    baseline_snr = _baseline_snr_label(sub)
    sub = sub[sub["SNR"].astype(str) == baseline_snr].copy()

    tab = (
        sub.groupby(["NS_mod", "VAD_mod", "STT_mod"], observed=True)
        .agg(
            WER_mean=("WER", "mean"),
            WER_std=("WER", "std"),
            RTF_mean=("RTF_raw", "mean"),
            RTF_std=("RTF_raw", "std"),
            n=("WER", "size"),
        )
        .reset_index()
        .sort_values(["WER_mean", "RTF_mean"])
    )

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_csv, index=False)

    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tab.to_latex(index=False, float_format="%.4f"))

    return tab


def export_effect_sizes(xlsx, dataset, out_csv):
    effects = []
    for dv in ["WER", "RTF"]:
        sheet = f"{dv}_anova_{dataset}"
        try:
            a = pd.read_excel(xlsx, sheet_name=sheet)
        except Exception:
            continue
        a = a.copy()
        a = a[~a["term"].isin(["Intercept", "Residual"])].copy()
        a = a[["term", "df", "F", "PR(>F)", "partial_eta2"]].copy()
        a.insert(0, "DV", dv)
        effects.append(a)
    if not effects:
        return None
    out = pd.concat(effects, ignore_index=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def main():
    Path(OUT_DIR).mkdir(exist_ok=True, parents=True)
    df = read_data(INPUT_XLSX)

    datasets = sorted(df["dataset"].dropna().unique().tolist())
    tradeoff_cache: dict[str, tuple[str, pd.DataFrame]] = {}
    rtf_vals = []
    for ds in datasets:
        baseline_snr, agg = _tradeoff_points(df, ds)
        tradeoff_cache[ds] = (baseline_snr, agg)
        if agg is not None and not agg.empty:
            rtf_vals.append(agg["RTF"].to_numpy(dtype=float))

    rtf_xlim = None
    if rtf_vals:
        all_rtf = np.concatenate(rtf_vals)
        all_rtf = all_rtf[np.isfinite(all_rtf)]
        if all_rtf.size:
            rmin = float(np.min(all_rtf))
            rmax = float(np.max(all_rtf))
            span = rmax - rmin
            pad = 0.03 * span if span > 0 else (0.05 * abs(rmax) if rmax != 0 else 1.0)
            rtf_xlim = (max(0.0, rmin - pad), rmax + pad)

    wer_summ = summarize_with_ci(
        df,
        group_cols=["dataset", "SNR", "NS_mod", "STT_mod", "VAD_mod"],
        y="WER_logit",
        space="logit",
    )
    rtf_summ = summarize_with_ci(
        df,
        group_cols=["dataset", "SNR", "NS_mod", "STT_mod", "VAD_mod"],
        y="RTF_log",
        space="log",
    )

    plot_tradeoff_all_datasets(
        tradeoff_cache,
        out_png=os.path.join(OUT_DIR, "fig_tradeoff_ALL.png"),
        out_pdf=os.path.join(OUT_DIR, "fig_tradeoff_ALL.pdf"),
        rtf_xlim=rtf_xlim,
    )

    for dataset in datasets:
        export_baseline_table(
            df,
            dataset=dataset,
            out_tex=os.path.join(OUT_DIR, f"tab_baseline_{dataset}.tex"),
            out_csv=os.path.join(OUT_DIR, f"tab_baseline_{dataset}.csv"),
        )

        export_effect_sizes(
            INPUT_XLSX,
            dataset=dataset,
            out_csv=os.path.join(OUT_DIR, f"tab_effect_sizes_{dataset}.csv"),
        )

        for ci_style in CI_STYLES:
            style_dir = os.path.join(OUT_DIR, f"ci_{ci_style}")
            Path(style_dir).mkdir(parents=True, exist_ok=True)

            plot_lines_faceted(
                wer_summ,
                dataset=dataset,
                ylab="WER (mean)" if ci_style == "lines" else "WER (mean, 95% CI)",
                title="WER vs SNR",
                out_png=os.path.join(style_dir, f"fig_WER_vs_SNR_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_WER_vs_SNR_{dataset}_{ci_style}.pdf"),
                ci_style=ci_style,
                y_is_log=False,
                ylim=(0, 1),
            )

            plot_lines_faceted(
                rtf_summ,
                dataset=dataset,
                ylab="RTF (mean)" if ci_style == "lines" else "RTF (mean, 95% CI)",
                title="RTF vs SNR",
                out_png=os.path.join(style_dir, f"fig_RTF_vs_SNR_{dataset}_{ci_style}.png"),
                out_pdf=os.path.join(style_dir, f"fig_RTF_vs_SNR_{dataset}_{ci_style}.pdf"),
                ci_style=ci_style,
                y_is_log=True,
                ylim=None,
            )

    print(f"Done. Files are in: {OUT_DIR}")


if __name__ == "__main__":
    main()