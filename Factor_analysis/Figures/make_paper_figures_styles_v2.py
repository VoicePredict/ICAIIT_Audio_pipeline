import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
            # format as int if it is integer-like
            if abs(num - round(num)) < 1e-9:
                tick_labels.append(str(int(round(num))))
            else:
                tick_labels.append(str(num))
        else:
            # fallback
            tick_labels.append(lab.replace("dB", ""))

    return order, tick_labels


def read_data(xlsx=INPUT_XLSX):
    df = pd.read_excel(xlsx, sheet_name="DATA_used_for_models")

    # dataset is required by plotting scripts; infer if missing
    if "dataset" not in df.columns:
        if "folder" in df.columns:
            tok = df["folder"].astype(str).str.split("_").str[0].str.lower()
            df["dataset"] = tok.replace({"gta": "GTA-V", "ami": "AMI", "gcsc": "ASR-GCSC"}).fillna(tok)
        else:
            df["dataset"] = "DATA"

    # normalize SNR labels; keep original label text (e.g., '70dB')
    if "SNR" in df.columns:
        df["SNR"] = _snr_normalize_series(df["SNR"])
    else:
        df["SNR"] = "unknown"

    # numeric helper (used for picking dataset baseline)
    df["SNR_num"] = df["SNR"].map(snr_to_num)

    # ensure we have precise RTF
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
    """
    space:
      - "raw": mean+CI on y itself
      - "logit": y is logit(WER); back-transform with expit
      - "log": y is log(RTF); back-transform with exp
    """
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
    ax.set_xticklabels(tick_labels, rotation=45)
    ax.set_xlim(-0.2, len(snr_order) - 0.8)
    return x


def _plot_series(ax, xv, mean, lo, hi, label, ci_style):
    """Plot one line (one VAD) with a given CI visualization style."""
    mean = np.asarray(mean, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)

    # fallback: if CI missing, make it zero-width so errorbars/bands do not crash
    lo2 = np.where(np.isfinite(lo), lo, mean)
    hi2 = np.where(np.isfinite(hi), hi, mean)

    if ci_style == "lines":
        ax.plot(xv, mean, marker="o", label=label)
        return

    # Always plot the line (single legend entry)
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
    """Pick baseline SNR as the maximum numeric SNR in this dataset (or 'base' if present)."""
    s = df_sub[["SNR", "SNR_num"]].dropna(subset=["SNR"]).copy()
    if s.empty:
        return "unknown"
    # choose row with max SNR_num (inf for 'base')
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
    """
    Facet: rows = NS_mod, cols = STT_mod. Lines = VAD_mod.
    Expects 'summ' to have cols:
      dataset, SNR, NS_mod, STT_mod, VAD_mod, mean, lo, hi
    """
    sub = summ[summ["dataset"] == dataset].copy()
    if sub.empty:
        return

    # build dataset-specific SNR order (only those present)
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

            ax.set_title(f"NS={ns}, STT={stt}")
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(ylab)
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
            bbox_to_anchor=(0.5, 1.04),
            ncol=len(labels),
            fontsize=10,
            title_fontsize=11,
            frameon=True,
        )

    fig.suptitle(f"{title} — {dataset} ({ci_style})", y=1.11, fontsize=14)

    # leave room for suptitle + legend
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def pareto_front(df_points, x_col, y_col):
    """Minimization Pareto front for (x_col, y_col). Returns subset indices in front order (x increasing)."""
    pts = df_points.sort_values(x_col).reset_index(drop=True)
    best = np.inf
    keep = []
    for idx, row in pts.iterrows():
        y = row[y_col]
        if y < best:
            keep.append(idx)
            best = y
    return pts.loc[keep].copy()


def plot_tradeoff(df, dataset, out_png, out_pdf):
    """Scatter WER vs RTF (averaged across SNR excluding baseline), points are pipeline combos."""
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return

    baseline_snr = _baseline_snr_label(sub)
    sub2 = sub[sub["SNR"].astype(str) != baseline_snr].copy()
    if sub2.empty:
        sub2 = sub.copy()

    agg = (
        sub2.groupby(["NS_mod", "VAD_mod", "STT_mod"], observed=True)
        .agg(WER=("WER", "mean"), RTF=("RTF_raw", "mean"))
        .reset_index()
    )
    agg["pipe"] = "NS=" + agg["NS_mod"] + " | VAD=" + agg["VAD_mod"] + " | STT=" + agg["STT_mod"]

    fig, ax = plt.subplots(figsize=(7.0, 5.5))

    for stt, g1 in agg.groupby("STT_mod"):
        ax.scatter(g1["RTF"], g1["WER"], label=f"STT={stt}", s=55, alpha=0.85)

    front = pareto_front(agg, "RTF", "WER")
    ax.plot(front["RTF"].values, front["WER"].values, linewidth=2.0)

    for _, r in front.iterrows():
        ax.annotate(r["pipe"], (r["RTF"], r["WER"]), textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax.set_xlabel(f"RTF (mean over SNR≠{baseline_snr})")
    ax.set_ylabel(f"WER (mean over SNR≠{baseline_snr})")
    ax.set_title(f"Accuracy–Efficiency trade-off (Pareto front) — {dataset}")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend()
    fig.tight_layout()

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def export_baseline_table(df, dataset, out_tex, out_csv):
    """Baseline table at dataset baseline SNR (max numeric SNR): mean WER and mean RTF for all pipelines."""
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
    """Extract partial eta^2 for main effects from ANOVA sheets if present."""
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

    # Summaries for line plots (CI in transformed space for valid bounds)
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

    for dataset in sorted(df["dataset"].unique()):
        # non-CI plots (tradeoff + tables) are generated once per dataset
        plot_tradeoff(
            df,
            dataset=dataset,
            out_png=os.path.join(OUT_DIR, f"fig_tradeoff_{dataset}.png"),
            out_pdf=os.path.join(OUT_DIR, f"fig_tradeoff_{dataset}.pdf"),
        )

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

        # CI-visualizations: generate three variants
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
