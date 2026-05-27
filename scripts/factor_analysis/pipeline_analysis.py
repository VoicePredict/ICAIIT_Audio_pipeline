#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Factor analysis for pipeline summary CSV files and legacy benchmark workbooks.

The preferred input is one or more `*_summary.csv` files produced by
`scripts/sum_report.py`. The script also keeps compatibility with the older
Excel benchmark format used by the original factor-analysis workflow.

Outputs:
- analysis workbook, when an Excel writer engine is available;
- CSV fallback tables if Excel writing is not available;
- one markdown insight card per dataset and metric (WER, RTF).
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import chi2
from statsmodels.stats.anova import anova_lm


# -------------------------
# CONFIG
# -------------------------
# Main expected input. These are CSV files produced by scripts/sum_report.py,
# for example: gcsc_summary.csv, ami_summary.csv, gta_summary.csv.
DEFAULT_SUMMARY_GLOB = "*_summary.csv"

# Legacy Excel input is still supported only when a workbook is passed explicitly
# on the command line. Do not put *_article_results.xlsx here; there is no default
# Excel fallback because the current project workflow uses *_summary.csv.

INPUT_SHEET = "Benchmark"
OUT_XLSX = "analysis_outputs.xlsx"

DATASET_MAP = {
    "gta": "GTA-V",
    "ami": "AMI",
    "gcsc": "ASR-GCSC",
}

SNR_ORDER = "desc"           # "desc" | "asc" | "base_then_desc" | "base_then_asc" | "asc_then_base"
EPS_WER = 1e-4               # for logit transform

SUMMARY_REQUIRED_COLUMNS = {
    "audio",
    "audio_in_s",
    "denoise",
    "snr_db",
    "stt",
    "vad",
    "wer",
}


# -------------------------
# INPUT RESOLUTION
# -------------------------
def resolve_input_paths(raw_inputs: Iterable[str] | None) -> list[Path]:
    tokens = list(raw_inputs or [])
    paths: list[Path] = []

    if not tokens:
        summaries = sorted(Path.cwd().glob(DEFAULT_SUMMARY_GLOB))
        if summaries:
            return summaries

        raise SystemExit(
            "No inputs provided. Pass one or more *_summary.csv files, a directory, "
            "or place *_summary.csv in the current directory."
        )

    for token in tokens:
        matches = [Path(p) for p in glob.glob(token)]
        if not matches:
            matches = [Path(token)]

        for path in matches:
            if path.is_dir():
                paths.extend(sorted(path.glob(DEFAULT_SUMMARY_GLOB)))
            else:
                paths.append(path)

    unique: list[Path] = []
    seen = set()
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved not in seen:
            if not resolved.exists():
                raise SystemExit(f"Input not found: {path}")
            unique.append(resolved)
            seen.add(resolved)

    if not unique:
        raise SystemExit("No input files resolved.")

    return unique


def infer_dataset_from_path(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_summary"):
        stem = stem[: -len("_summary")]
    if stem.endswith("-summary"):
        stem = stem[: -len("-summary")]
    return stem or path.stem


def _numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _string_series(df: pd.DataFrame, col: str, default: str = "") -> pd.Series:
    if col in df.columns:
        return df[col].astype("string")
    return pd.Series(default, index=df.index, dtype="string")


def _format_snr_label(value) -> str:
    if pd.isna(value):
        return "base"

    text = str(value).strip()
    if not text:
        return "base"

    lower = text.lower()
    if lower in {"base", "baseline", "clean", "none"}:
        return "base"

    cleaned = lower.replace("db", "").replace("+", "").strip()
    try:
        num = float(cleaned)
    except Exception:
        return text.replace("DB", "dB").replace("db", "dB")

    if num.is_integer():
        return f"{int(num)}dB"
    return f"{num:g}dB"


def load_summary_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    missing = sorted(SUMMARY_REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise SystemExit(f"{path} is missing required summary columns: {', '.join(missing)}")

    dataset_fallback = infer_dataset_from_path(path)
    dataset = _string_series(df, "dataset", dataset_fallback).fillna(dataset_fallback)
    dataset = dataset.replace({"": dataset_fallback})

    audio = _string_series(df, "audio")
    audio_id = audio.map(lambda x: Path(str(x)).name)

    file_duration = _numeric_series(df, "audio_in_s")
    pipeline_time_s = _numeric_series(df, "pipeline_time_s")
    pipeline_time_ms = _numeric_series(df, "pipeline_time_ms")
    total_time = pipeline_time_s.where(np.isfinite(pipeline_time_s), pipeline_time_ms / 1000.0)

    t_total_ms = _numeric_series(df, "t_total_ms")
    total_time = total_time.where(np.isfinite(total_time), t_total_ms / 1000.0)

    rtf_given = _numeric_series(df, "rtf")
    rtf = total_time / file_duration
    rtf = rtf.where(np.isfinite(rtf) & (rtf > 0), rtf_given)

    out = pd.DataFrame(
        {
            "dataset": dataset.astype("string"),
            "source_report": str(path),
            "data": audio_id.astype("string"),
            "audio": audio.astype("string"),
            "NS_mod": _string_series(df, "denoise", "none").fillna("none"),
            "VAD_mod": _string_series(df, "vad", "none").fillna("none"),
            "STT_mod": _string_series(df, "stt", "none").fillna("none"),
            "SNR": _string_series(df, "snr_db").map(_format_snr_label),
            "WER": _numeric_series(df, "wer"),
            "total_time": total_time,
            "file_duration": file_duration,
            "RTF": rtf,
        }
    )

    optional_passthrough = [
        "ref_words",
        "hits",
        "deletions",
        "substitutions",
        "insertions",
        "hyp_words",
        "language",
        "noise_wav",
        "out",
        "ref",
        "report_path",
        "task",
        "use_oracle_vad",
        "vad_gap_s",
        "vad_segments_n",
        "vad_threshold",
        "webrtc_aggressiveness",
        "webrtc_hangover_ms",
        "webrtc_speech_ratio",
        "experimental",
        "measured_active_snr_db",
        "stt_compute_type",
        "stt_device",
        "stt_model",
        "target_sr",
        "vad_device",
        "vad_name_debug",
    ]
    for col in optional_passthrough:
        if col in df.columns and col not in out.columns:
            out[col] = df[col]

    return out


def load_legacy_excel(path: Path, sheet=INPUT_SHEET, dataset_map=None) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]

    if "dataset" not in df.columns:
        if "folder" in df.columns:
            token = df["folder"].astype("string").str.split("_").str[0].str.lower()
            if dataset_map:
                mp = {k.lower(): v for k, v in dataset_map.items()}
                df["dataset"] = token.map(mp).fillna(token.str.upper())
            else:
                df["dataset"] = token.str.upper()
        else:
            df["dataset"] = path.stem

    if "source_report" not in df.columns:
        df["source_report"] = str(path)

    return df


def load_inputs(paths: Iterable[Path], sheet=INPUT_SHEET, dataset_map=None) -> pd.DataFrame:
    frames = []
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            frames.append(load_summary_csv(path))
        elif suffix in {".xlsx", ".xls"}:
            frames.append(load_legacy_excel(path, sheet=sheet, dataset_map=dataset_map))
        else:
            raise SystemExit(f"Unsupported input type: {path}")

    return pd.concat(frames, ignore_index=True)


# Backward-compatible name used in older notes.
def load_benchmarks(paths, sheet=INPUT_SHEET, dataset_map=None) -> pd.DataFrame:
    if isinstance(paths, (str, Path)):
        paths = [Path(paths)]
    return load_inputs([Path(p) for p in paths], sheet=sheet, dataset_map=dataset_map)


# -------------------------
# LOADING + PREP
# -------------------------
def _to_cat_factor(s: pd.Series, none_label="none") -> pd.Series:
    s = s.astype("string").fillna(none_label).str.strip().replace({"": none_label})
    return s.astype("category")


def add_factors(
    df: pd.DataFrame,
    ns_col="NS_mod",
    vad_col="VAD_mod",
    stt_col="STT_mod",
    file_col="data",
) -> pd.DataFrame:
    df = df.copy()

    rename_map = {}
    if ns_col not in df.columns and "denoise" in df.columns:
        rename_map["denoise"] = ns_col
    if vad_col not in df.columns and "vad" in df.columns:
        rename_map["vad"] = vad_col
    if stt_col not in df.columns and "stt" in df.columns:
        rename_map["stt"] = stt_col
    if file_col not in df.columns and "audio" in df.columns:
        df[file_col] = df["audio"].astype("string").map(lambda x: Path(str(x)).name)
    if rename_map:
        df = df.rename(columns=rename_map)

    for col in [ns_col, vad_col, stt_col]:
        if col not in df.columns:
            df[col] = "none"
        df[col] = _to_cat_factor(df[col], none_label="none")

    if file_col not in df.columns:
        raise SystemExit(f"Input is missing audio/file identifier column: {file_col}")

    df[file_col] = df[file_col].astype("string")
    df["dataset"] = df["dataset"].astype("string").astype("category")
    return df


def add_snr(
    df: pd.DataFrame,
    folder_col="folder",
    snr_col="SNR",
    base_label="base",
    order=SNR_ORDER,
) -> pd.DataFrame:
    df = df.copy()

    if snr_col in df.columns:
        s = df[snr_col].astype("string").str.strip().replace({"baseline": base_label})
        s = s.str.replace(" ", "", regex=False)
        s = s.str.replace("DB", "dB", regex=False).str.replace("db", "dB", regex=False)
        s = s.where(~s.str.lower().eq(base_label), base_label)
        df[snr_col] = s.astype("string")
    elif "snr_db" in df.columns:
        df[snr_col] = pd.to_numeric(df["snr_db"], errors="coerce").map(_format_snr_label).astype("string")
    else:
        folder = df[folder_col].astype("string").str.lower()
        raw = folder.str.extract(r"snr([+-]?\d+)db", expand=False)
        df[snr_col] = raw.map(lambda x: f"{x}dB" if pd.notna(x) else pd.NA).astype("string")

    s = df[snr_col].astype("string")
    s_lower = s.str.lower().str.strip()

    def snr_to_num(label: str) -> float:
        if label is None:
            return np.nan
        lab = str(label).strip()
        if lab.lower() == base_label:
            if order == "asc_then_base":
                return np.inf
            if order in {"asc", "base_then_asc"}:
                return -np.inf
            return np.inf
        lab2 = lab.lower().replace("db", "").replace("+", "").strip()
        try:
            return float(lab2)
        except Exception:
            return np.nan

    levels = (
        pd.DataFrame({"SNR": s})
        .dropna()
        .drop_duplicates()
        .assign(SNR_num=lambda d: d["SNR"].map(snr_to_num))
    )

    ascending = order in {"asc", "base_then_asc", "asc_then_base"}
    levels_sorted = levels.sort_values(
        ["SNR_num", "SNR"],
        ascending=[ascending, True],
        na_position="last",
    )

    cats = levels_sorted["SNR"].tolist()
    if order == "asc_then_base" and (s_lower == base_label).any():
        cats = [c for c in cats if str(c).lower() != base_label] + [base_label]

    df[snr_col] = pd.Categorical(s, categories=cats, ordered=True)
    return df


def add_metrics(
    df: pd.DataFrame,
    wer_col="WER",
    total_time_col="total_time",
    dur_col="file_duration",
    rtf_col="RTF",
) -> pd.DataFrame:
    df = df.copy()

    if wer_col not in df.columns and "wer" in df.columns:
        df[wer_col] = df["wer"]
    if dur_col not in df.columns and "audio_in_s" in df.columns:
        df[dur_col] = df["audio_in_s"]
    if total_time_col not in df.columns and "pipeline_time_ms" in df.columns:
        df[total_time_col] = pd.to_numeric(df["pipeline_time_ms"], errors="coerce") / 1000.0

    df[wer_col] = pd.to_numeric(df.get(wer_col, np.nan), errors="coerce")
    df["WER_missing"] = df[wer_col].isna()
    df[wer_col] = df[wer_col].fillna(1.0)

    total = _numeric_series(df, total_time_col)
    dur = _numeric_series(df, dur_col)
    rtf_raw = total / dur

    rtf_given = _numeric_series(df, rtf_col)
    ok = np.isfinite(rtf_raw) & (rtf_raw > 0)
    rtf_raw = rtf_raw.where(ok, rtf_given)

    df["RTF_missing"] = ~(np.isfinite(rtf_raw) & (rtf_raw > 0))
    df["RTF_raw"] = rtf_raw.where(np.isfinite(rtf_raw) & (rtf_raw > 0), 999.0)

    return df


def add_ids_and_transforms(
    df: pd.DataFrame,
    ns_col="NS_mod",
    vad_col="VAD_mod",
    stt_col="STT_mod",
    file_col="data",
    eps_wer=EPS_WER,
) -> pd.DataFrame:
    df = df.copy()

    df["pipe"] = (
        "NS=" + df[ns_col].astype("string")
        + " | VAD=" + df[vad_col].astype("string")
        + " | STT=" + df[stt_col].astype("string")
    )

    df["_gid"] = (df["dataset"].astype("string") + "::" + df[file_col].astype("string")).astype("category")

    wer = df["WER"].astype(float).clip(eps_wer, 1 - eps_wer)
    df["WER_logit"] = np.log(wer / (1 - wer))

    rtf = df["RTF_raw"].astype(float).clip(1e-12, None)
    df["RTF_log"] = np.log(rtf)

    return df


def prune_unused_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].cat.remove_unused_categories()
    return df


def _nlevels(df: pd.DataFrame, col: str) -> int:
    if col not in df.columns:
        return 0
    return int(df[col].nunique(dropna=True))


def _factor_terms(df: pd.DataFrame, factors: Iterable[str]) -> list[str]:
    return [f"C({c}, Sum)" for c in factors if _nlevels(df, c) > 1]


def _mixed_terms(df: pd.DataFrame, factors: Iterable[str]) -> list[str]:
    return [f"C({c})" for c in factors if _nlevels(df, c) > 1]


def _join_terms(terms: list[str], sep: str = " + ") -> str:
    return sep.join(terms) if terms else "1"


# -------------------------
# DESCRIPTIVE (ALL COMBOS)
# -------------------------
def cell_stats(
    df: pd.DataFrame,
    dv: str,
    by=("dataset", "SNR", "NS_mod", "VAD_mod", "STT_mod"),
    file_col="data",
) -> pd.DataFrame:
    g = df.groupby(list(by), dropna=False, observed=True)
    out = g.agg(
        mean=(dv, "mean"),
        std=(dv, "std"),
        median=(dv, "median"),
        n_rows=(dv, "size"),
        n_files=(file_col, "nunique"),
    ).reset_index()
    return out.sort_values(list(by))


# -------------------------
# BLOCKED ANOVA (per dataset)
# -------------------------
def fit_blocked_anova(
    df: pd.DataFrame,
    dv: str,
    factors=("SNR", "NS_mod", "VAD_mod", "STT_mod"),
    block="data",
    typ=3,
) -> pd.DataFrame:
    active_terms = _factor_terms(df, factors)
    rhs = _join_terms(active_terms, sep=" * ")
    if _nlevels(df, block) > 1:
        rhs = f"{rhs} + C({block}, Sum)" if rhs != "1" else f"C({block}, Sum)"
    formula = f"{dv} ~ {rhs}"

    model = smf.ols(formula, data=df).fit()
    a = anova_lm(model, typ=typ)

    out = a.reset_index().rename(columns={"index": "term"})
    if "Residual" in a.index:
        ss_err = a.loc["Residual", "sum_sq"]
        out["partial_eta2"] = out["sum_sq"] / (out["sum_sq"] + ss_err)
    else:
        out["partial_eta2"] = np.nan

    out.insert(0, "formula", formula)
    return out


# -------------------------
# MixedLM (optional, transformed DV)
# -------------------------
def mixedlm_fixed_table(fit) -> pd.DataFrame:
    names = list(getattr(fit.model, "exog_names", []))
    fe = np.asarray(fit.fe_params).reshape(-1)
    se = np.asarray(fit.bse_fe).reshape(-1)
    z = fe / se
    p = chi2.sf(z ** 2, df=1)
    return pd.DataFrame({"term": names, "coef": fe, "se": se, "z": z, "p_value": p}).sort_values("p_value")


def mixedlm_var_table(fit) -> pd.DataFrame:
    re_var = float(np.asarray(fit.cov_re)[0, 0])
    return pd.DataFrame(
        {
            "random_intercept_var": [re_var],
            "residual_var(scale)": [float(getattr(fit, "scale", np.nan))],
            "llf": [float(getattr(fit, "llf", np.nan))],
            "aic": [float(getattr(fit, "aic", np.nan))],
            "bic": [float(getattr(fit, "bic", np.nan))],
            "df_modelwc": [float(getattr(fit, "df_modelwc", np.nan))],
        }
    )


def _mixedlm_ok(fit, min_re_var=1e-12) -> bool:
    re_var = float(np.asarray(fit.cov_re)[0, 0])
    llf = float(getattr(fit, "llf", np.nan))
    return np.isfinite(llf) and (re_var > min_re_var)


def fit_mixedlm(df: pd.DataFrame, dv: str, kind: str, group="_gid", include_dataset=False):
    ns, vad, stt, snr = "NS_mod", "VAD_mod", "STT_mod", "SNR"

    if _nlevels(df, group) < 2:
        raise RuntimeError("MixedLM needs at least two groups/audio files.")

    snr_terms = _mixed_terms(df, [snr])
    pipe_terms = _mixed_terms(df, [ns, vad, stt])
    all_terms = _mixed_terms(df, [snr, ns, vad, stt])

    formulas: list[str] = []
    if kind.upper() == "WER":
        if all_terms:
            formulas.append(f"{dv} ~ {_join_terms(all_terms, sep=' * ')}")
        if snr_terms or pipe_terms:
            rhs_parts = []
            if snr_terms:
                rhs_parts.append(_join_terms(snr_terms))
            if pipe_terms:
                rhs_parts.append(_join_terms(pipe_terms, sep=" * "))
            formulas.append(f"{dv} ~ {_join_terms(rhs_parts)}")
        formulas.append(f"{dv} ~ {_join_terms(all_terms)}")
    else:
        rhs_parts = []
        if snr_terms:
            rhs_parts.append(_join_terms(snr_terms))
        if pipe_terms:
            rhs_parts.append(_join_terms(pipe_terms, sep=" * "))
        formulas.append(f"{dv} ~ {_join_terms(rhs_parts)}")
        formulas.append(f"{dv} ~ {_join_terms(all_terms)}")
        formulas.append(f"{dv} ~ {_join_terms(pipe_terms)}")

    if include_dataset and _nlevels(df, "dataset") > 1:
        formulas = [f.replace("~", "~ C(dataset) +", 1) for f in formulas]

    seen = set()
    formulas = [f for f in formulas if not (f in seen or seen.add(f))]

    last_err = None
    for f in formulas:
        try:
            md = smf.mixedlm(f, data=df, groups=df[group])
            fit = md.fit(reml=False, method="lbfgs", maxiter=2000, disp=False)
            return fit, f
        except Exception as e:
            last_err = e

    raise RuntimeError(f"MixedLM failed. Last error: {repr(last_err)}")


def icc_from_null(df: pd.DataFrame, dv: str, group="_gid", include_dataset=False) -> pd.DataFrame:
    if _nlevels(df, group) < 2:
        raise RuntimeError("ICC needs at least two groups/audio files.")

    rhs_terms = _mixed_terms(df, ["SNR"])
    f = f"{dv} ~ {_join_terms(rhs_terms)}"
    if include_dataset and _nlevels(df, "dataset") > 1:
        f = f.replace("~", "~ C(dataset) +", 1)

    md = smf.mixedlm(f, data=df, groups=df[group])
    fit = md.fit(reml=False, method="lbfgs", maxiter=2000, disp=False)

    var_between = float(np.asarray(fit.cov_re)[0, 0])
    var_within = float(getattr(fit, "scale", np.nan))
    icc = var_between / (var_between + var_within) if (var_between + var_within) > 0 else np.nan

    return pd.DataFrame(
        {
            "null_formula": [f],
            "var_between_files": [var_between],
            "var_within": [var_within],
            "ICC": [icc],
        }
    )


def predicted_means_from_mixedlm(df_fit: pd.DataFrame, fit, dv_kind: str) -> dict[str, pd.DataFrame]:
    combos = df_fit[["NS_mod", "VAD_mod", "STT_mod"]].drop_duplicates().sort_values(["NS_mod", "VAD_mod", "STT_mod"])
    snr_levels = list(df_fit["SNR"].cat.categories)
    grid = combos.assign(_tmp=1).merge(pd.DataFrame({"SNR": snr_levels, "_tmp": 1}), on="_tmp").drop(columns="_tmp")

    for c in ["NS_mod", "VAD_mod", "STT_mod", "SNR"]:
        grid[c] = pd.Categorical(grid[c].astype("string"), categories=df_fit[c].cat.categories, ordered=True)

    di = fit.model.data.design_info
    X = patsy.build_design_matrices([di], grid, return_type="dataframe")[0]
    exog_names = list(getattr(fit.model, "exog_names", X.columns.tolist()))
    X = X.reindex(columns=exog_names, fill_value=0.0)

    fe = np.asarray(fit.fe_params).reshape(-1)
    pred_lin = X.to_numpy() @ fe

    k = len(fe)
    cov = np.asarray(fit.cov_params())[:k, :k]
    se = np.sqrt(np.einsum("ij,jk,ik->i", X.to_numpy(), cov, X.to_numpy()))
    z = 1.959963984540054
    lo_lin = pred_lin - z * se
    hi_lin = pred_lin + z * se

    if dv_kind.upper() == "WER":
        pred = expit(pred_lin)
        lo = expit(lo_lin)
        hi = expit(hi_lin)
    else:
        pred = np.exp(pred_lin)
        lo = np.exp(lo_lin)
        hi = np.exp(hi_lin)

    grid["combo"] = (
        "NS=" + grid["NS_mod"].astype("string")
        + " | VAD=" + grid["VAD_mod"].astype("string")
        + " | STT=" + grid["STT_mod"].astype("string")
    )

    means = grid.assign(pred=pred).pivot_table(index="SNR", columns="combo", values="pred", aggfunc="mean")
    ci = pd.concat(
        [
            grid.assign(lo=lo).pivot_table(index="SNR", columns="combo", values="lo", aggfunc="mean").add_suffix(" _lo"),
            grid.assign(hi=hi).pivot_table(index="SNR", columns="combo", values="hi", aggfunc="mean").add_suffix(" _hi"),
        ],
        axis=1,
    )

    return {"pred_means": means, "pred_means_ci": ci}


# -------------------------
# OUTPUT HELPERS
# -------------------------
def as_excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype("string")
    return out


def slugify(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "dataset"


def clean_sheet_name(base: str, used: set[str]) -> str:
    name = re.sub(r"[\[\]:*?/\\]", "_", str(base))[:31] or "sheet"
    original = name
    i = 2
    while name in used:
        suffix = f"_{i}"
        name = original[: 31 - len(suffix)] + suffix
        i += 1
    used.add(name)
    return name


def excel_engine() -> str | None:
    if importlib.util.find_spec("openpyxl"):
        return "openpyxl"
    if importlib.util.find_spec("xlsxwriter"):
        return "xlsxwriter"
    return None


def write_analysis_tables(tables: dict[str, pd.DataFrame], out_xlsx: Path, out_dir: Path) -> tuple[Path | None, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = excel_engine()

    if engine:
        used: set[str] = set()
        with pd.ExcelWriter(out_xlsx, engine=engine) as xw:
            for name, table in tables.items():
                table.to_excel(xw, sheet_name=clean_sheet_name(name, used), index=False)
        return out_xlsx, None

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{slugify(name)}.csv", index=False)
    (tables_dir / "README.md").write_text(
        "Excel output was skipped because neither openpyxl nor xlsxwriter is installed.\n"
        "The same analysis tables were written as CSV files in this directory.\n",
        encoding="utf-8",
    )
    return None, tables_dir


def _fmt(value, digits=4) -> str:
    try:
        value = float(value)
    except Exception:
        return "n/a"
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def clean_term(term: str) -> str:
    term = str(term)
    term = re.sub(r"C\(([^,\)]+)(?:,\s*Sum)?\)", r"\1", term)
    term = term.replace(":", " x ")
    return term


def pvalue_column(df: pd.DataFrame) -> str | None:
    for col in ["PR(>F)", "p_value", "p"]:
        if col in df.columns:
            return col
    return None


def top_anova_effects(anova: pd.DataFrame | None, n=5) -> pd.DataFrame:
    if anova is None or anova.empty or "partial_eta2" not in anova.columns:
        return pd.DataFrame()
    out = anova.copy()
    out = out[~out["term"].astype(str).str.lower().eq("residual")]
    out = out[~out["term"].astype(str).str.contains(r"C\(data", regex=True)]
    out = out[pd.to_numeric(out["partial_eta2"], errors="coerce").notna()]
    if out.empty:
        return out
    return out.assign(_eta=pd.to_numeric(out["partial_eta2"], errors="coerce")).sort_values("_eta", ascending=False).head(n)


def factor_mean_line(sub: pd.DataFrame, metric_col: str, factor: str) -> str:
    vals = sub.groupby(factor, observed=True)[metric_col].mean().sort_values()
    if vals.empty:
        return f"- `{factor}`: no values."
    best = vals.index[0]
    worst = vals.index[-1]
    return f"- `{factor}`: best `{best}` at `{_fmt(vals.iloc[0])}`, worst `{worst}` at `{_fmt(vals.iloc[-1])}`."


def write_metric_card(
    *,
    cards_dir: Path,
    dataset: str,
    kind: str,
    metric_col: str,
    df: pd.DataFrame,
    cells: pd.DataFrame,
    anova: pd.DataFrame | None,
    mixedlm: dict,
    input_paths: list[Path],
    workbook_path: Path | None,
    tables_dir: Path | None,
) -> Path:
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_path = cards_dir / f"{slugify(dataset)}_{kind.lower()}_factor_analysis.md"

    sub = df[df["dataset"].astype("string") == str(dataset)].copy()
    cell_sub = cells[cells["dataset"].astype("string") == str(dataset)].copy()
    best = cell_sub.loc[cell_sub["mean"].idxmin()] if not cell_sub.empty else None
    worst = cell_sub.loc[cell_sub["mean"].idxmax()] if not cell_sub.empty else None

    top_effects = top_anova_effects(anova)
    p_col = pvalue_column(top_effects)

    rel_inputs = [str(p) for p in input_paths]
    output_line = ""
    if workbook_path is not None:
        output_line = f"- Analysis workbook: `{workbook_path}`"
    elif tables_dir is not None:
        output_line = f"- Analysis tables: `{tables_dir}`"
    else:
        output_line = "- Analysis output: unavailable"

    lines = [
        f"# {kind} Factor Analysis - {dataset}",
        "",
        "## Inputs",
        "",
        *[f"- Source report: `{p}`" for p in rel_inputs],
        output_line,
        f"- Rows used for this dataset: `{len(sub)}`",
        f"- Audio files: `{sub['data'].nunique()}`",
        f"- SNR levels: `{', '.join(map(str, sub['SNR'].astype('string').dropna().unique().tolist()))}`",
        "",
        "## Main Insights",
        "",
    ]

    if best is not None:
        lines.append(
            "- Best observed cell: "
            f"SNR `{best['SNR']}`, NS `{best['NS_mod']}`, VAD `{best['VAD_mod']}`, "
            f"ASR `{best['STT_mod']}` with mean {kind} `{_fmt(best['mean'])}`."
        )
    if worst is not None:
        lines.append(
            "- Worst observed cell: "
            f"SNR `{worst['SNR']}`, NS `{worst['NS_mod']}`, VAD `{worst['VAD_mod']}`, "
            f"ASR `{worst['STT_mod']}` with mean {kind} `{_fmt(worst['mean'])}`."
        )

    lines.extend(
        [
            factor_mean_line(sub, metric_col, "SNR"),
            factor_mean_line(sub, metric_col, "NS_mod"),
            factor_mean_line(sub, metric_col, "VAD_mod"),
            factor_mean_line(sub, metric_col, "STT_mod"),
            "",
            "## ANOVA Signals",
            "",
        ]
    )

    if top_effects.empty:
        lines.append("- ANOVA did not produce ranked partial_eta2 effects for this metric.")
    else:
        for _, row in top_effects.iterrows():
            p_txt = ""
            if p_col:
                p_txt = f", p `{_fmt(row[p_col], digits=4)}`"
            lines.append(
                f"- `{clean_term(row['term'])}`: partial_eta2 `{_fmt(row['partial_eta2'])}`{p_txt}."
            )

    lines.extend(["", "## MixedLM / ICC", ""])
    if "error" in mixedlm:
        lines.append(f"- MixedLM/ICC note: `{mixedlm['error']}`")
    else:
        formula = mixedlm.get("formula")
        if formula:
            lines.append(f"- MixedLM formula used: `{formula}`")
        icc = mixedlm.get("icc")
        if isinstance(icc, pd.DataFrame) and not icc.empty and "ICC" in icc.columns:
            lines.append(f"- ICC: `{_fmt(icc['ICC'].iloc[0])}`.")
        pred_note = mixedlm.get("pred_note")
        if pred_note:
            lines.append(f"- Prediction note: {pred_note}")

    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            f"- Lower {kind} is better.",
            "- WER is modeled on a clipped logit scale; RTF is modeled on a log scale.",
            "- The blocked ANOVA includes audio file as a fixed block when more than one audio file is present.",
            "- MixedLM is optional and may be skipped or reported as failed when the design is too small or numerically singular.",
            "",
        ]
    )

    card_path.write_text("\n".join(lines), encoding="utf-8")
    return card_path


def write_all_cards(
    *,
    cards_dir: Path,
    df: pd.DataFrame,
    wer_cells: pd.DataFrame,
    rtf_cells: pd.DataFrame,
    results: dict,
    input_paths: list[Path],
    workbook_path: Path | None,
    tables_dir: Path | None,
) -> list[Path]:
    cards: list[Path] = []
    datasets = sorted(df["dataset"].astype("string").unique().tolist())
    for ds in datasets:
        ds_res = results.get(ds, {})
        cards.append(
            write_metric_card(
                cards_dir=cards_dir,
                dataset=ds,
                kind="WER",
                metric_col="WER",
                df=df,
                cells=wer_cells,
                anova=ds_res.get("WER", {}).get("anova"),
                mixedlm=ds_res.get("WER", {}).get("mixedlm", {}),
                input_paths=input_paths,
                workbook_path=workbook_path,
                tables_dir=tables_dir,
            )
        )
        cards.append(
            write_metric_card(
                cards_dir=cards_dir,
                dataset=ds,
                kind="RTF",
                metric_col="RTF_raw",
                df=df,
                cells=rtf_cells,
                anova=ds_res.get("RTF", {}).get("anova"),
                mixedlm=ds_res.get("RTF", {}).get("mixedlm", {}),
                input_paths=input_paths,
                workbook_path=workbook_path,
                tables_dir=tables_dir,
            )
        )
    return cards


# -------------------------
# MAIN
# -------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run factor analysis for one or more *_summary.csv files produced by scripts/sum_report.py. "
            "Inputs may be summary CSV files, glob patterns, or directories. "
            "Legacy Excel workbooks are accepted only when passed explicitly."
        )
    )
    parser.add_argument("inputs", nargs="*", help="Input *_summary.csv file(s), glob, or directory.")
    parser.add_argument("--input", dest="extra_inputs", action="append", default=[], help="Additional *_summary.csv path/glob.")
    parser.add_argument("--sheet", default=INPUT_SHEET, help="Legacy Excel sheet name; ignored for summary CSV inputs.")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Directory for workbook, fallback tables, and cards.")
    parser.add_argument("--out-xlsx", type=Path, default=None, help="Workbook path. Defaults to OUT_DIR/analysis_outputs.xlsx.")
    parser.add_argument("--cards-dir", type=Path, default=None, help="Markdown card directory. Defaults to OUT_DIR/cards.")
    parser.add_argument(
        "--snr-order",
        default=SNR_ORDER,
        choices=["desc", "asc", "base_then_desc", "base_then_asc", "asc_then_base"],
    )
    parser.add_argument("--skip-mixedlm", action="store_true", help="Write ANOVA/descriptives/cards without MixedLM/ICC.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    input_paths = resolve_input_paths([*args.inputs, *args.extra_inputs])

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xlsx = (args.out_xlsx or (out_dir / OUT_XLSX)).resolve()
    cards_dir = (args.cards_dir or (out_dir / "cards")).resolve()

    df = load_inputs(input_paths, sheet=args.sheet, dataset_map=DATASET_MAP)
    df = add_factors(df)
    df = add_snr(df, order=args.snr_order)
    df = add_metrics(df)
    df = add_ids_and_transforms(df)

    wer_cells = cell_stats(df, "WER")
    rtf_cells = cell_stats(df, "RTF_raw")

    tables: dict[str, pd.DataFrame] = {
        "DATA_used_for_models": as_excel_safe(df),
        "WER_cell_stats": as_excel_safe(wer_cells),
        "RTF_cell_stats": as_excel_safe(rtf_cells),
    }
    results: dict[str, dict] = {}

    for ds in sorted(df["dataset"].astype("string").unique().tolist()):
        sub = df[df["dataset"].astype("string") == ds].copy()
        sub = prune_unused_categories(sub)
        results[ds] = {}

        for kind, dv in [("WER", "WER_logit"), ("RTF", "RTF_log")]:
            metric_result: dict = {}

            try:
                anova = fit_blocked_anova(sub, dv)
                tables[f"{kind}_anova_{ds}"] = as_excel_safe(anova)
                metric_result["anova"] = anova
            except Exception as e:
                err = pd.DataFrame({"error": [repr(e)]})
                tables[f"{kind}_anova_ERR_{ds}"] = err
                metric_result["anova"] = err

            mixed_result: dict = {}
            if args.skip_mixedlm:
                mixed_result["error"] = "MixedLM skipped by --skip-mixedlm."
            else:
                try:
                    fit, used_f = fit_mixedlm(sub, dv=dv, kind=kind, include_dataset=False)
                    fixed = mixedlm_fixed_table(fit)
                    var = mixedlm_var_table(fit)
                    formula = pd.DataFrame({"used_formula": [used_f]})

                    tables[f"{kind}_mixedlm_fixed_{ds}"] = as_excel_safe(fixed)
                    tables[f"{kind}_mixedlm_var_{ds}"] = as_excel_safe(var)
                    tables[f"{kind}_mixedlm_formula_{ds}"] = formula

                    mixed_result["formula"] = used_f
                    mixed_result["fixed"] = fixed
                    mixed_result["var"] = var

                    if _mixedlm_ok(fit):
                        pred = predicted_means_from_mixedlm(sub, fit, dv_kind=kind)
                        tables[f"{kind}_pred_means_{ds}"] = as_excel_safe(pred["pred_means"].reset_index())
                        tables[f"{kind}_pred_CI_{ds}"] = as_excel_safe(pred["pred_means_ci"].reset_index())
                    else:
                        note = "MixedLM degenerate (llf=inf or random var near zero); predictions skipped."
                        tables[f"{kind}_pred_NOTE_{ds}"] = pd.DataFrame({"note": [note]})
                        mixed_result["pred_note"] = note

                    icc = icc_from_null(sub, dv=dv)
                    tables[f"{kind}_icc_{ds}"] = as_excel_safe(icc)
                    mixed_result["icc"] = icc
                except Exception as e:
                    mixed_result["error"] = repr(e)
                    tables[f"{kind}_mixedlm_ERR_{ds}"] = pd.DataFrame({"error": [repr(e)]})

            metric_result["mixedlm"] = mixed_result
            results[ds][kind] = metric_result

    if df["dataset"].nunique() > 1 and not args.skip_mixedlm:
        for kind, dv in [("WER", "WER_logit"), ("RTF", "RTF_log")]:
            try:
                fit, used_f = fit_mixedlm(df, dv=dv, kind=kind, include_dataset=True)
                tables[f"{kind}_mixedlm_fixed_ALL"] = as_excel_safe(mixedlm_fixed_table(fit))
                tables[f"{kind}_mixedlm_var_ALL"] = as_excel_safe(mixedlm_var_table(fit))
                tables[f"{kind}_mixedlm_formula_ALL"] = pd.DataFrame({"used_formula": [used_f]})

                if _mixedlm_ok(fit):
                    pred = predicted_means_from_mixedlm(df, fit, dv_kind=kind)
                    tables[f"{kind}_pred_means_ALL"] = as_excel_safe(pred["pred_means"].reset_index())
                    tables[f"{kind}_pred_CI_ALL"] = as_excel_safe(pred["pred_means_ci"].reset_index())
                else:
                    tables[f"{kind}_pred_NOTE_ALL"] = pd.DataFrame({"note": ["MixedLM degenerate; predictions skipped."]})

                tables[f"{kind}_icc_ALL"] = as_excel_safe(icc_from_null(df, dv=dv, include_dataset=True))
            except Exception as e:
                tables[f"{kind}_mixedlm_ERR_ALL"] = pd.DataFrame({"error": [repr(e)]})

    workbook_path, tables_dir = write_analysis_tables(tables, out_xlsx=out_xlsx, out_dir=out_dir)
    cards = write_all_cards(
        cards_dir=cards_dir,
        df=df,
        wer_cells=wer_cells,
        rtf_cells=rtf_cells,
        results=results,
        input_paths=input_paths,
        workbook_path=workbook_path,
        tables_dir=tables_dir,
    )

    if workbook_path:
        print(f"Saved workbook: {workbook_path}")
    if tables_dir:
        print(f"Saved CSV fallback tables: {tables_dir}")
    print(f"Saved cards: {cards_dir} ({len(cards)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
