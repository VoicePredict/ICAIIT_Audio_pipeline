#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pipeline analysis (NS / VAD / STT / SNR / dataset) for WER + RTF.

Key properties:
- Uses ALL rows (no row filtering). Missing WER is filled with 1.0 (conservative).
- Uses precise RTF_raw = total_time / file_duration (ignores rounded RTF column).
- SNR parsing keeps "base" separate from numeric 0 dB and applies a stable order.
- Descriptive tables cover ALL combinations (dataset × SNR × NS × VAD × STT).
- Blocked factorial ANOVA (file as a block) per dataset.
- MixedLM on transformed DV (WER_logit, RTF_log) to avoid impossible predictions.
  If MixedLM degenerates (llf=inf or random var≈0), the script still keeps ANOVA + descriptives.

Outputs: a single Excel workbook with multiple sheets.
"""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

import patsy
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from scipy.stats import chi2
from scipy.special import expit


# -------------------------
# CONFIG
# -------------------------
INPUT_FILES = [
    "ami_article_results.xlsx",
    # add more:
    # "gta_article_results.xlsx",
    # "gcsc_article_results.xlsx",
]

INPUT_SHEET = "Benchmark"
OUT_XLSX = "analysis_outputs.xlsx"

DATASET_MAP = {
    "gta": "GTA-V",
    "ami": "AMI",
    "gcsc": "ASR-GCSC",
}

# SNR ordering strategy.
# Recommended for arbitrary SNR sets (e.g., {70dB, 20dB, ...} with no negatives/base):
#   - "desc": descending numeric SNR (largest first)
# The code will ONLY use SNR levels that actually exist in the input table.
SNR_ORDER = "desc"           # "desc" | "asc" | "base_then_desc" | "base_then_asc" | "asc_then_base"
EPS_WER = 1e-4                # for logit transform


# -------------------------
# LOADING + PREP
# -------------------------
def load_benchmarks(paths, sheet=INPUT_SHEET, dataset_map=None) -> pd.DataFrame:
    if isinstance(paths, (str, Path)):
        paths = [paths]

    frames = []
    for p in paths:
        p = Path(p)
        df = pd.read_excel(p, sheet_name=sheet)
        df.columns = [c.strip() for c in df.columns]

        if "dataset" not in df.columns:
            if "folder" in df.columns:
                token = df["folder"].astype("string").str.split("_").str[0].str.lower()
                if dataset_map:
                    mp = {k.lower(): v for k, v in dataset_map.items()}
                    df["dataset"] = token.map(mp).fillna(token.str.upper())
                else:
                    df["dataset"] = token.str.upper()
            else:
                df["dataset"] = p.stem

        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    return out


def _to_cat_factor(s: pd.Series, none_label="none") -> pd.Series:
    s = s.astype("string").fillna(none_label).str.strip().replace({"": none_label})
    return s.astype("category")


def add_factors(df: pd.DataFrame,
                ns_col="NS_mod", vad_col="VAD_mod", stt_col="STT_mod",
                file_col="data") -> pd.DataFrame:
    df = df.copy()

    for col in [ns_col, vad_col, stt_col]:
        if col in df.columns:
            df[col] = _to_cat_factor(df[col], none_label="none")

    df[file_col] = df[file_col].astype("string")
    df["dataset"] = df["dataset"].astype("string").astype("category")
    return df


def add_snr(df: pd.DataFrame,
            folder_col="folder",
            snr_col="SNR",
            base_label="base",
            order=SNR_ORDER) -> pd.DataFrame:
    df = df.copy()

    if snr_col in df.columns:
        # Keep the label as-is (e.g., "70dB"), only normalize formatting.
        s = df[snr_col].astype("string").str.strip().replace({"baseline": base_label})
        s = s.str.replace(" ", "", regex=False)
        # normalize db casing
        s = s.str.replace("DB", "dB", regex=False).str.replace("db", "dB", regex=False)
        # normalize base label casing
        s = s.where(~s.str.lower().eq(base_label), base_label)
        df[snr_col] = s.astype("string")
    else:
        folder = df[folder_col].astype("string").str.lower()
        # Fallback: parse patterns like "...snr+005db..." or "...snr070db...".
        raw = folder.str.extract(r"snr([+-]?\d+)db", expand=False)
        # Keep label with dB suffix.
        df[snr_col] = raw.map(lambda x: f"{x}dB" if pd.notna(x) else pd.NA).astype("string")

    # Build ordering only from levels that actually exist in data.
    s = df[snr_col].astype("string")
    s_lower = s.str.lower().str.strip()

    def snr_to_num(label: str) -> float:
        if label is None:
            return np.nan
        lab = str(label).strip()
        if lab.lower() == base_label:
            # Place "base" depending on the requested ordering.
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

    # Sort by numeric; keep non-parsable at the end.
    ascending = (order in {"asc", "base_then_asc", "asc_then_base"})
    levels_sorted = levels.sort_values(
        ["SNR_num", "SNR"],
        ascending=[ascending, True],
        na_position="last",
    )

    cats = levels_sorted["SNR"].tolist()

    # If requested, move "base" to the end.
    if order == "asc_then_base" and (s_lower == base_label).any():
        cats = [c for c in cats if str(c).lower() != base_label] + [base_label]

    df[snr_col] = pd.Categorical(s, categories=cats, ordered=True)
    return df


def add_metrics(df: pd.DataFrame,
                wer_col="WER",
                total_time_col="total_time",
                dur_col="file_duration",
                rtf_col="RTF") -> pd.DataFrame:
    df = df.copy()

    # WER (keep all rows, conservative fill)
    df[wer_col] = pd.to_numeric(df[wer_col], errors="coerce")
    df["WER_missing"] = df[wer_col].isna()
    df[wer_col] = df[wer_col].fillna(1.0)

    # Precise RTF from total_time / file_duration
    total = pd.to_numeric(df.get(total_time_col, np.nan), errors="coerce")
    dur = pd.to_numeric(df.get(dur_col, np.nan), errors="coerce")
    rtf_raw = total / dur

    # fallback to provided RTF if total/dur is missing
    rtf_given = pd.to_numeric(df.get(rtf_col, np.nan), errors="coerce")
    ok = np.isfinite(rtf_raw) & (rtf_raw > 0)
    rtf_raw = rtf_raw.where(ok, rtf_given)

    df["RTF_missing"] = ~(np.isfinite(rtf_raw) & (rtf_raw > 0))
    df["RTF_raw"] = rtf_raw.where(np.isfinite(rtf_raw) & (rtf_raw > 0), 999.0)

    return df


def add_ids_and_transforms(df: pd.DataFrame,
                           ns_col="NS_mod", vad_col="VAD_mod", stt_col="STT_mod",
                           file_col="data",
                           eps_wer=EPS_WER) -> pd.DataFrame:
    df = df.copy()

    df["pipe"] = (
        "NS=" + df[ns_col].astype("string")
        + " | VAD=" + df[vad_col].astype("string")
        + " | STT=" + df[stt_col].astype("string")
    )

    df["_gid"] = (df["dataset"].astype("string") + "::" + df[file_col].astype("string")).astype("category")

    # transforms for modeling
    wer = df["WER"].astype(float).clip(eps_wer, 1 - eps_wer)
    df["WER_logit"] = np.log(wer / (1 - wer))

    rtf = df["RTF_raw"].astype(float).clip(1e-12, None)
    df["RTF_log"] = np.log(rtf)

    return df


def prune_unused_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unused categories on all categorical columns (safe no-op otherwise)."""
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].cat.remove_unused_categories()
    return df


# -------------------------
# DESCRIPTIVE (ALL COMBOS)
# -------------------------
def cell_stats(df: pd.DataFrame, dv: str,
               by=("dataset", "SNR", "NS_mod", "VAD_mod", "STT_mod"),
               file_col="data") -> pd.DataFrame:
    # observed=True prevents generating rows for unused categorical levels
    # (e.g., SNR levels that exist in another dataset but not in this one).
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
def fit_blocked_anova(df: pd.DataFrame, dv: str,
                      factors=("SNR", "NS_mod", "VAD_mod", "STT_mod"),
                      block="data",
                      typ=3) -> pd.DataFrame:
    # Type III with Sum coding; full factorial among factors; file as block
    rhs = " * ".join([f"C({c}, Sum)" for c in factors])
    formula = f"{dv} ~ {rhs} + C({block}, Sum)"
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
    return pd.DataFrame({
        "random_intercept_var": [re_var],
        "residual_var(scale)": [float(getattr(fit, "scale", np.nan))],
        "llf": [float(getattr(fit, "llf", np.nan))],
        "aic": [float(getattr(fit, "aic", np.nan))],
        "bic": [float(getattr(fit, "bic", np.nan))],
        "df_modelwc": [float(getattr(fit, "df_modelwc", np.nan))],
    })


def _mixedlm_ok(fit, min_re_var=1e-12) -> bool:
    re_var = float(np.asarray(fit.cov_re)[0, 0])
    llf = float(getattr(fit, "llf", np.nan))
    return np.isfinite(llf) and (re_var > min_re_var)


def fit_mixedlm(df: pd.DataFrame, dv: str,
                kind: str,
                group="_gid",
                include_dataset=False):
    ns, vad, stt, snr = "NS_mod", "VAD_mod", "STT_mod", "SNR"

    # Candidates from complex -> simpler.
    # For WER: allow interactions with SNR.
    # For RTF: SNR interactions are usually weak; keep them out to improve stability.
    if kind.upper() == "WER":
        formulas = [
            f"{dv} ~ C({snr}) * C({ns}) * C({vad}) * C({stt})",
            f"{dv} ~ C({snr}) + C({ns}) * C({vad}) * C({stt})",
            f"{dv} ~ C({snr}) + C({ns}) + C({vad}) + C({stt})",
        ]
    else:  # RTF
        formulas = [
            f"{dv} ~ C({snr}) + C({ns}) * C({vad}) * C({stt})",
            f"{dv} ~ C({snr}) + C({ns}) + C({vad}) + C({stt})",
            f"{dv} ~ C({ns}) + C({vad}) + C({stt})",
        ]

    if include_dataset and "dataset" in df.columns:
        formulas = [f.replace("~", "~ C(dataset) +", 1) for f in formulas]

    last_err = None
    for f in formulas:
        try:
            md = smf.mixedlm(f, data=df, groups=df[group])
            fit = md.fit(reml=False, method="lbfgs", maxiter=2000, disp=False)
            return fit, f
        except Exception as e:
            last_err = e

    raise RuntimeError(f"MixedLM failed. Last error: {repr(last_err)}")


def icc_from_null(df: pd.DataFrame, dv: str,
                  group="_gid",
                  include_dataset=False) -> pd.DataFrame:
    f = f"{dv} ~ C(SNR)"
    if include_dataset and "dataset" in df.columns:
        f = f"{dv} ~ C(dataset) + C(SNR)"

    md = smf.mixedlm(f, data=df, groups=df[group])
    fit = md.fit(reml=False, method="lbfgs", maxiter=2000, disp=False)

    var_between = float(np.asarray(fit.cov_re)[0, 0])
    var_within = float(getattr(fit, "scale", np.nan))
    icc = var_between / (var_between + var_within) if (var_between + var_within) > 0 else np.nan

    return pd.DataFrame({
        "null_formula": [f],
        "var_between_files": [var_between],
        "var_within": [var_within],
        "ICC": [icc],
    })


def predicted_means_from_mixedlm(df_fit: pd.DataFrame, fit, dv_kind: str) -> dict[str, pd.DataFrame]:
    # grid of all NS×VAD×STT combinations over all SNR levels
    combos = df_fit[["NS_mod", "VAD_mod", "STT_mod"]].drop_duplicates().sort_values(["NS_mod", "VAD_mod", "STT_mod"])
    snr_levels = list(df_fit["SNR"].cat.categories)
    grid = combos.assign(_tmp=1).merge(pd.DataFrame({"SNR": snr_levels, "_tmp": 1}), on="_tmp").drop(columns="_tmp")

    for c in ["NS_mod", "VAD_mod", "STT_mod", "SNR"]:
        grid[c] = pd.Categorical(grid[c].astype("string"), categories=df_fit[c].cat.categories, ordered=True)

    # design matrix
    di = fit.model.data.design_info
    X = patsy.build_design_matrices([di], grid, return_type="dataframe")[0]
    exog_names = list(getattr(fit.model, "exog_names", X.columns.tolist()))
    X = X.reindex(columns=exog_names, fill_value=0.0)

    fe = np.asarray(fit.fe_params).reshape(-1)
    pred_lin = X.to_numpy() @ fe

    # CI on linear scale
    k = len(fe)
    cov = np.asarray(fit.cov_params())[:k, :k]
    se = np.sqrt(np.einsum("ij,jk,ik->i", X.to_numpy(), cov, X.to_numpy()))
    z = 1.959963984540054
    lo_lin = pred_lin - z * se
    hi_lin = pred_lin + z * se

    # inverse transform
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
    ci = (
        pd.concat(
            [
                grid.assign(lo=lo).pivot_table(index="SNR", columns="combo", values="lo", aggfunc="mean").add_suffix(" _lo"),
                grid.assign(hi=hi).pivot_table(index="SNR", columns="combo", values="hi", aggfunc="mean").add_suffix(" _hi"),
            ],
            axis=1,
        )
    )

    return {"pred_means": means, "pred_means_ci": ci}


# -------------------------
# MAIN
# -------------------------
def main():
    df = load_benchmarks(INPUT_FILES, sheet=INPUT_SHEET, dataset_map=DATASET_MAP)
    df = add_factors(df)
    df = add_snr(df)
    df = add_metrics(df)
    df = add_ids_and_transforms(df)

    # Descriptive (all combinations)
    wer_cells = cell_stats(df, "WER")
    rtf_cells = cell_stats(df, "RTF_raw")

    # Write workbook
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        # data used
        df_out = df.copy()
        for c in df_out.columns:
            if isinstance(df_out[c].dtype, pd.CategoricalDtype):
                df_out[c] = df_out[c].astype("string")
        df_out.to_excel(xw, sheet_name="DATA_used_for_models", index=False)

        wer_cells.to_excel(xw, sheet_name="WER_cell_stats", index=False)
        rtf_cells.to_excel(xw, sheet_name="RTF_cell_stats", index=False)

        # Per-dataset ANOVA + MixedLM
        for ds in sorted(df["dataset"].astype("string").unique().tolist()):
            sub = df[df["dataset"].astype("string") == ds].copy()
            sub = prune_unused_categories(sub)

            # ANOVA (transformed DV)
            fit_blocked_anova(sub, "WER_logit").to_excel(xw, sheet_name=f"WER_anova_{ds}", index=False)
            fit_blocked_anova(sub, "RTF_log").to_excel(xw, sheet_name=f"RTF_anova_{ds}", index=False)

            # MixedLM (optional)
            for kind, dv in [("WER", "WER_logit"), ("RTF", "RTF_log")]:
                try:
                    fit, used_f = fit_mixedlm(sub, dv=dv, kind=kind, include_dataset=False)
                    mixedlm_fixed_table(fit).to_excel(xw, sheet_name=f"{kind}_mixedlm_fixed_{ds}", index=False)
                    mixedlm_var_table(fit).to_excel(xw, sheet_name=f"{kind}_mixedlm_var_{ds}", index=False)
                    pd.DataFrame({"used_formula": [used_f]}).to_excel(xw, sheet_name=f"{kind}_mixedlm_formula_{ds}", index=False)

                    # Predictions only if MixedLM is non-degenerate
                    if _mixedlm_ok(fit):
                        pred = predicted_means_from_mixedlm(sub, fit, dv_kind=kind)
                        pred["pred_means"].to_excel(xw, sheet_name=f"{kind}_pred_means_{ds}")
                        pred["pred_means_ci"].to_excel(xw, sheet_name=f"{kind}_pred_CI_{ds}")
                    else:
                        pd.DataFrame({"note": ["MixedLM degenerate (llf=inf or random var≈0); predictions skipped."]}) \
                          .to_excel(xw, sheet_name=f"{kind}_pred_NOTE_{ds}", index=False)

                    # ICC from null model
                    icc_from_null(sub, dv=dv).to_excel(xw, sheet_name=f"{kind}_icc_{ds}", index=False)

                except Exception as e:
                    pd.DataFrame({"error": [repr(e)]}).to_excel(xw, sheet_name=f"{kind}_mixedlm_ERR_{ds}", index=False)

        # Combined MixedLM with dataset effect (only if >1 dataset)
        if df["dataset"].nunique() > 1:
            for kind, dv in [("WER", "WER_logit"), ("RTF", "RTF_log")]:
                try:
                    fit, used_f = fit_mixedlm(df, dv=dv, kind=kind, include_dataset=True)
                    mixedlm_fixed_table(fit).to_excel(xw, sheet_name=f"{kind}_mixedlm_fixed_ALL", index=False)
                    mixedlm_var_table(fit).to_excel(xw, sheet_name=f"{kind}_mixedlm_var_ALL", index=False)
                    pd.DataFrame({"used_formula": [used_f]}).to_excel(xw, sheet_name=f"{kind}_mixedlm_formula_ALL", index=False)

                    if _mixedlm_ok(fit):
                        pred = predicted_means_from_mixedlm(df, fit, dv_kind=kind)
                        pred["pred_means"].to_excel(xw, sheet_name=f"{kind}_pred_means_ALL")
                        pred["pred_means_ci"].to_excel(xw, sheet_name=f"{kind}_pred_CI_ALL")
                    else:
                        pd.DataFrame({"note": ["MixedLM degenerate; predictions skipped."]}) \
                          .to_excel(xw, sheet_name=f"{kind}_pred_NOTE_ALL", index=False)

                    icc_from_null(df, dv=dv, include_dataset=True).to_excel(xw, sheet_name=f"{kind}_icc_ALL", index=False)

                except Exception as e:
                    pd.DataFrame({"error": [repr(e)]}).to_excel(xw, sheet_name=f"{kind}_mixedlm_ERR_ALL", index=False)

    print(f"Saved: {OUT_XLSX}")


if __name__ == "__main__":
    main()
