#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


sys.dont_write_bytecode = True
SCRIPT_PATH = Path(__file__).resolve()
_CACHE_ROOT = Path(tempfile.gettempdir()) / "audiopipe_analysis_figures_cache"
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_legend import place_legend_away_from_data


UNIFORM_FIGURE_FONT_SIZE = 11
TITLE_FONT_SIZE = 10
plt.rcParams.update(
    {
        "font.size": UNIFORM_FIGURE_FONT_SIZE,
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.labelsize": UNIFORM_FIGURE_FONT_SIZE,
        "xtick.labelsize": UNIFORM_FIGURE_FONT_SIZE,
        "ytick.labelsize": UNIFORM_FIGURE_FONT_SIZE,
        "legend.fontsize": UNIFORM_FIGURE_FONT_SIZE,
        "legend.title_fontsize": UNIFORM_FIGURE_FONT_SIZE,
    }
)

REQUIRED_COLUMNS = {
    "audio",
    "audio_in_s",
    "denoise",
    "snr_db",
    "stt",
    "vad",
    "wer",
}


def load_df(csv_file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_file_path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise SystemExit(f"Input CSV is missing required columns: {', '.join(missing)}")

    selected_columns = [
        "audio",
        "audio_in_s",
        "denoise",
        "snr_db",
        "stt",
        "vad",
        "wer",
    ]
    df = df[selected_columns].copy()
    df["audio"] = df["audio"].apply(lambda x: Path(str(x)).name)
    df["wer"] = pd.to_numeric(df["wer"], errors="coerce")
    df["snr_db"] = pd.to_numeric(df["snr_db"], errors="coerce")
    df["audio_in_s"] = pd.to_numeric(df["audio_in_s"], errors="coerce")
    df.dropna(subset=["wer", "snr_db", "audio_in_s"], inplace=True)
    df["method_combination"] = df["denoise"].astype(str) + "_" + df["vad"].astype(str)
    df["ASR"] = df["stt"].astype(str)
    return df


def build_plot_data(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["denoise", "stt", "vad", "snr_db", "method_combination"], dropna=False)
        .agg(
            wer_mean=("wer", "mean"),
            wer_std=("wer", "std"),
            wer_min=("wer", "min"),
            wer_max=("wer", "max"),
            audio_n=("audio", "nunique"),
            row_n=("wer", "size"),
            audio_in_s_mean=("audio_in_s", "mean"),
        )
        .reset_index()
        .sort_values(["snr_db", "wer_mean", "method_combination"])
    )
    out["wer"] = out["wer_mean"]
    out["ASR"] = out["stt"].astype(str)
    return out


def write_card(
    *,
    dataset_name: str,
    input_csv: Path,
    image_path: Path,
    prepared_csv: Path,
    plot_data_csv: Path,
    card_path: Path,
    plot_data: pd.DataFrame,
) -> None:
    best = plot_data.loc[plot_data["wer_mean"].idxmin()]
    worst = plot_data.loc[plot_data["wer_mean"].idxmax()]
    fw = plot_data[plot_data["ASR"] == "faster-whisper"]["wer_mean"].mean()
    w2v = plot_data[plot_data["ASR"] == "wav2vec2"]["wer_mean"].mean()
    denoise_means = plot_data.groupby("denoise")["wer_mean"].mean().sort_values()
    vad_means = plot_data.groupby("vad")["wer_mean"].mean().sort_values()
    snrs = ", ".join(f"{x:g}" for x in sorted(plot_data["snr_db"].unique()))

    rel_image = os.path.relpath(image_path, card_path.parent)
    rel_script = os.path.relpath(SCRIPT_PATH, card_path.parent)
    rel_prepared = os.path.relpath(prepared_csv, card_path.parent)
    rel_plot_data = os.path.relpath(plot_data_csv, card_path.parent)
    rel_input = os.path.relpath(input_csv.resolve(), card_path.parent)

    lines = [
        f"# WER By Method - {dataset_name}",
        "",
        f"![WER by method]({rel_image})",
        "",
        "## Inputs",
        "",
        f"- Source CSV: `{rel_input}`",
        f"- Figure script: `{rel_script}`",
        f"- Prepared rows used by this figure: `{rel_prepared}`",
        f"- Plot-level aggregate data: `{rel_plot_data}`",
        f"- SNR values in this figure: `{snrs}`",
        "",
        "## Insights",
        "",
        f"- Best WER: `{best['method_combination']}` with ASR `{best['ASR']}` at `{best['wer_mean']:.4f}`.",
        f"- Worst WER: `{worst['method_combination']}` with ASR `{worst['ASR']}` at `{worst['wer_mean']:.4f}`.",
        f"- Mean WER by ASR: faster-whisper `{fw:.4f}`, wav2vec2 `{w2v:.4f}`.",
        f"- Best denoise average: `{denoise_means.index[0]}` at `{denoise_means.iloc[0]:.4f}`.",
        f"- Best VAD average: `{vad_means.index[0]}` at `{vad_means.iloc[0]:.4f}`.",
        "",
        "## Notes",
        "",
        "- The visual form matches the original notebook: WER vs. SNR line plot, with denoise/VAD method combination as color and ASR as marker style.",
        "- The legend is placed automatically to avoid covering plotted data where possible.",
        "- If the input contains one SNR, each method appears as one point; with multiple SNRs, the same script draws curves.",
        "- The script accepts any CSV with the same core columns and will aggregate multiple audios/SNRs when present.",
        "",
    ]
    card_path.write_text("\n".join(lines), encoding="utf-8")


def plot_wer(plot_data: pd.DataFrame, dataset_name: str, image_path: Path) -> None:
    averaged_results_df = plot_data.copy().sort_values(["method_combination", "snr_db"])
    averaged_results_df["ASR"] = averaged_results_df["stt"].astype(str)

    fig, ax = plt.subplots(figsize=(10, 6))
    asr_markers = {"faster-whisper": "o", "wav2vec2": "X"}
    sns.lineplot(
        data=averaged_results_df,
        x="snr_db",
        y="wer",
        hue="method_combination",
        style="ASR",
        markers=asr_markers,
        alpha=0.8,
        errorbar=None,
        ax=ax,
    )
    ax.set_title(
        f"Averaged WER vs. SNR by Method Combination for {dataset_name} Dataset",
        fontsize=TITLE_FONT_SIZE,
    )
    ax.set_xlabel("SNR (dB)", fontsize=UNIFORM_FIGURE_FONT_SIZE)
    ax.set_ylabel("WER", fontsize=UNIFORM_FIGURE_FONT_SIZE)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, max(1.0, float(averaged_results_df["wer"].max()) * 1.05))
    unique_snr_values = sorted(averaged_results_df["snr_db"].unique())
    ax.set_xticks([s for s in unique_snr_values if 0 <= s <= 20])
    ax.tick_params(axis="both", labelsize=UNIFORM_FIGURE_FONT_SIZE)
    ax.grid(True, which="both", ls="-", alpha=0.6)
    place_legend_away_from_data(
        ax=ax,
        fig=fig,
        data_x=averaged_results_df["snr_db"],
        data_y=averaged_results_df["wer"],
        ncol=3,
        fontsize=UNIFORM_FIGURE_FONT_SIZE,
    )
    fig.tight_layout()
    fig.savefig(image_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a notebook-style WER-vs-SNR figure bundle.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--artifact-stem", default="01_wer_by_method")
    args = parser.parse_args()

    out_root = args.out_root.resolve()
    figures_dir = out_root / "figures"
    datasets_dir = out_root / "datasets"
    cards_dir = out_root / "cards"
    for directory in (figures_dir, datasets_dir, cards_dir, out_root / ".cache" / "matplotlib", out_root / ".cache" / "xdg"):
        directory.mkdir(parents=True, exist_ok=True)

    stem = args.artifact_stem
    prepared_csv = datasets_dir / f"{stem}_prepared_rows.csv"
    plot_data_csv = datasets_dir / f"{stem}_plot_data.csv"
    image_path = figures_dir / f"{stem}.png"
    card_path = cards_dir / f"{stem}.md"

    df = load_df(args.input_csv)
    plot_data = build_plot_data(df)
    df.sort_values(["snr_db", "method_combination", "audio"]).to_csv(prepared_csv, index=False)
    plot_data.to_csv(plot_data_csv, index=False)
    plot_wer(plot_data, args.dataset_name, image_path)
    write_card(
        dataset_name=args.dataset_name,
        input_csv=args.input_csv,
        image_path=image_path,
        prepared_csv=prepared_csv,
        plot_data_csv=plot_data_csv,
        card_path=card_path,
        plot_data=plot_data,
    )
    print(f"Wrote {image_path}")
    print(f"Wrote {prepared_csv}")
    print(f"Wrote {plot_data_csv}")
    print(f"Wrote {card_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
