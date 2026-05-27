# ICAIIT Audio Pipeline

This repository contains an experiment pipeline for comparing speech
recognition robustness under noise. It evaluates combinations of:

- noise suppression: `none`, `deepfilternet`;
- VAD: `none`, `silero`, `webrtc`;
- STT: `faster-whisper`, `wav2vec2`;
- SNR levels for controlled noise mixing.

The main entry point is the Luigi grid runner:

```bash
python scripts/luigi_grid_run.py
```

Datasets, model weights, and generated outputs are not stored in git. Small
sample files are included under `data/samples/` only to show the expected
WAV/TXT/noise format.

## Repository Layout

```text
.
├── README.md
├── environment.yml
├── pyproject.toml
├── data/
│   ├── Manifest-Used_Audio.csv # experiment manifest from the study
│   ├── datasets/               # local datasets, ignored by git
│   ├── noises/                 # local noise WAV files, ignored by git
│   └── samples/                # small sample WAV/TXT/noise files
├── models/                     # downloaded ASR models, ignored by git
├── outputs/                    # generated reports, logs, audio, CSVs, figures
├── scripts/
│   ├── luigi_grid_run.py       # main experiment runner
│   ├── luigi_grid_run_docker.py
│   ├── pack_hours.py           # pack short wav/txt pairs into longer chunks
│   ├── check_models.py         # verify downloaded model files
│   ├── check_models_manifest.json
│   ├── sum_report.py           # JSON reports -> CSV summaries
│   ├── analysis_figures/       # WER/SNR figures
│   └── factor_analysis/        # factor analysis and its figures
├── src/audiopipe/              # pipeline implementation
└── tests/
```

## Local Data Layout

Put datasets on your machine under `data/datasets/`. The repository keeps only
empty placeholder folders; real audio is ignored by `.gitignore`.

Default layout expected by `scripts/luigi_grid_run.py`:

```text
data/datasets/
├── ami/
├── gta/
└── gcsc/
```

The runner searches each dataset folder recursively for `*.wav` files.

For WER calculation, place a plain-text reference next to each WAV file with the
same stem:

```text
data/datasets/gcsc/
├── sample_001.wav
├── sample_001.txt
├── sample_002.wav
└── sample_002.txt
```

The default ICAIIT runner uses the included sample noise file:

```text
data/samples/noise.wav
```

To use another noise file, edit `NOISE_WAV` in the CONFIG block at the top of
`scripts/luigi_grid_run.py`. Local noise files can be placed under
`data/noises/`, which is ignored by git.

Small example files are included separately:

```text
data/samples/
├── example.wav
├── example.txt
└── noise.wav
```

They are not a replacement for the experiment datasets.

## Setup

Create the environment:

```bash
conda env create -f environment.yml
conda activate pipeline
bash scripts/install_torch_cu124.sh
python -m pip install -e .
```

For GPU faster-whisper, make sure cuDNN is visible:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

Verify the environment:

```bash
bash tests/test_environment.sh
```

## Download Models

```bash
python -m pip install -U "huggingface_hub[cli]"
mkdir -p models

huggingface-cli download Systran/faster-whisper-large-v3 \
  --local-dir models/faster-whisper-large-v3

huggingface-cli download facebook/wav2vec2-base-960h \
  --local-dir models/wav2vec2-base-960h

huggingface-cli download jonatasgrosman/wav2vec2-large-xlsr-53-german \
  --local-dir models/wav2vec2-large-xlsr-53-german
```

Silero VAD may download its model through `torch.hub` on first use.

To verify that the local model directory matches the recorded file manifest:

```bash
python scripts/check_models.py models
```

## Configure the Experiment

The experiment is configured at the top of:

```text
scripts/luigi_grid_run.py
```

Usually you only need to check these values:

```python
DATASETS = (
    DatasetSpec("ami", DATASETS_ROOT / "ami", "en", MODELS_ROOT / "wav2vec2-base-960h"),
    DatasetSpec("gta", DATASETS_ROOT / "gta", "en", MODELS_ROOT / "wav2vec2-base-960h"),
    DatasetSpec("gcsc", DATASETS_ROOT / "gcsc", "de", MODELS_ROOT / "wav2vec2-large-xlsr-53-german"),
)

MAX_WAVS_PER_DATASET = 5
VADS = ("none", "silero", "webrtc")
DENOISES = ("none", "deepfilternet")
STTS = ("faster-whisper", "wav2vec2")
SNRS = (0, 2, 4, 7, 10, 14, 20, 70)
```

Each dataset carries its own language and wav2vec2 model. This keeps `ami` and
`gta` on the English wav2vec2 model, while `gcsc` uses the German wav2vec2
model. The same dataset language is also passed to faster-whisper for that
dataset.

`MAX_WAVS_PER_DATASET = 5` preserves the subset size used by the original
ICAIIT runner. Set it to `None` to process every WAV in the configured dataset.

For a quick smoke run, narrow the tuples in that same config block, for example:

```python
VADS = ("none", "silero", "webrtc")
DENOISES = ("none",)
STTS = ("faster-whisper",)
SNRS = (10,)
```

## Run the Experiment

From the repository root:

```bash
python scripts/luigi_grid_run.py
```

Outputs are written to:

```text
outputs/<dataset_name>/
├── *.json
└── *__run/
    └── run.log
```

Each JSON report stores the run configuration, transcript, timing information,
WER when a reference exists, and measured active SNR when noise is used.
If `SAVE_ALL_STEPS = True`, intermediate audio artifacts are also written under
each run directory.

## Docker Runner

The native runner above is the default path. If you build the Docker image, the
same experiment can be launched through the Docker wrapper:

```bash
python scripts/luigi_grid_run_docker.py
```

`scripts/luigi_grid_run_docker.py` has the same CONFIG block as the native
runner, but calls `docker/audiopipe` and uses model paths under `/models/`
inside the container.

## Packing Longer Audio Chunks

`scripts/pack_hours.py` combines many short `.wav` + same-stem `.txt` pairs
into longer `chunk_XXXX.wav` / `chunk_XXXX.txt` files. This is useful when a
dataset consists of many short clips but the experiment should run on longer
audio chunks.

```bash
python scripts/pack_hours.py \
  --in-dir data/datasets/source_clips \
  --out-dir data/datasets/gcsc \
  --chunk-seconds 3600
```

## Build CSV Summaries

Run this once per dataset output folder:

```bash
python scripts/sum_report.py --root outputs/gcsc --out outputs/gcsc_summary.csv
python scripts/sum_report.py --root outputs/gta  --out outputs/gta_summary.csv
python scripts/sum_report.py --root outputs/ami  --out outputs/ami_summary.csv
```

## Draw WER/SNR Figures

After summary CSVs exist in `outputs/`:

```bash
bash scripts/analysis_figures/generate_experiment_figures.sh outputs
```

This writes figures, plot data, and figure cards under:

```text
outputs/analysis/
```

## Run Factor Analysis

```bash
python scripts/factor_analysis/pipeline_analysis.py \
  outputs/*_summary.csv \
  --out-dir outputs/factor_analysis
```

This writes:

```text
outputs/factor_analysis/
├── analysis_outputs.xlsx
├── cards/
└── tables/
```

## Draw Factor-Analysis Figures

```bash
python scripts/factor_analysis/Figures/generate_selected_factor_figures.py \
  --analysis-xlsx outputs/factor_analysis/analysis_outputs.xlsx \
  --out-dir outputs/factor_analysis/selected_figures
```

The selected figure bundle contains factor-influence plots, trade-off plots,
paired delta plots, plot-level CSV data, and Markdown cards.
