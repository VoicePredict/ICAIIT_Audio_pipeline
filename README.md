# Audio Pipeline: Noise-Robust ASR Benchmark

Framework for **comparative evaluation of speech recognition pipelines under controlled noise**.  
Runs a full combinatorial grid of **Noise Suppression → VAD → STT** methods across multiple SNR levels, reports WER and RTF, and then quantifies method impact using Factorial ANOVA (with repeated-measures blocking) and Mixed-effects models (MixedLM) + ICC.

---
## Repository structure
```
.
├── README.md
├── environment.yml                    # Conda environment definition
├── pyproject.toml                     # Python package/project config
├── data/samples/                      # Minimal sample inputs
│   └── Manifest-Used_Audio.csv        # List of audio files used for the article
├── scripts/                           # Entry scripts for experiments + summaries
│   ├── install_torch_cu124.sh         # Install PyTorch CUDA 12.4 wheels
│   ├── check_models.py                # Verify local models against reference manifest
│   ├── check_models_manifest.json     # Reference file sizes + SHA-256 hashes
│   ├── luigi_grid_run.py              # Main grid runner (paths/models/SNR/methods)
│   ├── sum_report.py                  # Aggregate JSON reports → CSV
│   └── factor_analysis/               # Post-run factor impact analysis
├── src/audiopipe/                     # Pipeline implementation
│   ├── cli2.py                        # CLI entrypoint
│   ├── pipeline/                      # Orchestration/runner/results
│   ├── augment/noise.py               # Noise mixing at target SNR
│   ├── denoise/                       # none, deepfilternet
│   ├── vad/                           # none, silero, webrtc
│   ├── stt/                           # wav2vec2, faster-whisper
│   └── metrics/wer.py                 # WER computation
├── tests/
│   └── test_environment.sh            # Environment sanity-check (CUDA/cuDNN/deps)
├── docker/

```
---

# Setup and running the pipeline

## 1) Setup (Conda + CUDA)

### 1.1 Create and activate environment
```bash
conda env create -f environment.yml
conda activate pipeline
```

### 1.2 Install PyTorch (CUDA 12.4 wheels)
```bash
bash scripts/install_torch_cu124.sh
```

### 1.3 Install this project (editable)
From the repository root:
```bash
python -m pip install -e .
```

### 1.4 cuDNN runtime notes (GPU)
If you run GPU STT (e.g. faster-whisper on CUDA), cuDNN shared libraries must be discoverable.

> IMPORTANT: Use **one** cuDNN source to avoid symbol/version conflicts.  
> If you have both `conda-forge cudnn` and `pip nvidia-cudnn-cu12` installed, remove one.

### Option A (recommended): conda-forge cuDNN only
If you use conda-forge cuDNN, ensure:
- `pip nvidia-cudnn-cu12` is uninstalled
- `LD_LIBRARY_PATH` contains `$CONDA_PREFIX/lib`

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

### Option B: pip nvidia-cudnn-cu12 only
If you use pip cuDNN, set:
```bash
export CUDNN_LIB="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$CUDNN_LIB:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

---

## 2) Download models (local)

Install Hugging Face CLI:
```bash
pip install -U "huggingface_hub[cli]"
```

Create local models directory:
```bash
mkdir -p ./models
```

Download **faster-whisper large-v3**:
```bash
huggingface-cli download Systran/faster-whisper-large-v3   --local-dir ./models/faster-whisper-large-v3
```

Download **wav2vec2-base-960h**:
```bash
huggingface-cli download facebook/wav2vec2-base-960h   --local-dir ./models/wav2vec2-base-960h
```

### 2.1 Verify models against the reference snapshot

The repository includes a short validator that checks a local `models/` directory against the reference manifest stored in `scripts/check_models_manifest.json`.

Run:
```bash
python scripts/check_models.py /path/to/models
```

Behavior:
- compares the full relative file list
- compares file sizes
- compares `sha256` for every file
- ignores Hugging Face `.cache/` files
- returns exit code `0` on success and non-zero on mismatch

Example success output:
```text
OK: 43 files match in /path/to/models
```

If something differs, the script prints `missing`, `extra`, and `mismatch` sections so you can see exactly which files changed.

---

## 3) Verify environment

Run:
```bash
bash tests/test_environment.sh
```

This script checks:
- core Python deps
- cuDNN loadability (if configured)
- VAD libs
- torch CUDA availability
- faster-whisper / ctranslate2 CUDA device count
- WER deps
- DeepFilterNet import

---

## 4) Run experiments

### 4.1 Batch experiments (Luigi grid)
Edit `scripts/luigi_grid_run.py` (paths/datasets/models/noise/SNR/methods), then:
```bash
python scripts/luigi_grid_run.py
```

Outputs are written under:
```
outputs/<dataset_name>/
```

### 4.2 Summarize JSON reports → CSV
```bash
python scripts/sum_report.py --root outputs/ds1/ --out outputs/ds1_sum.csv
```

---

## 5) One-shot (fresh machine)

```bash
conda env create -f environment.yml 
conda activate pipeline
bash scripts/install_torch_cu124.sh 
python -m pip install -e . 


export CUDNN_LIB="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$CUDNN_LIB:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

bash tests/test_environment.sh
python scripts/luigi_grid_run.py
python scripts/sum_report.py --root outputs/ds1/ --out outputs/ds1_sum.csv
```

---

## Project entry points

- Batch grid: `python scripts/luigi_grid_run.py`
- Summaries: `python scripts/sum_report.py`
- Single-run CLI: `python -m audiopipe.cli2`
