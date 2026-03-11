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
├── scripts/                           # Entry scripts for experiments + summaries
│   ├── install_torch_cu124.sh         # Install PyTorch CUDA 12.4 wheels
│   ├── luigi_grid_run.py              # Main grid runner (paths/models/SNR/methods)
│   └── sum_report.py                  # Aggregate JSON reports → CSV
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
├── Manifest-Used_Audio.csv            # List of audio files used for the article
└── Factor_analysis/                   # Post-run factor impact analysis
    ├── pipeline_analysis.py           # Main analysis (ANOVA / MixedLM / ICC)
```
---

# Setup and running the pipeline

## 2) Setup (Conda + CUDA)

### 2.1 Create and activate environment
```bash
conda env create -f environment.yml
conda activate pipeline
```

### 2.2 Install PyTorch (CUDA 12.4 wheels)
```bash
bash scripts/install_torch_cu124.sh
```

### 2.3 Install this project (editable)
From the repository root:
```bash
python -m pip install -e .
```

---

## 3) cuDNN runtime notes (GPU)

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

## 4) Download models (local)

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

---

## 5) Verify environment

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

## 6) Run experiments

### 6.1 Batch experiments (Luigi grid)
Edit `scripts/luigi_grid_run.py` (paths/datasets/models/noise/SNR/methods), then:
```bash
python scripts/luigi_grid_run.py
```

Outputs are written under:
```
outputs/<dataset_name>/
```

### 6.2 Summarize JSON reports → CSV
```bash
python scripts/sum_report.py --root outputs/ds1/ --out outputs/ds1_sum.csv
```

---

## 7) One-shot (fresh machine)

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


## Acknowledgments
Co-funded by the **European Regional Development Fund (ERDF/EFRE)** and the **State of Saxony-Anhalt** under the programme *Sachsen-Anhalt WISSENSCHAFT Forschung und Innovation (EFRE) 2021–2027*, project **ReSeDiUm** (grant no. **ZS/2023/12/182669**).
