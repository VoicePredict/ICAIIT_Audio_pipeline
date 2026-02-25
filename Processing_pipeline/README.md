# Audio Pipeline: Noise-Robust ASR Benchmark

Framework for **comparative evaluation of speech recognition pipelines under controlled noise**.  

---

## 1) Dataset requirements (IMPORTANT)

Batch mode expects a dataset directory containing paired files:

```
dataset/
 ├── sample_001.wav
 ├── sample_001.txt
 ├── sample_002.wav
 ├── sample_002.txt
 ...
```

Rules:
- Each `.wav` must have a corresponding `.txt`.
- **Filenames must match exactly** (same stem).
- The `.txt` file contains the ground truth transcript.
- Reference extension is configured as:
  ```python
  REF_EXT = ".txt"
  ```

Example (valid):
```
speech001.wav
speech001.txt
```

---

## 2) What to configure before running (Luigi grid)

Batch experiments are controlled via:

```
scripts/luigi_grid_run.py
```

You must update the following sections:

### 2.1 Paths
Set your working directories:
```python
working_folder = '/path/to/folder/'
datasets = working_folder + 'audiodatasets/'
outputs = working_folder + 'outputs/'
models = working_folder + 'models/'
```

### 2.2 Dataset(s)
Point `ds1` (and optional others) to your dataset directory:
```python
ds1 = datasets + 'gta_packed/'

DATASETS = [
    ("ds1", ds1),
]
```

### 2.3 Noise file(s)
Provide the noise wav(s) used for mixing:
```python
noise = datasets + 'C03_lf_rumble_centroid_im_moving_door_objects_birds_human_hum.wav'
NOISE_WAVS = [noise]
```

### 2.4 SNR grid
Configure the SNR levels to evaluate:
```python
SNRS = [0, 2, 4, 7, 10, 14, 20, 70]
```

### 2.5 Method grid
Enable the desired pipeline methods:
```python
VADS     = ["none", "silero", "webrtc"]
DENOISES = ["none", "deepfilternet"]
STTS     = ["faster-whisper", "wav2vec2"]
```

### 2.6 Local model paths
Ensure STT models exist locally and paths match:
```python
STT_MODELS = {
    "faster-whisper": models + "faster-whisper-large-v3",
    "wav2vec2": models + "wav2vec2-base-960h",
}
```

### 2.7 Device configuration
GPU (recommended for faster-whisper):
```python
STT_DEVICE = "cuda"
STT_COMPUTE_TYPE = "float16"
```

CPU fallback:
```python
STT_DEVICE = "cpu"
STT_COMPUTE_TYPE = "float32"
```

---

## 3) Setup (Conda + CUDA)

### 3.1 Create and activate environment
```bash
conda env create -f environment.yml
conda activate pipeline
```

### 3.2 Install PyTorch (CUDA 12.4 wheels)
```bash
bash scripts/install_torch_cu124.sh
```

### 3.3 Install this project (editable)
From the repository root:
```bash
python -m pip install -e .
```

---

## 4) cuDNN runtime notes (GPU)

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

## 5) Download models (local)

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

## 6) Verify environment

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

## 7) Run experiments

### 7.1 Batch experiments (Luigi grid)
Edit `scripts/luigi_grid_run.py` (paths/datasets/models/noise/SNR/methods), then:
```bash
python scripts/luigi_grid_run.py
```

Outputs are written under:
```
outputs/<dataset_name>/
```

### 7.2 Summarize JSON reports → CSV
```bash
python scripts/sum_report.py --root outputs/ds1/ --out outputs/ds1_sum.csv
```

---

## 8) One-shot (fresh machine)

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
