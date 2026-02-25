# Audio Pipeline

## Setup (Conda + CUDA)

### 1) Create and activate the environment
```bash
conda env create -f environment.yml
conda activate pipeline

2) Install PyTorch (CUDA 12.4 wheels)

bash scripts/install_torch_cu124.sh

3) Install this project (editable)

From the repository root:

python -m pip install -e .

4) Make cuDNN libraries discoverable (required for GPU STT / faster-whisper)

In this environment, cuDNN shared libraries are installed under Python site-packages (nvidia-cudnn-cu12).
You must add that folder to LD_LIBRARY_PATH:

export CUDNN_LIB="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$CUDNN_LIB:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

Tip: If you don’t want to export this every time, add these two lines to your shell profile
or create a conda activate hook.

5) Verify the environment

bash tests/test_environment.sh


⸻

Download models (local, recommended)

Install Hugging Face CLI:

pip install -U "huggingface_hub[cli]"

Create a models directory (example):

mkdir -p ./models

Download faster-whisper large-v3:

huggingface-cli download Systran/faster-whisper-large-v3 \
  --local-dir ./models/faster-whisper-large-v3

Download wav2vec2-base-960h:

huggingface-cli download facebook/wav2vec2-base-960h \
  --local-dir ./models/wav2vec2-base-960h

Notes:
	•	Some huggingface-cli versions do not support --local-dir-use-symlinks. If your CLI supports it
and you want real copies (no symlinks), you can add:
--local-dir-use-symlinks False
	•	If you download into a system path (e.g., /home/fila/models/...), ensure you have write permissions.

⸻

Running the CLI with local models

Experimental (WER + optional noise)

Example: compute WER and add noise at target SNR:

python -m audiopipe.cli2 \
  --audio data/samples/example.wav \
  --ref data/samples/example.txt \
  --experimental \
  --noise-wav data/samples/noise.wav \
  --snr-db -10 \
  --use-oracle-vad true \
  --out outputs/run_exp1 \
  --target-sr 16000 \
  --stt faster-whisper \
  --stt-model ./models/faster-whisper-large-v3 \
  --stt-device cuda \
  --stt-compute-type float16 \
  --vad webrtc \
  --vad-device cpu \
  --denoise none \
  --save-all-steps outputs/run_exp1/steps \
  --save-report outputs/run_exp1/report.json

⸻

Batch experiments (Luigi)

Run the grid (edit dataset paths inside scripts/luigi_grid_run.py first):

python scripts/luigi_grid_run.py

Summarize JSON reports into a CSV table:

python scripts/sum_report.py --root outputs/ds1/ --out outputs/ds1_sum.csv


⸻

One-shot command sequence (fresh machine)

conda env create -f environment.yml
conda activate pipeline
bash scripts/install_torch_cu124.sh
python -m pip install -e .

export CUDNN_LIB="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$CUDNN_LIB:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

bash tests/test_environment.sh
python scripts/luigi_grid_run.py
python scripts/sum_report.py --root outputs/ds1/ --out outputs/ds1_sum.csv


