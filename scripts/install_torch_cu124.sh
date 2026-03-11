#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Python: $(which python)"
echo "[1/3] Pip:    $(which pip)"
python -V

echo "[2/3] Upgrade pip"
python -m pip install --upgrade pip

echo "[3/3] Install PyTorch (CUDA 12.4 wheels)"
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo
echo "=== Verify ==="
python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('torch cuda:', torch.version.cuda); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
