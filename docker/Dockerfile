
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    software-properties-common ca-certificates git ffmpeg libsndfile1 \
 && add-apt-repository ppa:deadsnakes/ppa \
 && apt-get update && apt-get install -y \
    python3.11 python3.11-venv python3.11-distutils \
 && rm -rf /var/lib/apt/lists/*

# Make python/python3 point to 3.11
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Install pip for python 3.11
RUN python -m ensurepip --upgrade \
 && python -m pip install --upgrade pip

WORKDIR /app

# Torch CUDA 12.4
RUN python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# deps (incl webrtc + setuptools)
RUN python -m pip install \
    "setuptools<82" \
    "numpy==1.26.4" "scipy==1.15.1" "requests==2.32.3" \
    "soundfile==0.13.1" "soxr==0.5.0.post1" \
    "webrtcvad-wheels==2.0.11.post1" \
    "ctranslate2==4.6.0" "faster-whisper==1.1.0" \
    "transformers==4.56.2" "accelerate==1.10.1" "huggingface_hub>=0.34,<1.0" \
    "jiwer==3.1.0" "rich==13.9.4" "luigi==3.6.0" \
    "pandas==2.2.3" "matplotlib==3.10.0" "seaborn==0.13.2" \
    "statsmodels==0.14.4" "patsy==1.0.1" "openpyxl==3.1.5" "xlsxwriter==3.2.2"

RUN pip install --no-cache-dir deepfilternet==0.5.6

COPY pyproject.toml README.md /app/
COPY src /app/src
RUN python -m pip install -e .

# Fail fast
RUN python -c "import sys; print(sys.version); import torch; import ctranslate2; import webrtcvad; print('OK: torch/ctranslate2/webrtcvad')"
RUN python -c "import df; print('df ok')"
ENTRYPOINT ["python", "-m", "audiopipe.cli2"]
