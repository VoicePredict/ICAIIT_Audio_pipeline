#!/usr/bin/env bash
set -euo pipefail

echo "== Python =="
python -V
which python

echo
echo "== Core deps =="
python -c "import numpy as np; print('numpy ok', np.__version__)"
python -c "import soundfile as sf; print('soundfile ok', sf.__version__)"
python -c "import soxr; print('soxr ok', soxr.__version__)"
python -c "import scipy; print('scipy ok', scipy.__version__)"
python -c "import requests; print('requests ok', requests.__version__)"
python -c "import ctypes; ctypes.CDLL('libcudnn_ops.so.9'); print('cudnn ops OK')"

echo
echo "== VAD =="
python -c "import webrtcvad; print('webrtcvad ok', webrtcvad.__file__)"
python -c "import torch; print('torch ok', torch.__version__, 'cuda', torch.cuda.is_available())"

echo
echo "== STT (faster-whisper) =="
python -c "import ctranslate2; print('ctranslate2 ok', ctranslate2.__version__, 'cuda_devices', ctranslate2.get_cuda_device_count())"
python -c "import faster_whisper; import pkgutil; print('faster-whisper ok')"

echo
echo "== WER =="
python -c "import jiwer; from jiwer import wer; print('jiwer ok', wer('a b', 'a c'))"

echo
echo "== Denoise (DeepFilterNet) =="
python -c "import df, libdf; print('df ok', df.__file__); print('libdf ok', libdf.__file__)"

