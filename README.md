# Audio Pipeline



```
conda env create -f environment.yml
conda activate pipeline 
```


```
python -m pip uninstall -y nvidia-cudnn-cu12
conda install -y -c conda-forge cudnn
```



```
python -m audiopipe.cli2   --experimental   --audio data/samples/example.wav   --ref data/samples/example.txt   --noise-wav data/samples/noise.wav   --snr-db 5   --use-oracle-vad true   --save-mix true   --out data/out/exp_snr5   --stt faster-whisper   --stt-model large-v3   --stt-device cuda   --stt-compute-type float16   --vad silero   --vad-device cuda   --vad-threshold 0.35   --denoise deepfilternet   --target-sr 16000
```


## Install models

```
pip install -U "huggingface_hub[cli]"
```

```
huggingface-cli download Systran/faster-whisper-large-v3   --local-dir ./models/faster-whisper-large-v3   --local-dir-use-symlinks False
huggingface-cli download facebook/wav2vec2-base-960h   --local-dir /home/fila/models/wav2vec2-base-960h   --local-dir-use-symlinks False
```

