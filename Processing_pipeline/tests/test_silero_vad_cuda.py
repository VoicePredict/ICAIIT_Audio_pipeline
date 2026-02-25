import os, numpy as np, torch
from audiopipe.core_types import Audio
from audiopipe.vad.silero import SileroVAD

a = Audio.from_wav_path("data/samples/example.wav").resample(16000)
vad = SileroVAD(device="cuda", threshold=0.35)
segs = vad.get_speech_segments(a)
print("ok segs", len(segs))