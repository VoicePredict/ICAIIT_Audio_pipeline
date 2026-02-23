# tests/test_mix_snr.py
from __future__ import annotations

from audiopipe.core_types import Audio
from audiopipe.vad.silero import SileroVAD

from audiopipe.augment.noise import mix_speech_and_noise_at_snr


def main():
    sr = 16000
    speech = Audio.from_wav_path("data/samples/example.wav").resample(sr)
    noise = Audio.from_wav_path("data/samples/noise.wav").resample(sr)

    vad = SileroVAD(device="cpu", threshold=0.35)
    snd_db = 70.0
    mix, noise_scaled, measured = mix_speech_and_noise_at_snr(
        speech, noise, snr_db=snd_db, vad=vad, use_oracle_vad=True
    )

    print("measured active SNR(dB):", measured)

    assert mix.sr == sr
    assert noise_scaled.sr == sr
    assert mix.samples.shape == speech.samples.shape
    assert noise_scaled.samples.shape == speech.samples.shape

    assert abs(measured - snd_db) < 0.3
    mix.save_wav(f"data/out/mix_{snd_db}.wav")

if __name__ == "__main__":
    main()