from __future__ import annotations
import math
import numpy as np
from audiopipe.core_types import Audio
from audiopipe.vad.silero import SileroVAD
import logging
log = logging.getLogger(__name__)

def _repeat_to_length(x: np.ndarray, length: int) -> np.ndarray:
    """Repeat (tile) x from the start until >= length, then truncate."""
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    if x.size == 0:
        return np.zeros(length, dtype=np.float32)
    if x.size >= length:
        return x[:length].astype(np.float32)

    reps = int(math.ceil(length / x.size))
    y = np.tile(x, reps)[:length]
    return y.astype(np.float32)


def _segments_to_mask(segments, sr: int, length: int) -> np.ndarray:
    """segments: list of Segment(start_s, end_s) -> boolean mask length=length"""
    mask = np.zeros(length, dtype=bool)
    for seg in segments:
        s = int(round(seg.start_s * sr))
        e = int(round(seg.end_s * sr))
        s = max(0, min(s, length))
        e = max(0, min(e, length))
        if e > s:
            mask[s:e] = True
    return mask


def _rms_power(x: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)) + eps)


def mix_speech_and_noise_at_snr( speech: Audio, noise: Audio, snr_db: float, vad: SileroVAD, use_oracle_vad: bool = True) -> tuple[Audio, Audio, float]:
    """
    Returns:
      mixture_audio, scaled_noise_audio, measured_active_snr_db
    """
    if speech.sr != noise.sr: raise ValueError(f"SR mismatch: speech.sr={speech.sr}, noise.sr={noise.sr}")

    sr = speech.sr
    speech_x = speech.samples.astype(np.float32, copy=False)
    noise_x = noise.samples.astype(np.float32, copy=False)

    if use_oracle_vad:
        segs = vad.get_speech_segments(speech)  # expects Audio
        mask = _segments_to_mask(segs, sr=sr, length=speech_x.shape[0])
        if not np.any(mask): # fallback: if VAD found nothing, use whole file
            mask = np.ones(speech_x.shape[0], dtype=bool)
    else:
        mask = np.ones(speech_x.shape[0], dtype=bool)

    noise_seg = _repeat_to_length(noise_x, speech_x.shape[0])

    # 3) Measure powers on mask (speech-active region)
    ps = _rms_power(speech_x[mask])
    pn = _rms_power(noise_seg[mask])

    # 4) Scale noise to target SNR on mask:
    # SNR = 10 log10( Ps / Pn_scaled ) => Pn_scaled = Ps / 10^(SNR/10)
    k = math.sqrt(ps / (pn * (10.0 ** (snr_db / 10.0))))
    noise_scaled = (k * noise_seg).astype(np.float32)

    mixture = (speech_x + noise_scaled).astype(np.float32)

    # 6) Measure achieved SNR on mask (after scaling)
    pn_scaled = _rms_power(noise_scaled[mask])
    measured_snr = float(10.0 * math.log10(ps / pn_scaled))
    log.info("Mixing noise: target_snr_db=%.2f, sr=%d, n_samples=%d", snr_db, sr, len(speech.samples))
    log.debug("Oracle mask: active_samples=%d (%.2f%%)", int(mask.sum()), 100.0 * mask.mean())
    log.info("Scale k=%.6f, measured_active_snr_db=%.2f", k, measured_snr)
    return (
        Audio(samples=mixture, sr=sr),
        Audio(samples=noise_scaled, sr=sr),
        measured_snr,
    )


def main():
    sr = 16000
    speech = Audio.from_wav_path("data/samples/example.wav").resample(sr)
    noise = Audio.from_wav_path("data/noise/traffic.wav").resample(sr)
    vad = SileroVAD(device="cpu", threshold=0.35)

    mix, noise_scaled, measured = mix_speech_and_noise_at_snr(
        speech, noise, snr_db=5.0, vad=vad, use_oracle_vad=True
    )

    print("measured active SNR(dB):", measured)

if __name__ == "__main__":
    main()