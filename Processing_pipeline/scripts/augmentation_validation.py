from __future__ import annotations
import math
import argparse
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from audiopipe.core_types import Audio
from audiopipe.vad.silero import SileroVAD
import logging

log = logging.getLogger(__name__)

# --- 1. YOUR ORIGINAL UTILITY FUNCTIONS (EXACT) ---

def _repeat_to_length(x: np.ndarray, length: int) -> np.ndarray:
    """Repeat (tile) x from the start until >= length, then truncate."""
    if length <= 0: return np.zeros(0, dtype=np.float32)
    if x.size == 0: return np.zeros(length, dtype=np.float32)
    if x.size >= length: return x[:length].astype(np.float32)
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

# --- 2. YOUR ORIGINAL MIXING FUNCTION (WITH NORMALIZATION ADDED) ---

def mix_speech_and_noise_at_snr(speech: Audio, noise: Audio, snr_db: float, vad: SileroVAD, use_oracle_vad: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if speech.sr != noise.sr: 
        raise ValueError(f"SR mismatch: speech.sr={speech.sr}, noise.sr={noise.sr}")

    sr = speech.sr
    speech_x = speech.samples.astype(np.float32, copy=False)
    noise_x = noise.samples.astype(np.float32, copy=False)

    if use_oracle_vad:
        segs = vad.get_speech_segments(speech)
        mask = _segments_to_mask(segs, sr=sr, length=speech_x.shape[0])
        if not np.any(mask): 
            mask = np.ones(speech_x.shape[0], dtype=bool)
    else:
        mask = np.ones(speech_x.shape[0], dtype=bool)

    noise_seg = _repeat_to_length(noise_x, speech_x.shape[0])

    ps = _rms_power(speech_x[mask])
    pn = _rms_power(noise_seg[mask])

    # Calculate scale factor k
    k = math.sqrt(ps / (pn * (10.0 ** (snr_db / 10.0))))
    noise_scaled = (k * noise_seg).astype(np.float32)

    mixture = (speech_x + noise_scaled).astype(np.float32)
    pn_scaled = _rms_power(noise_scaled[mask])
    measured_snr = float(10.0 * math.log10(_rms_power(speech_x[mask]) / pn_scaled))
    
    return speech_x, noise_scaled, mixture, measured_snr

# --- 3. ARGUMENT HANDLING & BATCH PROCESSING ---

def main():
    parser = argparse.ArgumentParser(description="Exact Original Mixing Flow with Argument Support")
    parser.add_argument("--speech", required=True, help="Path to speech file or directory")
    parser.add_argument("--noise", required=True, help="Path to noise file or directory")
    parser.add_argument("--output", required=True, help="Directory to save plots")
    parser.add_argument("--snrs", type=float, nargs='+', default=[0.0, 5.0, 10.0])
    parser.add_argument("--sr", type=int, default=16000)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    vad = SileroVAD(device="cpu", threshold=0.35)

    # Helper to handle both file and directory inputs
    def get_wavs(path_str):
        p = Path(path_str)
        return [p] if p.is_file() else list(p.glob("*.wav"))

    s_files = get_wavs(args.speech)
    n_files = get_wavs(args.noise)

    for snr in args.snrs:
        for s_path in s_files:
            s_aud = Audio.from_wav_path(str(s_path)).resample(args.sr)
            for n_path in n_files:
                n_aud = Audio.from_wav_path(str(n_path)).resample(args.sr)
                
                # Run the exact original logic
                y_s, y_n, y_m, measured = mix_speech_and_noise_at_snr(s_aud, n_aud, snr, vad)

                # Plotting first 30s
                fig, axes = plt.subplots(2, 3, figsize=(16, 9))
                fig.suptitle(f"SNR: {snr}dB (Measured: {measured:.2f}dB) | {s_path.name}")
                
                for i, (data, label) in enumerate([(y_s, "Speech"), (y_n, "Noise"), (y_m, "Mix")]):
                    d_crop = data[:args.sr * 30]
                    # Waveform
                    librosa.display.waveshow(d_crop, sr=args.sr, ax=axes[0, i])
                    axes[0, i].set_ylim([-1.1, 1.1]) # Lock Y-axis to -1 to 1
                    axes[0, i].set_title(label)
                    # Spectrogram
                    D = librosa.amplitude_to_db(np.abs(librosa.stft(d_crop)), ref=np.max)
                    librosa.display.specshow(D, sr=args.sr, x_axis='time', y_axis='hz', ax=axes[1, i])

                plt.tight_layout()
                plt.savefig(out_dir / f"{snr}dB_{s_path.stem}_vs_{n_path.stem}.jpg")
                plt.close()
                print(f"Processed: {s_path.name} at {snr}dB")

if __name__ == "__main__":
    main()