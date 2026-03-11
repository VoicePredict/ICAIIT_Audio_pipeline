from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torchaudio.functional as TAF

from audiopipe.core_types import Audio
from audiopipe.denoise.base import BaseDenoiser

from df.enhance import enhance, init_df


def _fade_window(n: int, fade_n: int) -> torch.Tensor:
    """(n,) float32 window: fade-in/out of length fade_n, middle=1."""
    if fade_n <= 0 or fade_n * 2 >= n:
        return torch.ones(n, dtype=torch.float32)
    w = torch.ones(n, dtype=torch.float32)
    ramp = torch.linspace(0.0, 1.0, steps=fade_n, dtype=torch.float32)
    w[:fade_n] = ramp
    w[-fade_n:] = ramp.flip(0)
    return w


class DeepFilterNetDenoiser(BaseDenoiser):
    name = "deepfilternet"

    def __init__(
        self,
        expected_sr: int = 48000,
        model: str = "DeepFilterNet3",
        device: str = "cpu",   # keep CPU for stability here
        chunk_s: float = 20.0, # 10-30s is a good range
        overlap_s: float = 0.2,
        reset_state_per_chunk: bool = True,
    ):
        super().__init__(expected_sr=expected_sr, require_mono=True)

        # Load model once
        self.model, self.df_state, _ = init_df()

        # For now: force CPU to avoid device mismatch & cuDNN issues on long audio
        self.device = "cpu"

        self.chunk_s = float(chunk_s)
        self.overlap_s = float(overlap_s)
        self.reset_state_per_chunk = bool(reset_state_per_chunk)

    def _enhance_one(self, chunk_1t: torch.Tensor) -> torch.Tensor:
        """
        chunk_1t: torch tensor shape (1, T) on CPU, float32, contiguous.
        returns: torch tensor shape (1, T) on CPU, float32, contiguous.
        """
        if self.reset_state_per_chunk:
            # Most robust: new df_state each chunk.
            # This may re-read some config but avoids state bleed & weirdness.
            _m, df_state, _ = init_df()
            df_state_local = df_state
        else:
            df_state_local = self.df_state

        with torch.no_grad():
            y = enhance(self.model, df_state_local, chunk_1t)

        if isinstance(y, torch.Tensor):
            return y.detach().to("cpu").float().contiguous()
        return torch.from_numpy(np.asarray(y, dtype=np.float32)).view(1, -1).contiguous()

    def _process_audio(self, audio: Audio, **kwargs) -> Audio:
        x = audio.samples
        if x.dtype != np.float32:
            x = x.astype(np.float32)

        # 1) numpy -> torch (1, T)
        xt = torch.from_numpy(x).unsqueeze(0).contiguous()

        # 2) resample to DF sr (48k)
        df_sr = int(self.expected_sr)
        if audio.sr != df_sr:
            xt = TAF.resample(xt, orig_freq=audio.sr, new_freq=df_sr).contiguous()

        # 3) force CPU
        xt = xt.to("cpu").contiguous()

        T = int(xt.shape[-1])
        if T == 0:
            return Audio(samples=np.zeros(0, dtype=np.float32), sr=audio.sr)

        # chunk params
        chunk_len = max(1, int(round(self.chunk_s * df_sr)))
        overlap_len = int(round(self.overlap_s * df_sr))
        overlap_len = max(0, min(overlap_len, chunk_len - 1))
        hop = max(1, chunk_len - overlap_len)

        # If short enough: do single shot (like your original)
        if T <= chunk_len:
            yt = self._enhance_one(xt)
            y_df = yt.squeeze(0).cpu().numpy().astype(np.float32, copy=False)

            if df_sr != audio.sr:
                y_t = torch.from_numpy(y_df).unsqueeze(0)
                y_t = TAF.resample(y_t, orig_freq=df_sr, new_freq=audio.sr).contiguous()
                y = y_t.squeeze(0).numpy().astype(np.float32, copy=False)
            else:
                y = y_df
            return Audio(samples=y, sr=audio.sr)

        # 4) overlap-add buffers on CPU
        out = torch.zeros((1, T), dtype=torch.float32, device="cpu")
        wsum = torch.zeros((1, T), dtype=torch.float32, device="cpu")

        # fade window
        fade_n = min(overlap_len // 2, int(0.05 * df_sr))  # cap ~50ms
        win = _fade_window(chunk_len, fade_n).view(1, -1)  # (1, chunk_len)

        # 5) process chunks
        pos = 0
        while pos < T:
            end = min(T, pos + chunk_len)
            chunk = xt[:, pos:end]  # (1, <=chunk_len)

            # pad last chunk
            if chunk.shape[-1] < chunk_len:
                pad = chunk_len - int(chunk.shape[-1])
                chunk = torch.nn.functional.pad(chunk, (0, pad)).contiguous()
            else:
                chunk = chunk.contiguous()

            ychunk = self._enhance_one(chunk)[:, :chunk_len]  # (1, chunk_len)

            # apply window
            ychunk_w = (ychunk * win).contiguous()

            # add only real part (no padded tail)
            real_len = end - pos
            out[:, pos:end] += ychunk_w[:, :real_len]
            wsum[:, pos:end] += win[:, :real_len]

            pos += hop

        # 6) normalize
        y_df = (out / torch.clamp(wsum, min=1e-8)).squeeze(0).cpu().numpy().astype(np.float32, copy=False)

        # 7) resample back to original sr
        if df_sr != audio.sr:
            y_t = torch.from_numpy(y_df).unsqueeze(0)
            y_t = TAF.resample(y_t, orig_freq=df_sr, new_freq=audio.sr).contiguous()
            y = y_t.squeeze(0).numpy().astype(np.float32, copy=False)
        else:
            y = y_df

        return Audio(samples=y, sr=audio.sr)