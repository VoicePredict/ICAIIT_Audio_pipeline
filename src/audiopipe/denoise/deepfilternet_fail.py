from __future__ import annotations

from typing import Optional

import numpy as np

from audiopipe.core_types import Audio
from audiopipe.denoise.base import BaseDenoiser

from df.enhance import enhance, init_df, load_audio, save_audio
import torch
import torchaudio.functional as TAF



class DeepFilterNetDenoiser(BaseDenoiser):
    
    name = "deepfilternet"
    
    def __init__( self, expected_sr: int = 48000, model: str = "DeepFilterNet3", 
    device: str = "cpu",          # "cpu" / "cuda" this dont do anything for now, but we can add it in the future when we support multiple models and want to load them on different devices.
    ):
        super().__init__(expected_sr=expected_sr, require_mono=True)
        self.model, self.df_state, _ = init_df()
        self.device = device
    def _process_audio(self, audio: Audio, **kwargs) -> Audio:
        x = audio.samples
        if x.dtype != np.float32:
            x = x.astype(np.float32)
        
        xt = torch.from_numpy(x).unsqueeze(0)  # 1 numpy (T,) -> torch (1, T)
        
        df_sr = int(self.expected_sr) # 2 resample to DF sample rate (usually 48k)
        if audio.sr != df_sr:
            xt = TAF.resample(xt, orig_freq=audio.sr, new_freq=df_sr)
        
        #xt = xt.to(self.device) # 3 move to device (doesnot work for now)
        xt = xt.cpu()
        with torch.no_grad():
            yt = enhance(self.model, self.df_state, xt)  
        
        if isinstance(yt, torch.Tensor):# 4) back to cpu numpy (T,)
            y = yt.squeeze(0).detach().cpu().numpy()
        else:
            y = np.asarray(yt).reshape(-1)

        y = y.astype(np.float32, copy=False)

        
        if df_sr != audio.sr: # 5 resample back to original sr so pipeline stays consistent
            yt2 = torch.from_numpy(y).unsqueeze(0)
            yt2 = TAF.resample(yt2, orig_freq=df_sr, new_freq=audio.sr)
            y = yt2.squeeze(0).numpy().astype(np.float32, copy=False)

        return Audio(samples=y, sr=audio.sr)