from pathlib import Path

from audiopipe.core_types import Audio
from audiopipe.denoise.deepfilternet import DeepFilterNetDenoiser



def main():
    audio = Audio.from_wav_path("data/samples/example.wav")
    #audio48 = audio.resample(48000)
    den = DeepFilterNetDenoiser(device="cpu", expected_sr=48000)

    out = den.process(audio)
    out_dir = Path("data/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    out.save_wav(str(out_dir / "denoised_df.wav"))

    print("ok, wrote:", out_dir / "denoised_df.wav")


if __name__ == "__main__":
    main()