# Audio Pipeline: Noise-Robust ASR Benchmark

Framework for **comparative evaluation of speech recognition pipelines under controlled noise**.  
Runs a full combinatorial grid of **Noise Suppression → VAD → STT** methods across multiple SNR levels, reports WER and RTF, and then quantifies method impact using Factorial ANOVA (with repeated-measures blocking) and Mixed-effects models (MixedLM) + ICC.

---
## Repository structure
```
.
├── README.md
├── Processing_pipeline/                   # Run the pipeline: noise → VAD → STT → WER/RTF
│   ├── environment.yml                    # Conda environment definition
│   ├── pyproject.toml                     # Python package/project config
│   ├── data/samples/                      # Minimal sample inputs
│   ├── scripts/                           # Entry scripts for experiments + summaries
│   │   ├── install_torch_cu124.sh         # Install PyTorch CUDA 12.4 wheels
│   │   ├── luigi_grid_run.py              # Main grid runner (paths/models/SNR/methods)
│   │   └── sum_report.py                  # Aggregate JSON reports → CSV
│   ├── src/audiopipe/                     # Pipeline implementation
│   │   ├── cli2.py                        # CLI entrypoint
│   │   ├── pipeline/                      # Orchestration/runner/results
│   │   ├── augment/noise.py               # Noise mixing at target SNR
│   │   ├── denoise/                       # none, deepfilternet
│   │   ├── vad/                           # none, silero, webrtc
│   │   ├── stt/                           # wav2vec2, faster-whisper
│   │   └── metrics/wer.py                 # WER computation
│   ├── tests/
│   │   └── test_environment.sh            # Environment sanity-check (CUDA/cuDNN/deps)
│   └── docker/
│   └── Manifest-Used_Audio.csv            # List of audio files used for the article
│       └── Dockerfile
└── Factor_analysis/                                     # Post-run factor impact analysis
    ├── pipeline_analysis.py                             # Main analysis (ANOVA / MixedLM / ICC)
    └── Figures/                                         # Figures/tables for reporting/paper
        ├── make_paper_figures_styles_v2.py              # eta² influence + heatmaps + tables
        ├── make_factor_influence.py                     # factor influence including SNR
        ├── make_mixedlm_icc_summary.py                  # MixedLM + ICC outputs (tables/plots)
        └── make_effect_delta_plots_styles_v2.py         # Final paper-ready plots 
```
---
## 1) Experiment description

### Goal
Evaluate how different preprocessing and recognition choices affect:

- **Accuracy**: **WER** (Word Error Rate)
- **Speed**: **RTF** (Real-Time Factor)

### Experimental idea
1. Start with clean speech audio.
2. Mix each utterance with a noise recording at a specified SNR (typically 0–70 dB).
3. Run all pipeline combinations (denoise/VAD/STT).
4. Compare predicted transcripts against ground truth transcripts.
5. Compute WER/RTF for each run and then estimate how each method contributes to performance differences.

---

## 2) Pipeline and methods

### Pipeline
```
Noise Suppression  →  VAD  →  STT
```

### Supported methods

**Noise Suppression**
- `none`
- `deepfilternet`

**VAD (Voice Activity Detection)**
- `none`
- `silero`
- `webrtc`

**STT (Speech-to-Text)**
- `wav2vec2`
- `faster-whisper`

### Grid size
All combinations are evaluated:
```
2 (denoise) × 3 (vad) × 2 (stt) = 12 pipelines
```
Each pipeline is evaluated at each configured SNR value.

---

## 3) Metrics

### WER (Word Error Rate)
Computed by comparing the model transcript to the ground truth `.txt`.

### RTF (Real-Time Factor)
Defined as:
```
RTF = processing_time_seconds / audio_duration_seconds
```
Lower RTF means faster processing.

---

## 4) Statistical attribution of method impact

After collecting WER/RTF for the full grid, the project supports analyzing the contribution of each method (and interactions) using:

- **Factorial ANOVA with repeated-measures blocking**
  - Treat each audio file (utterance) as a repeated-measure block to control for per-utterance difficulty.
  - Estimate main effects (e.g., VAD type) and interactions (e.g., Denoise × STT).

- **Mixed-effects model (MixedLM)**
  - Fixed effects: method choices (denoise, VAD, STT, SNR; plus interactions if needed).
  - Random effects: per-utterance (and optionally per-speaker) intercepts to model repeated measures.

- **ICC (Intraclass Correlation Coefficient)**
  - Quantifies how much variance is explained by between-block differences vs within-block differences:

$$
ICC = \frac{\sigma^2_{\text{between}}}{\sigma^2_{\text{between}} + \sigma^2_{\text{within}}}
$$

## Acknowledgments
Co-funded by the **European Regional Development Fund (ERDF/EFRE)** and the **State of Saxony-Anhalt** under the programme *Sachsen-Anhalt WISSENSCHAFT Forschung und Innovation (EFRE) 2021–2027*, project **ReSeDiUm** (grant no. **ZS/2023/12/182669**).
