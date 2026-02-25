from pathlib import Path
import sys
import os

# Runs both generators:
# - make_paper_figures_styles_v2.py  (tradeoff + baseline/effect-size tables + WER/RTF vs SNR)
# - make_effect_delta_plots_styles_v2.py (paired Δ/ratio plots)
# so that paper_figures_styles/ contains the complete set of outputs.

BASE_DIR = Path(__file__).resolve().parent

# Ensure relative paths in the imported scripts work regardless of where you launch this wrapper from.
os.chdir(BASE_DIR)

sys.path.insert(0, str(BASE_DIR))

import make_paper_figures_styles_v2 as paper
import make_effect_delta_plots_styles_v2 as effects


def main():
    paper.main()
    effects.main()


if __name__ == "__main__":
    main()
