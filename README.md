# Can you hear the music? — EEG slowing in Alzheimer's disease and frontotemporal dementia

Course project, Signal Processing (UCU). Resting-state, eyes-closed EEG of 36 AD, 23 FTD and 29 healthy
controls (OpenNeuro ds004504, Miltiadous et al., 2023, Data 8(6):95).

Question: is the EEG "slowing" in AD a change of the rhythm (alpha peak) or of the 1/f background
(aperiodic exponent)? And can you hear it?

## Setup

Python 3.12 (tested with 3.12.5).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows - use .venv/bin/python elsewhere
.venv/Scripts/python -c "import openneuro; openneuro.download(dataset='ds004504', target_dir='data/raw/ds004504')"
```

All parameters live in `config.yaml` (seed 42). `data/raw/` is read-only and intermediate results are cached
in `data/interim/`. Scripts that use a cache skip the computation if it exists, pass `--force` to recompute.

## Pipeline

| Script | Step |
|---|---|
| `scripts/00_check_data.py` | dataset check |
| `scripts/01_eda.py` | EDA |
| `scripts/02_preprocess.py --source both` | preprocessing (own vs derivatives) |
| `scripts/03_spectral.py --source deriv\|own` | Welch spectra, band features, IAF |
| `scripts/04_specparam.py --source deriv\|own` | spectral parameterization (periodic vs aperiodic) |
| `scripts/05_timefreq.py --source deriv\|own` | STFT, Morlet, alpha stability |
| `scripts/06_nonlinear.py --source deriv\|own` | entropies, DFA |
| `scripts/07_stats.py --source deriv` | statistics |
| `scripts/08_robustness.py` | robustness grid (96 configurations) |
| `scripts/09_sonify.py` | sonification (+ enhanced listening demo A3) |
| `scripts/11_sex_equivalence.py` | exploratory: sex covariate, equivalence tests |
| `scripts/12_synthetic_exponent.py` | exploratory: AD-like synthetic spectra vs exponent |
| `scripts/13_surrogate_entropy.py` | exploratory: IAAFT surrogate test of entropy |



Order to reproduce everything (bash, on Windows use Git Bash):

```bash
for s in 00_check_data 01_eda; do .venv/Scripts/python scripts/$s.py; done
.venv/Scripts/python scripts/02_preprocess.py --source both
for src in deriv own; do
  for s in 03_spectral 04_specparam 05_timefreq 06_nonlinear; do .venv/Scripts/python scripts/$s.py --source $src; done
done
.venv/Scripts/python scripts/07_stats.py --source deriv
.venv/Scripts/python scripts/08_robustness.py
.venv/Scripts/python scripts/09_sonify.py

for s in 11_sex_equivalence 12_synthetic_exponent 13_surrogate_entropy; do .venv/Scripts/python scripts/$s.py; done
```

`src/` holds side-effect-free computation (`io`, `preprocessing`, `spectral`, `specparam_feats`, `timefreq`,
`nonlinear`, `stats`, `sonify`, `plotting`), scripts are thin wrappers. Feature tables have one row per
participant (`participant_id, group, age, sex, mmse`, then features), missing values are NaN. The per-step
tables (`features_spectral`, `features_specparam`, `features_timefreq`, `features_nonlinear`) also carry
`source = deriv | own`, tables from own preprocessing end in `_own`.

## Results

- `results/tables/` – feature tables and statistics.
- `results/figures/` – all figures as PNG and PDF.
- `results/audio/` – sonified EEG. Start with `A3_enhanced_alternating_CN-AD_44k1.wav` (healthy vs AD,
  alternating), then `A_sequence_CN-FTD-AD_44k1.wav` (CN $\rightarrow$ FTD $\rightarrow$ AD, time compression ×40).

Data licence: CC0 (ds004504).
