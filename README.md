# Conformal prediction for sleep staging under population shift

Does a sleep-stage classifier's 90% conformal coverage hold on a new patient population?
A 1D CNN is trained on one EEG channel (Fpz-Cz) from Sleep-EDF **Sleep Cassette** (healthy, home)
and its split-conformal sets are tested on **Sleep Telemetry** (sleep complaints, hospital,
one temazepam night and one placebo night per subject).

## Setup
```bash
conda env create -f environment.yml
conda activate sleep-conformal
pytest                                 # synthetic coverage check must pass first
```

## Pipeline
```bash
python -m src.data download            # streams each recording: download -> .npz -> delete EDF (~1.2 GB kept)
python -m src.data summary             # epoch counts and stage distribution per subset
python -m src.data splits              # subject-level, age-stratified split (seed 42)
python -m src.train                    # trains once, writes results/probs.parquet
python -m src.experiments              # E1, E2, E3a + re-split diagnostic -> results/*.csv (seconds)
python -m src.experiments --phase4     # E3b age, E4 methods (per-stage, recalibration, ACI), E4r curve
python -m src.figures                  # figures/*.png
```

## Where each component lives
| Component | File |
| --- | --- |
| Paths, seed, alpha, split shares | `src/config.py` |
| Download, preprocessing, splits | `src/data.py` |
| 1D CNN | `src/model.py` |
| Training + saved probabilities | `src/train.py` |
| Conformal methods (from scratch) | `src/conformal.py` |
| Coverage, set size, bootstrap, Wilcoxon | `src/evaluate.py` |
| Experiments | `src/experiments.py` |
| Figures | `src/figures.py` |
| Tests | `tests/` |

## Notes
- All splits are by subject; both nights of a subject stay together. Calibration subjects are never used
  for training or early stopping.
- ST drug condition is read from `ST-subjects.xls` (placebo/temazepam night columns). The night order
  is counterbalanced, so it cannot be inferred from the night number.
