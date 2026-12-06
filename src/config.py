"""Paths, seed, alpha and split shares shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
META = DATA / "meta"
SPLITS_FILE = DATA / "splits.json"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# PhysioNet redirects every file to this S3 mirror.
BASE_URL = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0"
INDEX_URL = "https://physionet.org/files/sleep-edfx/1.0.0"
SUBSETS = {"SC": "sleep-cassette", "ST": "sleep-telemetry"}

SEED = 42
ALPHA = 0.1

CHANNEL = "EEG Fpz-Cz"
SFREQ = 100
EPOCH_SEC = 30
EPOCH_LEN = SFREQ * EPOCH_SEC  # 3000 samples
WAKE_MARGIN_MIN = 30

STAGES = ["W", "N1", "N2", "N3", "REM"]
N_CLASSES = len(STAGES)
# Hypnogram annotation -> class index; M and ? are dropped.
LABEL_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}

SPLIT_SHARES = {"train": 0.5, "val": 0.1, "calib": 0.2, "sc_test": 0.2}

for _p in (RAW, PROCESSED, META, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
