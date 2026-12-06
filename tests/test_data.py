import json

import numpy as np
import pytest

from src import config as C
from src.data import check_splits, epoch_labels, trim_wake


def test_label_mapping():
    desc = ["Sleep stage W", "Sleep stage 1", "Sleep stage 2", "Sleep stage 3",
            "Sleep stage 4", "Sleep stage R", "Movement time", "Sleep stage ?"]
    onsets = np.arange(len(desc)) * 30.0
    labels = epoch_labels(onsets, np.full(len(desc), 30.0), desc, len(desc))
    assert labels.tolist() == [0, 1, 2, 3, 3, 4, -1, -1]


def test_multi_epoch_annotation_and_truncation():
    labels = epoch_labels([0.0, 90.0], [90.0, 600.0], ["Sleep stage W", "Sleep stage 2"], 6)
    assert labels.tolist() == [0, 0, 0, 2, 2, 2]


def test_trim_wake():
    m = C.WAKE_MARGIN_MIN * 2  # epochs in the margin
    labels = np.r_[np.zeros(500), [2, 2, 4], np.zeros(500)].astype(int)
    sl = trim_wake(labels)
    assert (sl.start, sl.stop) == (500 - m, 503 + m)
    kept = labels[sl]
    assert (kept == 0).sum() == 2 * m


def test_check_splits_detects_overlap():
    check_splits({"a": ["SC01"], "b": ["SC02"]})
    with pytest.raises(AssertionError):
        check_splits({"a": ["SC01"], "b": ["SC01"]})


@pytest.mark.skipif(not C.SPLITS_FILE.exists(), reason="splits not built yet")
def test_split_file_has_no_overlap():
    splits = json.loads(C.SPLITS_FILE.read_text())
    check_splits(splits)
    assert all(s.startswith("ST") for s in splits["st_test"])
    assert not any(s.startswith("ST") for k in ("train", "val", "calib", "sc_test") for s in splits[k])
