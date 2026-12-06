"""Download, preprocess and split Sleep-EDF Expanded.

Usage:
    python -m src.data download     # stream every recording: download -> .npz -> delete EDF
    python -m src.data summary      # per-subset epoch counts and stage distribution
    python -m src.data splits       # subject-level split file (fixed seed)
"""
import argparse
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

from src import config as C

# ---------------------------------------------------------------- metadata


def _download(url: str, dest) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            shutil.copyfileobj(r.raw, f, length=1 << 20)
    tmp.rename(dest)


def fetch_metadata() -> None:
    for name in ("SC-subjects.xls", "ST-subjects.xls"):
        dest = C.META / name
        if not dest.exists() or dest.stat().st_size == 0:
            _download(f"{C.BASE_URL}/{name}", dest)


def load_sc_meta() -> pd.DataFrame:
    """One row per SC recording: subject, night, age, sex."""
    df = pd.read_excel(C.META / "SC-subjects.xls", engine="xlrd")
    df.columns = [str(c).strip().lower() for c in df.columns]
    need = {"subject", "night", "age", "sex (f=1)"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"SC-subjects.xls: missing columns {missing}; got {list(df.columns)}")
    out = pd.DataFrame({
        "subject": df["subject"].astype(int),
        "night": df["night"].astype(int),
        "age": df["age"].astype(int),
        "sex": np.where(df["sex (f=1)"].astype(int) == 1, "F", "M"),
    })
    return out


def load_st_meta() -> pd.DataFrame:
    """One row per ST recording: subject, night, age, sex, drug.

    The drug condition is read from the placebo / temazepam night columns of
    ST-subjects.xls, never inferred from the night number.
    """
    raw = pd.read_excel(C.META / "ST-subjects.xls", header=None, engine="xlrd")
    # The sheet has two header rows: the first names the night blocks
    # ("Placebo night", "Temazepam night"), the second names the fields.
    top = raw.iloc[0].ffill().astype(str).str.strip().str.lower()
    sub = raw.iloc[1].astype(str).str.strip().str.lower()
    cols = [f"{t}|{s}" for t, s in zip(top, sub)]
    body = raw.iloc[2:].reset_index(drop=True)
    body.columns = cols

    def find(field, block=""):
        # field must equal the second-row header exactly; block must appear in the first row.
        hits = [c for c in cols if c.split("|")[1] == field and block in c.split("|")[0]]
        if len(hits) != 1:
            raise ValueError(f"ST-subjects.xls: expected one column {block!r}|{field!r}, got {hits}; all: {cols}")
        return hits[0]

    c_subj = find("nr")
    c_age = find("age")
    c_sex = find("m1/f2")
    c_plac = find("night nr", "placebo")
    c_tema = find("night nr", "temazepam")
    body = body.dropna(subset=[c_subj])
    rows = []
    for _, r in body.iterrows():
        subj, age = int(r[c_subj]), int(r[c_age])
        sex = "M" if int(r[c_sex]) == 1 else "F"
        p, t = int(r[c_plac]), int(r[c_tema])
        if {p, t} != {1, 2}:
            raise ValueError(f"ST subject {subj}: placebo night {p}, temazepam night {t}")
        rows.append(dict(subject=subj, night=p, age=age, sex=sex, drug="placebo"))
        rows.append(dict(subject=subj, night=t, age=age, sex=sex, drug="temazepam"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- file listing


def list_recordings(subset: str) -> list[dict]:
    """Pair each PSG file with its hypnogram using the 7-character recording id."""
    folder = C.SUBSETS[subset]
    html = requests.get(f"{C.INDEX_URL}/{folder}/", timeout=60).text
    files = sorted(set(re.findall(r'href="([^"/]+\.edf)"', html)))
    psg = {f[:7]: f for f in files if f.endswith("-PSG.edf")}
    hyp = {f[:7]: f for f in files if f.endswith("-Hypnogram.edf")}
    recs = []
    for rid in sorted(psg):
        if rid not in hyp:
            print(f"warning: no hypnogram for {psg[rid]}", file=sys.stderr)
            continue
        recs.append(dict(
            rid=rid, subset=subset, folder=folder, psg=psg[rid], hyp=hyp[rid],
            # SC4ssN / ST7ssN: ss = subject number, N = night
            subject=int(rid[3:5]), night=int(rid[5]),
        ))
    return recs


# ---------------------------------------------------------------- preprocessing


def epoch_labels(onsets, durations, descriptions, n_epochs: int) -> np.ndarray:
    """Expand hypnogram annotations to one label per 30-s epoch (-1 = M, ?, or unscored)."""
    labels = np.full(n_epochs, -1, dtype=np.int64)
    for on, dur, desc in zip(onsets, durations, descriptions):
        lab = C.LABEL_MAP.get(desc, -1)
        start = int(round(on / C.EPOCH_SEC))
        stop = min(start + int(round(dur / C.EPOCH_SEC)), n_epochs)
        if start < n_epochs and stop > start:
            labels[start:stop] = lab
    return labels


def trim_wake(labels: np.ndarray, margin_min: int = C.WAKE_MARGIN_MIN) -> slice:
    """Slice keeping `margin_min` minutes before the first and after the last sleep epoch."""
    sleep = np.flatnonzero((labels >= 1) & (labels <= 4))
    if len(sleep) == 0:
        raise ValueError("recording has no sleep epochs")
    m = margin_min * 60 // C.EPOCH_SEC
    return slice(max(sleep[0] - m, 0), min(sleep[-1] + m + 1, len(labels)))


def preprocess_recording(psg_path, hyp_path):
    """Return (epochs float16 (N, 3000), labels (N,), time_idx (N,))."""
    import mne

    raw = mne.io.read_raw_edf(psg_path, include=[C.CHANNEL], preload=True, verbose="error")
    if raw.info["sfreq"] != C.SFREQ:
        raise ValueError(f"{psg_path.name}: sfreq {raw.info['sfreq']} != {C.SFREQ}")
    sig = raw.get_data()[0]
    ann = mne.read_annotations(hyp_path)
    n_epochs = len(sig) // C.EPOCH_LEN
    labels = epoch_labels(ann.onset, ann.duration, ann.description, n_epochs)
    keep = trim_wake(labels)
    idx = np.arange(n_epochs)[keep]
    labels = labels[keep]
    valid = labels >= 0
    idx, labels = idx[valid], labels[valid]
    epochs = sig[: n_epochs * C.EPOCH_LEN].reshape(n_epochs, C.EPOCH_LEN)[idx]
    epochs = (epochs - epochs.mean()) / epochs.std()
    return epochs.astype(np.float16), labels, idx


def process_one(rec: dict, meta: pd.DataFrame) -> str:
    out = C.PROCESSED / f"{rec['rid']}.npz"
    if out.exists():
        return f"skip {rec['rid']}"
    m = meta[(meta.subject == rec["subject"]) & (meta.night == rec["night"])]
    if len(m) != 1:
        raise ValueError(f"{rec['rid']}: {len(m)} metadata rows")
    m = m.iloc[0]
    paths = []
    try:
        for key in ("psg", "hyp"):
            p = C.RAW / rec[key]
            _download(f"{C.BASE_URL}/{rec['folder']}/{rec[key]}", p)
            paths.append(p)
        x, y, t = preprocess_recording(*paths)
    finally:
        for p in paths:
            p.unlink(missing_ok=True)
    np.savez(
        out, x=x, y=y, time_idx=t,
        subject=f"{rec['subset']}{rec['subject']:02d}", night=rec["night"],
        age=int(m.age), sex=m.sex, subset=rec["subset"],
        drug=m.get("drug", "none") if rec["subset"] == "ST" else "none",
        rid=rec["rid"],
    )
    return f"done {rec['rid']}: {len(y)} epochs"


def download_all(workers: int = 4) -> None:
    fetch_metadata()
    jobs = [(r, load_sc_meta()) for r in list_recordings("SC")]
    jobs += [(r, load_st_meta()) for r in list_recordings("ST")]
    print(f"{len(jobs)} recordings", flush=True)
    failures = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(process_one, r, m): r["rid"] for r, m in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                print(f"[{i}/{len(jobs)}] {f.result()}", flush=True)
            except Exception as e:  # keep going; report at the end
                failures.append(futs[f])
                print(f"[{i}/{len(jobs)}] FAIL {futs[f]}: {e}", flush=True)
            free = shutil.disk_usage(C.DATA).free / 1e9
            if free < 2:
                print(f"STOP: only {free:.1f} GB free", flush=True)
                ex.shutdown(cancel_futures=True)
                break
    if failures:
        print(f"failed: {failures}", flush=True)


# ---------------------------------------------------------------- loading


def recording_index() -> pd.DataFrame:
    """One row per processed recording (metadata only, no signals)."""
    rows = []
    for p in sorted(C.PROCESSED.glob("*.npz")):
        with np.load(p) as z:
            rows.append(dict(
                rid=str(z["rid"]), subject=str(z["subject"]), night=int(z["night"]),
                age=int(z["age"]), sex=str(z["sex"]), subset=str(z["subset"]),
                drug=str(z["drug"]), n_epochs=len(z["y"]),
                **{f"n_{s}": int((z["y"] == k).sum()) for k, s in enumerate(C.STAGES)},
            ))
    return pd.DataFrame(rows)


def load_split(split: str, with_x: bool = True):
    """Concatenate every recording in `split`. Returns (x or None, metadata DataFrame)."""
    splits = json.loads(C.SPLITS_FILE.read_text())
    subjects = set(splits[split])
    xs, metas = [], []
    for p in sorted(C.PROCESSED.glob("*.npz")):
        with np.load(p) as z:
            if str(z["subject"]) not in subjects:
                continue
            n = len(z["y"])
            if with_x:
                xs.append(z["x"])
            metas.append(pd.DataFrame({
                "y": z["y"], "time_idx": z["time_idx"],
                "subject": str(z["subject"]), "night": int(z["night"]),
                "age": int(z["age"]), "sex": str(z["sex"]), "subset": str(z["subset"]),
                "drug": str(z["drug"]), "rid": str(z["rid"]), "split": split,
            }, index=range(n)))
    meta = pd.concat(metas, ignore_index=True)
    x = np.concatenate(xs) if with_x else None
    return x, meta


# ---------------------------------------------------------------- splits


def make_splits(seed: int = C.SEED) -> dict:
    """Subject-level, age-stratified SC split; all ST subjects form st_test."""
    idx = recording_index()
    sc = idx[idx.subset == "SC"].groupby("subject").age.first().reset_index()
    rng = np.random.default_rng(seed)
    sc["age_bin"] = pd.qcut(sc.age, 5, labels=False, duplicates="drop")
    names = list(C.SPLIT_SHARES)
    shares = np.array(list(C.SPLIT_SHARES.values()))
    splits = {n: [] for n in names}
    # Within each age bin, shuffle and cut by share, rounding cumulatively.
    for _, grp in sc.groupby("age_bin"):
        subj = grp.subject.to_numpy()
        rng.shuffle(subj)
        cuts = np.round(np.cumsum(shares) * len(subj)).astype(int)
        for name, a, b in zip(names, np.r_[0, cuts[:-1]], cuts):
            splits[name] += sorted(subj[a:b].tolist())
    splits["st_test"] = sorted(idx[idx.subset == "ST"].subject.unique().tolist())
    check_splits(splits)
    C.SPLITS_FILE.write_text(json.dumps(splits, indent=1))
    return splits


def check_splits(splits: dict) -> None:
    seen = {}
    for name, subj in splits.items():
        for s in subj:
            if s in seen:
                raise AssertionError(f"subject {s} in both {seen[s]} and {name}")
            seen[s] = name


def summary() -> pd.DataFrame:
    idx = recording_index()
    cols = ["n_epochs"] + [f"n_{s}" for s in C.STAGES]
    g = idx.groupby("subset").agg(
        recordings=("rid", "count"), subjects=("subject", "nunique"), **{c: (c, "sum") for c in cols}
    )
    for s in C.STAGES:
        g[f"pct_{s}"] = (100 * g[f"n_{s}"] / g.n_epochs).round(1)
    g.to_csv(C.RESULTS / "data_summary.csv")
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "summary", "splits"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "download":
        download_all(a.workers)
    elif a.cmd == "summary":
        pd.set_option("display.width", 200)
        print(summary().T)
    else:
        s = make_splits()
        idx = recording_index().set_index("subject")
        for k, v in s.items():
            ages = idx.loc[v].age
            print(f"{k:8s} {len(v):3d} subjects  age {ages.min()}-{ages.max()}")
