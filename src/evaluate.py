"""Coverage, set size, subject-level bootstrap and the paired placebo/temazepam test."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import config as C


def attach_sets(df: pd.DataFrame, sets: np.ndarray) -> pd.DataFrame:
    """Add covered / size / in_<stage> columns for a boolean (N, K) set mask."""
    df = df.copy()
    y = df.y.to_numpy()
    df["covered"] = sets[np.arange(len(y)), y]
    df["size"] = sets.sum(1)
    for k, s in enumerate(C.STAGES):
        df[f"in_{s}"] = sets[:, k]
    return df


def summarize(df: pd.DataFrame) -> dict:
    return dict(
        n=len(df),
        subjects=df.subject.nunique(),
        coverage=df.covered.mean(),
        avg_size=df["size"].mean(),
        singleton=(df["size"] == 1).mean(),
        empty=(df["size"] == 0).mean(),
    )


def subject_bootstrap(df: pd.DataFrame, n_boot: int = 1000, seed: int = C.SEED, level: float = 0.95) -> dict:
    """95% intervals for coverage and avg set size, resampling subjects (not epochs)."""
    g = df.groupby("subject").agg(cov=("covered", "sum"), size=("size", "sum"), n=("covered", "size"))
    rng = np.random.default_rng(seed)
    m = len(g)
    counts = rng.multinomial(m, np.full(m, 1 / m), size=n_boot)  # (B, m) resample multiplicities
    n = counts @ g.n.to_numpy()
    cov = counts @ g["cov"].to_numpy() / n
    size = counts @ g["size"].to_numpy() / n
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return dict(cov_lo=np.quantile(cov, lo), cov_hi=np.quantile(cov, hi),
                size_lo=np.quantile(size, lo), size_hi=np.quantile(size, hi))


def report(df: pd.DataFrame, by: list[str] | None = None, n_boot: int = 1000) -> pd.DataFrame:
    """summarize + bootstrap, overall and per group. Adds a per-stage breakdown via by=['stage']."""
    rows = []
    if by is None:
        return pd.DataFrame([{**summarize(df), **subject_bootstrap(df, n_boot)}])
    for keys, grp in df.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), **summarize(grp), **subject_bootstrap(grp, n_boot)})
    return pd.DataFrame(rows)


def per_subject_coverage(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return df.groupby(["subject", *by]).agg(coverage=("covered", "mean"), avg_size=("size", "mean"),
                                            n=("covered", "size")).reset_index()


def paired_wilcoxon(df: pd.DataFrame, stage: str | None = None) -> dict:
    """Per-subject coverage on placebo vs. temazepam nights; Wilcoxon signed-rank on the differences."""
    d = df if stage is None else df[df.stage == stage]
    pc = per_subject_coverage(d, ["drug"]).pivot(index="subject", columns="drug", values="coverage").dropna()
    diff = pc["temazepam"] - pc["placebo"]
    res = wilcoxon(pc["temazepam"], pc["placebo"]) if (diff != 0).any() else None
    return dict(stage=stage or "all", pairs=len(pc), placebo_mean=pc["placebo"].mean(),
                temazepam_mean=pc["temazepam"].mean(), median_diff=diff.median(), mean_diff=diff.mean(),
                n_temazepam_lower=int((diff < 0).sum()),
                W=res.statistic if res else np.nan, p=res.pvalue if res else np.nan)
