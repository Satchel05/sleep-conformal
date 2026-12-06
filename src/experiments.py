"""Run the conformal experiments from saved probabilities. Usage: python -m src.experiments"""
import numpy as np
import pandas as pd

from src import config as C
from src.conformal import SplitConformal
from src.evaluate import attach_sets, paired_wilcoxon, per_subject_coverage, report

PCOLS = [f"p_{s}" for s in C.STAGES]


def load_probs() -> pd.DataFrame:
    df = pd.read_parquet(C.RESULTS / "probs.parquet")
    df["stage"] = pd.Categorical(np.array(C.STAGES)[df.y], categories=C.STAGES)
    return df


def e1_resplit(df: pd.DataFrame, alpha: float = C.ALPHA, n_rep: int = 1000) -> dict:
    """Sanity diagnostic: re-draw which SC subjects calibrate (same count) and which test.

    Epoch-level re-splits check the implementation (should sit at 1 - alpha with tiny spread);
    subject-level re-splits show how far a single subject-level split can land from target.
    """
    pool = df[df.split.isin(["calib", "sc_test"])]
    P, Y, S = pool[PCOLS].to_numpy(), pool.y.to_numpy(), pool.subject.to_numpy()
    n_cal_ep = (df.split == "calib").sum()
    n_cal_subj = df[df.split == "calib"].subject.nunique()
    rng = np.random.default_rng(C.SEED)

    def cov(ci, ti):
        sets = SplitConformal(alpha).fit(P[ci], Y[ci]).predict(P[ti])
        return sets[np.arange(len(ti)), Y[ti]].mean()

    epoch = [cov(*np.split(rng.permutation(len(Y)), [n_cal_ep])) for _ in range(200)]
    subj, subject_level = np.unique(S), []
    for _ in range(n_rep):
        m = np.isin(S, rng.choice(subj, n_cal_subj, replace=False))
        subject_level.append(cov(np.flatnonzero(m), np.flatnonzero(~m)))
    pd.DataFrame({"coverage": subject_level}).to_csv(C.RESULTS / "e1_resplit_subjects.csv", index=False)
    res = dict(epoch_mean=np.mean(epoch), epoch_sd=np.std(epoch), subject_mean=np.mean(subject_level),
               subject_sd=np.std(subject_level), subject_lo=np.quantile(subject_level, 0.025),
               subject_hi=np.quantile(subject_level, 0.975))
    pd.DataFrame([res]).to_csv(C.RESULTS / "e1_resplit.csv", index=False)
    return res


def run(alpha: float = C.ALPHA) -> dict:
    df = load_probs()
    cal = df[df.split == "calib"]
    cp = SplitConformal(alpha).fit(cal[PCOLS].to_numpy(), cal.y.to_numpy())
    print(f"split conformal: n_cal={len(cal)}  qhat={cp.qhat:.4f}")
    test = df[df.split.isin(["sc_test", "st_test"])]
    test = attach_sets(test, cp.predict(test[PCOLS].to_numpy()))
    test.to_parquet(C.RESULTS / "sets_split.parquet", index=False)
    sc, st = test[test.split == "sc_test"], test[test.split == "st_test"]

    # E1 / E2: overall and per stage, with subject-bootstrap CIs
    out = {}
    for name, d in (("e1", sc), ("e2", st)):
        tab = pd.concat([report(d).assign(stage="all"), report(d, ["stage"])], ignore_index=True)
        tab.insert(0, "test_on", d.split.iloc[0])
        tab.to_csv(C.RESULTS / f"{name}.csv", index=False)
        out[name] = tab
    per_subject_coverage(test, ["split"]).to_csv(C.RESULTS / "per_subject_coverage.csv", index=False)

    # E3a: placebo vs. temazepam, paired by subject
    e3a = pd.concat([report(st, ["drug"]).assign(stage="all"), report(st, ["drug", "stage"])], ignore_index=True)
    e3a.to_csv(C.RESULTS / "e3a.csv", index=False)
    paired = per_subject_coverage(st, ["drug"]).assign(stage="all")
    paired = pd.concat([paired, per_subject_coverage(st, ["drug", "stage"])], ignore_index=True)
    paired.to_csv(C.RESULTS / "e3a_paired.csv", index=False)
    tests = pd.DataFrame([paired_wilcoxon(st)] + [paired_wilcoxon(st, s) for s in C.STAGES])
    tests.to_csv(C.RESULTS / "e3a_wilcoxon.csv", index=False)
    out["e3a"], out["e3a_tests"] = e3a, tests

    out["e1_resplit"] = e1_resplit(df, alpha)

    pd.set_option("display.width", 220)
    cols = ["stage", "n", "subjects", "coverage", "cov_lo", "cov_hi", "avg_size", "singleton", "empty"]
    for name in ("e1", "e2"):
        print(f"\n{name.upper()} ({out[name].test_on.iloc[0]})\n" + out[name][cols].round(3).to_string(index=False))
    print("\nE3a\n" + e3a[["drug"] + cols].round(3).to_string(index=False))
    print("\nE1 re-split diagnostic:", {k: round(v, 4) for k, v in out["e1_resplit"].items()})
    print("\nE3a paired Wilcoxon (temazepam - placebo)\n" + tests.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    run()
