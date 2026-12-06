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

    pd.set_option("display.width", 220)
    cols = ["stage", "n", "subjects", "coverage", "cov_lo", "cov_hi", "avg_size", "singleton", "empty"]
    for name in ("e1", "e2"):
        print(f"\n{name.upper()} ({out[name].test_on.iloc[0]})\n" + out[name][cols].round(3).to_string(index=False))
    print("\nE3a\n" + e3a[["drug"] + cols].round(3).to_string(index=False))
    print("\nE3a paired Wilcoxon (temazepam - placebo)\n" + tests.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    run()
