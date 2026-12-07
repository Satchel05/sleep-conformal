"""Run the conformal experiments from saved probabilities. Usage: python -m src.experiments"""
import numpy as np
import pandas as pd

from src import config as C
from src.conformal import ClassConditional, SplitConformal, aci_sets, scores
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


AGE_BINS = [0, 50, 70, 200]
AGE_LABELS = ["<50", "50-69", "70+"]


def e3b_age(test: pd.DataFrame) -> pd.DataFrame:
    """Coverage by age group within SC test (and ST for reference), plus an age-overlap comparison."""
    t = test.assign(age_group=pd.cut(test.age, AGE_BINS, right=False, labels=AGE_LABELS))
    by_age = report(t, ["split", "age_group"]).assign(comparison="age_group")
    lo, hi = t[t.split == "st_test"].age.min(), t[t.split == "st_test"].age.max()
    overlap = t[(t.age >= max(lo, 25)) & (t.age <= hi)]
    ov = report(overlap, ["split"]).assign(comparison=f"ages {max(lo, 25)}-{hi} only")
    out = pd.concat([by_age, ov], ignore_index=True)
    out.to_csv(C.RESULTS / "e3b.csv", index=False)
    ps = t.groupby(["split", "subject", "age"]).agg(coverage=("covered", "mean"), avg_size=("size", "mean"))
    ps.reset_index().to_csv(C.RESULTS / "e3b_per_subject.csv", index=False)
    return out


def _cov_size(sets, y):
    return sets[np.arange(len(y)), y].mean(), sets.sum(1).mean()


def e4_methods(df: pd.DataFrame, alpha: float = C.ALPHA, gamma: float = 0.005, k_recal: int = 4,
               n_draws: int = 20) -> pd.DataFrame:
    """Every method on ST: coverage, set size, per-stage coverage."""
    cal = df[df.split == "calib"]
    st = df[df.split == "st_test"].sort_values(["rid", "time_idx"]).reset_index(drop=True)
    Pc, yc, Ps, ys = cal[PCOLS].to_numpy(), cal.y.to_numpy(), st[PCOLS].to_numpy(), st.y.to_numpy()
    rows, sets_by_method = [], {}

    sets_by_method["Split conformal"] = SplitConformal(alpha).fit(Pc, yc).predict(Ps)
    cc = ClassConditional(alpha, C.N_CLASSES).fit(Pc, yc)
    sets_by_method["Per-stage"] = cc.predict(Ps)
    pd.DataFrame({"stage": C.STAGES, "qhat": cc.qhat}).to_csv(C.RESULTS / "per_stage_qhat.csv", index=False)
    s_cal = scores(Pc, yc)
    aci, trace, _ = aci_sets(Ps, ys, st.rid.to_numpy(), s_cal, alpha, gamma)
    sets_by_method["ACI (full feedback)"] = aci
    # Partial feedback: a technician only reviews epochs flagged as uncertain (set size != 1).
    acip, trace_p, labeled = aci_sets(Ps, ys, st.rid.to_numpy(), s_cal, alpha, gamma,
                                      feedback=lambda row: row.sum() != 1)
    sets_by_method["ACI (flagged epochs only)"] = acip
    st[["aci_alpha_t"]] = trace[:, None]
    st[["aci_partial_alpha_t"]] = trace_p[:, None]

    for name, sets in sets_by_method.items():
        d = attach_sets(st, sets)
        r = {"method": name, **report(d).iloc[0].to_dict(),
             **{f"cov_{s}": d[d.y == k].covered.mean() for k, s in enumerate(C.STAGES)},
             "labeled_share": labeled.mean() if "flagged" in name else (1.0 if "ACI" in name else 0.0)}
        rows.append(r)
    # Recalibration: k ST subjects (both nights) join calibration; test on the rest, n_draws times.
    rows.append(_recal_summary(df, k_recal, n_draws, alpha, "SC + k ST", f"Recalibrated (SC + {k_recal} ST)"))
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "e4.csv", index=False)
    # Per-stage sanity check on SC test: each stage should sit near 90%.
    sc = df[df.split == "sc_test"]
    d = attach_sets(sc, cc.predict(sc[PCOLS].to_numpy()))
    pd.concat([report(d).assign(stage="all"), report(d, ["stage"])]).to_csv(
        C.RESULTS / "e4_per_stage_sc_test.csv", index=False)
    st.to_parquet(C.RESULTS / "aci_trace.parquet", index=False)
    return out


def _recal_draws(df, k, n_draws, alpha, pool, method="split", seed=C.SEED):
    """Per-draw coverage/size for recalibration with k ST subjects."""
    cal = df[df.split == "calib"]
    st = df[df.split == "st_test"]
    subj = np.sort(st.subject.unique())
    rng = np.random.default_rng(seed + k)
    rows = []
    for d in range(n_draws if k > 0 else 1):
        pick = rng.choice(subj, k, replace=False) if k > 0 else np.array([])
        add, test = st[st.subject.isin(pick)], st[~st.subject.isin(pick)]
        c = {"SC + k ST": pd.concat([cal, add]), "k ST only": add}[pool]
        if len(c) == 0:
            c = cal
        cp = (SplitConformal(alpha) if method == "split" else ClassConditional(alpha, C.N_CLASSES))
        cp.fit(c[PCOLS].to_numpy(), c.y.to_numpy())
        sets = cp.predict(test[PCOLS].to_numpy())
        y = test.y.to_numpy()
        hit = sets[np.arange(len(y)), y]
        rows.append(dict(k=k, draw=d, pool=pool, method=method, coverage=hit.mean(), avg_size=sets.sum(1).mean(),
                         singleton=(sets.sum(1) == 1).mean(), empty=(sets.sum(1) == 0).mean(),
                         **{f"cov_{s}": hit[y == j].mean() for j, s in enumerate(C.STAGES)},
                         n=len(y), subjects=test.subject.nunique()))
    return pd.DataFrame(rows)


def _recal_summary(df, k, n_draws, alpha, pool, name):
    r = _recal_draws(df, k, n_draws, alpha, pool)
    out = {"method": name, "n": r.n.mean(), "subjects": r.subjects.mean(), "coverage": r.coverage.mean(),
           "avg_size": r.avg_size.mean(), "singleton": r.singleton.mean(), "empty": r["empty"].mean(),
           # interval across the n_draws random choices of k subjects (not a subject bootstrap)
           "cov_lo": r.coverage.quantile(0.025), "cov_hi": r.coverage.quantile(0.975),
           "size_lo": r.avg_size.quantile(0.025), "size_hi": r.avg_size.quantile(0.975),
           **{f"cov_{s}": r[f"cov_{s}"].mean() for s in C.STAGES}, "labeled_share": 0.0}
    return out


def e4r_curve(df, ks=(0, 1, 2, 4, 8), n_draws=20, alpha=C.ALPHA) -> pd.DataFrame:
    """Coverage vs k for SC + k ST (as in the PRD), k ST only, and per-stage SC + k ST."""
    parts = []
    for k in ks:
        parts.append(_recal_draws(df, k, n_draws, alpha, "SC + k ST"))
        parts.append(_recal_draws(df, k, n_draws, alpha, "SC + k ST", method="per_stage"))
        if k > 0:
            parts.append(_recal_draws(df, k, n_draws, alpha, "k ST only"))
    draws = pd.concat(parts, ignore_index=True)
    draws.to_csv(C.RESULTS / "e4r_draws.csv", index=False)
    summ = draws.groupby(["pool", "method", "k"]).agg(
        coverage=("coverage", "mean"), cov_lo=("coverage", lambda x: x.quantile(0.025)),
        cov_hi=("coverage", lambda x: x.quantile(0.975)), avg_size=("avg_size", "mean"),
        cov_REM=("cov_REM", "mean")).reset_index()
    summ.to_csv(C.RESULTS / "e4r.csv", index=False)
    return summ


def run_phase4(alpha: float = C.ALPHA):
    df = load_probs()
    test = pd.read_parquet(C.RESULTS / "sets_split.parquet")
    pd.set_option("display.width", 240)
    e3b = e3b_age(test)
    print("E3b\n" + e3b[["comparison", "split", "age_group", "subjects", "n", "coverage", "cov_lo", "cov_hi",
                          "avg_size"]].round(3).to_string(index=False))
    e4 = e4_methods(df, alpha)
    print("\nE4 (ST)\n" + e4[["method", "subjects", "coverage", "cov_lo", "cov_hi", "avg_size", "singleton",
                              *[f"cov_{s}" for s in C.STAGES], "labeled_share"]].round(3).to_string(index=False))
    sc = pd.read_csv(C.RESULTS / "e4_per_stage_sc_test.csv")
    print("\nPer-stage on SC test\n" + sc[["stage", "coverage", "cov_lo", "cov_hi", "avg_size"]].round(3)
          .to_string(index=False))
    e4r = e4r_curve(df)
    print("\nE4r\n" + e4r.round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    if "--phase4" in sys.argv:
        run_phase4()
    else:
        run()
