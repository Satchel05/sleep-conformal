"""Every figure, rebuilt from results/*.csv and parquet. Usage: python -m src.figures"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#9a9893", "#0b0b0b", "#52514e"
TARGET = 1 - C.ALPHA
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e5e0", "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def target_line(ax):
    ax.axhline(TARGET, ls="--", lw=1.2, color=INK, zorder=1)
    ax.text(ax.get_xlim()[1], TARGET, " 90% target", va="center", ha="left", fontsize=8, color=INK)


def fig_shift():
    """E1 vs E2: coverage per stage, SC test vs ST, with subject-bootstrap CIs and set sizes."""
    e1, e2 = pd.read_csv(C.RESULTS / "e1.csv"), pd.read_csv(C.RESULTS / "e2.csv")
    groups = ["all"] + C.STAGES
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for tab, dx, color, label in ((e1, -0.15, BLUE, "SC test (home, healthy)"),
                                  (e2, 0.15, ORANGE, "ST (hospital, sleep complaints)")):
        t = tab.set_index("stage").loc[groups]
        err = np.vstack([t.coverage - t.cov_lo, t.cov_hi - t.coverage])
        ax.errorbar(x + dx, t.coverage, yerr=err, fmt="o", ms=7, color=color, ecolor=color,
                    elinewidth=2, capsize=0, label=label, zorder=3)
        for xi, lo, s in zip(x + dx, t.cov_lo, t.avg_size):
            ax.text(xi, lo - 0.012, f"{s:.2f}", ha="center", va="top", fontsize=7, color=MUTED)
    ax.set_xticks(x, ["All epochs"] + C.STAGES)
    lo = min(e1.cov_lo.min(), e2.cov_lo.min())
    ax.set_ylim(max(0, lo - 0.08), 1.01)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    target_line(ax)
    ax.set_ylabel("Coverage (true stage in set)")
    ax.set_title("Split conformal calibrated on SC: coverage by stage", loc="left", fontsize=11, color=INK)
    ax.text(0, -0.17, "Grey numbers under each point: average set size. Error bars: 95% subject-level bootstrap.",
            transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(C.FIGURES / "e1_e2_shift.png")
    plt.close(fig)


def fig_drug():
    """E3a: paired placebo vs temazepam coverage, one line per subject, overall and per stage."""
    paired = pd.read_csv(C.RESULTS / "e3a_paired.csv")
    tests = pd.read_csv(C.RESULTS / "e3a_wilcoxon.csv").set_index("stage")
    panels = ["all"] + C.STAGES
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 3.4), sharey=True)
    ymin = 1.0
    for ax, st in zip(axes, panels):
        p = paired[paired.stage == st].pivot(index="subject", columns="drug", values="coverage").dropna()
        ymin = min(ymin, p.min().min())
        for _, r in p.iterrows():
            ax.plot([0, 1], [r.placebo, r.temazepam], color=GRAY, lw=0.8, alpha=0.6, zorder=2)
        ax.scatter(np.zeros(len(p)), p.placebo, s=12, color=BLUE, zorder=3)
        ax.scatter(np.ones(len(p)), p.temazepam, s=12, color=ORANGE, zorder=3)
        ax.plot([0, 1], [p.placebo.mean(), p.temazepam.mean()], color=INK, lw=2, zorder=4)
        ax.set_xticks([0, 1], ["Placebo", "Temaz."])
        ax.set_xlim(-0.35, 1.35)
        ax.axhline(TARGET, ls="--", lw=1.2, color=INK, zorder=1)
        t = tests.loc[st]
        ax.set_title(f"{'All epochs' if st == 'all' else st}\np = {t.p:.3f} (n={int(t.pairs)})", fontsize=9)
    axes[0].set_ylabel("Per-subject coverage")
    axes[0].set_ylim(max(0, ymin - 0.03), 1.01)
    fig.suptitle("Placebo vs. temazepam nights (ST, paired by subject; black = mean, dashed = 90%)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "e3a_drug.png")
    plt.close(fig)


def fig_drug_overall():
    """Compact E3a for slides: all epochs only, one line per subject."""
    paired = pd.read_csv(C.RESULTS / "e3a_paired.csv")
    t = pd.read_csv(C.RESULTS / "e3a_wilcoxon.csv").set_index("stage").loc["all"]
    p = paired[paired.stage == "all"].pivot(index="subject", columns="drug", values="coverage").dropna()
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    for _, r in p.iterrows():
        ax.plot([0, 1], [r.placebo, r.temazepam], color=GRAY, lw=1, alpha=0.7, zorder=2)
    ax.scatter(np.zeros(len(p)), p.placebo, s=36, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    ax.scatter(np.ones(len(p)), p.temazepam, s=36, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3)
    ax.plot([0, 1], [p.placebo.mean(), p.temazepam.mean()], color=INK, lw=2.5, zorder=4)
    for x, v in ((0, p.placebo.mean()), (1, p.temazepam.mean())):
        ax.text(x + (-0.1 if x == 0 else 0.1), v, f"{v:.1%}", ha="right" if x == 0 else "left", va="center",
                fontsize=10, color=INK, fontweight="bold")
    ax.set_xticks([0, 1], ["Placebo night", "Temazepam night"])
    ax.set_xlim(-0.45, 1.45)
    ax.axhline(TARGET, ls="--", lw=1.2, color=INK, zorder=1)
    ax.set_ylabel("Per-subject coverage")
    ax.set_title(f"22 ST subjects, paired · Wilcoxon p = {t.p:.2f}", fontsize=10, loc="left")
    fig.savefig(C.FIGURES / "e3a_overall.png")
    plt.close(fig)


def fig_example_night(rid: str | None = None):
    """One ST night: true stage, CNN prediction, and prediction-set size underneath."""
    d = pd.read_parquet(C.RESULTS / "sets_split.parquet")
    d = d[d.subset == "ST"]
    if rid is None:  # a placebo night whose coverage is close to the ST median
        cov = d[d.drug == "placebo"].groupby("rid").covered.mean()
        rid = (cov - cov.median()).abs().idxmin()
    n = d[d.rid == rid].sort_values("time_idx")
    hours = (n.time_idx - n.time_idx.min()) * C.EPOCH_SEC / 3600
    pred = n[[f"p_{s}" for s in C.STAGES]].to_numpy().argmax(1)
    order = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}  # hypnogram convention: W at top, N3 at bottom
    ylab = ["N3", "N2", "N1", "REM", "W"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    a1.step(hours, [order[v] for v in n.y], where="post", color=INK, lw=1.4, label="Human scorer")
    a1.step(hours, [order[v] + 0.12 for v in pred], where="post", color=ORANGE, lw=1, alpha=0.9, label="CNN")
    miss = ~n.covered.to_numpy()
    a1.scatter(hours[miss], [order[v] for v in n.y[miss]], marker="x", s=14, color="#e34948",
               label="True stage not in set", zorder=4)
    a1.set_yticks(range(5), ylab)
    a1.grid(False)
    a1.legend(loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(1, 1.22))
    m = n.iloc[0]
    a1.set_title(f"Example night: {m.subject} night {m.night} ({m.drug}), coverage {n.covered.mean():.0%}",
                 loc="left", fontsize=11)
    cmap = matplotlib.colors.ListedColormap(["#ffffff", "#c6dbf3", "#7eaee8", "#2a78d6", "#184f92", "#0b2b55"])
    im = a2.imshow(n["size"].to_numpy()[None, :], aspect="auto", cmap=cmap, vmin=-0.5, vmax=5.5,
                   extent=[hours.min(), hours.max() + C.EPOCH_SEC / 3600, 0, 1], interpolation="nearest")
    a2.set_yticks([])
    a2.grid(False)
    a2.set_ylabel("Set\nsize", rotation=0, ha="right", va="center", fontsize=9)
    a2.set_xlabel("Hours since start of kept recording")
    cb = fig.colorbar(im, ax=[a1, a2], ticks=range(6), fraction=0.025, pad=0.01)
    cb.set_label("Set size", fontsize=8)
    fig.savefig(C.FIGURES / "example_night.png")
    plt.close(fig)


def fig_confusion():
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, split in zip(axes, ("sc_test", "st_test")):
        cm = pd.read_csv(C.RESULTS / f"confusion_{split}.csv", index_col=0).to_numpy()
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(5), C.STAGES)
        ax.set_yticks(range(5), C.STAGES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.grid(False)
        ax.set_title({"sc_test": "SC test", "st_test": "ST"}[split] + " (row-normalized)", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "confusion.png")
    plt.close(fig)


def fig_age():
    """E3b: per-subject coverage vs age, SC test vs ST. Is the ST drop explained by age?"""
    ps = pd.read_csv(C.RESULTS / "e3b_per_subject.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for split, color, label in (("sc_test", BLUE, "SC test (home, healthy)"),
                                ("st_test", ORANGE, "ST (hospital, sleep complaints)")):
        d = ps[ps.split == split]
        ax.scatter(d.age, d.coverage, s=40, color=color, edgecolor="white", linewidth=1.5, label=label, zorder=3)
        if len(d) > 2:
            b = np.polyfit(d.age, d.coverage, 1)
            xs = np.linspace(d.age.min(), d.age.max(), 2)
            ax.plot(xs, np.polyval(b, xs), color=color, lw=2, alpha=0.8, zorder=2)
    ax.set_xlim(ps.age.min() - 4, ps.age.max() + 4)
    target_line(ax)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Per-subject coverage")
    ax.set_title("Coverage by age: the ST gap is not explained by age", loc="left", fontsize=11)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(C.FIGURES / "e3b_age.png")
    plt.close(fig)


def fig_methods():
    """E4: coverage vs average set size on ST, one point per method."""
    e4 = pd.read_csv(C.RESULTS / "e4.csv")
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.grid(axis="x", color="#e6e5e0", lw=0.8)
    for _, r in e4.iterrows():
        xerr = [[r.avg_size - r.size_lo], [r.size_hi - r.avg_size]]
        yerr = [[r.coverage - r.cov_lo], [r.cov_hi - r.coverage]]
        ax.errorbar(r.avg_size, r.coverage, xerr=xerr, yerr=yerr, fmt="o", ms=8, color=BLUE, ecolor=BLUE,
                    elinewidth=1.5, capsize=0, zorder=3)
        # label placement (dx, dy, ha) chosen to avoid overlaps between neighbouring points
        place = {"Split": (-10, 7, "right"), "Recalibrated": (10, -12, "left"), "ACI (flagged": (10, 8, "left")}
        dx, dy, ha = next((v for k, v in place.items() if r.method.startswith(k)), (10, 6, "left"))
        ax.annotate(r.method, (r.avg_size, r.coverage), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=INK, va="center", ha=ha)
    ax.set_xlim(e4.size_lo.min() - 0.15, e4.size_hi.max() + 0.4)
    ax.set_ylim(min(e4.cov_lo.min(), 0.75) - 0.02, 0.95)
    target_line(ax)
    ax.set_xlabel("Average set size (smaller is more useful)")
    ax.set_ylabel("Coverage on ST")
    ax.set_title("Fixes on the hospital population: coverage vs. set size", loc="left", fontsize=11)
    ax.text(0, -0.2, "Error bars: 95% subject bootstrap; for recalibration, spread over 20 random choices of "
            "the 4 ST subjects.\nACI uses every true label (full) or only labels of non-singleton sets "
            f"({e4.loc[e4.method.str.contains('flagged'), 'labeled_share'].item():.0%} of epochs).",
            transform=ax.transAxes, fontsize=7.5, color=MUTED)
    fig.savefig(C.FIGURES / "e4_methods.png")
    plt.close(fig)


def fig_recal():
    """E4r: coverage vs k labeled hospital subjects."""
    r = pd.read_csv(C.RESULTS / "e4r.csv")
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    series = [(("SC + k ST", "split"), BLUE, "SC calibration + k ST subjects"),
              (("SC + k ST", "per_stage"), AQUA, "Same, per-stage thresholds"),
              (("k ST only", "split"), ORANGE, "k ST subjects only")]
    for (pool, method), color, label in series:
        d = r[(r.pool == pool) & (r.method == method)].sort_values("k")
        ax.fill_between(d.k, d.cov_lo, d.cov_hi, color=color, alpha=0.12, lw=0)
        ax.plot(d.k, d.coverage, "-o", color=color, lw=2, ms=6, label=label, zorder=3)
        last = d.iloc[-1]
        ax.annotate(f"{last.coverage:.2f} (size {last.avg_size:.1f})", (last.k, last.coverage),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xticks([0, 1, 2, 4, 8])
    ax.set_xlim(-0.3, 10.2)
    target_line(ax)
    ax.set_xlabel("k = labeled ST subjects used for calibration (both nights)")
    ax.set_ylabel("Coverage on remaining ST")
    ax.set_title("How much hospital data does recalibration need?", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.text(0, -0.2, "Lines: mean over 20 random draws of k subjects; bands: 2.5-97.5% of draws.",
            transform=ax.transAxes, fontsize=7.5, color=MUTED)
    fig.savefig(C.FIGURES / "e4r_recalibration.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_confusion()
    fig_shift()
    fig_drug()
    fig_drug_overall()
    fig_example_night()
    if (C.RESULTS / "e4.csv").exists():
        fig_age()
        fig_methods()
        fig_recal()
    print("figures written to", C.FIGURES)
