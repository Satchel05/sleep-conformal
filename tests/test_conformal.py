"""Synthetic exchangeable data: split conformal must reach 1 - alpha coverage."""
import numpy as np
import pytest

from src.conformal import SplitConformal, predict_sets, quantile_threshold, scores

K = 5
ALPHA = 0.1


def synthetic(rng, n):
    # A noisy "classifier": true label drawn from a Dirichlet softmax, and the
    # reported probabilities are a perturbed version of it, so the model is imperfect.
    p_true = rng.dirichlet(np.full(K, 0.5), size=n)
    y = np.array([rng.choice(K, p=p) for p in p_true])
    logits = np.log(p_true + 1e-9) + rng.normal(0, 1.0, size=(n, K))
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return probs, y


def test_marginal_coverage():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(200):
        probs, y = synthetic(rng, 2000)
        cal, test = slice(0, 1000), slice(1000, None)
        cp = SplitConformal(ALPHA).fit(probs[cal], y[cal])
        sets = cp.predict(probs[test])
        covs.append(sets[np.arange(1000), y[test]].mean())
    mean_cov = np.mean(covs)
    assert abs(mean_cov - (1 - ALPHA)) < 0.01, mean_cov
    # Finite-sample guarantee: 1 - alpha <= E[cov] <= 1 - alpha + 1/(n+1)
    assert mean_cov >= 1 - ALPHA - 0.003


def test_quantile_rank():
    s = np.arange(1, 11, dtype=float)  # n = 10
    # ceil(11 * 0.9) = 10 -> 10th smallest
    assert quantile_threshold(s, 0.1) == 10.0
    # ceil(11 * 0.5) = 6 -> 6th smallest
    assert quantile_threshold(s, 0.5) == 6.0
    # ceil(11 * 0.95) = 11 > n -> infinite threshold (full sets)
    assert quantile_threshold(s, 0.05) == np.inf
    assert quantile_threshold(np.array([]), 0.1) == np.inf


def test_scores_and_sets():
    probs = np.array([[0.7, 0.2, 0.1, 0.0, 0.0], [0.1, 0.1, 0.1, 0.1, 0.6]])
    y = np.array([0, 3])
    np.testing.assert_allclose(scores(probs, y), [0.3, 0.9])
    sets = predict_sets(probs, 0.8)
    assert sets[0].tolist() == [True, True, False, False, False]
    assert sets[1].tolist() == [False, False, False, False, True]
    per_class = predict_sets(probs, np.array([0.1, 0.9, 0.0, 0.0, 0.0]))
    assert per_class[0].tolist() == [False, True, False, False, False]


def test_class_conditional_coverage_per_class():
    from src.conformal import ClassConditional
    rng = np.random.default_rng(1)
    covs = []
    for _ in range(100):
        probs, y = synthetic(rng, 4000)
        cp = ClassConditional(ALPHA, K).fit(probs[:2000], y[:2000])
        sets, yt = cp.predict(probs[2000:]), y[2000:]
        hit = sets[np.arange(len(yt)), yt]
        covs.append([hit[yt == k].mean() for k in range(K)])
    per_class = np.mean(covs, 0)
    assert np.all(np.abs(per_class - (1 - ALPHA)) < 0.015), per_class


def test_aci_long_run_coverage_under_shift():
    from src.conformal import aci_sets
    rng = np.random.default_rng(2)
    probs_c, y_c = synthetic(rng, 2000)
    probs_t, y_t = synthetic(rng, 20000)
    # Shift: on the test stream 20% of labels are replaced at random, so the classifier is
    # overconfident relative to calibration and split conformal under-covers.
    flip = rng.random(len(y_t)) < 0.2
    y_t = np.where(flip, rng.integers(0, K, len(y_t)), y_t)
    split = SplitConformal(ALPHA).fit(probs_c, y_c).predict(probs_t)
    sets, trace, labeled = aci_sets(probs_t, y_t, np.zeros(len(y_t)), scores(probs_c, y_c), ALPHA, 0.005)
    cov_split = split[np.arange(len(y_t)), y_t].mean()
    cov_aci = sets[np.arange(len(y_t)), y_t].mean()
    assert cov_split < 0.88  # shift breaks split conformal
    assert abs(cov_aci - (1 - ALPHA)) < 0.01, cov_aci
    assert labeled.all()
