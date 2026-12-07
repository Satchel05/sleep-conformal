"""Conformal prediction methods, written from scratch.

Score: s_i = 1 - p_hat(y_i | x_i).
Threshold: q_hat = the ceil((n+1)(1-alpha))-th smallest calibration score.
Set: C(x) = {y : 1 - p_hat(y | x) <= q_hat}.
"""
import numpy as np


def scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nonconformity score of the true class for each row."""
    return 1.0 - probs[np.arange(len(y)), y]


def quantile_threshold(s: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if that rank exceeds n."""
    n = len(s)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    if k < 1:
        return -np.inf
    return float(np.partition(s, k - 1)[k - 1])


def predict_sets(probs: np.ndarray, qhat) -> np.ndarray:
    """Boolean (N, K) mask: class y is in the set when 1 - p(y|x) <= qhat.

    qhat may be a scalar or a length-K array of per-class thresholds.
    """
    return (1.0 - probs) <= np.asarray(qhat)


class SplitConformal:
    """Standard split conformal: one threshold from all calibration epochs."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.qhat = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "SplitConformal":
        self.qhat = quantile_threshold(scores(probs, y), self.alpha)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return predict_sets(probs, self.qhat)


class ClassConditional:
    """Per-stage calibration: a separate threshold per true stage, from that stage's epochs only.

    Gives 1 - alpha coverage within each stage (under exchangeability), not just on average.
    """

    def __init__(self, alpha: float = 0.1, n_classes: int = 5):
        self.alpha = alpha
        self.n_classes = n_classes
        self.qhat = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "ClassConditional":
        s = scores(probs, y)
        self.qhat = np.array([quantile_threshold(s[y == k], self.alpha) for k in range(self.n_classes)])
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return predict_sets(probs, self.qhat)


def aci_sets(probs: np.ndarray, y: np.ndarray, night_ids: np.ndarray, cal_scores: np.ndarray,
             alpha: float = 0.1, gamma: float = 0.005, feedback: np.ndarray | None = None):
    """Adaptive conformal inference (Gibbs & Candes 2021), run separately on each night in time order.

    Rows must already be sorted by (night, time). alpha_t restarts at `alpha` each night.
      alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
    The threshold at step t is the calibration quantile at level 1 - alpha_t; alpha_t <= 0 gives the
    full set, alpha_t >= 1 the empty set.

    feedback: optional callable(set_row) -> bool deciding whether the true label of this epoch is
    revealed (partial feedback). alpha_t only updates on epochs whose label is revealed.
    Returns (sets (N, K) bool, alpha_t trace (N,), labeled mask (N,)).
    """
    srt = np.sort(cal_scores)
    n = len(srt)
    N, K = probs.shape
    sets = np.zeros((N, K), dtype=bool)
    trace = np.empty(N)
    labeled = np.zeros(N, dtype=bool)
    a_t, prev = alpha, None
    for i in range(N):
        if night_ids[i] != prev:
            a_t, prev = alpha, night_ids[i]
        trace[i] = a_t
        if a_t <= 0:
            q = np.inf
        elif a_t >= 1:
            q = -np.inf
        else:
            k = int(np.ceil((n + 1) * (1 - a_t)))
            q = np.inf if k > n else srt[max(k, 1) - 1]
        row = (1.0 - probs[i]) <= q
        sets[i] = row
        reveal = True if feedback is None else bool(feedback(row))
        labeled[i] = reveal
        if reveal:
            err = 0.0 if row[y[i]] else 1.0
            a_t = a_t + gamma * (alpha - err)
    return sets, trace, labeled
