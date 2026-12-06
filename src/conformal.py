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
