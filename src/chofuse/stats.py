"""Metrics and resampling-aware inference."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef)

METRICS = ("auroc", "auprc", "mcc", "bal_acc", "f1", "accuracy")


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """AUROC through the Mann-Whitney statistic (ties get mid-ranks). NaN if one class is absent."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fast_average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (step-wise area under the precision-recall curve), ties handled as in scikit-learn."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    if n1 == 0 or n1 == len(y):
        return float("nan")
    order = np.argsort(-np.asarray(s, dtype=float), kind="mergesort")
    ss, yy = np.asarray(s, dtype=float)[order], y[order]
    idx = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]          # last index of each block of tied scores
    tps = np.cumsum(yy)[idx]
    precision = tps / (idx + 1.0)
    recall = tps / n1
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def all_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    """Threshold-free and thresholded metrics from confusion counts (identical to scikit-learn's definitions)."""
    yb, pb = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, tn = float(np.sum(yb & pb)), float(np.sum(~yb & ~pb))
    fp, fn = float(np.sum(~yb & pb)), float(np.sum(yb & ~pb))
    n1, n0 = tp + fn, tn + fp
    both = n1 > 0 and n0 > 0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "auroc": fast_auc(yb, score),
        "auprc": fast_average_precision(yb, score),
        "mcc": float((tp * tn - fp * fn) / den) if den > 0 else 0.0,
        "bal_acc": float(0.5 * (tp / n1 + tn / n0)) if both else float("nan"),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0,
        "accuracy": float((tp + tn) / len(yb)),
    }


def _sklearn_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    """Reference implementation used only to test ``all_metrics``."""
    both = 0 < y.sum() < len(y)
    return {
        "auprc": float(average_precision_score(y, score)) if both else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)),
        "bal_acc": float(balanced_accuracy_score(y, pred)) if both else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def corrected_resampled_ttest(d: np.ndarray, test_train_ratio: float) -> dict:
    """Nadeau & Bengio (2003) corrected resampled t-test, as used for r x k-fold CV by Bouckaert & Frank (2004).

    d: per-fold paired differences (J = r*k values); test_train_ratio = n_test / n_train (= 1/(k-1)).
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    j = len(d)
    mean, var = float(d.mean()), float(d.var(ddof=1))
    if var == 0.0:
        return {"mean_diff": mean, "t": 0.0 if mean == 0 else float("inf"), "p": 1.0 if mean == 0 else 0.0,
                "df": j - 1, "se": 0.0, "ci95": (mean, mean)}
    se = float(np.sqrt((1.0 / j + test_train_ratio) * var))
    t = mean / se
    p = float(2.0 * stats.t.sf(abs(t), j - 1))
    h = float(stats.t.ppf(0.975, j - 1) * se)
    return {"mean_diff": mean, "t": float(t), "p": p, "df": j - 1, "se": se, "ci95": (mean - h, mean + h)}


def rope_probabilities(d: np.ndarray, test_train_ratio: float, rope: float) -> dict:
    """Bayesian correlated t-test (Corani & Benavoli, 2015): posterior mass left of, inside and right of the ROPE."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    j = len(d)
    mean, var = float(d.mean()), float(d.var(ddof=1))
    if var == 0.0:
        inside = float(abs(mean) <= rope)
        return {"p_worse": float(mean < -rope), "p_equivalent": inside, "p_better": float(mean > rope)}
    scale = float(np.sqrt((1.0 / j + test_train_ratio) * var))
    post = stats.t(df=j - 1, loc=mean, scale=scale)
    lo, hi = float(post.cdf(-rope)), float(post.cdf(rope))
    return {"p_worse": lo, "p_equivalent": hi - lo, "p_better": 1.0 - hi}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def attainable_accuracies(n_test: int) -> np.ndarray:
    return np.arange(n_test + 1) / n_test


def plugin_ceiling(cells: np.ndarray, y: np.ndarray) -> float:
    """Largest accuracy any deterministic function of the given features can reach on this sample."""
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    pos = np.bincount(inv, weights=y)
    tot = np.bincount(inv)
    return float(np.maximum(pos, tot - pos).sum() / len(y))
