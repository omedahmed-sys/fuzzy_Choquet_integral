"""Shared estimators for the IJAR revision simulations.

Model (7) of the manuscript: logit P(y=1|x) = alpha + gamma * C_mu(x),
implemented as a logistic regression with sign constraints on a fixed
design (uniform / symmetric / additive / 2-additive), as in Section 4.1.
"""
import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def design(X, cls):
    """Design matrix for the fusion class (X in {0,1}^n)."""
    n = X.shape[1]
    if cls == "raw":
        return X.astype(float)
    if cls == "uniform":
        return X.mean(1, keepdims=True)
    if cls == "symmetric":
        s = X.sum(1)
        return np.stack([(s >= k).astype(float) for k in range(1, n + 1)], 1)
    if cls == "additive":
        return X.astype(float)
    if cls == "2additive":
        cols = [X[:, i].astype(float) for i in range(n)]
        for i, j in itertools.combinations(range(n), 2):
            cols.append(np.minimum(X[:, i], X[:, j]).astype(float))
        for i, j in itertools.combinations(range(n), 2):
            cols.append(np.maximum(X[:, i], X[:, j]).astype(float))
        return np.stack(cols, 1)
    raise ValueError(cls)


def fit_logistic(D, y, nonneg, lam=1e-3, l1_idx=None, l1_lam=0.0):
    """Penalised logistic regression; coefficients >= 0 if nonneg."""
    m, p = D.shape
    Z = np.hstack([np.ones((m, 1)), D])

    def f(w):
        eta = Z @ w
        # stable log-loss
        loss = np.mean(np.logaddexp(0, eta) - y * eta)
        pen = 0.5 * lam * np.sum(w[1:] ** 2)
        g_pen = lam * np.r_[0, w[1:]]
        if l1_idx is not None and l1_lam > 0:
            pen += l1_lam * np.sum(w[1:][l1_idx])  # w >= 0 there, so |w| = w
            gl = np.zeros(p); gl[l1_idx] = l1_lam
            g_pen = g_pen + np.r_[0, gl]
        pr = expit(eta)
        grad = Z.T @ (pr - y) / m + g_pen
        return loss + pen, grad

    bounds = [(None, None)] + ([(0, None)] * p if nonneg else [(None, None)] * p)
    w0 = np.zeros(p + 1)
    w0[0] = np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3))
    res = minimize(f, w0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500})
    return res.x


def deviance(D, y, w):
    Z = np.hstack([np.ones((len(y), 1)), D])
    eta = Z @ w
    return 2 * np.sum(np.logaddexp(0, eta) - y * eta)


def fit_class(Xtr, ytr, cls, lam=1e-3):
    D = design(Xtr, cls)
    nonneg = cls != "raw"
    l1_idx = None; l1_lam = 0.0
    if cls == "2additive":
        n = Xtr.shape[1]
        l1_idx = np.arange(n, D.shape[1]); l1_lam = lam
    w = fit_logistic(D, ytr, nonneg, lam=lam, l1_idx=l1_idx, l1_lam=l1_lam)
    return w


def predict(Xte, cls, w):
    Z = np.hstack([np.ones((len(Xte), 1)), design(Xte, cls)])
    return expit(Z @ w)


def shapley_additive(w, n):
    """Shapley values of the additive capacity from non-negative weights."""
    b = np.maximum(w[1:1 + n], 0)
    if b.sum() <= 0:
        return np.full(n, 1.0 / n)
    return b / b.sum()


def auroc(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)
