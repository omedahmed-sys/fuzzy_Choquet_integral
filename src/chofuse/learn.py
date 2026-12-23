"""Capacity-constrained logistic models ("choquistic" regression on binary indicators).

Model:   logit P(y = 1 | x, z) = alpha + gamma * C_mu(x~) + theta' z
where x~ are the (optionally re-oriented) indicators, mu is a capacity from a chosen class and
gamma >= 0.  Writing M = gamma * mu removes the normalisation constraint and makes every class
below a convex problem with non-negativity (or linear monotonicity) constraints:

    kind      capacity class            design columns D(x~)                       constraints
    ------    ----------------------    ---------------------------------------    -------------------
    mean      uniform (fixed)           mean_i x~_i                                beta >= 0
    sym       symmetric (learned OWA)   1[|x~| >= s], s = 1..n                     beta >= 0
    add       additive                  x~_i                                       beta >= 0
    2add      2-additive                x~_i, min(x~_i,x~_j), max(x~_i,x~_j)       beta >= 0
    full      general                   1[supp x~ = A], A != empty                 M(A+i) >= M(A)

The 2-additive row uses the min/max decomposition (Grabisch, 1997): non-negative coefficients on
that dictionary are *equivalent* to monotonicity of the 2-additive capacity (see 04_verify_theory).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin

from . import capacity as cp

KINDS = ("mean", "sym", "add", "2add", "full")


def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * v))


class CapacityLogit(ClassifierMixin, BaseEstimator):
    """Logistic regression whose indicator block is a Choquet integral w.r.t. a learned capacity.

    Parameters
    ----------
    n_ind : number of leading columns of X that are binary indicators (the rest are covariates).
    kind : one of ``KINDS``.
    lam : regularisation strength (ridge on all coefficients; plus lasso on interaction terms for '2add').
    orient : 'data' flips an indicator when its training-set association with y is negative,
             'prior' keeps the a-priori coding.
    class_weight : 'balanced' or None.
    """

    def __init__(self, n_ind: int, kind: str = "2add", lam: float = 1e-2, orient: str = "data",
                 class_weight: str | None = "balanced", max_iter: int = 500):
        self.n_ind = n_ind
        self.kind = kind
        self.lam = lam
        self.orient = orient
        self.class_weight = class_weight
        self.max_iter = max_iter

    # ------------------------------------------------------------------ design
    def _oriented(self, xi: np.ndarray) -> np.ndarray:
        return np.where(self.flip_, 1.0 - xi, xi)

    def _design(self, xo: np.ndarray) -> np.ndarray:
        n = self.n_ind
        if self.kind == "mean":
            return xo.mean(axis=1, keepdims=True)
        if self.kind == "add":
            return xo
        if self.kind == "sym":
            cnt = np.rint(xo.sum(axis=1)).astype(int)
            return (cnt[:, None] >= np.arange(1, n + 1)[None, :]).astype(float)
        if self.kind == "2add":
            cols = [xo]
            if n >= 2:
                ii, jj = np.array(list(combinations(range(n), 2))).T
                cols.append(np.minimum(xo[:, ii], xo[:, jj]))
                cols.append(np.maximum(xo[:, ii], xo[:, jj]))
            return np.hstack(cols)
        if self.kind == "full":
            masks = (np.rint(xo).astype(int) * (1 << np.arange(n))).sum(axis=1)
            d = np.zeros((xo.shape[0], (1 << n) - 1))
            nz = masks > 0
            d[np.flatnonzero(nz), masks[nz] - 1] = 1.0
            return d
        raise ValueError(self.kind)

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n = self.n_ind
        xi, z = X[:, :n], X[:, n:]
        self.classes_ = np.array([0, 1])

        flip = np.zeros(n, dtype=bool)
        if self.orient == "data":
            for i in range(n):
                on, off = y[xi[:, i] > 0.5], y[xi[:, i] <= 0.5]
                if on.size and off.size and on.mean() < off.mean():
                    flip[i] = True
        self.flip_ = flip

        self.z_mean_ = z.mean(axis=0) if z.shape[1] else np.zeros(0)
        zs = z.std(axis=0) if z.shape[1] else np.zeros(0)
        self.z_std_ = np.where(zs > 0, zs, 1.0)
        zt = (z - self.z_mean_) / self.z_std_

        d = self._design(self._oriented(xi))
        k, p = d.shape[1], zt.shape[1]
        a = np.hstack([np.ones((len(y), 1)), d, zt])
        t = 2.0 * y - 1.0
        if self.class_weight == "balanced":
            cnt = np.bincount(y, minlength=2).astype(float)
            w = len(y) / (2.0 * np.maximum(cnt, 1.0))[y]
        else:
            w = np.ones(len(y))
        w = w / w.sum()

        l1 = np.zeros(1 + k + p)
        if self.kind == "2add":
            l1[1 + n:1 + k] = 1.0                      # lasso on the min/max (interaction) atoms
        l2 = np.ones(1 + k + p)
        l2[0] = 0.0
        lam = float(self.lam)

        def fun(v: np.ndarray):
            eta = a @ v
            loss = np.sum(w * np.logaddexp(0.0, -t * eta))
            g_eta = -t * _sigmoid(-t * eta) * w
            f = loss + lam * (0.5 * np.sum(l2 * v * v) + np.sum(l1 * v))
            g = a.T @ g_eta + lam * (l2 * v + l1)
            return f, g

        v0 = np.zeros(1 + k + p)
        v0[0] = np.log((np.sum(w * y) + 1e-9) / (np.sum(w * (1 - y)) + 1e-9))
        if self.kind == "full":
            cons = self._monotone_constraints(n, 1 + k + p)
            res = minimize(fun, v0, jac=True, method="SLSQP", constraints=cons,
                           options={"maxiter": self.max_iter, "ftol": 1e-10})
        else:
            bounds = [(None, None)] + [(0.0, None)] * k + [(None, None)] * p
            res = minimize(fun, v0, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-8})
        v = res.x
        self.converged_ = bool(res.success)
        self.intercept_ = float(v[0])
        self.beta_ = np.maximum(v[1:1 + k], 0.0) if self.kind != "full" else v[1:1 + k]
        self.theta_ = v[1 + k:]
        self._extract()
        return self

    @staticmethod
    def _monotone_constraints(n: int, n_par: int):
        rows = []
        for mask in range(1 << n):
            for i in range(n):
                if mask & (1 << i):
                    continue
                row = np.zeros(n_par)
                row[1 + (mask | (1 << i)) - 1] = 1.0
                if mask:
                    row[1 + mask - 1] = -1.0
                rows.append(row)
        amat = np.array(rows)
        return [{"type": "ineq", "fun": lambda v, amat=amat: amat @ v, "jac": lambda v, amat=amat: amat}]

    # ------------------------------------------------------------------ capacity read-out
    def _extract(self) -> None:
        n, b = self.n_ind, self.beta_
        self.mobius1_ = self.mobius2_ = self.phi_ = None
        if self.kind == "mean":
            gain = float(b[0]); m1 = np.full(n, 1.0 / n); m2 = np.zeros((n, n))
        elif self.kind == "add":
            gain = float(b.sum()); m1 = b.copy(); m2 = np.zeros((n, n))
        elif self.kind == "2add":
            npair = n * (n - 1) // 2
            r = b[:n]; p = np.zeros((n, n)); q = np.zeros((n, n))
            if npair:
                iu = np.triu_indices(n, 1)
                p[iu] = b[n:n + npair]; q[iu] = b[n + npair:]
            m1, m2 = cp.minmax_to_mobius(r, p, q)
            gain = float(m1.sum() + m2.sum())
        elif self.kind == "sym":
            gain = float(b.sum()); m1 = m2 = None
        else:  # full
            gain = float(b[-1]); m1 = m2 = None
        self.gain_ = gain
        self.degenerate_ = not (gain > 1e-8)
        if self.degenerate_:
            self.shapley_ = np.full(n, 1.0 / n)
            self.interaction_ = np.zeros((n, n))
            if self.kind == "sym":
                self.phi_ = np.arange(n + 1) / n
            return
        if self.kind in ("mean", "add", "2add"):
            self.mobius1_, self.mobius2_ = m1 / gain, np.triu(m2, 1) / gain
            m2s = self.mobius2_ + self.mobius2_.T
            self.shapley_ = self.mobius1_ + 0.5 * m2s.sum(axis=1)
            self.interaction_ = m2s
        elif self.kind == "sym":
            self.phi_ = np.concatenate([[0.0], np.cumsum(b)]) / gain
            self.shapley_ = np.full(n, 1.0 / n)
            mu = cp.symmetric_capacity(self.phi_)
            self.interaction_ = cp.interaction_matrix(mu) if n <= 12 else np.zeros((n, n))
        else:
            mu = np.concatenate([[0.0], b]) / gain
            self.capacity_ = mu
            self.shapley_ = cp.shapley(mu)
            self.interaction_ = cp.interaction_matrix(mu)

    def capacity(self) -> np.ndarray:
        """Normalised capacity as a vector over bitmasks (oriented coordinates); n <= 16."""
        n = self.n_ind
        if self.degenerate_:
            return cp.symmetric_capacity(np.arange(n + 1) / n)
        if self.kind == "full":
            return self.capacity_
        if self.kind == "sym":
            return cp.symmetric_capacity(self.phi_)
        return cp.capacity_from_2add(self.mobius1_, self.mobius2_)

    def signed_shapley(self) -> np.ndarray:
        """Shapley importance with the sign of the learned orientation (negative = protective)."""
        return np.where(self.flip_, -1.0, 1.0) * self.shapley_

    # ------------------------------------------------------------------ prediction
    def fused(self, X: np.ndarray) -> np.ndarray:
        """Normalised fused score C_mu(x~) in [0, 1]."""
        xo = self._oriented(np.asarray(X, dtype=float)[:, :self.n_ind])
        if self.degenerate_:
            return xo.mean(axis=1)
        return (self._design(xo) @ self.beta_) / self.gain_

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        xo = self._oriented(X[:, :self.n_ind])
        zt = (X[:, self.n_ind:] - self.z_mean_) / self.z_std_
        return self.intercept_ + self._design(xo) @ self.beta_ + zt @ self.theta_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > 0).astype(int)
