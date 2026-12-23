"""Simulation: when does symmetric (count-based) fusion beat the raw indicators?

Data-generating process
  x_i ~ Bernoulli(pi_i), i=1..n, independent (rho=0) or with a shared latent
  logit P(y=1|x) = alpha + sum_i beta_i x_i + delta * x_1 x_2
  beta_i = bbar * (1 + h * c_i), c fixed contrast with mean 0, h = heterogeneity
Factors
  n in {4}, h in {0, 0.25, 0.5, 1.0}, delta in {0, 1.0}, N in grid, reps R
Methods: raw logistic, uniform count, learned symmetric (OWA), additive, 2-additive
Metric: AUROC on a 20,000-row test set from the same DGP; oracle = true probabilities
"""
import sys, json, time
import numpy as np
import pandas as pd
from scipy.special import expit
from fusion_lib import fit_class, predict, auroc

RNG = np.random.default_rng(20261223)
R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N_GRID = [30, 50, 75, 100, 150, 200, 300, 400, 800, 1600]
H_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
DELTA_GRID = [0.0, 1.0]
N_IND = 4
PI = np.array([0.5, 0.4, 0.6, 0.5])
CONTRAST = np.array([1.0, -1.0, 0.5, -0.5])  # mean 0
TARGET_ORACLE_AUROC = 0.72
PREV = 0.35
METHODS = ["raw", "uniform", "symmetric", "additive", "2additive"]


def calibrate(h, delta):
    """Choose bbar and alpha so that oracle AUROC ~ target and prevalence ~ PREV."""
    X = (RNG.random((200000, N_IND)) < PI).astype(float)
    best = None
    for bbar in np.linspace(0.2, 3.0, 57):
        beta = bbar * (1 + h * CONTRAST)
        eta0 = X @ beta + delta * X[:, 0] * X[:, 1]
        # alpha for prevalence
        lo, hi = -15, 15
        for _ in range(40):
            a = (lo + hi) / 2
            if expit(a + eta0).mean() > PREV: hi = a
            else: lo = a
        p = expit(a + eta0)
        y = (RNG.random(len(p)) < p).astype(int)
        au = auroc(y, p)
        if best is None or abs(au - TARGET_ORACLE_AUROC) < abs(best[2] - TARGET_ORACLE_AUROC):
            best = (bbar, a, au)
    return best


def gen(N, beta, alpha, delta):
    X = (RNG.random((N, N_IND)) < PI).astype(float)
    p = expit(alpha + X @ beta + delta * X[:, 0] * X[:, 1])
    y = (RNG.random(N) < p).astype(int)
    return X, y, p


rows = []
t0 = time.time()
for delta in DELTA_GRID:
    for h in H_GRID:
        bbar, alpha, au_or = calibrate(h, delta)
        beta = bbar * (1 + h * CONTRAST)
        Xte, yte, pte = gen(20000, beta, alpha, delta)
        oracle = auroc(yte, pte)
        for N in N_GRID:
            res = {m: [] for m in METHODS}
            for r in range(R):
                Xtr, ytr, _ = gen(N, beta, alpha, delta)
                if ytr.sum() < 3 or (1 - ytr).sum() < 3:
                    continue
                for m in METHODS:
                    w = fit_class(Xtr, ytr, m, lam=1e-3)
                    res[m].append(auroc(yte, predict(Xte, m, w)))
            for m in METHODS:
                a = np.array(res[m])
                rows.append(dict(delta=delta, h=h, N=N, method=m, reps=len(a),
                                 auroc=a.mean(), se=a.std(ddof=1) / np.sqrt(len(a)),
                                 oracle=oracle, bbar=bbar, alpha=alpha))
            print(f"delta={delta} h={h} N={N}  " +
                  "  ".join(f"{m}={np.mean(res[m]):.4f}" for m in METHODS) +
                  f"  oracle={oracle:.4f}  [{time.time()-t0:.0f}s]", flush=True)

df = pd.DataFrame(rows)
out = f"results_when_fusion_helps_R{R}.csv"
df.to_csv(out, index=False)
print("saved", out)
