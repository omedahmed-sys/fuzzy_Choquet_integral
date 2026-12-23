"""Calibration and power of tests of the equal-importance (symmetry) hypothesis.

H0: the additive capacity is uniform (all Shapley values 1/n), i.e. count fusion
is correctly specified. Three procedures are compared:
  (A) LR statistic deviance(uniform) - deviance(additive, beta>=0) against chi2(n-1)
  (B) the same LR statistic against a parametric bootstrap from the fitted uniform model
  (C) the manuscript's heuristic: nonparametric bootstrap percentile intervals of the
      Shapley values; reject if any interval excludes 1/n (with and without Bonferroni)
Data: same DGP as sim_when_does_fusion_help.py with delta = 0.
"""
import sys, time
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2
from fusion_lib import design, fit_logistic, deviance, shapley_additive

RNG = np.random.default_rng(20261224)
R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
B = int(sys.argv[2]) if len(sys.argv) > 2 else 99
N_GRID = [100, 200, 400, 800, 1600]
H_GRID = [float(sys.argv[3])] if len(sys.argv) > 3 else [0.0, 0.25, 0.5, 1.0]
N_IND = 4
PI = np.array([0.5, 0.4, 0.6, 0.5])
CONTRAST = np.array([1.0, -1.0, 0.5, -0.5])
PREV = 0.35
LAM = 1e-6  # essentially unpenalised, so the LR statistic is meaningful
ALPHA = 0.05
# bbar per h from the calibration of the other script (oracle AUROC ~0.72); recomputed here
def calibrate(h):
    X = (RNG.random((200000, N_IND)) < PI).astype(float)
    best = None
    for bbar in np.linspace(0.2, 3.0, 57):
        beta = bbar * (1 + h * CONTRAST); eta0 = X @ beta
        lo, hi = -15, 15
        for _ in range(40):
            a = (lo + hi) / 2
            if expit(a + eta0).mean() > PREV: hi = a
            else: lo = a
        p = expit(a + eta0); y = (RNG.random(len(p)) < p).astype(int)
        from sklearn.metrics import roc_auc_score
        au = roc_auc_score(y, p)
        if best is None or abs(au - 0.72) < abs(best[2] - 0.72): best = (bbar, a, au)
    return best

def gen(N, beta, alpha):
    X = (RNG.random((N, N_IND)) < PI).astype(float)
    y = (RNG.random(N) < expit(alpha + X @ beta)).astype(int)
    return X, y

def lr_stat(X, y):
    Du = design(X, "uniform"); Da = design(X, "additive")
    wu = fit_logistic(Du, y, True, lam=LAM); wa = fit_logistic(Da, y, True, lam=LAM)
    return max(deviance(Du, y, wu) - deviance(Da, y, wa), 0.0), wu

rows = []; t0 = time.time()
for h in H_GRID:
    bbar, alpha, au = calibrate(h); beta = bbar * (1 + h * CONTRAST)
    for N in N_GRID:
        rej = dict(A=0, B=0, C=0, C_bonf=0); done = 0
        for r in range(R):
            X, y = gen(N, beta, alpha)
            if y.sum() < 5 or (1 - y).sum() < 5: continue
            done += 1
            T, wu = lr_stat(X, y)
            # (A) chi-square reference
            if T > chi2.ppf(1 - ALPHA, N_IND - 1): rej["A"] += 1
            # (B) parametric bootstrap under the fitted uniform model
            pu = expit(wu[0] + wu[1] * X.mean(1))
            Tb = np.empty(B)
            for b in range(B):
                yb = (RNG.random(N) < pu).astype(int)
                Tb[b], _ = lr_stat(X, yb)
            if (1 + np.sum(Tb >= T)) / (B + 1) < ALPHA: rej["B"] += 1
            # (C) nonparametric bootstrap intervals of the Shapley values (additive fit)
            phis = np.empty((B, N_IND))
            for b in range(B):
                idx = RNG.integers(0, N, N)
                wa_b = fit_logistic(design(X[idx], "additive"), y[idx], True, lam=LAM)
                phis[b] = shapley_additive(wa_b, N_IND)
            lo, hi = np.percentile(phis, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)], axis=0)
            if np.any((lo > 1 / N_IND) | (hi < 1 / N_IND)): rej["C"] += 1
            a2 = ALPHA / N_IND
            lo, hi = np.percentile(phis, [100 * a2 / 2, 100 * (1 - a2 / 2)], axis=0)
            if np.any((lo > 1 / N_IND) | (hi < 1 / N_IND)): rej["C_bonf"] += 1
        for k, v in rej.items():
            rows.append(dict(h=h, N=N, test=k, reps=done, reject_rate=v / done,
                             se=np.sqrt(v / done * (1 - v / done) / done), bbar=bbar))
        print(f"h={h} N={N} " + " ".join(f"{k}={v/done:.3f}" for k, v in rej.items()) +
              f" [{time.time()-t0:.0f}s]", flush=True)

out = f"results_equal_importance_test_R{R}_B{B}_h{H_GRID[0]}.csv" if len(H_GRID) == 1 else f"results_equal_importance_test_R{R}_B{B}.csv"
pd.DataFrame(rows).to_csv(out, index=False); print("saved", out)
