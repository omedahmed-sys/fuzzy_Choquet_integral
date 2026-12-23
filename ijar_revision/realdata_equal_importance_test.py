"""Apply the equal-importance test (LR statistic, chi-square and parametric-bootstrap references)
to the five tasks of the study and to the Open University data, Settings A and B.
Indicators are oriented on the full data as in Section 4.1; missing indicator values are imputed by
the mode and covariates by the mean (full-data fits, for description, as in the capacity read-out)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2
from scipy.special import expit
STUDY = Path(r"C:/Users/dell/Desktop/paper_fuzzy_water/choquet_study")
sys.path.insert(0, str(STUDY / "src"))
from chofuse.data import all_tasks
from fusion_lib import design, fit_logistic, deviance, shapley_additive

B = int(sys.argv[1]) if len(sys.argv) > 1 else 999
LAM = 1e-6
rng = np.random.default_rng(20261225)

def prep(X_ind, Z, y):
    X = X_ind.astype(float).copy()
    for j in range(X.shape[1]):
        m = np.isnan(X[:, j])
        if m.any():
            X[m, j] = np.round(np.nanmean(X[:, j]))
    # orientation on full data (Section 4.1): flip if association with y is negative
    flip = np.array([y[X[:, j] > 0.5].mean() < y[X[:, j] <= 0.5].mean() if (X[:, j] > 0.5).any() and (X[:, j] <= 0.5).any() else False
                     for j in range(X.shape[1])])
    X = np.where(flip, 1 - X, X)
    if Z is not None and Z.shape[1]:
        Z = Z.astype(float).copy()
        for j in range(Z.shape[1]):
            m = np.isnan(Z[:, j])
            if m.any(): Z[m, j] = np.nanmean(Z[:, j])
        sd = Z.std(0); sd[sd == 0] = 1
        Z = (Z - Z.mean(0)) / sd
        # drop constant / duplicate covariates
        keep = Z.std(0) > 0
        Z = Z[:, keep]
    return X, Z, flip

def lr(X, Z, y):
    Du = design(X, "uniform"); Da = design(X, "additive")
    if Z is not None:
        Du = np.hstack([Du, Z]); Da = np.hstack([Da, Z])
    nu = 1; na = X.shape[1]
    # non-negativity only on the capacity columns; covariates free
    def fit(D, k):
        from scipy.optimize import minimize
        m, p = D.shape; Zm = np.hstack([np.ones((m, 1)), D])
        def f(w):
            eta = Zm @ w; loss = np.mean(np.logaddexp(0, eta) - y * eta) + 0.5 * LAM * np.sum(w[1:] ** 2)
            g = Zm.T @ (expit(eta) - y) / m + LAM * np.r_[0, w[1:]]
            return loss, g
        bounds = [(None, None)] + [(0, None)] * k + [(None, None)] * (p - k)
        w0 = np.zeros(p + 1); w0[0] = np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3))
        return minimize(f, w0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000}).x
    wu = fit(Du, nu); wa = fit(Da, na)
    T = max(deviance(Du, y, wu) - deviance(Da, y, wa), 0.0)
    return T, wu, wa, Du

rows = []
tasks = [(t.name, t.title, t.X_ind, t.Z, t.y) for t in all_tasks()]
o = np.load(STUDY / "data/processed/oulad_day28.npz", allow_pickle=True)
tasks.append(("oulad", "Open University (day 28)", o["X_ind"], o["Z"], o["y"]))
t0 = time.time()
for name, title, X_ind, Z, y in tasks:
    y = y.astype(int)
    for setting in ["A", "B"]:
        X, Zs, flip = prep(X_ind, Z if setting == "B" else None, y)
        n = X.shape[1]
        T, wu, wa, Du = lr(X, Zs, y)
        p_chi = 1 - chi2.cdf(T, n - 1)
        pu = expit(np.hstack([np.ones((len(y), 1)), Du]) @ wu)
        Tb = np.empty(B)
        yy = y
        for b in range(B):
            yb = (rng.random(len(y)) < pu).astype(int)
            y = yb
            Tb[b] = lr(X, Zs, yb)[0]
        y = yy
        p_boot = (1 + np.sum(Tb >= T)) / (B + 1)
        phi = shapley_additive(wa, n)
        rows.append(dict(task=name, title=title, setting=setting, N=len(y), n_ind=n, T=T, df=n - 1,
                         p_chi2=p_chi, p_boot=p_boot, shapley_range=phi.max() - phi.min(),
                         shapley=json.dumps(np.round(phi, 3).tolist()), n_flipped=int(flip.sum())))
        print(f"{name:12s} {setting} N={len(y):6d} n={n:2d} T={T:8.2f} p_chi2={p_chi:.4f} p_boot={p_boot:.4f} "
              f"range={phi.max()-phi.min():.3f} [{time.time()-t0:.0f}s]", flush=True)
pd.DataFrame(rows).to_csv(f"results_realdata_equal_importance_B{B}.csv", index=False)
print("saved")
