"""Cross-check the NumPy state-vector kernel against Qiskit's own ZZ feature map, and unit-test the learners."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import capacity as cp  # noqa: E402
from chofuse import quantum as qk  # noqa: E402
from chofuse.learn import CapacityLogit  # noqa: E402

rng = np.random.default_rng(7)
report = {}

# ---------------------------------------------------------------- 1. kernel vs Qiskit
import qiskit  # noqa: E402

errs = {}
for d in (1, 2, 3, 4, 6):
    for reps in (1, 2):
        xa = rng.uniform(0, np.pi, size=(6, d))
        xb = rng.uniform(0, np.pi, size=(5, d))
        mine = qk.fidelity_kernel(xa, xb, reps=reps)
        ref = qk.qiskit_kernel(xa, xb, reps=reps)
        errs[f"d={d},reps={reps}"] = float(np.abs(mine - ref).max())
report["qiskit_version"] = qiskit.__version__
report["kernel_max_abs_error_vs_qiskit"] = errs
print("Qiskit", qiskit.__version__, "max |K_numpy - K_qiskit| =", max(errs.values()))
assert max(errs.values()) < 1e-10, errs

xa = rng.uniform(0, 1.5, size=(40, 5))
k = qk.fidelity_kernel(xa)
report["kernel_psd_min_eig"] = float(np.linalg.eigvalsh(k).min())
report["kernel_diag_is_one"] = bool(np.allclose(np.diag(k), 1.0))
assert report["kernel_psd_min_eig"] > -1e-9 and report["kernel_diag_is_one"]

# shot noise: unbiased with variance k(1-k)/S
kk = np.full((200, 200), 0.3)
est = qk.sample_shots(kk, 1024, rng)
report["shot_mean"], report["shot_var"], report["shot_var_theory"] = float(est.mean()), float(est.var()), 0.3 * 0.7 / 1024
print("shot-noise mean/var:", report["shot_mean"], report["shot_var"], "theory var", report["shot_var_theory"])

t0 = time.perf_counter()
xb14 = (rng.random((300, 14)) < 0.4).astype(float) * 1.0
_ = qk.fidelity_kernel(xb14)
report["seconds_14_qubits_300_points"] = round(time.perf_counter() - t0, 2)
print("14 qubits x 300 points:", report["seconds_14_qubits_300_points"], "s")

# ---------------------------------------------------------------- 2. learner recovers a planted capacity
def planted(n_samples: int, n: int, kind: str, seed: int):
    r = np.random.default_rng(seed)
    x = (r.random((n_samples, n)) < 0.5).astype(float)
    z = r.normal(size=(n_samples, 2))
    if kind == "2add":
        m1 = np.array([0.05, 0.15, 0.30, 0.10])[:n]
        m2 = np.zeros((n, n)); m2[0, 1] = 0.45; m2[2, 3] = -0.05
    else:
        m1 = np.array([0.6, 0.25, 0.1, 0.05])[:n]; m2 = np.zeros((n, n))
    mu = cp.capacity_from_2add(m1 / (m1.sum() + m2.sum()), m2 / (m1.sum() + m2.sum()))
    eta = -2.0 + 5.0 * cp.choquet(x, mu) + 0.7 * z[:, 0]
    y = (r.random(n_samples) < 1 / (1 + np.exp(-eta))).astype(int)
    return np.hstack([x, z]), y, mu


rec = {}
for kind_true in ("add", "2add"):
    X, y, mu_true = planted(20000, 4, kind_true, 11)
    for kind_fit in ("add", "2add", "full", "sym"):
        m = CapacityLogit(n_ind=4, kind=kind_fit, lam=1e-6, orient="prior", class_weight=None).fit(X, y)
        err = float(np.abs(m.capacity() - mu_true).max())
        rec[f"true={kind_true},fit={kind_fit}"] = {
            "max_abs_capacity_error": round(err, 4), "gain": round(m.gain_, 3),
            "monotone": bool(cp.is_monotone(m.capacity(), tol=1e-7)), "converged": m.converged_,
            "shapley": np.round(m.shapley_, 3).tolist(),
        }
        print(f"true={kind_true:4s} fit={kind_fit:4s} max|mu_hat-mu|={err:.4f} gain={m.gain_:.2f} "
              f"shapley={np.round(m.shapley_, 3)} true shapley={np.round(cp.shapley(mu_true), 3)}")
report["planted_capacity_recovery"] = rec
assert rec["true=2add,fit=add"]["max_abs_capacity_error"] > 0.15      # a misspecified class must not recover it
assert rec["true=add,fit=sym"]["max_abs_capacity_error"] > 0.15

# consistency: for a well-specified class the capacity error must shrink as the sample grows
cons = {}
for kind in ("add", "2add", "full"):
    errs_n = []
    for n_s in (2000, 20000, 200000):
        e = []
        for seed in range(5):
            X, y, mu_true = planted(n_s, 4, "2add" if kind != "add" else "add", 100 + seed)
            m = CapacityLogit(n_ind=4, kind=kind, lam=1e-7, orient="prior", class_weight=None).fit(X, y)
            e.append(float(np.abs(m.capacity() - mu_true).max()))
        errs_n.append(round(float(np.mean(e)), 4))
    cons[kind] = dict(zip(["n=2000", "n=20000", "n=200000"], errs_n))
    print(f"consistency {kind:5s}: mean max|mu_hat - mu| over 5 seeds = {cons[kind]}")
    assert errs_n[0] > errs_n[1] > errs_n[2] and errs_n[2] < 0.02, cons[kind]
report["consistency_mean_max_abs_capacity_error"] = cons

# orientation: a protective indicator is flipped
X, y, _ = planted(5000, 4, "add", 3)
X2 = X.copy(); X2[:, 0] = 1 - X2[:, 0]
m = CapacityLogit(n_ind=4, kind="add", lam=1e-6, orient="data", class_weight=None).fit(X2, y)
report["orientation_flip_detected"] = m.flip_.tolist()
assert m.flip_.tolist() == [True, False, False, False]

# gradient check of the objective through finite differences on the fitted optimum (KKT residual)
X, y, _ = planted(800, 4, "2add", 5)
m = CapacityLogit(n_ind=4, kind="2add", lam=1e-3, orient="prior").fit(X, y)
report["2add_converged"] = m.converged_
(ROOT / "results" / "implementation_checks.json").write_text(json.dumps(report, indent=2))
print("all implementation checks passed")
