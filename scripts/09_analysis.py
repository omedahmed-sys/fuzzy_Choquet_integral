"""Turn the saved out-of-fold predictions into tables, tests and capacity read-outs.

Outputs (results/tables/):
  metrics_long.csv      one row per task x setting x pipeline x metric (mean and SD over 20 repeats, pooled OOF)
  comparisons.csv       pre-specified paired comparisons: corrected resampled t-test, Holm, ROPE probabilities
  capacity.json         full-data capacities with bootstrap intervals, orientation and fold stability
  kernel_diagnostics.csv  concentration and alignment of the fidelity kernel per bandwidth
  selection.csv         how often each hyper-parameter value was chosen by the inner loop
"""
from __future__ import annotations

import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from collections import Counter  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import data  # noqa: E402
from chofuse import quantum as qk  # noqa: E402
from chofuse.cv import LAMS, load_run  # noqa: E402
from chofuse.learn import CapacityLogit  # noqa: E402
from chofuse.stats import (METRICS, all_metrics, corrected_resampled_ttest, fast_auc, holm,  # noqa: E402
                           rope_probabilities)

warnings.filterwarnings("ignore")
MAIN = ROOT / "results" / "main"
TAB = ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
ROPE = 0.01
N_BOOT = 300

COMPARISONS = [  # (id, description, pipeline A, pipeline B, settings)   difference = A - B
    ("C1", "naive count fusion vs raw indicators (logistic)", "MEAN|LR", "RAW|LR", "AB"),
    ("C2", "oriented count fusion vs raw indicators (logistic)", "MEANO|LR", "RAW|LR", "AB"),
    ("C3", "learned symmetric capacity vs oriented count", "RAW|CLR-SYM", "MEANO|LR", "AB"),
    ("C4", "learned additive capacity vs oriented count", "RAW|CLR-ADD", "MEANO|LR", "AB"),
    ("C5", "learned 2-additive vs learned additive capacity", "RAW|CLR-CHO2", "RAW|CLR-ADD", "AB"),
    ("C6", "learned 2-additive capacity vs raw indicators (logistic)", "RAW|CLR-CHO2", "RAW|LR", "AB"),
    ("C7", "learned 2-additive capacity vs naive count fusion", "RAW|CLR-CHO2", "MEAN|LR", "AB"),
    ("C8", "gradient boosting vs logistic regression on raw indicators", "RAW|GBM", "RAW|LR", "AB"),
    ("C9", "quantum kernel SVM vs RBF SVM on raw indicators", "RAW|QSVM", "RAW|SVM", "AB"),
    ("C10", "quantum kernel SVM: 2-additive fused scalar vs raw indicators", "CHO2|QSVM", "RAW|QSVM", "AB"),
    ("C11", "quantum vs RBF kernel SVM on the 2-additive fused scalar", "CHO2|QSVM", "CHO2|SVM", "AB"),
    ("C12", "1024-shot vs exact quantum kernel on raw indicators", "RAW|QSVM-1024", "RAW|QSVM", "AB"),
]
TEST_METRICS = ("auroc", "auprc", "mcc")


def fold_metric_matrix(run: dict, label: str) -> dict:
    y, fid = run["y"], run["fold_id"]
    out = {m: [] for m in METRICS}
    for r in range(run["n_repeats"]):
        for f in range(run["n_folds"]):
            idx = fid[r] == f
            met = all_metrics(y[idx], run["scores"][label][r, idx], run["preds"][label][r, idx])
            for m in METRICS:
                out[m].append(met[m])
    return {m: np.array(v) for m, v in out.items()}


def pooled_metrics(run: dict, label: str) -> dict:
    y = run["y"]
    per = [all_metrics(y, run["scores"][label][r], run["preds"][label][r]) for r in range(run["n_repeats"])]
    return {m: (float(np.mean([p[m] for p in per])), float(np.std([p[m] for p in per], ddof=1))) for m in METRICS}


# ------------------------------------------------------------------------------------------- 0. self-test of the metrics
from chofuse.stats import _sklearn_metrics  # noqa: E402

_rng = np.random.default_rng(0)
for _ in range(300):
    _n = int(_rng.integers(8, 120))
    _y = (_rng.random(_n) < _rng.uniform(0.05, 0.6)).astype(int)
    _s = np.round(_rng.normal(size=_n) + _y, int(_rng.integers(0, 3)))       # rounding creates tied scores
    _p = (_s > 0.5).astype(int)
    _a, _b = all_metrics(_y, _s, _p), _sklearn_metrics(_y, _s, _p)
    for _k, _v in _b.items():
        assert (np.isnan(_v) and np.isnan(_a[_k])) or abs(_v - _a[_k]) < 1e-12, (_k, _v, _a[_k])
print("metric implementations agree with scikit-learn on 300 random cases (including ties)")

# ------------------------------------------------------------------------------------------- 1. metrics and tests
runs = {}
for p in sorted(MAIN.glob("*.json")):
    run = load_run(p)
    runs[(run["task"], run["setting"])] = run

# GPU extension: the 16-qubit quantum kernel on the raw features of Diabetes, Setting B (same folds and seeds)
gpu_run = ROOT / "results" / "gpu" / "diabetes_B_raw_qsvm16"
if gpu_run.with_suffix(".json").exists() and ("diabetes", "B") in runs:
    extra, base = load_run(gpu_run), runs[("diabetes", "B")]
    assert np.array_equal(extra["fold_id"], base["fold_id"]) and np.array_equal(extra["y"], base["y"])
    for lab in extra["labels"]:
        base["scores"][lab], base["preds"][lab] = extra["scores"][lab], extra["preds"][lab]
        for s_base, s_extra in zip(base["sel"], extra["sel"]):
            s_base[lab] = s_extra[lab]
    base["labels"] = sorted(set(base["labels"]) | set(extra["labels"]))
    print("merged the 16-qubit GPU pipelines into diabetes|B:", extra["labels"])

metric_rows, comp_rows, sel_rows = [], [], []
for (task, setting), run in runs.items():
    ratio = 1.0 / (run["n_folds"] - 1)
    foldm = {lab: fold_metric_matrix(run, lab) for lab in run["labels"]}
    # Summary convention: 'mean' is the mean of the 100 fold-level values (the quantity the tests compare);
    # 'sd' is the standard deviation of the 20 repetition means.  The metric of the pooled out-of-fold
    # predictions is kept as 'pooled_mean' / 'pooled_sd': it assumes that scores from different folds share
    # one scale, which margin-based scores need not do.
    for lab in run["labels"]:
        rep, clf = lab.split("|")
        pooled = pooled_metrics(run, lab)
        for m in METRICS:
            fm = foldm[lab][m].reshape(run["n_repeats"], run["n_folds"])
            metric_rows.append({"task": task, "setting": setting, "pipeline": lab, "representation": rep,
                                "classifier": clf, "metric": m, "mean": float(np.nanmean(fm)),
                                "sd": float(np.nanstd(np.nanmean(fm, axis=1), ddof=1)),
                                "pooled_mean": pooled[m][0], "pooled_sd": pooled[m][1]})
    prev = float(run["y"].mean())
    metric_rows.append({"task": task, "setting": setting, "pipeline": "MAJORITY", "representation": "-",
                        "classifier": "majority class", "metric": "accuracy", "mean": max(prev, 1 - prev), "sd": 0.0,
                        "pooled_mean": max(prev, 1 - prev), "pooled_sd": 0.0})
    for metric in TEST_METRICS:
        block = []
        for cid, desc, a, b, where in COMPARISONS:
            if setting not in where or a not in foldm or b not in foldm:
                continue
            d = foldm[a][metric] - foldm[b][metric]
            t = corrected_resampled_ttest(d, ratio)
            rp = rope_probabilities(d, ratio, ROPE)
            block.append({"task": task, "setting": setting, "metric": metric, "id": cid, "comparison": desc,
                          "A": a, "B": b, "mean_A": float(np.nanmean(foldm[a][metric])),
                          "mean_B": float(np.nanmean(foldm[b][metric])), "diff": t["mean_diff"],
                          "ci_lo": t["ci95"][0], "ci_hi": t["ci95"][1], "t": t["t"], "p": t["p"], **rp})
        for row, padj in zip(block, holm([r["p"] for r in block])):
            row["p_holm"] = padj
        comp_rows += block
    # inner-loop selections
    for lab in run["labels"]:
        for key in ("bw", "lam", "C", "k", "g"):
            vals = [s[lab][key] for s in run["sel"] if lab in s and key in s[lab]]
            for val, cnt in Counter(vals).items():
                sel_rows.append({"task": task, "setting": setting, "pipeline": lab, "parameter": key,
                                 "value": float(val), "share": cnt / len(vals)})

metrics = pd.DataFrame(metric_rows)
metrics.to_csv(TAB / "metrics_long.csv", index=False)
comps = pd.DataFrame(comp_rows)
comps.to_csv(TAB / "comparisons.csv", index=False)
pd.DataFrame(sel_rows).to_csv(TAB / "selection.csv", index=False)
print(f"{len(runs)} runs, {len(metrics)} metric rows, {len(comps)} comparisons")

# ------------------------------------------------------------------------------------------- 2. capacities
tasks = {t.name: t for t in data.all_tasks() + data.sensitivity_tasks()}


def impute_all(t, setting):
    xi = np.where(np.isnan(t.X_ind), np.nan_to_num(np.round(np.nanmean(t.X_ind, axis=0))), t.X_ind)
    if setting == "B":
        z = np.where(np.isnan(t.Z), np.nan_to_num(np.nanmedian(t.Z, axis=0)), t.Z)
    else:
        z = np.zeros((t.n, 0))
    return xi, z


def choose_lam(x, y, n_ind, kind):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    best = None
    for lam in LAMS:
        aucs = []
        for tr, te in cv.split(x, y):
            m = CapacityLogit(n_ind=n_ind, kind=kind, lam=lam).fit(x[tr], y[tr])
            aucs.append(fast_auc(y[te], m.decision_function(x[te])))
        s = float(np.nanmean(aucs))
        if best is None or s > best[0] + 1e-12:
            best = (s, lam)
    return best[1]


def boot_fit(x, y, n_ind, kind, lam, flip, seed):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=int((y == c).sum()), replace=True) for c in (0, 1)])
    xb, yb = x[idx], y[idx]
    free = CapacityLogit(n_ind=n_ind, kind=kind, lam=lam, orient="data").fit(xb, yb)
    xo = xb.copy()
    xo[:, :n_ind] = np.where(flip, 1 - xo[:, :n_ind], xo[:, :n_ind])
    fixed = CapacityLogit(n_ind=n_ind, kind=kind, lam=lam, orient="prior").fit(xo, yb)
    return free.flip_.tolist(), fixed.shapley_.tolist(), fixed.interaction_.tolist(), bool(fixed.degenerate_)


capacity_out = {}
for (task, setting), run in runs.items():
    t = tasks[task]
    xi, z = impute_all(t, setting)
    x = np.hstack([xi, z])
    n = xi.shape[1]
    entry = {"indicators": t.ind_names, "n": int(t.n)}
    for kind in ("add", "2add"):
        lam = choose_lam(x, t.y, n, kind)
        full = CapacityLogit(n_ind=n, kind=kind, lam=lam).fit(x, t.y)
        boots = Parallel(n_jobs=-1)(delayed(boot_fit)(x, t.y, n, kind, lam, full.flip_, 1000 + b) for b in range(N_BOOT))
        flips = np.array([b[0] for b in boots])
        shap = np.array([b[1] for b in boots])
        inter = np.array([b[2] for b in boots])
        sign = np.where(full.flip_, -1.0, 1.0)
        lo, hi = np.quantile(shap, [0.025, 0.975], axis=0)
        ilo, ihi = np.quantile(inter, [0.025, 0.975], axis=0)
        # fold stability of the signed Shapley vector across the 100 outer-fold models
        vecs = np.array([c[kind]["signed_shapley"] for c in run["cap"] if kind in c])
        taus = [kendalltau(vecs[a], vecs[b]).statistic for a, b in combinations(range(len(vecs)), 2)]
        pairs = []
        for i, j in combinations(range(n), 2):
            pairs.append({"i": t.ind_names[i], "j": t.ind_names[j], "I": float(full.interaction_[i, j]),
                          "lo": float(ilo[i, j]), "hi": float(ihi[i, j]),
                          "excludes_zero": bool(ilo[i, j] > 0 or ihi[i, j] < 0)})
        entry[kind] = {
            "lambda": lam, "gain": float(full.gain_), "degenerate": bool(full.degenerate_),
            "orientation_flipped": full.flip_.tolist(),
            "orientation_bootstrap_agreement": (flips == full.flip_).mean(axis=0).round(3).tolist(),
            "shapley": full.shapley_.tolist(), "signed_shapley": (sign * full.shapley_).tolist(),
            "shapley_lo": lo.tolist(), "shapley_hi": hi.tolist(),
            "n_shapley_ci_excluding_uniform": int(np.sum((lo > 1 / n) | (hi < 1 / n))),
            "shapley_range_max_minus_min": float(full.shapley_.max() - full.shapley_.min()),
            "share_degenerate_bootstrap": float(np.mean([b[3] for b in boots])),
            "fold_kendall_tau_mean": float(np.nanmean(taus)), "fold_kendall_tau_sd": float(np.nanstd(taus)),
            "share_folds_degenerate": float(np.mean([c[kind]["degenerate"] for c in run["cap"] if kind in c])),
            "interactions": pairs if kind == "2add" else [],
            "n_interactions_excluding_zero": int(sum(p["excludes_zero"] for p in pairs)) if kind == "2add" else 0,
        }
    capacity_out[f"{task}|{setting}"] = entry
    c2 = entry["2add"]
    print(f"{task:22s} {setting}  2add: lam={c2['lambda']:.0e} tau={c2['fold_kendall_tau_mean']:.2f} "
          f"shapley CIs excluding 1/n: {c2['n_shapley_ci_excluding_uniform']}/{n}  "
          f"interactions excluding 0: {c2['n_interactions_excluding_zero']}/{n * (n - 1) // 2}", flush=True)
(TAB / "capacity.json").write_text(json.dumps(capacity_out, indent=1))

# ------------------------------------------------------------------------------------------- 3. kernel diagnostics
krows = []
for name, t in tasks.items():
    xi, _ = impute_all(t, "A")
    n = xi.shape[1]
    y = t.y
    sq = ((xi[:, None, :] - xi[None, :, :]) ** 2).sum(-1)
    k_rbf = np.exp(-sq / n)
    krows.append({"task": name, "kernel": "RBF (gamma = 1/n)", "qubits": 0, "bandwidth": np.nan,
                  "offdiag_mean": qk.offdiag_stats(k_rbf)[0], "offdiag_var": qk.offdiag_stats(k_rbf)[1],
                  "alignment": qk.kernel_target_alignment(k_rbf, y),
                  "effective_rank": float(np.exp(-np.sum((w := np.clip(np.linalg.eigvalsh(k_rbf), 1e-15, None) / np.trace(k_rbf)) * np.log(w))))})
    for bw in (0.25, 0.5, 1.0, float(np.pi / 2)):
        k = qk.fidelity_kernel(xi * bw, backend="gpu")           # GPU when reachable, CPU otherwise (same values)
        w = np.clip(np.linalg.eigvalsh(k), 1e-15, None) / np.trace(k)
        krows.append({"task": name, "kernel": "ZZ fidelity (raw indicators)", "qubits": n, "bandwidth": bw,
                      "offdiag_mean": qk.offdiag_stats(k)[0], "offdiag_var": qk.offdiag_stats(k)[1],
                      "alignment": qk.kernel_target_alignment(k, y),
                      "effective_rank": float(np.exp(-np.sum(w * np.log(w))))})
pd.DataFrame(krows).to_csv(TAB / "kernel_diagnostics.csv", index=False)
print(pd.DataFrame(krows).round(4).to_string(index=False))
