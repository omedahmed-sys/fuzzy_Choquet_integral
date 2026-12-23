"""OULAD: does learned capacity fusion work when there are enough data to detect interactions?

Follows results/oulad_plan.md exactly (written before this script was run).
Outputs: results/oulad/oulad_{A,B}.npz/.json (out-of-fold predictions) and results/oulad_results.json
"""
from __future__ import annotations

import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse.cv import LAMS, run_task, save_run  # noqa: E402
from chofuse.learn import CapacityLogit  # noqa: E402
from chofuse.stats import all_metrics, corrected_resampled_ttest, fast_auc, holm, rope_probabilities  # noqa: E402

warnings.filterwarnings("ignore")
SEED, N_REPEATS, N_FOLDS, N_BOOT, ROPE = 2026, 5, 5, 200, 0.01
d = np.load(ROOT / "data" / "processed" / "oulad_day28.npz", allow_pickle=True)
X, LOGC, Z_ALL, y, groups = d["X_ind"], d["log_clicks"], d["Z"], d["y"], d["groups"]
names = [str(s) for s in d["ind_names"]]
n = X.shape[1]
CFG = {"fixed": ["RAW", "MEAN", "MEANO"], "kinds": ["sym", "add", "2add", "full"], "clfs": ["LR"], "raw_only": ["GBM"]}
COMPARISONS = [
    ("C1", "count (a-priori) - raw indicators", "MEAN|LR", "RAW|LR"),
    ("C2", "count (oriented) - raw indicators", "MEANO|LR", "RAW|LR"),
    ("C3", "learned symmetric - count (oriented)", "RAW|CLR-SYM", "MEANO|LR"),
    ("C4", "learned additive - count (oriented)", "RAW|CLR-ADD", "MEANO|LR"),
    ("C5", "2-additive - additive", "RAW|CLR-CHO2", "RAW|CLR-ADD"),
    ("C5g", "general capacity - additive", "RAW|CLR-FULL", "RAW|CLR-ADD"),
    ("C6", "2-additive - raw indicators (LR)", "RAW|CLR-CHO2", "RAW|LR"),
    ("C8", "gradient boosting - LR, raw indicators", "RAW|GBM", "RAW|LR"),
    ("C13", "click counts - yes/no indicators (LR)", "COUNTS|LR", "RAW|LR"),
    ("C14", "click counts - yes/no indicators (GBM)", "COUNTS|GBM", "RAW|GBM"),
]


def impute(a_tr, a_te):
    if a_tr.shape[1] == 0:
        return a_tr, a_te
    med = np.nan_to_num(np.nanmedian(a_tr, axis=0))
    return np.where(np.isnan(a_tr), med, a_tr), np.where(np.isnan(a_te), med, a_te)


def counts_fold(z, tr, te):
    """Reference that keeps the click counts instead of dichotomising them (same folds, fixed settings)."""
    ztr, zte = impute(z[tr], z[te])
    a, b = np.hstack([LOGC[tr], ztr]), np.hstack([LOGC[te], zte])
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((a - mu) / sd, y[tr])
    gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_depth=3, min_samples_leaf=5,
                                        class_weight="balanced", early_stopping=False, random_state=0).fit(a, y[tr])
    return lr.decision_function((b - mu) / sd), gb.predict_proba(b)[:, 1]


def fold_values(run, label, metric):
    out = []
    for r in range(run["n_repeats"]):
        for f in range(run["n_folds"]):
            idx = run["fold_id"][r] == f
            out.append(all_metrics(y[idx], run["scores"][label][r, idx], run["preds"][label][r, idx])[metric])
    return np.array(out)


def choose_lam(x, kind):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    best = None
    for lam in LAMS:
        aucs = [fast_auc(y[te], CapacityLogit(n_ind=n, kind=kind, lam=lam).fit(x[tr], y[tr]).decision_function(x[te]))
                for tr, te in cv.split(x, y, groups)]
        s = float(np.mean(aucs))
        if best is None or s > best[0] + 1e-12:
            best = (s, lam)
    return best[1]


uniq_students, inverse = np.unique(groups, return_inverse=True)
rows_of = [np.flatnonzero(inverse == i) for i in range(len(uniq_students))]


def boot_fit(x, kind, lam, flip, seed):
    """Cluster bootstrap: students, not registrations, are resampled."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])
    xb, yb = x[idx], y[idx]
    free = CapacityLogit(n_ind=n, kind=kind, lam=lam, orient="data").fit(xb, yb)
    xo = xb.copy()
    xo[:, :n] = np.where(flip, 1 - xo[:, :n], xo[:, :n])
    fixed = CapacityLogit(n_ind=n, kind=kind, lam=lam, orient="prior").fit(xo, yb)
    return free.flip_.tolist(), fixed.shapley_.tolist(), fixed.interaction_.tolist()


results = {"n": int(len(y)), "n_students": int(len(uniq_students)), "prevalence": float(y.mean()), "indicators": names,
           "protocol": f"{N_REPEATS} x {N_FOLDS}-fold stratified group CV (grouped by student), nested 3-fold selection",
           "settings": {}}
for setting in ("A", "B"):
    z = Z_ALL if setting == "B" else np.zeros((len(y), 0))
    run = run_task(X, z, y, CFG, n_repeats=N_REPEATS, n_folds=N_FOLDS, seed=SEED, n_jobs=-1, groups=groups)
    # no student on both sides of any split
    for r in range(N_REPEATS):
        for f in range(N_FOLDS):
            te = run["fold_id"][r] == f
            assert not set(groups[te]) & set(groups[~te])
    jobs = [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)]
    ref = Parallel(n_jobs=-1)(delayed(counts_fold)(z, np.flatnonzero(run["fold_id"][r] != f), np.flatnonzero(run["fold_id"][r] == f))
                              for r, f in jobs)
    for lab in ("COUNTS|LR", "COUNTS|GBM"):
        run["scores"][lab] = np.full((N_REPEATS, len(y)), np.nan)
        run["preds"][lab] = np.full((N_REPEATS, len(y)), -1, dtype=int)
    for (r, f), (s_lr, s_gb) in zip(jobs, ref):
        te = run["fold_id"][r] == f
        run["scores"]["COUNTS|LR"][r, te], run["preds"]["COUNTS|LR"][r, te] = s_lr, (s_lr > 0).astype(int)
        run["scores"]["COUNTS|GBM"][r, te], run["preds"]["COUNTS|GBM"][r, te] = s_gb, (s_gb > 0.5).astype(int)
    run["labels"] = sorted(run["scores"])
    save_run(run, y, ROOT / "results" / "oulad" / f"oulad_{setting}",
             {"task": "oulad", "setting": setting, "ind_names": names, "n": int(len(y)), "seed": SEED, "config": CFG})

    ratio = 1.0 / (N_FOLDS - 1)
    auc = {lab: fold_values(run, lab, "auroc") for lab in run["labels"]}
    mcc = {lab: fold_values(run, lab, "mcc") for lab in run["labels"]}
    block = []
    for cid, desc, a, b in COMPARISONS:
        diff = auc[a] - auc[b]
        t = corrected_resampled_ttest(diff, ratio)
        block.append({"id": cid, "comparison": desc, "auroc_A": float(auc[a].mean()), "auroc_B": float(auc[b].mean()),
                      "diff": t["mean_diff"], "ci95": list(t["ci95"]), "p": t["p"], **rope_probabilities(diff, ratio, ROPE),
                      "mcc_diff": float((mcc[a] - mcc[b]).mean())})
    for row, padj in zip(block, holm([b_["p"] for b_ in block])):
        row["p_holm"] = padj

    x_full = np.hstack([X, impute(z, z)[0]])
    caps = {}
    for kind in ("add", "2add"):
        lam = choose_lam(x_full, kind)
        full = CapacityLogit(n_ind=n, kind=kind, lam=lam).fit(x_full, y)
        boots = Parallel(n_jobs=-1)(delayed(boot_fit)(x_full, kind, lam, full.flip_, 5000 + b) for b in range(N_BOOT))
        flips, shap, inter = (np.array([b[i] for b in boots]) for i in range(3))
        lo, hi = np.quantile(shap, [0.025, 0.975], axis=0)
        ilo, ihi = np.quantile(inter, [0.025, 0.975], axis=0)
        key = {"add": "add", "2add": "2add"}[kind]
        vecs = np.array([c[key]["signed_shapley"] for c in run["cap"]])
        taus = [kendalltau(vecs[i], vecs[j]).statistic for i, j in combinations(range(len(vecs)), 2)]
        caps[kind] = {
            "lambda": lam, "gain": float(full.gain_),
            "protective": full.flip_.tolist(), "orientation_agreement": (flips == full.flip_).mean(0).round(3).tolist(),
            "shapley": full.shapley_.tolist(), "shapley_lo": lo.tolist(), "shapley_hi": hi.tolist(),
            "n_shapley_excluding_uniform": int(np.sum((lo > 1 / n) | (hi < 1 / n))),
            "fold_kendall_tau": float(np.nanmean(taus)),
            "interactions": [{"i": names[i], "j": names[j], "I": float(full.interaction_[i, j]), "lo": float(ilo[i, j]),
                              "hi": float(ihi[i, j]), "excludes_zero": bool(ilo[i, j] > 0 or ihi[i, j] < 0)}
                             for i, j in combinations(range(n), 2)] if kind == "2add" else [],
        }
    c = {b_["id"]: b_ for b_ in block}
    n_inter = sum(p["excludes_zero"] for p in caps["2add"]["interactions"])
    criteria = {
        "W1 learning weights beats counting": bool(c["C4"]["diff"] > 0.01 and c["C4"]["p_holm"] < 0.05),
        "W2 interactions matter": bool(c["C5"]["diff"] > 0.01 and c["C5"]["p_better"] >= 0.95 and n_inter >= 1),
        "W3 importance is unequal": bool(caps["2add"]["n_shapley_excluding_uniform"] >= 1),
        "W4 read-out is stable": bool(caps["2add"]["fold_kendall_tau"] > 0.7),
        "W5 no loss against raw logistic regression": bool(c["C6"]["diff"] >= -0.01),
    }
    results["settings"][setting] = {
        "seconds": run["seconds"], "n_covariates": int(z.shape[1]),
        "auroc": {lab: [float(auc[lab].mean()), float(auc[lab].reshape(N_REPEATS, N_FOLDS).mean(1).std(ddof=1))] for lab in run["labels"]},
        "comparisons": block, "capacity": caps, "n_interactions_excluding_zero": int(n_inter), "criteria": criteria,
    }
    print(f"\n===== Setting {setting}  ({run['seconds']:.0f} s) =====")
    for lab in ("RAW|LR", "MEAN|LR", "MEANO|LR", "RAW|CLR-SYM", "RAW|CLR-ADD", "RAW|CLR-CHO2", "RAW|CLR-FULL", "RAW|GBM",
                "COUNTS|LR", "COUNTS|GBM"):
        print(f"  AUROC {lab:14s} {auc[lab].mean():.4f}")
    for b_ in block:
        print(f"  {b_['id']:4s} {b_['comparison']:42s} {b_['diff']:+.4f}  [{b_['ci95'][0]:+.4f}, {b_['ci95'][1]:+.4f}]  "
              f"Holm p={b_['p_holm']:.3g}  P(worse/equiv/better)={b_['p_worse']:.2f}/{b_['p_equivalent']:.2f}/{b_['p_better']:.2f}")
    a2 = caps["2add"]
    for i in np.argsort(-np.array(a2["shapley"])):
        print(f"  Shapley {names[i]:10s} {'-' if a2['protective'][i] else '+'}{a2['shapley'][i]:.3f}  "
              f"[{a2['shapley_lo'][i]:.3f}, {a2['shapley_hi'][i]:.3f}]  direction agreement {a2['orientation_agreement'][i]:.2f}")
    for p in sorted(a2["interactions"], key=lambda q: -abs(q["I"])):
        print(f"  I({p['i']}, {p['j']}) = {p['I']:+.3f}  [{p['lo']:+.3f}, {p['hi']:+.3f}] {'*' if p['excludes_zero'] else ''}")
    print(f"  fold stability tau: additive {caps['add']['fold_kendall_tau']:.2f}, 2-additive {a2['fold_kendall_tau']:.2f}")
    for k_, v_ in criteria.items():
        print(f"  {'PASS' if v_ else 'FAIL'}  {k_}")

(ROOT / "results" / "oulad_results.json").write_text(json.dumps(results, indent=1))
