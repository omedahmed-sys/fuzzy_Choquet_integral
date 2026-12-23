"""Replication audit of Fatima & Khushal (2026), Table 9, on the file they used.

The paper does not define its binary 'Performance' target, its split seed or its hyper-parameters, so
every reading of the target is examined.  Nothing here uses the corrected UCI semantics: this script
asks only whether the *published numbers* can arise from the *published procedure*.

Outputs results/replication_audit.json
"""
from __future__ import annotations

import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import capacity as cp  # noqa: E402
from chofuse import data  # noqa: E402
from chofuse.cv import run_task, save_run  # noqa: E402
from chofuse.stats import all_metrics, plugin_ceiling  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results"
N_SPLITS = 2000
PAPER_TABLE9 = {  # accuracy as printed
    "SVM": {"ML": 0.65, "FML-3V": 0.99, "FML-4V": 0.97, "QML": 0.87, "FQML-3V": 0.98, "FQML-4V": 0.88},
    "KNN": {"ML": 0.65, "FML-3V": 0.99, "FML-4V": 0.98, "QML": 0.97, "FQML-3V": 0.77, "FQML-4V": 0.93},
}

df = data.load_hesp_kaggle_paper()
ORDER = ["AA", "BA", "BB", "CB", "CC", "DC", "DD", "Fail"]          # ranking implied by the Kaggle labels
rank = df["grade_label"].map({g: i for i, g in enumerate(ORDER)}).to_numpy()

ind3 = df[["project_work", "additional_work", "transportation"]].to_numpy()
ind4 = df[["project_work", "additional_work", "transportation", "notes"]].to_numpy()
cov = df[["attendance", "sex", "age"]].to_numpy()
REPS = {
    "RAW (6 features)": np.hstack([ind3, cov]),
    "FUSED-3V": np.hstack([cp.PAPER_PHI3[ind3.sum(1).astype(int)][:, None], cov]),
    "FUSED-4V": np.hstack([cp.PAPER_PHI4[ind4.sum(1).astype(int)][:, None], cov]),
}
# 'pass' = one of the j best Kaggle-labelled grades, j = 1..7  (j = 7 is the only reading named in the paper: Fail vs rest)
TARGETS = {f"pass = {'/'.join(ORDER[:j])}": (rank < j).astype(int) for j in range(1, 8)}

report: dict = {"n": len(df), "paper_table9": PAPER_TABLE9}

# ---------------------------------------------------------------- (a) attainability of the printed accuracies
att = {}
for nt in (43, 44):
    grid = np.arange(nt + 1) / nt
    att[nt] = {"rounded": sorted(set(np.round(grid, 2).tolist())),
               "truncated": sorted(set((np.floor(grid * 100) / 100).tolist()))}
printed = sorted({v for d in PAPER_TABLE9.values() for v in d.values()})
report["attainability"] = {
    str(p): {f"n_test={nt}": {"by_rounding": p in att[nt]["rounded"], "by_truncation": p in att[nt]["truncated"]}
             for nt in (43, 44)} for p in printed}
print("Attainability of printed accuracies on a 30% hold-out of 145 (43 or 44 test rows):")
for p, d in report["attainability"].items():
    print("  ", p, d)

# ---------------------------------------------------------------- (b) every target reading: class balance, ceilings
rows = []
for tname, yb in TARGETS.items():
    row = {"target": tname, "n_pass": int(yb.sum()), "majority_accuracy": round(float(max(yb.mean(), 1 - yb.mean())), 4)}
    for rname, x in REPS.items():
        row[f"ceiling {rname}"] = round(plugin_ceiling(np.round(x, 6), yb), 4)
    rows.append(row)
report["targets"] = rows
print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------- (c) distribution of single 70:30 hold-out accuracies
def split_accs(x, yb, seed):
    out = {}
    try:
        xtr, xte, ytr, yte = train_test_split(x, yb, test_size=0.3, random_state=seed)
        if len(np.unique(ytr)) < 2:
            return None
        out["SVM"] = float((SVC(kernel="linear").fit(xtr, ytr).predict(xte) == yte).mean())
        out["KNN"] = float((KNeighborsClassifier().fit(xtr, ytr).predict(xte) == yte).mean())
    except ValueError:
        return None
    return out


dist = {}
for tname, yb in TARGETS.items():
    for rname, x in REPS.items():
        res = Parallel(n_jobs=-1)(delayed(split_accs)(x, yb, s) for s in range(N_SPLITS))
        res = [r for r in res if r]
        for clf in ("SVM", "KNN"):
            a = np.array([r[clf] for r in res])
            dist[f"{tname} | {rname} | {clf}"] = {
                "mean": round(float(a.mean()), 4), "sd": round(float(a.std()), 4), "min": round(float(a.min()), 4),
                "q05": round(float(np.quantile(a, 0.05)), 4), "q95": round(float(np.quantile(a, 0.95)), 4),
                "max": round(float(a.max()), 4), "share_ge_0.97": round(float((a >= 0.97).mean()), 4),
                "share_le_0.66": round(float((a <= 0.66).mean()), 4), "n_splits": len(a)}
report["single_holdout_distribution"] = dist
tab = pd.DataFrame([{"key": k, **v} for k, v in dist.items()])
tab[["target", "rep", "clf"]] = tab["key"].str.split(" \\| ", expand=True)
print(tab[["target", "rep", "clf", "mean", "sd", "min", "max", "share_ge_0.97", "share_le_0.66"]].to_string(index=False))

# the published pattern needs, on ONE target: raw ~ 0.65 for both classifiers and fused >= 0.97
pattern = []
for tname in TARGETS:
    raw = [dist[f"{tname} | RAW (6 features) | {c}"] for c in ("SVM", "KNN")]
    fus = [dist[f"{tname} | {r} | {c}"] for r in ("FUSED-3V", "FUSED-4V") for c in ("SVM", "KNN")]
    pattern.append({"target": tname,
                    "raw_mean_accuracy": [r["mean"] for r in raw],
                    "fused_mean_accuracy": [f["mean"] for f in fus],
                    "max_fused_accuracy_over_all_splits": max(f["max"] for f in fus),
                    "share_fused_splits_ge_0.97": max(f["share_ge_0.97"] for f in fus),
                    "mean_gain_fused_minus_raw": round(float(np.mean([f["mean"] for f in fus]) - np.mean([r["mean"] for r in raw])), 4)})
report["pattern_check"] = pattern
print("\nPattern check (paper: raw 0.65 -> fused 0.97-0.99):")
print(pd.DataFrame(pattern).to_string(index=False))

# ---------------------------------------------------------------- (d) what a rule-generated label would do
# Table 7 of the paper maps (age, sex, attendance, fused level) to an outcome; in every listed rule the
# outcome is 'pass'/'may pass' only when attendance = always.  If the evaluated label were produced by such a
# rule (i.e. were a function of the model inputs) the classifiers would be scored on recovering the rule.
y_rule = (df["attendance"].to_numpy() == 1.0).astype(int)
rule = {}
for rname, x in REPS.items():
    res = [r for r in Parallel(n_jobs=-1)(delayed(split_accs)(x, y_rule, s) for s in range(500)) if r]
    rule[rname] = {c: round(float(np.mean([r[c] for r in res])), 4) for c in ("SVM", "KNN")}
report["rule_generated_label_illustration"] = {
    "label": "1[attendance = always] (a deterministic function of the inputs; illustrative only)", "mean_accuracy": rule}
print("\nIf the label were rule-generated from the inputs (illustration):", rule)

# ---------------------------------------------------------------- (e) the paper's pipelines under repeated nested CV
cv_rows = []
for tname in (ORDER and [f"pass = {'/'.join(ORDER[:j])}" for j in (4, 7)]):
    yb = TARGETS[tname]
    y_adverse = 1 - yb                                    # positive class = not passing
    for label, xi, phi in (("3V", ind3, cp.PAPER_PHI3), ("4V", ind4, cp.PAPER_PHI4)):
        cfg = {"fixed": ["RAW", "PAPER"], "kinds": [], "clfs": ["SVMLIN", "KNN", "QSVM", "QKNN"],
               "raw_only": [], "shots": 1024, "paper_phi": phi}
        run = run_task(xi, cov, y_adverse, cfg, n_repeats=20, n_folds=5, seed=2026, n_jobs=-1)
        save_run(run, y_adverse, OUT / "replication" / f"hespk_{label}_{'j4' if '/CB' in tname and 'CC' not in tname else 'j7'}",
                 {"target": tname, "group": label})
        for lab in run["labels"]:
            per_rep = [all_metrics(y_adverse, run["scores"][lab][r], run["preds"][lab][r]) for r in range(run["n_repeats"])]
            cv_rows.append({"target": tname, "group": label, "pipeline": lab,
                            **{m: round(float(np.mean([p[m] for p in per_rep])), 4) for m in per_rep[0]},
                            "accuracy_sd": round(float(np.std([p["accuracy"] for p in per_rep])), 4)})
report["nested_cv_of_paper_pipelines"] = cv_rows
print(pd.DataFrame(cv_rows).to_string(index=False))

(OUT / "replication_audit.json").write_text(json.dumps(report, indent=2))
print("\nwritten", OUT / "replication_audit.json")
