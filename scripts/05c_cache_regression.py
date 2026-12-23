"""Regression test for the GPU kernel cache.

Re-runs the slowest configuration (early-stage diabetes, Setting A: 14-qubit kernels) with the
kernels simulated once on the GPU and cached, and compares with the original CPU run, which
re-simulated the kernels in every train/test partition.

Three levels are checked separately, because a support vector machine is solved only to a
tolerance (1e-3 in libsvm) and therefore need not reproduce bit-for-bit from kernels that agree
to 1e-13:
  1. kernel level   : cached GPU kernel vs direct CPU kernel on real partitions (must agree to 1e-10);
  2. pipelines that do not involve a quantum kernel on the raw block (must be bit-identical);
  3. quantum pipelines: difference in scores, selected hyper-parameters and AUROC (reported).

Writes results/gpu_cache_regression.json.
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
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import data, gpu  # noqa: E402
from chofuse import quantum as qk  # noqa: E402
from chofuse.cv import GRIDS, load_run, run_task, save_run  # noqa: E402
from chofuse.stats import fast_auc  # noqa: E402

warnings.filterwarnings("ignore")
ref = load_run(ROOT / "results" / "main" / "diabetes_A")
t = data.load_diabetes()
z = np.zeros((t.n, 0))
n = t.X_ind.shape[1]

# ---------------------------------------------------------------- 1. kernel level, on real partitions
bws = sorted({p["bw"] for p in GRIDS["QSVM"]})
cache = qk.binary_kernel_cache(n, t.X_ind, bws, backend="gpu")
kdiff, decision_gap = 0.0, 0.0
for r in range(3):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=ref["seed"] + r).split(t.X_ind, t.y):
        for bw in bws:
            both = np.vstack([t.X_ind[tr], t.X_ind[te]]) * bw
            k_cached = qk.cached_kernel(cache, both, bw)
            k_direct = qk.fidelity_kernel(both, backend="cpu")
            kdiff = max(kdiff, float(np.abs(k_cached - k_direct).max()))
            if bw == bws[-1]:        # how far apart can two SVM solutions be on kernels that agree to 1e-13?
                na = len(tr)
                f1 = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(k_cached[:na, :na], t.y[tr])
                f2 = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(k_direct[:na, :na], t.y[tr])
                decision_gap = max(decision_gap, float(np.abs(f1.decision_function(k_cached[na:, :na])
                                                              - f2.decision_function(k_direct[na:, :na])).max()))
print(f"kernel level: max |K_cached(GPU) - K_direct(CPU)| over 60 partition/bandwidth pairs = {kdiff:.2e}")
print(f"SVM level   : max |decision difference| from those kernels (same C)             = {decision_gap:.2e}")

# ---------------------------------------------------------------- 2-3. full nested CV with the cache
run = run_task(t.X_ind, z, t.y, ref["config"], n_repeats=ref["n_repeats"], n_folds=ref["n_folds"], seed=ref["seed"], n_jobs=-1)
save_run(run, t.y, ROOT / "results" / "gpu" / "diabetes_A_cached", {"task": t.name, "setting": "A", "device": gpu.device_name()})
assert run["labels"] == ref["labels"] and np.array_equal(run["fold_id"], ref["fold_id"])


def auc(res, lab):
    return float(np.mean([fast_auc(t.y, res["scores"][lab][r]) for r in range(res["n_repeats"])]))


rows = []
for lab in run["labels"]:
    sel_new = [(s[lab].get("bw"), s[lab].get("C"), s[lab].get("lam")) for s in run["sel"]]
    sel_ref = [(s[lab].get("bw"), s[lab].get("C"), s[lab].get("lam")) for s in ref["sel"]]
    rows.append({"pipeline": lab,
                 "kind": ("finite-shot" if "-1024" in lab else "quantum, raw block" if lab == "RAW|QSVM"
                          else "quantum, fused" if "QSVM" in lab else "classical"),
                 "max_abs_score_diff": float(np.max(np.abs(run["scores"][lab] - ref["scores"][lab]))),
                 "predictions_changed": int(np.sum(run["preds"][lab] != ref["preds"][lab])),
                 "folds_with_different_selection": int(sum(a != b for a, b in zip(sel_new, sel_ref))),
                 "auroc_cached": auc(run, lab), "auroc_original": auc(ref, lab)})

by = {}
for r in rows:
    g = by.setdefault(r["kind"], {"pipelines": 0, "max_abs_score_diff": 0.0, "predictions_changed": 0,
                                  "folds_with_different_selection": 0, "max_abs_auroc_diff": 0.0})
    g["pipelines"] += 1
    g["max_abs_score_diff"] = max(g["max_abs_score_diff"], r["max_abs_score_diff"])
    g["predictions_changed"] += r["predictions_changed"]
    g["folds_with_different_selection"] += r["folds_with_different_selection"]
    g["max_abs_auroc_diff"] = max(g["max_abs_auroc_diff"], abs(r["auroc_cached"] - r["auroc_original"]))

report = {"device": gpu.device_name(), "seconds_original_cpu_run": ref["seconds"], "seconds_with_gpu_cache": run["seconds"],
          "seconds_kernel_cache_build": run["kernel_cache_seconds"], "speedup": ref["seconds"] / run["seconds"],
          "kernel_max_abs_diff_cached_vs_direct": kdiff, "svm_decision_max_abs_diff_from_equal_kernels": decision_gap,
          "by_kind": by, "pipelines": rows}
(ROOT / "results" / "gpu_cache_regression.json").write_text(json.dumps(report, indent=2))
print(f"wall time: {ref['seconds']:.0f} s (CPU, per-partition kernels) -> {run['seconds']:.0f} s (GPU cache), "
      f"{report['speedup']:.1f}x; cache build {run['kernel_cache_seconds']:.2f} s")
for kind, g in by.items():
    print(f"  {kind:20s} {g}")
r = next(x for x in rows if x["pipeline"] == "RAW|QSVM")
print("  RAW|QSVM:", r)
assert kdiff < 1e-10, "cached kernel differs from the direct kernel"
assert by["classical"]["max_abs_score_diff"] == 0.0, "a classical pipeline changed"
