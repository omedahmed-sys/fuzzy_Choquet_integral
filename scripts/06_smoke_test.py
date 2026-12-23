"""Load every task, print its summary, and time one outer fold of the engine per task/setting."""
from __future__ import annotations

import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import capacity as cp  # noqa: E402
from chofuse import data  # noqa: E402
from chofuse.cv import run_fold  # noqa: E402
from chofuse.stats import fast_auc  # noqa: E402

warnings.filterwarnings("ignore")
tasks = data.all_tasks()
summ = [t.summary() for t in tasks]
(ROOT / "results" / "task_summary.json").write_text(json.dumps(summ, indent=2))
for s in summ:
    print({k: s[k] for k in ("task", "n", "n_indicators", "n_covariates", "n_positive", "prevalence",
                              "n_exact_duplicate_rows", "n_distinct_indicator_profiles")})
    print("   indicators:", s["indicators"])

for t in tasks:
    n = t.X_ind.shape[1]
    for setting in ("A", "B"):
        z = t.Z if setting == "B" else np.zeros((t.n, 0))
        cfg = {"fixed": ["RAW", "MEAN", "MEANO"] + (["PAPER"] if n == 3 else []),
               "kinds": ["sym", "add", "2add"] + (["full"] if n <= 5 else []),
               "clfs": ["LR", "SVM", "KNN", "QSVM"], "raw_only": ["GBM", "RF"], "shots": 1024,
               "paper_phi": cp.PAPER_PHI3}
        tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(t.X_ind, t.y))
        t0 = time.perf_counter()
        fr = run_fold(t.X_ind, z, t.y, tr, te, cfg, seed=1)
        dt = time.perf_counter() - t0
        aucs = {k: round(fast_auc(t.y[te], v[0]), 3) for k, v in fr["out"].items()}
        print(f"\n{t.name} setting {setting}: {dt:.1f}s for one fold, {len(aucs)} pipelines")
        print("  ", aucs)
