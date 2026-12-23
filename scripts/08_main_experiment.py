"""Main experiment: representations x classifiers under 20 x 5-fold nested cross-validation.

Setting A: the binary indicators alone (isolates the aggregation question; quantum kernels included).
Setting B: indicators plus all covariates (the realistic prediction problem).

Usage:  python scripts/08_main_experiment.py [task ...]      (default: all main and sensitivity tasks)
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import data  # noqa: E402
from chofuse.cv import run_task, save_run  # noqa: E402
from chofuse.stats import fast_auc  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "main"
SEED, N_REPEATS, N_FOLDS = 2026, 20, 5


def config(n_ind: int) -> dict:
    return {"fixed": ["RAW", "MEAN", "MEANO"],
            "kinds": ["sym", "add", "2add"] + (["full"] if n_ind <= 5 else []),
            "clfs": ["LR", "SVM", "KNN", "QSVM"], "raw_only": ["GBM", "RF"], "shots": 1024}


def main() -> None:
    tasks = data.all_tasks() + data.sensitivity_tasks()
    wanted = set(sys.argv[1:])
    summaries = []
    for t in tasks:
        summaries.append(t.summary())
        if wanted and t.name not in wanted:
            continue
        for setting in ("A", "B"):
            z = t.Z if setting == "B" else np.zeros((t.n, 0))
            cfg = config(t.X_ind.shape[1])
            run = run_task(t.X_ind, z, t.y, cfg, n_repeats=N_REPEATS, n_folds=N_FOLDS, seed=SEED, n_jobs=-1)
            save_run(run, t.y, OUT / f"{t.name}_{setting}",
                     {"task": t.name, "setting": setting, "title": t.title, "ind_names": t.ind_names,
                      "n": t.n, "n_ind": t.X_ind.shape[1], "n_cov": int(z.shape[1]), "seed": SEED, "config": cfg})
            auc = {k: float(np.mean([fast_auc(t.y, run["scores"][k][r]) for r in range(N_REPEATS)]))
                   for k in run["labels"]}
            top = sorted(auc.items(), key=lambda kv: -kv[1])[:5]
            print(f"{t.name:22s} {setting}  {run['seconds']:6.0f}s  {len(run['labels'])} pipelines  top AUROC: "
                  + ", ".join(f"{k}={v:.3f}" for k, v in top), flush=True)
    (ROOT / "results" / "task_summary.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
