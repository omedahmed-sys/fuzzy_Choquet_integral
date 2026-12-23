"""GPU extension: the one quantum configuration that exceeds the 14-qubit CPU budget.

Early-stage diabetes, Setting B, raw features = 14 symptom indicators + age + sex = 16 qubits.
Same folds, seeds and inner selection as scripts/08_main_experiment.py, so the result is paired
with every other pipeline of that task.  Single process (one CUDA context).
"""
from __future__ import annotations

import os

os.environ["CHOFUSE_GPU"] = "1"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")

import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import data, gpu  # noqa: E402
from chofuse import quantum as qk  # noqa: E402
from chofuse.cv import run_task, save_run  # noqa: E402
from chofuse.stats import fast_auc  # noqa: E402

warnings.filterwarnings("ignore")
if not gpu.enabled():
    raise SystemExit(f"GPU backend not usable: {gpu.device_name()}")
print("GPU:", gpu.device_name(), "| qubit budget:", qk.max_qubits(), flush=True)

t = data.load_diabetes()
cfg = {"fixed": ["RAW"], "kinds": [], "clfs": ["QSVM"], "raw_only": [], "shots": 1024}
run = run_task(t.X_ind, t.Z, t.y, cfg, n_repeats=20, n_folds=5, seed=2026, n_jobs=1)
save_run(run, t.y, ROOT / "results" / "gpu" / "diabetes_B_raw_qsvm16",
         {"task": t.name, "setting": "B", "qubits": int(t.X_ind.shape[1] + t.Z.shape[1]), "device": gpu.device_name(),
          "seed": 2026, "config": cfg})
for k in run["labels"]:
    auc = float(np.mean([fast_auc(t.y, run["scores"][k][r]) for r in range(run["n_repeats"])]))
    print(f"{k}: AUROC {auc:.4f}")
print(f"{run['seconds']:.0f} s on the GPU for 100 outer folds (1,600 kernel builds at 16 qubits)")
