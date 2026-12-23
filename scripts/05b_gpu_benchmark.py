"""CPU vs GPU for the only GPU-amenable part of the study: the ZZ feature-map state-vector kernel.

Checks that both backends give the same kernel and times them.  Writes results/gpu_benchmark.json.
Run on an otherwise idle machine for meaningful CPU timings.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import gpu  # noqa: E402
from chofuse import quantum as qk  # noqa: E402

rng = np.random.default_rng(3)
report = {"device": gpu.device_name(), "gpu_available": gpu.available(), "rows": []}
print("GPU:", report["device"])
if not gpu.available():
    (ROOT / "results" / "gpu_benchmark.json").write_text(json.dumps(report, indent=2))
    raise SystemExit("no usable GPU")

N_POINTS = 250
qk.MAX_QUBITS = 16                       # lift the CPU budget for the purpose of this timing only
for d in (4, 8, 12, 14, 16):
    x = np.hstack([(rng.random((N_POINTS, d - 1)) < 0.4).astype(float), rng.random((N_POINTS, 1))]) * 0.5

    os.environ["CHOFUSE_GPU"] = "0"
    t0 = time.perf_counter()
    k_cpu = qk.fidelity_kernel(x)
    t_cpu = time.perf_counter() - t0

    os.environ["CHOFUSE_GPU"] = "1"
    qk.fidelity_kernel(x[:8])            # warm-up: CUDA context and kernel compilation
    t0 = time.perf_counter()
    k_gpu = qk.fidelity_kernel(x)
    t_gpu = time.perf_counter() - t0

    row = {"qubits": d, "points": N_POINTS, "cpu_seconds": round(t_cpu, 3), "gpu_seconds": round(t_gpu, 3),
           "speedup": round(t_cpu / t_gpu, 1), "max_abs_difference": float(np.abs(k_cpu - k_gpu).max())}
    report["rows"].append(row)
    print(row)
    assert row["max_abs_difference"] < 1e-9

(ROOT / "results" / "gpu_benchmark.json").write_text(json.dumps(report, indent=2))
