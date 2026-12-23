"""Optional CUDA backend (CuPy) for the ZZ feature-map state-vector kernel.

The GPU is used only when the environment variable ``CHOFUSE_GPU=1`` is set *and* CuPy can reach a
device.  It is deliberately opt-in: the cross-validation engine runs many worker processes, and a
CUDA context per worker would exhaust an 8 GB card.  GPU runs are therefore single-process.

Everything else in the study (scikit-learn estimators, the capacity learners) is CPU-only by nature:
the models are tiny and the cost is in the number of fits, which is spread over the CPU cores.
"""
from __future__ import annotations

import os

import numpy as np

_STATE: dict = {"checked": False, "cp": None, "error": None}
MAX_QUBITS_GPU = 16


def available() -> bool:
    if not _STATE["checked"]:
        _STATE["checked"] = True
        try:
            import cupy as cp

            cp.cuda.Device(0).use()
            float(cp.arange(4, dtype=cp.float64).sum())
            _STATE["cp"] = cp
        except Exception as exc:  # noqa: BLE001  (missing driver, DLL, or device)
            _STATE["error"] = f"{type(exc).__name__}: {exc}"
    return _STATE["cp"] is not None


def enabled() -> bool:
    return os.environ.get("CHOFUSE_GPU", "0") == "1" and available()


def device_name() -> str:
    if not available():
        return f"unavailable ({_STATE['error']})"
    cp = _STATE["cp"]
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    return f"{name} ({props['totalGlobalMem'] / 2**30:.1f} GB), CuPy {cp.__version__}"


def zz_gram(uniq: np.ndarray, reps: int, tables) -> np.ndarray:
    """|<psi(a)|psi(b)>|^2 for the rows of ``uniq`` (angles), evaluated on the GPU in double precision."""
    cp = _STATE["cp"]
    bits, pairs, xor = tables
    n, d = uniq.shape
    dim = 1 << d
    bits_g = cp.asarray(bits.T)                                  # (d, 2^d)
    xor_g = cp.asarray(xor.T) if pairs.shape[0] else None        # (P, 2^d)
    psi = cp.empty((n, dim), dtype=cp.complex128)
    chunk = max(1, int(1.5e7 // dim))                            # bounds temporaries to roughly 1.2 GB
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for start in range(0, n, chunk):
        x = cp.asarray(uniq[start:start + chunk])
        phase = 2.0 * (x @ bits_g)
        if xor_g is not None:
            coef = 2.0 * (np.pi - x[:, pairs[:, 0]]) * (np.pi - x[:, pairs[:, 1]])
            phase += coef @ xor_g
        diag = cp.exp(1j * phase)
        del phase
        part = cp.zeros((x.shape[0], dim), dtype=cp.complex128)
        part[:, 0] = 1.0
        for _ in range(reps):
            out = part
            for q in range(d):
                out = out.reshape(x.shape[0], 1 << (d - q - 1), 2, 1 << q)
                a, b = out[:, :, 0, :], out[:, :, 1, :]
                out = cp.stack([a + b, a - b], axis=2) * inv_sqrt2
            part = diag * out.reshape(x.shape[0], dim)
        psi[start:start + chunk] = part
        del diag, part, out
    gram = cp.abs(psi.conj() @ psi.T) ** 2
    res = cp.asnumpy(gram)
    del psi, gram
    cp.get_default_memory_pool().free_all_blocks()
    return res
