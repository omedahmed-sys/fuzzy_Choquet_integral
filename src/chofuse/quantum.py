"""Exact state-vector simulation of the ZZ feature map and its fidelity kernel.

The circuit is the second-order Pauli-Z evolution feature map of Havlicek et al. (2019) in the
convention of Qiskit's ``ZZFeatureMap`` (full entanglement): each repetition applies H on every
qubit, P(2 x_i) on qubit i and, for every pair i < j, CX(i,j) P(2 (pi - x_i)(pi - x_j)) CX(i,j).
All these gates are diagonal after the Hadamards, so one repetition is

    |psi>  ->  D(x) H^{(x)d} |psi>,   D(x)|b> = exp(i [ sum_i 2 x_i b_i + sum_{i<j} 2 (pi-x_i)(pi-x_j)(b_i XOR b_j) ]) |b>.

The fidelity kernel is k(x, x') = |<psi(x)|psi(x')>|^2.  ``qiskit_kernel`` recomputes it with
Qiskit's own circuit library as an independent cross-check (see scripts/05_check_quantum.py).
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from . import gpu

MAX_QUBITS = 14            # state-vector budget on the CPU


def max_qubits() -> int:
    """Largest register simulated in the current process (16 when the GPU backend is switched on)."""
    return gpu.MAX_QUBITS_GPU if gpu.enabled() else MAX_QUBITS


@lru_cache(maxsize=None)
def _tables(d: int):
    idx = np.arange(1 << d)
    bits = ((idx[:, None] >> np.arange(d)[None, :]) & 1).astype(np.float64)        # (2^d, d)
    if d >= 2:
        pairs = np.array(list(combinations(range(d), 2)))
        xor = np.abs(bits[:, pairs[:, 0]] - bits[:, pairs[:, 1]])                   # (2^d, P)
    else:
        pairs = np.zeros((0, 2), dtype=int)
        xor = np.zeros((1 << d, 0))
    return bits, pairs, xor


def _hadamard_all(psi: np.ndarray, d: int) -> np.ndarray:
    """Apply H on every qubit to each row of psi (N, 2^d)."""
    n = psi.shape[0]
    out = psi
    for q in range(d):
        out = out.reshape(n, 1 << (d - q - 1), 2, 1 << q)
        a, b = out[:, :, 0, :], out[:, :, 1, :]
        out = np.stack([a + b, a - b], axis=2) * (1.0 / np.sqrt(2.0))
    return out.reshape(n, 1 << d)


def zz_states(x: np.ndarray, reps: int = 2) -> np.ndarray:
    """State vectors |psi(x)> for the rows of ``x`` (angles), shape (N, 2^d)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n, d = x.shape
    if d > MAX_QUBITS:
        raise ValueError(f"{d} qubits exceeds the {MAX_QUBITS}-qubit state-vector budget")
    bits, pairs, xor = _tables(d)
    phase = 2.0 * (x @ bits.T)
    if pairs.shape[0]:
        coef = 2.0 * (np.pi - x[:, pairs[:, 0]]) * (np.pi - x[:, pairs[:, 1]])
        phase = phase + coef @ xor.T
    diag = np.exp(1j * phase)
    psi = np.zeros((n, 1 << d), dtype=np.complex128)
    psi[:, 0] = 1.0
    for _ in range(reps):
        psi = diag * _hadamard_all(psi, d)
    return psi


def fidelity_kernel(xa: np.ndarray, xb: np.ndarray | None = None, reps: int = 2,
                    backend: str | None = None) -> np.ndarray:
    """k(x, x') = |<psi(x)|psi(x')>|^2, computed on unique rows only.

    backend: None  -> GPU if the process opted in (CHOFUSE_GPU=1) and a device is reachable, else CPU;
             'gpu' -> GPU if reachable (falls back to CPU otherwise); 'cpu' -> always CPU.
    """
    xa = np.atleast_2d(np.asarray(xa, dtype=float))
    same = xb is None
    xb = xa if same else np.atleast_2d(np.asarray(xb, dtype=float))
    stacked = xa if same else np.vstack([xa, xb])
    uniq, inv = np.unique(np.round(stacked, 12), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    use_gpu = gpu.available() if backend == "gpu" else (gpu.enabled() if backend is None else False)
    if use_gpu and uniq.shape[1] <= gpu.MAX_QUBITS_GPU:
        gram_u = gpu.zz_gram(uniq, reps, _tables(uniq.shape[1]))
    else:
        psi = zz_states(uniq, reps=reps)
        gram_u = np.abs(psi.conj() @ psi.T) ** 2
    ia = inv[:len(xa)]
    ib = ia if same else inv[len(xa):]
    return np.clip(gram_u[np.ix_(ia, ib)], 0.0, 1.0)


def binary_kernel_cache(n: int, profiles: np.ndarray, bandwidths, reps: int = 2, backend: str | None = "gpu") -> dict:
    """Fidelity kernels between all given 0/1 profiles, one Gram matrix per bandwidth.

    On binary indicators min-max scaling is the identity, so the kernel between two rows depends only
    on their profiles and the bandwidth: it can be simulated once per task instead of once per
    train/test partition.  ``index`` maps a profile bitmask to its row in ``gram`` (-1 if absent).
    """
    profiles = np.unique(np.rint(profiles).astype(np.int64), axis=0)
    masks = (profiles * (1 << np.arange(n))).sum(axis=1)
    index = np.full(1 << n, -1, dtype=np.int64)
    index[masks] = np.arange(len(masks))
    return {"n": n, "index": index,
            "gram": {float(bw): fidelity_kernel(profiles * float(bw), reps=reps, backend=backend) for bw in bandwidths}}


def cached_kernel(cache: dict, scaled: np.ndarray, bw: float) -> np.ndarray | None:
    """Look the rows of ``scaled`` (values in {0, bw}) up in a binary kernel cache; None on any miss."""
    if cache is None or float(bw) not in cache["gram"] or scaled.shape[1] != cache["n"]:
        return None
    bits = scaled / bw
    if not np.all((bits == 0.0) | (bits == 1.0)):
        return None
    idx = cache["index"][(bits.astype(np.int64) * (1 << np.arange(cache["n"]))).sum(axis=1)]
    if (idx < 0).any():
        return None
    return cache["gram"][float(bw)][np.ix_(idx, idx)]


def sample_shots(k: np.ndarray, shots: int, rng: np.random.Generator, symmetric: bool = False) -> np.ndarray:
    """Finite-shot estimate of a fidelity kernel.

    With the compute-uncompute (or swap) test each shot is a Bernoulli(k) trial, so the estimate
    of every entry is Binomial(shots, k) / shots exactly.  For a symmetric (train x train) matrix
    the upper triangle is sampled once and mirrored, and the diagonal is fixed to 1.
    """
    est = rng.binomial(shots, np.clip(k, 0.0, 1.0)) / float(shots)
    if symmetric:
        est = np.triu(est, 1)
        est = est + est.T
        np.fill_diagonal(est, 1.0)
    return est


def psd_project(k: np.ndarray) -> np.ndarray:
    """Nearest (Frobenius) positive semi-definite matrix: clip negative eigenvalues."""
    w, v = np.linalg.eigh((k + k.T) / 2.0)
    return (v * np.maximum(w, 0.0)) @ v.T


def qiskit_kernel(xa: np.ndarray, xb: np.ndarray, reps: int = 2) -> np.ndarray:
    """Independent reference implementation through Qiskit's circuit library and Statevector."""
    from qiskit.quantum_info import Statevector

    try:
        from qiskit.circuit.library import z_feature_map, zz_feature_map

        def circuit(row):
            # with a single qubit there is no ZZ term: the map reduces to the first-order Z feature map
            qc = (z_feature_map(1, reps=reps) if len(row) == 1
                  else zz_feature_map(len(row), reps=reps, entanglement="full"))
            return qc.assign_parameters(list(row))
    except ImportError:  # older Qiskit
        from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap

        def circuit(row):
            qc = (ZFeatureMap(1, reps=reps) if len(row) == 1
                  else ZZFeatureMap(len(row), reps=reps, entanglement="full"))
            return qc.assign_parameters(list(row))

    sa = [Statevector.from_instruction(circuit(r)).data for r in np.atleast_2d(xa)]
    sb = [Statevector.from_instruction(circuit(r)).data for r in np.atleast_2d(xb)]
    return np.abs(np.array(sa).conj() @ np.array(sb).T) ** 2


def kernel_target_alignment(k: np.ndarray, y: np.ndarray, centered: bool = True) -> float:
    """(Centered) kernel-target alignment  <K, yy'>_F / (||K||_F ||yy'||_F) with y in {-1, +1}."""
    t = 2.0 * np.asarray(y, dtype=float) - 1.0
    ky = np.outer(t, t)
    if centered:
        n = len(t)
        h = np.eye(n) - np.ones((n, n)) / n
        k, ky = h @ k @ h, h @ ky @ h
    den = np.linalg.norm(k) * np.linalg.norm(ky)
    return float(np.sum(k * ky) / den) if den > 0 else 0.0


def offdiag_stats(k: np.ndarray) -> tuple[float, float]:
    """Mean and variance of the off-diagonal kernel entries (concentration diagnostics)."""
    off = k[~np.eye(k.shape[0], dtype=bool)]
    return float(off.mean()), float(off.var())
