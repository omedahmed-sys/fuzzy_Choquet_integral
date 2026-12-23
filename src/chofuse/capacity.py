"""Discrete capacities (fuzzy measures) on N = {0, ..., n-1} and the Choquet integral.

A set A is encoded as a bitmask (bit i set <=> i in A); a capacity is a vector ``mu`` of
length 2**n indexed by bitmask with mu[0] = 0, mu[2**n - 1] = 1 and A <= B => mu[A] <= mu[B].
"""
from __future__ import annotations

from itertools import combinations
from math import comb, factorial

import numpy as np

__all__ = [
    "cardinalities", "mobius", "zeta", "choquet", "owa", "symmetric_capacity", "owa_weights",
    "shapley", "interaction_matrix", "is_monotone", "additivity_order", "capacity_from_2add",
    "minmax_to_mobius", "mobius_to_minmax", "symmetrize", "PAPER_PHI3", "PAPER_PHI4",
    "paper_table8_capacity",
]

#: Table 5/6 of Fatima & Khushal (2026): value assigned when 0, 1, 2, 3 of three indicators are present.
PAPER_PHI3 = np.array([0.0, 0.25, 0.75, 1.0])
#: Section 3.5 / Table 8 (as described in the text): 0, 1, 2, 3, 4 of four indicators present.
PAPER_PHI4 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


def cardinalities(n: int) -> np.ndarray:
    """|A| for every bitmask A in 0 .. 2**n - 1."""
    masks = np.arange(1 << n)
    return np.array([int(m).bit_count() for m in masks])


def zeta(m: np.ndarray) -> np.ndarray:
    """Capacity from Moebius representation: mu(A) = sum_{B subset A} m(B)."""
    mu = np.array(m, dtype=float)
    n = int(np.log2(mu.size))
    for i in range(n):
        bit = 1 << i
        idx = np.arange(mu.size)
        has = idx[(idx & bit) != 0]
        mu[has] += mu[has ^ bit]
    return mu


def mobius(mu: np.ndarray) -> np.ndarray:
    """Moebius transform m(A) = sum_{B subset A} (-1)^{|A \\ B|} mu(B)."""
    m = np.array(mu, dtype=float)
    n = int(np.log2(m.size))
    for i in range(n):
        bit = 1 << i
        idx = np.arange(m.size)
        has = idx[(idx & bit) != 0]
        m[has] -= m[has ^ bit]
    return m


def choquet(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Choquet integral of the rows of ``x`` (non-negative) with respect to ``mu``.

    C_mu(x) = sum_k (x_(k) - x_(k-1)) mu({(k), ..., (n)}) with x_(1) <= ... <= x_(n), x_(0) = 0.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    order = np.argsort(x, axis=1, kind="stable")
    xs = np.take_along_axis(x, order, axis=1)
    bits = np.left_shift(1, order)
    upper = np.cumsum(bits[:, ::-1], axis=1)[:, ::-1]       # bitmask of {(k), ..., (n)}
    diffs = np.diff(xs, axis=1, prepend=0.0)
    return (diffs * mu[upper]).sum(axis=1)


def owa(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Ordered weighted average; w[k] multiplies the (k+1)-th *smallest* argument."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return np.sort(x, axis=1) @ np.asarray(w, dtype=float)


def symmetric_capacity(phi: np.ndarray) -> np.ndarray:
    """mu(A) = phi[|A|] for phi of length n + 1 with phi[0] = 0, phi[n] = 1."""
    phi = np.asarray(phi, dtype=float)
    return phi[cardinalities(phi.size - 1)]


def owa_weights(phi: np.ndarray) -> np.ndarray:
    """OWA weights of the symmetric capacity phi: w_k = phi(n - k + 1) - phi(n - k), k = 1..n."""
    phi = np.asarray(phi, dtype=float)
    return np.diff(phi)[::-1].copy()


def symmetrize(mu: np.ndarray) -> np.ndarray:
    """Closest symmetric set function: average mu over sets of equal cardinality."""
    n = int(np.log2(mu.size))
    card = cardinalities(n)
    phi = np.array([mu[card == s].mean() for s in range(n + 1)])
    return phi[card]


def shapley(mu: np.ndarray) -> np.ndarray:
    """Shapley value phi_i = sum_{A subset N\\i} (n-|A|-1)! |A|! / n! * (mu(A+i) - mu(A))."""
    n = int(np.log2(mu.size))
    card = cardinalities(n)
    coef = np.array([factorial(n - s - 1) * factorial(s) / factorial(n) for s in range(n)])
    out = np.zeros(n)
    masks = np.arange(1 << n)
    for i in range(n):
        bit = 1 << i
        a = masks[(masks & bit) == 0]
        out[i] = np.sum(coef[card[a]] * (mu[a | bit] - mu[a]))
    return out


def interaction_matrix(mu: np.ndarray) -> np.ndarray:
    """Murofushi-Soneda pairwise interaction index I_ij (symmetric matrix, zero diagonal)."""
    n = int(np.log2(mu.size))
    card = cardinalities(n)
    out = np.zeros((n, n))
    if n < 2:
        return out
    coef = np.array([factorial(n - s - 2) * factorial(s) / factorial(n - 1) for s in range(n - 1)])
    masks = np.arange(1 << n)
    for i, j in combinations(range(n), 2):
        bi, bj = 1 << i, 1 << j
        a = masks[(masks & (bi | bj)) == 0]
        val = np.sum(coef[card[a]] * (mu[a | bi | bj] - mu[a | bi] - mu[a | bj] + mu[a]))
        out[i, j] = out[j, i] = val
    return out


def is_monotone(mu: np.ndarray, tol: float = 1e-9) -> bool:
    n = int(np.log2(mu.size))
    masks = np.arange(1 << n)
    for i in range(n):
        bit = 1 << i
        a = masks[(masks & bit) == 0]
        if np.any(mu[a | bit] < mu[a] - tol):
            return False
    return True


def additivity_order(mu: np.ndarray, tol: float = 1e-9) -> int:
    """Smallest k such that the Moebius transform vanishes on all sets larger than k."""
    m = mobius(mu)
    card = cardinalities(int(np.log2(mu.size)))
    nz = card[np.abs(m) > tol]
    return int(nz.max()) if nz.size else 0


def capacity_from_2add(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Capacity with Moebius masses m1[i] on singletons and m2[i, j] (i < j) on pairs."""
    n = len(m1)
    m = np.zeros(1 << n)
    for i in range(n):
        m[1 << i] = m1[i]
    for i, j in combinations(range(n), 2):
        m[(1 << i) | (1 << j)] = m2[i, j]
    return zeta(m)


def minmax_to_mobius(r: np.ndarray, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(r, p, q) >= 0 of  sum r_i x_i + sum p_ij min(x_i,x_j) + sum q_ij max(x_i,x_j)  ->  Moebius (m1, m2).

    Uses max(a, b) = a + b - min(a, b).  p and q are upper-triangular n x n arrays.
    """
    n = len(r)
    qs = q + q.T
    m1 = r + qs.sum(axis=1)
    m2 = np.triu(p - q, 1)
    assert m2.shape == (n, n)
    return m1, m2


def mobius_to_minmax(m1: np.ndarray, m2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical (r, p, q) with p_ij q_ij = 0.  r >= 0 iff the 2-additive set function is monotone."""
    m2 = np.triu(m2, 1)
    p = np.maximum(m2, 0.0)
    q = np.maximum(-m2, 0.0)
    r = m1 - (q + q.T).sum(axis=1)
    return r, p, q


def paper_table8_capacity() -> np.ndarray:
    """Table 8 of Fatima & Khushal (2026) exactly as printed (Feature 1 = bit 0, ..., Feature 4 = bit 3).

    The printed table equals |A|/4 everywhere except the row (1, 0, 1, 0), printed as 0.75.
    """
    mu = PAPER_PHI4[cardinalities(4)].copy()
    mu[(1 << 0) | (1 << 2)] = 0.75
    return mu


def n_parameters(n: int, kind: str) -> int:
    """Free parameters of a normalised capacity class on n elements."""
    return {
        "uniform": 0,
        "symmetric": n - 1,
        "additive": n - 1,
        "2-additive": n + comb(n, 2) - 1,
        "general": 2 ** n - 2,
    }[kind]
