"""Numerical verification of every theoretical statement in the manuscript (Section 3).

Each check is exhaustive where the domain is finite and randomised (seeded) otherwise.
Writes results/theory_verification.json; exits non-zero if any check fails.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import capacity as cp  # noqa: E402

rng = np.random.default_rng(20261125)
TOL = 1e-10
checks: list[dict] = []


def record(name: str, ok: bool, **detail) -> None:
    checks.append({"check": name, "passed": bool(ok), **detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail if detail else ''}")


def random_capacity(n: int) -> np.ndarray:
    """Random monotone normalised capacity: mu(A) = max over a random chain-consistent construction."""
    raw = rng.random(1 << n)
    raw[0] = 0.0
    mu = np.zeros(1 << n)
    card = cp.cardinalities(n)
    for mask in np.argsort(card, kind="stable"):
        if mask == 0:
            continue
        subs = [mask ^ (1 << i) for i in range(n) if mask & (1 << i)]
        mu[mask] = max(mu[s] for s in subs) + raw[mask]
    return mu / mu[-1]


def binary_cube(n: int) -> np.ndarray:
    return np.array(list(product([0, 1], repeat=n)), dtype=float)


def masks_of(xb: np.ndarray) -> np.ndarray:
    return (xb.astype(int) * (1 << np.arange(xb.shape[1]))).sum(axis=1)


# --- Proposition 1: on binary vectors the Choquet integral is the capacity of the support ----
worst = 0.0
for n in range(1, 8):
    xb = binary_cube(n)
    for _ in range(20):
        mu = random_capacity(n)
        worst = max(worst, float(np.abs(cp.choquet(xb, mu) - mu[masks_of(xb)]).max()))
record("P1: C_mu(1_A) = mu(A) on {0,1}^n, n=1..7, 20 random capacities each (exhaustive in x)", worst < TOL,
       max_abs_error=worst)

# --- Proposition 1 (converse): every monotone F on {0,1}^n with F(0)=0, F(1)=1 is such an integral
worst = 0.0
for n in range(1, 7):
    for _ in range(20):
        mu = random_capacity(n)            # plays the role of an arbitrary monotone Boolean-domain function
        xb = binary_cube(n)
        f_vals = mu[masks_of(xb)]
        mu_f = np.zeros(1 << n)
        mu_f[masks_of(xb)] = f_vals         # mu_F(A) := F(1_A)
        worst = max(worst, float(np.abs(cp.choquet(xb, mu_f) - f_vals).max()))
        assert cp.is_monotone(mu_f)
record("P1 converse: F = C_{mu_F} with mu_F(A) = F(1_A)", worst < TOL, max_abs_error=worst)

# --- Proposition 2: symmetric capacity <=> OWA ------------------------------------------------
worst = 0.0
for n in range(1, 9):
    for _ in range(20):
        phi = np.concatenate([[0.0], np.sort(rng.random(n - 1)), [1.0]])
        mu = cp.symmetric_capacity(phi)
        x = rng.random((200, n))
        worst = max(worst, float(np.abs(cp.choquet(x, mu) - cp.owa(x, cp.owa_weights(phi))).max()))
        xb = binary_cube(n)
        worst = max(worst, float(np.abs(cp.choquet(xb, mu) - phi[xb.sum(1).astype(int)]).max()))
record("P2: Choquet w.r.t. symmetric capacity = OWA with w_k = phi(n-k+1) - phi(n-k); equals phi(|x|) on binary x",
       worst < TOL, max_abs_error=worst)

# --- Corollary 1: the two published lookups ---------------------------------------------------
mu3 = cp.symmetric_capacity(cp.PAPER_PHI3)
m3 = cp.mobius(mu3)
card3 = cp.cardinalities(3)
c1 = {
    "owa_weights": cp.owa_weights(cp.PAPER_PHI3).tolist(),
    "mobius_singletons": sorted(set(np.round(m3[card3 == 1], 12).tolist())),
    "mobius_pairs": sorted(set(np.round(m3[card3 == 2], 12).tolist())),
    "mobius_triple": float(m3[7]),
    "shapley": cp.shapley(mu3).tolist(),
    "interaction_pairs": sorted(set(np.round(cp.interaction_matrix(mu3)[np.triu_indices(3, 1)], 12).tolist())),
    "additivity_order": cp.additivity_order(mu3),
    "monotone": cp.is_monotone(mu3),
}
ok3 = (np.allclose(c1["owa_weights"], [0.25, 0.5, 0.25]) and c1["mobius_singletons"] == [0.25]
       and c1["mobius_pairs"] == [0.25] and abs(c1["mobius_triple"] + 0.5) < TOL
       and np.allclose(c1["shapley"], 1 / 3) and np.allclose(c1["interaction_pairs"], [0.0])
       and c1["additivity_order"] == 3 and c1["monotone"])
record("C1a: 'three-valued' lookup (0,.25,.75,1) = OWA(.25,.5,.25); Moebius (.25,.25,-.5); Shapley 1/3; I_ij = 0; 3-additive",
       ok3, **c1)

mu4 = cp.symmetric_capacity(cp.PAPER_PHI4)
x = rng.random((500, 4))
c2 = {
    "owa_weights": cp.owa_weights(cp.PAPER_PHI4).tolist(),
    "additivity_order": cp.additivity_order(mu4),
    "shapley": cp.shapley(mu4).tolist(),
    "max_abs_diff_from_arithmetic_mean": float(np.abs(cp.choquet(x, mu4) - x.mean(1)).max()),
    "max_abs_interaction": float(np.abs(cp.interaction_matrix(mu4)).max()),
}
ok4 = (np.allclose(c2["owa_weights"], 0.25) and c2["additivity_order"] == 1
       and c2["max_abs_diff_from_arithmetic_mean"] < TOL and c2["max_abs_interaction"] < TOL)
record("C1b: 'four-valued' lookup (0,.25,.5,.75,1) is the arithmetic mean (additive, uniform capacity)", ok4, **c2)

mu8 = cp.paper_table8_capacity()
c3 = {
    "monotone": cp.is_monotone(mu8),
    "symmetric": bool(np.allclose(mu8, cp.symmetrize(mu8))),
    "shapley": np.round(cp.shapley(mu8), 6).tolist(),
    "additivity_order": cp.additivity_order(mu8),
    "interaction_13": float(cp.interaction_matrix(mu8)[0, 2]),
}
record("C1c: Table 8 exactly as printed (row 1010 -> 0.75) is monotone but NOT symmetric", c3["monotone"] and not c3["symmetric"], **c3)

# --- Proposition 3: symmetric capacities force equal Shapley values and equal pairwise interactions
worst_s, worst_i = 0.0, 0.0
for n in range(2, 9):
    for _ in range(20):
        phi = np.concatenate([[0.0], np.sort(rng.random(n - 1)), [1.0]])
        mu = cp.symmetric_capacity(phi)
        worst_s = max(worst_s, float(np.abs(cp.shapley(mu) - 1 / n).max()))
        im = cp.interaction_matrix(mu)[np.triu_indices(n, 1)]
        worst_i = max(worst_i, float(im.max() - im.min()))
record("P3: symmetric capacity => Shapley value 1/n for every indicator and a single common I_ij", worst_s < TOL and worst_i < TOL,
       max_dev_shapley=worst_s, max_spread_interaction=worst_i)

# Moebius mass of a symmetric capacity on a set of size t is the t-th forward difference of phi at 0
worst = 0.0
for n in range(1, 9):
    phi = np.concatenate([[0.0], np.sort(rng.random(n - 1)), [1.0]])
    m = cp.mobius(cp.symmetric_capacity(phi))
    card = cp.cardinalities(n)
    for t in range(1, n + 1):
        from math import comb
        delta = sum((-1) ** (t - j) * comb(t, j) * phi[j] for j in range(t + 1))
        worst = max(worst, float(np.abs(m[card == t] - delta).max()))
record("P3b: m(T) = Delta^{|T|} phi(0) for symmetric capacities (=> k-additive iff phi is a polynomial of degree <= k)",
       worst < TOL, max_abs_error=worst)

# symmetric AND additive  <=>  uniform capacity |A|/n
ok = True
for n in range(2, 8):
    w = rng.random(n); w /= w.sum()
    mu_add = cp.capacity_from_2add(w, np.zeros((n, n)))
    sym = np.allclose(mu_add, cp.symmetrize(mu_add))
    ok &= (not sym)                                   # generic additive capacity is not symmetric
    mu_u = cp.symmetric_capacity(np.arange(n + 1) / n)
    ok &= cp.additivity_order(mu_u) == 1
record("P3c: the uniform capacity |A|/n is symmetric and additive; a generic additive capacity is not symmetric", ok)

# --- Proposition 4: 2-additive Choquet integral = non-negative min/max dictionary -----------
worst, all_monotone, all_repr = 0.0, True, True
for n in range(2, 8):
    for _ in range(30):
        r = rng.random(n) * (rng.random(n) < 0.8)
        p = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.4), 1)
        q = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.4), 1)
        m1, m2 = cp.minmax_to_mobius(r, p, q)
        total = m1.sum() + m2.sum()
        mu = cp.capacity_from_2add(m1 / total, m2 / total)
        all_monotone &= cp.is_monotone(mu)
        x = rng.random((100, n))
        val = x @ r
        for i, j in combinations(range(n), 2):
            val = val + p[i, j] * np.minimum(x[:, i], x[:, j]) + q[i, j] * np.maximum(x[:, i], x[:, j])
        worst = max(worst, float(np.abs(val / total - cp.choquet(x, mu)).max()))
        # converse: canonical decomposition of a monotone 2-additive capacity has r >= 0
        r2, p2, q2 = cp.mobius_to_minmax(m1 / total, m2 / total)
        all_repr &= bool((r2 > -1e-9).all()) and float(np.abs(p2 * q2).max()) == 0.0
        # Shapley / interaction read-off:  phi_i = m_i + 0.5 sum_j m_ij ,  I_ij = m_ij
        m2s = (m2 + m2.T) / total
        worst = max(worst, float(np.abs(cp.shapley(mu) - (m1 / total + 0.5 * m2s.sum(1))).max()))
        worst = max(worst, float(np.abs(cp.interaction_matrix(mu) - m2s).max()))
record("P4: sum r_i x_i + sum p_ij min + sum q_ij max with r,p,q >= 0  <=>  monotone 2-additive Choquet integral; "
       "phi_i = m_i + 0.5 sum_j m_ij, I_ij = m_ij", worst < 1e-9 and all_monotone and all_repr,
       max_abs_error=worst, all_monotone=bool(all_monotone), all_canonical_r_nonneg=bool(all_repr))

# a 2-additive set function that violates monotonicity has no non-negative representation
m1 = np.array([0.1, 0.1, 0.8]); m2 = np.zeros((3, 3)); m2[0, 1] = -0.3; m2[0, 2] = 0.3
mu_bad = cp.capacity_from_2add(m1, m2)
r_bad, _, _ = cp.mobius_to_minmax(m1, m2)
record("P4 (necessity): non-monotone 2-additive set function <=> negative canonical r", (not cp.is_monotone(mu_bad)) and r_bad.min() < 0,
       r=r_bad.tolist())

# --- Proposition 5 (data processing): fusion cannot raise the plug-in accuracy ceiling -------
def ceiling(cells: np.ndarray, y: np.ndarray) -> float:
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    tot = 0
    for c in np.unique(inv):
        yy = y[inv == c]
        tot += max(int(yy.sum()), int((1 - yy).sum()))
    return tot / len(y)


def mutual_information(cells: np.ndarray, y: np.ndarray) -> float:
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    mi, n = 0.0, len(y)
    for c in np.unique(inv):
        for cls in (0, 1):
            nxy = np.sum((inv == c) & (y == cls))
            if nxy:
                mi += nxy / n * np.log2(nxy * n / (np.sum(inv == c) * np.sum(y == cls)))
    return float(mi)


ok, n_trials = True, 0
for _ in range(300):
    n = int(rng.integers(2, 7)); N = int(rng.integers(30, 400))
    X = (rng.random((N, n)) < rng.random(n)).astype(int)
    Z = rng.integers(0, 3, size=(N, 2))
    y = (rng.random(N) < 0.2 + 0.6 * (X[:, 0] ^ X[:, -1])).astype(int)
    phi = np.concatenate([[0.0], np.sort(rng.random(n - 1)), [1.0]])
    fused = phi[X.sum(1)][:, None]
    raw_cells, fus_cells = np.hstack([X, Z]), np.hstack([np.round(fused, 12), Z])
    ok &= ceiling(fus_cells, y) <= ceiling(raw_cells, y) + 1e-12
    ok &= mutual_information(fus_cells, y) <= mutual_information(raw_cells, y) + 1e-9
    n_trials += 1
record("P5: plug-in accuracy ceiling and empirical mutual information never increase under count-based fusion", ok, trials=n_trials)

out = ROOT / "results" / "theory_verification.json"
out.write_text(json.dumps(checks, indent=2))
n_fail = sum(not c["passed"] for c in checks)
print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed -> {out}")
raise SystemExit(1 if n_fail else 0)
