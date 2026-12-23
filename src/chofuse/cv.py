"""Nested, leak-free evaluation of (representation x classifier) pipelines.

Outer loop: repeated stratified k-fold.  Inner loop (3-fold on the outer-training part) selects
every hyper-parameter, *including* the regularisation of a learned fusion, by mean AUROC.  Anything
that is estimated from data (imputation, scaling, indicator orientation, capacities, kernels) is
re-estimated inside each training part, so no test observation influences a fitted quantity.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from . import capacity as cp
from . import quantum as qk
from .learn import CapacityLogit
from .stats import fast_auc

LAMS = (1e-4, 1e-3, 1e-2, 1e-1)
KIND_LABEL = {"sym": "SYM", "add": "ADD", "2add": "CHO2", "full": "FULL"}
GRIDS = {
    "LR": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "SVM": [{"C": c, "g": g} for g in (0.1, 1.0, 10.0) for c in (0.1, 1.0, 10.0)],
    "SVMLIN": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "KNN": [{"k": k} for k in (3, 5, 9, 15)],
    "GBM": [{"it": 50, "lr": 0.1}, {"it": 150, "lr": 0.1}, {"it": 150, "lr": 0.03}],
    "RF": [{"leaf": 5}, {"leaf": 1}],
    "QSVM": [{"bw": b, "C": c} for b in (0.25, 0.5, 1.0, float(np.pi / 2)) for c in (0.1, 1.0, 10.0)],
    "QKNN": [{"bw": b, "k": k} for b in (0.25, 0.5, 1.0, float(np.pi / 2)) for k in (3, 5, 9, 15)],
}
QUANTUM = ("QSVM", "QKNN")


def _impute(xi_tr, z_tr, xi_te, z_te):
    if np.isnan(xi_tr).any() or np.isnan(xi_te).any():
        mode = np.nan_to_num(np.round(np.nanmean(xi_tr, axis=0)), nan=0.0)
        xi_tr = np.where(np.isnan(xi_tr), mode, xi_tr)
        xi_te = np.where(np.isnan(xi_te), mode, xi_te)
    if z_tr.shape[1] and (np.isnan(z_tr).any() or np.isnan(z_te).any()):
        med = np.nan_to_num(np.nanmedian(z_tr, axis=0), nan=0.0)
        z_tr = np.where(np.isnan(z_tr), med, z_tr)
        z_te = np.where(np.isnan(z_te), med, z_te)
    return xi_tr, z_tr, xi_te, z_te


class Split:
    """One train/test partition with lazily built, cached representations and kernels."""

    def __init__(self, xi, z, y, tr, te, paper_phi=None, kernel_cache=None):
        self.xi_tr, self.z_tr, self.xi_te, self.z_te = _impute(xi[tr], z[tr], xi[te], z[te])
        self.y_tr, self.y_te = y[tr], y[te]
        self.n_ind = xi.shape[1]
        self.paper_phi = paper_phi
        self.kernel_cache = kernel_cache
        self._rep, self._std, self._ker, self._model = {}, {}, {}, {}

    # -- fitted capacity models -------------------------------------------------------------
    def model(self, kind: str, lam: float) -> CapacityLogit:
        key = (kind, lam)
        if key not in self._model:
            m = CapacityLogit(n_ind=self.n_ind, kind=kind, lam=lam)
            self._model[key] = m.fit(np.hstack([self.xi_tr, self.z_tr]), self.y_tr)
        return self._model[key]

    # -- representations ----------------------------------------------------------------------
    def rep(self, key):
        if key in self._rep:
            return self._rep[key]
        xa, xb, za, zb, n = self.xi_tr, self.xi_te, self.z_tr, self.z_te, self.n_ind
        if key == "RAW":
            fa, fb = xa, xb
        elif key == "MEAN":
            fa, fb = xa.mean(1, keepdims=True), xb.mean(1, keepdims=True)
        elif key == "PAPER":
            phi = self.paper_phi
            fa = phi[np.rint(xa.sum(1)).astype(int)][:, None]
            fb = phi[np.rint(xb.sum(1)).astype(int)][:, None]
        elif key == "MEANO":
            flip = np.zeros(n, dtype=bool)
            for i in range(n):
                on, off = self.y_tr[xa[:, i] > 0.5], self.y_tr[xa[:, i] <= 0.5]
                flip[i] = bool(on.size and off.size and on.mean() < off.mean())
            fa = np.where(flip, 1 - xa, xa).mean(1, keepdims=True)
            fb = np.where(flip, 1 - xb, xb).mean(1, keepdims=True)
        else:
            m = self.model(*key)
            fa = m.fused(np.hstack([xa, za]))[:, None]
            fb = m.fused(np.hstack([xb, zb]))[:, None]
        self._rep[key] = (np.hstack([fa, za]), np.hstack([fb, zb]))
        return self._rep[key]

    def standardised(self, key):
        if key not in self._std:
            a, b = self.rep(key)
            mu, sd = a.mean(0), a.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            self._std[key] = ((a - mu) / sd, (b - mu) / sd)
        return self._std[key]

    def kernels(self, key, bw: float):
        """Fidelity kernels (train x train, test x train) after min-max scaling to [0, bw]."""
        ck = (key, bw)
        if ck not in self._ker:
            a, b = self.rep(key)
            lo, hi = a.min(0), a.max(0)
            span = np.where(hi > lo, hi - lo, 1.0)
            sa = np.clip((a - lo) / span, 0.0, 1.0) * bw
            sb = np.clip((b - lo) / span, 0.0, 1.0) * bw
            both = np.vstack([sa, sb])
            full = qk.cached_kernel(self.kernel_cache, both, bw) if key == "RAW" else None
            if full is None:                                   # not a pure binary block: simulate directly
                full = qk.fidelity_kernel(both)
            na = len(sa)
            self._ker[ck] = (full[:na, :na], full[na:, :na])
        return self._ker[ck]

    def n_features(self, key) -> int:
        return self.rep(key)[0].shape[1]


def clf_eval(name: str, params: dict, sp: Split, key, rng=None, shots=None):
    """Fit on the training part of ``sp`` and return (score, prediction) on its test part."""
    y = sp.y_tr
    if name in QUANTUM:
        ktr, kte = sp.kernels(key, params["bw"])
        if shots:
            ktr = qk.psd_project(qk.sample_shots(ktr, shots, rng, symmetric=True))
            kte = qk.sample_shots(kte, shots, rng)
        if name == "QSVM":
            m = SVC(kernel="precomputed", C=params["C"], class_weight="balanced").fit(ktr, y)
            s = m.decision_function(kte)
            return s, (s > 0).astype(int)
        k = min(params["k"], len(y))
        nn = np.argsort(-kte, axis=1, kind="stable")[:, :k]
        s = y[nn].mean(axis=1)
        return s, (s > 0.5).astype(int)
    a, b = sp.standardised(key)
    d = a.shape[1]
    if name == "LR":
        m = LogisticRegression(C=params["C"], class_weight="balanced", max_iter=2000).fit(a, y)
        s = m.decision_function(b)
        return s, (s > 0).astype(int)
    if name == "SVM":
        m = SVC(kernel="rbf", C=params["C"], gamma=params["g"] / d, class_weight="balanced").fit(a, y)
        s = m.decision_function(b)
        return s, (s > 0).astype(int)
    if name == "SVMLIN":
        m = SVC(kernel="linear", C=params["C"], class_weight="balanced").fit(a, y)
        s = m.decision_function(b)
        return s, (s > 0).astype(int)
    if name == "KNN":
        m = KNeighborsClassifier(n_neighbors=min(params["k"], len(y))).fit(a, y)
        return m.predict_proba(b)[:, 1], m.predict(b)
    if name == "GBM":
        m = HistGradientBoostingClassifier(max_iter=params["it"], learning_rate=params["lr"], max_depth=3,
                                           min_samples_leaf=5, class_weight="balanced", early_stopping=False,
                                           random_state=0).fit(a, y)
        return m.predict_proba(b)[:, 1], m.predict(b)
    if name == "RF":
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=params["leaf"],
                                   class_weight="balanced_subsample", random_state=0, n_jobs=1).fit(a, y)
        return m.predict_proba(b)[:, 1], m.predict(b)
    raise ValueError(name)


def _select(name: str, outer: Split, inners: list[Split], keys: list, grid=None):
    """Joint inner-CV choice of representation key (e.g. fusion regularisation) and classifier parameters."""
    grid = GRIDS[name] if grid is None else grid
    best = None
    for key in keys:
        for params in grid:
            aucs = [fast_auc(sp.y_te, clf_eval(name, params, sp, key)[0]) for sp in inners]
            aucs = [a for a in aucs if not np.isnan(a)]
            score = float(np.mean(aucs)) if aucs else 0.5
            if best is None or score > best[0] + 1e-12:
                best = (score, key, params)
    return best


def run_fold(xi, z, y, tr, te, cfg: dict, seed: int, groups=None) -> dict:
    n = xi.shape[1]
    paper_phi, kcache = cfg.get("paper_phi"), cfg.get("kernel_cache")
    outer = Split(xi, z, y, tr, te, paper_phi, kcache)
    if groups is None:
        inner_cv = StratifiedKFold(n_splits=cfg.get("inner_folds", 3), shuffle=True, random_state=seed)
        inner_parts = inner_cv.split(tr, y[tr])
    else:                                    # dependent records (same group) never straddle an inner split either
        inner_cv = StratifiedGroupKFold(n_splits=cfg.get("inner_folds", 3), shuffle=True, random_state=seed)
        inner_parts = inner_cv.split(tr, y[tr], groups[tr])
    inners = [Split(xi, z, y, tr[a], tr[b], paper_phi, kcache) for a, b in inner_parts]
    rng = np.random.default_rng(seed)
    out, sel, capinfo = {}, {}, {}

    def record(label, s, p, info):
        out[label] = (np.asarray(s, dtype=float), np.asarray(p, dtype=int))
        sel[label] = info

    groups = [(r, [r]) for r in cfg["fixed"]]
    groups += [(KIND_LABEL[k], [(k, lam) for lam in LAMS]) for k in cfg["kinds"]]
    for rep_label, keys in groups:
        names = list(cfg["clfs"]) + (list(cfg.get("raw_only", [])) if rep_label == "RAW" else [])
        for name in names:
            if name in QUANTUM and outer.n_features(keys[0]) > qk.max_qubits():
                continue
            score, key, params = _select(name, outer, inners, keys)
            s, p = clf_eval(name, params, outer, key)
            info = {"inner_auc": score, **params}
            if isinstance(key, tuple):
                info["lam"] = key[1]
            record(f"{rep_label}|{name}", s, p, info)
            if name in QUANTUM and cfg.get("shots"):
                s2, p2 = clf_eval(name, params, outer, key, rng=rng, shots=cfg["shots"])
                record(f"{rep_label}|{name}-{cfg['shots']}", s2, p2, info)

    # direct capacity-logit heads (joint fit of capacity and covariate coefficients)
    for kind in cfg["kinds"]:
        best = None
        for lam in LAMS:
            aucs = []
            for sp in inners:
                m = sp.model(kind, lam)
                aucs.append(fast_auc(sp.y_te, m.decision_function(np.hstack([sp.xi_te, sp.z_te]))))
            aucs = [a for a in aucs if not np.isnan(a)]
            score = float(np.mean(aucs)) if aucs else 0.5
            if best is None or score > best[0] + 1e-12:
                best = (score, lam)
        m = outer.model(kind, best[1])
        s = m.decision_function(np.hstack([outer.xi_te, outer.z_te]))
        record(f"RAW|CLR-{KIND_LABEL[kind]}", s, (s > 0).astype(int), {"inner_auc": best[0], "lam": best[1]})
        capinfo[kind] = {"signed_shapley": m.signed_shapley().tolist(), "gain": m.gain_,
                         "degenerate": bool(m.degenerate_), "flip": m.flip_.tolist(),
                         "interaction": m.interaction_.tolist(), "lam": best[1]}
    return {"out": out, "sel": sel, "cap": capinfo}


def run_task(xi, z, y, cfg: dict, n_repeats: int = 20, n_folds: int = 5, seed: int = 2026, n_jobs: int = -1,
             verbose: int = 0, groups=None) -> dict:
    """Repeated stratified k-fold evaluation.  Returns out-of-fold scores/predictions per pipeline.

    groups: optional array of group labels; when given, folds are stratified *group* folds, so that all
    records of one group (e.g. one student) fall on the same side of every outer and inner split.
    """
    n_obs = len(y)
    cfg = dict(cfg)
    quantum = [c for c in cfg.get("clfs", []) if c in QUANTUM]
    if quantum and z.shape[1] == 0 and "RAW" in cfg.get("fixed", []) and xi.shape[1] <= 16 and cfg.get("use_cache", True):
        # Setting A: the raw block is binary, so its fidelity kernels are simulated once (on the GPU when
        # one is reachable) over all 0/1 profiles that can occur, including mode-imputed ones.
        prof = np.where(np.isnan(xi), 0.0, xi)
        if np.isnan(xi).any():
            prof = np.vstack([prof, np.where(np.isnan(xi), 1.0, xi)])
        bws = sorted({p["bw"] for c in quantum for p in GRIDS[c]})
        t_k = time.perf_counter()
        cfg["kernel_cache"] = qk.binary_kernel_cache(xi.shape[1], prof, bws, backend=cfg.get("kernel_backend", "gpu"))
        cfg_cache_seconds = time.perf_counter() - t_k
    else:
        cfg_cache_seconds = 0.0
    jobs = []
    for r in range(n_repeats):
        if groups is None:
            parts = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + r).split(xi, y)
        else:
            parts = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + r).split(xi, y, groups)
        for f, (tr, te) in enumerate(parts):
            jobs.append((r, f, tr, te))
    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(run_fold)(xi, z, y, tr, te, cfg, seed * 1000 + r * 10 + f, groups) for r, f, tr, te in jobs)
    labels = sorted({k for r in res for k in r["out"]})
    scores = {k: np.full((n_repeats, n_obs), np.nan) for k in labels}
    preds = {k: np.full((n_repeats, n_obs), -1, dtype=int) for k in labels}
    fold_id = np.full((n_repeats, n_obs), -1, dtype=int)
    sel, cap = [], []
    for (r, f, _tr, te), fr in zip(jobs, res):
        fold_id[r, te] = f
        for k, (s, p) in fr["out"].items():
            scores[k][r, te] = s
            preds[k][r, te] = p
        sel.append({"repeat": r, "fold": f, **{k: v for k, v in fr["sel"].items()}})
        cap.append({"repeat": r, "fold": f, **fr["cap"]})
    return {"labels": labels, "scores": scores, "preds": preds, "fold_id": fold_id, "sel": sel, "cap": cap,
            "seconds": time.perf_counter() - t0, "kernel_cache_seconds": cfg_cache_seconds,
            "n_repeats": n_repeats, "n_folds": n_folds}


def save_run(run: dict, y: np.ndarray, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"y": y, "fold_id": run["fold_id"]}
    for i, k in enumerate(run["labels"]):
        arrays[f"s{i}"] = run["scores"][k]
        arrays[f"p{i}"] = run["preds"][k]
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    side = {"labels": run["labels"], "seconds": run["seconds"],
            "kernel_cache_seconds": run.get("kernel_cache_seconds", 0.0), "n_repeats": run["n_repeats"],
            "n_folds": run["n_folds"], "sel": run["sel"], "cap": run["cap"], **meta}
    path.with_suffix(".json").write_text(json.dumps(side))


def load_run(path: Path) -> dict:
    side = json.loads(path.with_suffix(".json").read_text())
    arr = np.load(path.with_suffix(".npz"))
    side["y"] = arr["y"]
    side["fold_id"] = arr["fold_id"]
    side["scores"] = {k: arr[f"s{i}"] for i, k in enumerate(side["labels"])}
    side["preds"] = {k: arr[f"p{i}"] for i, k in enumerate(side["labels"])}
    return side


__all__ = ["run_task", "run_fold", "save_run", "load_run", "Split", "clf_eval", "GRIDS", "LAMS", "KIND_LABEL", "cp"]
