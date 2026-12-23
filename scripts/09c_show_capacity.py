"""Print the learned-capacity read-outs (reads results/tables/capacity.json)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
cap = json.loads((ROOT / "results" / "tables" / "capacity.json").read_text())
for key in ("hesp_at_risk|B", "cortez_por|B", "cortez_mat|B", "pcos|A", "pcos|B", "diabetes|A", "diabetes|B", "diabetes_raw|A"):
    c = cap[key]
    n = len(c["indicators"])
    for kind in ("add", "2add"):
        a = c[kind]
        print(f"\n{key} [{kind}] lam={a['lambda']:g} gain={a['gain']:.2f} tau={a['fold_kendall_tau_mean']:.2f} "
              f"degenerate folds={a['share_folds_degenerate']:.2f} boot degenerate={a['share_degenerate_bootstrap']:.2f} 1/n={1 / n:.3f}")
        order = np.argsort(-np.array(a["shapley"]))
        for i in order:
            print(f"   {c['indicators'][i][:26]:26s} signed={a['signed_shapley'][i]:+.3f}  CI=[{a['shapley_lo'][i]:.3f}, {a['shapley_hi'][i]:.3f}] "
                  f"orient-agree={a['orientation_bootstrap_agreement'][i]:.2f}")
        if kind == "2add":
            inter = sorted(a["interactions"], key=lambda p: -abs(p["I"]))[:4]
            print("   largest |I_ij|:", [(p["i"][:14], p["j"][:14], round(p["I"], 3), [round(p["lo"], 3), round(p["hi"], 3)]) for p in inter])
