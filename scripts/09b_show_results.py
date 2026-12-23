"""Print the main result tables to the console (reads results/tables only)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)

m = pd.read_csv(TAB / "metrics_long.csv")
c = pd.read_csv(TAB / "comparisons.csv")
which = sys.argv[1] if len(sys.argv) > 1 else "all"
order = ["hesp_at_risk", "cortez_por", "cortez_mat", "pcos", "diabetes", "hesp_fail", "hesp_below_median", "diabetes_raw"]

if which in ("all", "auroc"):
    for metric in ("auroc", "mcc"):
        for setting in "AB":
            q = m[(m.metric == metric) & (m.setting == setting)]
            piv = q.pivot(index="pipeline", columns="task", values="mean").reindex(columns=order).round(3)
            print(f"\n=== {metric.upper()}  setting {setting} (mean over 20 repeats, pooled OOF) ===")
            print(piv.to_string())
if which in ("all", "sd"):
    q = m[(m.metric == "auroc")]
    print("\n=== SD of AUROC over repeats (max per task/setting) ===")
    print(q.groupby(["task", "setting"])["sd"].max().round(4).to_string())
if which in ("all", "comp"):
    for metric in ("auroc", "mcc"):
        q = c[c.metric == metric].copy()
        q["cell"] = q.apply(lambda r: f"{r['diff']:+.3f}{'*' if r['p_holm'] < 0.05 else ' '} [{r['p_worse']:.2f}/{r['p_equivalent']:.2f}/{r['p_better']:.2f}]", axis=1)
        for setting in "AB":
            piv = q[q.setting == setting].pivot(index="id", columns="task", values="cell").reindex(columns=order)
            piv.index = [f"{i} {q[q.id == i]['comparison'].iloc[0][:48]}" for i in piv.index]
            print(f"\n=== comparisons on fold-level {metric.upper()}, setting {setting}: diff (* Holm p<0.05) [P(worse)/P(equiv)/P(better)] ===")
            print(piv.to_string())
if which in ("all", "acc"):
    q = m[(m.metric == "accuracy") & m.pipeline.isin(["MAJORITY", "RAW|LR", "RAW|KNN", "RAW|RF", "RAW|CLR-CHO2"])]
    print("\n=== accuracy vs majority ===")
    print(q.pivot_table(index="pipeline", columns=["task", "setting"], values="mean").round(3).to_string())
