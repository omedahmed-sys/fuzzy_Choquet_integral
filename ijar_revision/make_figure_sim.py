"""Figure: gain in AUROC over raw logistic regression vs N, panels = heterogeneity h (cols) x interaction (rows)."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else "results_when_fusion_helps_R200.csv"
df = pd.read_csv(csv)
H = sorted(df.h.unique()); D = sorted(df.delta.unique())
# Okabe-Ito, fixed order by entity
COL = {"uniform": "#E69F00", "symmetric": "#56B4E9", "additive": "#009E73", "2additive": "#CC79A7"}
LAB = {"uniform": "count (uniform)", "symmetric": "learned symmetric", "additive": "additive", "2additive": "2-additive"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(len(D), len(H), figsize=(11, 4.6), sharex=True, sharey=True)
axes = np.atleast_2d(axes)
for r, d in enumerate(D):
    for c, h in enumerate(H):
        ax = axes[r, c]
        sub = df[(df.delta == d) & (df.h == h)]
        raw = sub[sub.method == "raw"].set_index("N").auroc
        oracle = sub.oracle.iloc[0]
        ax.axhline(0, color="#777777", lw=0.8)
        ax.plot(raw.index, oracle - raw.values, ls=":", color="#333333", lw=1.2, label="oracle" if (r, c) == (0, 0) else None)
        for m in ["uniform", "symmetric", "additive", "2additive"]:
            s = sub[sub.method == m].set_index("N")
            ax.plot(s.index, s.auroc.values - raw.loc[s.index].values, color=COL[m], lw=1.8, marker="o", ms=3,
                    label=LAB[m] if (r, c) == (0, 0) else None)
        ax.set_xscale("log")
        ax.set_xticks([30, 100, 300, 1000]); ax.set_xticklabels(["30", "100", "300", "1000"])
        ax.grid(True, color="#e6e6e6", lw=0.6)
        if r == 0: ax.set_title(f"h = {h:g}", fontsize=9)
        if c == 0: ax.set_ylabel(("no interaction" if d == 0 else "interaction ($\\delta$=1)") + "\n$\\Delta$AUROC vs raw")
        if r == len(D) - 1: ax.set_xlabel("training sample size N")
axes[0, 0].legend(loc="lower right", frameon=False, fontsize=7)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"../manuscript/Figure_sim_fusion.{ext}", dpi=300 if ext == "png" else None)
print("figure written")
