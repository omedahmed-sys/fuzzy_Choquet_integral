"""Figures for the manuscript (static, print-oriented).  Every plotted value is read from results/.

Design notes: one measure per axis (no dual axes); categorical colours in a fixed order from a
colour-blind-validated palette (blue, orange, aqua), never more than three series per panel; thin
marks, solid hairline grids; every figure has a table twin in the manuscript.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, TAB, FIG = ROOT / "results", ROOT / "results" / "tables", ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK, SEC, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_LIGHT = "#cde2fb"
plt.rcParams.update({
    # Arial with embedded TrueType outlines: the font family and embedding the publisher asks for in artwork
    "font.family": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": SEC, "axes.titlesize": 8,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": SEC, "ytick.labelcolor": SEC, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7, "figure.dpi": 100, "savefig.dpi": 300,
    "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white",
})
TASKS = ["hesp_at_risk", "cortez_por", "cortez_mat", "pcos", "diabetes"]
SHORT = {"hesp_at_risk": "HESP", "cortez_por": "Cortez-Por", "cortez_mat": "Cortez-Mat", "pcos": "PCOS", "diabetes": "Diabetes"}


def grid_x(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")            # 300 dpi, embedded in the manuscript
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")            # vector version for the publisher
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


# ------------------------------------------------------------------------------------------- Figure 1
def fig_hierarchy():
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.0)
    ax.axis("off")
    w, h = 4.3, 1.5
    # key: (x, y, title, description, note in the accent colour)
    boxes = {
        "uni": (5.0, 0.85, "Uniform (count / mean)", "0 parameters\nequal importance · no interaction",
                "= published “four-valued” rule (0, ¼, ½, ¾, 1)"),
        "sym": (2.3, 3.35, "Symmetric (learned OWA)", "n − 1 parameters\nequal importance · one common interaction",
                "contains the published “three-valued” rule (0, ¼, ¾, 1)"),
        "add": (7.7, 3.35, "Additive (weighted mean)", "n − 1 parameters\nfree importance · no interaction", ""),
        "two": (7.7, 5.45, "2-additive", "n(n+1)/2 − 1 parameters\nfree importance · pairwise interactions", ""),
        "gen": (4.0, 7.15, "General capacity", "2ⁿ − 2 parameters\nany monotone fusion rule", ""),
    }
    for key, (x, y, title, sub, note) in boxes.items():
        shaded = key in ("uni", "sym")
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=BLUE_LIGHT if shaded else "white", edgecolor=BLUE if shaded else AXIS,
                                    linewidth=0.9))
        dy = 0.20 if note else 0.0
        ax.text(x, y + 0.36 + dy, title, ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.text(x, y - 0.12 + dy, sub, ha="center", va="center", fontsize=7, color=SEC, linespacing=1.25)
        if note:
            ax.text(x, y - 0.56, note, ha="center", va="center", fontsize=6.4, color="#104281")
    edges = [((3.9, 1.62), (2.8, 2.58)), ((6.1, 1.62), (7.2, 2.58)), ((7.7, 4.12), (7.7, 4.68)),
             ((2.7, 4.12), (3.4, 6.38)), ((6.7, 6.22), (6.17, 6.62))]
    for start, end in edges:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, color=MUTED, linewidth=0.8))
    ax.text(5.0, 2.22, "symmetric ∩ additive\n= {uniform}", ha="center", va="center", fontsize=7, color=MUTED, linespacing=1.25)
    ax.text(9.9, 7.75, "arrow: “is contained in”", ha="right", va="center", fontsize=7, color=MUTED)
    save(fig, "fig1_hierarchy")


# ------------------------------------------------------------------------------------------- Figure 2
def fig_replication():
    rep = json.loads((RES / "replication_audit.json").read_text())
    dist = rep["single_holdout_distribution"]
    targets = rep["targets"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    ylab = [f"{t['target'].count('/') + 1} best grades pass\n({t['n_pass']} of 145)" for t in targets]
    for ax, clf, title in zip(axes, ("SVM", "KNN"), ("Linear SVM", "k-nearest neighbours")):
        for i, t in enumerate(targets):
            for off, rname, col in ((0.17, "RAW (6 features)", BLUE), (-0.17, "FUSED-3V", ORANGE)):
                v = dist[f"{t['target']} | {rname} | {clf}"]
                y = i + off
                ax.plot([v["min"], v["max"]], [y, y], color=col, linewidth=0.8, solid_capstyle="round")
                ax.plot([v["q05"], v["q95"]], [y, y], color=col, linewidth=3.2, solid_capstyle="round")
                ax.plot(v["mean"], y, "o", ms=4.2, mfc="white", mec=col, mew=1.1, zorder=3)
            ax.plot([t["ceiling FUSED-3V"]] * 2, [i - 0.36, i + 0.02], color=INK, linewidth=1.0)
        ax.axvline(0.65, color=MUTED, linewidth=0.8)
        ax.axvline(0.99, color=MUTED, linewidth=0.8)
        ax.set_xlim(0.2, 1.02)
        ax.set_ylim(-0.6, len(targets) + 0.25)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Hold-out accuracy (70:30 split)")
        grid_x(ax)
        ax.set_yticks(range(len(targets)))
        ax.set_yticklabels(ylab, fontsize=6.8)
        ax.text(0.642, len(targets) - 0.12, "reported, raw: 0.65", ha="right", va="center", fontsize=6.8, color=SEC)
        ax.text(0.982, len(targets) - 0.12, "reported, fused: 0.99", ha="right", va="center", fontsize=6.8, color=SEC)
    axes[0].set_ylabel("Reading of the pass/fail target")
    h = [plt.Line2D([], [], color=BLUE, linewidth=3.2, label="Raw features"),
         plt.Line2D([], [], color=ORANGE, linewidth=3.2, label="Three-valued fusion"),
         plt.Line2D([], [], color=INK, linewidth=1.0, label="Plug-in ceiling, fused features")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.06))
    fig.text(0.55, -0.10, "Thick bar: central 90% of 2,000 random splits · thin line: minimum to maximum · circle: mean",
             ha="center", fontsize=6.8, color=MUTED)
    fig.tight_layout()
    save(fig, "fig2_replication")


# ------------------------------------------------------------------------------------------- Figure 3
def fig_ladder():
    m = pd.read_csv(TAB / "metrics_long.csv")
    m = m[m.metric == "auroc"]
    ladder = [("RAW|LR", "Raw indicators (LR)"), ("MEAN|LR", "Count, a-priori coding"), ("MEANO|LR", "Count, oriented"),
              ("RAW|CLR-SYM", "Learned symmetric"), ("RAW|CLR-ADD", "Learned additive"), ("RAW|CLR-CHO2", "Learned 2-additive"),
              ("RAW|CLR-FULL", "Learned general"), ("RAW|GBM", "Raw indicators (GBM)")]
    fig, axes = plt.subplots(2, 5, figsize=(7.4, 4.0), sharey=True)
    for r, setting in enumerate("AB"):
        for c, task in enumerate(TASKS):
            ax = axes[r, c]
            q = m[(m.task == task) & (m.setting == setting)].set_index("pipeline")
            ref = q.loc["RAW|LR", "mean"]
            ax.axvline(ref, color=AXIS, linewidth=0.8)
            for i, (key, _) in enumerate(ladder):
                if key not in q.index:
                    continue
                mu, sd = q.loc[key, "mean"], q.loc[key, "sd"]
                learned = "CLR" in key
                ax.plot([mu - sd, mu + sd], [i, i], color=BLUE if learned else SEC, linewidth=1.0)
                ax.plot(mu, i, "o", ms=4.2, color=BLUE if learned else "white", mec=BLUE if learned else SEC, mew=1.0, zorder=3)
            lo = min(q.loc[k, "mean"] - q.loc[k, "sd"] for k, _ in ladder if k in q.index)
            hi = max(q.loc[k, "mean"] + q.loc[k, "sd"] for k, _ in ladder if k in q.index)
            pad = max(0.012, 0.12 * (hi - lo))
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(len(ladder) - 0.5, -0.5)
            grid_x(ax)
            ax.tick_params(axis="x", labelsize=6.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            if r == 0:
                ax.set_title(SHORT[task], loc="left")
            if r == 1:
                ax.set_xlabel("AUROC")
        axes[r, 0].set_yticks(range(len(ladder)))
        axes[r, 0].set_yticklabels([lab for _, lab in ladder], fontsize=7)
        axes[r, 0].set_ylabel(f"Setting {setting}: " + ("indicators only" if setting == "A" else "with covariates"), fontsize=7.5)
    h = [plt.Line2D([], [], marker="o", color=BLUE, mfc=BLUE, linewidth=1.0, ms=4.2, label="Learned capacity (direct model)"),
         plt.Line2D([], [], marker="o", color=SEC, mfc="white", linewidth=1.0, ms=4.2, label="Fixed representation"),
         plt.Line2D([], [], color=AXIS, linewidth=0.8, label="Raw indicators, logistic regression (reference)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.045))
    fig.tight_layout()
    save(fig, "fig3_ladder")


# ------------------------------------------------------------------------------------------- Figure 4
def fig_capacity():
    cap = json.loads((TAB / "capacity.json").read_text())
    fig, axes = plt.subplots(1, 5, figsize=(7.6, 3.5), gridspec_kw={"wspace": 1.25})
    label = {"higher": "wants higher ed.", "schoolsup": "school support", "famsup": "family support",
             "paid": "paid classes", "activities": "activities", "nursery": "nursery", "internet": "internet",
             "romantic": "relationship", "sports_arts": "arts / sports", "attends_always": "attends always",
             "additional_work": "additional work", "Reg.Exercise(Y/N)": "Regular exercise", "hair growth(Y/N)": "Hair growth",
             "Fast food (Y/N)": "Fast food", "Pregnant(Y/N)": "Pregnant"}
    for ax, task in zip(axes, TASKS):
        c = cap[f"{task}|B"]
        names = [label.get(s, s.replace("(Y/N)", "").replace("_", " ").strip()) for s in c["indicators"]]
        a = c["2add"]
        n = len(names)
        sgn = np.sign(a["signed_shapley"])
        sgn[sgn == 0] = 1
        val = np.array(a["signed_shapley"])
        lo, hi = np.array(a["shapley_lo"]) * sgn, np.array(a["shapley_hi"]) * sgn
        order = np.argsort(-np.abs(val))
        stable = np.array(a["orientation_bootstrap_agreement"]) >= 0.95
        for rank, i in enumerate(order):
            ax.plot([lo[i], hi[i]], [rank, rank], color=BLUE, linewidth=1.0)
            ax.plot(val[i], rank, "o", ms=4.2, color=BLUE if stable[i] else "white", mec=BLUE, mew=1.0, zorder=3)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        for x in (-1 / n, 1 / n):
            ax.axvline(x, color=ORANGE, linewidth=0.8)
        ax.set_yticks(range(n))
        ax.set_yticklabels([names[i] for i in order], fontsize=6.3)
        ax.set_ylim(n - 0.5, -0.5)
        lim = max(0.05, float(np.max(np.abs(np.concatenate([lo, hi, [1 / n]])))) * 1.12)
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
        ax.tick_params(axis="x", labelsize=6.3)
        grid_x(ax)
        ax.set_title(SHORT[task], loc="left")
        ax.set_xlabel("Signed Shapley value", fontsize=6.8)
    h = [plt.Line2D([], [], marker="o", color=BLUE, mfc=BLUE, linewidth=1.0, ms=4.2, label="Estimate and 95% bootstrap interval"),
         plt.Line2D([], [], marker="o", color=BLUE, mfc="white", linewidth=0, ms=4.2, label="Direction unstable (< 95% of resamples)"),
         plt.Line2D([], [], color=ORANGE, linewidth=0.8, label="± 1/n: what count-based fusion assumes")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    save(fig, "fig4_capacity")


# ------------------------------------------------------------------------------------------- Figure 5
def fig_quantum():
    m = pd.read_csv(TAB / "metrics_long.csv")
    m = m[(m.metric == "auroc") & (m.setting == "A")].set_index(["task", "pipeline"])
    k = pd.read_csv(TAB / "kernel_diagnostics.csv")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
    rows = []
    for task in TASKS:
        for rep, lab in (("RAW", "raw"), ("CHO2", "fused")):
            rows.append((f"{SHORT[task]} · {lab}", m.loc[(task, f"{rep}|SVM")], m.loc[(task, f"{rep}|QSVM")]))
    for i, (lab, s, q) in enumerate(rows):
        ax.plot([s["mean"], q["mean"]], [i, i], color=AXIS, linewidth=0.9, zorder=1)
        ax.plot([s["mean"] - s["sd"], s["mean"] + s["sd"]], [i - 0.13, i - 0.13], color=BLUE, linewidth=0.9)
        ax.plot([q["mean"] - q["sd"], q["mean"] + q["sd"]], [i + 0.13, i + 0.13], color=ORANGE, linewidth=0.9)
        ax.plot(s["mean"], i - 0.13, "o", ms=4.2, color=BLUE, zorder=3)
        ax.plot(q["mean"], i + 0.13, "s", ms=3.9, color=ORANGE, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("AUROC (Setting A)")
    ax.set_title("Quantum versus radial-basis kernel", loc="left")
    grid_x(ax)
    ax.legend(handles=[plt.Line2D([], [], marker="o", color=BLUE, linewidth=0.9, ms=4.2, label="RBF-kernel SVM"),
                       plt.Line2D([], [], marker="s", color=ORANGE, linewidth=0.9, ms=3.9, label="Quantum-kernel SVM")],
              loc="lower left", bbox_to_anchor=(0.0, 1.10), ncol=2, borderaxespad=0)
    cols = {"hesp_at_risk": BLUE, "pcos": ORANGE, "diabetes": AQUA}
    rbf = k[k.task.isin(TASKS) & k.kernel.str.startswith("RBF")].offdiag_mean
    ax2.axhspan(rbf.min(), rbf.max(), color=GRID, linewidth=0)
    ax2.text(1.5, (rbf.min() + rbf.max()) / 2, "radial-basis kernel, all five tasks", ha="center", va="center",
             fontsize=6.8, color=SEC)
    ends = []
    for task in ("hesp_at_risk", "pcos", "diabetes"):
        q = k[(k.task == task) & k.kernel.str.startswith("ZZ")].sort_values("bandwidth")
        ax2.plot(range(len(q)), q.offdiag_mean, "-o", color=cols[task], linewidth=1.3, ms=3.8)
        ends.append([float(q.offdiag_mean.iloc[-1]), f"{SHORT[task]} ({int(q.qubits.iloc[0])} qubits)"])
    ends.sort(key=lambda e: -e[0])
    for i in range(1, len(ends)):                              # keep direct labels at least 0.07 apart
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.07)
    shift = max(0.0, 0.02 - ends[-1][0])
    for y, text in ends:
        ax2.text(3.12, y + shift, text, va="center", fontsize=6.8, color=SEC)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["0.25", "0.5", "1", "π/2"])
    ax2.set_xlim(-0.2, 4.6)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("Bandwidth c")
    ax2.set_ylabel("Mean off-diagonal kernel value")
    ax2.set_title("Kernel concentration", loc="left")
    ax2.grid(axis="y", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    save(fig, "fig5_quantum")


if __name__ == "__main__":
    fig_hierarchy()
    fig_replication()
    fig_ladder()
    fig_capacity()
    fig_quantum()
