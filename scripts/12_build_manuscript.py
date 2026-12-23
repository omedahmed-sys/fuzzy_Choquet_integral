"""Assemble the manuscript: fill every number and table from results/, then convert Markdown -> .docx.

No numerical value in the paper is typed by hand: sections under paper/sections/ contain placeholders
{{key}} and {{TABLE:name}} that are resolved here from the JSON/CSV files written by the experiments.
An unresolved placeholder aborts the build.

Outputs: paper/manuscript.md, paper/manuscript.docx, paper/values.json
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PAPER, TAB = ROOT / "results", ROOT / "paper", ROOT / "results" / "tables"
sys.path.insert(0, str(ROOT / "src"))

TASKS = ["hesp_at_risk", "cortez_por", "cortez_mat", "pcos", "diabetes"]
SHORT = {"hesp_at_risk": "HESP", "cortez_por": "Cortez-Por", "cortez_mat": "Cortez-Mat", "pcos": "PCOS",
         "diabetes": "Diabetes", "hesp_fail": "HESP (Fail only)", "hesp_below_median": "HESP (grade ≤ DC)",
         "diabetes_raw": "Diabetes (with duplicates)"}
LADDER = [("RAW|LR", "Raw indicators, LR"), ("MEAN|LR", "Count (a-priori coding), LR"),
          ("MEANO|LR", "Count (oriented), LR"), ("RAW|CLR-SYM", "Learned symmetric capacity"),
          ("RAW|CLR-ADD", "Learned additive capacity"), ("RAW|CLR-CHO2", "Learned 2-additive capacity"),
          ("RAW|CLR-FULL", "Learned general capacity"), ("RAW|SVM", "Raw indicators, RBF-SVM"),
          ("RAW|KNN", "Raw indicators, KNN"), ("RAW|GBM", "Raw indicators, GBM"), ("RAW|RF", "Raw indicators, RF")]


def f2(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def f3(x):
    return f2(x, 3)


def signed(x, nd=3):
    if abs(x) < 0.5 * 10 ** (-nd):                 # a difference that rounds to zero carries no sign
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", "−")


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(header, rows, align=None):
    """Pipe table; the number of dashes per column sets the relative column width in the .docx."""
    align = align or ["l"] + ["r"] * (len(header) - 1)
    width = []
    for j, h in enumerate(header):
        longest = max([len(str(r[j])) for r in rows] + [max(len(w) for w in str(h).split())])
        width.append(int(min(36, max(8, longest + 3))))
    sep = [(":" + "-" * w) if a == "l" else ("-" * w + ":") for a, w in zip(align, width)]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def load():
    d = {}
    d["theory"] = json.loads((RES / "theory_verification.json").read_text())
    d["impl"] = json.loads((RES / "implementation_checks.json").read_text())
    d["prov"] = json.loads((RES / "provenance_audit.json").read_text(encoding="utf-8"))
    d["rep"] = json.loads((RES / "replication_audit.json").read_text())
    d["val"] = json.loads((RES / "validation_datasets_audit.json").read_text())
    d["tasks"] = {t["task"]: t for t in json.loads((RES / "task_summary.json").read_text())}
    d["metrics"] = pd.read_csv(TAB / "metrics_long.csv")
    d["comps"] = pd.read_csv(TAB / "comparisons.csv")
    d["cap"] = json.loads((TAB / "capacity.json").read_text())
    d["kern"] = pd.read_csv(TAB / "kernel_diagnostics.csv")
    d["sel"] = pd.read_csv(TAB / "selection.csv")
    gp = RES / "gpu_benchmark.json"
    d["gpu"] = json.loads(gp.read_text()) if gp.exists() else None
    d["ou"] = json.loads((RES / "oulad_results.json").read_text())
    d["oufit"] = json.loads((RES / "oulad_fit_check.json").read_text())
    return d


OU_NICE = {"forumng": "the forum", "homepage": "the home page", "oucontent": "module content", "resource": "resources",
           "subpage": "sub-pages"}
OU_PIPES = [("RAW|LR", "Yes/no indicators, LR"), ("MEAN|LR", "Count of indicators, LR"),
            ("RAW|CLR-SYM", "Learned symmetric capacity"), ("RAW|CLR-ADD", "Learned additive capacity"),
            ("RAW|CLR-CHO2", "Learned 2-additive capacity"), ("RAW|CLR-FULL", "Learned general capacity"),
            ("RAW|GBM", "Yes/no indicators, GBM"), ("COUNTS|LR", "Click counts, LR"), ("COUNTS|GBM", "Click counts, GBM")]
OU_COMPS = [("C1", "Count − yes/no indicators"), ("C4", "Additive − count"), ("C5", "2-additive − additive"),
            ("C5g", "General − additive"), ("C6", "2-additive − LR on indicators"), ("C8", "GBM − LR on indicators"),
            ("C13", "Click counts − yes/no (LR)"), ("C14", "Click counts − yes/no (GBM)")]
OU_BINARY = ("C1", "C2", "C3", "C4", "C5", "C5g", "C6", "C8")


def table_oulad(d, number):
    ou = d["ou"]["settings"]
    rows = [[lab] + [f"{ou[s]['auroc'][p][0]:.4f} ± {ou[s]['auroc'][p][1]:.4f}" for s in "AB"] for p, lab in OU_PIPES]
    top = md_table(["Pipeline", "Setting A (indicators only)", "Setting B (with covariates)"], rows)
    rows2 = []
    for cid, lab in OU_COMPS:
        cells = []
        for s in "AB":
            c = next(x for x in ou[s]["comparisons"] if x["id"] == cid)
            star = "\\*" if c["p_holm"] < 0.05 else ""
            cells += [f"{signed(c['diff'], 4)}{star}", f"{c['p_equivalent']:.2f}"]
        rows2.append([lab] + cells)
    bottom = md_table(["Difference in AUROC", "Setting A", "P(equivalent)", "Setting B", "P(equivalent)"], rows2)
    return (f"**Table {number}.** Open University data ({d['ou']['n']:,} registrations; 5 × 5-fold nested cross-validation "
            "grouped by student). Upper part: AUROC, mean ± standard deviation of the repetition means. Lower part: paired "
            "differences; an asterisk marks Holm-adjusted $p<0.05$, and P(equivalent) is the posterior probability that the "
            "difference lies within ±0.01.\n\n" + top + "\n\n" + bottom)


def oulad_values(d) -> dict:
    ou, fit, v = d["ou"], d["oufit"], {}
    v["ou.n"], v["ou.n_students"] = f"{ou['n']:,}", f"{ou['n_students']:,}"
    v["ou.prev"] = f"{100 * ou['prevalence']:.1f}%"
    v["ou.n_repeat"] = f"{fit['students_with_more_than_one_registration']:,}"
    v["ou.n_types_total"] = WORDS[fit["activity_types_total"]] if fit["activity_types_total"] <= 10 else str(fit["activity_types_total"])
    v["ou.obs_per_param"] = f"{fit['observations_per_parameter_2-additive']:,.0f}"
    binary, counts = [], []
    for s in "AB":
        st = ou["settings"][s]
        for c in st["comparisons"]:
            nd = 4 if c["id"] in OU_BINARY else 3
            v[f"ou.{s}.{c['id']}"] = signed(c["diff"], nd)
            v[f"ou.{s}.{c['id']}.ci"] = f"{signed(c['ci95'][0], 4)} to {signed(c['ci95'][1], 4)}"
            (binary if c["id"] in OU_BINARY else counts).append(c)
        a2 = st["capacity"]["2add"]
        assert all(a2["protective"]) and min(a2["orientation_agreement"]) == 1.0, "text says every indicator is protective and stable"
        v[f"ou.{s}.tau2"], v[f"ou.{s}.tauadd"] = f2(a2["fold_kendall_tau"]), f2(st["capacity"]["add"]["fold_kendall_tau"])
        v[f"ou.{s}.n_inter"] = WORDS[st["n_interactions_excluding_zero"]]
    v["ou.max_abs_binary"] = f"{max(abs(c['diff']) for c in binary if c['id'] != 'C8'):.4f}"
    v["ou.max_abs_gbm"] = f"{max(abs(c['diff']) for c in binary if c['id'] == 'C8'):.4f}"
    assert max(abs(c["diff"]) for c in binary) < 0.01
    v["ou.pe_min"] = f2(min(c["p_equivalent"] for c in binary))
    assert all(c["diff"] > 0 and c["p_holm"] < 0.05 for c in counts)
    v["ou.counts.min"], v["ou.counts.max"] = f2(min(c["diff"] for c in counts), 3), f2(max(c["diff"] for c in counts), 3)
    sig = sorted([p for p in ou["settings"]["B"]["capacity"]["2add"]["interactions"] if p["excludes_zero"]], key=lambda p: p["I"])
    assert sig and all(p["I"] < 0 for p in sig), "text says the supported interactions are all negative"
    assert ou["settings"]["A"]["n_interactions_excluding_zero"] == 0
    parts = [f"{OU_NICE[p['i']]} with {OU_NICE[p['j']]} ({signed(p['I'], 2)}; interval {signed(p['lo'], 2)} to {signed(p['hi'], 2)})" for p in sig]
    v["ou.B.inter_list"] = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    a = ou["settings"]["A"]["capacity"]["2add"]
    i = int(np.argmax(a["shapley"]))
    v["ou.A.shap_min"], v["ou.A.shap_max"] = f2(min(a["shapley"])), f2(max(a["shapley"]))
    v["ou.A.n_nonuni"] = WORDS[a["n_shapley_excluding_uniform"]]
    v["ou.A.top"] = f"use of {OU_NICE[ou['indicators'][i]]} ({a['shapley'][i]:.2f}; interval {a['shapley_lo'][i]:.2f}–{a['shapley_hi'][i]:.2f})"
    crit = {s: list(ou["settings"][s]["criteria"].values()) for s in "AB"}          # order W1..W5
    assert crit["A"] == [False, False, True, True, True] and crit["B"] == [False, False, True, False, True], crit
    v["ou.criteria_sentence"] = (
        "Of the five criteria fixed in advance, the test meets three in Setting A and two in Setting B. Importance is unequal "
        "(W3) and the 2-additive model is not worse than logistic regression (W5) in both settings; the read-out is stable "
        f"across folds in Setting A (W4: Kendall correlation {v['ou.A.tau2']}) but not in Setting B ({v['ou.B.tau2']}, against "
        f"{v['ou.B.tauadd']} for the additive class). The two criteria that concern prediction fail in both settings: learning "
        f"weights improves on counting by only {v['ou.A.C4']} and {v['ou.B.C4']}, far below the threshold of 0.01 (W1), and "
        f"interactions add {v['ou.A.C5']} and {v['ou.B.C5']} (W2).")
    return v


def metric(d, task, setting, pipeline, m="auroc"):
    q = d["metrics"]
    q = q[(q.task == task) & (q.setting == setting) & (q.pipeline == pipeline) & (q.metric == m)]
    return (float(q["mean"].iloc[0]), float(q["sd"].iloc[0])) if len(q) else (float("nan"), float("nan"))


def comp(d, task, setting, cid, m="auroc"):
    q = d["comps"]
    q = q[(q.task == task) & (q.setting == setting) & (q.id == cid) & (q.metric == m)]
    return q.iloc[0] if len(q) else None


# ------------------------------------------------------------------------------------------- tables
def table_datasets(d):
    rows = []
    for t in TASKS:
        s = d["tasks"][t]
        rows.append([SHORT[t], s["n"], s["n_indicators"], s["n_covariates"], f"{s['n_positive']} ({100 * s['prevalence']:.1f}%)",
                     s["positive_label"], f"{s['n_distinct_indicator_profiles']} of {s['n_possible_indicator_profiles']:,}"])
    return ("**Table 3.** Tasks. *Profiles*: distinct indicator configurations observed, out of $2^n$ possible.\n\n"
            + md_table(["Task", "$N$", "Indicators $n$", "Covariates", "Positive class", "Outcome ($y=1$)", "Profiles"], rows,
                       ["l", "r", "r", "r", "r", "l", "r"]))


def table_provenance(d):
    names = {"Do you have a partner": "Do you have a partner (yes/no)", "Total salary if available": "Total salary (five bands)",
             "Transportation to the university": "Transportation to the university (bus / private car / bicycle / other)",
             "Accommodation type in Cyprus": "Accommodation type (rental / dormitory / with family / other)"}
    rows = []
    for c in d["prov"]["columns"]:
        if "claimed_uci_column" not in c:
            continue
        best = c["best_uci_column"].strip()
        best = "Mother's education" if best.startswith("Mother") else "Father's education" if best.startswith("Father") else best
        rows.append([f"`{c['kaggle_column']}`", names.get(best, best), f2(c["purity_best"], 3), c["claimed_uci_column"],
                     f2(c["purity_claimed"], 3), f2(c["purity_claimed_permutation_p95"], 3)])
    return ("**Table 1.** Provenance of the columns of the file used in [@fatima2026]. *Purity* is the share of the 145 rows "
            "explained by the best deterministic recoding of a UCI variable into the column; 1.000 means the column is an "
            "exact recoding of that variable. The last column is the 95th percentile of the purity obtained when rows are "
            "randomly permuted (chance level).\n\n"
            + md_table(["Column in the derivative", "UCI variable it actually recodes", "Purity",
                        "UCI variable its name suggests", "Purity", "Chance (95%)"], rows, ["l", "l", "r", "l", "r", "r"]))


def table_replication(d):
    rep = d["rep"]
    dist = rep["single_holdout_distribution"]
    rows = []
    for t in rep["targets"]:
        name = t["target"]
        j = name.count("/") + 1
        def cell(r, c):
            v = dist[f"{name} | {r} | {c}"]
            return f"{v['mean']:.3f} ({v['min']:.2f}–{v['max']:.2f})"
        rows.append([f"{j} best grades", t["n_pass"], f3(t["majority_accuracy"]), cell("RAW (6 features)", "SVM"),
                     cell("FUSED-3V", "SVM"), cell("RAW (6 features)", "KNN"), cell("FUSED-3V", "KNN"),
                     f3(t["ceiling FUSED-3V"]), f3(t["ceiling FUSED-4V"])])
    n = rep["single_holdout_distribution"][f"{rep['targets'][0]['target']} | FUSED-3V | SVM"]["n_splits"]
    return (f"**Table 2.** Accuracy of the published pipeline on the file used in [@fatima2026], for every reading of the "
            f"pass/fail target (\"pass\" = one of the $j$ best grades as labelled in that file; $j=7$ is fail versus rest). "
            f"Cells give the mean and, in parentheses, the minimum and maximum over {n:,} random 70:30 hold-out splits. "
            "*Ceiling*: the largest accuracy any deterministic function of the fused features can reach on all 145 rows. "
            "Reported in [@fatima2026]: raw 0.65 (both classifiers); three-valued fusion 0.99 (both); four-valued 0.97 and 0.98.\n\n"
            + md_table(["Pass =", "Pass $n$", "Majority", "SVM raw", "SVM fused (3V)", "KNN raw", "KNN fused (3V)",
                        "Ceiling 3V", "Ceiling 4V"], rows, ["l"] + ["r"] * 8))


def table_main(d, setting, number):
    rows = []
    for key, label in LADDER:
        vals = [metric(d, t, setting, key) for t in TASKS]
        if all(np.isnan(v[0]) for v in vals):
            continue
        rows.append([label] + [("–" if np.isnan(m) else f"{m:.3f} ± {s:.3f}") for m, s in vals])
    what = "indicators only" if setting == "A" else "indicators and covariates"
    return (f"**Table {number}.** AUROC in Setting {setting} ({what}): mean ± standard deviation over 20 repetitions of "
            "5-fold nested cross-validation. Learned general capacities are fitted only for $n\\le5$.\n\n"
            + md_table(["Pipeline"] + [SHORT[t] for t in TASKS], rows))


def table_comparisons(d, number):
    ids = [("C1", "Count (a-priori) − raw"), ("C2", "Count (oriented) − raw"), ("C3", "Learned symmetric − count (oriented)"),
           ("C4", "Learned additive − count (oriented)"), ("C5", "2-additive − additive"), ("C6", "2-additive − raw"),
           ("C8", "GBM − LR, raw")]
    rows = []
    for setting in ("A", "B"):
        for cid, label in ids:
            cells = []
            for t in TASKS:
                c = comp(d, t, setting, cid)
                if c is None:
                    cells.append("–")
                    continue
                star = "\\*" if c["p_holm"] < 0.05 else ""
                cells.append(f"{signed(c['diff'])}{star} [{c['p_equivalent']:.2f}]")
            rows.append([setting, label] + cells)
    return (f"**Table {number}.** Pre-specified paired comparisons: mean difference in fold-level AUROC (first minus second "
            "pipeline). An asterisk marks Holm-adjusted $p<0.05$ in the corrected resampled $t$-test; the number in "
            "brackets is the posterior probability that the difference lies within ±0.01 (practical equivalence).\n\n"
            + md_table(["Setting", "Comparison"] + [SHORT[t] for t in TASKS], rows, ["l", "l"] + ["r"] * len(TASKS)))


def table_quantum(d, number):
    rows = []

    def star(c):
        return "\\*" if c["p_holm"] < 0.05 else ""

    for t, setting in [(t, "A") for t in TASKS] + [("diabetes", "B")]:
        raw_q, raw_s = metric(d, t, setting, "RAW|QSVM"), metric(d, t, setting, "RAW|SVM")
        fq, fs = metric(d, t, setting, "CHO2|QSVM"), metric(d, t, setting, "CHO2|SVM")
        shots = metric(d, t, setting, "RAW|QSVM-1024")
        c9, c11 = comp(d, t, setting, "C9"), comp(d, t, setting, "C11")
        m11 = comp(d, t, setting, "C11", "mcc")
        n = d["tasks"][t]["n_indicators"] + (d["tasks"][t]["n_covariates"] if setting == "B" else 0)
        rows.append([SHORT[t] + (" (B)" if setting == "B" else ""), n, f"{raw_s[0]:.3f}", f"{raw_q[0]:.3f}", f"{shots[0]:.3f}",
                     f"{signed(c9['diff'])}{star(c9)} [{c9['p_better']:.2f}]",
                     f"{fs[0]:.3f}", f"{fq[0]:.3f}", f"{signed(c11['diff'])}{star(c11)}", f"{signed(m11['diff'])}{star(m11)}"])
    return (f"**Table {number}.** Quantum fidelity kernel versus radial-basis kernel. *Raw*: one qubit per feature (Setting A: "
            "the indicators; last row: Setting B of Diabetes, fourteen indicators with age and sex, 16 qubits, simulated on a GPU). "
            "*Fused*: the learned 2-additive score in place of the indicators (one qubit in Setting A, three in the last row). "
            "Q − RBF is the mean fold-level difference in AUROC, with the posterior probability that the quantum kernel is better "
            "by more than 0.01 in brackets. An asterisk marks Holm-adjusted $p<0.05$.\n\n"
            + md_table(["Task", "Qubits (raw)", "RBF-SVM raw", "QSVM raw", "QSVM raw, 1,024 shots", "Q − RBF, raw (AUROC)",
                        "RBF-SVM fused", "QSVM fused", "Q − RBF, fused (AUROC)", "Q − RBF, fused (MCC)"], rows))


def table_capacity(d, number):
    rows = []
    for t in TASKS:
        for setting in ("A", "B"):
            c = d["cap"][f"{t}|{setting}"]
            a, c2 = c["add"], c["2add"]
            n = len(c["indicators"])
            top = int(np.argmax(c2["shapley"]))
            rows.append([SHORT[t], setting, n, f"{c2['shapley_range_max_minus_min']:.2f}",
                         f"{c2['n_shapley_ci_excluding_uniform']} of {n}",
                         f"{c2['n_interactions_excluding_zero']} of {n * (n - 1) // 2}",
                         f"{a['fold_kendall_tau_mean']:.2f}", f"{c2['fold_kendall_tau_mean']:.2f}",
                         f"{nice(c['indicators'][top])} ({signed(c2['signed_shapley'][top], 2)})"])
    return (f"**Table {number}.** Learned capacities (2-additive model, all observations). *Range*: largest minus smallest "
            "Shapley value (0 under a symmetric capacity). *Non-uniform*: indicators whose 95% bootstrap interval excludes "
            "$1/n$. *Interactions*: pairs whose interval for $I_{ij}$ excludes zero. *Stability*: mean pairwise Kendall "
            "correlation of the signed Shapley vectors across the 100 outer-fold models, for the additive and 2-additive "
            "classes. The last column names the most important indicator and its signed Shapley value "
            "(negative = protective).\n\n"
            + md_table(["Task", "Setting", "$n$", "Range", "Non-uniform", "Interactions", "Stability (additive)",
                        "Stability (2-additive)", "Most important indicator"], rows, ["l", "l", "r", "r", "r", "r", "r", "r", "l"]))


def table_kernel(d, number):
    k = d["kern"]
    rows = []
    for t in TASKS:
        q = k[(k.task == t) & k.kernel.str.startswith("ZZ")].sort_values("bandwidth")
        r = k[(k.task == t) & k.kernel.str.startswith("RBF")].iloc[0]
        rows.append([SHORT[t], int(q.qubits.iloc[0])] + [f"{m:.3f} / {a:.3f}" for m, a in zip(q.offdiag_mean, q.alignment)]
                    + [f"{r.offdiag_mean:.3f} / {r.alignment:.3f}"])
    return (f"**Table {number}.** Fidelity kernel on the raw indicators: mean off-diagonal kernel value / centred "
            "kernel–target alignment, for each bandwidth $c$, and the same for a radial-basis kernel ($\\gamma=1/n$). "
            "A mean off-diagonal value near zero indicates concentration.\n\n"
            + md_table(["Task", "Qubits", "$c=0.25$", "$c=0.5$", "$c=1$", "$c=\\pi/2$", "RBF"], rows))


def table_sensitivity(d, number):
    rows = []
    for t in ("hesp_fail", "hesp_below_median", "diabetes_raw"):
        for setting in ("A", "B"):
            s = d["tasks"][t]
            vals = [metric(d, t, setting, p)[0] for p in ("RAW|LR", "MEAN|LR", "MEANO|LR", "RAW|CLR-ADD", "RAW|CLR-CHO2", "RAW|RF")]
            rows.append([SHORT[t], setting, f"{s['n']}", f"{s['n_positive']}"] + [f3(v) for v in vals])
    return (f"**Table {number}.** Sensitivity analyses (AUROC): alternative outcome definitions for HESP and the diabetes "
            "file as distributed, in which more than half of the rows are exact duplicates.\n\n"
            + md_table(["Task", "Setting", "$N$", "Positives", "Raw, LR", "Count (a-priori)", "Count (oriented)",
                        "Additive", "2-additive", "Raw, RF"], rows, ["l", "l"] + ["r"] * 8))


def table_gpu(d, number):
    g = d["gpu"]
    if not g or not g.get("rows"):
        return ""
    rows = [[r["qubits"], r["points"], f"{r['cpu_seconds']:.3f}", f"{r['gpu_seconds']:.3f}", f"{r['speedup']:.1f}×",
             f"{r['max_abs_difference']:.1e}"] for r in g["rows"]]
    return (f"**Table {number}.** State-vector kernel simulation: one CPU core versus GPU ({g['device']}), "
            "250 inputs, double precision.\n\n"
            + md_table(["Qubits", "Inputs", "CPU (s)", "GPU (s)", "Speed-up", "Max. abs. difference"], rows, ["r"] * 6))


# ------------------------------------------------------------------------------------------- scalar values
def values(d):
    v = {}
    th = d["theory"]
    v["theory.n_checks"] = str(len(th))
    assert all(c["passed"] for c in th)
    cons = d["impl"]["consistency_mean_max_abs_capacity_error"]["2add"]
    v["impl.cons_2add_2000"], v["impl.cons_2add_20000"], v["impl.cons_2add_200000"] = (
        f2(cons["n=2000"], 3), f2(cons["n=20000"], 3), f2(cons["n=200000"], 3))
    v["impl.qiskit_version"] = d["impl"]["qiskit_version"]
    err = max(d["impl"]["kernel_max_abs_error_vs_qiskit"].values())
    v["impl.kernel_err"] = f"$10^{{{int(np.ceil(np.log10(err)))}}}$"

    rep = d["rep"]
    gains = [p["mean_gain_fused_minus_raw"] for p in rep["pattern_check"]]
    v["rep.gain_min"], v["rep.gain_max"] = signed(min(gains)), signed(max(gains))
    v["rep.ceiling_max_fused3v"] = f3(max(t["ceiling FUSED-3V"] for t in rep["targets"]))
    v["rep.ceiling_max_fused4v"] = f3(max(t["ceiling FUSED-4V"] for t in rep["targets"]))
    v["rep.max_fused_any_split_j4"] = f2(next(p for p in rep["pattern_check"] if p["target"].count("/") == 3)["max_fused_accuracy_over_all_splits"])
    j7 = next(p for p in rep["pattern_check"] if p["target"].count("/") == 6)
    v["rep.j7_raw_mean"] = f3(float(np.mean(j7["raw_mean_accuracy"])))
    v["rep.j7_share_ge97"] = f"{100 * j7['share_fused_splits_ge_0.97']:.0f}%"
    dist = rep["single_holdout_distribution"]
    v["rep.n_splits"] = f"{next(iter(dist.values()))['n_splits']:,}"
    v["rep.rule_svm"] = f2(rep["rule_generated_label_illustration"]["mean_accuracy"]["FUSED-3V"]["SVM"])
    v["rep.rule_knn"] = f2(rep["rule_generated_label_illustration"]["mean_accuracy"]["FUSED-3V"]["KNN"])
    att = rep["attainability"]
    v["rep.unattainable"] = " and ".join(p for p, a in att.items() if not any(x for nt in a.values() for x in nt.values()))
    cvr = pd.DataFrame(rep["nested_cv_of_paper_pipelines"])
    for tag, tgt in (("j4", 3), ("j7", 6)):
        q = cvr[(cvr.target.str.count("/") == tgt) & (cvr.group == "3V")].set_index("pipeline")
        for pl, nm in (("RAW|SVMLIN", "raw_svm"), ("PAPER|SVMLIN", "fus_svm"), ("RAW|KNN", "raw_knn"), ("PAPER|KNN", "fus_knn"),
                       ("RAW|QSVM", "raw_qsvm"), ("PAPER|QSVM", "fus_qsvm"), ("RAW|QKNN", "raw_qknn"), ("PAPER|QKNN", "fus_qknn")):
            v[f"rep.cv.{tag}.{nm}.acc"] = f3(q.loc[pl, "accuracy"])
            v[f"rep.cv.{tag}.{nm}.auc"] = f3(q.loc[pl, "auroc"])
            v[f"rep.cv.{tag}.{nm}.mcc"] = f3(q.loc[pl, "mcc"])
    v["rep.cv.j4.acc_max"] = f3(cvr[cvr.target.str.count("/") == 3]["accuracy"].max())
    v["rep.cv.j7.mcc_max"] = f3(cvr[cvr.target.str.count("/") == 6]["mcc"].max())

    pr = d["prov"]["grade"]
    v["prov.rho_gpa"] = f2(pr["spearman_GRADE_vs_last_semester_GPA"][0])
    v["prov.rho_gpa_p"] = f"{pr['spearman_GRADE_vs_last_semester_GPA'][1]:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}"
    v["prov.rho_exp"] = f2(pr["spearman_GRADE_vs_expected_GPA"][0])

    sp = d["val"]["student_performance_predictions"]
    v["val.sp.rows"] = f"{sp['rows']:,}"
    v["val.sp.max_rho"] = f2(sp["max_abs_spearman_feature_vs_FinalGrade"], 3)
    v["val.sp.auc"] = f2(sp["cv_auroc_gradient_boosting_FinalGrade_above_median"][0])
    v["val.sp.auc_sd"] = f2(sp["cv_auroc_gradient_boosting_FinalGrade_above_median"][1])
    v["val.sp.r2"] = signed(sp["cv_r2_gradient_boosting_FinalGrade"][0], 2)
    v["val.sp.min_grade"] = f"{sp['FinalGrade_min']:.0f}"
    v["val.sp.max_grade"] = f"{sp['FinalGrade_max']:.0f}"
    pc = d["val"]["pcos"]
    v["val.pcos.ceiling3"] = f3(pc["ceiling_three_symptoms_count_fused"])
    v["val.pcos.ceiling8"] = f3(pc["ceiling_all_eight_YN_indicators"])
    v["val.pcos.majority"] = f3(pc["majority_accuracy"])

    ts = d["tasks"]
    v["ds.hesp.npos"], v["ds.hesp.n"] = str(ts["hesp_at_risk"]["n_positive"]), str(ts["hesp_at_risk"]["n"])
    v["ds.diabetes.n"] = str(ts["diabetes"]["n"])
    v["ds.diabetes.nraw"] = str(ts["diabetes_raw"]["n"])
    v["ds.diabetes.ndup"] = str(ts["diabetes_raw"]["n_exact_duplicate_rows"])
    v["cap.n_boot"] = "300"
    v.update(narrative(d))
    v.update(oulad_values(d))
    return v


WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ALIASES = {"raw_lr": "RAW|LR", "mean_lr": "MEAN|LR", "meano_lr": "MEANO|LR", "sym": "RAW|CLR-SYM", "add": "RAW|CLR-ADD",
           "cho2": "RAW|CLR-CHO2", "full": "RAW|CLR-FULL", "raw_svm": "RAW|SVM", "raw_knn": "RAW|KNN", "raw_gbm": "RAW|GBM",
           "raw_rf": "RAW|RF", "raw_qsvm": "RAW|QSVM", "raw_qsvm1024": "RAW|QSVM-1024", "cho2_qsvm": "CHO2|QSVM",
           "cho2_svm": "CHO2|SVM"}
NICE = {"Skin darkening (Y/N)": "skin darkening", "hair growth(Y/N)": "excess hair growth", "Weight gain(Y/N)": "weight gain",
        "Fast food (Y/N)": "fast-food consumption", "Pimples(Y/N)": "pimples", "Hair loss(Y/N)": "hair loss",
        "Reg.Exercise(Y/N)": "regular exercise", "Pregnant(Y/N)": "pregnancy", "higher": "wanting to take higher education",
        "schoolsup": "extra educational support from the school", "famsup": "family educational support",
        "paid": "paid extra classes", "activities": "extra-curricular activities", "nursery": "having attended nursery school",
        "internet": "internet access at home", "romantic": "a romantic relationship", "additional_work": "additional work",
        "sports_arts": "artistic or sports activity", "partner": "having a partner", "seminars": "attending seminars",
        "attends_always": "always attending classes"}


def nice(name: str) -> str:
    return NICE.get(name, name.strip().lower())


def narrative(d) -> dict:
    """Every number quoted in the running text of Sections 6 and 7, derived from the result tables."""
    v = {}
    m, c, cap = d["metrics"], d["comps"], d["cap"]
    all_tasks = sorted(m.task.unique())
    for s in "AB":
        for t in all_tasks:
            for alias, pipe in ALIASES.items():
                mean, _ = metric(d, t, s, pipe)
                if not np.isnan(mean):
                    v[f"auc.{s}.{t}.{alias}"] = f3(mean)
    for _, r in c.iterrows():
        tag = "" if r.metric == "auroc" else f"{r.metric}."
        key = f"{tag}{r.setting}.{r.task}.{r.id}"
        v[f"d.{key}"] = signed(r["diff"])
        if r.metric == "auroc":
            v[f"pe.{key}"], v[f"pb.{key}"], v[f"pw.{key}"] = f2(r.p_equivalent), f2(r.p_better), f2(r.p_worse)

    def sel(cid, setting, metric_="auroc", tasks=TASKS):
        q = c[(c.id == cid) & (c.setting == setting) & (c.metric == metric_) & c.task.isin(tasks)]
        assert len(q) == len(tasks), (cid, setting, metric_, len(q))
        return q

    def rng(q):
        return f"{signed(q['diff'].min())} to {signed(q['diff'].max())}"

    for s in "AB":
        for cid in ("C1", "C2", "C3", "C4", "C5", "C6", "C8"):
            q = sel(cid, s)
            v[f"rng.{s}.{cid}"] = rng(q)
            v[f"nsig.{s}.{cid}"] = WORDS[int((q.p_holm < 0.05).sum())]
    for cid in ("C9", "C10", "C11", "C12"):
        v[f"rng.A.{cid}"] = rng(sel(cid, "A"))
    v["rng.mcc.A.C1"] = rng(sel("C1", "A", "mcc"))
    v["rng.A.C8.other"] = rng(sel("C8", "A", tasks=[t for t in TASKS if t != "diabetes"]))
    assert sel("C8", "A", tasks=[t for t in TASKS if t != "diabetes"])["diff"].max() < 0.01
    both = pd.concat([sel(cid, s) for cid in ("C1", "C2") for s in "AB"])
    v["max.count_gain"] = f3(both["diff"].max())
    assert sel("C1", "A")["diff"].max() < 0 and sel("C2", "A")["diff"].max() < 0
    v["abs.count_loss_max"] = f2(-sel("C1", "A")["diff"].min())
    non_hesp = [t for t in TASKS if t != "hesp_at_risk"]
    q3 = pd.concat([sel("C3", s, tasks=non_hesp) for s in "AB"])
    v["pe.C3.nonhesp.min"], v["pe.C3.nonhesp.max"] = f2(q3.p_equivalent.min()), f2(q3.p_equivalent.max())
    v["max.abs.add_vs_raw"] = f3(max(abs(metric(d, t, s, "RAW|CLR-ADD")[0] - metric(d, t, s, "RAW|LR")[0]) for t in TASKS for s in "AB"))
    q5 = pd.concat([sel("C5", s) for s in "AB"])
    v["pb.max.C5"] = f2(q5.p_better.max())
    v["max.abs.C6"] = f3(pd.concat([sel("C6", s) for s in "AB"])["diff"].abs().max())
    v["max.abs.mcc.C6"] = f3(sel("C6", "A", "mcc")["diff"].abs().max())
    assert metric(d, "hesp_at_risk", "A", "RAW|CLR-FULL")[0] < metric(d, "hesp_at_risk", "A", "RAW|CLR-ADD")[0]
    ladder_a = [metric(d, "hesp_at_risk", "A", p)[0] for p, _ in LADDER]
    ladder_b = [metric(d, "hesp_at_risk", "B", p)[0] for p, _ in LADDER]
    v["hesp.A.min"], v["hesp.A.max"], v["hesp.B.max"] = f2(np.nanmin(ladder_a)), f2(np.nanmax(ladder_a)), f2(np.nanmax(ladder_b))
    assert metric(d, "cortez_mat", "A", "MEAN|LR")[0] < 0.5

    # ---- capacities
    def top(key, k, kind="2add"):
        e = cap[key]
        a = e[kind]
        order = np.argsort(-np.array(a["shapley"]))[:k]
        return [(nice(e["indicators"][i]), a["shapley"][i], a["shapley_lo"][i], a["shapley_hi"][i], a["signed_shapley"][i] < 0)
                for i in order]

    def phrase(items):
        parts = [f"{nm} ({val:.2f}; interval {lo:.2f}–{hi:.2f})" for nm, val, lo, hi, _ in items]
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    for t, short in (("pcos", "pcos"), ("diabetes", "diabetes"), ("cortez_por", "cortez_por"), ("hesp_at_risk", "hesp")):
        e = cap[f"{t}|B"]["2add"]
        n = len(cap[f"{t}|B"]["indicators"])
        v[f"cap.B.{short}.nonuni"] = f"{WORDS[e['n_shapley_ci_excluding_uniform']]} of the {WORDS[n] if n <= 10 else n}"
    v["cap.B.pcos.top3"] = phrase(top("pcos|B", 3))
    t2 = top("diabetes|B", 2)
    v["cap.B.diabetes.top2"] = phrase(t2)
    v["cap.B.diabetes.top2share"] = f"{100 * (t2[0][1] + t2[1][1]):.0f}%"
    t1 = top("cortez_por|B", 1)[0]
    assert t1[4], "expected the leading Cortez-Por indicator to be protective"
    v["cap.B.cortez_por.top1"] = f"{t1[0]}, which is protective (Shapley value {t1[1]:.2f}; interval {t1[2]:.2f}–{t1[3]:.2f})"
    v["cap.B.hesp.max_hi"] = f2(max(cap["hesp_at_risk|B"]["2add"]["shapley_hi"]))
    for t in ("cortez_mat", "hesp_at_risk"):
        assert cap[f"{t}|B"]["2add"]["n_shapley_ci_excluding_uniform"] == 0
    prim = [f"{t}|{s}" for t in TASKS for s in "AB"]
    v["cap.inter.sig"] = WORDS[sum(cap[k]["2add"]["n_interactions_excluding_zero"] for k in prim)]
    v["cap.inter.total"] = str(sum(len(cap[k]["2add"]["interactions"]) for k in prim))
    taus = [cap[k]["2add"]["fold_kendall_tau_mean"] for k in prim]
    v["cap.tau.min"], v["cap.tau.max"] = f2(min(taus)), f2(max(taus))
    v["cap.tau.n_above"] = WORDS[sum(t_ > 0.7 for t_ in taus)]
    v["cap.tau.add_ge"] = WORDS[sum(cap[k]["add"]["fold_kendall_tau_mean"] >= cap[k]["2add"]["fold_kendall_tau_mean"] for k in prim)]
    unstable, small, exc, total = 0, 0, [], 0
    for t in TASKS:
        e = cap[f"{t}|B"]
        a, n = e["2add"], len(e["indicators"])
        for i, agree in enumerate(a["orientation_bootstrap_agreement"]):
            total += 1
            if agree < 0.95:
                unstable += 1
                if a["shapley"][i] < 1.0 / n:
                    small += 1
                else:
                    exc.append(f"{nice(e['indicators'][i])} ({SHORT[t]})")
    v["cap.orient.unstable"], v["cap.orient.total"], v["cap.orient.unstable_small"] = str(unstable), str(total), str(small)
    v["cap.orient.exceptions"] = (", ".join(exc[:-1]) + " and " + exc[-1]) if len(exc) > 1 else (exc[0] if exc else "none")
    v["cap.dupl.inter_A"] = WORDS[cap["diabetes_raw|A"]["2add"]["n_interactions_excluding_zero"]]
    v["cap.dupl.inter_B"] = WORDS[cap["diabetes_raw|B"]["2add"]["n_interactions_excluding_zero"]]
    assert cap["diabetes|A"]["2add"]["n_interactions_excluding_zero"] == 0 == cap["diabetes|B"]["2add"]["n_interactions_excluding_zero"]

    # ---- quantum
    q9 = sel("C9", "A")
    assert (q9["diff"] < 0).sum() == 4 and (q9.p_holm < 0.05).sum() == 0
    q9b = c[(c.id == "C9") & (c.setting == "B") & (c.metric == "auroc") & (c.task == "diabetes")].iloc[0]
    assert q9b["diff"] < 0 and q9b["p_holm"] < 0.05, "16-qubit result is described as significantly worse"
    v["pb.max.C9.nonhesp"] = f2(sel("C9", "A", tasks=non_hesp).p_better.max())
    v["max.abs.C12"] = f3(sel("C12", "A")["diff"].abs().max())
    v["pe.max.C11"] = f2(sel("C11", "A").p_equivalent.max())
    k = d["kern"]
    zz = k[k.task.isin(TASKS) & k.kernel.str.startswith("ZZ")]
    rbf = k[k.task.isin(TASKS) & k.kernel.str.startswith("RBF")]
    v["kern.zz.min"], v["kern.zz.max"] = f2(zz.offdiag_mean.min()), f2(zz.offdiag_mean.max())
    v["kern.rbf.min"], v["kern.rbf.max"] = f2(rbf.offdiag_mean.min()), f2(rbf.offdiag_mean.max())
    for t in ("pcos", "diabetes"):
        v[f"kern.align.{t}.zz"] = f2(zz[zz.task == t].alignment.max())
        v[f"kern.align.{t}.rbf"] = f2(rbf[rbf.task == t].alignment.iloc[0])
        assert zz[zz.task == t].alignment.max() < rbf[rbf.task == t].alignment.iloc[0]
    g = json.loads((RES / "gpu_cache_regression.json").read_text())
    v["gpu.reg.cpu_s"], v["gpu.reg.gpu_s"] = f"{g['seconds_original_cpu_run']:.0f}", f"{g['seconds_with_gpu_cache']:.0f}"
    v["gpu.reg.kdiff"] = f"$10^{{{int(np.ceil(np.log10(g['kernel_max_abs_diff_cached_vs_direct'])))}}}$"
    v["gpu.reg.n_identical"] = str(g["by_kind"]["classical"]["pipelines"] + g["by_kind"]["quantum, fused"]["pipelines"])
    assert g["by_kind"]["classical"]["max_abs_score_diff"] == 0 == g["by_kind"]["quantum, fused"]["max_abs_score_diff"]
    v["gpu.reg.auc_diff"] = f2(g["by_kind"]["quantum, raw block"]["max_abs_auroc_diff"], 4)

    # ---- sensitivity
    sens_pipes = ("RAW|LR", "MEAN|LR", "MEANO|LR", "RAW|CLR-ADD", "RAW|CLR-CHO2", "RAW|RF")
    q = m[(m.task == "hesp_fail") & (m.metric == "auroc") & m.pipeline.isin(sens_pipes)]
    v["sens.fail.min"], v["sens.fail.max"], v["sens.fail.sd_max"] = f2(q["mean"].min()), f2(q["mean"].max()), f2(q["sd"].max())
    r = c[(c.task == "diabetes_raw") & (c.metric == "auroc")].set_index(["setting", "id"])
    assert r.loc[("A", "C8"), "p_holm"] < 0.05 and r.loc[("B", "C5"), "p_holm"] < 0.05
    return v


def resolve(text: str, v: dict, tables: dict) -> str:
    def rep_table(m):
        return tables[m.group(1)]
    text = re.sub(r"\{\{TABLE:([a-z0-9_]+)\}\}", rep_table, text)
    missing = sorted(set(re.findall(r"\{\{([^{}]+)\}\}", text)) - set(v))
    if missing:
        raise SystemExit("unresolved placeholders:\n  " + "\n  ".join(missing))
    return re.sub(r"\{\{([^{}]+)\}\}", lambda m: v[m.group(1)], text)


def main():
    d = load()
    v = values(d)
    extra = PAPER / "narrative_values.json"          # values derived in 11_summary.py for the narrative
    if extra.exists():
        v.update(json.loads(extra.read_text(encoding="utf-8")))
    tables = {"datasets": table_datasets(d), "provenance": table_provenance(d), "replication": table_replication(d),
              "main_a": table_main(d, "A", 4), "main_b": table_main(d, "B", 5), "comparisons": table_comparisons(d, 6),
              "capacity": table_capacity(d, 7), "quantum": table_quantum(d, 8), "kernel": table_kernel(d, 9),
              "gpu": table_gpu(d, 10), "sensitivity": table_sensitivity(d, 11), "oulad": table_oulad(d, 12)}
    parts = [p.read_text(encoding="utf-8") for p in sorted((PAPER / "sections").glob("*.md"))]
    text = resolve("\n\n".join(parts), v, tables)
    (PAPER / "manuscript.md").write_text(text, encoding="utf-8")
    (PAPER / "values.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")

    import pypandoc

    csl = PAPER / "elsevier-with-titles.csl"
    if not csl.exists():
        try:
            url = "https://raw.githubusercontent.com/citation-style-language/styles/master/elsevier-with-titles.csl"
            req = urllib.request.Request(url, headers={"User-Agent": "manuscript-build/1.0 (python-urllib)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                csl.write_bytes(r.read())
        except Exception as exc:  # noqa: BLE001
            print("citation style not downloaded, using pandoc's default:", exc)
    out = PAPER / (sys.argv[1] if len(sys.argv) > 1 else "manuscript.docx")
    args = [pypandoc.get_pandoc_path(), str(PAPER / "manuscript.md"), "-f", "markdown+tex_math_dollars+pipe_tables+implicit_figures",
            "-t", "docx", "-o", str(out), "--citeproc", "--bibliography", str(PAPER / "references.bib"),
            "--resource-path", str(PAPER), "--metadata", "link-citations=true", "--columns", "60"]
    if csl.exists():
        args += ["--csl", str(csl)]
    res = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
    print(res.stderr.strip() or "pandoc: no warnings")
    if res.returncode:
        raise SystemExit(res.returncode)
    polish(out)
    words = len(re.findall(r"\w+", text))
    print(f"manuscript.md: {words:,} words; {len(v)} values; {len(tables)} tables -> {out}")


def polish(path: Path) -> None:
    """Journal-style typography for the pandoc output: A4, serif body, compact rule-only tables."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document(str(path))
    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.4)
    sizes = {"Normal": 11, "Body Text": 11, "First Paragraph": 11, "Compact": 8.5, "Bibliography": 9.5, "Title": 16,
             "Author": 11, "Heading 1": 13, "Heading 2": 11.5, "Heading 3": 11, "Image Caption": 9.5, "Table Caption": 9.5,
             "Block Text": 10.5}
    for style in doc.styles:
        if style.type != 1 and style.type != 2:          # paragraph and character styles only
            continue
        try:
            style.font.name = "Times New Roman"
            rpr = style.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts")
                rpr.append(fonts)
            for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                fonts.set(qn(attr), "Times New Roman")
            for theme in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
                if fonts.get(qn(theme)) is not None:
                    del fonts.attrib[qn(theme)]
            if style.name in sizes:
                style.font.size = Pt(sizes[style.name])
            if style.name.startswith("Heading") or style.name in ("Title",):
                style.font.color.rgb = RGBColor(0, 0, 0)
                style.font.bold = True
        except (AttributeError, ValueError):
            continue
    for name in ("Body Text", "First Paragraph"):
        if name in [s.name for s in doc.styles]:
            pf = doc.styles[name].paragraph_format
            pf.space_after, pf.space_before, pf.line_spacing = Pt(6), Pt(0), 1.15
            pf.alignment = 3                                # justified

    def rule(cell, edge, size):
        tc_pr = cell._tc.get_or_add_tcPr()
        borders = tc_pr.find(qn("w:tcBorders"))
        if borders is None:
            borders = OxmlElement("w:tcBorders")
            tc_pr.append(borders)
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)

    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        n_rows = len(table.rows)
        for i, row in enumerate(table.rows):
            tr_pr = row._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                tr_pr.append(OxmlElement("w:tblHeader"))
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(1)
                    for run in p.runs:
                        run.font.size = Pt(8)
                        if i == 0:
                            run.font.bold = True
                if i == 0:
                    rule(cell, "top", 8)
                    rule(cell, "bottom", 4)
                if i == n_rows - 1:
                    rule(cell, "bottom", 8)
    # the journal asks for dataset references to carry the label "[dataset]" before the reference
    bib_text = (PAPER / "references.bib").read_text(encoding="utf-8")
    ids = []
    for entry in re.split(r"\n(?=@)", bib_text):
        if "keywords = {dataset}" in entry:
            m = re.search(r"\b(?:doi|url) = \{([^}]+)\}", entry)
            ids.append(m.group(1))
    labelled = 0
    for par in doc.paragraphs:
        if par.style.name != "Bibliography" or not any(i in par.text for i in ids) or "[dataset]" in par.text:
            continue
        tab = next((r for r in par.runs if r.text == "\t"), None)
        if tab is None:
            continue
        new = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = "[dataset] "
        new.append(t)
        tab._r.addnext(new)
        labelled += 1
    assert labelled in (0, len(ids)), f"dataset labels: {labelled} of {len(ids)}"   # 0 only if no dataset is cited
    print(f"dataset references labelled: {labelled}")

    # open in current Word mode rather than "Compatibility Mode"
    settings = doc.settings.element
    compat = settings.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings.append(compat)
    mode = next((cs for cs in compat.iter(qn("w:compatSetting")) if cs.get(qn("w:name")) == "compatibilityMode"), None)
    if mode is None:
        mode = OxmlElement("w:compatSetting")
        mode.set(qn("w:name"), "compatibilityMode")
        mode.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
        compat.append(mode)
    mode.set(qn("w:val"), "15")
    doc.save(str(path))


if __name__ == "__main__":
    main()
