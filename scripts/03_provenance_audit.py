"""Provenance audit of the Kaggle 'student classification' file used by Fatima & Khushal (2026).

Question: is each column of the Kaggle derivative a deterministic recoding of the UCI #856
column that carries the same *name*, or of a different UCI column?

Method: rows are aligned by position (Kaggle Id 5001.. <-> UCI STUDENT1..), which is checked
through the columns whose meaning is undisputed. For every (Kaggle column, UCI column) pair we
compute the *functional-dependency purity*: the share of rows explained by the best
deterministic map UCI value -> Kaggle value. Purity 1.0 means the Kaggle column is an exact
recoding of that UCI column.

Outputs: results/provenance_audit.json and results/provenance_audit.md
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

kag = pd.read_csv(RAW / "kaggle_student_classification" / "student.csv")
uci = pd.read_csv(RAW / "kaggle_students_performance_joebeach" / "StudentsPerformance_with_headers.csv",
                  encoding="latin-1")
uci_plain = pd.read_csv(RAW / "uci856_hesp" / "DATA (1).csv")

# --- 0. the headed Kaggle mirror and the UCI original are the same table -------------------
same_values = bool((uci.iloc[:, 1:].to_numpy() == uci_plain.iloc[:, 1:].to_numpy()).all())

# --- 1. official UCI variable documentation ------------------------------------------------
meta_path = RAW / "uci856_hesp" / "uci_metadata.json"
if not meta_path.exists():
    try:
        req = urllib.request.Request("https://archive.ics.uci.edu/api/dataset?id=856",
                                     headers={"User-Agent": "research-data-fetch/1.0 (python-urllib)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            meta_path.write_bytes(r.read())
    except Exception as exc:  # noqa: BLE001
        print("could not fetch UCI metadata:", exc)
uci_doc = None
if meta_path.exists():
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    uci_doc = (meta.get("data", {}).get("additional_info", {}) or {}).get("variable_info")

# --- 2. row alignment check ----------------------------------------------------------------
assert len(kag) == len(uci) == 145
uci_cols = list(uci.columns[1:])          # 30 features + COURSE ID + GRADE
kag_cols = [c for c in kag.columns if c not in ("Unnamed: 0", "Id")]


def purity(k: pd.Series, u: pd.Series) -> float:
    """Share of rows explained by the best deterministic map u -> k."""
    tab = pd.crosstab(u, k.astype(str).fillna("NA"))
    return float(tab.max(axis=1).sum() / tab.to_numpy().sum())


def mapping(k: pd.Series, u: pd.Series) -> dict:
    tab = pd.crosstab(u, k.astype(str).fillna("NA"))
    return {str(idx): {str(c): int(v) for c, v in row.items() if v > 0} for idx, row in tab.iterrows()}


rows = []
for kc in kag_cols:
    pur = {uc: purity(kag[kc], uci[uc]) for uc in uci_cols}
    best = max(pur, key=pur.get)
    ranked = sorted(pur.items(), key=lambda t: -t[1])
    rows.append({
        "kaggle_column": kc,
        "best_uci_column": best,
        "best_uci_position": uci_cols.index(best) + 1,
        "purity_best": round(pur[best], 4),
        "runner_up": ranked[1][0],
        "purity_runner_up": round(ranked[1][1], 4),
        "value_map_best": mapping(kag[kc], uci[best]),
    })

# --- 3. the UCI column that the Kaggle *name* claims to be ----------------------------------
claimed = {
    "Transportation": "Transportation to the university",
    "Weekly_Study_Hours": "Weekly study hours",
    "Attendance": "Attendance to classes",
    "Reading": "Reading frequency",
    "Notes": "Taking notes in classes",
    "Listening_in_Class": "Listening in classes",
    "Project_work": "Impact of your projects/activities on your success",
}
for r in rows:
    name = claimed.get(r["kaggle_column"])
    if name:
        r["claimed_uci_column"] = name
        r["purity_claimed"] = round(purity(kag[r["kaggle_column"]], uci[name]), 4)
        # chance level for the claimed column: purity under random permutation of rows
        rng = np.random.default_rng(0)
        perm = [purity(kag[r["kaggle_column"]].sample(frac=1, random_state=int(s)).reset_index(drop=True),
                       uci[name]) for s in rng.integers(0, 2**31 - 1, 2000)]
        r["purity_claimed_permutation_p95"] = round(float(np.quantile(perm, 0.95)), 4)

# --- 4. direction of the grade scale -------------------------------------------------------
grade_map = mapping(kag["Grade"], uci["GRADE"])
gpa_col = [c for c in uci_cols if c.startswith("Cumulative grade point average")][0]
exp_col = [c for c in uci_cols if c.startswith("Expected Cumulative")][0]
rho_gpa, p_gpa = spearmanr(uci["GRADE"], uci[gpa_col])
rho_exp, p_exp = spearmanr(uci["GRADE"], uci[exp_col])
nz = uci["GRADE"] > 0
rho_gpa_nz, p_gpa_nz = spearmanr(uci.loc[nz, "GRADE"], uci.loc[nz, gpa_col])

report = {
    "n_rows": 145,
    "uci_original_equals_headed_mirror": same_values,
    "columns": rows,
    "grade": {
        "uci_code_to_kaggle_label": grade_map,
        "uci_documented_coding": "0: Fail, 1: DD, 2: DC, 3: CC, 4: CB, 5: BB, 6: BA, 7: AA",
        "spearman_GRADE_vs_last_semester_GPA": [round(float(rho_gpa), 3), float(p_gpa)],
        "spearman_GRADE_vs_expected_GPA": [round(float(rho_exp), 3), float(p_exp)],
        "spearman_GRADE_vs_last_semester_GPA_excluding_fail": [round(float(rho_gpa_nz), 3), float(p_gpa_nz)],
    },
    "uci_variable_documentation": uci_doc,
}
(OUT / "provenance_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

lines = ["# Provenance audit: Kaggle 'student classification' file vs UCI #856", "",
         f"UCI original and headed Kaggle mirror hold identical values: **{same_values}**", "",
         "| Kaggle column | Best-matching UCI column (position) | Purity | Runner-up (purity) | Column the name claims | Purity of claimed | 95% chance level |",
         "|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(
        f"| {r['kaggle_column']} | {r['best_uci_column'][:45]} ({r['best_uci_position']}) | {r['purity_best']:.3f} | "
        f"{r['runner_up'][:28]} ({r['purity_runner_up']:.3f}) | {r.get('claimed_uci_column', '—')[:40]} | "
        f"{r.get('purity_claimed', float('nan')):.3f} | {r.get('purity_claimed_permutation_p95', float('nan')):.3f} |")
lines += ["", "## Value maps (UCI code -> Kaggle label: count)", ""]
for r in rows:
    lines.append(f"- **{r['kaggle_column']}** <- *{r['best_uci_column']}*: {r['value_map_best']}")
lines += ["", "## Grade scale", "", f"- UCI code -> Kaggle label: {grade_map}",
          f"- UCI documentation: {report['grade']['uci_documented_coding']}",
          f"- Spearman(GRADE, last-semester GPA) = {rho_gpa:.3f} (p = {p_gpa:.2e}); excluding Fail: {rho_gpa_nz:.3f} (p = {p_gpa_nz:.2e})",
          f"- Spearman(GRADE, expected GPA) = {rho_exp:.3f} (p = {p_exp:.2e})"]
if uci_doc:
    lines += ["", "## Official UCI variable documentation", "", "```", uci_doc, "```"]
(OUT / "provenance_audit.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
