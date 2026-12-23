"""Audit of the two 'validation' datasets of Fatima & Khushal (2026), Tables 10 and 11.

(1) Kaggle haseebindata/student-performance-predictions (Table 10): is there any learnable relation
    between the features and FinalGrade, and can a pass/fail label derived from it be non-constant?
(2) Kaggle PCOS (Table 11): what is the largest accuracy any classifier can reach from the binary
    symptom indicators the paper says it fused?

Outputs results/validation_datasets_audit.json
"""
from __future__ import annotations

import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import RepeatedStratifiedKFold, RepeatedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chofuse import data  # noqa: E402
from chofuse.stats import plugin_ceiling  # noqa: E402

warnings.filterwarnings("ignore")
report: dict = {}

# ------------------------------------------------------------------ (1) student-performance-predictions
hs = pd.read_csv(data.RAW / "kaggle_haseeb_student_performance" / "student_performance_updated_1000.csv")
num = ["AttendanceRate", "StudyHoursPerWeek", "PreviousGrade", "ExtracurricularActivities", "Study Hours",
       "Attendance (%)"]
feat = hs[num].copy()
feat["male"] = hs["Gender"].map({"Male": 1.0, "Female": 0.0})
feat["support"] = hs["ParentalSupport"].map({"Low": 0.0, "Medium": 1.0, "High": 2.0})
feat["online"] = hs["Online Classes Taken"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
ok = hs["FinalGrade"].notna()
x, g = feat[ok], hs.loc[ok, "FinalGrade"]

rho = {}
for c in x.columns:
    m = x[c].notna()
    r, p = spearmanr(x.loc[m, c], g[m])
    rho[c] = {"spearman": round(float(r), 4), "p": round(float(p), 4), "n": int(m.sum())}
pair = {}
for a, b in combinations(num, 2):
    m = hs[a].notna() & hs[b].notna()
    pair[f"{a} ~ {b}"] = round(float(spearmanr(hs.loc[m, a], hs.loc[m, b])[0]), 4)

y_med = (g >= g.median()).astype(int)
auc = cross_val_score(HistGradientBoostingClassifier(max_depth=3, random_state=0), x, y_med, scoring="roc_auc",
                      cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0))
r2 = cross_val_score(HistGradientBoostingRegressor(max_depth=3, random_state=0), x, g, scoring="r2",
                     cv=RepeatedKFold(n_splits=5, n_repeats=10, random_state=0))
vals = sorted(hs["FinalGrade"].dropna().unique().tolist())
report["student_performance_predictions"] = {
    "rows": int(len(hs)), "rows_with_FinalGrade": int(ok.sum()),
    "rows_with_any_missing_value": int(hs.isna().any(axis=1).sum()),
    "FinalGrade_distinct_values": vals, "FinalGrade_min": min(vals), "FinalGrade_max": max(vals),
    "share_passing_at_pass_mark": {str(t): round(float((g >= t).mean()), 4) for t in (50, 60, 65, 70, 75, 80)},
    "spearman_feature_vs_FinalGrade": rho,
    "max_abs_spearman_feature_vs_FinalGrade": round(max(abs(v["spearman"]) for v in rho.values()), 4),
    "max_abs_spearman_between_features": round(max(abs(v) for v in pair.values()), 4),
    "cv_auroc_gradient_boosting_FinalGrade_above_median": [round(float(auc.mean()), 4), round(float(auc.std()), 4)],
    "cv_r2_gradient_boosting_FinalGrade": [round(float(r2.mean()), 4), round(float(r2.std()), 4)],
    "out_of_range_values": {"Attendance (%) > 100": int((hs["Attendance (%)"] > 100).sum()),
                            "Study Hours < 0": int((hs["Study Hours"] < 0).sum())},
}
print(json.dumps(report["student_performance_predictions"], indent=1))

# ------------------------------------------------------------------ (2) PCOS
t = data.load_pcos()
ind = pd.DataFrame(np.nan_to_num(t.X_ind, nan=0.0), columns=t.ind_names)
cols = {c.replace(" ", "").lower(): c for c in ind.columns}
wg, sd_, hg = cols["weightgain(y/n)"], cols["skindarkening(y/n)"], cols["hairgrowth(y/n)"]
y = t.y
maj = float(max(y.mean(), 1 - y.mean()))
report["pcos"] = {
    "n": int(t.n), "n_positive": int(y.sum()), "majority_accuracy": round(maj, 4),
    "ceiling_three_symptoms_raw (weight gain, skin darkening, hair growth)":
        round(plugin_ceiling(ind[[wg, sd_, hg]].to_numpy(), y), 4),
    "ceiling_three_symptoms_count_fused": round(plugin_ceiling(ind[[wg, sd_, hg]].sum(1).to_numpy()[:, None], y), 4),
    "ceiling_all_eight_YN_indicators": round(plugin_ceiling(ind.to_numpy(), y), 4),
    "note": "The paper names 'weight gain, irregular activities, skin darkening' (+ 'hair growth'); "
            "'irregular activities' matches no column name, and the remaining model inputs are not stated.",
}
print(json.dumps(report["pcos"], indent=1))

(ROOT / "results" / "validation_datasets_audit.json").write_text(json.dumps(report, indent=2))
