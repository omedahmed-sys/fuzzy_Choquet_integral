"""OULAD: check whether the method's requirements are met, and build the analysis table.

ANALYSIS PLAN (fixed before any outcome association was examined; see results/oulad_plan.md)
  Unit            one student registration in one module presentation
  Prediction time end of day 28 after the module start (four weeks)
  Population      registered on or before day 28 and not unregistered on or before day 28
  Outcome y = 1   final result Fail or Withdrawn (did not complete the module successfully)
  Indicators      for each VLE activity type offered in all seven modules:
                  "used at least once up to day 28" (yes/no)
  Covariates (B)  gender, disability, age band, highest education, deprivation band, previous attempts,
                  studied credits, registration day, region, module, presentation
  Independence    the same student can register several times -> folds are grouped by student

This script looks only at availability and prevalence of the indicators, never at their relation
with the outcome.  Outputs: results/oulad_fit_check.json, data/processed/oulad_day28.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "uci349_oulad"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
DAY = 28
KEY = ["code_module", "code_presentation", "id_student"]

NA = ["?", ""]                                    # the UCI copy codes missing values as "?"
info = pd.read_csv(RAW / "studentInfo.csv", na_values=NA)
reg = pd.read_csv(RAW / "studentRegistration.csv", na_values=NA)
vle = pd.read_csv(RAW / "vle.csv", na_values=NA)
clicks = pd.read_csv(RAW / "studentVle.csv", na_values=NA)
for col in ("date_registration", "date_unregistration"):
    reg[col] = pd.to_numeric(reg[col], errors="coerce")
report: dict = {"prediction_day": DAY}

# ------------------------------------------------------------------ population
df = info.merge(reg, on=KEY, how="left")
report["registrations_total"] = int(len(df))
report["students_unique_total"] = int(df["id_student"].nunique())
report["final_result_all"] = df["final_result"].value_counts().to_dict()
gone = df["date_unregistration"].notna() & (df["date_unregistration"] <= DAY)
late = df["date_registration"].notna() & (df["date_registration"] > DAY)
report["excluded_unregistered_by_day"] = int(gone.sum())
report["excluded_registered_after_day"] = int((late & ~gone).sum())
df = df[~gone & ~late].reset_index(drop=True)
report["registrations_analysed"] = int(len(df))
report["students_unique_analysed"] = int(df["id_student"].nunique())
per_student = df.groupby("id_student").size()
report["students_with_more_than_one_registration"] = int((per_student > 1).sum())
report["registrations_of_repeat_students"] = int(per_student[per_student > 1].sum())
report["final_result_analysed"] = df["final_result"].value_counts().to_dict()
y = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int).to_numpy()
report["n_positive"] = int(y.sum())
report["prevalence"] = round(float(y.mean()), 4)

# ------------------------------------------------------------------ indicators
vle_types = vle[["id_site", "code_module", "activity_type"]]
n_modules = vle_types.groupby("activity_type")["code_module"].nunique().sort_values(ascending=False)
report["activity_types_total"] = int(len(n_modules))
report["modules_offering_each_type"] = n_modules.to_dict()
common = sorted(n_modules[n_modules == vle["code_module"].nunique()].index)
report["activity_types_in_all_modules"] = common

early = clicks[clicks["date"] <= DAY].merge(vle_types[["id_site", "activity_type"]], on="id_site", how="left")
early = early[early["activity_type"].isin(common)]
totals = early.groupby(KEY + ["activity_type"])["sum_click"].sum().unstack(fill_value=0)
used = totals > 0
ind = df[KEY].merge(used.reset_index(), on=KEY, how="left")
x = ind[common].fillna(False).astype(float).to_numpy()
# the click counts behind the yes/no indicators, kept only to measure what dichotomising them costs
cnt = df[KEY].merge(totals.reset_index(), on=KEY, how="left")[common].fillna(0).to_numpy(dtype=float)
prev = dict(zip(common, np.round(x.mean(axis=0), 4).tolist()))
report["indicator_prevalence"] = prev
report["indicators_with_prevalence_between_5_and_95_percent"] = [k for k, p in prev.items() if 0.05 <= p <= 0.95]
keep = [i for i, k in enumerate(common) if 0.02 <= prev[k] <= 0.98]      # an indicator that is (almost) constant carries nothing
names = [common[i] for i in keep]
x = x[:, keep]
cnt = np.log1p(cnt[:, keep])
report["indicators_used"] = names
n = len(names)
report["n_indicators"] = n
report["distinct_profiles"] = int(len(np.unique(x, axis=0)))
report["possible_profiles"] = int(2 ** n)
for label, k in (("additive", n - 1), ("2-additive", n * (n + 1) // 2 - 1), ("general", 2 ** n - 2)):
    report[f"observations_per_parameter_{label}"] = round(len(y) * 0.8 / k, 1)      # 80% = training share in 5-fold CV
report["minority_class_training_cases_per_2additive_parameter"] = round(min(y.sum(), len(y) - y.sum()) * 0.8 / (n * (n + 1) // 2 - 1), 1)

# ------------------------------------------------------------------ covariates
edu = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2, "HE Qualification": 3,
       "Post Graduate Qualification": 4}
age = {"0-35": 0, "35-55": 1, "55<=": 2}
imd = df["imd_band"].str.extract(r"^(\d+)")[0].astype(float) / 10.0            # '20-30%' -> 2.0 ; missing stays NaN
z = pd.DataFrame({
    "male": (df["gender"] == "M").astype(float), "disability": (df["disability"] == "Y").astype(float),
    "age_band": df["age_band"].map(age).astype(float), "education": df["highest_education"].map(edu).astype(float),
    "imd_band": imd, "previous_attempts": df["num_of_prev_attempts"].astype(float),
    "studied_credits": df["studied_credits"].astype(float), "registration_day": df["date_registration"].astype(float),
})
z = pd.concat([z, pd.get_dummies(df["region"], prefix="region", dtype=float),
               pd.get_dummies(df["code_module"], prefix="module", dtype=float),
               pd.get_dummies(df["code_presentation"], prefix="pres", dtype=float)], axis=1)
report["n_covariates"] = int(z.shape[1])
report["covariate_missing_share"] = {k: round(float(v), 4) for k, v in z.isna().mean().items() if v > 0}

np.savez_compressed(OUT / "oulad_day28.npz", X_ind=x, log_clicks=cnt, Z=z.to_numpy(dtype=float), y=y,
                    groups=df["id_student"].to_numpy(), ind_names=np.array(names), z_names=np.array(z.columns),
                    module=df["code_module"].to_numpy())
(ROOT / "results" / "oulad_fit_check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=1))
