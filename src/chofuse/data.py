"""Dataset loaders. Every task exposes a group of binary indicators (to be fused), covariates and a binary target.

Indicator groups are fixed a priori by a transparent rule stated in each loader; y = 1 is always the
adverse / clinically positive outcome.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


@dataclass
class Task:
    name: str
    title: str
    X_ind: np.ndarray            # (N, n) in {0, 1} (NaN allowed; imputed in-fold)
    ind_names: list[str]
    Z: np.ndarray                # (N, p) numeric covariates (NaN allowed; imputed in-fold)
    z_names: list[str]
    y: np.ndarray                # (N,) in {0, 1}
    positive_label: str
    source: str
    notes: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.y)

    def summary(self) -> dict:
        full = np.hstack([np.nan_to_num(self.X_ind, nan=-1), np.nan_to_num(self.Z, nan=-1), self.y[:, None]])
        prof = np.nan_to_num(self.X_ind, nan=-1)
        return {
            "task": self.name, "title": self.title, "n": self.n, "n_indicators": self.X_ind.shape[1],
            "n_covariates": self.Z.shape[1], "n_positive": int(self.y.sum()),
            "prevalence": round(float(self.y.mean()), 4), "positive_label": self.positive_label,
            "n_exact_duplicate_rows": int(self.n - len(np.unique(full, axis=0))),
            "n_distinct_indicator_profiles": int(len(np.unique(prof, axis=0))),
            "n_possible_indicator_profiles": int(2 ** self.X_ind.shape[1]),
            "indicators": self.ind_names, "source": self.source,
        }


def _onehot(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.get_dummies(df[cols].astype("Int64").astype(str), prefix=cols, dtype=float)


# ----------------------------------------------------------------------------- UCI #856 (authoritative)
HESP_COLS = {
    1: "age_band", 2: "sex", 3: "hs_type", 4: "scholarship", 5: "additional_work", 6: "sports_arts",
    7: "partner", 8: "salary", 9: "transport", 10: "accommodation", 11: "mother_edu", 12: "father_edu",
    13: "siblings", 14: "parental_status", 15: "mother_occ", 16: "father_occ", 17: "study_hours",
    18: "reading_nonsci", 19: "reading_sci", 20: "seminars", 21: "project_impact", 22: "class_attendance",
    23: "midterm_prep1", 24: "midterm_prep2", 25: "notes", 26: "listening", 27: "discussion",
    28: "flip_classroom", 29: "gpa_last", 30: "gpa_expected",
}


def load_hesp_uci(target: str = "at_risk") -> Task:
    """UCI #856 with the official coding.

    Indicators: every item documented as Yes/No (additional work, artistic/sports activity, partner,
    seminar attendance) plus class attendance, which has only two observed levels (always / sometimes).
    Sex is a demographic covariate, not a behavioural indicator.
    target: 'at_risk' = grade Fail or DD (codes 0-1); 'fail' = Fail only; 'below_median' = grade <= DC.
    """
    df = pd.read_csv(RAW / "uci856_hesp" / "DATA (1).csv")
    df = df.rename(columns={str(k): v for k, v in HESP_COLS.items()})
    grade = df["GRADE"].to_numpy()
    y = {"at_risk": grade <= 1, "fail": grade == 0, "below_median": grade <= 2}[target].astype(int)
    ind = pd.DataFrame({
        "additional_work": (df["additional_work"] == 1), "sports_arts": (df["sports_arts"] == 1),
        "partner": (df["partner"] == 1), "seminars": (df["seminars"] == 1),
        "attends_always": (df["class_attendance"] == 1),
    }).astype(float)
    ordinal = ["age_band", "scholarship", "salary", "mother_edu", "father_edu", "siblings", "study_hours",
               "reading_nonsci", "reading_sci", "notes", "listening", "discussion", "gpa_last", "gpa_expected"]
    nominal = ["hs_type", "transport", "accommodation", "parental_status", "mother_occ", "father_occ",
               "project_impact", "midterm_prep1", "midterm_prep2", "flip_classroom", "COURSE ID"]
    z = pd.concat([df[ordinal].astype(float), (df["sex"] == 2).astype(float).rename("male"),
                   _onehot(df, nominal)], axis=1)
    label = {"at_risk": "grade Fail or DD", "fail": "grade Fail", "below_median": "grade <= DC"}[target]
    return Task(f"hesp_{target}", f"HESP (UCI #856), {label}", ind.to_numpy(), list(ind.columns),
                z.to_numpy(dtype=float), list(z.columns), y, label,
                "UCI ML Repository #856, doi:10.24432/C51G82", {"grade_codes": grade.tolist()})


# ----------------------------------------------------------------------------- Cortez & Silva (UCI #320)
def load_cortez(subject: str) -> Task:
    """Secondary-school student performance. Indicators: the eight yes/no items of the questionnaire.

    Target: fail = final grade G3 < 10 (the Portuguese pass mark). G1/G2 (earlier period grades) are excluded.
    """
    df = pd.read_csv(RAW / "uci320_student_performance" / f"student-{subject}.csv", sep=";")
    yn = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
    ind = (df[yn] == "yes").astype(float)
    numeric = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
               "goout", "Dalc", "Walc", "health", "absences"]
    demo = pd.DataFrame({"school_MS": df["school"] == "MS", "male": df["sex"] == "M", "rural": df["address"] == "R",
                         "famsize_GT3": df["famsize"] == "GT3", "parents_apart": df["Pstatus"] == "A"}).astype(float)
    nominal = pd.get_dummies(df[["Mjob", "Fjob", "reason", "guardian"]], dtype=float)
    z = pd.concat([df[numeric].astype(float), demo, nominal], axis=1)
    y = (df["G3"] < 10).astype(int).to_numpy()
    return Task(f"cortez_{subject}", f"Student performance ({'Portuguese' if subject == 'por' else 'Mathematics'})",
                ind.to_numpy(), yn, z.to_numpy(dtype=float), list(z.columns), y, "final grade G3 < 10",
                "UCI ML Repository #320 (Cortez & Silva, 2008)")


# ----------------------------------------------------------------------------- PCOS (Kottarathil, Kaggle)
def load_pcos() -> Task:
    """Indicators: every column documented as (Y/N) other than the target."""
    df = pd.read_excel(RAW / "kaggle_pcos" / "PCOS_data_without_infertility.xlsx", sheet_name="Full_new")
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    target = "PCOS (Y/N)"
    yn = [c for c in df.columns if c.replace(" ", "").endswith("(Y/N)") and c != target]
    drop = [c for c in df.columns if c.startswith("Unnamed") or c in ("Sl. No", "Patient File No.")]
    num = df.drop(columns=drop + yn + [target]).apply(pd.to_numeric, errors="coerce")
    blood = pd.get_dummies(num["Blood Group"].astype("Int64").astype(str), prefix="blood", dtype=float)
    num = num.drop(columns=["Blood Group"])
    num["Cycle(R/I)"] = (num["Cycle(R/I)"] >= 4).astype(float)          # 2 = regular, 4 (and one '5') = irregular
    z = pd.concat([num, blood], axis=1)
    ind = df[yn].apply(pd.to_numeric, errors="coerce")
    y = df[target].astype(int).to_numpy()
    return Task("pcos", "Polycystic ovary syndrome", ind.to_numpy(dtype=float), yn, z.to_numpy(dtype=float),
                list(z.columns), y, "PCOS diagnosed", "Kaggle: prasoonkottarathil/polycystic-ovary-syndrome-pcos")


# ----------------------------------------------------------------------------- Early-stage diabetes (UCI #529)
def load_diabetes(dedup: bool = True) -> Task:
    """Indicators: the fourteen Yes/No symptom items. Covariates: age and sex.

    The file contains 269 rows that are exact copies (all 16 features and the label) of other rows.
    With ``dedup`` (default) only the first occurrence is kept, so that no record can sit on both
    sides of a train/test split; ``dedup=False`` reproduces the file as distributed.
    """
    df = pd.read_csv(RAW / "uci529_early_diabetes" / "diabetes_data_upload.csv")
    n_raw = len(df)
    if dedup:
        df = df.drop_duplicates().reset_index(drop=True)
    sym = [c for c in df.columns if c not in ("Age", "Gender", "class")]
    ind = (df[sym] == "Yes").astype(float)
    z = pd.DataFrame({"age": df["Age"].astype(float), "male": (df["Gender"] == "Male").astype(float)})
    y = (df["class"] == "Positive").astype(int).to_numpy()
    name = "diabetes" if dedup else "diabetes_raw"
    title = "Early-stage diabetes risk" + ("" if dedup else " (with duplicate records)")
    return Task(name, title, ind.to_numpy(), sym, z.to_numpy(), list(z.columns), y,
                "diabetes positive", "UCI ML Repository #529 (Islam et al., 2020)",
                {"n_rows_in_file": n_raw, "n_rows_used": len(df)})


def all_tasks() -> list[Task]:
    return [load_hesp_uci("at_risk"), load_cortez("por"), load_cortez("mat"), load_pcos(), load_diabetes()]


def sensitivity_tasks() -> list[Task]:
    return [load_hesp_uci("fail"), load_hesp_uci("below_median"), load_diabetes(dedup=False)]


# ----------------------------------------------------------------------------- Kaggle derivative used by the paper
def load_hesp_kaggle_paper() -> pd.DataFrame:
    """The file used by Fatima & Khushal (2026), with the encoding of their Table 1.

    Three out-of-codebook strings left in the file ('3' in Attendance, '6' in Notes) are set to the
    column mode; the paper states that no null values or outliers remained but not how they were treated.
    """
    df = pd.read_csv(RAW / "kaggle_student_classification" / "student.csv")
    out = pd.DataFrame({
        "project_work": (df["Project_work"] == "Yes").astype(float),
        "additional_work": (df["Additional_Work"] == "Yes").astype(float),
        "transportation": (df["Transportation"] == "Private").astype(float),
        "notes": df["Notes"].map({"Yes": 1.0, "No": 0.0}),
        "attendance": df["Attendance"].map({"Never": 0.0, "Sometimes": 0.5, "Always": 1.0}),
        "sex": (df["Sex"] == "Male").astype(float),
        "age": pd.cut(df["Student_Age"], [0, 18, 22, 99], labels=[0, 1, 2]).astype(float),
        "grade_label": df["Grade"],
    })
    for c in ("notes", "attendance"):
        out[c] = out[c].fillna(out[c].mode().iloc[0])
    return out
