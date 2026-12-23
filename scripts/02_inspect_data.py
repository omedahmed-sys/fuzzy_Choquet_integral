"""Print a structural summary of every raw dataset (no modelling)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 80)
pd.set_option("display.max_colwidth", 30)


def describe(path: Path, **kw) -> None:
    print("=" * 110)
    print(path.relative_to(RAW))
    if path.suffix == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None, **kw)
        for name, df in sheets.items():
            print(f"--- sheet {name!r}: shape {df.shape}")
            _summ(df)
    else:
        df = pd.read_csv(path, **kw)
        print(f"shape {df.shape}")
        _summ(df)


def _summ(df: pd.DataFrame) -> None:
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=False)
        if nun <= 12:
            vc = s.value_counts(dropna=False).to_dict()
            print(f"  {str(c)[:38]:38s} {str(s.dtype):8s} n_unique={nun:3d}  {vc}")
        else:
            print(f"  {str(c)[:38]:38s} {str(s.dtype):8s} n_unique={nun:3d}  min={s.min()!r} max={s.max()!r} na={int(s.isna().sum())}")


describe(RAW / "kaggle_student_classification" / "student.csv")
describe(RAW / "uci856_hesp" / "DATA (1).csv")
describe(RAW / "kaggle_students_performance_joebeach" / "StudentsPerformance_with_headers.csv")
describe(RAW / "kaggle_haseeb_student_performance" / "student_performance_updated_1000.csv")
describe(RAW / "uci320_student_performance" / "student-por.csv", sep=";")
describe(RAW / "uci320_student_performance" / "student-mat.csv", sep=";")
describe(RAW / "uci529_early_diabetes" / "diabetes_data_upload.csv")
describe(RAW / "kaggle_pcos" / "PCOS_data_without_infertility.xlsx")
