"""Download the public datasets used in the study.

Each dataset goes into its own directory under data/raw/. Nothing is fabricated: if a
source cannot be reached the failure is recorded in data/raw/download_log.json and the
dataset is simply absent from later experiments.

Run:  python scripts/01_download_data.py
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "research-data-fetch/1.0 (python-urllib)"}

SOURCES = {
    # name: (url, kind)
    "uci856_hesp": (
        "https://archive.ics.uci.edu/static/public/856/higher+education+students+performance+evaluation.zip",
        "zip",
    ),
    "uci320_student_performance": (
        "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
        "zip",
    ),
    "uci529_early_diabetes": (
        "https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip",
        "zip",
    ),
    "kaggle_student_classification": (
        "https://www.kaggle.com/api/v1/datasets/download/jacksondivakarr/student-classification-dataset",
        "zip",
    ),
    "kaggle_students_performance_joebeach": (
        "https://www.kaggle.com/api/v1/datasets/download/joebeachcapital/students-performance",
        "zip",
    ),
    "kaggle_haseeb_student_performance": (
        "https://www.kaggle.com/api/v1/datasets/download/haseebindata/student-performance-predictions",
        "zip",
    ),
    "kaggle_pcos": (
        "https://www.kaggle.com/api/v1/datasets/download/prasoonkottarathil/polycystic-ovary-syndrome-pcos",
        "zip",
    ),
    # Open University Learning Analytics Dataset (Kuzilek, Hlosta & Zdrahal, 2017), CC BY 4.0
    "uci349_oulad": (
        "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
        "zip",
    ),
}


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> list[str]:
    dest = dest.resolve()
    names = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        target = (dest / info.filename).resolve()
        if dest not in target.parents and target != dest:
            raise RuntimeError(f"unsafe path in archive: {info.filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as out:
            out.write(src.read())
        names.append(info.filename)
        # nested zips (UCI student performance ships student.zip inside)
        if info.filename.lower().endswith(".zip"):
            with zipfile.ZipFile(target) as inner:
                names += [f"{info.filename}::{n}" for n in safe_extract(inner, target.parent)]
    return names


def fetch(name: str, url: str) -> dict:
    out_dir = RAW / name
    rec = {"name": name, "url": url}
    if out_dir.exists() and any(out_dir.iterdir()):
        rec.update(status="already_present", files=sorted(p.name for p in out_dir.iterdir()))
        return rec
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as resp:
            blob = resp.read()
            rec["http_status"] = resp.status
            rec["content_type"] = resp.headers.get("Content-Type")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:  # noqa: PERF203
        rec.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        return rec
    rec["bytes"] = len(blob)
    rec["sha256"] = hashlib.sha256(blob).hexdigest()
    if not zipfile.is_zipfile(io.BytesIO(blob)):
        rec.update(status="FAILED", error="response is not a zip archive", head=blob[:120].decode("latin-1"))
        return rec
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        rec["files"] = safe_extract(zf, out_dir)
    rec["status"] = "ok"
    return rec


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    log = []
    for name, (url, _kind) in SOURCES.items():
        if only and name not in only:
            continue
        rec = fetch(name, url)
        log.append(rec)
        print(f"[{rec['status']:>15}] {name}: {rec.get('files') or rec.get('error')}")
    log_path = RAW / "download_log.json"
    previous = json.loads(log_path.read_text()) if log_path.exists() else []
    merged = {r["name"]: r for r in previous}
    merged.update({r["name"]: r for r in log if r["status"] != "already_present" or r["name"] not in merged})
    log_path.write_text(json.dumps(list(merged.values()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
