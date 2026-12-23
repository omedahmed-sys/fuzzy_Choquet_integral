"""Write the official UCI #856 codebook (from the repository API metadata) to results/."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
meta = json.loads((ROOT / "data" / "raw" / "uci856_hesp" / "uci_metadata.json").read_text(encoding="utf-8"))["data"]
lines = ["# UCI #856 official variable documentation (archive.ics.uci.edu/api/dataset?id=856)", ""]
for i, v in enumerate(meta["variables"]):
    lines.append(f"{i:2d} | {v['name']} | {v['role']} | {v['type']} | {v['description']}")
lines += ["", f"creators: {meta['creators']}", f"citation: {meta['additional_info']['citation']}",
          f"doi: {meta['dataset_doi']}", f"intro paper: {meta['intro_paper']['title']} ({meta['intro_paper']['year']})"]
(ROOT / "results" / "uci856_codebook.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
