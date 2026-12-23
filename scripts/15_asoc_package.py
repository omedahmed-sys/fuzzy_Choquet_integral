"""Assemble the submission package for Applied Soft Computing (Elsevier) in <project>/ASOC_submission/.

Follows the journal's Guide for Authors: separate title page, highlights file (3-5 bullets of at most 85 characters),
editable manuscript, one file per figure named Figure_1 ..., author biographies, and an archive of code and results to
be deposited in a data repository.  Text in [square brackets] is for the authors to complete.  Numbers quoted in the
highlights and the cover letter are read from paper/values.json (the same values the manuscript uses).

The graphical abstract, which the journal requires, is NOT produced here: the publisher does not allow it to be made
with a generative AI tool, so the authors have to draw it themselves.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT.parent / "ASOC_submission"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asoc_common import CREDIT_ROLES, highlights  # noqa: E402

v = json.loads((PAPER / "values.json").read_text(encoding="utf-8"))
ms = (PAPER / "manuscript.md").read_text(encoding="utf-8")
TITLE = re.search(r'title: "(.*)"', ms).group(1)
ABSTRACT_WORDS = len(ms.split("**Abstract**")[1].split("**Keywords:**")[0].replace("*", "").split())
KEYWORDS = ms.split("**Keywords:**")[1].split("\n")[0].strip()
BODY_WORDS = len(re.findall(r"\w+", ms.split("# 1. Introduction")[1].split("# References")[0]))
N_FIG = len(re.findall(r"^!\[\*\*Figure \d+\.", ms, flags=re.M))
N_TAB = len(re.findall(r"^\*\*Table \d+\.\*\*", ms, flags=re.M))
assert ABSTRACT_WORDS <= 250, f"abstract has {ABSTRACT_WORDS} words"
assert 1 <= len(KEYWORDS.split(";")) <= 7, KEYWORDS
HIGHLIGHTS = highlights(v)
OUT.mkdir(exist_ok=True)


def new_doc() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.5)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    settings = doc.settings.element
    compat = settings.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings.append(compat)
    mode = next((c for c in compat.iter(qn("w:compatSetting")) if c.get(qn("w:name")) == "compatibilityMode"), None)
    if mode is None:
        mode = OxmlElement("w:compatSetting")
        mode.set(qn("w:name"), "compatibilityMode")
        mode.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
        compat.append(mode)
    mode.set(qn("w:val"), "15")
    return doc


def p(doc, text="", bold=False, italic=False, size=12, after=8, align=None):
    para = doc.add_paragraph()
    for chunk in re.split(r"(\*\*.+?\*\*)", text):
        if not chunk:
            continue
        is_b = chunk.startswith("**") and chunk.endswith("**")
        run = para.add_run(chunk[2:-2] if is_b else chunk)
        run.bold = bold or is_b
        run.italic = italic
        run.font.size = Pt(size)
        run.font.name = "Times New Roman"
    para.paragraph_format.space_after = Pt(after)
    if align:
        para.alignment = align
    return para


def bullet(doc, text):
    para = doc.add_paragraph(style="List Bullet")
    run = para.add_run(text)
    run.font.size, run.font.name = Pt(12), "Times New Roman"
    para.paragraph_format.space_after = Pt(4)
    return para


# ------------------------------------------------------------------ highlights (separate editable file)
doc = new_doc()
p(doc, "Highlights", bold=True, size=14)
p(doc, TITLE, italic=True, after=12)
for h in HIGHLIGHTS:
    bullet(doc, h)
doc.save(OUT / "03_Highlights.docx")

# ------------------------------------------------------------------ title page (the items the guide lists)
doc = new_doc()
p(doc, TITLE, bold=True, size=14, after=14, align=WD_ALIGN_PARAGRAPH.CENTER)
p(doc, "[Given name Family name]ᵃ·*, [Given name Family name]ᵇ", align=WD_ALIGN_PARAGRAPH.CENTER)
p(doc, "ᵃ [Department, University, full postal address, City, Postcode, Country]", size=11, after=2,
  align=WD_ALIGN_PARAGRAPH.CENTER)
p(doc, "ᵇ [Department, University, full postal address, City, Postcode, Country]", size=11, after=12,
  align=WD_ALIGN_PARAGRAPH.CENTER)
p(doc, "**E-mail addresses:** [e-mail of author 1]; [e-mail of author 2]")
p(doc, "**ORCID:** [author 1: 0000-0000-0000-0000]; [author 2: 0000-0000-0000-0000]")
p(doc, "***Corresponding author:** [Name], [full postal address], [e-mail address]. The corresponding author handles "
       "correspondence at all stages of refereeing, publication and post-publication.")
p(doc, "**Present/permanent address:** [only if an author has moved since the work was done; otherwise delete this line]")
p(doc, f"**Article type:** research paper (technical paper).  **Abstract:** {ABSTRACT_WORDS} words.  **Main text:** about "
       f"{BODY_WORDS:,} words, {N_TAB} tables, {N_FIG} figures.")
p(doc, f"**Keywords:** {KEYWORDS}")
p(doc, "Note for the authors (delete before submission): give the names exactly as they should be published, mark each "
       "affiliation with a lower-case superscript letter, and check that every listed author meets all authorship criteria "
       "of the journal and has approved this version. The declarations (CRediT, competing interest, funding, data "
       "availability, use of generative AI, acknowledgements) are sections of the manuscript itself.", italic=True, size=10)
doc.save(OUT / "02_Title_Page.docx")

# ------------------------------------------------------------------ author biographies (required by the journal)
doc = new_doc()
p(doc, "Author biographies (Vitae)", bold=True, size=14)
p(doc, TITLE, italic=True, after=12)
p(doc, "Note for the authors (delete before submission): the journal asks for a biography of at most 100 words for each "
       "author and a passport-type photograph of each author, supplied as a separate figure file (for example "
       "Photo_FirstAuthor.jpg).", italic=True, size=10)
for who in ("[First author: Given name Family name]", "[Second author: Given name Family name]"):
    p(doc, who, bold=True, after=2)
    p(doc, "[Biography of at most 100 words: current position and affiliation, degrees with institution and year, "
           "research interests.]")
    p(doc, "Photograph file: [file name]", size=11, after=12)
doc.save(OUT / "07_Author_Biographies.docx")

# ------------------------------------------------------------------ cover letter
doc = new_doc()
p(doc, "[Date]")
p(doc, "The Editors-in-Chief\nApplied Soft Computing")
p(doc, "Dear Editors,")
p(doc, f"We submit the manuscript “{TITLE}” for consideration as a research paper in Applied Soft Computing.")
p(doc, "Fusing several yes/no indicators into one graded “fuzzy multi-valued” score, and passing that score to classical and "
       "quantum classifiers, has recently been proposed with striking reported gains (accuracy from 0.65 to 0.99; Array 32 (2026) "
       "101502). The approach joins two soft-computing areas — fuzzy aggregation and hybrid quantum–classical learning — and is "
       "applied to real problems in education and medicine. We therefore examined it in depth. The manuscript makes three "
       "contributions:")
bullet(doc, "Theory. Count-based fusion is the Choquet integral with respect to a symmetric capacity, that is, an ordered weighted "
            "average; the published rules are the OWA with weights (¼, ½, ¼) and the arithmetic mean. Symmetry imposes equal "
            "Shapley importance, and no fusion rule can add information about the outcome.")
bullet(doc, f"Re-evaluation. The data behind the published results derive from a public file in which seven columns are recodings of "
            f"different variables of the UCI source. Under every reading of the undefined target, fusion changes hold-out accuracy by "
            f"{v['rep.gain_min']} to {v['rep.gain_max']}, and the reported 0.99 exceeds the highest accuracy attainable from the fused "
            f"features ({v['rep.ceiling_max_fused3v']}).")
bullet(doc, f"Evaluation. We learn capacities from data within a nested hierarchy (symmetric, additive, 2-additive, general) and "
            f"evaluate them with tuned classical baselines and simulated quantum kernels on five datasets under nested "
            f"cross-validation, and on {v['ou.n']} Open University registrations under a plan fixed in advance.")
p(doc, "The main empirical result is negative: count-based fusion never improved on the raw indicators, interactions and quantum "
       "kernels brought no detectable benefit, and learned capacities matched logistic regression. We believe this is useful to "
       "the journal’s readers, because it prevents the reuse of a method whose supporting evidence does not hold, shows what a "
       "principled alternative delivers, and offers simple checks (data provenance, baseline, attainable accuracy, duplicates) "
       "for soft-computing studies on small tabular data.")
p(doc, "All data are public. The complete code, all intermediate results and the scripts that fill every number of the article "
       "from those results are deposited at [repository name, DOI and link], so that the study can be reproduced in full.")
p(doc, "[State here whether you contacted the authors of the re-evaluated article, and their reply. If you have not contacted "
       "them, delete this paragraph.]")
p(doc, "The manuscript is original, has not been published and is not under consideration elsewhere; all authors have approved "
       "it and agree with its submission. The authors have no competing interests to declare. [Confirm.] A generative AI tool was "
       "used for code development, data analysis and drafting; this is described in Section 6.3 and in the declaration preceding "
       "the references, in line with the publisher’s policy. [Keep this sentence only if it matches the final declaration.]")
p(doc, "Suggested reviewers [optional; no conflict of interest with any author]: [Name, affiliation, e-mail — expertise in "
       "aggregation functions and the Choquet integral]; [Name, affiliation, e-mail — benchmarking of quantum machine learning]; "
       "[Name, affiliation, e-mail — educational data mining].")
p(doc, "Yours sincerely,")
p(doc, "[Corresponding author name]\n[Affiliation]\n[E-mail address]")
doc.save(OUT / "01_Cover_Letter.docx")

# ------------------------------------------------------------------ manuscript, figures, LaTeX version
shutil.copy2(PAPER / "manuscript.docx", OUT / "04_Manuscript.docx")
figs = OUT / "05_Figures"
(figs / "png_300dpi").mkdir(parents=True, exist_ok=True)
for old in list(figs.glob("fig*.*")) + list(figs.glob("Figure_*.*")):
    old.unlink()
for k, f in enumerate(sorted((PAPER / "figures").glob("fig*.pdf")), start=1):
    assert f.name.startswith(f"fig{k}_"), f.name
    shutil.copy2(f, figs / f"Figure_{k}.pdf")                                   # vector, fonts embedded
    shutil.copy2(f.with_suffix(".png"), figs / "png_300dpi" / f"Figure_{k}.png")
assert k == N_FIG, (k, N_FIG)

latex = PAPER / "latex"
has_latex = (latex / "manuscript.tex").exists()
if has_latex:
    dst = OUT / "06_LaTeX_version"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(latex, dst, ignore=shutil.ignore_patterns("*.log", "*.abs", "*.aux", "*.blg", "*.out"))

# ------------------------------------------------------------------ archive for the data repository
data_dir = OUT / "08_Research_Data"
data_dir.mkdir(exist_ok=True)
archive = data_dir / "choquet_fusion_code_and_results.zip"
INCLUDE = ["README.md", "requirements.txt", "src", "scripts", "results", "paper/sections", "paper/figures",
           "paper/references.bib", "paper/values.json", "paper/manuscript.md", "paper/elsevier-with-titles.csl",
           "data/raw/download_log.json"]
n_files = 0
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for item in INCLUDE:
        src = ROOT / item
        if not src.exists():
            continue
        for f in ([src] if src.is_file() else sorted(src.rglob("*"))):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".bak"):
                z.write(f, f.relative_to(ROOT).as_posix())
                n_files += 1

# ------------------------------------------------------------------ list of contents
(OUT / "README.txt").write_text(f"""Submission package - Applied Soft Computing (Elsevier)
Title: {TITLE}

Files
  01_Cover_Letter.docx        cover letter
  02_Title_Page.docx          title page: title, authors, affiliations, corresponding author
  03_Highlights.docx          {len(HIGHLIGHTS)} highlights, each at most 85 characters
  04_Manuscript.docx          manuscript (Word, single column); abstract {ABSTRACT_WORDS} words, {N_TAB} tables, {N_FIG} figures
  05_Figures/                 Figure_1.pdf ... Figure_{N_FIG}.pdf (vector, Arial embedded); png_300dpi/ holds bitmap copies
  06_LaTeX_version/           the same manuscript in Elsevier's CAS class: manuscript.tex, cas-sc.cls, cas-common.sty,
                              thumbnails/, Figure_1..{N_FIG}.pdf, references.bib and the compiled manuscript.pdf
  07_Author_Biographies.docx  biography (max. 100 words) and photograph of each author
  08_Research_Data/           choquet_fusion_code_and_results.zip ({n_files} files): code, results and manuscript sources,
                              to be deposited in a data repository (the public datasets are fetched by the download script)

Submit EITHER the Word version (04 + 05) OR the LaTeX version (06), not both.

Still to be supplied by the authors
  * every item in [square brackets], including the notes marked [AUTHORS: ...] in the manuscript
  * the graphical abstract (required by the journal; must be the authors' own work, not made with a generative AI tool)
  * the declaration-of-interest file produced by Elsevier's declarations tool
  * the repository link/DOI for 08_Research_Data, to be inserted in the "Data availability" section
  * photographs of the authors
""", encoding="utf-8")

print(f"abstract {ABSTRACT_WORDS} words; keywords: {KEYWORDS}")
print("highlights (characters):", [len(h) for h in HIGHLIGHTS])
print(f"research-data archive: {n_files} files, {archive.stat().st_size / 1e6:.1f} MB; LaTeX version included: {has_latex}")
print("package written to", OUT)
for f in sorted(OUT.rglob("*")):
    if f.is_file() and "thumbnails" not in f.parts:
        print("  ", f.relative_to(OUT), f"({f.stat().st_size / 1e3:,.0f} kB)")
