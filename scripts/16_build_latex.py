"""Typeset the manuscript with Elsevier's CAS single-column class (cas-sc), as used for Applied Soft Computing.

Input : paper/manuscript.md (written by 12_build_manuscript.py, every number already filled in),
        paper/references.bib, paper/figures/fig*.pdf, els-cas-templates/ (the bundle downloaded from Elsevier).
Output: paper/latex/ - a self-contained folder: manuscript.tex, cas-sc.cls, cas-common.sty, thumbnails/, Figure_1..5.pdf,
        references.bib and, when a TeX engine is available, manuscript.pdf.

The .tex file contains only ASCII characters, so that it compiles identically with pdfLaTeX (Elsevier's submission
system) and XeLaTeX.  The reference list is produced with BibTeX (elsarticle-num, numbered in order of citation), the
dataset references receive the "[dataset]" label the journal asks for, and the list is then embedded in the .tex file.

Numbers of sections, equations, tables and figures quoted in the running text are literal; the script checks that the
automatic LaTeX numbering reproduces them.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = PAPER / "latex"
CAS = ROOT / "els-cas-templates" / "els-cas-templates"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asoc_common import CREDIT_ROLES, SHORT_TITLE, highlights  # noqa: E402

FLOAT, SNIP = "FLOATBLOCKX", "SNIPMARKX"
TABLE_FONT = {}                         # table number -> font size command, where the automatic choice is not suitable

# ------------------------------------------------------------------------------------------- characters
ACCENTS = {"é": r"\'e", "É": r"\'E", "è": r"\`e", "á": r"\'a", "ó": r"\'o", "í": r"\'{\i}", "ú": r"\'u", "ö": r"\"o",
           "Ö": r"\"O", "ü": r"\"u", "Ü": r"\"U", "ä": r"\"a", "ı": r"\i{}", "İ": r"\.I", "ş": r"\c{s}", "Ş": r"\c{S}",
           "ğ": r"\u{g}", "Ğ": r"\u{G}", "ç": r"\c{c}", "Ç": r"\c{C}", "š": r"\v{s}", "Š": r"\v{S}", "č": r"\v{c}",
           "ž": r"\v{z}", "ć": r"\'c", "ñ": r"\~n", "ø": r"\o{}", "å": r"\aa{}", "ł": r"\l{}", "ß": r"\ss{}", "ã": r"\~a",
           "ê": r"\^e", "ô": r"\^o", "ï": r"\"{\i}", "ë": r"\"e", "ě": r"\v{e}", "ń": r"\'n", "ř": r"\v{r}", "ý": r"\'y",
           "ů": r"\r{u}", "ő": r"\H{o}", "ű": r"\H{u}", "ą": r"\k{a}", "ę": r"\k{e}", "ż": r"\.z", "ś": r"\'s", "ț": r"\c{t}",
           "ă": r"\u{a}", "â": r"\^a", "î": r"\^{\i}", "à": r"\`a", "ù": r"\`u", "ò": r"\`o", "ì": r"\`{\i}"}
SYMBOLS = {"\u2013": "--", "\u2014": "---", "\u2018": "`", "\u2019": "'", "\u201c": "``", "\u201d": "''", "\u00a0": "~",
           "\u2026": r"\ldots{}", "\u00d7": r"\ensuremath{\times}", "\u00b1": r"\ensuremath{\pm}",
           "\u2212": r"\ensuremath{-}", "\u2264": r"\ensuremath{\le}", "\u2265": r"\ensuremath{\ge}",
           "\u2248": r"\ensuremath{\approx}", "\u00bc": r"\ensuremath{\tfrac14}", "\u00bd": r"\ensuremath{\tfrac12}",
           "\u00be": r"\ensuremath{\tfrac34}", "\u2192": r"\ensuremath{\rightarrow}", "\u00b7": r"\ensuremath{\cdot}",
           "\u03c4": r"\ensuremath{\tau}", "\u03c1": r"\ensuremath{\rho}", "\u03c6": r"\ensuremath{\varphi}",
           "\u03bc": r"\ensuremath{\mu}", "\u03b3": r"\ensuremath{\gamma}", "\u03bb": r"\ensuremath{\lambda}",
           "\u03c0": r"\ensuremath{\pi}", "\u2208": r"\ensuremath{\in}", "\u2227": r"\ensuremath{\wedge}",
           "\u2228": r"\ensuremath{\vee}", "\u00b0": r"\ensuremath{^\circ}", "\u2032": r"\ensuremath{'}"}


def ascii_tex(s: str, bib: bool = False) -> str:
    """Replace every non-ASCII character by a LaTeX command; fail on characters that are not mapped."""
    for ch, rep in ACCENTS.items():
        s = s.replace(ch, "{" + rep + "}" if bib else rep)
    for ch, rep in SYMBOLS.items():
        s = s.replace(ch, rep)
    left = sorted({c for c in s if ord(c) > 126})
    if left:
        raise SystemExit("characters without a LaTeX replacement: " + " ".join(f"{c!r} U+{ord(c):04X}" for c in left))
    return s


# ------------------------------------------------------------------------------------------- pandoc
def pandoc_latex(md: str) -> str:
    args = [pypandoc.get_pandoc_path(), "-f", "markdown+tex_math_dollars+pipe_tables-implicit_figures-auto_identifiers",
            "-t", "latex", "--natbib", "--wrap=none"]
    res = subprocess.run(args, input=md, capture_output=True, text=True, encoding="utf-8")
    if res.returncode:
        raise SystemExit(res.stderr)
    if res.stderr.strip():
        print("pandoc:", res.stderr.strip())
    return res.stdout


# ------------------------------------------------------------------------------------------- pipe tables
def split_row(line: str) -> list[str]:
    """Split a pipe-table row on the bars that are outside inline math and code spans."""
    cells, cur, math, code, i = [], "", False, False, 0
    line = line.strip()
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            cur += line[i:i + 2]
            i += 2
            continue
        if c == "`" and not math:
            code = not code
        elif c == "$" and not code:
            math = not math
        if c == "|" and not math and not code:
            cells.append(cur.strip())
            cur = ""
        else:
            cur += c
        i += 1
    cells.append(cur.strip())
    assert cells[0] == "" and cells[-1] == "", line
    return cells[1:-1]


def parse_pipe(lines: list[str]) -> dict:
    header, sep, rows = split_row(lines[0]), split_row(lines[1]), [split_row(ln) for ln in lines[2:]]
    assert all(len(r) == len(header) for r in rows), lines[0]
    aligns = ["r" if s.endswith(":") and not s.startswith(":") else "l" for s in sep]
    widths = [s.count("-") for s in sep]
    return {"header": header, "aligns": aligns, "widths": widths, "rows": rows}


def extract_floats(body: str):
    """Replace tables and figures by placeholders; return the new text and the list of floats."""
    lines, out, floats, i = body.split("\n"), [], [], 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"\*\*Table (\d+)\.\*\* (.*)$", ln)
        if m:
            j, tabs = i + 1, []
            while True:
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and lines[j].startswith("|"):
                    k = j
                    while k < len(lines) and lines[k].startswith("|"):
                        k += 1
                    tabs.append(parse_pipe(lines[j:k]))
                    j = k
                else:
                    break
            assert tabs, ln[:60]
            floats.append({"kind": "table", "num": int(m.group(1)), "caption": m.group(2), "tabs": tabs})
            out += ["", f"{FLOAT}{len(floats) - 1:04d}", ""]
            i = j
            continue
        if ln.startswith("|"):
            k = i
            while k < len(lines) and lines[k].startswith("|"):
                k += 1
            floats.append({"kind": "inline", "tabs": [parse_pipe(lines[i:k])]})
            out += ["", f"{FLOAT}{len(floats) - 1:04d}", ""]
            i = k
            continue
        m = re.match(r"!\[\*\*Figure (\d+)\.\*\* (.*)\]\((figures/[^)]+)\)\{[^}]*\}\s*$", ln)
        if m:
            floats.append({"kind": "figure", "num": int(m.group(1)), "caption": m.group(2), "path": m.group(3)})
            out += ["", f"{FLOAT}{len(floats) - 1:04d}", ""]
            i += 1
            continue
        assert not ln.startswith("!["), ln[:80]
        out.append(ln)
        i += 1
    for kind in ("table", "figure"):                 # literal numbers in the text must equal the automatic numbering
        nums = [f["num"] for f in floats if f["kind"] == kind]
        assert nums == list(range(1, len(nums) + 1)), (kind, nums)
    return "\n".join(out), floats


def fix_headings(body: str) -> str:
    """Drop the typed section numbers (LaTeX numbers the sections) after checking that both numberings agree."""
    out, sec, sub = [], 0, 0
    for ln in body.split("\n"):
        m = re.match(r"(#{1,2}) (\d+(?:\.\d+)?)\.? (.*)$", ln)
        if m:
            if m.group(1) == "#":
                sec, sub = sec + 1, 0
                expected = str(sec)
            else:
                sub += 1
                expected = f"{sec}.{sub}"
            assert m.group(2) == expected, (ln, expected)
            ln = f"{m.group(1)} {m.group(3)}"
        elif ln.startswith("#"):
            assert re.match(r"# [A-Z]", ln), ln
            ln += " {-}"
        out.append(ln)
    return "\n".join(out)


NUMERIC = re.compile(r"^[\d\s.,+\-*/:%<>=()\[\]\u2212\u2013\u00b1\u00d7\\]+$")


def cell_tex(tex: str, source: str) -> str:
    """A cell without letters (a number, an interval, 'mean ± sd') must not be broken across lines."""
    return tex.replace(" ", "~") if NUMERIC.match(source) else tex


def tabular_tex(tab: dict, cells: list[list[str]], natural: bool, font: str) -> str:
    n = len(tab["header"])
    if natural:
        spec = "@{}" + "".join(tab["aligns"]) + "@{}"
    else:
        total = sum(tab["widths"])
        spec = "@{}" + "".join(
            ">{\\%s\\arraybackslash}p{%.4f\\dimexpr\\linewidth-%d\\tabcolsep\\relax}"
            % ("raggedright" if a == "l" else "raggedleft", w / total, 2 * (n - 1))
            for a, w in zip(tab["aligns"], tab["widths"])) + "@{}"
    rows = [" & ".join(r) + r" \\" for r in cells]
    return "\n".join([f"{{{font}\\setlength{{\\tabcolsep}}{{3pt}}%", f"\\begin{{tabular}}{{{spec}}}", r"\toprule", rows[0],
                      r"\midrule", *rows[1:], r"\bottomrule", r"\end{tabular}}"])


def build() -> tuple[str, dict]:
    ms = (PAPER / "manuscript.md").read_text(encoding="utf-8")
    v = json.loads((PAPER / "values.json").read_text(encoding="utf-8"))
    title = re.search(r'^title: "(.*)"$', ms, flags=re.M).group(1)
    abstract = ms.split("**Abstract**", 1)[1].split("**Keywords:**", 1)[0].strip()
    keywords = [k.strip() for k in ms.split("**Keywords:**", 1)[1].split("\n", 1)[0].split(";")]
    n_words = len(abstract.replace("*", "").split())
    assert n_words <= 250, f"abstract has {n_words} words"
    assert 1 <= len(keywords) <= 7, keywords
    body = "# 1. Introduction" + ms.split("# 1. Introduction", 1)[1]
    body = body.split("\n# References", 1)[0]
    # the CRediT statement is printed by the class from the \credit{} entries of the authors
    credit = re.search(r"\n# CRediT authorship contribution statement\n.*?(?=\n# )", body, flags=re.S)
    assert credit, "CRediT section not found"
    body = body.replace(credit.group(0), "\n\nPRINTCREDITSMARK\n")
    body, floats = extract_floats(body)
    body = fix_headings(body)

    # every caption and table cell goes through pandoc together with the body, so that all text is converted alike
    snippets = [title, abstract] + highlights(v)
    for f in floats:
        if f["kind"] != "inline":
            f["cap_id"] = len(snippets)
            snippets.append(f["caption"])
        for tab in f.get("tabs", []):
            tab["ids"] = []
            for row in [tab["header"]] + tab["rows"]:
                tab["ids"].append(list(range(len(snippets), len(snippets) + len(row))))
                snippets += row
    md = body + "".join(f"\n\n{SNIP}{k:05d}\n\n{s}\n" for k, s in enumerate(snippets)) + f"\n\n{SNIP}{len(snippets):05d}\n"
    tex = ascii_tex(pandoc_latex(md))
    pieces = re.split(SNIP + r"\d{5}", tex)
    assert len(pieces) == len(snippets) + 2, (len(pieces), len(snippets))
    body_tex, snip = pieces[0], [p.strip() for p in pieces[1:-1]]
    assert all("\n\n" not in s for s in snip), [s for s in snip if "\n\n" in s][:3]

    # ---- floats
    def float_tex(f: dict) -> str:
        if f["kind"] == "figure":
            src = PAPER / f["path"]
            pdf = src.with_suffix(".pdf")
            assert pdf.exists(), pdf
            shutil.copy2(pdf, OUT / f"Figure_{f['num']}.pdf")
            width = "0.92\\linewidth" if f["num"] == 1 else "\\linewidth"
            return "\n".join([r"\begin{figure}[pos=htbp,align=\centering]", r"\centering",
                              f"\\includegraphics[width={width}]{{Figure_{f['num']}.pdf}}",
                              f"\\caption{{{snip[f['cap_id']]}}}\\label{{fig:{f['num']}}}", r"\end{figure}"])
        blocks = []
        for tab in f["tabs"]:
            cells = [[cell_tex(snip[k], src) for k, src in zip(ids, row)]
                     for ids, row in zip(tab["ids"], [tab["header"]] + tab["rows"])]
            if f["kind"] == "inline":
                return "\n".join([r"\begin{center}", tabular_tex(tab, cells, True, "\\small"), r"\end{center}"])
            font = TABLE_FONT.get(f["num"], "\\footnotesize" if sum(tab["widths"]) <= 100 else "\\scriptsize")
            blocks.append(tabular_tex(tab, cells, False, font))
        return "\n".join([r"\begin{table}[pos=htbp]", f"\\caption{{{snip[f['cap_id']]}}}\\label{{tab:{f['num']}}}",
                          "\n\\par\\vspace{6pt}\n".join(blocks), r"\end{table}"])

    for k, f in enumerate(floats):
        mark = f"{FLOAT}{k:04d}"
        assert body_tex.count(mark) == 1, mark
        body_tex = body_tex.replace(mark, float_tex(f))

    # ---- numbered equations: "... \qquad (n)" inside a display becomes an equation environment
    eq_numbers = []

    def equation(m):
        eq_numbers.append(int(m.group(2)))
        return "\\begin{equation}\\label{eq:%s}\n%s\n\\end{equation}" % (m.group(2), m.group(1).strip())

    body_tex = re.sub(r"\\\[((?:(?!\\\]).)*?)\\qquad\s*\((\d+)\)\s*\\\]", equation, body_tex, flags=re.S)
    assert eq_numbers == list(range(1, len(eq_numbers) + 1)), eq_numbers
    assert "PRINTCREDITSMARK" in body_tex
    body_tex = body_tex.replace("PRINTCREDITSMARK", "\\printcredits")
    body_tex = re.sub(r"\n{3,}", "\n\n", body_tex)

    hl = "\n".join(f"\\item {h}" for h in snip[2:2 + len(highlights(v))])
    front = {"title": snip[0], "abstract": snip[1], "highlights": hl, "keywords": " \\sep ".join(ascii_tex(k) for k in keywords),
             "short": SHORT_TITLE, "roles": ascii_tex(CREDIT_ROLES).replace("&", "\\&")}
    info = {"abstract_words": n_words, "tables": sum(f["kind"] == "table" for f in floats),
            "figures": sum(f["kind"] == "figure" for f in floats), "equations": len(eq_numbers)}
    return TEMPLATE % {**front, "body": body_tex.strip()}, info


TEMPLATE = r"""%% Manuscript for Applied Soft Computing, typeset with Elsevier's CAS single-column class (cas-sc.cls, bundle v2.4).
%% Generated by scripts/16_build_latex.py from paper/manuscript.md - edit the sources and rebuild rather than this file,
%% except for the items marked "AUTHORS" below, which only the authors can supply.
\documentclass[a4paper,fleqn]{cas-sc}

\usepackage[numbers,sort&compress]{natbib}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}

\begin{document}
\let\WriteBookmarks\relax
\def\floatpagepagefraction{1}
\def\textpagefraction{.001}

\shorttitle{%(short)s}
%% AUTHORS: short author list for the running head, e.g. "A. Surname et~al."
\shortauthors{First Author et~al.}

\title[mode=title]{%(title)s}

%% ------------------------------------------------------------------------------------------------------------------
%% AUTHORS: replace every entry of this block.  Copy the \author ... \affiliation group for further authors.
%% CRediT roles to choose from (list only what each author actually did):
%%   %(roles)s
\author[1]{First Author}[orcid=0000-0000-0000-0000]
\cormark[1]
\ead{first.author@example.org}
\credit{[AUTHORS: roles of the first author]}
\affiliation[1]{organization={Department, University},
                addressline={Street and number},
                city={City},
                postcode={Postcode},
                country={Country}}

\author[2]{Second Author}
\ead{second.author@example.org}
\credit{[AUTHORS: roles of the second author]}
\affiliation[2]{organization={Department, University},
                addressline={Street and number},
                city={City},
                postcode={Postcode},
                country={Country}}

\cortext[cor1]{Corresponding author}
%% ------------------------------------------------------------------------------------------------------------------

\begin{abstract}
%(abstract)s
\end{abstract}

%% AUTHORS: a graphical abstract is mandatory for this journal.  It must be your own work (the publisher does not allow
%% general-purpose generative AI tools for it).  Save it as graphical_abstract.pdf (landscape, at least 1328 pixels
%% wide, readable at 13 cm) in this folder and remove the comment signs:
%%\begin{graphicalabstract}
%%\includegraphics[width=\linewidth]{graphical_abstract.pdf}
%%\end{graphicalabstract}

\begin{highlights}
%(highlights)s
\end{highlights}

\begin{keywords}
%(keywords)s
\end{keywords}

\maketitle

%(body)s

BIBLIOGRAPHYMARK

%% AUTHORS: the journal asks for a biography of at most 100 words and a passport-type photograph of every author.
%% Put the photograph in this folder and give its file name in the braces, e.g. \bio{photo_first_author}.
\bio{}
\textbf{First Author} [AUTHORS: biography of at most 100 words.]
\endbio

\bio{}
\textbf{Second Author} [AUTHORS: biography of at most 100 words.]
\endbio

\end{document}
"""

BIB_BY_BIBTEX = "\\bibliographystyle{elsarticle-num}\n\\bibliography{references}"


def find_tectonic() -> str | None:
    cands = [os.environ.get("TECTONIC"), shutil.which("tectonic"),
             str(Path.home() / ".conda" / "envs" / "textools" / "Library" / "bin" / "tectonic.exe")]
    return next((c for c in cands if c and Path(c).exists()), None)


def compile_tex(engine: str, keep: bool) -> str:
    args = [engine, "-X", "compile", "manuscript.tex", "--keep-logs"] + (["--keep-intermediates"] if keep else [])
    res = subprocess.run(args, cwd=OUT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = res.stdout + res.stderr
    if res.returncode:
        print(log[-6000:])
        raise SystemExit("LaTeX compilation failed")
    return log


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name in ("cas-sc.cls", "cas-common.sty"):
        shutil.copy2(CAS / name, OUT / name)
    shutil.copytree(CAS / "thumbnails", OUT / "thumbnails", dirs_exist_ok=True)
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    (OUT / "references.bib").write_text(ascii_tex(bib, bib=True), encoding="ascii")
    datasets = [re.match(r"@\w+\{([^,]+),", e).group(1) for e in re.split(r"\n(?=@)", bib) if "keywords = {dataset}" in e]

    tex, info = build()
    assert all(ord(c) < 127 for c in tex)
    assert tex.count("BIBLIOGRAPHYMARK") == 1
    (OUT / "manuscript.tex").write_text(tex.replace("BIBLIOGRAPHYMARK", BIB_BY_BIBTEX), encoding="ascii", newline="\n")
    print(f"manuscript.tex written: abstract {info['abstract_words']} words, {info['tables']} tables, "
          f"{info['figures']} figures, {info['equations']} numbered equations")

    engine = find_tectonic()
    if not engine:
        print("no TeX engine found (set TECTONIC=...): manuscript.tex uses BibTeX and was not compiled")
        return
    compile_tex(engine, keep=True)                               # first pass: BibTeX writes manuscript.bbl
    bbl = (OUT / "manuscript.bbl").read_text(encoding="utf-8")
    bbl = bbl.replace("http://dx.doi.org/", "https://doi.org/")
    # the style glues the note of an article to the journal name: "KaggleAccessed <date> (<year>)"
    bbl, k = re.subn(r"\{Kaggle\}Accessed\s+(\d+)\s+(\w+)\s+(\d{4})\s+\((\d{4})\)\.",
                     r"{Kaggle} (\4), accessed \1 \2 \3.", bbl)
    assert "Accessed" not in bbl, "an access note is still glued to a journal name"
    labelled = 0
    for key in datasets:                                         # label the dataset references that are cited
        pat = re.compile(r"(\\bibitem(?:\[[^\]]*\])?\{%s\}\s*\n)" % re.escape(key))
        bbl, k = pat.subn(lambda m: m.group(1) + "[dataset] ", bbl)
        labelled += k
    n_refs = len(re.findall(r"\\bibitem", bbl))
    final = tex.replace("BIBLIOGRAPHYMARK",
                        "%% Reference list produced by BibTeX (elsarticle-num) from references.bib; dataset references "
                        "are labelled.\n" + bbl.strip())
    (OUT / "manuscript.tex").write_text(final, encoding="ascii", newline="\n")
    log = compile_tex(engine, keep=False)                        # final pass with the embedded reference list
    for pattern in ("*.aux", "*.bbl", "*.blg", "*.out", "*.xdv", "*.run.xml", "*.spl"):
        for f in OUT.glob(pattern):
            f.unlink()
    warnings = [ln for ln in log.splitlines() if re.search(r"undefined|Overfull|multiply|Missing|Citation", ln)]
    print(f"compiled with {Path(engine).name}: {n_refs} references ({labelled} labelled [dataset]); "
          f"{len(warnings)} warnings of interest")
    for w in warnings[:40]:
        print("   ", w[:200])


if __name__ == "__main__":
    main()
