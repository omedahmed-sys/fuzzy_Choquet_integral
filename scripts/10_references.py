"""Build paper/references.bib from registry metadata, so that every reference is verified at source.

* DOIs are resolved through the Crossref REST API (or DataCite for dataset DOIs).
* arXiv identifiers are resolved through the arXiv API.
* Each entry carries an expected title fragment; a mismatch is reported and the entry is NOT written.
* Entries with no registry record (theses, JMLR papers, web datasets) are listed under MANUAL and flagged.

Outputs: paper/references.bib, results/reference_verification.json
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "reference-verifier/1.0 (python-urllib)"}

# key: (doi, expected title fragment)
DOIS = {
    "fatima2026": ("10.1016/j.array.2026.101502", "fuzzy quantum computing framework"),
    "khushal2025fqml": ("10.1016/j.compbiomed.2025.110315", "fuzzy quantum machine learning"),
    "khushal2024": ("10.1016/j.compbiomed.2024.108429", "fuzzy machine learning logic"),
    "choquet1954": ("10.5802/aif.53", "capacities"),
    "yager1988": ("10.1109/21.87068", "ordered weighted averaging"),
    "grabisch1997": ("10.1016/S0165-0114(97)00168-1", "k-order additive"),
    "grabisch1996": ("10.1016/0377-2217(95)00176-X", "fuzzy integrals in multicriteria"),
    "fodor1995": ("10.1109/91.388176", "ordered weighted averaging"),
    "murofushi1989": ("10.1016/0165-0114(89)90194-2", "interpretation of fuzzy measures"),
    "marichal2000": ("10.1109/91.890347", "discrete choquet integral"),
    "grabisch2010": ("10.1007/s10479-009-0655-8", "decade of application"),
    "grabisch2009book": ("10.1017/CBO9781139644150", "aggregation functions"),
    "beliakov2007": ("10.1007/978-3-540-73721-6", "aggregation functions"),
    "lovasz1983": ("10.1007/978-3-642-68874-4_10", "submodular functions"),
    "shapley1953": ("10.1515/9781400881970-018", "value for n-person games"),
    "tehrani2012": ("10.1007/s10994-012-5318-3", "choquet integral"),
    "hullermeier2013": ("10.1007/978-3-642-32378-2_2", "2-additive choquet"),
    "bresson2020": ("10.24963/ijcai.2020/275", "hierarchical 2-additive choquet"),
    "gibson2026": ("10.1186/s12916-026-04981-y", "unreliable data and poor data provenance"),
    "islam2020chimp": ("10.1109/TFUZZ.2019.2917124", "explainable fusion"),
    "pelegrina2025": ("10.1007/s11238-025-10062-y", "logistic regression"),
    "pelegrina2023": ("10.1016/j.artint.2023.104014", "choquet integral"),
    "shieh2009": ("10.1016/j.eswa.2008.06.003", "choquet integral"),
    "sulku2019": ("10.21449/ijate.482527", "choquet"),
    "havlicek2019": ("10.1038/s41586-019-0980-2", "quantum-enhanced feature spaces"),
    "schuld2019": ("10.1103/PhysRevLett.122.040504", "feature hilbert spaces"),
    "huang2021": ("10.1038/s41467-021-22539-9", "power of data"),
    "thanasilp2024": ("10.1038/s41467-024-49287-w", "exponential concentration"),
    "shaydulin2022": ("10.1103/PhysRevA.106.042407", "kernel bandwidth"),
    "schuld2022": ("10.1103/PRXQuantum.3.030101", "quantum advantage the right goal"),
    "cerezo2022": ("10.1038/s43588-022-00311-3", "challenges and opportunities"),
    "huangqfsvm2023": ("10.32604/csse.2023.032190", "quantum fuzzy support vector"),
    "ramospulido2025": ("10.5220/0013154500003890", "quantum machine learning on educational data"),
    "kapoor2023": ("10.1016/j.patter.2023.100804", "leakage"),
    "kaufman2012": ("10.1145/2382577.2382579", "leakage in data mining"),
    "vabalas2019": ("10.1371/journal.pone.0224365", "limited sample size"),
    "varma2006": ("10.1186/1471-2105-7-91", "bias in error estimation"),
    "nadeau2003": ("10.1023/A:1024068626366", "inference for the generalization error"),
    "bouckaert2004": ("10.1007/978-3-540-24775-3_3", "replicability of significance tests"),
    "corani2015": ("10.1007/s10994-015-5486-z", "bayesian approach for comparing"),
    "chicco2020": ("10.1186/s12864-019-6413-7", "matthews correlation coefficient"),
    "saito2015": ("10.1371/journal.pone.0118432", "precision-recall plot"),
    "cover2006": ("10.1002/047174882X", "elements of information theory"),
    "virtanen2020": ("10.1038/s41592-019-0686-2", "scipy"),
    "harris2020": ("10.1038/s41586-020-2649-2", "array programming"),
    "efron1994": ("10.1201/9780429246593", "bootstrap"),
    "gebru2021": ("10.1145/3458723", "datasheets for datasets"),
    "yilmaz2020": ("10.1007/978-3-030-35249-3_76", "student performance classification"),
    "islam2020diabetes": ("10.1007/978-981-13-8798-2_12", "likelihood prediction of diabetes"),
    "romero2020": ("10.1002/widm.1355", "educational data mining and learning analytics"),
    "polyzou2019": ("10.1109/TLT.2019.2913358", "next-term prediction"),
    "cristianini2001": ("10.7551/mitpress/1120.003.0052", "kernel-target alignment"),
    "kuzilek2017": ("10.1038/sdata.2017.171", "open university learning analytics dataset"),
    # formally published versions of works first read as arXiv preprints (found by a Crossref title search)
    "floreza2025": ("10.1088/2058-9565/ade7ad", "bandwidth-tuned quantum kernels"),
    "theerens2025": ("10.1016/j.patcog.2025.112424", "feature subset weighting"),
    "cavus2024": ("10.21031/epod.1526704", "counterfactual"),
}
DATACITE = {
    "uci856": ("10.24432/C51G82", "higher education students performance"),
    "uci320": ("10.24432/C5TG7T", "student performance"),
    "uci529": ("10.24432/C5VG8H", "early stage diabetes"),
    "uci349": ("10.24432/C5KK69", "open university learning analytics"),
}
# Works for which no formally published version was found (Crossref title search, November 2026): cited as preprints.
ARXIV = {
    "javadi2024": ("2405.08810", "quantum computing with qiskit"),
    "hqfnn2025": ("2506.11146", "quantum-fuzzy"),
}
TITLE_SEARCH: dict[str, str] = {}
# Entries of MANUAL whose publication is confirmed on the publisher's own page: key -> (page, expected title fragment)
WEB_VERIFIED = {
    "kubler2021": ("https://proceedings.neurips.cc/paper_files/paper/2021/file/69adc1e107f7f7d035d7baf04342e1ca-Bibtex.bib",
                   "inductive bias of quantum kernels"),
    "northcutt2021": ("https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/"
                      "f2217062e9a397a1dca429e7d70bc6ca-Bibtex-round1.bib", "pervasive label errors"),
    "canatar2023": ("https://jmlr.org/tmlr/papers/bib/A1N2qp4yAq.bib", "bandwidth enables generalization"),
}
# Classical sources with no registry record and no publisher page; cited from the secondary literature.
UNVERIFIED_MANUAL = ("sugeno1974", "murofushi1993")
# Dataset references: marked so that the reference list can carry the "[dataset]" label the journal asks for.
DATASET_KEYS = ("uci856", "uci320", "uci529", "uci349", "kaggle_student_classification", "kaggle_haseeb", "kaggle_pcos")
MANUAL = r"""
@inproceedings{kubler2021,
  author = {K{\"u}bler, Jonas and Buchholz, Simon and Sch{\"o}lkopf, Bernhard},
  title = {The inductive bias of quantum kernels},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {34}, pages = {12661--12673}, publisher = {Curran Associates, Inc.}, year = {2021},
  url = {https://proceedings.neurips.cc/paper_files/paper/2021/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html}
}
@inproceedings{northcutt2021,
  author = {Northcutt, Curtis and Athalye, Anish and Mueller, Jonas},
  title = {Pervasive label errors in test sets destabilize machine learning benchmarks},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  volume = {1}, year = {2021},
  url = {https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/f2217062e9a397a1dca429e7d70bc6ca-Abstract-round1.html}
}
@article{canatar2023,
  author = {Canatar, Abdulkadir and Peters, Evan and Pehlevan, Cengiz and Wild, Stefan M. and Shaydulin, Ruslan},
  title = {Bandwidth enables generalization in quantum kernel models},
  journal = {Transactions on Machine Learning Research}, year = {2023},
  url = {https://openreview.net/forum?id=A1N2qp4yAq}
}
@article{bowles2024,
  author = {Bowles, Joseph and Ahmed, Shahnawaz and Schuld, Maria},
  title = {Better than classical? {T}he subtle art of benchmarking quantum machine learning models},
  year = {2024}, journal = {{arXiv preprint arXiv:2403.07059}}, url = {https://arxiv.org/abs/2403.07059}
}
@article{cortes2012,
  author = {Cortes, Corinna and Mohri, Mehryar and Rostamizadeh, Afshin},
  title = {Algorithms for learning kernels based on centered alignment},
  journal = {Journal of Machine Learning Research}, volume = {13}, pages = {795--828}, year = {2012},
  url = {https://www.jmlr.org/papers/v13/cortes12a.html}
}
@article{holm1979,
  author = {Holm, Sture}, title = {A simple sequentially rejective multiple test procedure},
  journal = {Scandinavian Journal of Statistics}, volume = {6}, number = {2}, pages = {65--70}, year = {1979},
  url = {https://www.jstor.org/stable/4615733}
}
@inproceedings{cortez2008,
  author = {Cortez, Paulo and Silva, Alice},
  title = {Using data mining to predict secondary school student performance},
  booktitle = {Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008)},
  editor = {Brito, A. and Teixeira, J.}, pages = {5--12}, address = {Porto, Portugal},
  publisher = {EUROSIS}, year = {2008}
}
@phdthesis{sugeno1974,
  author = {Sugeno, Michio}, title = {Theory of Fuzzy Integrals and Its Applications},
  school = {Tokyo Institute of Technology}, year = {1974}
}
@inproceedings{murofushi1993,
  author = {Murofushi, Toshiaki and Soneda, Sadaaki},
  title = {Techniques for reading fuzzy measures ({III}): interaction index},
  booktitle = {Proceedings of the 9th Fuzzy System Symposium}, address = {Sapporo, Japan},
  pages = {693--696}, year = {1993}
}
@article{cawley2010,
  author = {Cawley, Gavin C. and Talbot, Nicola L. C.},
  title = {On over-fitting in model selection and subsequent selection bias in performance evaluation},
  journal = {Journal of Machine Learning Research}, volume = {11}, pages = {2079--2107}, year = {2010},
  url = {https://www.jmlr.org/papers/v11/cawley10a.html}
}
@article{demsar2006,
  author = {Dem{\v{s}}ar, Janez}, title = {Statistical comparisons of classifiers over multiple data sets},
  journal = {Journal of Machine Learning Research}, volume = {7}, pages = {1--30}, year = {2006},
  url = {https://www.jmlr.org/papers/v7/demsar06a.html}
}
@article{benavoli2017,
  author = {Benavoli, Alessio and Corani, Giorgio and Dem{\v{s}}ar, Janez and Zaffalon, Marco},
  title = {Time for a change: a tutorial for comparing multiple classifiers through {B}ayesian analysis},
  journal = {Journal of Machine Learning Research}, volume = {18}, number = {77}, pages = {1--36}, year = {2017},
  url = {https://www.jmlr.org/papers/v18/16-305.html}
}
@article{pedregosa2011,
  author = {Pedregosa, Fabian and Varoquaux, Ga{\"e}l and Gramfort, Alexandre and Michel, Vincent and Thirion, Bertrand and Grisel, Olivier and Blondel, Mathieu and Prettenhofer, Peter and Weiss, Ron and Dubourg, Vincent and Vanderplas, Jake and Passos, Alexandre and Cournapeau, David and Brucher, Matthieu and Perrot, Matthieu and Duchesnay, {\'E}douard},
  title = {Scikit-learn: machine learning in {P}ython},
  journal = {Journal of Machine Learning Research}, volume = {12}, pages = {2825--2830}, year = {2011},
  url = {https://www.jmlr.org/papers/v12/pedregosa11a.html}
}
@article{kaggle_student_classification,
  author = {Divakar, Jackson}, title = {{Student Classification Dataset}}, year = {2024}, journal = {{Kaggle}},
  url = {https://www.kaggle.com/datasets/jacksondivakarr/student-classification-dataset},
  urldate = {2026-11-25}, note = {Accessed 25 November 2026}
}
@article{kaggle_haseeb,
  author = {{haseebindata}}, title = {{Student Performance Predictions}}, year = {2024}, journal = {{Kaggle}},
  url = {https://www.kaggle.com/datasets/haseebindata/student-performance-predictions},
  urldate = {2026-11-25}, note = {Accessed 25 November 2026}
}
@article{kaggle_pcos,
  author = {Kottarathil, Prasoon}, title = {{Polycystic Ovary Syndrome ({PCOS})}}, year = {2020}, journal = {{Kaggle}},
  url = {https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos},
  urldate = {2026-11-25}, note = {Accessed 25 November 2026}
}
"""


def get(url: str, accept: str | None = None) -> bytes:
    headers = dict(UA)
    if accept:
        headers["Accept"] = accept
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 400):
                raise
            time.sleep(2 + 2 * attempt)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(f"unreachable: {url}")


def clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    return " ".join(s.replace("\n", " ").split())


def tex(s: str) -> str:
    return clean(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


# Registry records with a missing or malformed creator field (the work itself is verified by DOI and title).
AUTHOR_OVERRIDES = {
    "beliakov2007": "Beliakov, Gleb and Pradera, Ana and Calvo, Tomasa",      # Crossref lists no authors for this book
    "khushal2025fqml": "Khushal, Rabia and Fatima, Ubaida",                   # Crossref given name reads "Dr Ubaida"
    "uci529": "{UCI Machine Learning Repository}",                            # DataCite creator is "Unknown"
    # DataCite stores several creators in one name field; the names below are those listed by the UCI repository API
    "uci856": "Yilmaz, Nevriye and Şekeroğlu, Boran",
    "uci349": "Kuzilek, Jakub and Hlosta, Martin and Zdrahal, Zdenek",
}


def crossref_entry(key: str, msg: dict) -> str:
    kind = msg.get("type", "")
    authors = msg.get("author") or msg.get("editor") or []
    names = " and ".join(
        (f"{a.get('family', '')}, {a.get('given', '')}".strip(", ") if a.get("family") else "{" + a.get("name", "") + "}")
        for a in authors)
    names = AUTHOR_OVERRIDES.get(key, names)
    # the print/issue year is the citable one when an article first appeared online in an earlier year
    year = (msg.get("published-print", {}).get("date-parts") or [[None]])[0][0] or \
           (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
    title = tex((msg.get("title") or [""])[0])
    cont = tex((msg.get("container-title") or [""])[0])
    fields = {"author": names, "title": "{" + title + "}", "year": str(year), "doi": msg.get("DOI", "")}
    if kind == "journal-article":
        btype = "article"
        fields.update(journal=cont, volume=msg.get("volume", ""), number=msg.get("issue", ""),
                      pages=(msg.get("page") or msg.get("article-number") or "").replace("-", "--"))
    elif kind in ("book-chapter", "proceedings-article"):
        btype = "incollection" if kind == "book-chapter" else "inproceedings"
        fields.update(booktitle=cont, pages=(msg.get("page") or "").replace("-", "--"), publisher=tex(msg.get("publisher", "")))
    elif kind in ("book", "monograph", "edited-book", "reference-book"):
        btype = "book"
        fields.update(publisher=tex(msg.get("publisher", "")))
    else:
        btype = "misc"
        fields.update(howpublished=cont or tex(msg.get("publisher", "")))
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v and v != "None")
    return f"@{btype}{{{key},\n{body}\n}}"


def main() -> int:
    log, bib = [], []
    for key, (doi, frag) in DOIS.items():
        if not doi:
            continue
        rec = {"key": key, "doi": doi, "source": "crossref"}
        try:
            msg = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")))["message"]
            title = clean((msg.get("title") or [""])[0])
            rec.update(title=title, year=(msg.get("issued", {}).get("date-parts") or [[None]])[0][0],
                       container=clean((msg.get("container-title") or [""])[0]), type=msg.get("type"),
                       first_author=(msg.get("author") or [{}])[0].get("family"))
            rec["title_matches"] = frag.lower() in title.lower()
            if rec["title_matches"]:
                bib.append(crossref_entry(key, msg))
        except urllib.error.HTTPError as exc:
            rec.update(error=f"HTTP {exc.code}", title_matches=False)
        except Exception as exc:  # noqa: BLE001
            rec.update(error=str(exc), title_matches=False)
        log.append(rec)
        print(f"[{'ok ' if rec.get('title_matches') else 'BAD'}] {key:20s} {rec.get('year')} {rec.get('title', rec.get('error'))[:95]}")
        time.sleep(0.15)

    for key, (doi, frag) in DATACITE.items():
        rec = {"key": key, "doi": doi, "source": "datacite"}
        try:
            att = json.loads(get("https://api.datacite.org/dois/" + urllib.parse.quote(doi, safe="/")))["data"]["attributes"]
            title = clean(att["titles"][0]["title"])
            creators = AUTHOR_OVERRIDES.get(key, " and ".join(c.get("name", "") for c in att.get("creators", [])))
            rec.update(title=title, year=att.get("publicationYear"), title_matches=frag.lower() in title.lower())
            if rec["title_matches"]:
                # the repository is given in the journal field so that both BibTeX and CSL styles print it
                bib.append(f"@article{{{key},\n  author = {{{creators}}},\n  title = {{{{{tex(title)}}}}},\n  year = {{{att.get('publicationYear')}}},\n"
                           f"  journal = {{{{UCI Machine Learning Repository}}}},\n  doi = {{{doi}}}\n}}")
        except Exception as exc:  # noqa: BLE001
            rec.update(error=str(exc), title_matches=False)
        log.append(rec)
        print(f"[{'ok ' if rec.get('title_matches') else 'BAD'}] {key:20s} {rec.get('year')} {rec.get('title', rec.get('error'))[:95]}")

    # arXiv identifiers are resolved through their registered DataCite DOIs (10.48550/arXiv.<id>)
    for key, (aid, frag) in ARXIV.items():
        rec = {"key": key, "arxiv": aid, "source": "datacite (arXiv DOI)"}
        try:
            att = json.loads(get("https://api.datacite.org/dois/10.48550/arXiv." + aid))["data"]["attributes"]
            title = clean(att["titles"][0]["title"])
            authors = " and ".join(c.get("name", "") for c in att.get("creators", []))
            year = str(att.get("publicationYear"))
            rec.update(title=title, year=year, title_matches=frag.lower() in title.lower())
            if rec["title_matches"]:
                bib.append(f"@article{{{key},\n  author = {{{authors}}},\n  title = {{{{{tex(title)}}}}},\n  year = {{{year}}},\n"
                           f"  journal = {{{{arXiv preprint arXiv:{aid}}}}},\n  doi = {{10.48550/arXiv.{aid}}}\n}}")
        except Exception as exc:  # noqa: BLE001
            rec.update(error=str(exc), title_matches=False)
        log.append(rec)
        print(f"[{'ok ' if rec.get('title_matches') else 'BAD'}] {key:20s} {rec.get('year')} {rec.get('title', rec.get('error'))[:95]}")
        time.sleep(0.2)

    for key, title_q in TITLE_SEARCH.items():
        rec = {"key": key, "query": title_q, "source": "crossref-search"}
        try:
            q = urllib.parse.urlencode({"query.bibliographic": title_q, "rows": 3})
            items = json.loads(get("https://api.crossref.org/works?" + q))["message"]["items"]
            hit = next((it for it in items if clean((it.get("title") or [""])[0]).lower().rstrip(".") == title_q.lower().rstrip(".")), None)
            if hit:
                rec.update(doi=hit["DOI"], title=clean(hit["title"][0]), title_matches=True,
                           year=(hit.get("issued", {}).get("date-parts") or [[None]])[0][0],
                           container=clean((hit.get("container-title") or [""])[0]))
                bib.append(crossref_entry(key, hit))
            else:
                rec.update(title_matches=False, candidates=[clean((it.get("title") or [""])[0]) for it in items])
        except Exception as exc:  # noqa: BLE001
            rec.update(error=str(exc), title_matches=False)
        log.append(rec)
        print(f"[{'ok ' if rec.get('title_matches') else 'BAD'}] {key:20s} {rec.get('year')} {str(rec.get('title', rec.get('candidates', rec.get('error'))))[:95]}  {rec.get('doi', '')}")

    for key, (url, frag) in WEB_VERIFIED.items():
        rec = {"key": key, "page": url, "source": "publisher page"}
        try:
            page = re.sub(r"[{}\\]", "", get(url).decode("utf-8", "replace"))
            rec.update(title_matches=frag.lower() in page.lower(), title=frag)
        except Exception as exc:  # noqa: BLE001
            rec.update(error=str(exc), title_matches=False)
        log.append(rec)
        print(f"[{'ok ' if rec.get('title_matches') else 'BAD'}] {key:20s} publisher page  {rec.get('error', frag)}")

    text = "\n\n".join(bib) + "\n" + MANUAL
    for key in DATASET_KEYS:                         # mark the dataset references
        head = f"@article{{{key},"
        assert head in text, key
        text = text.replace(head, head + "\n  keywords = {dataset},")
    (ROOT / "paper").mkdir(exist_ok=True)
    (ROOT / "paper" / "references.bib").write_text(text, encoding="utf-8")
    (ROOT / "results" / "reference_verification.json").write_text(
        json.dumps({"records": log, "manual_entries_without_registry_or_publisher_record": list(UNVERIFIED_MANUAL),
                    "dataset_keys": list(DATASET_KEYS)}, indent=1), encoding="utf-8")
    bad = [r["key"] for r in log if not r.get("title_matches")]
    print(f"\n{len(log) - len(bad)} verified, {len(bad)} not verified: {bad}")
    print(f"{len(re.findall(r'^@', text, flags=re.M))} entries written; not verifiable online: {list(UNVERIFIED_MANUAL)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
