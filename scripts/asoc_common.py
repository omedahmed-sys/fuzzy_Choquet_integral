"""Text shared by the Word package (15_asoc_package.py) and the LaTeX version (16_build_latex.py)."""
from __future__ import annotations

SHORT_TITLE = "Fuzzy multi-valued fusion is a symmetric Choquet integral"

CREDIT_ROLES = ("Conceptualization, Data curation, Formal analysis, Funding acquisition, Investigation, Methodology, "
                "Project administration, Resources, Software, Supervision, Validation, Visualization, "
                "Writing – original draft, Writing – review & editing")


def highlights(v: dict) -> list[str]:
    """Three to five bullet points of at most 85 characters each (journal requirement)."""
    hs = [
        "“Fuzzy multi-valued” fusion is a symmetric Choquet integral, i.e. an OWA operator.",
        "Seven columns of the dataset behind the published results are mislabelled.",
        f"The reported 0.99 accuracy exceeds the {v['rep.ceiling_max_fused3v']} ceiling of the fused features.",
        "Counting indicators never beat raw ones; learned weights matched logistic regression.",
        f"Interactions and quantum kernels gave no gain, even with {v['ou.n']} student records.",
    ]
    assert 3 <= len(hs) <= 5
    for h in hs:
        assert len(h) <= 85, (len(h), h)
    return hs
