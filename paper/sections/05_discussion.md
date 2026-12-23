# 7. Discussion

## 7.1 What fusing binary indicators amounts to

Every monotone rule that turns a group of yes/no indicators into one score is a Choquet integral, and rules differ only in the capacity they use (Proposition 1). Counting — whatever graded values are attached to the counts — is the choice of a symmetric capacity. It asserts that all indicators are equally important and interchangeable, and it leaves no parameter by which data could contradict that assertion. Our experiments show both sides of this. The assertion is rejected wherever the indicators carry signal: importances differ several-fold for PCOS and diabetes, and for the Portuguese grades one indicator dominates. And its cost is measurable: counting lowered AUROC by up to {{abs.count_loss_max}}, while re-tuning the graded values (the symmetric class) recovered nothing and unequal weights recovered everything. The step that matters is from "how many" to "which", not from "binary" to "graded".

Fusion cannot add information (Proposition 4); its only possible benefit is parsimony. With a handful of indicators and a few hundred observations, logistic regression is already parsimonious enough: the additive capacity, which is that model under a sign constraint, matched it everywhere. Interaction terms were not supported by any of the five datasets, although richer classifiers found additional structure in one of them. We do not conclude that indicators never interact, only that these data cannot show it, and the simulation of Section 4.2 indicates why: precise estimation of even a 2-additive capacity on four indicators takes thousands of observations. The large-sample test of Section 6.8 completes the picture. With {{ou.n}} registrations, {{ou.B.n_inter}} redundancy interactions are detected — and they change AUROC by {{ou.B.C5}}. Non-additivity can be real and still not matter for prediction. The same test shows the other side of the symmetry assumption: where indicators point the same way with similar weights, counting costs almost nothing ({{ou.A.C1}}).

A practical recommendation follows. Before fusing anything, ask whether the indicators should be binary at all: on the Open University data, reducing click counts to yes/no cost {{ou.counts.min}} to {{ou.counts.max}} in AUROC, many times more than any choice of fusion rule could recover. If a single score is then wanted — to communicate a risk index, or to economise on inputs — it should be an additive capacity with learned weights, reported with the Shapley values and their intervals. The symmetric alternative should be used only when the intervals are compatible with equal importance and the application values simplicity over accuracy. The learned capacity is then best seen as a diagnostic: it tests the assumption on which count-based indices silently rest.

## 7.2 On the label "multi-valued logic"

The published scheme is presented as fuzzy three-valued and four-valued logic. It defines no connectives, no truth-functional semantics and no membership functions; the adjectives refer to the number of indicators combined, and the output takes four or five values. Mathematically it is an aggregation function, and a degenerate one. Naming it for what it is matters beyond pedantry, because the aggregation literature already contains the tools — capacities, Shapley values, interaction indices, $k$-additivity — that expose its assumptions in two lines (Corollary 1).

## 7.3 On quantum kernels for small tabular data

Nothing in our results supports a quantum advantage, and Remark 2 explains why none should be expected in this setting. Binary indicators form a finite domain on which every non-degenerate kernel is universal; the quantum kernel therefore competes only through its inductive bias, which on these data was no better aligned with the labels than that of a radial-basis kernel and was concentrated even at the smallest bandwidth. Fusing the indicators first, as the original study advocates, reduces the register to a size at which the kernel has an explicit low-dimensional classical feature map; the quantum step then post-processes a classical score and, at a fixed decision threshold, degrades it. Our quantum results are simulations without hardware noise, which can only flatter the quantum models. Claims of advantage from accuracy tables on such problems should be read with the caution urged in [@bowles2024; @schuld2022].

## 7.4 Lessons for evaluation practice

The re-evaluation required no access to the original code, only checks that any author, reviewer or reader can run in minutes. We suggest them as routine for studies on small tabular data.

1. *Trace the data to its primary source and compare the codebook.* The mislabelled columns of Section 5.1 are visible in a cross-tabulation of the file against the documented original.
2. *State the target, the split and the baseline.* The majority-class rate turns an accuracy of 0.945 from a success into a non-result.
3. *Compute the plug-in ceiling.* For discrete features the largest accuracy attainable by any classifier on the sample is a one-line computation, and a reported accuracy above it signals an error (Proposition 4).
4. *Check that reported accuracies are attainable.* An accuracy must be a multiple of $1/n_{\text{test}}$.
5. *Remove duplicate records before splitting.* More than half of the rows of one public dataset used here were duplicates, and they alone made null comparisons significant (Section 6.7).
6. *Estimate performance by nested resampling and compare models with tests that respect the dependence between folds.*

Three of the datasets involved in this study — the derivative used in the original paper, its first validation set and the diabetes file — turned out to be defective in different ways. Together with the audit of clinical Kaggle datasets in [@gibson2026], this suggests that the reliability of small public datasets deserves the scrutiny usually reserved for models.

## 7.5 Limitations

*Re-evaluation.* We did not have the code of [@fatima2026]. We examined every monotone reading of the undefined target but not arbitrary groupings of grades, and we used default hyper-parameters in the hold-out simulation (the plug-in ceiling does not depend on them). Our statement that a rule-generated label would reproduce the published numbers is an illustration of a possible mechanism, not a finding about what was done.

*Data.* The five primary tasks are small to moderate ($N\le649$) and from two domains; on their own they have little power to detect interactions. The large-sample test removes that limitation but relies on indicators that we constructed from click logs, with one cut-off day and five activity types; other constructions may behave differently. Indicator groups were fixed by rule; other groupings may behave differently. PCOS and Diabetes are themselves public datasets with limited documentation; we use them to compare methods, and the importance rankings in Section 6.5 should not be read as clinical evidence. On HESP no method detects a usable signal, so that task informs the re-evaluation but hardly the comparison of fusion rules.

*Method.* Capacities are monotone, so protective indicators must be re-oriented; the orientation is estimated and is unstable for weak indicators. Non-monotone interactions lie outside the class, which is one reason a random forest can do better. Regularisation was selected from a small grid.

*Quantum kernels.* We studied one feature map with two repetitions and at most 16 qubits, by noiseless simulation. Trainable or problem-specific embeddings might behave differently; our conclusions are limited to the configuration proposed in the work we re-evaluate and its direct generalisation.

*Inference.* The corrected resampled $t$-test is approximate, the region of practical equivalence (±0.01) is a convention, and corrections for multiplicity were applied within, not across, tasks.

# 8. Conclusion

Count-based "fuzzy multi-valued" fusion of binary indicators is an ordered weighted average: a symmetric Choquet integral that presumes equal importance and cannot add information. The evidence published in its favour does not survive examination — the underlying data file mislabels seven of its columns, the reported accuracies cannot be reproduced under any reading of the target, and one of them exceeds what the features can support. In a controlled evaluation on five datasets, counting never helped and sometimes cost a great deal; learning unequal weights restored the performance of ordinary logistic regression; pairwise interactions and quantum kernels brought no detectable benefit. A pre-planned test on {{ou.n}} student registrations confirmed this with ample power: interactions could be detected there, and they left prediction unchanged. The constructive outcome is modest but usable: a convex estimator for additive and 2-additive capacities whose Shapley read-out tests the equal-importance assumption directly, and a short list of checks — provenance, baseline, plug-in ceiling, attainability, duplicates — that would have prevented the claims re-examined here.

# CRediT authorship contribution statement

[AUTHORS: list each author with the roles actually performed, for example "**First Author:** Conceptualization, Methodology, Validation, Writing – review & editing. **Second Author:** Supervision, Writing – review & editing."]

# Declaration of competing interest

[AUTHORS: confirm or replace.] The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

# Funding

[AUTHORS: confirm or replace with the funder and grant number.] This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

# Data availability

All data analysed in this study are public: UCI Machine Learning Repository datasets #856, #320, #529 and #349 [@uci856; @uci320; @uci529; @uci349] and the Kaggle files [@kaggle_student_classification; @kaggle_haseeb; @kaggle_pcos]. The complete code, the download script with file checksums, every intermediate result (out-of-fold predictions for all pipelines, audit reports, bootstrap capacities) and the script that fills each number of this article from those results are available at [AUTHORS: repository name, DOI and link, for example Zenodo or Mendeley Data]. Theoretical statements are verified by `04_verify_theory.py`; the quantum simulator is validated against Qiskit by `05_check_quantum.py`.

# Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author(s) used Claude (Anthropic) in order to draft and organise the text and to check the manuscript against the reported results. After using this tool, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article. The use of the same tool for code development and data analysis is described in Section 6.3. [AUTHORS: this statement may be submitted only after you have reviewed, verified and revised the whole manuscript yourselves; adapt the wording to what you actually did.]

# Acknowledgements

We thank the creators of the public datasets used in this study, in particular N. Yılmaz and B. Şekeroğlu for the documented original of the student dataset.

# References
