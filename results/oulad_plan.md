# OULAD — analysis plan, written before the experiment was run (2026-11-25)

Purpose: test whether learned capacity (Choquet) fusion *fits* and *works* on a dataset large enough
to detect interactions between binary indicators.

## Design (fixed in advance)

| Item | Choice |
|---|---|
| Data | Open University Learning Analytics Dataset (Kuzilek, Hlosta & Zdrahal, 2017), UCI #349, CC BY 4.0 |
| Unit | one student registration in one module presentation |
| Prediction time | end of day 28 after the module start |
| Population | registered on or before day 28 and not unregistered on or before day 28 |
| Outcome (y = 1) | final result Fail or Withdrawn |
| Indicators | for each VLE activity type offered in all seven modules: used at least once up to day 28 (yes/no); types used by fewer than 2% or more than 98% of students are dropped |
| Covariates (Setting B) | gender, disability, age band, highest education, deprivation band, previous attempts, studied credits, registration day, region, module, presentation |
| Independence | folds grouped by student (a student can register more than once) |
| Protocol | 5 repetitions × 5-fold stratified group cross-validation; inner 3-fold grouped loop selects all hyper-parameters by AUROC |
| Pipelines | raw indicators + LR; count (a-priori); count (oriented); learned symmetric, additive and 2-additive capacities; raw indicators + gradient boosting |
| Not run | SVM, k-NN and quantum kernels: kernel matrices on more than 20,000 rows and one qubit per indicator exceed the budget |
| Primary metric | AUROC (fold level), corrected resampled t-test, Holm adjustment, practical-equivalence region ±0.01 |

## What "the method fits" means (checked without looking at the outcome)

1. There is a group of at least three binary indicators, none of them almost constant.
2. There are enough training observations per capacity parameter (rule of thumb: at least 20 for the 2-additive class, counted on the smaller outcome class).
3. Indicators are measured before the outcome is known (no leakage), and dependent records are kept on one side of every split.

## What "the method works" means (decided before seeing results)

| Criterion | Evidence required |
|---|---|
| W1. Learning weights beats counting | additive − oriented count > +0.01 AUROC, Holm-adjusted p < 0.05 |
| W2. Interactions matter | 2-additive − additive > +0.01 AUROC with posterior P(better) ≥ 0.95, **and** at least one interaction index whose bootstrap interval excludes zero |
| W3. Importance is unequal | at least one Shapley interval excludes 1/n |
| W4. The read-out is stable | mean pairwise Kendall correlation of fold-level signed Shapley vectors > 0.7 |
| W5. No loss against the simple reference | 2-additive − raw logistic regression ≥ −0.01 AUROC |

W2 is the decisive one: if it fails here, with tens of thousands of students, the non-additive part of the
Choquet integral is not needed for this kind of data.
