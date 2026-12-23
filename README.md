# When does fusing binary indicators help? Code, data and results

Code, data checksums and every intermediate result of the study *When does fusing binary indicators help? A capacity hierarchy, a test of equal importance and a protocol for evaluating fusion claims* (submitted to the International Journal of Approximate Reasoning): the theory checks, the evaluation of the capacity hierarchy with classical and quantum kernels on five public tasks and the Open University data, the case study on Fatima & Khushal (*Array* 32, 2026, 101502), the simulation study and the equal-importance test (`ijar_revision/`). Every number in the article is filled from `results/` and `ijar_revision/`.

## Layout

| Path | Content |
| :---- | :---- |
| `src/chofuse/capacity.py` | Capacities, Möbius transform, Choquet integral, OWA, Shapley and interaction indices |
| `src/chofuse/learn.py` | Capacity-constrained logistic models (symmetric, additive, 2-additive, general) |
| `src/chofuse/quantum.py`, `gpu.py` | ZZ feature-map state-vector simulator, fidelity kernel, shot noise, optional GPU backend and kernel cache |
| `src/chofuse/cv.py`, `stats.py`, `data.py` | Nested cross-validation engine, metrics and tests, dataset loaders |
| `scripts/` | Numbered pipeline (below) |
| `data/raw/` | Downloaded public files and `download_log.json` with SHA-256 checksums |
| `results/` | Audit reports, out-of-fold predictions of every pipeline (`main/*.npz`), tables |

## Reproducing

Python 3.11+ with NumPy, SciPy, pandas, scikit-learn, matplotlib, Qiskit, python-docx, pypandoc-binary (see `requirements.txt`). A CUDA GPU with CuPy is optional.

```
python scripts/01_download_data.py          # public data (UCI, Kaggle); nothing is fabricated if a source fails
python scripts/03_provenance_audit.py       # Kaggle derivative vs UCI #856, row by row  -> results/provenance_audit.md
python scripts/03b_uci_codebook.py
python scripts/04_verify_theory.py          # numerical verification of every proposition
python scripts/05_check_quantum.py          # simulator vs Qiskit; estimator recovery and consistency
python scripts/05b_gpu_benchmark.py         # optional: CPU vs GPU for the state-vector kernel
python scripts/07_replication_audit.py      # published Table 9 under every reading of the target
python scripts/07b_validation_datasets_audit.py
python scripts/08_main_experiment.py        # 20 x 5-fold nested CV, all tasks, Settings A and B
python scripts/08b_quantum_gpu.py           # optional: the 16-qubit configuration (needs the GPU)
python scripts/05c_cache_regression.py      # optional: GPU kernel cache reproduces the CPU results
python scripts/13_oulad_prepare.py          # OULAD: requirement check + analysis table (plan: results/oulad_plan.md)
python scripts/14_oulad_experiment.py       # OULAD: 5 x 5-fold nested CV grouped by student, pre-specified criteria
python scripts/09_analysis.py               # metrics, corrected tests, capacities with bootstrap intervals
python scripts/10_references.py             # references resolved through Crossref / DataCite
python scripts/11_figures.py
```

Seeds are fixed (`2026` for the outer folds). On a 24-core CPU the main experiment takes about 25 minutes without a GPU; most of that is the 14-qubit kernel of the diabetes task, which the kernel cache (`run_task`, on by default) reduces to seconds.

## What the build guarantees

The build scripts (`12_build_manuscript.py`, `16_build_latex.py`; the generated manuscript files are not part of this repository) abort if a placeholder is unresolved or if any qualitative statement encoded as an assertion in `narrative()` is contradicted by the result tables (for example "the a-priori count is below the raw indicators in every task of Setting A").

## Data sources

* UCI \#856 Higher Education Students Performance Evaluation (Yılmaz & Şekeroğlu), doi:10.24432/C51G82  
* UCI \#320 Student Performance (Cortez & Silva), doi:10.24432/C5TG7T  
* UCI \#529 Early Stage Diabetes Risk Prediction, doi:10.24432/C5VG8H  
* UCI \#349 Open University Learning Analytics Dataset (Kuzilek, Hlosta & Zdrahal), doi:10.24432/C5KK69  
* Kaggle `jacksondivakarr/student-classification-dataset` (the derivative examined in Section 5\)  
* Kaggle `haseebindata/student-performance-predictions`  
* Kaggle `prasoonkottarathil/polycystic-ovary-syndrome-pcos`

## IJAR revision (December 2026): simulations and the equal-importance test

| Path | Content |
| :---- | :---- |
| `ijar_revision/fusion_lib.py` | Sign-constrained logistic estimators for the capacity classes (unweighted, lambda \-\> 0 for the test) |
| `ijar_revision/sim_when_does_fusion_help.py` | Simulation 1: regime in which count-based fusion beats the raw indicators (`python sim_when_does_fusion_help.py 200`) |
| `ijar_revision/sim_equal_importance_test.py` | Simulation 2: size and power of the equal-importance test (`python sim_equal_importance_test.py 200 99 <h>`) |
| `ijar_revision/realdata_equal_importance_test.py` | The test on the five tasks and OULAD (`python realdata_equal_importance_test.py 999`; needs this repository's `src` and data) |
| `ijar_revision/make_figure_sim.py`, `fill_sim_numbers.py` | The simulation figure and the LaTeX macros that carry every simulation number into the manuscript |
| `ijar_revision/results_*.csv` | The results these scripts produced (seeds fixed) |

&nbsp;
