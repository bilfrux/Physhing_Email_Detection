# CONTRIBUTIONS.md: module ownership matrix

The pipeline is divided into **4 modules, one owner each**, as required by the governance policy.
The owner can explain every function, hyper-parameter and library call of their module at the oral
defence, and authors at least one entry in `PROMPT_LOG.md` **and** one in `AI_AUDIT.md` about it.
Reviewers re-run the module's checks (see *Evidence* in `AI_AUDIT.md`) before each milestone.

| Module | Owner | Reviewer | Files | Main contributions (week 2) |
|---|---|---|---|---|
| **M1. Data audit & preprocessing** | Imene | Ambroise, Dylan, Florian | `scripts/01_audit_and_build.py`, `src/phish/data.py`, `src/phish/text.py`, `data_profiler.py` | Per-source loading, missingness, class balance, exact + near-duplicate removal (MinHash-LSH), text cleaning and masking, EDA figures 1–4 |
| **M2. Learning/testing plan & leakage control** | Imene and Dylan | Ambroise, Florian | `scripts/02_split.py`, `scripts/03_shortcut_test.py`, `src/phish/split.py` | Frozen grouped + stratified hold-out, leakage asserts, LOSO folds, source-predictability (shortcut) test |
| **M3. Baseline, metrics & benchmark** | Imene and Ambroise | Dylan, Florian| `scripts/04_baseline.py`, `scripts/06_summary_figures.py`, `scripts/08_uncertainty.py`, `src/phish/metrics.py`, `metrics_evaluation.py`, `demo_metrics.py` | TF-IDF + LR baseline, C selection (1-SE rule), calibration, LOSO, comparison with Bhuiyan & Bhuiyan (2026), confidence intervals |
| **M4. AutoML v0.1** | Imene and Florian | Dylan, Ambroise | `scripts/05_automl_v01.py`, `scripts/05b_recover_best.py`, `scripts/05c_eval_best.py`, `src/phish/features.py` | Optuna search space and objective, recovery of the stopped search, hold-out + LOSO of the best configuration |

**Shared:** reports (`reports/latex/week2_report_full.tex`, `week3_report.pdf`, `week4_final_report.tex`, `scripts/07_latex_tables.py`), `run_all.sh`,
`requirements.txt`, governance files. Each section of the report is written by the owner of the
corresponding module.

## Workload balance

| Member | Module owned | Module reviewed | PROMPT_LOG entries | AI_AUDIT entries |
|---|---|---|---|---|
| Imene Khelil | M1, M2, M3, M4; week 4: live demo (`demo_predict.py`) |  | I-1, I-2 | #1–#5, #9-#11 |
| Florian | M4; week 3: advanced models (`scripts/11_advanced_models.py`), ensemble (`scripts/12_ensemble.py`), out-of-course model (`scripts/13_fasttext.py`); week 4 with the whole team (see below) | M1, M2, M3 | F-1, F-2, F-3, F-4, F-5 | #6, #7, #8 |
| Ambroise | M3 | M1, M2, M4 | A-1, A-2 | #14–#16 |
| Dylan | M2 | M1, M3, M4 | D-1, D-2, D-3, D-4 | #12, #13 |

**Week 4** was done by the four members together: operating point at a fixed FPR
(`scripts/15_operating_point.py`), feature selection (`scripts/16_feature_selection.py`), final report
(`reports/latex/week4_final_report.tex`, drafted with Claude, see PROMPT_LOG F-5), slides
(`presentation/FINAL.pptx`) and live demo (`demo_predict.py`, prepared by Imene with Claude, see the table at the
end of PROMPT_LOG).
