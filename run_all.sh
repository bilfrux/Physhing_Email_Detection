#!/usr/bin/env bash
# Rebuilds every table and figure of the report from data/raw
# (45 min to 1 h 30 for steps 01-09 depending on the machine, 05c alone ~22 min on an 8 GB laptop,
# plus several hours for the week-3 models, mostly 11).
# Run it inside the venv:  source .venv/bin/activate && bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

python scripts/01_audit_and_build.py    # audit, EDA figures, dedup
python scripts/02_split.py              # frozen 80/20 split + leakage checks
python scripts/03_shortcut_test.py      # can we guess the source from the text?
python scripts/04_baseline.py           # TF-IDF + LR baseline, LOSO

# AutoML: run 2 was stopped after 34 trials, its log is in reports/tables/.
# 05b gets the parameters back from that log, 05c evaluates the best one.
# For a new search instead: python scripts/05_automl_v01.py 50
python scripts/05b_recover_best.py
python scripts/05c_eval_best.py

python scripts/06_summary_figures.py    # figures 7 and 8
python scripts/08_uncertainty.py        # confidence intervals
python scripts/09_sensitivity_checks.py # extra checks
python scripts/07_latex_tables.py       # LaTeX tables, needs all the above

# Week 3 (step 3). 11 runs one model per call and needs 04 and 05c (its figure reads their results).
# Measured on an 8 GB laptop: hgb 11 min, rf 72 min, svm_rbf 29 min with the week-3 grid.
# 11 now also tunes gamma for svm_rbf (3x more candidates), so this run will not reproduce the
# week-3 SVM numbers (gamma fixed at 1/k), see PROMPT_LOG F-2.
python scripts/11_advanced_models.py hgb      # gradient boosting on TF-IDF + SVD
python scripts/11_advanced_models.py rf       # random forest on TF-IDF + SVD
python scripts/11_advanced_models.py svm_rbf  # RBF-kernel SVM (Nystroem) on TF-IDF + SVD
python scripts/12_ensemble.py           # soft vote of three different models (~9 min)
python scripts/13_fasttext.py           # out-of-course model, needs fasttext (~9 min)
python scripts/14_significance.py       # CIs and McNemar vs baseline from saved predictions (needs 04, 05c, 11-13; seconds)

# Week 4 (baseline only, ~5 min in total on an 8 GB laptop)
python scripts/15_operating_point.py     # threshold for a 1% FPR budget, hold-out and LOSO; saves LOSO scores
python scripts/16_feature_selection.py   # chi2 top-1000 and L1 (<= 1000 words) vs full vocabulary
