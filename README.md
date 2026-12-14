# Phish or Not? Does a phishing e-mail detector generalise to unseen e-mail sources?

ESILV Machine Learning 2026 project (major OCC). Team: Imene Khelil, Florian Gallot, Ambroise Récopé de Tilly-Blaru, Dylan Huang.

**Week 2 deliverable:** raw-data audit, learning/testing plan, baseline, state-of-the-art benchmark,
AutoML v0.1. Report: `reports/latex/week2_report_short.pdf` (short version, the one we submitted) and `reports/latex/week2_report_full.pdf` (long version with every table).

**Week 3 deliverable (step 3):** advanced versions of course algorithms (`11`), ensemble learning (`12`),
an out-of-course model, fastText (`13`), all evaluated on the frozen hold-out and in leave-one-source-out
and compared with the baseline (results below). Report: `reports/latex/week3_report.pdf`.

**Week 4 (final):** decision threshold for a 1 % false-positive budget (`15`), vocabulary reduced to
1,000 words (`16`). Final report: `reports/latex/week4_final_report.pdf`; it
retraces weeks 1-4 and is the one document to read first. Slides of the oral defence: `presentation/FINAL.pptx`;
live demo: `python demo_predict.py` (see below).

## Key results (Week 2)

| | F1 | FPR |
|---|---|---|
| Baseline TF-IDF + LR, frozen hold-out (in-distribution) | 0.991 | 0.84 % |
| Same model, leave-one-source-out (4 binary corpora) | 0.79 – 0.93 | 5.6 – 24.0 % |
| Recall on unseen modern phishing (Nazario 2016–2022) | 0.58 (recall) | – |
| AutoML v0.1 best (ridge, word+char n-grams), hold-out | 0.990 | 0.68 % |
| AutoML v0.1 best, LOSO (4 binary corpora) | 0.73 – 0.92 | 8.5 – 19.1 % |

Numbers regenerated with `run_all.sh` in the pinned environment; 95 % confidence intervals in
`reports/tables/uncertainty_*.csv` and in the report.

## Key results (Week 3)

| Model | Hold-out F1 | Hold-out FPR | Worst LOSO F1 (4 binary corpora) | Recall Nazario |
|---|---|---|---|---|
| Baseline TF-IDF + LR | 0.991 | 0.84 % | 0.795 | 0.580 |
| AutoML v0.1 (ridge) | 0.990 | 0.68 % | 0.728 | 0.623 |
| SVM-RBF (Nystroem) on TF-IDF + SVD | 0.977 | 2.48 % | 0.823 | 0.590 |
| Gradient boosting on TF-IDF + SVD | 0.976 | 2.45 % | 0.776 | 0.731 |
| Random forest on TF-IDF + SVD | 0.973 | 2.68 % | 0.767 | 0.714 |
| Ensemble: soft vote (word LR, char LR, boosting on counts) | 0.981 | 1.69 % | 0.786 | 0.675 |
| fastText with subwords (out of the course) | 0.957 | 4.32 % | 0.633 | 0.749 |

No model dominates: the baseline stays best in-distribution, the SVM degrades least on the worst unseen
source, and the tree ensembles and fastText detect more of the most recent phishing (Nazario). On the
hold-out, every week-3 model is significantly worse than the baseline (exact McNemar, Holm-corrected
p < 0.001; `significance_holdout.csv`); on Nazario the recall gains of boosting, random forest and fastText
are well outside the 95 % Wilson intervals (`significance_loso.csv`). Week-3 SVM
numbers were obtained with γ fixed at 1/k; `11` now also tunes γ, but that run was not done, so `run_all.sh`
will give SVM numbers different from the reported ones (PROMPT_LOG F-2). Sources:
`reports/tables/advanced_*.csv`, `ensemble_results.csv`, `fasttext_results.csv`.

* The source corpus is predictable from the text with 98.7 % accuracy (95 % even after cleaning
  and masking), so the classifier can learn *where an e-mail comes from*.
* 13.5 % of the e-mails are exact or near-duplicates (one 2008 fake-CNN malware campaign = 3,919 copies).
* Our LOSO numbers reproduce Bhuiyan & Bhuiyan (2026, *BDCC* 10(7):211) to within 0.05 F1 (FPR within 1.3 points).

## Key results (Week 4)

| Baseline TF-IDF + LR | Hold-out | Unseen source (LOSO) |
|---|---|---|
| Threshold set for FPR ≤ 1 % on out-of-fold training scores | FPR 0.75 %, recall 0.990 | FPR 4.8–32.0 % (CEAS_08 10.5, Enron 32.0, Ling 4.8, SpamAssassin 10.9); Nazario recall 0.568 |
| χ² top 1,000 words | F1 0.976, FPR 2.63 % | worst F1 0.715, Nazario 0.663 |
| L1 logistic regression (883 words) | F1 0.980, FPR 2.47 % | worst F1 0.740, Nazario 0.620 |

* A false-positive budget set on the training corpora does not transfer: 5 to 32 times the budget on an unseen source.
* At equal hold-out FPR (threshold moved to 1.7 % / 4.4 %), the baseline recalls 0.700 / 0.847 of Nazario, as much as
  boosting and more than the vote (0.675) or fastText (0.749): the week-3 gain on recent phishing is mostly a more
  permissive operating point.
* The 1-point F1 objective for 1,000 words is narrowly missed (−1.2 / −1.6); many selected words are corpus
  fingerprints (enron, kaminski, 713, jose, monkey, years). Sources: `operating_point.csv`, `feature_selection*.csv`.

## Reproduce

```bash
python3.13 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
# put the six raw CSVs in data/raw/ (see data/README.md)
PATH="$PWD/.venv/bin:$PATH" bash run_all.sh   # 45 min to 1 h 30 for weeks 1-2 depending on the machine, several hours for week 3 (mostly 11), ~5 min for week 4
cd reports/latex && tectonic week4_final_report.tex   # or latexmk -pdf week4_final_report.tex
```

| Script | Guideline step | Output |
|---|---|---|
| `01_audit_and_build.py` | 2.1 raw-data analysis, preprocessing | `reports/tables/audit_*`, Fig. 1–4, `data/processed/corpus.parquet` |
| `02_split.py` | 2.2 learning/testing plan | frozen grouped split + leakage asserts |
| `03_shortcut_test.py` | 2.1/2.2 confound analysis | source-predictability table, top artefact tokens |
| `04_baseline.py` | 2.3 baseline + calibration | validation curve, hold-out, LOSO, dedup-inflation test |
| `05_automl_v01.py` | 2.5 AutoML v0.1 search | Optuna search (run 2 log committed) |
| `05b_recover_best.py` | 2.5 | replays the logged search, re-verifies and saves the best config |
| `05c_eval_best.py` | 2.5 | best config: hold-out + LOSO |
| `06_summary_figures.py` | 2.4 benchmark comparison | Fig. 7–8, summary tables |
| `08_uncertainty.py` | report | bootstrap CIs (hold-out, paired AutoML − baseline), Wilson CIs (LOSO) |
| `09_sensitivity_checks.py` | 2.2 / risks | C re-selected without the held-out source, non-ASCII effect on Nazario, cross-source dedup |
| `07_latex_tables.py` | report | LaTeX tables **and every number quoted in the text** (macros) from the result files |
| `11_advanced_models.py {hgb,rf,svm_rbf}` | 3.2 advanced course algorithms | TF-IDF + TruncatedSVD, then boosting / random forest / RBF-SVM; nested selection in LOSO; `advanced_*.csv`, Fig. 9 |
| `12_ensemble.py` | 3.5 ensemble learning | soft vote of three models with different inputs, each member also scored alone; `ensemble_results.csv` |
| `13_fasttext.py` | 3.6–3.8 out-of-course model | fastText with subwords (Joulin et al. 2017; Bojanowski et al. 2017); `fasttext_results.csv` |
| `14_significance.py` | 3.4 analysis | bootstrap CIs and exact McNemar tests (Holm) of every week-3 model vs the baseline on the hold-out, Wilson CIs in LOSO; `significance_*.csv` |
| `15_operating_point.py` | week 4, spec objective 5 | threshold for a target FPR from out-of-fold training scores, hold-out + LOSO; `operating_point.csv`, per-e-mail LOSO scores |
| `16_feature_selection.py` | week 4, spec objective 4 | χ² top-1000 and L1 (≤ 1,000 words) vs full vocabulary, hold-out + LOSO, selected words; `feature_selection*.csv` |
| `demo_predict.py` (repository root) | oral defence demo | baseline on four prepared e-mails (the last one shows the source shortcut); `-i` to paste your own e-mail. Needs 01 and 02 |

## Layout

```
src/phish/        config, data loading + dedup, text cleaning, splits, features, metrics, plot style
scripts/          numbered pipeline (run in order)
reports/          figures/, tables/ (CSV + logs), latex/ (weekly reports and final report)
presentation/     FINAL.pptx (slides of the oral defence)
ai-governance/    PROMPT_LOG.md, AI_AUDIT.md, CONTRIBUTIONS.md
data/             raw/ (not committed), processed/ (generated)
```

## Leakage controls

1. Exact and near-duplicate removal **before** any split (MinHash-LSH, Jaccard ≥ 0.8).
2. Hold-out and CV folds **stratified** on source × label and grouped by near-duplicate cluster (redundant on the final corpus, which keeps one e-mail per cluster; it matters only in the inflation test, where near-duplicates are kept).
3. All fitted transforms (TF-IDF, scaler, χ² selector) inside sklearn `Pipeline`s, refitted per fold.
4. The `source` column is never a feature; metadata fields (missing-not-at-random by source) are not used.
5. Test split saved in `data/processed/split.csv` (regenerated by `02`, applied by row position, see AI_AUDIT #20); no model or hyper-parameter is chosen on it.
6. In leave-one-source-out, the week-3 models are tuned without the held-out source (`11`) or not tuned at all (`12`, `13`).
