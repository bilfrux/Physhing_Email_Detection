# PROMPT_LOG.md: critical AI interactions

Only **high-stakes** interactions are logged (leakage prevention, statistical checks, metric and model
choice), **4 to 6 in total, at least one per student**. Each entry gives the exact prompt, what the AI
produced, and what **the author** verified or changed. Prompts were written in French and are
translated here; the original wording is kept in brackets. Smaller AI-assisted work is disclosed in
the table at the end, so that no AI-generated code is left undeclared.

---

## Imene

### I-1: from a bare prompt to a constrained, leakage-safe preprocessing plan
**Author:** Imene · **Dates:** 2026-11-18 · **Module:** M1 data audit & preprocessing, M2 split

**Iteration 1, bare prompt (week 1):** *"Here are the project guidelines. Give me your honest opinion
on the dataset (Kaggle Phishing Email Dataset, 6 merged corpora)."* [« je veux ton avis sincère dessus
pour le data set »]

**AI output:** three risks: (1) label 1 mixes generic spam and phishing; (2) the model may learn the
**source** rather than the scam (cited Bhuiyan & Bhuiyan 2026: source predictable at 97 %);
(3) duplicates → leakage. It also found that our planned leave-one-source-out angle had already been
published in 2026.

**What we verified:** opened the paper (BDCC 10(7):211, Tables 18–19) and copied its per-corpus LOCO
numbers into `scripts/06_summary_figures.py`. Decision: keep the dataset, cite the paper as the
benchmark, reframe the label as "spam/phishing vs legitimate". The bare prompt gave useful warnings
but no checkable plan, so the next prompt names every check explicitly.

**Iteration 2, constrained prompt (decomposed, as required by the guidelines):**
1. *Load the six per-source CSVs, show dtypes, missingness per column **per source**, class balance per source.*
2. *Is missingness related to other variables? (expect: metadata missing ⇔ source)*
3. *Find exact duplicates after normalisation **and** near-duplicates (MinHash, Jaccard ≥ 0.8); report cross-source duplicates and label conflicts.*
4. *De-duplicate **before** any split; split 80/20 stratified on source × label and **grouped by near-duplicate cluster**; assert no text crosses the split.*
5. *What assumptions are we making, and what could still leak?*

**AI output:** `01_audit_and_build.py`, `02_split.py` with two `assert` leakage checks.

**What we verified:** ran the asserts; checked the CNN-Alerts clusters by hand (real 2008 malware spam,
label 1 is correct); caught the URL-masking bug via per-source rates (AI_AUDIT #1); rejected the
AI's 6-fold LOSO plan because two corpora have no negatives (AI_AUDIT #2) and its use of the
pre-merged CSV (AI_AUDIT #5).

---

### I-2: shortcut test, baseline, metric choice and calibration
**Author:** Imene · **Date:** 2026-11-18 · **Module:** M2 leakage control, M3 baseline & metrics

**Prompt 1, confound test before any classifier:** *"Before training the phishing classifier: train a
classifier that predicts the SOURCE corpus from (a) raw text, (b) lower-cased text, (c) masked text,
(d) 5 style statistics only, with grouped 5-fold CV on the training split. Also compute the label
accuracy reachable from the source identity alone. Then list the top source-identifying tokens."*

**Prompt 2, baseline with named model, assumptions and metrics:** *"Baseline = TF-IDF unigrams +
logistic regression (same family as the SOTA paper so the comparison is fair). Choose C by 5-fold
grouped CV on train only, plot train AND validation F1 vs C, check probability calibration
(reliability diagram, Brier). Metrics: precision, recall, F1, FPR, ROC-AUC, PR-AUC, and precision at a
realistic 5 % prevalence. Never accuracy alone. Then LOSO with recall-only on the positive-only
corpora."*

**AI output:** `03_shortcut_test.py`, `04_baseline.py`.

**What we verified:** source predictability coherent with the paper (97 % vs our 98.7 %); top tokens
(`enron`, `vince`, `kaminski`, `monkey`, `jose`, `zzzzteana`…) inspected by hand: names, mailing-list
tags and anonymisation artefacts, i.e. real confounders, which revealed the underscore bug
(AI_AUDIT #4). On the validation curve, the AI's argmax choice of C sat at the grid boundary with
training F1 = 1.000 → one-standard-error rule (AI_AUDIT #3). LOSO numbers compared with the paper
corpus by corpus.

---

## Florian

### F-1: AutoML v0.1, recovery of a stopped search, and reproducibility check
**Author:** Florian · **Dates:** 2026-11-18, 2026-11-22 · **Module:** M4 AutoML (+ reproducibility of the whole pipeline)

**Prompt 1, search space and objective:** *"AutoML v0.1 with Optuna: search jointly preprocessing
(masking on/off), features (word n-grams, char n-grams, hand-crafted stats scaled with MaxAbs, chi2
selection) and models (LR, linear SVM, complement NB, SGD, ridge least-squares, decision tree) with
their hyper-parameters. All fitted transforms inside the CV folds. Objective = grouped CV F1 on a
subsample of the TRAINING split only. Then refit the best config of each family and report hold-out
AND LOSO. State the limits of this selection criterion."*

**Prompt 2, recovering a stopped search without inventing results:** *"The AutoML process got stuck;
check whether it still runs, kill it if so, otherwise read how far it got in the log. Keep the best
logged result (0.9827, ridge_lsq) and save it."* [« Garde le meilleur résultat logué (0.9827,
ridge_lsq) et sauvegarde-le »]

**Prompt 3, reproducibility on a second machine:** *"When I run the .sh it does not work."*
[« quand je run le .sh ca ne marche pas »], then *"We have to do week 2."* [« on doit faire la
week 2 »] with the Project Brief & Governance Policy attached.

**AI output:** `src/phish/features.py`, `05_automl_v01.py`; `05b_recover_best.py` (replay of the
sampler + re-evaluation) and `05c_eval_best.py`; on 2026-11-22: diagnosis of three blocking problems
(raw CSVs not in `data/raw/`, date parsing crashing under pandas 2.2, `requirements.txt` with
merge-conflict markers), a `.venv` built from the pinned versions, a portable fallback in 05b,
`08_uncertainty.py` (cluster-bootstrap CIs, paired AutoML − baseline test, Wilson CIs on LOSO), and a
rewritten `make_submission_zip.sh`.

**What we verified:**
* the same `build_features()` object is used in search and refit; the hand-crafted features exclude
  case and punctuation spacing (shown to be source artefacts);
* the replay reproduces the model family of all 34 logged trials, and the recomputed CV F1 of the top
  3 configurations equals the logged value (0.9827) before anything was saved;
* SHA-256 of the raw files against `data/README.md`; the full `run_all.sh` re-run in the pinned
  environment, with `git diff` of the regenerated tables against the committed ones;
* `08_uncertainty.py` asserts that its recomputed point estimates equal the saved F1 / FPR / recall
  before computing any interval.

Problems caught: unbounded search with a diverging linear SVM (AI_AUDIT #6), version-dependent date
parsing and a wrong `pip` diagnosis (AI_AUDIT #7), a recovery step that was not reproducible on
another machine (AI_AUDIT #8). Limit stated: the selection objective is in-distribution → v0.2
nested LOSO.

---

### F-2: advanced versions of course algorithms (v0.2), rewritten from a flawed draft
**Author:** Florian · **Date:** 2026-11-29 · **Module:** M5 advanced models (step 3, item 2) + nested LOSO

**Prompt 1, constrained rewrite of `models_svd_pipelines.py` (AI_AUDIT #17–#19):** a shared preamble,
then the task.
*Preamble: "Read every cited file before writing. Modify ONLY the cited files. Do not invent any
result: if you cannot run something, say so. Show the diff, then run the requested checks and paste
their output. Errors the AI already made in this project, not to be repeated: labels set to 0 by
fillna, random split on raw data, synthetic fallback data, F1 computed on Nazario / Nigerian_Fraud
(100 % phishing), hyper-parameters chosen with the held-out source in LOSO."*
*Task: "Rewrite models_svd_pipelines.py as scripts/11_advanced_models.py, modelled on 04_baseline.py.
Data: phish.data.load_split() (frozen split), column text_mask, the 6 sources; no CSV reading, no
train_test_split, no subsampling by default. Features: TfidfVectorizer(min_df=3, max_df=0.95,
sublinear_tf=True, max_features=50_000, float32), then TruncatedSVD(k), k ∈ {100, 300}, INDEPENDENT of
max_features. Models: (1) Nystroem RBF (1,000 components) + LinearSVC instead of exact SVC;
(2) RandomForest(n_jobs=1); (3) HistGradientBoosting(early_stopping=True). Hyper-parameters chosen with
phish.split.cv_folds on train only (small grid at the top of the file). Evaluation: frozen test set +
phish.split.loso_folds with full_report (recall only for Nazario / Nigerian_Fraud). Labels: assert
∈ {0,1}, never fillna. Checks: X.shape after TF-IDF and after SVD; test size = 14,278; the 6 sources in
LOSO; time and peak memory (/usr/bin/time -l) per model. Then delete models_svd_pipelines.py."*

**Prompt 2, checking the AI's claim that these algorithms were "seen in class":** *"How do you know
which ones are in my course and which are not?"* [« comment tu sais ceux qui sont dans mon cours et
ceux qui le sont pas ? »], then *"Everything from the course is in the Machine Learning folder on this
computer; find it and check."*

**Prompt 3:** *"Sessions 4 to 8 did take place; add gamma."* [« les séances 4 à 8 ont eu lieu, ajoute
gamma »]

**AI output:** `scripts/11_advanced_models.py`: one model per run; the (k, hyper-parameter) pair is
chosen by grouped 5-fold CV on the training split with the one-standard-error rule (simplest first),
evaluated once on the test set, then LOSO where the selection is **re-run inside each fold without the
held-out source** (3 inner folds), which addresses the limitation of v0.1 (AI_AUDIT #10). After
prompt 2 the AI admitted it had assumed the course content without checking; it then read the syllabus
(`Lesson1-ML_Course_Introduction.pdf` p. 3), the lesson 2 and 3 summaries and Labs 2–4. After prompt 3:
γ added to the SVM grid as `gamma_scale / k` (0.1, 1, 10; 1 = previous default), and the C grid moved
from {0.1, 1, 10} to {1, 10, 100} because the inner CV had picked C = 10, the grid edge, in every fold.

**What we verified:**
* course coverage: RBF-kernel SVM and γ are in lesson 2 (§6); random forest and gradient boosting in
  session 6, whose practical is "compare a single decision tree with Random Forest and boosting" (v0.1
  already has the single tree); TruncatedSVD is the sparse-matrix counterpart of the PCA of session 7.
  Not in the course: the Nystroem approximation, justified by the O(n²) cost of exact SVC on 57k mails;
* the generated code before running: one placeholder line that would have scored raw text with a model
  fitted on SVD features was removed;
* the asserts pass: labels ∈ {0,1}, test = 14,278, all 6 sources, held-out source absent from each LOSO
  training set; printed shapes (HGB log): TF-IDF (57,108 × 50,000) → SVD (57,108 × k) on the full
  training split, 44–47k rows × 50,000 in the CV folds; the SVD rank k does not depend on the
  vocabulary size (in one inner LOSO fold the vocabulary is 45,987 terms and k is unchanged);
* HGB: 646 s, peak RSS 1.78 GB; hold-out F1 0.976 / FPR 2.45 % (baseline 0.991 / 0.84 %); better than
  the baseline in LOSO on Ling (0.867 vs 0.820) and Nazario recall (0.731 vs 0.581), worse on the others;
* SVM without γ tuning (kept as reference): 1,717 s, peak RSS 2.72 GB; hold-out F1 0.977;
* random forest: 4,316 s, peak RSS 1.55 GB; hold-out F1 0.973 / FPR 2.68 % with train F1 1.000
  (memorises the training split); LOSO better than the baseline on Ling (0.865 vs 0.820) and Nazario
  recall (0.714 vs 0.581), worse on CEAS_08, Enron and SpamAssasin (worst F1 0.767 vs 0.795);
* SVM with the γ grid: run stopped on 2026-11-29 during its first CV stage (nothing written), to free
  memory for the ensemble before the week-3 deadline. The SVM results reported for week 3 are therefore
  those of the previous grid (C ∈ {0.1, 1, 10}, γ fixed at 1/k), while `11_advanced_models.py` now holds
  the γ grid: re-running it will not reproduce them. The γ run is planned for week 4;
* `models_svd_pipelines.py` deleted on 2026-11-29 after checking that no script imports it (still in
  the git history, commit 30a0adb).

Problem caught: the AI presented its choice of models as "seen in class" without having read the course
material, and left γ, the parameter the course singles out as controlling RBF complexity, at its
default.

---

### F-3: algorithm outside the course (fastText), after a vague prompt was withdrawn
**Author:** Florian · **Date:** 2026-11-29 · **Module:** M6 out-of-course model (step 3, items 6–8)

**Prompt 1 (withdrawn):** *"Write every piece of code you can that week 3 asks for, even if it can only
be run later; I will review it afterwards."* [« fais tous les codes que tu peux et qui sont demandés dans
le week 3 … je les relirai après pour vérifier »]. The AI wrote five scripts, two of which (a measure of
the limitation, a Lab 4 feature-selection study) the step-3 guidelines do not ask for. All five were
moved out of the repository before any full run.

**Prompt 2 (used):** the F-2 preamble, then *"Write a single file, scripts/13_fasttext.py, with the same
structure and asserts as scripts/11_advanced_models.py. Do not modify src/phish/ or requirements.txt.
Model: supervised fastText on text_mask, with the library's default hyper-parameters except subwords
(minn=3, maxn=6, Bojanowski et al. 2017) and word bigrams (wordNgrams=2, Joulin et al. 2017); thread=1
and a seed for reproducibility. No tuning. Evaluation: frozen hold-out, F1 on the training split to judge
overfitting, then LOSO. Results in reports/tables/fasttext_results.csv, hold-out predictions in
pred_fasttext_test.parquet. Install fasttext in .venv and give the installed version; if installation
fails, stop and say so. Checks: py_compile, then the full run with its time and peak memory."*

**AI output:** `scripts/13_fasttext.py`; fasttext 0.9.3 installed in `.venv`.

**What we verified:**
* the defaults the model actually trained with, read on the fitted object (lr 0.1, dim 100, epoch 5,
  minCount 1, softmax loss), and that only minn, maxn and wordNgrams differ; `requirements.txt` unchanged;
* two trainings with thread=1 and the seed give identical probabilities;
* in fasttext 0.9.3, `predict()` on a single string fails with NumPy 2 (`np.array(copy=False)`); the
  script always passes a list, which goes through another code path;
* on a 1,800-mail sample every probability stayed at 0.50 (no learning with the default 5 epochs); on
  15,000 mails it learns. This was a check of the code, not a result;
* full run: 539 s, peak RSS 2.30 GB; asserts pass. Hold-out F1 0.958 / FPR 4.32 % (baseline 0.991 /
  0.84 %), train F1 0.962: train and test scores are almost equal, so the default 5 epochs underfit
  rather than overfit. LOSO F1: CEAS_08 0.903, Enron 0.800, Ling 0.791, SpamAssasin 0.633 (FPR 29.2 %);
  recall Nazario 0.749 (baseline 0.581), Nigerian_Fraud 0.981. Better than the baseline only on Nazario,
  the most recent phishing; tuning the number of epochs would need a nested selection (week 4).

Problem caught: the vague first prompt produced more code than the guidelines require (the project was
drifting towards a research study); the precise second prompt limits the work to the required model.

---

### F-4: ensemble learning by soft voting of models with different inputs
**Author:** Florian · **Date:** 2026-11-29 · **Module:** ensemble (step 3, item 5)

**Prompt:** the F-2 preamble, then *"Write a single file, scripts/12_ensemble.py, modelled on
scripts/11_advanced_models.py: load_split(), loso_folds(), full_report, the same asserts (labels ∈ {0,1},
test = 14,278, 6 sources, held-out source absent from the LOSO training set). Do not modify src/phish/ or 11.
Soft-voting ensemble (mean of the probabilities, threshold 0.5) of 3 models that differ in algorithm AND in
input: logistic regression on word TF-IDF (text_mask), logistic regression on character 3-5-gram TF-IDF,
HistGradientBoosting on the 8 statistics of phish.features.EmailStats. Hyper-parameters fixed a priori at the
top of the file, no tuning, so that no test set is used to choose. Vectorisers fitted on the training part
only. Evaluation: frozen hold-out, then LOSO (recall only for Nazario and Nigerian_Fraud). For comparison,
also give the score of each of the 3 models alone. One results file, reports/tables/ensemble_results.csv,
and the hold-out predictions in pred_ensemble_test.parquet (columns source, label, score, yhat). Checks:
py_compile, a test on a small real sample (saying that it is not a result), then the full run with its time
and peak memory (/usr/bin/time -l). If 11 is still running, give me the free memory before launching and
wait for my approval."*

**AI output:** `scripts/12_ensemble.py`. Fixed settings: scikit-learn defaults for the classifiers (C = 1),
the TF-IDF settings already used in 11 (words) and in the AutoML char option (characters).

**What we verified:**
* the asserts and the protocol against 11; each vectoriser is fitted on the training part only; the
  8 counts of `EmailStats` are computed per mail, nothing is learned from the data;
* on a 6,000-mail sample (a check of the code, not a result): every member returns one probability in
  [0, 1] per test mail and the vote equals the mean of the three;
* the full run was held back while 11 was running (2.5 GB of free RAM; the character TF-IDF is the
  memory-heavy step of AI_AUDIT #21);
* full run (launched after 11 was stopped, with the author's approval): 508 s, peak RSS 2.46 GB;
  asserts pass. Hold-out F1 / FPR: word LR 0.980 / 2.01 %, char LR 0.980 / 2.13 %, boosting on counts
  0.850 / 11.34 %, vote 0.981 / 1.69 % (better than each member). LOSO F1 of the vote: CEAS_08 0.945
  (best of all models), Enron 0.786, Ling 0.857, SpamAssasin 0.798; recall Nazario 0.675, Nigerian_Fraud
  0.986. On Enron the vote is below the word LR alone (0.786 vs 0.828): with equal weights the weak
  boosting member (Enron F1 0.554) pulls it down, so weighting or stacking is the next step (week 4).

---

### F-5: week 4, operating point at a fixed FPR and 1,000-word vocabulary
**Author:** Florian · **Date:** 2026-12-10 · **Module:** week 4 (spec objectives 4 and 5, final report, slides)

**Prompts (Claude Code, in French):** *"il reste quoi a faire avant la fin du projet ?"*, then *"je vais pas
avoir beaucoup de temps pour rebosser sur le projet donc je veux juste faire la week 4, faire les modifs
rapides si y'en a et etre pret pour ma presentation qui est demain"*. These prompts are **under-specified**
(no model, metric or leakage constraint named). The constraints were therefore taken from our own documents,
which the AI read first: the specification (objective 4: at most 1,000 words with at most 1 F1 point lost;
objective 5: threshold for FPR ≤ 1 %), the "Planned for week 4" list of the week-3 report, and the protocol
of `src/phish` (frozen split, `loso_folds`, `full_report`).

**AI output:** `scripts/15_operating_point.py`, `scripts/16_feature_selection.py`, the slides, and
`reports/latex/week4_final_report.tex`: first a week-4 section and conclusion added to the week-3 report,
then (2026-12-10) the whole report rewritten to retrace weeks 1-4 from the weekly reports, and a
consistency audit of the repository (README, governance files, spec vs delivered work).

**Design choices to defend (checked against leakage):**
* the threshold is the (1 − f) quantile of the scores of legitimate mail on **out-of-fold** predictions of
  the training data (5 grouped folds for the hold-out, 3 in each LOSO fold), never on the test set or the
  held-out source;
* χ² selection is fitted inside each training fold (TF-IDF refitted per fold); the Lasso C is the largest
  grid value with ≤ 1,000 non-zero weights **on the training split only**, then reused in LOSO
  (560–1,007 words depending on the fold);
* the comparison with the week-3 models at equal FPR is approximate: their LOSO scores were not saved,
  so only the baseline is re-thresholded.

**What we verified:** both scripts ran on the full data (15: 3 min; 16: 2 min, 8 GB laptop);
hold-out at the 1 % budget gives FPR 0.75 % and recall 0.990; every number of the week-4 section and
slides was compared with `operating_point.csv` and `feature_selection.csv`. The result **contradicts our
week-3 interpretation** (Nazario gains of smoother models): at equal hold-out FPR the baseline recalls as
much of Nazario. *To do by the team before the defence:* re-read both scripts line by line.

---

## Ambroise

### A-1: visualisation data for model selection

**Author:** Ambroise

**Prompt:** *"Make me a code that does data visualisation to help me choose a model. For that I chose the metrics and give me the confusion matrix, F1 score (plus F0.5 and F2), number of duplicates, number of phishing and legitimate emails, and number of missing values. You can add other metrics while justifying their importance."* ["fait moi un code qui permet de faire de la visualisation de données pour m'aider à choisir un modelèle, pour cela j'ai choisis les metrique suivante et donc fait mo matrice de confusion, f1 (+f0,5 et f2) score, le nombre de doublons, le nombre d'email de phising et réel, le nombre de valeurs manquant. Tu peux ajouter d'autre metrique en justifiant leurs importances."]

**AI output:** Python script generating comparison tables and summary metrics (including precision, recall, F1, F2, MCC, PR-AUC, ROC-AUC, FPR @ 95% recall, and a comparative table across baseline, cross-corpus, and adversarial-evasion settings), alongside data-count summaries. `metrics_evaluation.py`, `data_profiler.py`, `demo_metrics.py`

**What we verified:** checked the displayed metrics and counts against the dataset/evaluation logic and verified which indicators actually help compare models rather than relying on a single score.
A later code review found three flaws in the generated `demo_metrics.py` (random split on raw data,
silent synthetic fallback, an invented "attack" row); they are documented and fixed in AI_AUDIT #11.

---

### A-2: translation and rewriting in English (prompts in French, responses in English)

**Author:** Ambroise

**Prompt examples:**

* Translation: *"Traduis ce paragraphe ... sur ... en anglais clair et naturel, tout en restant précis, corrige mes fautes d'orthographe et grammaire, tu peux changer le mot si j'ai pas utiliser le bon et réponds uniquement en anglais."*
* Rewriting: *"Réécris ... de manière plus précise et fluide pour un rapport de machine learnig, en gardant l'exactitude et la précision, et réponds en donnant uniquement ta réponse en anglais."*

**AI output:** English translations and reformulated paragraphs adapted to technical documentation and report prose, while preserving key terms and reported values.

**What we verified:** re-read every translated and rewritten passage to ensure the meaning, technical accuracy, and numbers matched the French source and underlying results.

---

## Dylan

### D-1: Data leakage verification 
**Author:** Dylan · **Date:** 2026-11-22

**Prompt:** *"You are an expert data analyst. Within the code, can you catch any data leakage?"*

**AI output:** "I found no direct train-to-test leakage in the main hold-out path (01, 02, 04, 05, 05c). There are several softer leaks and fragilities, mostly in the leave-one-source-out (LOSO) evaluation.

#### What is clean
- **Dedup and split:** Near-duplicate clusters are removed before splitting, and `02_split.py` asserts that no cluster or normalised text crosses the split.
- **Vectorizers:** They are fitted on the training fold only. This holds in 04 (CV, final fit, LOSO) and in 05 (`fold_features` fits on `folds[k][0]`).
- **Model selection:** C in 04 and the Optuna search in 05 use only the training split. Test is touched only after selection.
- **Shortcut test (03):** It uses training data only, with scalers and vectorizers inside the CV pipelines.

#### Flaws analysis

**1. LOSO uses hyperparameters selected on the held-out source (05, 05c, 04)**
- This is the most significant issue. C in 04 and the whole AutoML config in 05 were selected by CV on training data from all six sources.
- Then LOSO claims to measure generalisation to an unseen source, but the held-out source's training-split rows already influenced the choice of model family, n-grams, masking, C and so on.
- Your docstring acknowledges this. In practice it means LOSO numbers are optimistic, particularly for the AutoML model, which has far more selected degrees of freedom than the baseline's single C. So the AutoML-vs-baseline LOSO comparison is biased in favour of AutoML.
- The fix is nested LOSO selection, as planned for v0.2.

**2. The 04 near-duplicate inflation experiment reuses `best_C`**
- `best_C` was chosen using the main train split, which overlaps with the new random-split test rows (`m_te`). It is one scalar in a diagnostic, so the impact is small, but those rows are not truly unseen.

**3. Fragile positional alignment of `split.csv`**
- Every script does `df[split.split.values == "train"]`. That relies on `corpus.parquet` having exactly the same row order as when `02_split.py` ran.
- If 01 is re-run with any change in dedup order, the train/test labels silently misalign and you get real leakage with no error. The assertions in 02 only run at split time.
- Fix: merge on `(source, row_in_source)` and assert the cluster disjointness check in every downstream script.

**4. Dedup guarantees are only as good as the clustering threshold**
- The disjointness assertion covers only the clusters your algorithm found. Near-duplicates below the similarity cutoff (templated spam, forwarded or quoted Enron threads, Nigerian-fraud variants) can still straddle train/test and across sources in LOSO.
- A quick empirical check is to compute nearest-neighbour cosine similarity from each test email to the train set and look at the upper tail.

**5. Selection optimism and post-hoc choices in 05b**
- `cv_f1` is the best of 34 trials chosen on one 20k subsample with 3 folds, so it is biased upward. Don't report it as an estimate of performance.
- The tie-break "in favour of ridge_lsq as recorded" is a manual choice. Make sure it was fixed before looking at any test or LOSO result. Scores tied at 4 decimals are essentially noise-level differences. Also check that run 1's test results did not influence the decision to restart with the modified search space.
- The replay-consistency check compares only the model family, so it is a weak check. The recomputed CV F1 is the real verification.

**6. Repeated use of the test set**
- 05 prints hold-out results for all families, 05c re-evaluates, and 04 shows test diagnostics. Selection is by CV, so nothing is leaking in code. But if you ever pick or tweak anything after seeing those numbers, the test set stops being a clean estimate."

**What we verified:** each point was checked against the code before being accepted or rejected.
* "What is clean": confirmed. `02_split.py:24-25` asserts that no near-duplicate cluster and no
  normalised text is on both sides of the split (re-run on 2026-11-29: both hold, 57,108 / 14,278);
  vectorisers are fitted on the training fold only in `04` (line 43) and `05` (`fold_features`, line 54).
* Point 1 (selection on all sources reused in LOSO): confirmed, became AI_AUDIT #10. Measured for the
  baseline with `09_sensitivity_checks.py`: re-selecting C without the held-out source changes LOSO F1
  by at most 0.005. Not measured for AutoML; the week-3 models (`11`) re-select inside each LOSO fold.
* Point 2 (inflation test reuses `best_C`): confirmed in `04` (line 127); it only affects a diagnostic.
* Point 3 (positional alignment of `split.csv`): confirmed in `load_split()`, became AI_AUDIT #20. On
  2026-11-29 the source and row number of all 71,386 rows of `split.csv` match `corpus.parquet`.
* Point 4 (near-duplicates below the 0.8 threshold): not measured; kept as a known risk.
* Points 5 and 6: the 05b CV F1 is not reported as a performance estimate, and no model was chosen on
  the test set.

### D-2: Flaw verification 
**Author:** Dylan · **Date:** 2026-11-22

**Prompt:** *"You are an expert data analyst. Can you catch any major error or flaw with the code?"*

**AI output:** "
#### Major

**1. The AutoML-vs-baseline LOSO comparison is not like-for-like (05, 05c vs 04).**
- The `05c` docstring says "same protocol as the baseline, so directly comparable". The hold-out comparison is fair, because the test split is untouched during selection.
- The LOSO comparison is not fair. The AutoML search chose text variant, n-grams, char features, model family and about 8 other knobs by CV over all six sources. The baseline tuned only one hyper-parameter, C.
- The search includes `text_mask` vs `text_min`, which is exactly the lever against the source shortcut your `03` script measures.
- So the held-out source was seen during selection, and AutoML had far more degrees of freedom to exploit it. Its LOSO numbers will be optimistic relative to the baseline's.
- You document this as a "known limitation", but the `05c` docstring still claims comparability. Either do nested LOSO now, or label the LOSO numbers as non-comparable.

**2. Post-hoc, result-dependent selection in `05b`.**
- `sorted(ok, key=(-cv_f1, model != "ridge_lsq", trial))` hard-codes a preferred family into the tie-break. A tie within 4 decimals of a noisy 3-fold CV is not a real tie. Choosing the winner this way is selection by preference, then presenting it as "best".
- The baseline uses a one-standard-error rule, while AutoML uses argmax of a noisy CV. With 34 trials, 6 families and about 8 dimensions, the top configs are almost certainly within noise (`cv_f1_std` is computed but never used). The reported `cv_f1` is therefore an optimistic maximum. Apply the same 1-SE rule to both.

**3. The "exact" replay is weaker than claimed (`05b`).**
- The replay only checks that the model family matches at each step, not the full params.
- `t.report(value, 1)` hard-codes step 1 for every pruned trial. Pruning can also occur at step 2, and TPE ranks pruned trials by (step, value), so the history you feed it differs from the original.
- Values are the rounded 4-decimal log values, not the originals.
- Divergence could silently change later parameters. Only the top 3 by logged score are re-verified, so a better trial whose params were reconstructed wrongly would be missed.
- If none of the top 3 reproduce, `sorted(ok)[0]` raises an IndexError.

**4. Scores are not comparable across models (`05c`/`05`, check `metrics.py`).**
- The baseline passes `predict_proba`, with a 0.5 threshold, into `full_report`, which also reports Brier and calibration.
- `scores()` for ridge, SVM and Huber-SGD returns decision-function values. A Brier score or reliability diagram on those is meaningless, and a "0.5" cut-off on them is not the same operating point.
- Only AUC, F1 and recall are comparable here. Calibrate these models or drop the Brier comparison.

**5. Label noise from de-duplication (`01`).**
- You count `label_conflict_groups` and `label_conflict_clusters`, then keep the first row anyway. Which label survives depends on file-load order.
- Cross-source duplicates also get attributed to whichever source loads first, which biases per-source composition and LOSO.
- Drop conflicting groups, or vote on the label.

#### Moderate

**6. Single-class LOSO folds.** Nazario is 100% malicious, so AUC is undefined (check whether `full_report` raises or returns NaN) and precision is trivially 1. F1 reduces to recall, so averaging F1 across folds mixes incomparable quantities. Report recall only for such folds, and don't average them.

**7. Hyper-parameter transfer from a 20k subsample to the full training set.** `min_df`, `max_features`, `C` and `alpha` interact with sample size. The best settings at 20k are not necessarily the best at full scale. Re-tune at full size, at least for the winning family.

**8. Fragile alignment.** `split.csv` is joined to `corpus.parquet` purely by position (`split.split.values == "train"`). If `01` is re-run, row order can change and the split silently misaligns. `02`'s leakage asserts only run on its own in-memory frame. Join on `(source, row_in_source)` instead.

**9. Possible model/feature incompatibility (check `features.py`).** ComplementNB needs non-negative inputs, as does `chi2` selection. `use_stats=True` with StandardScaler produces negatives. If `build_head` doesn't handle this (for example with a MinMax scaler), those trials fail or are skipped, and TPE explores a smaller space than you think.

#### Minor
- `rng = np.random.default_rng(...)` in `05` is unused.
- `study.best_trial` inside `_log` raises if no trial has completed yet.
- `Parallel(n_jobs=2)` pickles the whole `df` and `tr` per worker, which is risky on a 7 GB box.
- `03` shows the source is predictable, but not that the classifier uses it. LOSO is the right test, which is another reason to fix point 1.

If you only fix one thing, fix #1 (nested LOSO selection), because it determines whether your generalization claim holds."

**What we verified:** each point was checked in the code; three were wrong.
* Confirmed: #1 (the `05c` docstring still says "same protocol as the baseline" although the AutoML
  configuration was selected on all six sources, AI_AUDIT #10); #2 (`05b` lines 97-98 break ties in
  favour of `ridge_lsq`, and AutoML uses the argmax, not the 1-SE rule); #3 (`05b` line 45 reports every
  pruned trial at step 1; the recomputed CV F1 of the top 3, 0.9827, is the real check, AI_AUDIT #8);
  #7 (the search runs on a 20k subsample, stated as a limitation); #8 (AI_AUDIT #20); minor: `Parallel(n_jobs=2)`
  in `05` (line 127), the memory problem of AI_AUDIT #21.
* Already handled in the code: #4, the Brier score is only computed when the scores lie in [0, 1]
  (`metrics.py:38`); #6, single-class LOSO folds return recall only (`metrics.py:26-27`).
* Wrong: #5, there is no label conflict to resolve (`audit_duplicates.csv`: 0 conflicting groups and
  0 conflicting clusters); #9, the hand-made counts are scaled with `MaxAbsScaler` and are all ≥ 0
  (`features.py:69`), so ComplementNB and chi2 never receive negative values; minor, there is no `rng`
  variable in `05`.

### D-3: Features integration flaw 
**Author:** Dylan · **Date:** 2026-11-22

**Prompt:** "A flaw I see with the model is the string parsing and feature selection. In theory, if a never-before-seen word appears in a future mail, our model won't know how to handle it. What solutions or alternatives can you suggest?"

**AI output:** "You're right to worry, but the behavior is more specific than "doesn't know how to handle it." `TfidfVectorizer` doesn't crash on unseen words, it silently drops them. The email is scored only on the words the model already knows. This is harmless for ordinary drift (a new product name in a legitimate email) but dangerous for adversarial cases, where a spammer obfuscates tokens ("v1agra", "p@ypal", zero-width characters) so the key signal falls out of vocabulary. Your `chi2` selection with `select_frac=0.2` and `min_df` make this worse, since they deliberately discard rare tokens.

**Cheap fixes within your current stack**

1. **Character n-grams.** You already have `use_char` in the search space. Char n-grams (3-5, `analyzer="char_wb"`) let "paypa1" still share most of its n-grams with "paypal". This is the most direct answer to your concern. Consider forcing it on rather than leaving it to TPE, since your in-distribution CV objective won't reward robustness to unseen words.
2. **HashingVectorizer.** There is no stored vocabulary, so every token maps to a bucket. Unseen words still collide into some bucket instead of vanishing, and it's stateless and memory-light (helpful on your 7 GB box). The cost is lost interpretability: you can't inspect top tokens as in `04`, and collisions add noise.
3. **More normalization.** Extend your masking beyond URL/email/digits: map leetspeak and homoglyphs to ASCII, strip zero-width and Unicode tricks, collapse repeated characters ("freeeee" to "free"), and add a rare-word placeholder (anything with document frequency below a threshold becomes `<RARE>`). The model then learns that a lot of rare tokens is itself a signal.
4. **Structural features.** Rate of out-of-vocabulary tokens, fraction of uppercase, URL count, and HTML/script presence. These don't depend on specific words, so they generalize across drift. Your `use_stats` option is a start.

**Heavier alternatives**

5. **fastText-style subword embeddings.** Words are represented as sums of their character n-gram vectors, so an unseen word still gets a meaningful vector. A good middle ground: small, fast, CPU-friendly.
6. **Pretrained transformer embeddings or fine-tuning** (DistilBERT, MiniLM, or a multilingual sentence encoder). WordPiece/BPE tokenization has essentially no OOV problem, and pretraining gives semantic knowledge of words never seen in your corpus. Tradeoffs are compute, and that long emails need truncation or chunking (you already cap at `MAX_CHARS`). A common compromise is frozen embeddings plus logistic regression, which keeps your pipeline and evaluation protocol intact.
7. **Ensemble.** Combine TF-IDF+LR (strong on known vocabulary, interpretable) with a char-level or embedding model (robust to novelty). Errors tend to be uncorrelated.

**Measure it before fixing it**

- Compute the **OOV rate** per held-out source in your LOSO loop (fraction of test tokens not in the training vocabulary) and plot it against the F1/recall drop. If they correlate, you have evidence that vocabulary is the bottleneck. If not, the shortcut/source problem from `03` matters more.
- Run an **obfuscation stress test**: perturb the test spam (leetspeak, inserted punctuation, synonym swaps) and compare recall across models. Word TF-IDF will degrade the most, char n-grams and embeddings the least.
- For deployment, monitor OOV rate and score distribution over time, and plan periodic retraining. No static vocabulary survives indefinitely, since spam is adversarial and non-stationary.

If I had to pick one path: force char n-grams on, add the normalization and structural features, and run the obfuscation test. If recall still collapses on unseen sources, move to frozen sentence embeddings plus a linear head."

**What we verified:** a flaw regarding model generalization and ideas to fix it. The most promising solution is using character n-grams.

### D-4: char n-grams implementation attempt 
**Author:** Dylan · **Date:** 2026-11-22

**Prompt:** "Let's implement the character n-gram strategy. Provide a modified version of the code with all the relevant changes."

**AI output:** `features_char.py`, `text_norm.py`, `obfuscate.py`, `data_io.py`, `05_automl_v02_char.py`, `05d_eval_char.py`

**What we verified:** an attempt to correct the flaw; we didn't keep the draft because of compatibility issues (the code was generated on partial context) and we decided to keep the model simpler without these implementations.


---

## Disclosure of other AI-assisted work (not high-stakes, listed for completeness)

| File / change | AI contribution | Human check |
|---|---|---|
| `scripts/06_summary_figures.py`, `07_latex_tables.py`, `src/phish/viz.py` | figure and LaTeX-table boilerplate | figures read, axes and units checked; tables compared with the CSVs |
| `scripts/01_audit_and_build.py` (2026-11-22) | date-parsing fix; behaviour-preserving simplification (one `groupby`, dead code removed) | 01–03 re-run in an isolated copy: all 11 output tables byte-identical to the previous run |
| `scripts/03_shortcut_test.py`, `04_baseline.py`, `src/phish/features.py` (2026-11-22) | `random_state` added to liblinear models (good practice; no measurable effect: 03 tables byte-identical with and without it) | re-run of 03 in an isolated copy |
| `requirements.txt`, `.gitignore`, `run_all.sh` (2026-11-22) | conflict markers removed, ignores, pipeline order | `pip install -r` in a clean `.venv` |
| `ai-governance/CONTRIBUTIONS.md` (2026-11-22) | draft of the module split | module owners chosen by the team |
| `src/phish/text.py` masking prototype (AI_AUDIT #9, not applied) | proposed v0.2 masking | per-source parity measurements |
| `scripts/09_sensitivity_checks.py` (2026-11-22) | nested-C LOSO, non-ASCII and cross-source checks (AI_AUDIT #10 and null results) | numbers read and compared with `baseline_results.json` |
| `scripts/07_latex_tables.py` text macros, report and README rewording (2026-11-22) | every number of the prose generated from result files (AI_AUDIT #12) | static check: all 51 macros defined; sentences re-read against the tables |
| `reports/latex/main.tex`, `automl_discussion.tex` (2026-11-22; renamed `week2_report_full.tex`, `week2_automl_discussion.tex` in week 4) | report shortened (~20 %) and rewritten in plainer English; content, tables, figures and numbers unchanged | labels, references, citations and macros checked; every sentence re-read by the team before submission |
| `demo_metrics.py` (2026-11-22) | frozen split, no synthetic fallback, fake attack removed (AI_AUDIT #11) | old and new versions run side by side |
| Week-3 report text (2026-11-29) | fact-check of the Gemini draft (list of false claims with the file or table that disproves each, AI_AUDIT #23); draft of the step-3 sections (limitation, advanced models, plan corrections, analysis, ensemble, fastText and references, comparison table) | text re-read and rewritten by Florian; every number re-checked against `baseline_results.json`, `automl_best_results.json`, `advanced_holdout.csv`, `advanced_loso.csv`, `ensemble_results.csv`, `fasttext_results.csv`; both references checked |
| `scripts/14_significance.py` (2026-11-29) | bootstrap CIs, McNemar with Holm correction and Wilson CIs from the saved predictions (no refit) | script asserts that recomputed F1/FPR equal the saved results for all 7 models; Holm step checked on a textbook example |
| `demo_predict.py` (2026-12-11, Imene) | live demo for the oral defence: baseline trained on the frozen training split, four prepared e-mails (the last one is the parcel scam with an Enron signature added, to show the source shortcut), words that push the decision | run before the defence: the four scenarios give P(phishing) 1.00 / 0.00 / 1.00 / 0.14, as shown on the slides |
| `ai-governance/*.md` (2026-11-29) | factual corrections (a wrong variable name, fixes marked as applied that were only planned, line references), drafts of F-2 to F-4 | each change re-read against the code; points needing a team decision left open |
