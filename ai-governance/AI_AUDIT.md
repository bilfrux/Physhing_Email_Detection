# AI_AUDIT.md: "Catch & Correct" report

Tools used: Claude (Anthropic) and Gemini (Google, see #23), as engineering accelerators for boilerplate code, EDA drafting and
literature search. Every item below is a case where the AI-generated logic was **wrong or unsafe**,
how we caught it (with evidence), and the version that fixed it. Every number here can be regenerated
with `run_all.sh`.

---

## 1. Masking regex silently missed every URL in Enron and Ling → a *new* source shortcut

| | |
|---|---|
| **AI output (v0.1.0)** | `clean_text()` replaced URLs with `urltoken` using `https?://\S+ \| www\.\S+`. |
| **Flaw** | Enron and Ling are distributed *pre-tokenised* (`http : / / www . pharmacy . com`). The regex matched **0 %** of their links, while it matched the raw corpora correctly. The model would have learned "contains `urltoken`" = "not Enron/Ling", so the masking step meant to *remove* a source artefact would have *created* one. |
| **How we caught it** | Per-source sanity check: share of e-mails containing `urltoken` vs share containing `http`/`www` in the raw text. |
| **Evidence** | Old detection rate: Enron 0.000, Ling 0.000 vs raw 0.204 / 0.398. New: 0.199 / 0.395 (CEAS, Nazario, Nigerian, SpamAssassin unchanged). |
| **Fix (v0.1.1)** | Added `_URL_SPACED` and `_EMAIL_SPACED` patterns in `src/phish/text.py`; the rates now match the raw `http` rate for every source. |
| **Lesson** | Any preprocessing step must be validated **per source**, not only globally. |

## 2. The week-1 evaluation plan proposed "train on 5 sources, test on the 6th" for all six sources

| | |
|---|---|
| **AI output (week-1 spec)** | Six leave-one-source-out folds, each reporting accuracy / F1. |
| **Flaw** | Nazario and Nigerian_Fraud contain **only malicious e-mails** (100 % label 1). On those folds precision is trivially 1, and F1 and FPR are undefined or meaningless (there are no negatives). Reporting F1 there would have inflated the average. |
| **How we caught it** | Class composition per source (Table `audit_composition.csv`, Fig. 1) and cross-check with Bhuiyan & Bhuiyan (2026), who exclude these two corpora from held-out binary testing. |
| **Fix** | `src/phish/split.py::loso_folds` + `metrics.full_report`: the 4 binary sources get full metrics; the 2 positive-only sources get **recall only** (detection rate). |

## 3. The regularisation grid stopped at the optimum → boundary solution, memorisation not flagged

| | |
|---|---|
| **AI output (v0.1.0 of `04_baseline.py`)** | Grid `C ∈ {0.01 … 100}`, choose `argmax(mean val F1)`. |
| **Flaw** | The argmax was **C = 100, the last grid point** (so the optimum may lie outside the grid), and training F1 was 1.000 (pure memorisation), while validation F1 was flat from C = 10 upward (differences smaller than the fold standard deviation). Picking the argmax means picking noise and the least-regularised model. |
| **How we caught it** | Validation curve with train and validation F1 and their std (Fig. 5). |
| **Fix (v0.1.1)** | Grid extended to 1000 and **one-standard-error rule**: pick the most regularised C whose mean validation F1 is within one SE of the best → C = 30 on the machine that produced the first results (argmax 300, validation F1 0.9888 vs 0.9885); C = 100 when re-run in the pinned environment (argmax 300, 0.9889 vs 0.9887), see #8. Either way the selected C is far more regularised than the argmax and statistically equivalent to it. |

## 4. Text cleaning kept underscores → "_____" separator lines became the top Nigerian_Fraud feature

| | |
|---|---|
| **AI output** | `[^a-z0-9_ ]` as the "non-word" class (underscore kept because it is part of `\w`). |
| **Flaw** | The shortcut test listed `___________…` as the most source-identifying token for Nigerian_Fraud and `_nextpart_` for SpamAssassin: formatting debris, not content. |
| **How we caught it** | `scripts/03_shortcut_test.py` prints the top tokens that identify each source. |
| **Fix** | Underscore removed with the other punctuation (`src/phish/text.py`). |

## 5. Using the pre-merged `phishing_email.csv` (the obvious, AI-suggested input)

| | |
|---|---|
| **AI output** | Load `phishing_email.csv` (82,486 rows, columns `text_combined`, `label`). |
| **Flaw** | No `source` column, so leave-one-source-out and the shortcut test are impossible. Its text was already transformed by the dataset authors (lower-casing, stop-word/punctuation removal: first row reads `hpl nom may 25 2001 see attached file hplno 525 xls…`), so our own preprocessing choices would be unauditable. |
| **Fix** | Rebuilt the corpus from the six per-source CSVs (`src/phish/data.py::load_sources`); row and label counts verified identical (82,486 = 42,891 + 39,595). |

## 6. AutoML search space: linear SVM with C up to 1000 → non-convergence and an unbounded search

| | |
|---|---|
| **AI output (run 1 of `05_automl_v01.py`)** | Same C range `[1e-2, 1e3]` for logistic regression and linear SVM, no time budget. |
| **Flaw** | liblinear's linear SVM does not converge for large C on 100k+ sparse features (`ConvergenceWarning`). Those trials took 200+ s each (vs ~10 s), and a non-converged model is not the model we think we evaluate. The search had no time budget, so the run had no predictable end. |
| **How we caught it** | Per-trial log (`log_05_run1_aborted.txt`): trial durations jumped from ~10 s to 245 s and 214 s on `linear_svm` trials, with liblinear warnings. |
| **Fix (run 2)** | Linear SVM C capped at 100, `timeout = 25 min` on the search, family refits in parallel. Run 1 was aborted after 35 trials (log kept: `log_05_run1_aborted.txt`). |
| **Follow-up** | Run 2 was also stopped manually after 34 trials, before it saved its trials (the script only wrote results at the end, a second flaw). We recovered the parameters by replaying the deterministic TPE sampler on the logged history (`05b_recover_best.py`) and **re-computed** the CV score of the 3 best configurations: all match the log to 4 decimals. Lesson: persist every trial as it completes (Optuna SQLite storage) — planned for v0.2. |

---

### Checks that the AI proposed and that turned out *not* to matter (reported for honesty)

* **Near-duplicate leakage.** 13,314 rows belong to near-duplicate clusters (e.g. 3,919 copies of
  fake "CNN Alerts" / "CNN.com Daily Top 10" spam in CEAS_08). We expected a random split to inflate
  scores. Measured effect on the exact-dedup corpus: F1 0.9907 (random split, 1,290 clusters crossing)
  vs 0.9907 (grouped split, 0 crossing). **No measurable inflation for this model.** We keep the
  grouped split anyway (it costs nothing and closes the leakage path by construction). Note: on the final de-duplicated corpus every cluster holds one e-mail, so the grouping is
  redundant there; it only matters when near-duplicates are kept.
* **Non-ASCII characters dropped by the cleaning.** We suspected this might explain part of the low
  Nazario recall. Measured (`check_nazario_nonascii.csv`): only 27 Nazario e-mails (1.9 %) are mostly
  non-ASCII; their recall is 0.41 vs 0.58, which moves the overall Nazario recall by 0.3 points.
  **Not the explanation.**
* **Cross-source near-duplicates.** The kept copy is the one of the first source in the list, so 402
  SpamAssassin e-mails (7.1 %) and 121 Nigerian_Fraud e-mails (3.7 %) are counted in Enron. No leakage
  (no e-mail on both sides of a split), small composition change, now stated in the report.

## 7. Reproducibility: version-dependent date parsing, a wrong `pip`, and a false alarm on a pinned version

| | |
|---|---|
| **AI output** | (a) `pd.to_datetime(df["date"], errors="coerce", utc=True, format="mixed")` in `01_audit_and_build.py`. (b) Advice to run `pip install datasketch optuna`. (c) While checking `requirements.txt`, the claim that `optuna==5.1.0` "does not exist on PyPI". |
| **Flaw** | (a) RFC-2822 dates ending in a zone comment such as `+0100 (CET)` were mishandled in two version-dependent ways. With pandas 2.2 (installed on a team laptop), 149 of them make `to_datetime` **crash** (`AttributeError ... total_seconds`) despite `errors="coerce"`, so `run_all.sh` stopped at step 1. With the pinned pandas 3 they did not crash but were **silently coerced to NaT**: 165 parseable dates were lost, which inflated the "unparsed" rate (Nazario 1.9 % instead of 0.2 %, SpamAssassin 3.5 % instead of 1.4 %). (b) On that laptop `pip` belongs to a Python 3.9 install, not to the Anaconda Python that runs the scripts, so the packages would have been installed in the wrong interpreter. (c) The "missing version" was an artefact of querying that same wrong `pip` (it only lists versions compatible with Python 3.9); all pins exist. |
| **How we caught it** | Running `run_all.sh` on a second machine (traceback); comparing the parsed years with and without the fix under pandas 3 (165 rows differ, all previously NaT); `which pip` vs `which python`; re-querying PyPI with `python -m pip index versions`. |
| **Fix** | (a) Strip the trailing parenthesised comment before parsing (the numeric offset already carries the zone). Works under pandas 2 and 3; the year quantiles (p05 / median / p95) of every source are unchanged, only the unparsed rates drop to their true values (Fig. 4 regenerated). (b)+(c) `requirements.txt` repaired (conflict markers removed, `kagglehub` added) and documented with `python -m pip install -r requirements.txt`; a `.venv` built from the exact pins reproduces the pipeline. |
| **Lesson** | "It runs on my machine" is not reproducibility: re-run the whole pipeline in a clean environment built from `requirements.txt` before each submission, and verify the AI's environment diagnoses too. |

## 8. The AutoML recovery relied on a bit-exact replay of the Optuna sampler → `run_all.sh` failed on another machine

| | |
|---|---|
| **AI output** | `05b_recover_best.py` reconstructed the parameters of the stopped search by replaying the TPE sampler (seed 42) on the logged history, and **aborted** if the replay disagreed with the log. |
| **Flaw** | The replay is only bit-reproducible on the platform that ran the search. On a Mac with the same pinned versions it diverged at trial 19 (log: `decision_tree`, replay: `sgd_huber`), so `run_all.sh` stopped and no AutoML result could be regenerated. A reproducibility step that is itself not reproducible. |
| **How we caught it** | Full re-run of `run_all.sh` in a clean `.venv` built from `requirements.txt` on a second machine. |
| **Fix** | If the replay diverges, 05b falls back to the parameters recovered on the original platform (`reports/tables/automl_trials.csv`, committed), after checking that trial numbers, states, scores and model families match the log for all 34 trials. The proof that does not depend on the sampler is kept: the top-3 configurations are re-evaluated with the same grouped CV and reproduce their logged CV F1 (0.9827). Same best configuration (trial 25, ridge least-squares). |
| **Side finding** | The other regenerated numbers differ from the committed ones only in the 3rd–4th decimal (cross-platform floating point; corpus, clusters and split are identical). This is enough to move the one-standard-error choice of the baseline from C = 30 to C = 100, two values that are statistically indistinguishable (validation F1 0.9885 vs 0.9887, fold std 0.0008). Conclusions are unchanged; the report now quotes the numbers regenerated with the pinned environment. Re-run of `04` on 2026-11-29 on another Mac (`.venv` from the same pins): the rule picked C = 30 again (fold std at C = 300: 0.0009 instead of 0.0008). With the committed C = 100 the model reproduces the committed hold-out exactly (F1 0.9914, FPR 0.0084), so the committed tables were kept and only the C choice is platform-sensitive. Planned fix (week 4): break near-ties of the 1-SE rule with a tolerance instead of the 4th decimal. |

## 9. The URL/e-mail masking fix of #1 was incomplete: Enron addresses and URL fragments still identify the source

| | |
|---|---|
| **AI output (v0.1.1, `src/phish/text.py`)** | Four regexes (`_URL`, `_URL_SPACED`, `_EMAIL`, `_EMAIL_SPACED`) meant to replace links and addresses by `urltoken` / `emailtoken` in raw *and* pre-tokenised corpora. |
| **Flaw** | Still source-dependent on the pre-tokenised corpora. (a) Enron's internal Lotus Notes addresses (`vince j kaminski / hou / ect @ ect`, 19,877 occurrences) have no dot in the domain, so they are **not masked**: the "masked" text keeps employee names plus `hou`/`ect` (10.7 % of Enron mails, < 0.4 % elsewhere). (b) Paths and extensions after a spaced URL survive (`index . php` → `php`; `php`, `asp`, `href`, `htm` are among the top Enron/Ling source tokens in `shortcut_top_tokens_per_source.csv`). (c) `_URL_SPACED` swallows the word after a sentence-final period (`www . site . com . thanks` → `urltoken`), and `_EMAIL_SPACED` creates false addresses (`meeting @ 3 . 30` → `emailtoken`). |
| **How we caught it** | Per-source parity check (same idea as #1): share of mails with `emailtoken` vs share with `@` in the raw text. Enron 20.4 % vs 31.4 % (other sources within 2 points); then reading the unmasked contexts. |
| **Evidence** | Prototype fix measured on the 71,386-mail corpus: Enron `emailtoken` 20.4 % → 31.9 % (raw `@`: 31.4 %); Enron mails with `hou`/`ect` 10.7 % → 0.4 %; Ling mails with URL fragments 20.0 % → 13.8 %; raw corpora unchanged. |
| **Fix (planned v0.2, not applied in week 2)** | Undo the pre-tokenisation first, then mask with two standard regexes: join `/ : @` with their neighbours and ` . ` before a TLD or file extension (`http : / / www . x . com` → `http://www.x.com`), then `(https?://\|www\.)\S+` → `urltoken`, and `word@word(.word)*` or a Notes address `name/hou/ect(@ect)` → `emailtoken`. Simpler (2 steps instead of 4 overlapping regexes) and source-agnostic. **Not applied to the week-2 results** because AutoML v0.1 selected `text_mask`: changing it requires a new search, scheduled with the nested-LOSO search of v0.2. Expected effect to measure then: source-prediction accuracy on masked text (currently 95.0 %) and LOSO FPR on Enron. |
| **Lesson** | A fix must be re-validated with the same per-source check that found the bug, on *every* artefact type (URLs **and** addresses), not only on the example that triggered it. |

## 10. Hyper-parameters selected on all sources, then reused in leave-one-source-out

| | |
|---|---|
| **AI output (`04_baseline.py`, `05_automl_v01.py`)** | C of the baseline (and the whole AutoML configuration) chosen by CV on the training split, which contains **all six sources**, then reused unchanged in every LOSO fold. The report only flagged this for AutoML. |
| **Flaw** | Selection leakage: the hyper-parameter has "seen" the held-out source, so LOSO scores can be optimistic. |
| **How we caught it** | Reviewing which data each choice was made on, fold by fold. |
| **Evidence** | `scripts/09_sensitivity_checks.py`: C re-selected for each fold **without** the held-out source (3-fold grouped CV, same 1-SE rule). Selected C varies (30–1000), but LOSO F1 changes by at most 0.005 and FPR by at most 0.4 points (`check_loso_nested_C.csv`). |
| **Fix** | For the baseline: measured, negligible, now stated with the numbers in the report (*Risks*). For AutoML, whose search space is much larger: nested LOSO selection is item 1 of the v0.2 plan. |

## 11. `demo_metrics.py`: random split on raw data, silent synthetic data, and an invented "attack"

| | |
|---|---|
| **AI output** | `demo_metrics.py` (end-to-end metric demo). |
| **Flaw** | (a) `train_test_split` at random on one raw CSV, **without de-duplication**: near-copies of a campaign can sit in train and test. (b) If the CSV is missing, it **generates a simulated corpus** from 10 templates and carries on, so its metrics may describe fake data. (c) Invalid labels silently become 0 (`to_numeric(...).fillna(0)`). (d) The "SVM under evasion attack" row is not an attack: the probabilities of a random 35 % of phishing test mails are multiplied by 0.3 by hand (`y_proba_attacked[...] *= 0.30`), producing an invented F1 of 0.768. |
| **How we caught it** | Code review of every script that goes into the submission zip. |
| **Fix** | Loads the de-duplicated corpus and the project's frozen split (same test set as the baseline), stops with an error if they are missing, asserts labels ∈ {0, 1}; the fake attack was removed. New run: LR F1 0.980, calibrated linear SVM F1 0.983 on the frozen test (the old numbers were on SpamAssassin only, so they are not comparable). |
| **Lesson** | A demo script is part of the deliverable: a silent fallback or a simulated result is as serious as a leak, because nobody re-reads it. |

## 12. Report text with hand-typed numbers that drifted from the results (and one self-contradiction)

| | |
|---|---|
| **AI output** | Report prose and README drafted with numbers typed in (`0.9 %`, `5–23 %`, `59 %`, `FPR within 1.1 points`, `0.65 % vs 0.93 %`…), although `07_latex_tables.py` claims that "no number is typed by hand". |
| **Flaw** | After re-running the pipeline in the pinned environment (#8), several statements no longer matched the tables: Nazario recall 58 % (not 59 %), LOSO FPR 5.6–24.0 %, FPR gap to the paper 1.3 points (the claim "within 1.1 points" became **false**). The AutoML discussion also said "worse on **three** of the four binary sources" and then listed an F1 drop on **all four**. It also claimed that AutoML "trades recall for fewer false positives", but the paired bootstrap shows the FPR gain is not significant (p = 0.17). |
| **How we caught it** | `git diff` of the regenerated tables, then a sentence-by-sentence check of every number in `main.tex`, `automl_discussion.tex` (now `week2_report_full.tex`, `week2_automl_discussion.tex`) and `README.md`. |
| **Fix** | `07_latex_tables.py` now writes every **model-result** number quoted in the prose as a LaTeX macro (`tables/val_text.tex`) and the text uses them (the data-audit counts, which only change if the data changes, stay typed and were re-checked against the audit tables); the contradiction and the FPR claim were rewritten from the macros and the confidence intervals. |

## 13. Feature selection from raw text and unknown words being dropped

| | |
|---|---|
| **AI output** | "TfidfVectorizer doesn't crash on unseen words, it silently drops them." |
| **Flaw** | New words or words with different spellings will pass through and won't be caught by the model. |
| **How we caught it** | Rereading the code, prompts, and outputs we realized this flaw. |
| **Fix** | Using character n-grams to approximate words with different spellings. |

## 14. Loading only a single CSV instead of concatenating all source CSVs in a Python loop

|  |  |
| --- | --- |
| **AI output** | Data-loading snippet that read/kept only one CSV file rather than iterating over the source files and concatenating them with `pd.concat`. |
| **Flaw** | Only one CSV file was loaded into the DataFrame, silently dropping the rest of the corpus/sources before downstream processing. |
| **How we caught it** | Inspecting the loaded DataFrame / source counts and reviewing the CSV-loading loop. |
| **Fix** | Iterated over the target CSV files in a Python loop and concatenated the resulting DataFrames with `pd.concat` (keeping `ignore_index=True` / source tracking as needed). |

## 15. Brute non-ASCII stripping in `text.py` without Unicode normalisation

|  |  |
| --- | --- |
| **AI output (`src/phish/text.py`)** | `_NOT_WORD = re.compile(r"[^a-z0-9 ]+")` and `re.sub(r"[^a-z0-9]+", " ", s)` applied directly without Unicode normalisation (e.g. NFKD / transliteration). |
| **Flaw** | Strips diacritics and non-Latin scripts outright: accented words get split/mangled (e.g., French/Spanish `répondez` → `r pondez`), and mostly non-ASCII messages lose almost all of their text. |
| **How we caught it** | Inspecting cleaned text on accented/non-Latin examples and checking `scripts/09_sensitivity_checks.py` (`check_nazario_nonascii.csv`). |
| **Evidence / Nuance** | Sensitivity checks on Nazario showed only 27 e-mails (1.9 %) were mostly non-ASCII (recall 0.41 vs 0.58), shifting overall Nazario recall by only ~0.3 percentage points — so it was not the main driver of Nazario recall, though it still corrupts accented/non-Latin tokens. |
| **Fix (planned, not applied)** | Apply Unicode normalisation/transliteration before stripping non-word characters, and verify impact on accented/non-Latin tokens and per-source metrics. `src/phish/text.py` is unchanged so far. |

## 16. Incomplete URL/query-string masking and truncation applied before cleaning

|  |  |
| --- | --- |
| **AI output (`src/phish/text.py::clean_text`, `src/phish/data.py::build_text`)** | `_URL` matching only `http(s)://` and `www.`; `_URL_SPACED` without spacing around `?`, `=`, `&`; `str.slice(0, cfg.MAX_CHARS)` (20,000 characters) applied in `build_text()` *before* text cleaning. |
| **Flaw** | (a) Bare domains without `http(s)://` or `www.` (e.g. `paypal-secure.com/login`) slip past `_URL`. (b) `_URL_SPACED` does not handle spaces around `?`, `=` or `&` in pre-tokenised query strings (e.g. `? id = 123`), leaving query artefacts in the text. (c) Slicing the raw text to 20,000 characters *before* cleaning counts HTML/CSS markup in the budget, so a long markup block at the top can push the actual message out of the kept part. |
| **How we caught it** | Auditing `clean_text()` regex coverage on bare domains and spaced query strings, and checking where the character limit is applied in the loading code. |
| **Evidence / Nuance** | The truncation affects 0.09–1.05 % of the mails per source (`pct_truncated` in `audit_style_artifacts.csv`, measured on the body alone, so a slight underestimate), so its impact on the current results is small; whether the cut removes message content rather than markup was not measured. Both points matter for HTML-heavy or longer e-mails, and for models with a much shorter input limit (e.g. transformers, ~512 tokens). |
| **Fix (planned, not applied)** | Extend the URL/query-string patterns to bare domains and spaced `?`/`=`/`&` tokens; apply the length limit *after* cleaning (on the text actually fed to the model) and re-measure the truncated share (see also #1 and #9). `src/phish/text.py` and `data.py` are unchanged so far (the cut is still in `build_text()`, `data.py:32`). |

## 17. `models_svd_pipelines.py`: the TF-IDF vocabulary was capped at 50 words

| | |
|---|---|
| **AI output** | `TfidfVectorizer(max_features=n_components)` with `n_components = 50`, then `TruncatedSVD(n_components=50)`, for SVM-RBF, Random Forest and HistGradientBoosting. |
| **Flaw** | The vocabulary is reduced to the 50 most frequent words/bigrams, and the SVD from 50 to 50 dimensions compresses nothing. The docstring says the SVD "compresses 5,000 to 50,000 words", the code does the opposite. This explains why the three models plateau at F1 ≈ 0.95 while the TF-IDF + LR baseline reaches 0.991. |
| **How we caught it** | The three models (SVM-RBF, Random Forest, HistGradientBoosting) all plateaued at F1 ≈ 0.95, below the much simpler TF-IDF + LR baseline (0.991): a more expressive model scoring lower than a linear one is a red flag. Printing the matrix shapes inside the pipeline showed only 50 columns after TF-IDF, where the docstring announced 5,000–50,000. |
| **Cause** | One variable reused for two different quantities (vocabulary size and SVD rank); the explanation and the code were generated separately and never cross-checked. |
| **Fix (week 3)** | `scripts/11_advanced_models.py`: vocabulary `max_features=50_000, min_df=3` and SVD rank k ∈ {100, 300} are independent settings (lines 48–49), k chosen by grouped CV; printed shapes: TF-IDF (57,108 × 50,000) → SVD (57,108 × k). `models_svd_pipelines.py` deleted. |
| **Lesson** | Print the shape of every intermediate matrix (`X.shape`) before reading a score. |

## 18. `models_svd_pipelines.py`: a generic tutorial protocol instead of the project's protocol

| | |
|---|---|
| **AI output** | Loads the raw CSVs, random `train_test_split`, no de-duplication, no masking, keeps a file only if `label.nunique() >= 2`, default `sample_size=5000`, `SVC(probability=True)`; prints "Zéro Data Leakage garanti par Pipeline". |
| **Flaw** | (a) 13.5 % exact/near-duplicates can fall on both sides of the split. (b) No masking: the source is predictable at 98.7 %, so the model can learn the source. (c) The per-file filter silently drops Nazario and Nigerian_Fraud (100 % malicious), i.e. all modern phishing. (d) The week-3 draft figures come from a 1,000-mail test set, not the frozen 14,278-mail hold-out. (e) No leave-one-source-out, so the results cannot answer the project question. (f) `SVC(probability=True)` scales in O(n²) and adds an internal 5-fold CV: infeasible on the full corpus. |
| **How we caught it** | Three different models had exactly the same recall to six decimals (0.957143 for all three), which is implausible on a 14,278-mail hold-out. Checking the evaluated set showed 1,000 test mails from a random split of the raw CSVs, and the per-source counts showed no Nazario or Nigerian_Fraud mail at all. The protocol was then compared line by line with `02_split.py` and `04_baseline.py` (de-duplication, masking, frozen split, LOSO). |
| **Cause** | The AI had no access to `src/phish` (loading, dedup, frozen split, LOSO) and re-implemented a textbook pipeline. It confused "transforms fitted inside a `Pipeline`" (prevents fit leakage) with "no leakage" (duplicates, source shortcuts). Defaults were tuned for a fast demo ("Mode Confort Débutant"). |
| **Fix (week 3)** | Rewritten as `scripts/11_advanced_models.py` on `load_split()`, `text_mask`, the frozen split and `loso_folds()`, six sources (asserted), kernel approximation (Nystroem) instead of exact RBF-SVC, hyper-parameters re-selected inside each LOSO fold without the held-out source (PROMPT_LOG F-2). |
| **Lesson** | Put the project's data API in the prompt and forbid re-implementing loading or splitting. |

## 19. Regression of #11: unreadable labels silently set to "legitimate"

| | |
|---|---|
| **AI output** | `pd.to_numeric(df["label"], errors="coerce").fillna(0)` in `models_svd_pipelines.py`. |
| **Flaw** | Same flaw as #11 (fixed in `demo_metrics.py`): any unparsable label becomes 0, which corrupts training labels and the FPR without any error. |
| **How we caught it** | Re-reading the new loader against the list of flaws already found in AI-generated code: `fillna(0)` on the label column is the exact pattern fixed in #11. |
| **Cause** | The AI's default is "never crash"; the lessons of earlier AI_AUDIT items were not given in the new prompt. |
| **Fix (week 3)** | `assert df.label.isin([0, 1]).all()` in `scripts/11_advanced_models.py` (line 143); the preamble of every new code prompt now lists the past AI errors (PROMPT_LOG F-2). |
| **Lesson** | Keep a list of past AI flaws and paste it into every new code-generation prompt. |

## 20. The "frozen" test split was regenerated at every run and aligned by row position

| | |
|---|---|
| **AI output** | README: "Test split frozen in `data/processed/split.csv`, touched once". `02_split.py` writes it into `data/processed/` (git-ignored); `load_split()` applies it by position (`df[split == "train"]`). |
| **Flaw** | The split is not frozen: `run_all.sh` recomputes it, so it only stays identical if the corpus is byte-identical (datasketch version, CSV order). Because the alignment is positional, a regenerated `corpus.parquet` with an old `split.csv` gives a wrong split with no error. With four members comparing models "on the same test set", this is a silent risk. |
| **How we caught it** | The README says the split is frozen in `data/processed/split.csv`, but `git ls-files data/` does not list it: the folder is in `.gitignore`, so every `run_all.sh` rebuilds the split. Reading `load_split()` then showed that the split is applied by row position (`df[split == "train"]`), with no key and no check. |
| **Cause** | Documentation written from intent and never checked against the repository; no id-based join. |
| **Fix (planned, not applied)** | Split ids committed outside the ignored folder; join on `(source, row_in_source)` with asserts on counts (57,108 / 14,278). Not done in week 4, which was spent on objectives 4 and 5: the split is still rebuilt by `02_split.py` and applied by position. |
| **Lesson** | Every "frozen" artefact must be versioned and verified by an assert, not by convention. |

## 21. Memory: character n-gram vocabularies built repeatedly and in parallel → crash on a team laptop

| | |
|---|---|
| **AI output** | `char_wb` 3–5-gram TF-IDF (`max_features` is applied only after the full vocabulary is counted), a cache of up to 9 feature matrices and `Parallel(n_jobs=2)` in `05_automl_v01.py`, 7 full refits in `05c_eval_best.py`. |
| **Flaw** | The pipeline cannot be reproduced on a standard laptop, which breaks the reproducibility requirement. |
| **How we caught it** | A teammate could not run `run_all.sh` on their laptop (the process was killed / the machine froze). The steps that build character n-gram TF-IDF matrices repeatedly and refit in parallel (05, 05b, 05c) are the memory-heavy ones; peak memory measured with `/usr/bin/time -l` on 2026-12-10 (MacBook, 8 GB RAM, pinned `.venv`, run in an isolated copy so no committed file was overwritten): `05b_recover_best.py` 229 s, max RSS 1.18 GB, peak memory footprint 1.79 GB; `05c_eval_best.py` 1,338 s, max RSS 2.60 GB, peak memory footprint 5.11 GB, i.e. above the free RAM of an 8 GB laptop, so macOS compresses and swaps memory. Both re-runs reproduce the committed `automl_best_config.json` and `automl_best_results.json` exactly. `05_automl_v01.py` (the full search, several hours) was not re-measured; `run_all.sh` does not run it. |
| **Cause** | Written and run on a machine with more RAM; the prompt gave no memory budget; `max_features` was taken as a memory limit, which it is not. |
| **Fix (planned, not applied)** | `n_jobs=1` by default, smaller cache, memory freed between LOSO folds, minimum RAM documented; results must stay identical to 4 decimals. Not done in week 4: `05_automl_v01.py:127` still uses `n_jobs=2`; the peak memory measured above (5.1 GB for `05c`) is the documented requirement for now. |
| **Lesson** | State the target hardware in the prompt and measure peak memory, not only run time. |

## 22. `08_uncertainty.py`: decision threshold from a hard-coded model list, counts from rounded metrics

| | |
|---|---|
| **AI output** | `threshold = 0.5 if model in {"logreg", ...} else 0.0`; Wilson intervals from `round(recall * n_pos)` with recall rounded to 4 decimals. |
| **Flaw** | If a new family (e.g. RF or HGB from step 3) becomes the best model, the threshold can be wrong silently. For CEAS_08 (15,660 positives) the rounding error is up to ±0.8, so a count can be off by one. Numerically negligible today, structurally fragile. |
| **How we caught it** | While preparing step 3 (new model families such as RF and HGB will join the comparison), we checked how `08` turns scores into predictions: the threshold depends on a hard-coded list of model names, so a new best family would get a wrong threshold with no error. The same review showed that LOSO counts are rebuilt from recall rounded to 4 decimals instead of being saved. |
| **Cause** | The script was written afterwards, around the outputs that already existed, instead of saving what it needs. |
| **Fix (partly applied)** | Planned: `04` and `05c` save binary predictions and confusion counts; `08` reads them. Done: `04` and `05c` save their test scores (`pred_*_test.parquet`), which `08` and `14` read. Not done: the threshold still comes from the model list (`08_uncertainty.py:39`). |

## 23. Week-3 report draft: Gemini text with factual errors about our own code

| | |
|---|---|
| **AI output** | Limitation and learning-plan sections generated by Gemini; "AutoML limitations" copied from Google's ML crash course. |
| **Flaw** | "5 style statistics (uppercase ratio, spaced punctuation…)": `EmailStats` has **8** features and explicitly **excludes** case and punctuation spacing as source artefacts; the 5 statistics are those of the shortcut test (`03`). "L1 penalties": none in the search space. "Script 09 not included": it exists. Cross-source dedup called "leakage": it prevents leakage; the effect is a composition bias (402 SpamAssassin and 121 Nigerian_Fraud mails). The 20k-character cap is presented as major, but it affects 0.09–1.05 % of mails. Google's points ("opaque", "can't be customised") describe a cloud AutoML product, not our Optuna search with its full trial log. AI text was pasted verbatim into the draft. |
| **How we caught it** | Each claim of the draft was checked against the code and the result tables: `features.py:35` lists 8 hand-made features (not 5) and its docstring excludes case and punctuation spacing; no L1 penalty appears in the models or the search space (`features.py:73-87`, `110-135`); `scripts/09_sensitivity_checks.py` exists; `check_cross_source_dedup.csv` shows a composition shift, not mails on both sides of a split; `audit_style_artifacts.csv` shows 0.09–1.05 % of mails truncated per source. |
| **Cause** | Gemini saw only part of the files and merged two different feature sets; a generic product page was used as if it described our system. |
| **Fix (applied in the week-3 report)** | Each false claim corrected by the team against the cited file; Gemini's brainstorm and the Google AutoML section removed from the draft. A search of `reports/latex/week3_report.tex` on 2026-12-10 finds none of the false claims listed above. |
| **Lesson** | No AI sentence about our code enters the report without a file:line check. |
