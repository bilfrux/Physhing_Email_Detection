"""Week 4: vocabulary reduction to at most 1,000 terms (spec objective 4).

Two methods from the course (Lab 4):
  * filter:   chi2 score, keep the 1,000 best words (SelectKBest inside the pipeline)
  * embedded: L1-penalised logistic regression (Lasso), C chosen on the training
              split as the largest value that keeps at most 1,000 non-zero weights.
Target from the spec: at most 1 point of F1 lost on the hold-out. Both are also
run in leave-one-source-out, and we list the selected words to see whether they
are phishing signals or corpus artefacts.

Everything (TF-IDF, chi2) is fitted on training data only, in every fold.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression

from phish import config as cfg
from phish.data import load_split
from phish.features import BASELINE_TEXT as TEXT, BASELINE_TFIDF, baseline_lr
from phish.metrics import full_report
from phish.split import loso_folds

K = 1000
L1_GRID = [0.5, 1, 2, 4, 8, 16, 32]
best_C = json.load(open(cfg.TAB / "baseline_results.json"))["best_C"]
df, train, test = load_split(columns=["source", "label", "cluster", TEXT])
t0 = time.time()


def l1_lr(c):
    return LogisticRegression(C=c, penalty="l1", solver="liblinear", max_iter=2000, random_state=cfg.SEED)


def fit_all(X, y, l1_C):
    """Full baseline, chi2-1000 + LR, L1-LR. Returns dict name -> (predict_proba fn, info)."""
    full = baseline_lr(best_C).fit(X, y)
    sel = SelectKBest(chi2, k=K).fit(X, y)
    chi = baseline_lr(best_C).fit(sel.transform(X), y)
    lasso = l1_lr(l1_C).fit(X, y)
    return {
        "baseline_full": (lambda Z: full.predict_proba(Z)[:, 1], {"n_terms": X.shape[1]}),
        "chi2_1000": (lambda Z: chi.predict_proba(sel.transform(Z))[:, 1], {"n_terms": K, "sel": sel, "clf": chi}),
        "l1_lasso": (lambda Z: lasso.predict_proba(Z)[:, 1], {"n_terms": int((lasso.coef_ != 0).sum()), "clf": lasso}),
    }


# --- hold-out
vec = TfidfVectorizer(**BASELINE_TFIDF, dtype=np.float32)
Xtr, Xte = vec.fit_transform(train[TEXT]), vec.transform(test[TEXT])
nnz = {}
for c in L1_GRID:  # number of words kept by the Lasso, on the training split only
    nnz[c] = int((l1_lr(c).fit(Xtr, train.label).coef_ != 0).sum())
    print(f"L1 C={c}: {nnz[c]} non-zero weights", flush=True)
l1_C = max(c for c in L1_GRID if nnz[c] <= K)
models = fit_all(Xtr, train.label, l1_C)
rows = []
for name, (score, info) in models.items():
    s = score(Xte)
    rows.append({"setting": "holdout", "model": name, "n_terms": info["n_terms"],
                 **full_report(test.label, (s >= 0.5).astype(int), s)})
print(f"hold-out done ({time.time() - t0:.0f} s)", flush=True)

# selected words: positive weight = pushes towards malicious
vocab = np.array(vec.get_feature_names_out())
words = {}
chi_vocab = vocab[models["chi2_1000"][1]["sel"].get_support()]
coef = models["chi2_1000"][1]["clf"].coef_[0]
words["chi2_malicious"] = chi_vocab[np.argsort(-coef)[:30]]
words["chi2_legit"] = chi_vocab[np.argsort(coef)[:30]]
coef = models["l1_lasso"][1]["clf"].coef_[0]
words["l1_malicious"] = vocab[np.argsort(-coef)[:30]]
words["l1_legit"] = vocab[np.argsort(coef)[:30]]
pd.DataFrame(words).to_csv(cfg.TAB / "feature_selection_top_words.csv", index=False)
for k, v in words.items():
    print(k, ":", ", ".join(v), flush=True)

# --- leave-one-source-out (same l1_C, TF-IDF refitted on the five training sources)
for src, a, b in loso_folds(df):
    vec = TfidfVectorizer(**BASELINE_TFIDF, dtype=np.float32)
    Xa, Xb = vec.fit_transform(df[TEXT].iloc[a]), vec.transform(df[TEXT].iloc[b])
    y = df.label.iloc[b].values
    for name, (score, info) in fit_all(Xa, df.label.iloc[a], l1_C).items():
        s = score(Xb)
        rows.append({"setting": f"loso_{src}", "model": name, "n_terms": info["n_terms"],
                     **full_report(y, (s >= 0.5).astype(int), s)})
    print(f"LOSO {src} done ({time.time() - t0:.0f} s)", flush=True)

res = pd.DataFrame(rows)
res.to_csv(cfg.TAB / "feature_selection.csv", index=False)
json.dump({"k": K, "l1_C": l1_C, "l1_nnz_by_C": nnz}, open(cfg.TAB / "feature_selection_config.json", "w"), indent=1)
print(res[["setting", "model", "n_terms", "recall", "f1", "fpr"]].to_string())
