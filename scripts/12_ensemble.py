"""Ensemble learning: soft voting of three models that differ in algorithm AND in input.

  lr_word   : logistic regression on word TF-IDF of the masked text
  lr_char   : logistic regression on character 3-5-gram TF-IDF (catches spelling variants such as "p4ypal")
  hgb_stats : histogram gradient boosting on the 8 hand-made counts of phish.features.EmailStats
  soft_vote : mean of the three probabilities, threshold 0.5

The point of mixing inputs: if all members read the same TF-IDF they make the same mistakes and averaging
them changes little. Each member is also scored alone, so the gain of the vote can be measured.

Hyper-parameters are FIXED a priori (scikit-learn defaults for the classifiers, the project's usual TF-IDF
settings), nothing is tuned, so no selection step can see a test set. Vectorisers are fitted on the training
part only. Same protocol as 11_advanced_models.py: frozen split from 02, one evaluation on the hold-out (plus
F1 on the training split), then leave-one-source-out. Recall only for Nazario and Nigerian_Fraud
(100 % malicious).

Usage: python scripts/12_ensemble.py
Writes reports/tables/ensemble_results.csv (every member and the vote, hold-out and each LOSO fold) and
data/processed/pred_ensemble_test.parquet (soft vote on the hold-out).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gc
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from phish import config as cfg
from phish.data import load_split
from phish.features import EmailStats
from phish.metrics import full_report
from phish.split import loso_folds

# ---------------------------------------------------------------- settings (fixed, not tuned)
TEXT = "text_mask"
WORD = dict(min_df=3, max_df=0.95, sublinear_tf=True, max_features=50_000, dtype=np.float32)  # as in 11
CHAR = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=50_000,
            dtype=np.float32)  # as the char option of the AutoML (features.py)
MEMBERS = ["lr_word", "lr_char", "hgb_stats"]


def lr():
    return LogisticRegression(C=1.0, solver="liblinear", max_iter=3000, random_state=cfg.SEED)  # default C


def members_proba(train_df, test_df):
    """Fit the three members on train_df; P(label = 1) of each member on train_df and on test_df."""
    p_train, p_test = {}, {}
    for name, vec in [("lr_word", TfidfVectorizer(**WORD)), ("lr_char", TfidfVectorizer(**CHAR))]:
        Xa = vec.fit_transform(train_df[TEXT])  # fitted on the training part only
        Xb = vec.transform(test_df[TEXT])
        m = lr().fit(Xa, train_df.label)
        p_train[name], p_test[name] = m.predict_proba(Xa)[:, 1], m.predict_proba(Xb)[:, 1]
        del Xa, Xb, vec, m
        gc.collect()  # the character matrices are large: free them before the next member
    stats = EmailStats()  # stateless counts, nothing is learned from the data
    Sa, Sb = stats.transform(train_df), stats.transform(test_df)
    m = HistGradientBoostingClassifier(random_state=cfg.SEED).fit(Sa, train_df.label)
    p_train["hgb_stats"], p_test["hgb_stats"] = m.predict_proba(Sa)[:, 1], m.predict_proba(Sb)[:, 1]
    p_train["soft_vote"] = np.mean([p_train[n] for n in MEMBERS], axis=0)
    p_test["soft_vote"] = np.mean([p_test[n] for n in MEMBERS], axis=0)
    return p_train, p_test


# ---------------------------------------------------------------- main
df, train, test = load_split()
assert df.label.isin([0, 1]).all() and train.label.isin([0, 1]).all(), "labels must be 0/1"
assert len(test) == 14_278, f"test set has {len(test)} rows, expected the frozen 14,278"
assert set(df.source) == set(cfg.SOURCES), f"sources present: {sorted(set(df.source))}"
print(f"[ensemble] train {len(train):,}  test {len(test):,}  sources {sorted(set(df.source))}", flush=True)
start = time.time()
settings = json.dumps({"word": {k: v for k, v in WORD.items() if k != "dtype"},
                       "char": {k: v for k, v in CHAR.items() if k != "dtype"}, "lr_C": 1.0})

# --- hold-out: train on the training split, evaluate once on the frozen test set
p_train, p_test = members_proba(train, test)
rows = []
for name in MEMBERS + ["soft_vote"]:
    rows.append({"model": name, "eval": "holdout", "held_out": "", "params": settings,
                 **full_report(test.label, (p_test[name] >= 0.5).astype(int), p_test[name]),
                 "train_f1": round(f1_score(train.label, (p_train[name] >= 0.5).astype(int)), 4)})
    print(f"[ensemble] hold-out {name}: F1 {rows[-1]['f1']}  FPR {rows[-1]['fpr']}  train F1 {rows[-1]['train_f1']}",
          flush=True)
s = p_test["soft_vote"]
pd.DataFrame({"source": test.source, "label": test.label, "score": s, "yhat": (s >= 0.5).astype(int)}).to_parquet(
    cfg.PROCESSED / "pred_ensemble_test.parquet")
print(f"[ensemble] hold-out done  t={time.time() - start:.0f}s", flush=True)

# --- leave-one-source-out (nothing to select, so nothing can use the held-out source)
seen = []
for src, a, b in loso_folds(df):
    seen.append(src)
    tr, te = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
    assert src not in set(tr.source)
    _, p = members_proba(tr, te)
    shown = {}
    for name in MEMBERS + ["soft_vote"]:
        r = full_report(te.label, (p[name] >= 0.5).astype(int), p[name])
        rows.append({"model": name, "eval": "loso", "held_out": src, "params": settings, **r})
        shown[name] = round(r.get("f1", r["recall"]), 4)  # recall only for Nazario / Nigerian_Fraud
    print(f"[ensemble] LOSO {src} ({'F1' if 'f1' in r else 'recall'}): {shown}  t={time.time() - start:.0f}s", flush=True)
assert seen == cfg.SOURCES, f"LOSO folds: {seen}"
pd.DataFrame(rows).to_csv(cfg.TAB / "ensemble_results.csv", index=False)
print(f"[ensemble] total {time.time() - start:.0f}s")
