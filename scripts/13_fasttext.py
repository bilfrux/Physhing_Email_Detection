"""Algorithm outside the course: fastText (shallow neural network for text classification).

fastText (Joulin et al., "Bag of Tricks for Efficient Text Classification", EACL 2017) looks up a learned
embedding for each word and word bigram of a mail, averages them, and feeds the average to a linear softmax
layer; everything is trained by SGD. With minn/maxn > 0, each word is also split into character n-grams
(Bojanowski et al., "Enriching Word Vectors with Subword Information", TACL 2017), so a word never seen in
training still gets a vector from its pieces: this targets the unknown-word limitation of v0.1.

Hyper-parameters: library defaults for supervised training (lr 0.1, dim 100, epoch 5, minCount 1, softmax),
except the three below. Nothing is tuned, so no selection step can see a test set. thread=1 + seed make
training deterministic.

Same protocol as 11_advanced_models.py: frozen split from 02, one evaluation on the hold-out (plus F1 on the
training split, to judge overfitting), then leave-one-source-out. Recall only for Nazario and
Nigerian_Fraud (100 % malicious).

Requires: pip install fasttext (0.9.3 used; not in requirements.txt yet)
Usage: python scripts/13_fasttext.py
Writes reports/tables/fasttext_results.csv (one row for the hold-out, one per LOSO fold) and
data/processed/pred_fasttext_test.parquet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from phish import config as cfg
from phish.data import load_split
from phish.metrics import full_report
from phish.split import loso_folds

try:
    import fasttext
except ImportError:
    raise SystemExit("fastText is not installed: pip install fasttext")

# ---------------------------------------------------------------- settings (fixed, not tuned)
TEXT = "text_mask"
PARAMS = {
    "minn": 3, "maxn": 6,  # character 3- to 6-grams inside each word (Bojanowski et al. 2017)
    "wordNgrams": 2,  # word bigrams (Joulin et al. 2017)
}
RUN = {"thread": 1, "seed": cfg.SEED, "verbose": 0}  # reproducibility only, no effect on the model definition


def fit(train_df):
    """Write the training mails in fastText format (one mail per line) and train."""
    assert not train_df[TEXT].str.contains("\n").any(), "fastText reads one mail per line"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for y, t in zip(train_df.label, train_df[TEXT]):
            f.write(f"__label__{y} {t}\n")
        path = f.name
    try:
        return fasttext.train_supervised(input=path, **PARAMS, **RUN)
    finally:
        Path(path).unlink()


def proba(model, texts):
    """P(label = 1). Always called with a list: predict() on a single string breaks with NumPy 2."""
    labels, probs = model.predict(list(texts), k=2)
    return np.array([p[list(l).index("__label__1")] for l, p in zip(labels, probs)])


# ---------------------------------------------------------------- main
df, train, test = load_split()
assert df.label.isin([0, 1]).all() and train.label.isin([0, 1]).all(), "labels must be 0/1"
assert len(test) == 14_278, f"test set has {len(test)} rows, expected the frozen 14,278"
assert set(df.source) == set(cfg.SOURCES), f"sources present: {sorted(set(df.source))}"
print(f"[fasttext] train {len(train):,}  test {len(test):,}  sources {sorted(set(df.source))}  params {PARAMS}", flush=True)
start = time.time()

# --- hold-out: train on the training split, evaluate once on the frozen test set
model = fit(train)
fit_s = time.time() - start
s, s_train = proba(model, test[TEXT]), proba(model, train[TEXT])
yhat = (s >= 0.5).astype(int)
rows = [{"model": "fasttext", "eval": "holdout", "held_out": "", "params": json.dumps(PARAMS),
         **full_report(test.label, yhat, s), "train_f1": round(f1_score(train.label, (s_train >= 0.5).astype(int)), 4),
         "fit_seconds": round(fit_s)}]
print(f"[fasttext] hold-out: {rows[-1]}", flush=True)
pd.DataFrame({"source": test.source, "label": test.label, "score": s, "yhat": yhat}).to_parquet(
    cfg.PROCESSED / "pred_fasttext_test.parquet")

# --- leave-one-source-out (nothing to select, so nothing can use the held-out source)
seen = []
for src, a, b in loso_folds(df):
    seen.append(src)
    tr, te = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
    assert src not in set(tr.source)
    t0 = time.time()
    m = fit(tr)
    p = proba(m, te[TEXT])
    rows.append({"model": "fasttext", "eval": "loso", "held_out": src, "params": json.dumps(PARAMS),
                 **full_report(te.label, (p >= 0.5).astype(int), p), "fit_seconds": round(time.time() - t0)})
    print(f"[fasttext] LOSO {src}: {rows[-1]}  t={time.time() - start:.0f}s", flush=True)
assert seen == cfg.SOURCES, f"LOSO folds: {seen}"
pd.DataFrame(rows).to_csv(cfg.TAB / "fasttext_results.csv", index=False)
print(f"[fasttext] total {time.time() - start:.0f}s")
