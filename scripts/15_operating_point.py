"""Week 4: operating point at a fixed false-positive rate (spec objective 5).

The 0.5 threshold gives a different FPR on each source. A mail filter is set the
other way round: pick the threshold that flags at most 1 % of legitimate mail,
then read the recall. The threshold is chosen on out-of-fold scores of the
training data only (never on the test set or on the held-out source), so we can
check whether the promised FPR still holds on data the threshold never saw.

Model: the week-2 baseline (TF-IDF + LR, C from 04). Same split, same LOSO folds.
Also saves the LOSO scores per e-mail (week-3 plan, AI_AUDIT #22).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json
import time

import numpy as np
import pandas as pd

from phish import config as cfg
from phish.data import load_split
from phish.features import BASELINE_TEXT as TEXT, baseline_model
from phish.split import cv_folds, loso_folds

TARGETS = [0.005, 0.01, 0.02, 0.05]  # FPR targets; 1 % is the spec objective
best_C = json.load(open(cfg.TAB / "baseline_results.json"))["best_C"]
df, train, test = load_split(columns=["source", "label", "cluster", TEXT])


def oof_scores(d, n_splits):
    """Out-of-fold probabilities on d (grouped, stratified folds)."""
    s = np.zeros(len(d))
    for a, b in cv_folds(d, n_splits=n_splits):
        m = baseline_model(best_C).fit(d[TEXT].iloc[a], d.label.iloc[a])
        s[b] = m.predict_proba(d[TEXT].iloc[b])[:, 1]
    return s


def thresholds(scores, y):
    """Threshold t such that the share of legit scores > t is at most the target."""
    legit = np.sort(scores[np.asarray(y) == 0])
    return {f: float(np.quantile(legit, 1 - f, method="higher")) for f in TARGETS}


def rates(y, s, t):
    y, pred = np.asarray(y), s > t
    out = {"recall": float(pred[y == 1].mean()) if (y == 1).any() else np.nan,
           "fpr": float(pred[y == 0].mean()) if (y == 0).any() else np.nan}
    tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum()
    out["precision"] = float(tp / (tp + fp)) if tp + fp else np.nan
    out["f1"] = (2 * out["precision"] * out["recall"] / (out["precision"] + out["recall"])
                 if (y == 0).any() and tp else np.nan)
    return out


rows = []
t0 = time.time()

# --- hold-out: threshold from 5-fold OOF scores on the training split
th = thresholds(oof_scores(train, 5), train.label)
model = baseline_model(best_C).fit(train[TEXT], train.label)
p = model.predict_proba(test[TEXT])[:, 1]
rows.append({"setting": "holdout", "target_fpr": "0.5 (default)", "threshold": 0.5, **rates(test.label, p, 0.5)})
for f, t in th.items():
    rows.append({"setting": "holdout", "target_fpr": f, "threshold": t, **rates(test.label, p, t)})
print(f"hold-out done ({time.time() - t0:.0f} s)", flush=True)

# --- LOSO: threshold from 3-fold OOF scores on the five training sources
loso_scores = []
for src, a, b in loso_folds(df):
    tr = df.iloc[a].reset_index(drop=True)
    th = thresholds(oof_scores(tr, 3), tr.label)
    m = baseline_model(best_C).fit(tr[TEXT], tr.label)
    s = m.predict_proba(df[TEXT].iloc[b])[:, 1]
    y = df.label.iloc[b].values
    loso_scores.append(pd.DataFrame({"held_out": src, "row": b, "label": y, "p_baseline": s}))
    rows.append({"setting": f"loso_{src}", "target_fpr": "0.5 (default)", "threshold": 0.5, **rates(y, s, 0.5)})
    for f, t in th.items():
        rows.append({"setting": f"loso_{src}", "target_fpr": f, "threshold": t, **rates(y, s, t)})
    print(f"LOSO {src} done ({time.time() - t0:.0f} s)", flush=True)

res = pd.DataFrame(rows)
res.round(4).to_csv(cfg.TAB / "operating_point.csv", index=False)
pd.concat(loso_scores).to_parquet(cfg.PROCESSED / "pred_baseline_loso.parquet")
print(res.round(4).to_string())
