"""Advanced versions of course algorithms on a dense LSA representation.

TF-IDF (masked text) -> TruncatedSVD(k) -> one of:
  svm_rbf : RBF-kernel SVM, approximated with Nystroem + LinearSVC (exact SVC is O(n^2) on 57k mails)
  rf      : random forest
  hgb     : histogram gradient boosting

Same protocol as 04_baseline.py: frozen split from 02, hyper-parameters chosen by grouped CV on the
training split only (one-standard-error rule, grid order = simplest first), one evaluation on the
hold-out, then leave-one-source-out. In LOSO the hyper-parameters are chosen again inside each fold,
WITHOUT the held-out source (nested selection, see AI_AUDIT #10). Recall only for Nazario and
Nigerian_Fraud (100 % malicious).

Usage: python scripts/11_advanced_models.py {svm_rbf,rf,hgb}
One model per run, so that time and peak memory can be measured per model (/usr/bin/time -l).
Writes/updates reports/tables/advanced_holdout.csv, advanced_loso.csv, advanced_cv_<model>.csv and
reports/figures/fig9_advanced_models.png.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json
import time
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from phish import config as cfg
from phish import viz
from phish.data import load_split
from phish.metrics import full_report
from phish.split import cv_folds, loso_folds

# ---------------------------------------------------------------- settings (small grids, simplest first)
TEXT = "text_mask"
TFIDF = dict(min_df=3, max_df=0.95, sublinear_tf=True, max_features=50_000, dtype=np.float32)
K_GRID = [100, 300]  # SVD rank, independent of the vocabulary size above
# svm_rbf: gamma = gamma_scale / k. After StandardScaler each of the k features has unit variance, so
# gamma = 1/k is the usual "scale" default; small gamma = smooth boundary (underfitting risk), large gamma =
# local, complex boundary (overfitting risk), see course summary 2, section 6. Candidates are ordered
# C first, then gamma, smallest values (most regularised) first.
GRIDS = {
    # C grid moved up from [0.1, 1, 10]: the inner CV picked C=10, the edge of the grid, in every fold
    "svm_rbf": {"C": [1.0, 10.0, 100.0], "gamma_scale": [0.1, 1.0, 10.0]},
    "rf": {"min_samples_leaf": [5, 1]},
    "hgb": {"learning_rate": [0.05, 0.1]},
}
N_FOLDS_HOLDOUT = 5  # same as 04
N_FOLDS_INNER_LOSO = 3  # inside each LOSO fold (cost: 6 folds x 3 inner folds)


def make_model(name, hp, k):
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(),
                             Nystroem(kernel="rbf", gamma=hp["gamma_scale"] / k, n_components=1000,
                                      random_state=cfg.SEED),
                             LinearSVC(C=hp["C"], max_iter=5000, random_state=cfg.SEED))
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=hp["min_samples_leaf"], n_jobs=1,
                                      random_state=cfg.SEED)
    if name == "hgb":
        return HistGradientBoostingClassifier(learning_rate=hp["learning_rate"], early_stopping=True,
                                              random_state=cfg.SEED)
    raise ValueError(name)


def candidates(name):
    """Every (k, hyper-parameters) pair, simplest first."""
    keys = list(GRIDS[name])
    return [(k, dict(zip(keys, vals))) for k in K_GRID for vals in product(*GRIDS[name].values())]


def lsa(train_text, other_texts, verbose=False):
    """TF-IDF + one SVD per k, fitted on train_text only. Returns {k: (Z_train, [Z_other...])}."""
    vec = TfidfVectorizer(**TFIDF)
    X = vec.fit_transform(train_text)
    Xo = [vec.transform(t) for t in other_texts]
    out = {}
    for k in K_GRID:
        svd = TruncatedSVD(n_components=k, random_state=cfg.SEED)
        out[k] = (svd.fit_transform(X), [svd.transform(x) for x in Xo])
        if verbose:
            print(f"    shapes: tfidf {X.shape} -> svd {out[k][0].shape}", flush=True)
    return out


def select(name, data, n_folds):
    """Grouped CV on `data` only; one-standard-error rule. Returns (k, hp, cv table)."""
    rows = []
    for fold, (a, b) in enumerate(cv_folds(data, n_splits=n_folds)):
        feats = lsa(data[TEXT].iloc[a], [data[TEXT].iloc[b]], verbose=(fold == 0))
        ya, yb = data.label.iloc[a], data.label.iloc[b]
        for i, (k, hp) in enumerate(candidates(name)):
            Za, (Zb,) = feats[k]
            m = make_model(name, hp, k).fit(Za, ya)
            rows.append({"cand": i, "k": k, **hp, "fold": fold, "val_f1": f1_score(yb, m.predict(Zb)),
                         "train_f1": f1_score(ya, m.predict(Za))})
    cv = pd.DataFrame(rows)
    summary = cv.groupby("cand").agg(val_f1_mean=("val_f1", "mean"), val_f1_std=("val_f1", "std"),
                                     train_f1_mean=("train_f1", "mean"))
    best = summary.val_f1_mean.idxmax()
    limit = summary.val_f1_mean.max() - summary.loc[best, "val_f1_std"] / np.sqrt(n_folds)
    chosen = int(summary.index[summary.val_f1_mean >= limit].min())  # first = simplest within 1 SE
    k, hp = candidates(name)[chosen]
    return k, hp, summary


def fit_eval(name, k, hp, train_df, test_df, verbose=False):
    feats = lsa(train_df[TEXT], [test_df[TEXT]], verbose=verbose)
    Za, (Zb,) = feats[k]
    m = make_model(name, hp, k).fit(Za, train_df.label)
    return m, Za, Zb


def upsert(path, new, key_cols):
    """Replace the rows of this model in a shared csv (one script run per model)."""
    if path.exists():
        old = pd.read_csv(path)
        old = old[~(old.model == new.model.iloc[0])]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(key_cols).to_csv(path, index=False)
    return new


# ---------------------------------------------------------------- main
name = sys.argv[1] if len(sys.argv) > 1 else ""
if name not in GRIDS:
    raise SystemExit(f"usage: python scripts/11_advanced_models.py {{{','.join(GRIDS)}}}")

df, train, test = load_split()
assert df.label.isin([0, 1]).all() and train.label.isin([0, 1]).all(), "labels must be 0/1"
assert len(test) == 14_278, f"test set has {len(test)} rows, expected the frozen 14,278"
assert set(df.source) == set(cfg.SOURCES), f"sources present: {sorted(set(df.source))}"
print(f"[{name}] train {len(train):,}  test {len(test):,}  sources {sorted(set(df.source))}", flush=True)
start = time.time()

# --- hold-out: choose (k, hyper-parameters) on train, evaluate once on the frozen test set
k, hp, cv = select(name, train, N_FOLDS_HOLDOUT)
cv.assign(model=name).to_csv(cfg.TAB / f"advanced_cv_{name}.csv")
print(f"[{name}] CV (grouped {N_FOLDS_HOLDOUT}-fold on train):\n{cv.round(4)}\n[{name}] chosen k={k} {hp}", flush=True)
t_fit = time.time()
model, Za, Zb = fit_eval(name, k, hp, train, test, verbose=True)
fit_s = time.time() - t_fit
s = model.predict_proba(Zb)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(Zb)
yhat = model.predict(Zb)
hold = {"model": name, "k": k, "params": json.dumps(hp), **full_report(test.label, yhat, s),
        "train_f1": round(f1_score(train.label, model.predict(Za)), 4), "fit_seconds": round(fit_s)}
pd.DataFrame({"source": test.source, "label": test.label, "score": s, "yhat": yhat}).to_parquet(
    cfg.PROCESSED / f"pred_{name}_test.parquet")
print(f"[{name}] hold-out: {hold}", flush=True)
upsert(cfg.TAB / "advanced_holdout.csv", pd.DataFrame([hold]), ["model"])

# --- leave-one-source-out, nested selection (held-out source never used to choose anything)
loso_rows, seen = [], []
for src, a, b in loso_folds(df):
    seen.append(src)
    tr, te = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
    assert src not in set(tr.source)
    k_s, hp_s, _ = select(name, tr, N_FOLDS_INNER_LOSO)
    m, Za, Zb = fit_eval(name, k_s, hp_s, tr, te)
    s_b = m.predict_proba(Zb)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(Zb)
    r = full_report(te.label, m.predict(Zb), s_b)
    loso_rows.append({"model": name, "held_out": src, "k": k_s, "params": json.dumps(hp_s), **r})
    print(f"[{name}] LOSO {src}: k={k_s} {hp_s} {r}  t={time.time() - start:.0f}s", flush=True)
assert seen == cfg.SOURCES, f"LOSO folds: {seen}"
loso = upsert(cfg.TAB / "advanced_loso.csv", pd.DataFrame(loso_rows), ["model", "held_out"])
print(f"[{name}] total {time.time() - start:.0f}s", flush=True)

# --- figure: hold-out F1 and LOSO F1/recall for every model run so far, vs baseline and AutoML
viz.setup()
hold_all = pd.read_csv(cfg.TAB / "advanced_holdout.csv")
base = json.load(open(cfg.TAB / "baseline_results.json"))
auto = json.load(open(cfg.TAB / "automl_best_results.json"))
labels = ["Hold-out"] + [f"LOSO {s}" for s in cfg.BINARY_SOURCES] + ["Nazario (recall)", "Nigerian (recall)"]


def values(h, l):
    return [h["f1"]] + [l[s]["f1"] for s in cfg.BINARY_SOURCES] + [l["Nazario"]["recall"], l["Nigerian_Fraud"]["recall"]]


series = [("Baseline TF-IDF + LR", values(base["results"]["baseline_tfidf_lr_holdout"], base["loso"]), "o"),
          ("AutoML v0.1 (ridge)", values(auto["holdout"], auto["loso"]), "D")]
names = {"svm_rbf": "SVM-RBF (Nystroem)", "rf": "Random forest", "hgb": "Hist. gradient boosting"}
for m in hold_all.model:
    h = hold_all[hold_all.model == m].iloc[0]
    l = {r.held_out: r._asdict() for r in loso[loso.model == m].itertuples()}
    if set(l) != set(cfg.SOURCES):  # run interrupted before its LOSO finished: leave it out of the figure
        print(f"figure: skipping {m} (LOSO incomplete)")
        continue
    series.append((f"{names[m]} on LSA", values(h, l), "s"))
fig, ax = plt.subplots(figsize=(7.5, 4.2))
yy = np.arange(len(labels))
for i, (lab, v, marker) in enumerate(series):
    ax.scatter(v, yy + (i - (len(series) - 1) / 2) * 0.12, s=28, marker=marker, color=viz.COLORS[i], label=lab, zorder=3)
ax.set_yticks(yy, labels)
ax.invert_yaxis()
ax.set_xlim(0.4, 1.0)
ax.set_xlabel("F1 (recall for positive-only sources)")
ax.set_title("Advanced models on LSA features vs baseline and AutoML v0.1")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
ax.grid(axis="y", visible=False)
fig.savefig(cfg.FIG / "fig9_advanced_models.png")
plt.close(fig)
print("figure written")
