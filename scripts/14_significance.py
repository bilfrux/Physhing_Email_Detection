"""Are the week-3 differences with the baseline real or noise? (no model is refitted)

1. Hold-out, from the saved test predictions of every model:
   * 95 % bootstrap intervals for F1 and FPR, and for the paired difference model - baseline
     (same resamples for both models; we resample near-duplicate clusters as in 08, which after
     de-duplication is the same as resampling e-mails);
   * exact McNemar test against the baseline: only the e-mails on which the two models disagree count;
     p-values corrected for the 6 comparisons with Holm's method.
2. Leave-one-source-out: Wilson 95 % intervals for recall and FPR of every model and held-out source,
   from the counts. LOSO predictions are not saved per e-mail, so no paired test there; counts are rebuilt
   from metrics rounded to 4 decimals (at most one e-mail off, see AI_AUDIT #22).

Needs the predictions of 04, 05c, 11, 12 and 13 (data/processed/pred_*_test.parquet).
Usage: python scripts/14_significance.py   (about a minute)
Writes reports/tables/significance_holdout.csv and significance_loso.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from phish import config as cfg
from phish.data import load_split

N_BOOT = 2000
rng = np.random.default_rng(cfg.SEED)
P, T = cfg.PROCESSED, cfg.TAB
_, _, test = load_split(columns=["source", "label", "cluster"])
y = test.label.values
assert len(test) == 14_278 and set(np.unique(y)) == {0, 1}


def load(name, file, score_col="score", threshold=None):
    p = pd.read_parquet(P / file)
    assert len(p) == len(test) and (p.label.values == y).all() and (p.source.values == test.source.values).all(), \
        f"{name}: rows do not match the frozen test set"
    yhat = p.yhat.values if threshold is None else (p[score_col].values >= threshold)
    return np.asarray(yhat).astype(int)


# --- predictions; thresholds as in 04 / 05c / 08 (the new models saved their own yhat)
auto_model = json.load(open(T / "automl_best_config.json"))["best"]["params"]["model"]
auto_thr = 0.5 if auto_model in {"logreg", "complement_nb", "sgd_huber", "decision_tree"} else 0.0
preds = {"baseline": load("baseline", "pred_baseline_test.parquet", "p_baseline", 0.5),
         "automl": load("automl", "pred_automl_test.parquet", "score", auto_thr)}
for name in ["svm_rbf", "hgb", "rf"]:
    preds[name] = load(name, f"pred_{name}_test.parquet")
preds["ensemble"] = load("ensemble", "pred_ensemble_test.parquet")
preds["fasttext"] = load("fasttext", "pred_fasttext_test.parquet")


def f1_fpr(tp, fp, fn, tn):
    return 2 * tp / (2 * tp + fp + fn), fp / (fp + tn)


cells = {m: [((y == 1) & (h == 1)), ((y == 0) & (h == 1)), ((y == 1) & (h == 0)), ((y == 0) & (h == 0))]
         for m, h in preds.items()}
point = {m: f1_fpr(*[c.sum() for c in cells[m]]) for m in preds}

# the point estimates must be the ones already saved by each script
ho = pd.read_csv(T / "advanced_holdout.csv").set_index("model")
en = pd.read_csv(T / "ensemble_results.csv")
ft = pd.read_csv(T / "fasttext_results.csv")
saved = {"baseline": json.load(open(T / "baseline_results.json"))["results"]["baseline_tfidf_lr_holdout"],
         "automl": json.load(open(T / "automl_best_results.json"))["holdout"],
         **{m: ho.loc[m] for m in ["svm_rbf", "hgb", "rf"]},
         "ensemble": en[(en.model == "soft_vote") & (en["eval"] == "holdout")].iloc[0],
         "fasttext": ft[ft["eval"] == "holdout"].iloc[0]}
for m in preds:
    assert abs(point[m][0] - saved[m]["f1"]) < 1e-4 and abs(point[m][1] - saved[m]["fpr"]) < 1e-4, \
        f"{m}: recomputed F1/FPR {point[m]} != saved {saved[m]['f1']}/{saved[m]['fpr']}"
print("point estimates match the saved results for", list(preds))

# --- 1a. bootstrap: one weight per e-mail per replicate (how many times its cluster was drawn)
_, cluster_id = np.unique(test.cluster.values, return_inverse=True)
n_cl = cluster_id.max() + 1
W = np.stack([np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)[cluster_id] for _ in range(N_BOOT)]).astype(np.float32)
boot = {m: np.array(f1_fpr(*[W @ c.astype(np.float32) for c in cells[m]])) for m in preds}  # shape (2, N_BOOT)


def ci(v):
    return np.percentile(v, [2.5, 97.5])


# --- 1b. McNemar against the baseline, Holm correction over the 6 comparisons
base_ok = preds["baseline"] == y
rows = []
for m in preds:
    ok = preds[m] == y
    b, c = int(np.sum(base_ok & ~ok)), int(np.sum(~base_ok & ok))  # only baseline right / only model right
    row = {"model": m, "f1": point[m][0], "f1_ci_low": ci(boot[m][0])[0], "f1_ci_high": ci(boot[m][0])[1],
           "fpr": point[m][1], "fpr_ci_low": ci(boot[m][1])[0], "fpr_ci_high": ci(boot[m][1])[1]}
    if m != "baseline":
        d_f1, d_fpr = boot[m][0] - boot["baseline"][0], boot[m][1] - boot["baseline"][1]
        row.update(f1_diff=point[m][0] - point["baseline"][0], f1_diff_ci_low=ci(d_f1)[0], f1_diff_ci_high=ci(d_f1)[1],
                   fpr_diff=point[m][1] - point["baseline"][1], fpr_diff_ci_low=ci(d_fpr)[0], fpr_diff_ci_high=ci(d_fpr)[1],
                   only_baseline_right=b, only_model_right=c, mcnemar_p=binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)
    rows.append(row)
hold = pd.DataFrame(rows)
# Holm: sort the p-values, multiply the i-th smallest by (m - i), keep them non-decreasing
comp = hold.mcnemar_p.notna()
p = hold.loc[comp, "mcnemar_p"].values
order = np.argsort(p)
adj = np.maximum.accumulate(np.minimum(1, p[order] * (len(p) - np.arange(len(p)))))
hold.loc[comp, "mcnemar_p_holm"] = adj[np.argsort(order)]
hold = hold.round(5)
hold.to_csv(T / "significance_holdout.csv", index=False)
print(hold[["model", "f1", "f1_ci_low", "f1_ci_high", "fpr", "f1_diff", "f1_diff_ci_low", "f1_diff_ci_high",
            "only_baseline_right", "only_model_right", "mcnemar_p_holm"]].to_string(index=False))


# --- 2. Wilson intervals in leave-one-source-out
def wilson(k, n, z=norm.ppf(0.975)):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


lo_adv = pd.read_csv(T / "advanced_loso.csv")
loso = {"baseline": json.load(open(T / "baseline_results.json"))["loso"],
        "automl": json.load(open(T / "automl_best_results.json"))["loso"],
        **{m: {r.held_out: r._asdict() for r in lo_adv[lo_adv.model == m].itertuples()} for m in ["svm_rbf", "hgb", "rf"]},
        "ensemble": {r.held_out: r._asdict() for r in en[(en.model == "soft_vote") & (en["eval"] == "loso")].itertuples()},
        "fasttext": {r.held_out: r._asdict() for r in ft[ft["eval"] == "loso"].itertuples()}}
rows = []
for m, per_src in loso.items():
    assert set(per_src) == set(cfg.SOURCES), f"{m}: LOSO incomplete"
    for src in cfg.SOURCES:
        r = per_src[src]
        n_pos = round(r["n"] * r["pos_rate"])
        n_neg = r["n"] - n_pos
        row = {"model": m, "held_out": src, "n_pos": n_pos, "recall": r["recall"]}
        row["recall_ci_low"], row["recall_ci_high"] = wilson(round(r["recall"] * n_pos), n_pos)
        if n_neg > 0:  # not for Nazario / Nigerian_Fraud
            row.update(n_neg=n_neg, fpr=r["fpr"])
            row["fpr_ci_low"], row["fpr_ci_high"] = wilson(round(r["fpr"] * n_neg), n_neg)
        rows.append(row)
loso_ci = pd.DataFrame(rows).round(4)
loso_ci.to_csv(T / "significance_loso.csv", index=False)
print(loso_ci[loso_ci.held_out == "Nazario"][["model", "recall", "recall_ci_low", "recall_ci_high"]].to_string(index=False))
