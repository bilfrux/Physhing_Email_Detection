"""Live demo: classify an e-mail as phishing/spam or legitimate, and show why.

Model = the project baseline (TF-IDF + logistic regression, C read from
reports/tables/baseline_results.json), trained on the frozen training split only.
It is trained once and cached in data/processed/demo_baseline.joblib.

Usage (from the repository root, inside the venv):
  python demo_predict.py              # the four prepared scenarios
  python demo_predict.py mail.txt     # your own e-mail: first line = subject, the rest = body
  python demo_predict.py -i           # paste an e-mail in the terminal, then Ctrl-D

Needs data/processed/corpus.parquet and split.csv (run_all.sh steps 01 and 02).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np

from phish import config as cfg
from phish.data import load_split
from phish.features import BASELINE_TEXT, baseline_model
from phish.text import clean_text

MODEL_PATH = cfg.PROCESSED / "demo_baseline.joblib"
THRESHOLD = 0.5

SCENARIOS = [
    ("1. Classic phishing (urgency + link + account)",
     "Urgent: your account has been suspended",
     "Dear customer,\n\nWe detected unusual activity on your account. Your access has been suspended.\n"
     "To restore it, verify your identity within 24 hours by clicking the link below:\n"
     "http://secure-account-verify.example.com/login\n\nIf you do not confirm, your account will be closed.\n"
     "Thank you,\nCustomer Security Team"),
    ("2. Legitimate work e-mail",
     "Notes from today's project meeting",
     "Hi all,\n\nThanks for coming to the meeting this morning. As agreed, Dylan sends the updated figures "
     "on Thursday and Ambroise reviews the evaluation section of the report.\n"
     "The next meeting is on Monday at 10am in room 204.\n\nBest,\nImene"),
    ("3. Modern scam (parcel delivery fee, like Nazario 2016-2022)",
     "Your parcel is waiting for delivery",
     "Hello,\n\nYour package could not be delivered because of unpaid shipping fees (1.99 EUR).\n"
     "Please confirm your delivery address and pay the fee here so we can deliver it tomorrow:\n"
     "http://parcel-tracking-fee.example.net/pay\n\nRegards,\nDelivery service"),
    ("4. Shortcut test: the SAME scam as 3 + an Enron-style signature",
     "Your parcel is waiting for delivery",
     "Hello,\n\nYour package could not be delivered because of unpaid shipping fees (1.99 EUR).\n"
     "Please confirm your delivery address and pay the fee here so we can deliver it tomorrow:\n"
     "http://parcel-tracking-fee.example.net/pay\n\nRegards,\nDelivery service\n"
     "Vince Kaminski\nEnron Research Group, Houston, 713 853 3848"),
]


def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    c = json.load(open(cfg.TAB / "baseline_results.json"))["best_C"]
    print(f"training the baseline (C = {c:g}) on the frozen training split, once ...", flush=True)
    t = time.time()
    _, train, _ = load_split(columns=["source", "label", BASELINE_TEXT])
    assert train.label.isin([0, 1]).all() and len(train) == 57_108, "unexpected training split"
    model = baseline_model(c).fit(train[BASELINE_TEXT], train.label)
    joblib.dump(model, MODEL_PATH)
    print(f"done in {time.time() - t:.0f}s, saved to {MODEL_PATH.relative_to(ROOT)}\n", flush=True)
    return model


def explain(model, subject, body, k=6):
    """Probability of phishing/spam and the words that pushed the score up or down."""
    raw = (subject + " \n " + body)[:cfg.MAX_CHARS]  # same text as data.build_text
    text = clean_text(raw, mask=False)  # same cleaning as the baseline input (text_min)
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([text])
    p = float(clf.predict_proba(x)[0, 1])
    idx = x.indices
    contrib = x.data * clf.coef_[0][idx]  # weight of each word in this e-mail (log-odds)
    vocab = vec.get_feature_names_out()
    order = np.argsort(contrib)
    up = [(vocab[idx[i]], contrib[i]) for i in order[::-1][:k] if contrib[i] > 0]
    down = [(vocab[idx[i]], contrib[i]) for i in order[:k] if contrib[i] < 0]
    return p, up, down


def show(model, title, subject, body):
    p, up, down = explain(model, subject, body)
    verdict = "PHISHING / SPAM" if p >= THRESHOLD else "LEGITIMATE"
    print("=" * 72)
    print(title)
    print(f"Subject: {subject}")
    print(f"-> {verdict}   P(phishing/spam) = {p:.3f}   (threshold {THRESHOLD})")
    print("   words pushing towards phishing:", ", ".join(f"{w} (+{c:.2f})" for w, c in up) or "-")
    print("   words pushing towards legit   :", ", ".join(f"{w} ({c:.2f})" for w, c in down) or "-")


def main():
    model = get_model()
    args = sys.argv[1:]
    if not args:
        for s in SCENARIOS:
            show(model, *s)
        print("=" * 72)
        return
    if args[0] == "-i":
        print("Paste the e-mail (first line = subject), then press Ctrl-D:")
        lines = sys.stdin.read().splitlines()
    else:
        lines = Path(args[0]).read_text(encoding="utf-8", errors="replace").splitlines()
    subject, body = (lines[0], "\n".join(lines[1:])) if lines else ("", "")
    show(model, "Your e-mail", subject, body)
    print("=" * 72)


if __name__ == "__main__":
    main()
