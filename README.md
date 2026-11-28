# Tweet-Sentiment-ML-Benchmark
Twitter sentiment analysis with tweet-aware NLP preprocessing, a benchmark of 6 ML models plus VADER, and an advanced pipeline with feature selection, hyperparameter tuning, stacking, learning curves, word-level explanations and optional DistilBERT.
"""
Twitter Sentiment Analysis - ADVANCED TECHNIQUES
================================================
Builds on twitter_sentiment_comparison.py (keep both files in the same folder;
this file re-uses its tweet cleaner, feature builder and data loaders).

Techniques added on top of the basic multi-model comparison
-----------------------------------------------------------
 A. Chi-square FEATURE SELECTION       - keep only the most informative n-grams
 B. HYPERPARAMETER TUNING              - RandomizedSearchCV for LR and SVM
 C. STACKING ENSEMBLE                  - base learners -> meta Logistic Regression
 D. LEARNING CURVE                     - do we need more data or a better model?
 E. LOCAL EXPLANATION                  - which words pushed ONE tweet's prediction
 F. (optional) DistilBERT FINE-TUNING  - transformer model for comparison (--bert)

Install : pip install pandas numpy scikit-learn nltk matplotlib scipy joblib
          # only for --bert:
          pip install torch transformers

Run     : python twitter_sentiment_advanced.py train --data training.1600000.processed.noemoticon.csv --n 100000
          python twitter_sentiment_advanced.py train --data training.1600000.processed.noemoticon.csv --n 100000 --bert
          python twitter_sentiment_advanced.py predict "not happy with this service at all"
          python twitter_sentiment_advanced.py demo
"""

import argparse
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, learning_curve,
                                     train_test_split)
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from twitter_sentiment_comparison import (clean_tweet, demo_data, load_sentiment140,
                                          make_features, score_of)

warnings.filterwarnings("ignore")
MODEL_PATH = "twitter_sentiment_advanced.joblib"


def metrics_row(name, y, pred, proba, fit_t):
    return {"Model": name, "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred), "Recall": recall_score(y, pred),
            "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, proba),
            "Train (s)": fit_t}


# ---------------------------------------------------------------------------
# A. Feature selection
# ---------------------------------------------------------------------------
def select_features(Xtr, ytr, k):
    k = min(k, Xtr.shape[1])
    sel = SelectKBest(chi2, k=k).fit(Xtr, ytr)
    print(f"[A] chi2 selection: {Xtr.shape[1]} -> {k} features")
    return sel


# ---------------------------------------------------------------------------
# B. Hyper-parameter tuning
# ---------------------------------------------------------------------------
def tune(Xtr, ytr, n_iter):
    searches = {
        "LR": RandomizedSearchCV(
            LogisticRegression(max_iter=2000),
            {"C": loguniform(0.1, 20), "class_weight": [None, "balanced"]},
            n_iter=n_iter, cv=3, scoring="f1", random_state=42, n_jobs=-1),
        "SVM": RandomizedSearchCV(
            LinearSVC(),
            {"C": loguniform(0.05, 5), "class_weight": [None, "balanced"]},
            n_iter=n_iter, cv=3, scoring="f1", random_state=42, n_jobs=-1),
        "NB": RandomizedSearchCV(
            ComplementNB(), {"alpha": loguniform(0.05, 2)},
            n_iter=n_iter, cv=3, scoring="f1", random_state=42, n_jobs=-1),
    }
    best = {}
    for k, s in searches.items():
        s.fit(Xtr, ytr)
        best[k] = s.best_estimator_
        print(f"[B] tuned {k}: best CV F1 = {s.best_score_:.4f} | {s.best_params_}")
    return best


# ---------------------------------------------------------------------------
# C. Stacking
# ---------------------------------------------------------------------------
def build_stack(tuned):
    return StackingClassifier(
        estimators=[
            ("nb", clone(tuned["NB"])),
            ("lr", clone(tuned["LR"])),
            ("svm", CalibratedClassifierCV(clone(tuned["SVM"]), cv=3)),
            ("sgd", SGDClassifier(loss="modified_huber", alpha=2e-5, max_iter=30,
                                  random_state=42)),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        stack_method="auto", cv=3, n_jobs=1, passthrough=False)


# ---------------------------------------------------------------------------
# D. Learning curve
# ---------------------------------------------------------------------------
def plot_learning_curve(model, X, y):
    sizes, tr_s, va_s = learning_curve(
        clone(model), X, y, cv=3, scoring="f1", n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5), random_state=42)
    plt.figure(figsize=(6, 4.5))
    plt.plot(sizes, tr_s.mean(1), "o-", label="train F1")
    plt.plot(sizes, va_s.mean(1), "o-", label="validation F1")
    plt.fill_between(sizes, va_s.mean(1) - va_s.std(1), va_s.mean(1) + va_s.std(1), alpha=0.15)
    plt.xlabel("training examples")
    plt.ylabel("F1")
    plt.title("Learning curve (tuned Logistic Regression)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
    plt.close()
    gap = tr_s.mean(1)[-1] - va_s.mean(1)[-1]
    print(f"[D] learning curve saved. train/val gap at full size = {gap:.3f} "
          f"({'more data or regularisation may help' if gap > 0.05 else 'low variance: a stronger model may help'})")


# ---------------------------------------------------------------------------
# E. Local explanation (linear model, no extra libraries)
# ---------------------------------------------------------------------------
def explain_tweet(bundle, text, top=8):
    row = pd.DataFrame({"raw": [text]})
    row["clean"] = row["raw"].apply(clean_tweet)
    word_pipe = bundle["feats"].transformer_list[0][1]
    vocab = word_pipe.named_steps["tf"].get_feature_names_out()
    xw = word_pipe.transform(row)                       # TF-IDF of word block
    contrib = xw.multiply(bundle["explainer"].coef_[0][:len(vocab)]).tocoo()
    pairs = sorted(zip(contrib.col, contrib.data), key=lambda t: -abs(t[1]))[:top]
    print("    cleaned :", row.clean[0])
    for idx, c in pairs:
        print(f"    {'+' if c > 0 else '-'} {vocab[idx]:<22} {c:+.3f}")


# ---------------------------------------------------------------------------
# F. Optional DistilBERT fine-tuning
# ---------------------------------------------------------------------------
def train_bert(tr, te, n_train=20000, n_test=5000, epochs=1, max_len=64, bs=32):
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        print("[F] skipped: pip install torch transformers")
        return None
    name = "distilbert-base-uncased"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(dev)
    tr = tr.sample(min(n_train, len(tr)), random_state=1)
    te = te.sample(min(n_test, len(te)), random_state=1)

    def enc(texts):
        return tok(list(texts), truncation=True, padding=True, max_length=max_len, return_tensors="pt")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    t0 = time.time()
    model.train()
    for ep in range(epochs):
        idx = np.random.permutation(len(tr))
        for i in range(0, len(idx), bs):
            b = tr.iloc[idx[i:i + bs]]
            batch = {k: v.to(dev) for k, v in enc(b["raw"]).items()}
            out = model(**batch, labels=torch.tensor(b.y.values).to(dev))
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            if (i // bs) % 50 == 0:
                print(f"    epoch {ep + 1} step {i // bs} loss {out.loss.item():.3f}")
    fit_t = time.time() - t0

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            batch = {k: v.to(dev) for k, v in enc(te["raw"].iloc[i:i + 64]).items()}
            probs.append(torch.softmax(model(**batch).logits, -1)[:, 1].cpu().numpy())
    p = np.concatenate(probs)
    print("[F] DistilBERT done (trained on a subset, evaluated on a test subset)")
    return metrics_row("DistilBERT (subset)", te.y.values, (p >= 0.5).astype(int), p, fit_t)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train(data_path, n, demo=False, bert=False):
    df = demo_data() if demo else load_sentiment140(data_path, n)
    df["clean"] = df["raw"].apply(clean_tweet)
    print(f"Tweets: {len(df)}")
    tr, te = train_test_split(df, test_size=0.2, stratify=df.y, random_state=42)
    ytr, yte = tr.y.values, te.y.values

    feats = make_features(5000 if demo else 60000)
    Xtr, Xte = feats.fit_transform(tr, ytr), feats.transform(te)

    rows = []

    # reference: plain LR, all features
    t0 = time.time()
    ref = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    rows.append(metrics_row("Baseline LR (all features)", yte, ref.predict(Xte),
                            score_of(ref, Xte), time.time() - t0))

    # A
    sel = select_features(Xtr, ytr, 5000 if demo else 40000)
    Xtr_s, Xte_s = sel.transform(Xtr), sel.transform(Xte)
    t0 = time.time()
    lr_sel = LogisticRegression(max_iter=2000).fit(Xtr_s, ytr)
    rows.append(metrics_row("LR + chi2 selection", yte, lr_sel.predict(Xte_s),
                            score_of(lr_sel, Xte_s), time.time() - t0))

    # B
    tuned = tune(Xtr_s, ytr, n_iter=4 if demo else 8)
    models = {}
    for k, label in [("LR", "Tuned LR"), ("SVM", "Tuned SVM"), ("NB", "Tuned NB")]:
        m = tuned[k]
        if k == "SVM":
            m = CalibratedClassifierCV(m, cv=3)
        t0 = time.time()
        m.fit(Xtr_s, ytr) if k == "SVM" else None
        rows.append(metrics_row(label, yte, m.predict(Xte_s), score_of(m, Xte_s),
                                time.time() - t0))
        models[label] = m

    # C
    t0 = time.time()
    stack = build_stack(tuned).fit(Xtr_s, ytr)
    rows.append(metrics_row("Stacking ensemble", yte, stack.predict(Xte_s),
                            score_of(stack, Xte_s), time.time() - t0))
    models["Stacking ensemble"] = stack
    print("[C] stacking ensemble trained")

    # D
    plot_learning_curve(tuned["LR"], Xtr_s, ytr)

    # F
    if bert:
        r = train_bert(tr, te)
        if r:
            rows.append(r)

    res = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    pd.set_option("display.width", 200)
    print("\n" + res.round(4).to_string(index=False))
    res.to_csv("advanced_comparison.csv", index=False)

    plt.figure(figsize=(9, 4.5))
    plt.barh(res["Model"][::-1], res["F1"][::-1], color="#3b82f6")
    plt.xlim(max(0, res["F1"].min() - 0.03), min(1, res["F1"].max() + 0.01))
    plt.xlabel("F1 score")
    plt.title("Effect of each technique")
    plt.tight_layout()
    plt.savefig("advanced_comparison.png", dpi=150)
    plt.close()

    # choose best sklearn model, refit everything on ALL data, save bundle
    sk_best = next(m for m in res["Model"] if m in models)
    print(f"\nBest scikit-learn model: {sk_best}")
    feats_all = make_features(5000 if demo else 60000)
    Xall = feats_all.fit_transform(df, df.y)
    sel_all = SelectKBest(chi2, k=min(5000 if demo else 40000, Xall.shape[1])).fit(Xall, df.y)
    final = clone(models[sk_best]).fit(sel_all.transform(Xall), df.y)
    explainer = LogisticRegression(max_iter=2000).fit(Xall, df.y)   # for word-level explanations
    joblib.dump({"feats": feats_all, "sel": sel_all, "clf": final,
                 "explainer": explainer, "name": sk_best}, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")


def predict(text):
    b = joblib.load(MODEL_PATH)
    row = pd.DataFrame({"raw": [text]})
    row["clean"] = row["raw"].apply(clean_tweet)
    X = b["sel"].transform(b["feats"].transform(row))
    p = b["clf"].predict_proba(X)[0, 1]
    print(f"[{b['name']}] {'POSITIVE' if p >= 0.5 else 'NEGATIVE'}  (p_pos = {p:.2f})")
    print("  Why:")
    explain_tweet(b, text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="training.1600000.processed.noemoticon.csv")
    t.add_argument("--n", type=int, default=100000)
    t.add_argument("--bert", action="store_true", help="also fine-tune DistilBERT")
    sub.add_parser("demo")
    p = sub.add_parser("predict")
    p.add_argument("text")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, a.n, bert=a.bert)
    elif a.cmd == "demo":
        train(None, 0, demo=True)
    else:
        predict(a.text)


if __name__ == "__main__":
    main()
