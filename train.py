"""Part 3: model development & training (Logistic Regression baseline vs Linear SVM).

Run from the repo root:  python train.py
Uses the OFFICIAL splits of tegridydev/opensec-triage (40k train / 5k validation / 5k test).
Tuning uses validation only; the test set is scored once at the end.
"""
import json
import os
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from text_prep import TOKEN_PATTERN, prep_texts

SEED = 42
os.makedirs("models", exist_ok=True)


def load_data():
    local = [f"data/{s}.jsonl" for s in ("train", "validation", "test")]
    if all(os.path.exists(p) for p in local):
        return (*[pd.read_json(p, lines=True) for p in local], "local official splits")
    from datasets import load_dataset

    ds = load_dataset("tegridydev/opensec-triage")
    return ds["train"].to_pandas(), ds["validation"].to_pandas(), ds["test"].to_pandas(), "Hugging Face (official splits)"


train, val, test, source = load_data()
print(f"Source: {source} | train={len(train)} val={len(val)} test={len(test)}")
print(train["target"].value_counts().to_string())
print("Unique prepared texts in train:", len(set(prep_texts(train["text"]))), "of", len(train))


def build(kind, C, ngram_range):
    tfidf = TfidfVectorizer(ngram_range=ngram_range, min_df=2, max_df=0.95, sublinear_tf=True,
                            token_pattern=TOKEN_PATTERN, lowercase=True)
    clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED) if kind == "logreg" \
        else LinearSVC(C=C, random_state=SEED)
    # preprocessing is INSIDE the pipeline: raw text in, same steps in training and prediction
    return Pipeline([("prep", FunctionTransformer(prep_texts, validate=False)), ("tfidf", tfidf), ("clf", clf)])


grids = {
    "logreg": {"C": [1, 10, 50], "ngram_range": [(1, 2), (1, 3)]},
    "linear_svm": {"C": [0.1, 1, 10], "ngram_range": [(1, 2), (1, 3)]},
}

rows, best = [], {}
for kind, grid in grids.items():
    for p in ParameterGrid(grid):
        t0 = time.time()
        m = build(kind, **p).fit(train["text"], train["target"])
        f1 = f1_score(val["target"], m.predict(val["text"]), average="macro")
        rows.append({"model": kind, "C": p["C"], "ngram_range": str(p["ngram_range"]),
                     "val_f1_macro": round(f1, 4), "fit_seconds": round(time.time() - t0, 1)})
        print(rows[-1])
        if kind not in best or f1 > best[kind]["f1"]:  # ties keep the first (simplest) setting
            best[kind] = {"params": p, "f1": f1}
pd.DataFrame(rows).to_csv("models/tuning_results.csv", index=False)

# refit each best config on train+validation, score ONCE on test
full = pd.concat([train, val], ignore_index=True)
labels = sorted(full["target"].unique())
final = {}
for kind, info in best.items():
    m = build(kind, **info["params"]).fit(full["text"], full["target"])
    pred = m.predict(test["text"])
    joblib.dump(m, f"models/{kind}.joblib")
    out = pd.DataFrame({"text": test["text"], "true": test["target"], "pred": pred})
    if hasattr(m, "predict_proba"):
        out["confidence"] = m.predict_proba(test["text"]).max(axis=1).round(4)
    out.to_csv(f"models/{kind}_test_predictions.csv", index=False)
    final[kind] = {
        "best_params": {"C": info["params"]["C"], "ngram_range": list(info["params"]["ngram_range"])},
        "val_f1_macro": round(info["f1"], 4),
        "accuracy": round(accuracy_score(test["target"], pred), 4),
        "f1_macro": round(f1_score(test["target"], pred, average="macro"), 4),
        "confusion_matrix": confusion_matrix(test["target"], pred, labels=labels).tolist(),
        "report": classification_report(test["target"], pred, output_dict=True),
    }
    print(f"\n=== {kind} (test) ===")
    print(classification_report(test["target"], pred))

# Deployed model = Logistic Regression: the dashboard needs predict_proba for Confidence
# (LinearSVC has none). Validation scores are compared in tuning_results.csv.
deployed = "logreg"
joblib.dump(joblib.load(f"models/{deployed}.joblib"), "models/triage_model.joblib")

# top-level keys keep the format app.py already reads (accuracy, f1_macro, n_train, n_test, ...)
metrics = {"data_source": source, "n_train": len(full), "n_val": len(val), "n_test": len(test),
           "labels": labels, "deployed_model": deployed,
           "accuracy": final[deployed]["accuracy"], "f1_macro": final[deployed]["f1_macro"],
           "confusion_matrix": final[deployed]["confusion_matrix"], "report": final[deployed]["report"],
           "models": final}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("Saved models/: triage_model.joblib, logreg/linear_svm .joblib, *_test_predictions.csv, tuning_results.csv, metrics.json")
