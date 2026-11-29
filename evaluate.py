import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_prep import SENT_SPLIT, prep_texts

SOURCE_RE = re.compile(r"^(.+?)\s+on\s+[A-Za-z]+-ASSET-", re.I)
ACTION_RE = re.compile(r"recorded that\s+(.+?)\.?$", re.I)
SHORT_ALERT_MAX_SENTENCES = 5
EXPECTED_SIZES = {"train": 40000, "val": 5000, "test": 5000}


def parse_args():
    ap = argparse.ArgumentParser(description="Unified evaluation and error analysis on the official test split.")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--out_dir", default="evaluation_outputs")
    ap.add_argument("--hf_config", default=None)
    ap.add_argument("--models", nargs="+", default=["logreg", "linear_svm"])
    ap.add_argument("--primary", default="logreg")
    ap.add_argument("--extra_predictions", nargs="*", default=[], help="NAME=PATH.csv with columns text,true,pred and optional confidence")
    ap.add_argument("--top_pairs", type=int, default=8)
    ap.add_argument("--sample_pairs", type=int, default=5)
    ap.add_argument("--samples_per_pair", type=int, default=3)
    ap.add_argument("--min_slice", type=int, default=20)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fill_report", nargs="*", default=[], help="markdown files whose <!-- AUTO:name --> blocks are regenerated")
    return ap.parse_args()


def load_splits(data_dir, hf_config):
    paths = [Path(data_dir) / f"{s}.jsonl" for s in ("train", "validation", "test")]
    if all(p.exists() for p in paths):
        frames = [pd.read_json(p, lines=True) for p in paths]
        return frames[0], frames[1], frames[2], "local official splits"
    from datasets import load_dataset

    ds = load_dataset("tegridydev/opensec-triage", hf_config) if hf_config else load_dataset("tegridydev/opensec-triage")
    return ds["train"].to_pandas(), ds["validation"].to_pandas(), ds["test"].to_pandas(), "Hugging Face (official splits)"


def validate_splits(train, val, test):
    for name, df in (("train", train), ("validation", val), ("test", test)):
        missing = {"text", "target"} - set(df.columns)
        if missing:
            raise SystemExit(f"{name} split is missing columns: {sorted(missing)}")
        if df["text"].isna().any() or df["target"].isna().any():
            raise SystemExit(f"{name} split contains missing values")


def fingerprint(df):
    h = hashlib.sha256()
    for t, y in zip(df["text"], df["target"]):
        h.update(f"{t}\t{y}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}".rstrip("0").rstrip(".") if np.isfinite(v) else "n/a"
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df):
    if df is None or len(df) == 0:
        return "_no rows_"
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([head, sep, *body])


def macro_f1(yt, yp, k):
    cm = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    pred_n = cm.sum(axis=0)
    true_n = cm.sum(axis=1)
    prec = np.divide(tp, pred_n, out=np.zeros(k), where=pred_n > 0)
    rec = np.divide(tp, true_n, out=np.zeros(k), where=true_n > 0)
    den = prec + rec
    f1 = np.divide(2 * prec * rec, den, out=np.zeros(k), where=den > 0)
    return f1.mean()


def bootstrap_ci(yt, yp, k, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(yt)
    f1s = np.empty(n_boot)
    accs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        f1s[i] = macro_f1(yt[idx], yp[idx], k)
        accs[i] = (yt[idx] == yp[idx]).mean()
    return np.percentile(f1s, [2.5, 97.5]), np.percentile(accs, [2.5, 97.5])


def to_codes(values, labels):
    code = {l: i for i, l in enumerate(labels)}
    unknown = sorted(set(values) - set(code))
    if unknown:
        raise SystemExit(f"labels outside the official label set: {unknown}")
    return np.array([code[v] for v in values])


def majority_map(preps, targets):
    df = pd.DataFrame({"prep": list(preps), "target": list(targets)})
    counts = df.groupby(["prep", "target"]).size().rename("n").reset_index()
    counts = counts.sort_values(["prep", "n", "target"], ascending=[True, False, True])
    return counts.drop_duplicates("prep").set_index("prep")["target"]


def class_distribution(train, val, test, labels):
    rows = []
    for l in labels:
        row = {"class": l}
        for n, df in (("train", train), ("val", val), ("test", test)):
            c = int((df["target"] == l).sum())
            row[f"{n}_n"] = c
            row[f"{n}_pct"] = round(100 * c / len(df), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def leakage_audit(train, val, test, prepared):
    splits = {"train": train, "val": val, "test": test}
    overlap = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        raw_hit = splits[b]["text"].isin(set(splits[a]["text"]))
        prep_hit = pd.Series(prepared[b]).isin(set(prepared[a]))
        overlap.append({"check": f"{b} rows also present in {a}", "rows_checked": len(splits[b]),
                        "identical_raw_text": int(raw_hit.sum()), "identical_prepared_text": int(prep_hit.sum()),
                        "prepared_pct": round(100 * prep_hit.mean(), 2)})
    within = [{"split": n, "rows": len(df), "unique_raw": int(df["text"].nunique()),
               "unique_prepared": len(set(prepared[n]))} for n, df in splits.items()]
    pooled = pd.concat([pd.DataFrame({"split": n, "prep": prepared[n], "target": splits[n]["target"].to_numpy()})
                        for n in splits], ignore_index=True)
    n_labels = pooled.groupby("prep")["target"].transform("nunique")
    maj = majority_map(pooled["prep"], pooled["target"])
    maj_label = pooled["prep"].map(maj)
    agrees = (pooled["target"] == maj_label).to_numpy()
    is_test = (pooled["split"] == "test").to_numpy()
    off = ~agrees
    conflict_pairs = (pd.DataFrame({"majority_label": maj_label[off].to_numpy(), "other_label": pooled["target"][off].to_numpy()})
                      .value_counts().reset_index(name="rows").head(10))
    train_maj = majority_map(prepared["train"], train["target"])
    test_prep = pd.Series(prepared["test"])
    covered = test_prep.isin(train_maj.index).to_numpy()
    lookup_acc = float("nan")
    if covered.any():
        lookup_pred = test_prep[covered].map(train_maj).to_numpy()
        lookup_acc = float((lookup_pred == test["target"].to_numpy()[covered]).mean())
    summary = {
        "rows_with_conflicting_labels_pct": round(100 * float((n_labels > 1).mean()), 3),
        "conflicting_prepared_texts": int(pooled.loc[n_labels > 1, "prep"].nunique()),
        "ceiling_accuracy_test": round(float(agrees[is_test].mean()), 4),
        "ceiling_accuracy_all_splits": round(float(agrees.mean()), 4),
        "test_rows_with_prepared_text_seen_in_train_pct": round(100 * float(covered.mean()), 2),
        "train_lookup_accuracy_on_seen_test_rows": round(lookup_acc, 4) if np.isfinite(lookup_acc) else None,
    }
    return pd.DataFrame(overlap), pd.DataFrame(within), conflict_pairs, summary


def event_table(raw_texts):
    rows = []
    for raw in raw_texts:
        parts = SENT_SPLIT.split(str(raw).strip())
        first = parts[0] if parts else ""
        src = SOURCE_RE.match(first)
        act = ACTION_RE.search(first)
        rows.append({
            "event_source": src.group(1).strip() if src else " ".join(first.split()[:3]),
            "event_action": act.group(1).strip()[:90] if act else "unparsed",
            "n_sentences": len(parts),
        })
    out = pd.DataFrame(rows)
    out["short_alert"] = out["n_sentences"] <= SHORT_ALERT_MAX_SENTENCES
    return out


def load_systems(args, test, labels):
    systems = {}
    raw_models = {}
    for name in args.models:
        path = Path(args.models_dir) / f"{name}.joblib"
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        model = joblib.load(path)
        pred = np.asarray(model.predict(test["text"]))
        conf = model.predict_proba(test["text"]).max(axis=1) if hasattr(model, "predict_proba") else None
        systems[name] = {"pred": pred, "conf": conf}
        raw_models[name] = model
    for item in args.extra_predictions:
        name, _, path = item.partition("=")
        df = pd.read_csv(path)
        if len(df) != len(test) or not (df["true"].to_numpy() == test["target"].to_numpy()).all():
            raise SystemExit(f"{path} is not aligned with the test split (row count or true labels differ)")
        if "text" in df.columns and not (df["text"].to_numpy() == test["text"].to_numpy()).all():
            raise SystemExit(f"{path} text column does not match the test split order")
        systems[name] = {"pred": df["pred"].to_numpy(), "conf": df["confidence"].to_numpy() if "confidence" in df.columns else None}
    if not systems:
        raise SystemExit("no systems to evaluate")
    return systems, raw_models


def headline(name, y_true, y_pred, labels, args):
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    _, _, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    k = len(labels)
    yt, yp = to_codes(y_true, labels), to_codes(y_pred, labels)
    f_ci, a_ci = bootstrap_ci(yt, yp, k, args.n_boot, args.seed)
    return {"system": name, "accuracy": float((y_true == y_pred).mean()), "acc_ci_low": a_ci[0], "acc_ci_high": a_ci[1],
            "macro_precision": mp, "macro_recall": mr, "macro_f1": mf, "f1_ci_low": f_ci[0], "f1_ci_high": f_ci[1],
            "weighted_f1": wf, "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "mcc": matthews_corrcoef(y_true, y_pred), "n_test": len(y_true)}


def per_class(name, y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"system": name, "class": labels, "precision": p, "recall": r, "f1": f, "support": s,
                         "predicted": [int((y_pred == l).sum()) for l in labels]})


def confused_pairs(cm, labels, top):
    directed = []
    total_err = int(cm.sum() - np.trace(cm))
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            if i != j and cm[i, j] > 0:
                directed.append({"true": t, "predicted": p, "count": int(cm[i, j]),
                                 "pct_of_true_class": round(100 * cm[i, j] / max(cm[i].sum(), 1), 2),
                                 "pct_of_all_errors": round(100 * cm[i, j] / max(total_err, 1), 2)})
    directed = pd.DataFrame(directed).sort_values("count", ascending=False).head(top) if directed else pd.DataFrame()
    undirected = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            c = int(cm[i, j] + cm[j, i])
            if c > 0:
                undirected.append({"class_a": labels[i], "class_b": labels[j], "a_as_b": int(cm[i, j]), "b_as_a": int(cm[j, i]), "total": c})
    undirected = pd.DataFrame(undirected).sort_values("total", ascending=False).head(top) if undirected else pd.DataFrame()
    return directed, undirected


def slice_table(df, key, min_n, top, by):
    g = df.groupby(key).agg(n=("correct", "size"), correct_n=("correct", "sum")).reset_index()
    g["errors"] = g["n"] - g["correct_n"]
    g["accuracy"] = g["correct_n"] / g["n"]
    g["error_share_pct"] = 100 * g["errors"] / max(int(g["errors"].sum()), 1)
    g = g[g["n"] >= min_n].drop(columns="correct_n")
    g = g.sort_values(by, ascending=(by == "accuracy")).head(top)
    return g[[key, "n", "errors", "accuracy", "error_share_pct"]]


def confidence_analysis(conf, correct):
    edges = np.linspace(0, 1, 11)
    ids = np.digitize(conf, edges[1:-1])
    ece = 0.0
    bins = []
    for b in range(10):
        m = ids == b
        if not m.any():
            continue
        ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
        bins.append({"confidence_bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                     "mean_confidence": conf[m].mean(), "accuracy": correct[m].mean()})
    n_err = max(int((~correct).sum()), 1)
    thresholds = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
        acc_m = conf >= t
        thresholds.append({"threshold": t, "coverage_pct": 100 * acc_m.mean(),
                           "accuracy_on_accepted": correct[acc_m].mean() if acc_m.any() else float("nan"),
                           "errors_routed_to_review_pct": 100 * int((~correct & ~acc_m).sum()) / n_err})
    return pd.DataFrame(bins), pd.DataFrame(thresholds), float(ece)


def plot_confusion(cm, labels, title, path):
    k = len(labels)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(max(13, 1.9 * k), max(6, 0.9 * k)))
    for ax, data, sub, f in ((axes[0], cm, "Counts", "d"), (axes[1], norm, "Row-normalised (recall)", ".2f")):
        ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(k))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(k))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title} - {sub}")
        cut = data.max() / 2
        for i in range(k):
            for j in range(k):
                ax.text(j, i, format(data[i, j], f), ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > cut else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_reliability(bins, ece, title, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.plot(bins["mean_confidence"], bins["accuracy"], marker="o")
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{title} (ECE {ece:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_per_class_f1(pc, path):
    wide = pc.pivot(index="class", columns="system", values="f1")
    ax = wide.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1 on the test split")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def agreement_table(systems, y_true):
    rows = []
    names = list(systems)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ca = systems[a]["pred"] == y_true
            cb = systems[b]["pred"] == y_true
            both_wrong = ~ca & ~cb
            only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
            p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
            rows.append({"system_a": a, "system_b": b, "both_correct": int((ca & cb).sum()), "only_a_correct": only_a,
                         "only_b_correct": only_b, "both_wrong": int(both_wrong.sum()),
                         "both_wrong_same_label": int((both_wrong & (systems[a]["pred"] == systems[b]["pred"])).sum()),
                         "mcnemar_exact_p": p})
    return pd.DataFrame(rows)


def consistency_checks(args, systems, raw_models, test, labels, sizes):
    rows = []

    def add(check, ok, detail, warn_only=False):
        rows.append({"check": check, "status": "PASS" if ok else ("WARN" if warn_only else "FAIL"), "detail": detail})

    for k, exp in EXPECTED_SIZES.items():
        add(f"{k} split size equals official ({exp})", sizes[k] == exp, f"found {sizes[k]}", warn_only=True)
    for name, model in raw_models.items():
        classes = list(getattr(model, "classes_", []))
        add(f"{name}.classes_ equals sorted label set", classes == labels, f"{classes}")
        saved = Path(args.models_dir) / f"{name}_test_predictions.csv"
        if saved.exists():
            df = pd.read_csv(saved)
            aligned = len(df) == len(test) and (df["text"].to_numpy() == test["text"].to_numpy()).all()
            add(f"{name}: saved predictions are aligned with the test split", aligned, f"{saved.name}")
            if aligned:
                agree = float((df["pred"].to_numpy() == systems[name]["pred"]).mean())
                add(f"{name}: re-predicted labels equal saved predictions", agree == 1.0, f"agreement {agree:.4f}")
        else:
            add(f"{name}: saved predictions present", False, f"{saved} not found", warn_only=True)
    deployed_path = Path(args.models_dir) / "triage_model.joblib"
    if deployed_path.exists() and "logreg" in systems:
        same = bool((np.asarray(joblib.load(deployed_path).predict(test["text"])) == systems["logreg"]["pred"]).all())
        add("triage_model.joblib predicts identically to logreg.joblib", same, "deployed artefact check")
    metrics_path = Path(args.models_dir) / "metrics.json"
    if metrics_path.exists():
        reported = json.loads(metrics_path.read_text())
        dep = reported.get("deployed_model")
        if dep in systems:
            h = headline(dep, test["target"].to_numpy(), systems[dep]["pred"], labels, argparse.Namespace(n_boot=10, seed=0))
            ok = abs(h["accuracy"] - reported["accuracy"]) < 1e-4 and abs(h["macro_f1"] - reported["f1_macro"]) < 1e-4
            add("recomputed accuracy and macro F1 match models/metrics.json", ok,
                f"reported acc {reported['accuracy']} / F1 {reported['f1_macro']} vs recomputed {h['accuracy']:.4f} / {h['macro_f1']:.4f}")
    else:
        add("models/metrics.json present", False, f"{metrics_path} not found", warn_only=True)
    return pd.DataFrame(rows)


def sample_block(errors, pairs, n_pairs, per_pair, seed):
    lines = []
    for _, r in pairs.head(n_pairs).iterrows():
        sub = errors[(errors["true"] == r["true"]) & (errors["predicted"] == r["predicted"])]
        pick = sub.sample(min(per_pair, len(sub)), random_state=seed)
        lines.append(f"**true `{r['true']}` -> predicted `{r['predicted']}`** ({int(r['count'])} errors)\n")
        for _, e in pick.iterrows():
            conf = "n/a" if pd.isna(e["confidence"]) else f"{e['confidence']:.2f}"
            seen = str(e["model_input"]).replace("`", "'")
            seen = seen if len(seen) <= 360 else seen[:357] + "..."
            lines.append(f"- confidence {conf} | source: {e['event_source']} | action: {e['event_action']}\n  - model input: `{seen}`")
        lines.append("")
    return "\n".join(lines) if lines else "_no misclassified samples_"


def fill_blocks(path, blocks):
    p = Path(path)
    if not p.exists():
        print(f"fill_report: {path} not found")
        return
    text = p.read_text(encoding="utf-8")
    filled, missing = [], []
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- AUTO:{re.escape(name)} -->)(.*?)(<!-- /AUTO:{re.escape(name)} -->)", re.S)
        text, n = pattern.subn(lambda m: f"{m.group(1)}\n\n{body}\n\n{m.group(3)}", text)
        (filled if n else missing).append(name)
    p.write_text(text, encoding="utf-8")
    print(f"fill_report {path}: filled {filled}; no marker for {missing}")


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, val, test, source = load_splits(args.data_dir, args.hf_config)
    validate_splits(train, val, test)
    labels = sorted(set(train["target"]) | set(val["target"]) | set(test["target"]))
    sizes = {"train": len(train), "val": len(val), "test": len(test)}
    print(f"Source: {source} | {sizes} | classes: {labels}")

    prepared = {"train": prep_texts(train["text"]), "val": prep_texts(val["text"]), "test": prep_texts(test["text"])}
    y_true = test["target"].to_numpy()
    k = len(labels)

    dist = class_distribution(train, val, test, labels)
    overlap, within, conflict_pairs, leak = leakage_audit(train, val, test, prepared)
    systems, raw_models = load_systems(args, test, labels)
    checks = consistency_checks(args, systems, raw_models, test, labels, sizes)
    events = event_table(test["text"])
    events["model_input"] = prepared["test"]
    events["short_alert"] = events["short_alert"].astype(bool)

    heads, pcs, per_system = [], [], {}
    for name, s in systems.items():
        pred = s["pred"]
        heads.append(headline(name, y_true, pred, labels, args))
        pcs.append(per_class(name, y_true, pred, labels))
        cm = confusion_matrix(y_true, pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f"confusion_matrix_{name}.csv")
        plot_confusion(cm, labels, name, out / f"confusion_matrix_{name}.png")
        directed, undirected = confused_pairs(cm, labels, args.top_pairs)
        directed.to_csv(out / f"top_confused_pairs_{name}.csv", index=False)
        correct = pred == y_true
        frame = events.copy()
        frame["true"], frame["predicted"], frame["correct"] = y_true, pred, correct
        frame["confidence"] = s["conf"] if s["conf"] is not None else np.nan
        errors = frame[~frame["correct"]].copy()
        errors.insert(0, "test_row", errors.index)
        errors["raw_text"] = test["text"].to_numpy()[errors.index]
        errors.drop(columns=["correct", "short_alert"]).to_csv(out / f"misclassified_{name}.csv", index=False)
        slices = {
            "by_event_source": slice_table(frame, "event_source", args.min_slice, 10, "accuracy"),
            "by_event_action": slice_table(frame, "event_action", args.min_slice, 10, "errors"),
            "by_short_alert": frame.groupby("short_alert").agg(n=("correct", "size"), accuracy=("correct", "mean")).reset_index(),
            "by_n_sentences": frame.groupby("n_sentences").agg(n=("correct", "size"), accuracy=("correct", "mean")).reset_index(),
        }
        for sname, sdf in slices.items():
            sdf.to_csv(out / f"slice_{sname}_{name}.csv", index=False)
        conf_info = None
        if s["conf"] is not None:
            bins, thr, ece = confidence_analysis(np.asarray(s["conf"], dtype=float), correct)
            bins.to_csv(out / f"confidence_bins_{name}.csv", index=False)
            thr.to_csv(out / f"confidence_thresholds_{name}.csv", index=False)
            plot_reliability(bins, ece, name, out / f"reliability_{name}.png")
            conf_info = {"bins": bins, "thr": thr, "ece": ece,
                         "mean_conf_correct": float(np.mean(s["conf"][correct])),
                         "mean_conf_wrong": float(np.mean(s["conf"][~correct])) if (~correct).any() else float("nan")}
        per_system[name] = {"cm": cm, "directed": directed, "undirected": undirected, "errors": errors,
                            "slices": slices, "conf": conf_info}

    head_df = pd.DataFrame(heads)
    pc_df = pd.concat(pcs, ignore_index=True)
    head_df.to_csv(out / "headline_metrics.csv", index=False)
    pc_df.to_csv(out / "per_class_metrics.csv", index=False)
    plot_per_class_f1(pc_df, out / "per_class_f1.png")
    agree = agreement_table(systems, y_true)
    agree.to_csv(out / "model_agreement.csv", index=False)
    checks.to_csv(out / "consistency_checks.csv", index=False)
    overlap.to_csv(out / "leakage_overlap.csv", index=False)
    dist.to_csv(out / "class_distribution.csv", index=False)

    primary = args.primary if args.primary in systems else next(iter(systems))
    pc_wide = pd.DataFrame({"class": labels, "support": pc_df[pc_df["system"] == primary]["support"].to_numpy()})
    for name in systems:
        sub = pc_df[pc_df["system"] == name]
        pc_wide[f"{name}_P"] = sub["precision"].to_numpy()
        pc_wide[f"{name}_R"] = sub["recall"].to_numpy()
        pc_wide[f"{name}_F1"] = sub["f1"].to_numpy()

    blocks = {}
    blocks["class_distribution"] = md_table(dist) + f"\n\nImbalance ratio (largest / smallest train class): {dist['train_n'].max() / max(dist['train_n'].min(), 1):.2f}"
    blocks["leakage"] = ("**Cross-split overlap**\n\n" + md_table(overlap) + "\n\n**Duplicates within each split**\n\n" + md_table(within) +
                         "\n\n**Label-conflict and ceiling diagnostics (prepared text)**\n\n" +
                         md_table(pd.DataFrame([{"metric": a, "value": b} for a, b in leak.items()])) +
                         "\n\n**Most frequent label conflicts on identical prepared text (majority label vs other label)**\n\n" + md_table(conflict_pairs))
    blocks["checks"] = md_table(checks)
    blocks["headline"] = md_table(head_df[["system", "accuracy", "acc_ci_low", "acc_ci_high", "macro_precision", "macro_recall",
                                           "macro_f1", "f1_ci_low", "f1_ci_high", "weighted_f1", "balanced_accuracy", "mcc", "n_test"]])
    blocks["per_class"] = md_table(pc_wide)
    pair_md = []
    for name, d in per_system.items():
        pair_md.append(f"**{name}: top directed confusions**\n\n{md_table(d['directed'])}\n\n**{name}: top unordered pairs**\n\n{md_table(d['undirected'])}")
    blocks["pairs"] = "\n\n".join(pair_md)
    blocks["samples"] = sample_block(per_system[primary]["errors"], per_system[primary]["directed"],
                                     args.sample_pairs, args.samples_per_pair, args.seed)
    slice_md = []
    for name, d in per_system.items():
        for sname, sdf in d["slices"].items():
            slice_md.append(f"**{name}: {sname}**\n\n{md_table(sdf)}")
    blocks["slices"] = "\n\n".join(slice_md)
    blocks["shared_errors"] = md_table(agree) if len(agree) else "_single system evaluated_"
    conf_md = []
    for name, d in per_system.items():
        c = d["conf"]
        if c is None:
            conf_md.append(f"**{name}**: no probability output (decision-function model).")
            continue
        conf_md.append(f"**{name}**: ECE {c['ece']:.4f}; mean confidence when correct {c['mean_conf_correct']:.3f}, when wrong {c['mean_conf_wrong']:.3f}\n\n"
                       f"{md_table(c['bins'])}\n\n{md_table(c['thr'])}")
    blocks["confidence"] = "\n\n".join(conf_md)

    ph = head_df[head_df["system"] == primary].iloc[0]
    weakest = pc_df[pc_df["system"] == primary].sort_values("f1").head(3)
    lines = [f"- Primary system: `{primary}` on {int(ph['n_test'])} test alerts",
             f"- Accuracy {ph['accuracy']:.4f} (95% CI {ph['acc_ci_low']:.4f}-{ph['acc_ci_high']:.4f}); macro-F1 {ph['macro_f1']:.4f} (95% CI {ph['f1_ci_low']:.4f}-{ph['f1_ci_high']:.4f})",
             "- Weakest classes by F1: " + "; ".join(f"`{r['class']}` F1 {r['f1']:.3f} (P {r['precision']:.3f}, R {r['recall']:.3f}, n={int(r['support'])})" for _, r in weakest.iterrows())]
    d = per_system[primary]["directed"]
    if len(d):
        lines.append("- Top confusions: " + "; ".join(f"`{r['true']}` -> `{r['predicted']}` ({int(r['count'])})" for _, r in d.head(3).iterrows()))
    if per_system[primary]["conf"] is not None:
        lines.append(f"- Confidence calibration: ECE {per_system[primary]['conf']['ece']:.4f}")
    lines.append(f"- Test rows whose prepared text also occurs in train: {leak['test_rows_with_prepared_text_seen_in_train_pct']}%; ceiling accuracy for any model that only sees the prepared text: {leak['ceiling_accuracy_test']}")
    blocks["handoff_numbers"] = "\n".join(lines)

    report = "\n\n".join(f"## {n}\n\n{b}" for n, b in blocks.items())
    (out / "report_tables.md").write_text(report, encoding="utf-8")
    summary = {"data_source": source, "sizes": sizes, "labels": labels, "test_sha256_16": fingerprint(test),
               "primary": primary, "headline": heads, "leakage": leak,
               "checks": checks.to_dict(orient="records")}
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    print(md_table(head_df[["system", "accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_ci_low", "f1_ci_high"]]))
    print(md_table(checks))
    for path in args.fill_report:
        fill_blocks(path, blocks)
    print(f"Outputs written to {out}/")


if __name__ == "__main__":
    main()
