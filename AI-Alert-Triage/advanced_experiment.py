import argparse
import ast
import copy
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_prep import TOKEN_PATTERN, normalize_text, prep_texts, strip_ids


def raw_stripped_texts(texts):
    return [normalize_text(strip_ids(str(t))) for t in texts]


TEXT_FNS = {"prepared": prep_texts, "raw_stripped": raw_stripped_texts}


def parse_args():
    ap = argparse.ArgumentParser(description="Transformer fine-tuning experiment and fair comparison against the TF-IDF baselines.")
    ap.add_argument("--stage", choices=["all", "train", "compare"], default="all")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--out_dir", default="models/advanced")
    ap.add_argument("--hf_config", default=None)
    ap.add_argument("--text_mode", choices=list(TEXT_FNS), default="prepared")
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--run_name", default="transformer")
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--class_weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--skip_char_baseline", action="store_true")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--review_target", type=float, default=0.95)
    ap.add_argument("--fill_report", nargs="*", default=[])
    return ap.parse_args()


def load_splits(data_dir, hf_config):
    paths = [Path(data_dir) / f"{s}.jsonl" for s in ("train", "validation", "test")]
    if all(p.exists() for p in paths):
        frames = [pd.read_json(p, lines=True) for p in paths]
        return frames[0], frames[1], frames[2], "local official splits"
    from datasets import load_dataset

    ds = load_dataset("tegridydev/opensec-triage", hf_config) if hf_config else load_dataset("tegridydev/opensec-triage")
    return ds["train"].to_pandas(), ds["validation"].to_pandas(), ds["test"].to_pandas(), "Hugging Face (official splits)"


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


def to_codes(values, labels):
    code = {l: i for i, l in enumerate(labels)}
    unknown = sorted(set(values) - set(code))
    if unknown:
        raise SystemExit(f"labels outside the official label set: {unknown}")
    return np.array([code[v] for v in values])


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


def bootstrap_f1_ci(yt, yp, k, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(yt)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[i] = macro_f1(yt[idx], yp[idx], k)
    return np.percentile(vals, [2.5, 97.5])


def paired_test(ya, yb, yt, k, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = macro_f1(yt[idx], ya[idx], k) - macro_f1(yt[idx], yb[idx], k)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    ca, cb = ya == yt, yb == yt
    a_only, b_only = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"delta_macro_f1": macro_f1(yt, ya, k) - macro_f1(yt, yb, k), "ci_low": lo, "ci_high": hi,
            "delta_accuracy": float(ca.mean() - cb.mean()), "challenger_only_correct": a_only,
            "baseline_only_correct": b_only, "mcnemar_exact_p": p}


def resolve_params(models_dir):
    mdir = Path(models_dir)
    params = {}
    mj = mdir / "metrics.json"
    if mj.exists():
        models = json.loads(mj.read_text()).get("models", {})
        for kind in ("logreg", "linear_svm"):
            if kind in models:
                bp = models[kind]["best_params"]
                params[kind] = (bp["C"], tuple(bp["ngram_range"]))
    tr = mdir / "tuning_results.csv"
    if tr.exists():
        df = pd.read_csv(tr)
        for kind in ("logreg", "linear_svm"):
            if kind not in params and (df["model"] == kind).any():
                sub = df[df["model"] == kind].reset_index(drop=True)
                row = sub.loc[sub["val_f1_macro"].idxmax()]
                params[kind] = (row["C"], tuple(ast.literal_eval(row["ngram_range"])))
    missing = [k for k in ("logreg", "linear_svm") if k not in params]
    if missing:
        raise SystemExit(f"cannot find tuned hyperparameters for {missing}: need {mj} or {tr}")
    return params


def build_baseline(kind, C, ngram, text_fn, seed):
    if kind == "char_ngram_svm":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)
        clf = LinearSVC(C=C, random_state=seed)
    else:
        vec = TfidfVectorizer(ngram_range=ngram, min_df=2, max_df=0.95, sublinear_tf=True,
                              token_pattern=TOKEN_PATTERN, lowercase=True)
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed) if kind == "logreg" \
            else LinearSVC(C=C, random_state=seed)
    return Pipeline([("prep", FunctionTransformer(text_fn, validate=False)), ("tfidf", vec), ("clf", clf)])


def fit_baseline(name, kind, C, ngram, text_fn, text_mode, train, val, test, seed):
    pipe = build_baseline(kind, C, ngram, text_fn, seed)
    t0 = time.time()
    pipe.fit(train["text"], train["target"])
    fit_seconds = time.time() - t0
    val_pred = np.asarray(pipe.predict(val["text"]))
    t0 = time.time()
    test_pred = np.asarray(pipe.predict(test["text"]))
    infer_seconds = time.time() - t0
    has_proba = hasattr(pipe, "predict_proba")
    print(f"fitted {name}: {fit_seconds:.1f}s")
    return {"name": name, "role": "baseline", "trained_on": "train", "input_text": text_mode, "val_pred": val_pred,
            "val_conf": pipe.predict_proba(val["text"]).max(axis=1) if has_proba else None,
            "test_pred": test_pred, "test_conf": pipe.predict_proba(test["text"]).max(axis=1) if has_proba else None,
            "fit_seconds": fit_seconds, "infer_ms": 1000 * infer_seconds / len(test), "device": "cpu"}


def load_reference(path, name, test):
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if len(df) != len(test) or not (df["text"].to_numpy() == test["text"].to_numpy()).all():
        print(f"skip {name}: {p} is not aligned with the test split")
        return None
    conf = df["confidence"].to_numpy() if "confidence" in df.columns else None
    return {"name": name, "role": "reference", "trained_on": "train+val", "input_text": "prepared", "val_pred": None, "val_conf": None,
            "test_pred": df["pred"].to_numpy(), "test_conf": conf, "fit_seconds": float("nan"),
            "infer_ms": float("nan"), "device": "cpu"}


def load_run(out, run, val, test):
    tp, vp, lg = out / f"{run}_test_predictions.csv", out / f"{run}_val_predictions.csv", out / f"{run}_training_log.json"
    if not tp.exists():
        print(f"skip run {run}: {tp} not found")
        return None, None
    log = json.loads(lg.read_text()) if lg.exists() else {}
    if log.get("smoke"):
        raise SystemExit(f"{run} is a smoke-test run and cannot be compared")
    if log.get("test_sha256_16") and log["test_sha256_16"] != fingerprint(test):
        raise SystemExit(f"{run} was trained against a different test split (fingerprint mismatch)")
    tdf = pd.read_csv(tp)
    if len(tdf) != len(test) or not (tdf["true"].to_numpy() == test["target"].to_numpy()).all():
        raise SystemExit(f"{tp} is not aligned with the test split")
    vdf = pd.read_csv(vp) if vp.exists() else None
    if vdf is not None and (len(vdf) != len(val) or not (vdf["true"].to_numpy() == val["target"].to_numpy()).all()):
        raise SystemExit(f"{vp} is not aligned with the validation split")
    system = {"name": run, "role": "challenger", "trained_on": "train", "input_text": log.get("text_mode", "unknown"), "val_pred": vdf["pred"].to_numpy() if vdf is not None else None,
              "val_conf": vdf["confidence"].to_numpy() if vdf is not None else None,
              "test_pred": tdf["pred"].to_numpy(), "test_conf": tdf["confidence"].to_numpy(),
              "fit_seconds": log.get("train_seconds", float("nan")),
              "infer_ms": 1000 * log["test_predict_seconds"] / len(test) if "test_predict_seconds" in log else float("nan"),
              "device": log.get("device", "unknown")}
    return system, log


def score_system(s, y_val, y_test, labels, n_boot, seed):
    k = len(labels)
    yt, yp = to_codes(y_test, labels), to_codes(s["test_pred"], labels)
    mp, mr, mf, _ = precision_recall_fscore_support(y_test, s["test_pred"], labels=labels, average="macro", zero_division=0)
    _, _, wf, _ = precision_recall_fscore_support(y_test, s["test_pred"], labels=labels, average="weighted", zero_division=0)
    lo, hi = bootstrap_f1_ci(yt, yp, k, n_boot, seed)
    val_f1 = f1_score(y_val, s["val_pred"], labels=labels, average="macro", zero_division=0) if s["val_pred"] is not None else float("nan")
    return {"system": s["name"], "role": s["role"], "trained_on": s["trained_on"], "input_text": s["input_text"], "val_macro_f1": val_f1,
            "test_accuracy": float((y_test == s["test_pred"]).mean()), "test_macro_precision": mp,
            "test_macro_recall": mr, "test_macro_f1": mf, "macro_f1_ci_low": lo, "macro_f1_ci_high": hi,
            "test_weighted_f1": wf, "fit_seconds": s["fit_seconds"], "infer_ms_per_alert": s["infer_ms"], "device": s["device"]}


def review_threshold(s, y_val, y_test, target):
    if s["val_conf"] is None or s["test_conf"] is None or s["val_pred"] is None:
        return None
    vc = s["val_pred"] == y_val
    tc = s["test_pred"] == y_test
    chosen = None
    for t in np.round(np.arange(0.30, 0.995, 0.01), 2):
        m = s["val_conf"] >= t
        if m.sum() >= 0.05 * len(vc) and vc[m].mean() >= target:
            chosen = float(t)
            break
    if chosen is None:
        return {"system": s["name"], "val_accuracy_target": target, "threshold_from_val": None, "val_coverage_pct": float("nan"),
                "test_coverage_pct": float("nan"), "test_accuracy_on_accepted": float("nan"), "test_errors_routed_to_review_pct": float("nan")}
    vm, tm = s["val_conf"] >= chosen, s["test_conf"] >= chosen
    n_err = max(int((~tc).sum()), 1)
    return {"system": s["name"], "val_accuracy_target": target, "threshold_from_val": chosen,
            "val_coverage_pct": 100 * float(vm.mean()), "test_coverage_pct": 100 * float(tm.mean()),
            "test_accuracy_on_accepted": float(tc[tm].mean()) if tm.any() else float("nan"),
            "test_errors_routed_to_review_pct": 100 * int((~tc & ~tm).sum()) / n_err}


def make_verdict(challenger, row, margin):
    d, lo, hi, p = row["delta_macro_f1"], row["ci_low"], row["ci_high"], row["mcnemar_exact_p"]
    head = (f"`{challenger}` vs `{row['baseline']}` on the same test rows: macro-F1 difference {d:+.4f} "
            f"(95% paired-bootstrap CI {lo:+.4f} to {hi:+.4f}; McNemar exact p = {p:.4f}).")
    if lo > 0 and d >= margin:
        tail = f"The gain is significant and at least the pre-set adoption margin of {margin:.3f} macro-F1: the transformer is a candidate to adopt, to be weighed against GPU or slower CPU inference and heavier dependencies."
    elif lo > 0:
        tail = f"The gain is statistically significant but below the pre-set adoption margin of {margin:.3f}: keep the TF-IDF model."
    elif hi < 0:
        tail = "The transformer is significantly worse: keep the TF-IDF model."
    else:
        tail = "No significant difference: keep the TF-IDF model (CPU-only, fast, native probabilities, lighter to deploy)."
    return head + " " + tail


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


def run_train(args, train, val, test, labels, out):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    import transformers

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    if device.type == "cpu" and not args.smoke:
        print("WARNING: no GPU detected; full fine-tuning on CPU will take many hours. Use a Colab GPU runtime or --smoke.")
    k = len(labels)
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    text_fn = TEXT_FNS[args.text_mode]

    if args.smoke:
        train = train.sample(512, random_state=args.seed).reset_index(drop=True)
        val = val.sample(256, random_state=args.seed).reset_index(drop=True)
        test = test.sample(256, random_state=args.seed).reset_index(drop=True)
        args.epochs = 1

    tok = AutoTokenizer.from_pretrained(args.model_name)

    def featurize(df):
        texts = text_fn(df["text"])
        enc = tok(texts, truncation=True, max_length=args.max_length)
        feats = [{"input_ids": i, "attention_mask": m, "labels": label2id[y]}
                 for i, m, y in zip(enc["input_ids"], enc["attention_mask"], df["target"])]
        return feats, texts

    train_feats, train_texts = featurize(train)
    val_feats, _ = featurize(val)
    test_feats, _ = featurize(test)
    full_lens = np.array([len(x) for x in tok(train_texts, truncation=False, verbose=False)["input_ids"]])
    token_stats = {"p50": int(np.percentile(full_lens, 50)), "p95": int(np.percentile(full_lens, 95)),
                   "p99": int(np.percentile(full_lens, 99)), "max": int(full_lens.max()),
                   "pct_truncated_at_max_length": round(100 * float((full_lens > args.max_length).mean()), 3)}
    print("token length stats:", token_stats)
    if token_stats["pct_truncated_at_max_length"] > 1.0:
        print("WARNING: more than 1% of training texts are truncated; raise --max_length")

    def collate(batch):
        padded = tok.pad([{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch], return_tensors="pt")
        padded["labels"] = torch.tensor([b["labels"] for b in batch])
        return padded

    train_loader = DataLoader(train_feats, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=k, id2label=id2label, label2id=label2id)
    model.to(device)

    weights = None
    if args.class_weight == "balanced":
        counts = np.bincount([f["labels"] for f in train_feats], minlength=k).astype(float)
        weights = torch.tensor(len(train_feats) / (k * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(len(train_feats) / args.batch_size) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def predict_proba(feats):
        model.eval()
        probs = []
        for batch in DataLoader(feats, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate):
            batch = {key: v.to(device) for key, v in batch.items() if key != "labels"}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(probs)

    val_y = np.array([f["labels"] for f in val_feats])
    best = {"f1": -1.0, "epoch": 0, "state": None}
    history, bad = [], 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = torch.zeros((), device=device)
        for batch in train_loader:
            batch = {key: v.to(device) for key, v in batch.items()}
            y = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.detach()
        val_pred = predict_proba(val_feats).argmax(axis=1)
        f1 = float(f1_score(val_y, val_pred, labels=list(range(k)), average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": round(float(running.item()) / len(train_loader), 5),
                        "val_macro_f1": round(f1, 5), "val_accuracy": round(float((val_pred == val_y).mean()), 5),
                        "epoch_seconds": round(time.time() - t0, 1)})
        print(history[-1])
        if f1 > best["f1"] + 1e-6:
            best.update(f1=f1, epoch=epoch, state={key: v.detach().cpu().clone() for key, v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping on validation macro-F1")
                break
    train_seconds = time.time() - t_start

    model.load_state_dict(best["state"])
    model.to(device)
    val_prob = predict_proba(val_feats)
    t0 = time.time()
    test_prob = predict_proba(test_feats)
    test_predict_seconds = time.time() - t0

    def write(path, df, prob):
        frame = pd.DataFrame({"text": df["text"].to_numpy(), "true": df["target"].to_numpy(),
                              "pred": [labels[i] for i in prob.argmax(axis=1)], "confidence": prob.max(axis=1).round(6)})
        for j, l in enumerate(labels):
            frame[f"prob_{l}"] = prob[:, j].round(6)
        frame.to_csv(path, index=False)

    out.mkdir(parents=True, exist_ok=True)
    write(out / f"{args.run_name}_val_predictions.csv", val, val_prob)
    write(out / f"{args.run_name}_test_predictions.csv", test, test_prob)
    log = {"run_name": args.run_name, "model_name": args.model_name, "text_mode": args.text_mode, "smoke": bool(args.smoke),
           "config": {key: getattr(args, key) for key in ("max_length", "epochs", "batch_size", "lr", "weight_decay",
                                                          "warmup_ratio", "patience", "class_weight", "seed")},
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "mixed_precision": use_amp,
           "n_train": len(train), "n_val": len(val), "n_test": len(test), "labels": labels,
           "token_stats": token_stats, "history": history, "best_epoch": best["epoch"], "best_val_macro_f1": round(best["f1"], 5),
           "train_seconds": round(train_seconds, 1), "test_predict_seconds": round(test_predict_seconds, 3),
           "test_sha256_16": fingerprint(test), "val_sha256_16": fingerprint(val),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "protocol": "trained on train only; checkpoint chosen by validation macro-F1; test scored once after selection"}
    (out / f"{args.run_name}_training_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    if args.save_model:
        model.save_pretrained(out / f"{args.run_name}_hf_model")
        tok.save_pretrained(out / f"{args.run_name}_hf_model")
    print(f"saved predictions and log for run '{args.run_name}' to {out}/")


def run_compare(args, train, val, test, labels, out, runs):
    k = len(labels)
    text_fn = TEXT_FNS[args.text_mode]
    params = resolve_params(args.models_dir)
    y_val, y_test = val["target"].to_numpy(), test["target"].to_numpy()
    print("baseline hyperparameters from the team's validation tuning:", params)

    systems = [fit_baseline("logreg (train-only)", "logreg", params["logreg"][0], params["logreg"][1], text_fn, args.text_mode, train, val, test, args.seed),
               fit_baseline("linear_svm (train-only)", "linear_svm", params["linear_svm"][0], params["linear_svm"][1], text_fn, args.text_mode, train, val, test, args.seed)]
    if not args.skip_char_baseline:
        systems.append(fit_baseline("char_ngram_svm (train-only)", "char_ngram_svm", params["linear_svm"][0], None, text_fn, args.text_mode, train, val, test, args.seed))
    if args.text_mode == "prepared":
        for kind in ("logreg", "linear_svm"):
            ref = load_reference(Path(args.models_dir) / f"{kind}_test_predictions.csv", f"{kind} (team deployed, train+val)", test)
            if ref:
                systems.append(ref)
    logs = {}
    for run in runs:
        s, log = load_run(out, run, val, test)
        if s:
            if s["input_text"] != args.text_mode:
                print(f"WARNING: run {run} used text mode '{s['input_text']}' but the baselines use '{args.text_mode}'; the comparison is not like for like")
            systems.append(s)
            logs[run] = log

    rows = [score_system(s, y_val, y_test, labels, args.n_boot, args.seed) for s in systems]
    table = pd.DataFrame(rows)
    classical = [s for s in systems if s["role"] == "baseline"]
    best_classical = max(classical, key=lambda s: f1_score(y_val, s["val_pred"], labels=labels, average="macro", zero_division=0))
    challengers = [s for s in systems if s["role"] == "challenger"]

    per_class = pd.DataFrame({"class": labels})
    for s in systems:
        _, _, f, _ = precision_recall_fscore_support(y_test, s["test_pred"], labels=labels, zero_division=0)
        per_class[s["name"]] = f
    base_col = "logreg (train-only)"
    for s in challengers:
        per_class[f"delta {s['name']} vs logreg (train-only)"] = per_class[s["name"]] - per_class[base_col]

    yt = to_codes(y_test, labels)
    refs = {"logreg (train-only)": next(s for s in systems if s["name"] == "logreg (train-only)"), best_classical["name"]: best_classical}
    team_lr = next((s for s in systems if s["name"].startswith("logreg (team")), None)
    if team_lr:
        refs[team_lr["name"]] = team_lr
    paired_rows = []
    for c in challengers:
        for bname, b in refs.items():
            r = paired_test(to_codes(c["test_pred"], labels), to_codes(b["test_pred"], labels), yt, k, args.n_boot, args.seed)
            paired_rows.append({"challenger": c["name"], "baseline": bname, **r})
    paired = pd.DataFrame(paired_rows)

    thr_rows = [r for r in (review_threshold(s, y_val, y_test, args.review_target) for s in systems) if r]
    thr = pd.DataFrame(thr_rows)

    if challengers:
        best_ch = max(challengers, key=lambda s: f1_score(y_val, s["val_pred"], labels=labels, average="macro", zero_division=0)
                      if s["val_pred"] is not None else -1)
        sel = paired[(paired["challenger"] == best_ch["name"]) & (paired["baseline"] == best_classical["name"])].iloc[0]
        verdict = make_verdict(best_ch["name"], sel, args.margin)
        verdict += f" Reference baseline = best classical model by validation macro-F1 (`{best_classical['name']}`)."
    else:
        verdict = "No transformer predictions were found; the table covers classical baselines only."

    train_md = []
    for run, log in logs.items():
        if not log:
            continue
        hist = pd.DataFrame(log.get("history", []))
        train_md.append(f"**{run}**: `{log.get('model_name')}`, text mode `{log.get('text_mode')}`, device {log.get('device')}, "
                        f"mixed precision {log.get('mixed_precision')}, best epoch {log.get('best_epoch')}, "
                        f"train time {log.get('train_seconds')}s, config {json.dumps(log.get('config'))}\n\n"
                        f"Token lengths: {json.dumps(log.get('token_stats'))}\n\n{md_table(hist)}")
    blocks = {
        "comparison": md_table(table.drop(columns=["test_weighted_f1"])),
        "comparison_per_class": md_table(per_class),
        "paired_tests": md_table(paired) if len(paired) else "_no challenger to test_",
        "review_threshold": md_table(thr) if len(thr) else "_no probability outputs_",
        "comparison_verdict": verdict,
        "training_summary": "\n\n".join(train_md) if train_md else "_no transformer training logs found_",
    }
    out.mkdir(parents=True, exist_ok=True)
    sfx = "" if args.text_mode == "prepared" else f"_{args.text_mode}"
    table.to_csv(out / f"comparison_table{sfx}.csv", index=False)
    per_class.to_csv(out / f"comparison_per_class_f1{sfx}.csv", index=False)
    paired.to_csv(out / f"paired_tests{sfx}.csv", index=False)
    thr.to_csv(out / f"review_threshold{sfx}.csv", index=False)
    (out / f"comparison_report{sfx}.md").write_text("\n\n".join(f"## {n}\n\n{b}" for n, b in blocks.items()), encoding="utf-8")
    summary = {"text_mode": args.text_mode, "baseline_params": {kk: [float(v[0]), list(v[1]) if v[1] else None] for kk, v in params.items()},
               "test_sha256_16": fingerprint(test), "runs": runs, "verdict": verdict, "margin": args.margin}
    (out / f"comparison_summary{sfx}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md_table(table[["system", "role", "val_macro_f1", "test_accuracy", "test_macro_f1", "macro_f1_ci_low", "macro_f1_ci_high"]]))
    print(verdict)
    for path in args.fill_report:
        fill_blocks(path, blocks)


def main():
    args = parse_args()
    out = Path(args.out_dir)
    train, val, test, source = load_splits(args.data_dir, args.hf_config)
    labels = sorted(set(train["target"]) | set(val["target"]) | set(test["target"]))
    print(f"Source: {source} | train={len(train)} val={len(val)} test={len(test)} | classes: {labels}")
    stage = args.stage
    if args.smoke:
        out = out / "smoke"
        stage = "train"
    if stage in ("all", "train"):
        run_train(args, train, val, test, labels, out)
    if stage in ("all", "compare"):
        run_compare(args, train, val, test, labels, out, args.runs or [args.run_name])


if __name__ == "__main__":
    main()
