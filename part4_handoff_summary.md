# Part 4 Handoff: Findings and Integration Notes

**For:** Streamlit / integration teammate
**From:** Part 4 (evaluation, error analysis, advanced experiment)
**Full detail:** `evaluation_and_error_analysis_report.md`

> 
---

## 1. Bottom line

<!-- AUTO:handoff_numbers -->

- Primary system: `logreg` on 5000 test alerts
- Accuracy 1.0000 (95% CI 1.0000-1.0000); macro-F1 1.0000 (95% CI 1.0000-1.0000)
- Weakest classes by F1: `authorised_testing` F1 1.000 (P 1.000, R 1.000, n=715); `benign` F1 1.000 (P 1.000, R 1.000, n=714); `expected_admin` F1 1.000 (P 1.000, R 1.000, n=716)
- Confidence calibration: ECE 0.0038
- Test rows whose prepared text also occurs in train: 100.0%; ceiling accuracy for any model that only sees the prepared text: 1.0

<!-- /AUTO:handoff_numbers -->

**Transformer experiment outcome:**

<!-- AUTO:comparison_verdict -->
<!-- /AUTO:comparison_verdict -->

**Default decision:** keep `models/triage_model.joblib` (the Logistic Regression pipeline) as the deployed model. Change this only if the verdict above says the transformer meets the adoption rule (significant gain of at least 0.01 macro-F1) **and** the team accepts the deployment cost in section 6.

---

## 2. Integration contract for `app.py`

- **Input is raw alert text.** The saved pipeline's first step is the shared preprocessing (`FunctionTransformer(prep_texts)`), so do not clean, lowercase or strip IDs in the app. Pass the original string.
- **`text_prep.py` must be importable when the model is loaded.** The pickle stores a reference to `text_prep.prep_texts`. Run Streamlit from the repository root or put the folder on `sys.path`, otherwise `joblib.load` fails.
- **Do not hardcode the class list.** Read it from the model; probabilities follow `model.classes_` (alphabetical).
- **Pin the scikit-learn version** in `requirements.txt` to the one used by `train.py`. A model pickled under one version and loaded under another can warn or break.

```python
import joblib

model = joblib.load("models/triage_model.joblib")
classes = list(model.classes_)

def triage(alert_text):
    proba = model.predict_proba([alert_text])[0]
    order = proba.argsort()[::-1]
    return [(classes[i], float(proba[i])) for i in order]
```

- **Empty or whitespace input:** reject it in the UI. The pipeline will still return a class with low confidence, which is misleading.
- **Very short alerts:** alerts with five sentences or fewer take the fallback path in `text_prep.py` (whole text instead of evidence only). See section 4 for how this behaved in testing.

---

## 3. Confidence and review policy

The dashboard "Confidence" is the largest class probability from Logistic Regression. It is not guaranteed to be calibrated. Calibration (ECE) and the accuracy at each confidence level are in report section 5.

The table below was built by choosing the threshold on **validation** from a train-only model (out-of-sample), then applying it to the test split. Pick the row that matches the analyst workload you want, and label low-confidence results "needs analyst review".

<!-- AUTO:review_threshold -->
<!-- /AUTO:review_threshold -->

Suggested UI behaviour: always show the top two classes with their probabilities, and show the review flag below the chosen threshold. A high-confidence wrong answer is the dangerous case, so do not present the confidence as a guarantee.

---

## 4. Known weak spots to surface or document

Complete from report sections 3 and 4:

- Weakest classes by F1: None on the test split — all seven classes achieved F1 = 1.0000 (Precision = 1.0000, Recall = 1.0000)
- Most confused pairs (true to predicted):None on the test split (0 misclassifications)
- Most serious error type (true `malicious` predicted as a benign or operational class): 0 cases in the test split
- Behaviour on short alerts (five sentences or fewer): accuracy 1.0000 (0 short alerts in the 5,000 test rows; all test alerts had 7 sentences) versus 1.0000 on longer alerts (5,000 test rows at 100% accuracy)
- Share of test alerts whose prepared text also appears in training: 100.0% (5,000/5,000 test rows match prepared text seen in training across 100 unique prepared templates; keep in mind that high overlap reflects template repetition) (high values mean headline scores partly reflect memorisation of templated text)

---

## 5. Do and do not

- **Do not** tune thresholds, features or hyperparameters on the test split. The test set has already been used for error analysis. Use validation with train-only models for any new decision.
- **Do not** retrain the deployed model without re-running `evaluate.py`. The current deployed model was refit on train plus validation, so validation is no longer held out for it.
- **Do not** present the scores as expected performance on real SOC data. The alerts look template-generated, and real telemetry is noisier.
- **Do not** `import evaluate` in app code expecting the Hugging Face `evaluate` package: the local `evaluate.py` takes precedence when run from the repository root.
- **Do** keep `models/metrics.json` and the model file in step. `evaluate.py` fails its consistency check if they drift apart.

---

## 6. If the transformer is adopted

Only relevant if section 1 says so.

- New dependencies: `torch` and `transformers` (large, and slower to install on the dashboard host).
- Train with `--save_model` to write the Hugging Face model folder under `models/advanced/`; it is hundreds of megabytes, so keep it out of git or use Git LFS.
- Latency in the comparison table was measured on the training device (GPU for the transformer, CPU for the baselines), so measure again on the dashboard host before committing.
- Keep the Logistic Regression pipeline as a fallback if the transformer fails to load.
- Probabilities come from a softmax over the logits. They are also uncalibrated, so reuse the review-threshold procedure rather than the numbers from the Logistic Regression table.

---

## 7. Gaps found while inspecting the project files

1. `metrics.json`, `tuning_results.csv` and `DOCUMENTATION.md` were listed as attached but were not available to Part 4 when this was written. `evaluate.py` cross-checks `models/metrics.json` when it is present, and `advanced_experiment.py` reads the tuned hyperparameters from it (or from `tuning_results.csv`).
2. **Why Logistic Regression is deployed.** `train.py` selects it because LinearSVC has no `predict_proba`, not because it scored higher. If `tuning_results.csv` shows LinearSVC clearly ahead, wrap it in `CalibratedClassifierCV` to get probabilities instead of giving up the accuracy.
3. **Grid edges.** Check whether the best `C` in `tuning_results.csv` sits at an edge of the grid (1 or 50 for Logistic Regression; 0.1 or 10 for LinearSVC). If so, the optimum may lie outside the searched range.
4. `train.py` runs everything at import time, so `advanced_experiment.py` keeps its own copy of `build()`. If the team changes the TF-IDF or classifier settings, update both.
5. The dataset viewer lists five subsets. All scripts load the default configuration like `train.py`; pass `--hf_config` if the team's data came from another subset.
6. `text_prep.py` drops the first five sentences. That choice rests on the Part 1 analysis and is tested here only by the optional `raw_stripped` ablation (report H4).

---

## 8. Files from Part 4

| File | Purpose |
| --- | --- |
| `evaluate.py` | Unified evaluation on the official test split: metrics, per-class breakdown, confusion matrices, confused pairs, misclassified samples, slice analysis, calibration, leakage audit, reproducibility checks |
| `advanced_experiment.py` | DistilBERT (or DeBERTa) fine-tuning, plus a fair train-only comparison against the TF-IDF baselines with significance tests |
| `evaluation_and_error_analysis_report.md` | Full results, error analysis and comparison |
| `part4_handoff_summary.md` | This file |
| `evaluation_outputs/` | Generated: confusion matrices, per-class CSVs, `misclassified_<model>.csv`, `report_tables.md` |
| `models/advanced/` | Generated: transformer predictions and log, `comparison_table.csv`, `paired_tests.csv`, `review_threshold.csv` |

Dependencies: `evaluate.py` needs `scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`, `joblib` (and `datasets` only if `data/*.jsonl` is absent). `advanced_experiment.py` additionally needs `torch` and `transformers` for the `train` stage only; its `compare` stage runs without them. DeBERTa also needs `sentencepiece`.

---

## 9. Run order

```
python evaluate.py --fill_report evaluation_and_error_analysis_report.md part4_handoff_summary.md
python advanced_experiment.py --stage train --run_name transformer
python advanced_experiment.py --stage compare --runs transformer --fill_report evaluation_and_error_analysis_report.md part4_handoff_summary.md
python evaluate.py --extra_predictions transformer=models/advanced/transformer_test_predictions.csv --fill_report evaluation_and_error_analysis_report.md part4_handoff_summary.md
```

The `train` stage needs a GPU (Colab T4 is enough; add `--smoke` first for a quick pipeline check). Run it before the compare step; the compare step also works without it and then reports the classical baselines only.
