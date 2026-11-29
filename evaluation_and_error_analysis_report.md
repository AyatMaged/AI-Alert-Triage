# Part 4: Evaluation, Error Analysis and Advanced Experiment

**Project:** AI-Powered Cybersecurity Alert Triage System
**Dataset:** `tegridydev/opensec-triage` (official split: 40,000 train / 5,000 validation / 5,000 test; 7 classes)
**Author scope:** unified evaluation, error analysis, transformer experiment and fair comparison

> **How to finish this document (delete this box before submission).**
> Every table between `<!-- AUTO:name -->` and `<!-- /AUTO:name -->` is generated, not typed. Run the commands in section 9 from the repository root and the tables fill themselves in place. Subsections ending in **Findings** contain prompts, not conclusions: replace each prompt with what the generated tables actually show. No number in this file was computed on the real dataset when it was written.

---

## 1. Scope and protocol

### 1.1 Task and data

The system classifies English security alert and audit texts into seven classes: malicious, suspicious, benign, expected admin, authorised testing, misconfiguration and unknown. Label strings are read from the data and sorted alphabetically, which is also the order of `model.classes_` in the scikit-learn pipelines, so confusion-matrix rows and `predict_proba` columns line up everywhere.

The dataset viewer shows alerts of 494 to 633 characters that follow a repeated skeleton: an event sentence of the form "`<source> audit on <DEPT>-ASSET-<hex> recorded that <action>.`", then an "event references principal-`<hex>`" sentence, then further sentences. The same event sentence appears under different labels (an OAuth consent event is labelled both `misconfiguration` and `expected_admin` in the first rows). The event sentence therefore cannot decide the class by itself; the decision rests on later sentences.

### 1.2 Team pipeline being evaluated

| Item | Setting (from `train.py` and `text_prep.py`) |
| --- | --- |
| ID removal | three regexes remove asset IDs and principal IDs |
| Sentence handling | split after periods; the event block and the context block (sentences 1 to 5) are dropped; evidence is sentence 6 onward |
| Fallback | alerts with five sentences or fewer use the whole cleaned text |
| Normalisation | lowercase, curly quotes to straight quotes, whitespace collapse |
| Features | TF-IDF, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, word n-grams (1,2) or (1,3) |
| Classifiers | Logistic Regression (`C` in 1, 10, 50) and LinearSVC (`C` in 0.1, 1, 10) |
| Selection | validation macro-F1 only; ties keep the first (simplest) setting |
| Final fit | best configuration refit on train plus validation; test scored once |
| Deployed | `triage_model.joblib`, a copy of the Logistic Regression model, chosen because LinearSVC has no `predict_proba` |

Preprocessing lives inside the saved pipeline, so raw alert text goes in and the same steps run in training and prediction.

### 1.3 Part 4 rules

1. **The test split is read-only.** No threshold, feature or hyperparameter is chosen from test results. Error analysis is diagnostic. Any fix suggested by it must be re-validated on the validation split with train-only models before it is adopted.
2. **Identical inputs.** All systems use the official splits, the same preprocessing (`text_prep.prep_texts`) and the same sorted label list. `evaluate.py` and `advanced_experiment.py` record a fingerprint of the test split and refuse to compare predictions that are not row-aligned with it.
3. **Equal training data for the comparison.** The transformer is trained on train only and its checkpoint is chosen on validation. The TF-IDF baselines are therefore re-fit on train only with the team's tuned hyperparameters. The team's deployed train-plus-validation models appear as reference rows, never as the fair opponent.
4. **Uncertainty is reported.** Macro-F1 carries a 95% bootstrap interval, and model differences use a paired bootstrap and McNemar's exact test on the same test rows.

---

## 2. Data audit and leakage checks

### 2.1 Class distribution

<!-- AUTO:class_distribution -->
<!-- /AUTO:class_distribution -->

### 2.2 Leakage and ceiling diagnostics

<!-- AUTO:leakage -->
<!-- /AUTO:leakage -->

How to read this block:

- **Identical raw text across splits** should be zero. Any non-zero value is direct leakage and must be reported to the team before any other number is trusted.
- **Identical prepared text across splits** is expected when alerts are generated from templates, because removing IDs collapses many alerts into the same string. It is not leakage in the strict sense, but it means test accuracy partly measures memorisation. `train_lookup_accuracy_on_seen_test_rows` shows how well a pure lookup of the training label does on those rows.
- **Ceiling accuracy** is the best any model can do if it only sees the prepared text, because identical strings with different labels cannot be separated. If the best classifier is within about one point of this ceiling, the remaining errors are label ambiguity and no stronger model can remove them.
- **Conflict pairs** list which labels are being confused inside identical strings. These pairs are indistinguishable to the model by construction.

### 2.3 Reproducibility checks

<!-- AUTO:checks -->
<!-- /AUTO:checks -->

**Findings**

> - [ ] Raw-text overlap between splits: ______ (expected 0)
> - [ ] Share of test rows whose prepared text occurs in train: ______ ; ceiling accuracy: ______
> - [ ] Reported `metrics.json` numbers reproduced exactly: yes / no (if no, state the difference)
> - [ ] Any WARN or FAIL rows explained:

---

## 3. Headline results

### 3.1 Overall metrics on the test split

Macro-F1 is the primary metric because the classes are imbalanced and a missed `malicious` alert costs far more than a missed `benign` one; accuracy is dominated by the large classes. Intervals are 95% bootstrap intervals over test rows.

<!-- AUTO:headline -->
<!-- /AUTO:headline -->

### 3.2 Per-class precision, recall and F1

<!-- AUTO:per_class -->
<!-- /AUTO:per_class -->

![Per-class F1](evaluation_outputs/per_class_f1.png)

**Findings**

> - [ ] Overall level and gap between accuracy, weighted-F1 and macro-F1: ______ (a large gap means minority classes are weaker)
> - [ ] Weakest classes by F1 and whether the weakness is precision or recall: ______
> - [ ] Logistic Regression versus LinearSVC: difference and whether it exceeds the intervals: ______

---

## 4. Error analysis

### 4.1 Confusion matrices

Counts on the left, row-normalised recall on the right. Files: `evaluation_outputs/confusion_matrix_<model>.png` and `.csv`.

![Logistic Regression confusion matrix](evaluation_outputs/confusion_matrix_logreg.png)

![Linear SVM confusion matrix](evaluation_outputs/confusion_matrix_linear_svm.png)

### 4.2 Most confused class pairs

<!-- AUTO:pairs -->
<!-- /AUTO:pairs -->

### 4.3 Sample misclassified alerts (deployed model)

"Model input" is the exact string the classifier saw after preprocessing, which is what explains the error. The complete error list is in `evaluation_outputs/misclassified_<model>.csv`.

<!-- AUTO:samples -->
<!-- /AUTO:samples -->

### 4.4 Where the errors concentrate

<!-- AUTO:slices -->
<!-- /AUTO:slices -->

### 4.5 Shared and model-specific errors

<!-- AUTO:shared_errors -->
<!-- /AUTO:shared_errors -->

When both models are wrong on the same alert with the same wrong label, the cause is the data or the shared preprocessing, not the choice of classifier.

### 4.6 Root-cause hypotheses

Each hypothesis is grounded in how the pipeline and data are built. None is a result until the evidence column has been checked and the last column filled in.

| ID | Hypothesis | Why it is plausible | Evidence to check | Verdict |
| --- | --- | --- | --- | --- |
| H1 | The event sentence carries no class signal, so confusions concentrate on event types whose evidence wording differs by only a few tokens. | The viewer shows one OAuth event under two labels; the pipeline discards sentences 1 to 5 for that reason. | 4.2 pairs, 4.4 by event action, 4.3 model inputs | confirmed / rejected |
| H2 | Identical prepared strings carry different labels, setting an irreducible error floor. | Template-like text plus ID stripping collapses many alerts into one string. | 2.2 conflicts and ceiling versus 4.2 pairs | confirmed / rejected |
| H3 | Short alerts (five sentences or fewer) fall back to the whole text, including the uninformative event sentence, and are mispredicted more often. | The fallback path produces a different input distribution from the evidence-only path. | 4.4 by short alert and by sentence count | confirmed / rejected |
| H4 | Some discriminating cues sit in the dropped context sentences (approval, ownership, session details). | The Part 1 claim that only evidence sentences matter was not tested against a model trained on the longer text. | Section 6.7 ablation `--text_mode raw_stripped`, compared on validation first | confirmed / rejected |
| H5 | The `unknown` class behaves as a residual class, so its precision or recall is low by definition rather than through a model flaw. | "Insufficient evidence" is by nature the class that overlaps with every other class. | 3.2 per-class table and 4.2 pairs involving `unknown` | confirmed / rejected |
| H6 | Class imbalance depresses minority-class recall. | The classifiers use no class weights. | 3.1 macro versus weighted F1; 3.2 recall of smallest classes | confirmed / rejected |
| H7 | A bag of n-grams cannot represent negation or qualifiers ("no change ticket" versus "change ticket"). | TF-IDF ignores word order beyond n-gram windows. | 4.3 inputs where the cue is a negation; 6 transformer gains concentrated in those pairs | confirmed / rejected |
| H8 | Logistic Regression confidence is overconfident when wrong, so the dashboard confidence can mislead. | Large `C` values give sharper probabilities. | Section 5 ECE and mean confidence when wrong | confirmed / rejected |

**Findings**

> - [ ] Top three confused pairs and the share of all errors they account for: ______
> - [ ] Are the confused pairs operational-versus-operational (benign, expected admin, authorised testing, misconfiguration), security-versus-security (suspicious, malicious, unknown), or across the two groups: ______
> - [ ] Are the most severe errors (true `malicious` predicted as a benign or operational class) present, and how many: ______
> - [ ] Verdict for H1 to H8 filled in above, with one sentence of evidence each.

---

## 5. Confidence and calibration

The dashboard shows a confidence value. For Logistic Regression it is the largest predicted class probability. LinearSVC has no probability output.

<!-- AUTO:confidence -->
<!-- /AUTO:confidence -->

![Reliability diagram](evaluation_outputs/reliability_logreg.png)

**Findings**

> - [ ] ECE and whether the model is over- or under-confident: ______
> - [ ] Confidence when correct versus when wrong: ______
> - [ ] Whether low confidence reliably flags the errors (errors routed to review at 0.7 and 0.9): ______

---

## 6. Advanced experiment: fine-tuned transformer

### 6.1 Rationale

The TF-IDF models match words and short phrases. The classes that overlap most (operational versus security) differ by small qualifying phrases, so a pretrained language model that reads word order and context is the natural stronger candidate. `distilbert-base-uncased` (about 66 million parameters) is chosen because it fits a free Colab GPU, is uncased like the existing preprocessing, and keeps the experiment reproducible. `microsoft/deberta-v3-small` is supported through `--model_name` as a second candidate. If no GPU is available, the same script still produces a classical comparison that includes a character n-gram SVM.

### 6.2 Design

| Item | Setting |
| --- | --- |
| Input text | `text_prep.prep_texts` output, identical to the baselines (`--text_mode raw_stripped` is the ablation) |
| Maximum length | 128 tokens; the script prints the token length distribution and warns if more than 1% of texts are truncated |
| Optimiser | AdamW, learning rate 5e-5, weight decay 0.01, linear decay with 6% warmup, gradient clipping at 1.0 |
| Batch and epochs | batch 32, at most 4 epochs, early stopping with patience 2 on validation macro-F1 |
| Precision | mixed precision (fp16) on GPU |
| Class weights | none, matching the baselines (`--class_weight balanced` is an ablation) |
| Seed | 42 |
| Selection and test | best epoch by validation macro-F1; test predictions produced once, after selection |

### 6.3 Fairness controls

- Same official splits, same label order, same prepared text, enforced by split fingerprint and row alignment checks.
- Same training data: the transformer and the re-fit baselines see only the training split; validation is used for selection only.
- Baseline hyperparameters come from the team's own validation tuning (`metrics.json` or `tuning_results.csv`), so no baseline setting was chosen using test data.
- Significance is judged with a paired bootstrap on macro-F1 difference and McNemar's exact test, on the same test rows.
- **Known asymmetry:** the baselines received a six-point grid search; the transformer received a fixed configuration with no search. This favours the baselines slightly. **A single seed** is used, so run-to-run variation of the transformer is not captured.

### 6.4 Training summary

<!-- AUTO:training_summary -->
<!-- /AUTO:training_summary -->

### 6.5 Comparison on the test split

<!-- AUTO:comparison -->
<!-- /AUTO:comparison -->

Per-class F1 and change relative to the train-only Logistic Regression:

<!-- AUTO:comparison_per_class -->
<!-- /AUTO:comparison_per_class -->

Paired significance tests:

<!-- AUTO:paired_tests -->
<!-- /AUTO:paired_tests -->

### 6.6 Verdict

<!-- AUTO:comparison_verdict -->
<!-- /AUTO:comparison_verdict -->

Adoption rule, fixed before looking at results: replace the TF-IDF model only if the lower end of the paired macro-F1 interval is above zero and the gain is at least 0.01 macro-F1. Even then the cost counts: the transformer needs `torch` and `transformers`, a model file of hundreds of megabytes, and slower CPU inference, while Logistic Regression is light and has native probabilities.

Review-threshold analysis (threshold chosen on validation from out-of-sample predictions, then applied to test):

<!-- AUTO:review_threshold -->
<!-- /AUTO:review_threshold -->

**Findings**

> - [ ] Did the transformer beat the best TF-IDF baseline, by how much, and is the interval clear of zero: ______
> - [ ] Per-class gains and losses, and whether they sit in the pairs identified in 4.2: ______
> - [ ] If the gain is small or absent, link it to H2 (the ceiling): is the remaining error label ambiguity: ______
> - [ ] Cost side: training time, test inference time per alert, device: ______

### 6.7 Optional follow-up runs

```
python advanced_experiment.py --stage train --run_name distilbert_rawstripped --text_mode raw_stripped --max_length 192
python advanced_experiment.py --stage train --run_name deberta_small --model_name microsoft/deberta-v3-small --lr 3e-5
python advanced_experiment.py --stage train --run_name distilbert_weighted --class_weight balanced
python advanced_experiment.py --stage train --run_name distilbert_seed7 --seed 7
python advanced_experiment.py --stage compare --runs transformer deberta_small distilbert_weighted distilbert_seed7
python advanced_experiment.py --stage compare --text_mode raw_stripped --runs distilbert_rawstripped
```

The raw-stripped run tests H4. Its compare command re-fits the baselines on the same longer text, so the comparison stays like for like, and it writes suffixed files (`comparison_table_raw_stripped.csv`, `comparison_report_raw_stripped.md`) without touching the main results. Do not pass `--fill_report` for it; cite those files separately. A changed preprocessing must be judged on validation before any change to the deployed pipeline, because the test split is not used for that decision.

---

## 7. Threats to validity and limitations

1. **Synthetic or templated data.** The repeated sentence skeletons suggest generated alerts. High scores here do not predict performance on real SOC telemetry, where wording is noisier and labels are less clean.
2. **Label noise and ambiguity** are unmeasured beyond the identical-string conflicts in section 2.2.
3. **One test split and one seed.** The intervals capture test sampling variance only, not training variance.
4. **Tuning asymmetry** between the baselines and the transformer, stated in 6.3.
5. **Error analysis uses the test set.** It is diagnostic only. Following up on it without re-validation would contaminate the test split.
6. **The deployed model saw validation data.** Its validation scores are no longer held-out, which is why fair comparisons use train-only fits.
7. **Latency numbers depend on hardware.** Transformer timing is recorded on the training device, not on the dashboard host.
8. **Pickle portability.** `joblib` artefacts depend on the scikit-learn version and require `text_prep.py` to be importable.

---

## 8. Recommendations

Fill in after the tables are generated; each line states the condition that selects it.

- **Keep Logistic Regression as the deployed model** if the transformer does not meet the adoption rule in 6.6. State the final macro-F1 with its interval.
- **Adopt the transformer** only if it meets the adoption rule and the team accepts the deployment cost; keep Logistic Regression as a fallback.
- **If H3 is confirmed,** handle short alerts explicitly (for example, flag them for review) and validate any new fallback on the validation split.
- **If H4 is confirmed,** propose keeping context sentences, validated on validation with train-only models, then re-run this evaluation.
- **If H2 is confirmed,** report the ceiling as the expected limit and stop tuning for those pairs.
- **Dashboard:** use the review threshold from section 6.6 and show the second most likely class when the top class belongs to a frequently confused pair.

---

## 9. Reproduction

From the repository root (`data/`, `models/`, `text_prep.py` and `train.py` present; the scripts fall back to Hugging Face if `data/*.jsonl` is missing).

```
python evaluate.py --fill_report evaluation_and_error_analysis_report.md part4_handoff_summary.md
python advanced_experiment.py --stage train --run_name transformer
python advanced_experiment.py --stage compare --runs transformer --fill_report evaluation_and_error_analysis_report.md part4_handoff_summary.md
python evaluate.py --extra_predictions transformer=models/advanced/transformer_test_predictions.csv --fill_report evaluation_and_error_analysis_report.md part4_handoff_summary.md
```

The first command evaluates the two team models alone. The last command repeats the evaluation with the transformer included in the same unified tables, so run it once the transformer predictions exist. The train step needs a GPU; on Colab (GPU runtime), after uploading the repository:

```
!pip -q install transformers datasets scikit-learn pandas scipy joblib matplotlib
!python advanced_experiment.py --stage train --run_name transformer
```

Then download `models/advanced/transformer_*` and run the remaining commands locally. For a quick pipeline check before the full run, add `--smoke` (512 training rows, one epoch, written to `models/advanced/smoke/`, never comparable).

Outputs: `evaluation_outputs/` (confusion matrices, per-class metrics, pairs, misclassified rows, slices, confidence, `report_tables.md`) and `models/advanced/` (predictions, training log, `comparison_table.csv`, `paired_tests.csv`, `review_threshold.csv`, `comparison_report.md`).
