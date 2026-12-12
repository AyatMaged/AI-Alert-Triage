# AI-Powered Cybersecurity Alert Triage System — Documentation

## 1. Project Overview
Security teams receive thousands of alerts every day. Analysts read each one manually to decide whether it is a real threat, which is slow and causes alert fatigue, so urgent cases can be missed.
This system uses **NLP and Machine Learning** to read the textual description of a security event and its evidence, classify it automatically, assign a priority, and show the results in an **interactive dashboard**.

**Dataset:** `tegridydev/opensec-triage` (Hugging Face, CC BY 4.0). Synthetic English alerts: 50,000 rows (40k train / 5k validation / 5k test), 7 classes.
**Classes:** malicious, suspicious, benign, expected_admin, authorised_testing, misconfiguration, unknown.

## 2. Project Planning
**Goal:** reduce manual triage time by auto-classifying alerts and surfacing the urgent ones first.

| Phase | Tasks | Output |
|---|---|---|
| 1. Requirements | Define problem, users, classes | Scope document |
| 2. Data | Load and explore the dataset, check class balance, duplicates and leakage, clean the text | Clean data, EDA notebook (`notebooks/01_data_analysis_and_cleaning.ipynb`) |
| 3. Modeling | Shared preprocessing (`text_prep.py`), TF-IDF + Logistic Regression baseline vs Linear SVM, tuning on the validation split only, test split scored once (`train.py`) | Trained models, `tuning_results.csv`, `metrics.json` |
| 4. Evaluation | Unified evaluation, error analysis, leakage audit, calibration, transformer experiment script (`evaluate.py`, `advanced_experiment.py`) | `evaluation_and_error_analysis_report.md`, `part4_handoff_summary.md` |
| 5. Dashboard and pipeline | Unified inference interface with input validation (`triage_pipeline.py`) and the Streamlit app (`app.py`) | Working UI |
| 6. Testing | Automated tests for valid, invalid and unusual inputs and for batch mode (`test_pipeline.py`) | 28 tests |
| 7. Delivery | GitHub repo, documentation, presentation, demo video | Final submission |

**Tools:** Python, pandas, scikit-learn, Streamlit, Plotly, pytest, Hugging Face datasets, GitHub.
**Risks:** (1) the dataset is synthetic and template-generated, so real alerts may look different. Mitigation: state this limitation clearly, report the leakage audit, and keep the analyst in the loop. (2) Overfitting and test-set contamination. Mitigation: official train / validation / test splits, tuning on validation only, test scored once, macro F1 reported. (3) Class confusion between suspicious and unknown. Mitigation: show confidence and the top two classes, and send low-confidence cases to review. (4) A saved model can break when the scikit-learn version differs. Mitigation: the version is pinned in `requirements.txt` and the app shows a warning when the model loads with one.

## 3. Stakeholder Analysis
| Stakeholder | Role | Needs | Influence |
|---|---|---|---|
| SOC Analyst (primary user) | Reviews alerts daily | Fast sorting, clear label, confidence, recommended action | High |
| SOC Manager | Runs the team | Metrics, reduced workload, fewer missed incidents | High |
| Incident Response team | Handles real incidents | Only high-quality escalations, no noise | Medium |
| IT / System owners | Own the assets | Notification of misconfigurations | Medium |
| CISO / Management | Decision makers | Risk reduction and cost saving | High |
| Compliance / Audit | Review process | Traceable decisions and logs | Low–Medium |
| Project team / Supervisors | Build and evaluate | Working, documented system | High |

## 4. System Design
```
Raw alert text (+ evidence)
        |
  Input validation (triage_pipeline.py): rejects empty, too short (< 10 chars),
  too long (> 20,000 chars) and text with no letters
        |
  Saved scikit-learn Pipeline (models/triage_model.joblib)
     1. prep    text_prep.prep_texts   remove IDs, keep evidence sentences, normalise
     2. tfidf   TF-IDF (1-2 grams)
     3. clf     Logistic Regression    ->  class + probability (confidence)
        |
  Priority mapping  ->  Critical / High / Medium / Low + recommended action
  Review flag       ->  confidence < 0.70 or class "unknown"
  Short-alert flag  ->  5 sentences or fewer
        |
  Streamlit dashboard (single alert, batch, model performance)
```

### 4.1 Text preparation (`text_prep.py`)
The preprocessing is part of the saved pipeline, so the app passes the **raw** alert string and the same steps run in training and prediction.
1. Remove random IDs (asset IDs such as `XXX-ASSET-<hex>` and `principal-<hex>`), because they carry no class information.
2. Split the alert into sentences. The first sentence is the event, sentences 2 to 5 are the context, and the rest is the evidence. The data analysis showed that only the evidence carries the class, so the event and context blocks are dropped.
3. Normalise: lowercase, straight quotes and apostrophes, collapse whitespace.
4. Fallback: an alert with five sentences or fewer has no evidence block, so the whole cleaned text is used instead.

### 4.2 Model development (`train.py`)
| Item | Setting |
|---|---|
| Data | Official splits of `tegridydev/opensec-triage`: 40,000 train / 5,000 validation / 5,000 test |
| Features | TF-IDF with `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, word n-grams (1,2) or (1,3) |
| Models | Logistic Regression (C in 1, 10, 50) as the baseline, and Linear SVM (C in 0.1, 1, 10) |
| Tuning | 12 runs, selected by macro F1 on the **validation** split only; ties keep the first (simplest) setting |
| Final fit | Best setting of each model refit on train + validation (45,000 rows), then scored **once** on the test split |
| Selected | Logistic Regression `C=1`, n-grams (1,2); Linear SVM `C=0.1`, n-grams (1,2) |
| Deployed | Logistic Regression, saved as `models/triage_model.joblib`, because the dashboard needs `predict_proba` for the confidence and LinearSVC does not provide it |
| Outputs | `models/` holds both models, `tuning_results.csv`, `*_test_predictions.csv` (for evaluation) and `metrics.json` (read by the dashboard) |

### 4.3 Inference interface (`triage_pipeline.py`)
One module loads the model, validates the input and returns a structured result. `app.py` and the tests both go through it.
- `predict(text)` classifies one alert and raises `InvalidAlertError` on bad input.
- `predict_many(texts)` classifies many alerts; invalid rows are reported with an error message instead of stopping the batch.
- Each result holds the label, confidence, priority, recommended action, top two classes, all class probabilities, `needs_review` and `short_alert`.
- Class names are read from `model.classes_`, never hardcoded.
- The review threshold is 0.70 (`REVIEW_THRESHOLD`).

### 4.4 Priority mapping
| Predicted class | Priority | Recommended action |
|---|---|---|
| malicious | Critical | Escalate to incident response |
| suspicious | High | Investigate, collect evidence |
| unknown | Medium | Analyst review (evidence is insufficient) |
| misconfiguration | Medium | Notify owner to fix |
| expected_admin | Low | Close with note |
| authorised_testing | Low | Close with note |
| benign | Low | Close |

## 5. Database Design
The prototype reads JSONL/CSV files. For a production deployment the following relational schema (PostgreSQL/SQLite) is proposed.

**alerts**
| Column | Type | Notes |
|---|---|---|
| alert_id | INTEGER PK | |
| received_at | TIMESTAMP | |
| source | VARCHAR | SIEM, EDR, firewall... |
| text | TEXT | description + evidence |

**predictions**
| Column | Type | Notes |
|---|---|---|
| prediction_id | INTEGER PK | |
| alert_id | INTEGER FK -> alerts | |
| model_version | VARCHAR | |
| predicted_class | VARCHAR | one of the 7 classes |
| confidence | FLOAT | 0–1 |
| priority | VARCHAR | Critical/High/Medium/Low |
| created_at | TIMESTAMP | |

**analyst_reviews**
| Column | Type | Notes |
|---|---|---|
| review_id | INTEGER PK | |
| alert_id | INTEGER FK -> alerts | |
| analyst_id | INTEGER FK -> users | |
| final_class | VARCHAR | analyst decision |
| comment | TEXT | |
| reviewed_at | TIMESTAMP | |

**users**: user_id PK, name, role (analyst / manager), email.
**model_runs**: run_id PK, model_version, trained_at, accuracy, f1_macro, data_source.

Relations: one alert has many predictions and many reviews; analyst reviews give feedback labels for retraining.

## 6. UI/UX Design
**Users:** SOC analysts under time pressure. **Principles:** most urgent first, minimal clicks, color-coded priority, always show confidence, and never present a doubtful result as final.

**Screens (3 tabs):**
1. **Single alert** — text box, "Classify" button, result cards (class, priority, confidence), a "needs analyst review" banner for low-confidence or `unknown` results, the recommended action, the top two classes with their probabilities, a note for short alerts, and a probability bar chart. Empty or invalid input shows a clear warning instead of a prediction.
2. **Batch triage** — file upload (`.csv` or `.jsonl` with a `text` column), KPI cards (total, critical, high, needs review, invalid rows), bar chart by priority, pie chart by class, a table sorted by priority with a priority filter and an "only alerts that need review" filter, and CSV download. Invalid rows are listed with the reason and do not stop the batch.
3. **Model performance** — accuracy, macro F1, train / test sizes, a warning that near-perfect scores reflect the template-generated dataset, the confusion matrix, and per-class precision, recall and F1.

**Color code:** Critical red, High orange, Medium yellow, Low green.
**Wireframe (batch tab):**
```
+----------------------------------------------------------+
| AI-Powered Cybersecurity Alert Triage                    |
| [Single] [Batch] [Performance]                           |
| [ Upload file ]                                          |
| Total | Critical | High | Needs review | Invalid         |
| [Bar: priority]               [Pie: class]               |
| Filter: [Critical][High]   [x] Only needs review         |
| Table: text | class | confidence | priority | action ...  |
| [Download CSV]                                           |
+----------------------------------------------------------+
```

## 7. Results and Limitations

### 7.1 Results
Tuning results are in `models/tuning_results.csv` and test metrics in `models/metrics.json` (shown in the dashboard).

| Model | Selected setting | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| Logistic Regression (deployed) | C=1, n-grams (1,2) | 1.000 | 1.000 | 1.000 |
| Linear SVM | C=0.1, n-grams (1,2) | 1.000 | 1.000 | 1.000 |

All 12 tuning runs reached a validation macro F1 of 1.0, so tuning could not separate the settings or the two models. The final choice of Logistic Regression is therefore based on practical reasons: it provides probabilities for the confidence, it is fast on CPU (about 8 to 11 seconds per fit against 9 to 36 for the SVM), and its coefficients can be inspected.

### 7.2 Why the scores are perfect (leakage and ceiling audit)
The Part 4 evaluation (`evaluation_and_error_analysis_report.md`) found:
- No identical **raw** alert text appears in more than one split, so there is no direct leakage.
- After the IDs are removed, each split contains only **100 unique prepared texts**, and **100%** of the validation and test rows have a prepared text that also occurs in train.
- No identical prepared text has conflicting labels, so the ceiling accuracy for any model that sees the prepared text is 1.0.
- Confidence is well calibrated on the test split (expected calibration error 0.0038), but there are no errors to flag, so the review threshold could not be tested against real mistakes.

**Conclusion:** the perfect scores describe performance on template-generated alerts. They do **not** prove the same accuracy on real SOC alerts, whose wording is noisier and whose labels are less clean.

### 7.3 Advanced experiment
`advanced_experiment.py` fine-tunes a pretrained transformer (`distilbert-base-uncased`) on the same splits and preprocessing and compares it with the TF-IDF baselines refit on train only, using a paired bootstrap and McNemar's test. The script is ready (it needs a GPU, for example on Colab), but its results are **not yet recorded** in the report. The default decision is to keep Logistic Regression unless the transformer improves macro F1 by at least 0.01 with a confidence interval above zero.

### 7.4 Limitations
1. The dataset is synthetic and template-generated (see 7.2).
2. One test split and one random seed; the intervals capture test sampling variance only.
3. The deployed model was refit on train + validation, so its validation score is no longer held out; fair comparisons use train-only fits.
4. The saved model depends on the scikit-learn version (pinned to 1.6.1) and needs `text_prep.py` to be importable, so the app must be run from the repository root.
5. Alerts with five sentences or fewer use a fallback path with weaker evidence and are flagged in the dashboard.

**Future work:** real or noisier SOC logs, the transformer comparison, an analyst feedback loop (`analyst_reviews`), and showing which words drove each decision (explainability).

## 8. Testing
`test_pipeline.py` contains 28 automated tests for `triage_pipeline.py` (run with `pytest test_pipeline.py` from the repository root; all 28 passed with scikit-learn 1.6.1). They check:
- a valid alert returns a known label, a confidence between 0 and 1, a priority, probabilities that sum to 1, and two top classes;
- predictions are deterministic and every model class has a priority mapping;
- empty, whitespace-only and non-text inputs (`None`, numbers, lists, dicts, bytes) are rejected;
- inputs that are too short, too long or contain no letters are rejected;
- unusual but readable inputs (HTML, Arabic text, repeated words, null bytes, emoji) do not crash the pipeline;
- short alerts are flagged, and low-confidence or `unknown` results are marked as needing review;
- batch mode keeps the row order, reports invalid rows instead of failing, and matches single-alert results.

The Streamlit screens themselves are exercised by running `streamlit run app.py`.

## 9. Repository Structure
```
app.py                                  Streamlit dashboard
triage_pipeline.py                      Unified inference interface (validation, priority, review flag)
text_prep.py                            Shared text preparation (inside the saved pipeline)
train.py                                Model training, tuning and saving
evaluate.py                             Unified evaluation and error analysis
advanced_experiment.py                  Transformer experiment and fair comparison
test_pipeline.py                        Automated tests
models/                                 Saved models, predictions, tuning results, metrics.json
notebooks/                              Data analysis and cleaning notebook
evaluation_and_error_analysis_report.md Part 4 report
part4_handoff_summary.md                Part 4 hand-off notes and integration contract
DOCUMENTATION.md                        This document
requirements.txt                        Dependencies (scikit-learn pinned to 1.6.1)
```
