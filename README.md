# AI-Powered Cybersecurity Alert Triage System

**Team TriageAI** | DEPI Graduation Project | Track: AI & Data Science
**Mentor & Supervisor:** ENG. Mahmoud Talaat

NLP + Machine Learning system that reads the text of a security alert, classifies it into one of 7 dispositions, assigns a priority, and tells the analyst (and the person who raised the alert) what to do next. Results are shown in a Streamlit dashboard.

**Live app:** https://aialerttriage.streamlit.app

## What it does
- **Classifies** each alert: `malicious`, `suspicious`, `unknown`, `misconfiguration`, `expected_admin`, `authorised_testing`, `benign`.
- **Ranks by priority:** Critical, High, Medium, Low, with a confidence score. Low confidence (below 0.70) or class `unknown` is flagged **needs analyst review**.
- **Immediate response guidance** for every class: what to do now, what not to do, who to escalate to, and when the alert can be closed (`guidance.py`).
- **Message to the reporter:** a draft reply for the person who raised the alert. The analyst edits and approves it (approval is required when the model is unsure), and Send records it in the **Outbox**. Nothing is sent outside the app (demo mode).

## Dashboard tabs
1. **Single alert**: paste an alert, get class, priority, confidence, guidance and the reporter message.
2. **Batch triage**: upload a CSV/JSONL file with a `text` column, get a ranked table, charts and a CSV download.
3. **Model performance**: metrics and charts.
4. **Playbooks**: the response plan of every class.
5. **Outbox**: every message the analyst sent, with CSV download.

## Setup
```bash
pip install -r requirements.txt
```
Python 3.12 is recommended (the saved model was trained with scikit-learn 1.6.1; other versions show a harmless version warning).

## Run the dashboard
```bash
python -m streamlit run app.py
```

## Train and evaluate
Dataset: [tegridydev/opensec-triage](https://huggingface.co/datasets/tegridydev/opensec-triage) (50,000 synthetic alerts, 40k/5k/5k split, 7 balanced classes).
```bash
python train.py        # trains Logistic Regression and Linear SVM, saves models/
python evaluate.py     # unified evaluation, leakage audit, calibration
```
Model: TF-IDF (word n-grams) + Logistic Regression. Logistic Regression is used because it gives a probability per class, which is needed for the confidence score and the review flag.

## Tests
```bash
python -m pytest
```
42 tests (pipeline and guidance) pass.

## Results (read with care)
| Check | Result |
|---|---|
| Test macro-F1 (5,000 alerts) | 1.000 |
| 5-fold GroupKFold on unseen texts | 1.000 |
| Calibration error (ECE) | 0.0038 |
| Reproducibility checks | 11 / 11 |

**Limitation:** the dataset is synthetic and templated. After removing random IDs only about 100 distinct texts remain, so a perfect score shows template-level performance. It must be validated on real SOC alerts before any real use. The dataset card itself reports the same result for TF-IDF + Logistic Regression.

## Project structure
```
app.py                  Streamlit dashboard (5 tabs)
triage_pipeline.py      Alert -> class, confidence, priority, review flag, guidance
guidance.py             Response playbooks and reporter message templates
text_prep.py            Text cleaning and evidence extraction
train.py                Training and model selection
evaluate.py             Unified evaluation and leakage / calibration checks
advanced_experiment.py  Optional DistilBERT experiment
test_pipeline.py        Pipeline tests
test_guidance.py        Guidance tests
notebooks/              Part 1: data analysis, cleaning, feature selection
models/                 Saved models and metrics
DOCUMENTATION.md        Planning, stakeholders, design, database, UI/UX
evaluation_and_error_analysis_report.md   Evaluation report
part4_handoff_summary.md                  Hand-off summary
```

## Team
| Part | Member | Role |
|---|---|---|
| 1 | Ayat Maged Fathy Abdelazeem (Leader) | Data analysis, cleaning, dataset quality |
| 2 | Zena Ahmed Saad Ismail | NLP and feature engineering |
| 3 | Malak Wael Ahmed | Model development and training |
| 4 | Nada Ali Elsayed | Evaluation and error analysis |
| 5 | Nouran Ahmed Abdel kader Abdel Aty | AI pipeline, testing and Streamlit |
