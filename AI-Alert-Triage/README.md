# AI-Powered Cybersecurity Alert Triage System

NLP + Machine Learning system that reads security alert text, classifies it into 7 dispositions (malicious, suspicious, benign, expected_admin, authorised_testing, misconfiguration, unknown), assigns a priority, and shows results in a Streamlit dashboard.

Full documentation (planning, stakeholders, system design, database design, UI/UX, results, testing): see [DOCUMENTATION.md](DOCUMENTATION.md).

## How it works
```
raw alert text -> validation -> [ text preparation -> TF-IDF (1-2 grams) -> Logistic Regression ]
               -> class + confidence -> priority + recommended action + "needs review" flag -> dashboard
```
- The text preparation (`text_prep.py`: remove IDs, keep the evidence sentences, normalise) is **inside** the saved model, so the app passes the raw alert text.
- `triage_pipeline.py` is the single interface to the model: it validates the input, returns the label, confidence, priority, top two classes and a review flag (confidence below 0.70 or class `unknown`).
- Logistic Regression is deployed because the dashboard needs probabilities for the confidence. A Linear SVM is trained and compared.

## Setup
```bash
pip install -r requirements.txt
```
`scikit-learn` is pinned to the version used to train the saved model. Run everything from the repository root, because the saved model needs `text_prep.py` to be importable.

## Train
Uses the dataset [tegridydev/opensec-triage](https://huggingface.co/datasets/tegridydev/opensec-triage) with its official splits (40k train / 5k validation / 5k test). It is downloaded automatically with the `datasets` library, or place `train.jsonl`, `validation.jsonl` and `test.jsonl` in `data/`.
```bash
python train.py
```
Hyperparameters are tuned on the validation split only; the test split is scored once at the end. Outputs go to `models/`: `triage_model.joblib` (deployed), `logreg.joblib`, `linear_svm.joblib`, `tuning_results.csv`, `*_test_predictions.csv` and `metrics.json`.

## Evaluate
```bash
python evaluate.py          # unified evaluation, error analysis, leakage audit
python advanced_experiment.py --stage train     # transformer experiment (GPU needed)
```
Reports: `evaluation_and_error_analysis_report.md` and `part4_handoff_summary.md`.

## Run the dashboard
```bash
streamlit run app.py
```
Tabs: single alert (with review warning and top-two classes), batch triage (upload CSV/JSONL with a `text` column; invalid rows are reported), model performance.

## Test
```bash
pytest test_pipeline.py
```
28 tests cover valid alerts, empty and invalid input, unusual text, short alerts, the review flag and batch mode.

## Results
| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|
| Logistic Regression (deployed) | 1.000 | 1.000 | 1.000 |
| Linear SVM | 1.000 | 1.000 | 1.000 |

**Important:** the scores are perfect because the dataset is synthetic and template-generated (only 100 unique texts after removing IDs, all of them also present in train). They do not predict accuracy on real SOC alerts. See section 7 of the documentation and the leakage audit in the evaluation report.

## Structure
```
app.py                                  Streamlit dashboard
triage_pipeline.py                      Inference interface (validation, priority, review flag)
text_prep.py                            Shared text preparation
train.py                                Training, tuning and saving
evaluate.py                             Evaluation and error analysis
advanced_experiment.py                  Transformer experiment
test_pipeline.py                        Automated tests
data/                                   Dataset files (optional)
models/                                 Saved models, predictions, tuning results, metrics.json
notebooks/                              Data analysis and cleaning notebook
evaluation_and_error_analysis_report.md Part 4 report
part4_handoff_summary.md                Part 4 hand-off notes
DOCUMENTATION.md                        Project documentation
```
