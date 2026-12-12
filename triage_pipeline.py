"""Unified inference interface for the alert-triage model (Task 5).

One place that loads the deployed pipeline, validates input, and returns a
structured result. app.py and the tests both go through this module.

Contract (see part4_handoff_summary.md, section 2):
  * input is the RAW alert string (preprocessing lives inside the saved pipeline)
  * classes are read from the model, never hardcoded
  * text_prep.py must be importable when the model is loaded (run from repo root)
"""
import warnings
from pathlib import Path

import joblib

import guidance

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "triage_model.joblib"

MAX_CHARS = 20_000      # reject absurdly large inputs
MIN_CHARS = 10          # below this the text cannot be a real alert
REVIEW_THRESHOLD = 0.70  # below this confidence -> "needs analyst review" (tune on validation only)

# Disposition -> (priority, recommended action)
PRIORITY = {
    "malicious": ("Critical", "Escalate to incident response now"),
    "suspicious": ("High", "Investigate and gather more evidence"),
    "unknown": ("Medium", "Insufficient evidence - analyst review required"),
    "misconfiguration": ("Medium", "Notify owner to fix the configuration"),
    "expected_admin": ("Low", "Expected admin activity - close with note"),
    "authorised_testing": ("Low", "Approved security test - close with note"),
    "benign": ("Low", "No action needed - close"),
}
PRIORITY_ORDER = ["Critical", "High", "Medium", "Low"]


class InvalidAlertError(ValueError):
    """Raised for input that must not be classified (empty, wrong type, too long...)."""


_model = None
load_warnings = []  # e.g. scikit-learn version mismatch, shown in the UI


def load_model():
    global _model
    if _model is None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _model = joblib.load(MODEL_PATH)
        load_warnings.extend(str(w.message).split("\n")[0] for w in caught)
    return _model


def validate(text):
    """Return the cleaned alert text or raise InvalidAlertError."""
    if text is None:
        raise InvalidAlertError("No input provided.")
    if not isinstance(text, str):
        raise InvalidAlertError(f"Alert must be text, got {type(text).__name__}.")
    text = text.replace("\x00", " ").strip()
    if not text:
        raise InvalidAlertError("Alert is empty.")
    if len(text) < MIN_CHARS:
        raise InvalidAlertError(f"Alert is too short to classify (minimum {MIN_CHARS} characters).")
    if len(text) > MAX_CHARS:
        raise InvalidAlertError(f"Alert is too long ({len(text)} characters, maximum {MAX_CHARS}).")
    if not any(ch.isalpha() for ch in text):
        raise InvalidAlertError("Alert contains no readable words.")
    return text


def _to_result(classes, proba_row, short, text=""):
    order = proba_row.argsort()[::-1]
    label = str(classes[order[0]])
    conf = float(proba_row[order[0]])
    priority, action = PRIORITY.get(label, ("Medium", "Analyst review required"))
    needs_review = conf < REVIEW_THRESHOLD or label == "unknown"
    second = str(classes[order[1]]) if len(order) > 1 else None
    return {
        "label": label,
        "confidence": conf,
        "priority": priority,
        "recommended_action": action,
        "top2": [(str(classes[i]), float(proba_row[i])) for i in order[:2]],
        "probabilities": {str(classes[i]): float(proba_row[i]) for i in order},
        "needs_review": needs_review,
        "short_alert": short,
        # step-by-step response playbook (see guidance.py)
        "guidance": guidance.get_guidance(label, text, needs_review=needs_review, second_label=second),
    }


def count_sentences(text):
    return len([s for s in text.replace("\n", " ").split(". ") if s.strip()])


def predict(text):
    """Classify ONE alert. Raises InvalidAlertError on bad input."""
    text = validate(text)
    model = load_model()
    proba = model.predict_proba([text])[0]
    # alerts with <= 5 sentences take the fallback path in text_prep.py (weaker evidence)
    return _to_result(model.classes_, proba, short=count_sentences(text) <= 5, text=text)


def predict_many(texts):
    """Classify many alerts. Invalid rows are reported, not fatal.

    Returns a list aligned with `texts`; each item is a result dict or {"error": msg}.
    """
    model = load_model()
    out, valid_idx, valid_txt = [None] * len(texts), [], []
    for i, t in enumerate(texts):
        try:
            valid_txt.append(validate(t))
            valid_idx.append(i)
        except InvalidAlertError as e:
            out[i] = {"error": str(e)}
    if valid_txt:
        proba = model.predict_proba(valid_txt)
        for i, t, row in zip(valid_idx, valid_txt, proba):
            out[i] = _to_result(model.classes_, row, short=count_sentences(t) <= 5, text=t)
    return out
