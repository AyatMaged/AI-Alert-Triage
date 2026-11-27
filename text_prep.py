"""Shared text preparation (same steps as Part 1 / Part 2 notebook).

Kept in its own module so the saved pipeline contains the preprocessing
itself: app.py can feed RAW alert text and get the same treatment as in training.
"""
import re

TOKEN_PATTERN = r"(?u)\b\w[\w'-]*\b"
ID_PATTERNS = [r"\b[A-Z]+-ASSET-[0-9a-f]+\b", r"principal-[0-9a-f]+", r"\b[A-Z]{2,}-[0-9a-f]{6,}\b"]
SENT_SPLIT = re.compile(r"(?<=\.)\s+")
WEAK_BLOCKS = {"event", "context"}  # Part 1: only the evidence sentences carry the class


def strip_ids(text):
    for p in ID_PATTERNS:
        text = re.sub(p, " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text):
    text = str(text)
    for old, new in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text.lower()).strip()


def build_model_text(raw_text):
    """Raw alert -> model input (IDs removed, evidence sentences only, normalised)."""
    parts = SENT_SPLIT.split(str(raw_text).strip())
    blocks = {
        "event": strip_ids(parts[0]) if parts else "",
        "context": strip_ids(" ".join(parts[1:5])),
        "evidence": strip_ids(" ".join(parts[5:])),
    }
    kept = [blocks[b] for b in ("event", "context", "evidence") if b not in WEAK_BLOCKS]
    out = normalize_text(" ".join(kept))
    # short / unusual alert (fewer than 6 sentences): fall back to the whole cleaned text
    return out if out else normalize_text(strip_ids(str(raw_text)))


def prep_texts(texts):
    return [build_model_text(t) for t in texts]
