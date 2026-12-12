import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import triage_pipeline as tp  # noqa: E402

FULL_ALERT = (
    "Ssh audit on LEGAL-ASSET-b15f847f44eda9b5 recorded that an SSH session opened and requested "
    "elevated command execution. The event references principal-17ee862a652063ef. "
    "A collection gap removed the surrounding events needed to determine the action's purpose."
)


def test_valid_alert_returns_label_and_confidence():
    r = tp.predict(FULL_ALERT)
    assert r["label"] in tp.PRIORITY
    assert 0.0 <= r["confidence"] <= 1.0
    assert r["priority"] in tp.PRIORITY_ORDER
    assert abs(sum(r["probabilities"].values()) - 1.0) < 1e-6
    assert len(r["top2"]) == 2 and r["top2"][0][0] == r["label"]


def test_classes_come_from_model_and_are_all_mapped():
    assert set(tp.load_model().classes_) <= set(tp.PRIORITY)


def test_deterministic():
    assert tp.predict(FULL_ALERT)["probabilities"] == tp.predict(FULL_ALERT)["probabilities"]


@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 123, 4.5, ["a"], {"t": 1}, b"bytes"])
def test_invalid_types_and_empty(bad):
    with pytest.raises(tp.InvalidAlertError):
        tp.predict(bad)


@pytest.mark.parametrize("bad", ["x", "ok", "!!!!!!!!!!!!!!", "1234567890123", "x" * (tp.MAX_CHARS + 1)])
def test_too_short_too_long_or_no_words(bad):
    with pytest.raises(tp.InvalidAlertError):
        tp.predict(bad)


@pytest.mark.parametrize("odd", [
    "failed login attempts from an external address on the vpn gateway",
    "<script>alert(1)</script> unusual login attempt on server",
    "تنبيه: محاولة دخول فاشلة متكررة من عنوان غير معروف على الخادم",
    "ALERT " * 500,
    "login failure\x00 from host with null byte inside the text",
    "Failed login 🚨🚨 from unknown host — multiple attempts",
])
def test_odd_but_readable_inputs_do_not_crash(odd):
    r = tp.predict(odd)
    assert r["label"] in tp.PRIORITY


def test_short_alert_is_flagged():
    assert tp.predict("failed login from unknown ip address")["short_alert"] is True


def test_low_confidence_or_unknown_needs_review():
    r = tp.predict("failed login from unknown ip address")
    assert r["needs_review"] == (r["confidence"] < tp.REVIEW_THRESHOLD or r["label"] == "unknown")


def test_batch_mixes_valid_and_invalid_and_keeps_order():
    res = tp.predict_many([FULL_ALERT, "", None, "failed login from unknown ip address"])
    assert "label" in res[0] and "error" in res[1] and "error" in res[2] and "label" in res[3]
    assert len(res) == 4


def test_batch_all_invalid():
    assert all("error" in r for r in tp.predict_many(["", " "]))


def test_batch_matches_single():
    assert tp.predict_many([FULL_ALERT])[0]["label"] == tp.predict(FULL_ALERT)["label"]
