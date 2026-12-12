import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guidance as gd  # noqa: E402
import triage_pipeline as tp  # noqa: E402

LABELS = ["malicious", "suspicious", "unknown", "misconfiguration", "expected_admin", "authorised_testing", "benign"]
ALERT = (
    "Ssh audit on LEGAL-ASSET-b15f847f44eda9b5 recorded that an SSH session opened and requested "
    "elevated command execution. The event references principal-17ee862a652063ef."
)
KEYS = {"label", "priority", "title", "respond_within", "goal", "verify_first", "immediate", "investigate",
        "event_type", "event_checks", "if_confirmed_attack", "resolve", "escalate_to", "do_not",
        "close_when", "reply"}


def test_every_pipeline_class_has_a_playbook_and_matching_priority():
    assert set(tp.PRIORITY) == set(gd.PLAYBOOKS)
    for label, (priority, _) in tp.PRIORITY.items():
        assert gd.PLAYBOOKS[label]["priority"] == priority


@pytest.mark.parametrize("label", LABELS)
def test_guidance_is_complete(label):
    g = gd.get_guidance(label, ALERT)
    assert KEYS <= set(g)
    for k in ("immediate", "investigate", "resolve", "do_not", "close_when"):
        assert g[k], f"{label}: '{k}' is empty"
    assert "{" not in g["reply"], "reply template has an unfilled placeholder"


def test_unknown_class_falls_back_safely():
    g = gd.get_guidance("something_new", ALERT)
    assert g["priority"] == "Medium" and g["immediate"]


def test_event_hint_uses_the_event_phrase():
    assert gd.match_event_family(ALERT)[0] == "Remote access / lateral movement"
    assert gd.match_event_family("nothing recognisable here")[0] == "General event"


def test_reply_contains_asset_and_event():
    g = gd.get_guidance("suspicious", ALERT)
    assert "LEGAL-ASSET-b15f847f44eda9b5" in g["reply"] and "SSH session" in g["reply"]


def test_low_confidence_adds_verify_first_and_flags_risky_runner_up():
    g = gd.get_guidance("benign", ALERT, needs_review=True, second_label="malicious")
    assert g["verify_first"]
    assert any("high-risk" in s for s in g["verify_first"])
    assert gd.get_guidance("benign", ALERT)["verify_first"] == []


def test_text_export_has_main_sections():
    t = gd.guidance_to_text(gd.get_guidance("malicious", ALERT))
    for s in ("DO NOW", "INVESTIGATE", "DO NOT", "CLOSE WHEN", "MESSAGE TO THE PERSON"):
        assert s in t


def test_pipeline_result_includes_guidance():
    r = tp.predict(ALERT)
    assert r["guidance"]["label"] == r["label"]
    assert r["guidance"]["priority"] == r["priority"]
    assert tp.predict_many([ALERT])[0]["guidance"]["label"] == r["label"]
