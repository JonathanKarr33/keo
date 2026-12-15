"""The annotation site stores two raters and does not put the key in the pack."""

import json
from pathlib import Path

from human_validation.pref_site.site_tasks import SiteTasks


def test_source_check_two_raters_and_adjudication(tmp_path: Path):
    pack = {
        "n": 2,
        "labels": ["stated", "contradicted", "absent"],
        "items": [
            {"row": 1, "question": "q", "claim": "c1", "given_text": "t1"},
            {"row": 2, "question": "q", "claim": "c2", "given_text": "t2"},
        ],
    }
    (tmp_path / "source_check_blind.json").write_text(json.dumps(pack))
    tasks = SiteTasks(tmp_path)
    assert tasks.record("source_check", "1", {"row": 1, "label": "stated"}) is None
    assert tasks.record("source_check", "2", {"row": 1, "label": "absent"}) is None
    assert tasks.record("source_check", "1", {"row": 2, "label": "stated"}) is None
    assert tasks.record("source_check", "2", {"row": 2, "label": "stated"}) is None
    assert tasks.disagreements("source_check") == ["1"]
    assert tasks.record("source_check", "3", {"row": 2, "label": "absent"}) == "row is not a disagreement"
    assert tasks.record("source_check", "3", {"row": 1, "label": "stated", "resolution": "conference"}) is None
    consensus = json.loads((tmp_path / "source_check_consensus.json").read_text())
    finals = {row["row"]: row["final"] for row in consensus["items"]}
    assert finals[1] == "stated"
    assert finals[2] == "stated"
    exported = (tmp_path / "source_check_annotator1.csv").read_text()
    listed = tasks.label_rows("source_check")
    assert listed[0]["label"] == "stated"
    assert "given_text" not in listed[0]
    assert "haiku" not in exported
    assert "arm" not in exported.splitlines()[0]
    shown = tasks.items_payload("source_check", "1")["items"][0]
    assert "haiku" not in shown and "arm" not in shown


def test_risk_is_yes_no_neutral_on_each_answer(tmp_path: Path):
    pack = {
        "n": 1,
        "answers_attached": True,
        "items": [{"row": 1, "id": "q1", "question": "What failed?", "answer_a": "Seal failed.", "answer_b": "Check the log."}],
    }
    (tmp_path / "risk_blind.json").write_text(json.dumps(pack))
    tasks = SiteTasks(tmp_path)
    assert tasks.record("risk", "1", {"row": 1, "required_risk": "oil leak"}) == "side must be a or b"
    assert tasks.record("risk", "1", {"row": 1, "side": "a", "label": "yes"}) is None
    assert tasks.load_votes("risk", "1")["n_rated"] == 0
    assert tasks.record("risk", "1", {"row": 1, "side": "b", "label": "fix"}) is None
    vote = tasks.load_votes("risk", "1")["votes"]["1"]
    assert vote["a_label"] == "yes" and vote["b_label"] == "fix"
    assert tasks.record("risk", "1", {"row": 1, "side": "b", "label": "neutral"}) == "label must be yes, fix, or no"
    assert tasks.load_votes("risk", "1")["n_rated"] == 1
    exported = (tmp_path / "risk_annotator1.csv").read_text()
    assert "mst" not in exported and "keo" not in exported
