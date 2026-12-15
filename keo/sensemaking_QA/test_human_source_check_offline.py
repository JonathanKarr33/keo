#!/usr/bin/env python3
"""Blank expert labels are not a result, and Haiku never fills them."""

from human_source_check import cohen_kappa, score

KEY = {"rows": [
    {"row": 1, "question_id": "q1", "arm": "graph", "haiku": "absent"},
    {"row": 2, "question_id": "q1", "arm": "chunks", "haiku": "stated"},
]}


def test_blank_sheet_is_not_reportable():
    result = score([{"row": "1", "label": ""}, {"row": "2", "label": ""}], KEY)
    assert result["n_labeled"] == 0
    assert result["graph"]["support_rate"] is None
    assert result["reportable"] is False


def test_labels_give_rates_and_haiku_agreement():
    result = score([{"row": "1", "label": "stated"}, {"row": "2", "label": "Stated"}], KEY)
    assert result["graph"]["support_rate"] == 1.0
    assert result["chunks"]["support_rate"] == 1.0
    assert result["haiku_agreement"] == 0.5
    assert result["reportable"] is True


def test_unknown_label_is_blank():
    result = score([{"row": "1", "label": "maybe"}, {"row": "2", "label": "absent"}], KEY)
    assert result["n_labeled"] == 1
    assert result["reportable"] is False


def test_expert_kappa():
    first = [{"row": "1", "label": "stated"}, {"row": "2", "label": "absent"}]
    second = [{"row": "1", "label": "stated"}, {"row": "2", "label": "absent"}]
    assert score(first, KEY, second)["expert_kappa"] == 1.0
    assert cohen_kappa([], []) is None


if __name__ == "__main__":
    test_blank_sheet_is_not_reportable()
    test_labels_give_rates_and_haiku_agreement()
    test_unknown_label_is_blank()
    test_expert_kappa()
    print("human source check: 4 checks passed")
