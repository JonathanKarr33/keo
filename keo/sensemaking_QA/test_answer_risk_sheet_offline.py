#!/usr/bin/env python3
"""The expert form is blinded. The comparison appears only after the key is applied."""

import os
import tempfile

from answer_risk_sheet import (
    assign_sides,
    cohen_kappa,
    cover_agreement,
    load_key,
    load_sheet,
    score_sheet,
    write_blank_sheet,
)


def test_blank_form_hides_the_arms_and_is_not_a_result():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "expert_risk_sheet.csv")
        key_path = write_blank_sheet(path, [{"id": "q1", "question": "What failed?"}])
        rows = load_sheet(path)
        assert "mst" not in "".join(rows[0].values())
        assert "risk" not in "".join(rows[0].values())
        scored = score_sheet(rows, load_key(key_path))
        assert scored["reportable"] is False
        assert scored["mst"]["omissions"] is None
        sides = assign_sides("q1")
        assert {sides["a"], sides["b"]} == {"mst", "risk"}


def test_key_unblinds_a_complete_row():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sheet.csv")
        write_blank_sheet(path, [{"id": "q1", "question": "What failed?"}], seed=13)
        key = load_key(path[:-4] + "_key.json")
        sides = {row["id"]: row for row in key["rows"]}["q1"]
        row = {
            "id": "q1",
            "required_risk": "oil leak; brake fire",
            "a_covers": "1; 0",
            "a_irrelevant": "-",
            "b_covers": "1; 1",
            "b_irrelevant": "unrelated fire drill",
        }
        # Put the omission on the spanning tree, whichever side it is.
        if sides["a"] == "risk":
            row["a_covers"], row["b_covers"] = row["b_covers"], row["a_covers"]
            row["a_irrelevant"], row["b_irrelevant"] = row["b_irrelevant"], row["a_irrelevant"]
        scored = score_sheet([row], key)
        assert scored["mst"]["omissions"] == 1
        assert scored["risk"]["omissions"] == 0
        assert scored["risk"]["irrelevant_warnings"] == 1
        assert scored["mst"]["irrelevant_warnings"] == 0
        assert scored["difference"]["omissions_risk_minus_mst"] == -1


def test_a_blank_warning_cell_is_unfinished():
    scored = score_sheet([{
        "id": "q1",
        "required_risk": "oil leak",
        "a_covers": "1",
        "a_irrelevant": "",
        "b_covers": "1",
        "b_irrelevant": "-",
    }], {"rows": [{"id": "q1", "a": "mst", "b": "risk"}]})
    assert scored["n_partial"] == 1
    assert scored["reportable"] is False


def test_kappa_needs_the_same_risk_list():
    key = {"rows": [{"id": "q1", "a": "mst", "b": "risk"}]}
    first = {
        "id": "q1",
        "required_risk": "oil leak",
        "a_covers": "1",
        "a_irrelevant": "-",
        "b_covers": "0",
        "b_irrelevant": "-",
    }
    second = dict(first)
    second["b_covers"] = "1"
    agreed = cover_agreement([first], [second], key)
    assert agreed["n_shared"] == 1
    assert agreed["kappa"] == 0.0
    changed = dict(second)
    changed["required_risk"] = "brake fire"
    refused = cover_agreement([first], [changed], key)
    assert refused["n_shared"] == 0
    assert refused["kappa"] is None
    assert cohen_kappa([1, 1], [1, 1]) == 1.0


if __name__ == "__main__":
    test_blank_form_hides_the_arms_and_is_not_a_result()
    test_key_unblinds_a_complete_row()
    test_a_blank_warning_cell_is_unfinished()
    test_kappa_needs_the_same_risk_list()
    print("answer risk sheet: 4 checks passed")
