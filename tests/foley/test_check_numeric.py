"""Synthetic metadata-only regressions for the independent Foley checker."""
from __future__ import annotations

import json

import pytest

from opendubstage.cli import main
from opendubstage.foley.io import CUESHEET_SCHEMA, cuesheet_to_dict
from opendubstage.foley.model import Cue, Interval, Layer, Sequence, Still
from opendubstage.foley.rules import CueSheet, check


def fixture():
    seq = Sequence(stills=[Still("still", 0, 10)], silences=[Interval(3, 5)])
    cue = Cue("cue", Layer.SPOT, "steps_gravel", 1, 1, -40, still_id="still")
    return seq, CueSheet(cues=[cue], duration=10)


@pytest.mark.parametrize(("field", "value"), [
    ("at", float("nan")), ("at", float("inf")), ("at", -1),
    ("at", True), ("at", 10 ** 400),
    ("dur", float("nan")), ("dur", float("inf")), ("dur", -2),
    ("dur", 0), ("dur", False), ("dur", "1"),
    ("target_lufs", float("nan")), ("target_lufs", float("-inf")),
    ("target_lufs", "quiet"), ("target_lufs", False),
    ("fade_in", float("nan")), ("fade_out", float("inf")),
    ("fade_in", -0.1), ("fade_out", -0.1),
])
def test_invalid_cue_numeric_metadata_is_violation(field, value):
    seq, sheet = fixture()
    setattr(sheet.cues[0], field, value)
    errors = check(sheet, seq)
    assert any("cue" in e and field in e for e in errors), errors


@pytest.mark.parametrize(("start", "duration"), [(1e308, 1e308), (1e16, 0.01)])
def test_interval_must_have_finite_representable_end(start, duration):
    seq, sheet = fixture()
    sheet.cues[0].layer = Layer.BED
    sheet.cues[0].at, sheet.cues[0].dur = start, duration
    assert any("cue" in e and "end" in e for e in check(sheet, seq))


@pytest.mark.parametrize(("field", "value"), [
    ("dialogue_lufs", float("nan")), ("dialogue_lufs", float("inf")),
    ("duration", float("nan")), ("duration", -1), ("duration", True),
])
def test_invalid_sheet_numeric_metadata_is_violation(field, value):
    seq, sheet = fixture()
    setattr(sheet, field, value)
    assert any("sheet" in e and field in e for e in check(sheet, seq))


def test_malformed_protection_window_cannot_be_treated_as_absent():
    seq, sheet = fixture()
    seq.silences = [Interval(float("nan"), 5)]
    sheet.cues[0].at = 4
    assert any("silences" in e for e in check(sheet, seq))


def test_malformed_still_cannot_be_treated_as_unbounded():
    seq, sheet = fixture()
    seq.stills[0].dur = float("nan")
    assert any("still" in e and "dur" in e for e in check(sheet, seq))


def test_good_fractional_hand_edit_and_empty_sheet_remain_valid():
    seq, sheet = fixture()
    sheet.cues[0].at = 0.625
    sheet.cues[0].dur = 1.125
    sheet.cues[0].fade_in = 0
    assert check(sheet, seq) == []
    assert check(CueSheet(), Sequence(stills=[])) == []


def test_cli_refuses_invalid_json_numeric_cue_without_ok(tmp_path, capsys):
    seq, sheet = fixture()
    seq_path, sheet_path = tmp_path / "sequence.json", tmp_path / "cues.json"
    seq_path.write_text(json.dumps({"stills": [{"id": "still", "start": 0, "dur": 10}],
                                    "silences": [{"start": 3, "end": 5}]}))
    data = cuesheet_to_dict(sheet)
    assert data["schema"] == CUESHEET_SCHEMA
    data["cues"][0]["at"] = float("nan")
    sheet_path.write_text(json.dumps(data))
    before = sheet_path.read_bytes()
    assert main(["foley", "check", str(seq_path), str(sheet_path)]) == 1
    output = capsys.readouterr().out
    assert "cue" in output and "at" in output and output.strip() != "ok"
    assert sheet_path.read_bytes() == before

@pytest.mark.parametrize("value", [True, False, "-24", 10 ** 400, float("nan"), float("inf")])
def test_cli_rejects_malformed_sequence_dialogue_reference(tmp_path, capsys, value):
    _, sheet = fixture()
    seq_path, sheet_path = tmp_path / "sequence.json", tmp_path / "cues.json"
    seq_path.write_text(json.dumps({"stills": [{"id": "still", "start": 0, "dur": 10}],
                                    "dialogue_lufs": value}))
    sheet_path.write_text(json.dumps(cuesheet_to_dict(sheet)))
    before = (seq_path.read_bytes(), sheet_path.read_bytes())
    assert main(["foley", "check", str(seq_path), str(sheet_path)]) == 1
    output = capsys.readouterr().out
    assert "sequence" in output and "dialogue_lufs" in output and output.strip() != "ok"
    assert (seq_path.read_bytes(), sheet_path.read_bytes()) == before


@pytest.mark.parametrize("value", [True, False, "-24", 10 ** 400, float("nan"), float("inf")])
def test_sequence_loader_does_not_coerce_invalid_dialogue_reference(value):
    from opendubstage.foley.io import sequence_from_dict
    with pytest.raises(ValueError, match="sequence.*dialogue_lufs"):
        sequence_from_dict({"stills": [], "dialogue_lufs": value})


@pytest.mark.parametrize("value", [-24, -24.125])
def test_sequence_loader_preserves_finite_dialogue_reference(value):
    from opendubstage.foley.io import sequence_from_dict
    seq = sequence_from_dict({"stills": [], "dialogue_lufs": value})
    assert seq.dialogue_lufs == value
    assert check(CueSheet(), seq) == []
