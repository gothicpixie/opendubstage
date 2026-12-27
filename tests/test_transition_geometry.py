"""Synthetic metadata-only regressions for impossible transition cue geometry."""
from __future__ import annotations

import copy
import json

import pytest

from opendubstage.cli import main
from opendubstage.mix.transitions import check_transitions, transitions


CH = [{"t0": 0}]
SRC = "invented.wav"


def sheet(**changes):
    cue = {"src": SRC, "at": 1, "ss": 1, "dur": 3, "fade": 3, **changes}
    return {"total": 10, "dx": [], "live": [], "mx": [], "amb": [cue]}


@pytest.mark.parametrize(("changes", "diagnostic"), [
    ({"at": 8, "dur": 5}, "programme"),
    ({"at": 0.25, "pre": 0.5}, "programme"),
    ({"at": -1}, "at"),
    ({"dur": 0}, "dur"),
    ({"dur": -1}, "dur"),
    ({"dur": float("nan")}, "dur"),
    ({"at": True}, "at"),
    ({"ss": -1}, "ss"),
    ({"ss": 10 ** 400}, "ss"),
    ({"pre": -0.1}, "pre"),
    ({"post": float("inf")}, "post"),
])
def test_invalid_geometry_refused_before_transformation(changes, diagnostic):
    data = sheet(**changes)
    before = copy.deepcopy(data)
    errors = check_transitions(data, CH, src_dur={SRC: 100})
    assert any(diagnostic in e and SRC in e for e in errors), errors
    with pytest.raises(ValueError, match=diagnostic):
        transitions(data, CH, src_dur={SRC: 100})
    assert data == before


@pytest.mark.parametrize(("ss", "dur", "known"), [
    (12, 5, 10),  # base in-point beyond the known source
    (10, 1, 10),  # exactly at EOF
    (9.98, 0.1, 10),  # no positive core duration left after required source margin
    (9.9499, 0.05, 10),  # rounding the clamped duration to milliseconds collapses it
])
def test_source_clamp_cannot_fabricate_zero_or_negative_duration(ss, dur, known):
    data = sheet(ss=ss, dur=dur)
    before = copy.deepcopy(data)
    with pytest.raises(ValueError, match="source"):
        transitions(data, CH, src_dur={SRC: known})
    assert data == before


def test_valid_source_overrun_is_repaired_and_input_preserved():
    data = sheet(ss=7, dur=5)
    before = copy.deepcopy(data)
    known = {SRC: 10}
    assert any("runs past its source" in e for e in check_transitions(data, CH, src_dur=known))
    result = transitions(data, CH, src_dur=known)
    assert data == before
    cue = result["amb"][0]
    assert 0 < cue["dur"] <= 3
    assert cue["ss"] == 7 and cue["at"] == 1
    assert check_transitions(result, CH, src_dur=known) == []


def test_documented_pre_clip_and_fractional_spans_are_still_valid():
    data = sheet(at=0.25, ss=0.125, pre=9, dur=1.125, post=0.125)
    assert check_transitions(data, CH, src_dur={SRC: 100}) == []
    result = transitions(data, CH, src_dur={SRC: 100})
    assert result == data


@pytest.mark.parametrize("changes", [{"ss": 12, "dur": 5}, {"at": 8, "dur": 5}])
def test_cli_invalid_geometry_preserves_existing_output_and_inputs(tmp_path, capsys, changes):
    cues, chapters, out, cache = [tmp_path / n for n in ("cues.json", "chapters.json", "out.json", "cache.json")]
    cues.write_text(json.dumps(sheet(**changes)))
    chapters.write_text(json.dumps(CH))
    cache.write_text(json.dumps({SRC: 10}))
    out.write_text("previous output")
    before = [p.read_bytes() for p in (cues, chapters, out, cache)]
    assert main(["transitions", str(cues), str(chapters), str(out), "--probe-cache", str(cache)]) == 1
    assert "geometry" in capsys.readouterr().err
    assert [p.read_bytes() for p in (cues, chapters, out, cache)] == before


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1, "10", 10 ** 400])
def test_invalid_programme_total_is_violation(value):
    data = sheet()
    data["total"] = value
    assert any("total" in e for e in check_transitions(data, CH, src_dur={SRC: 100}))
    with pytest.raises(ValueError, match="total"):
        transitions(data, CH, src_dur={SRC: 100})


@pytest.mark.parametrize(("changes", "diagnostic"), [
    ({"ss": 1e308, "dur": 1e308}, "source"),
    ({"ss": 1e16, "dur": 0.01}, "source"),
])
def test_impossible_float_source_endpoint_is_refused(changes, diagnostic):
    data = sheet(**changes)
    data["total"] = 1e308
    assert any(diagnostic in e for e in check_transitions(data, CH))
    with pytest.raises(ValueError, match=diagnostic):
        transitions(data, CH)


@pytest.mark.parametrize("ss", [10, 10.001])
def test_checker_rejects_inpoint_at_or_after_eof_even_with_tiny_duration(ss):
    data = sheet(ss=ss, dur=0.001)
    assert any("source" in e and "in-point" in e for e in check_transitions(data, CH, src_dur={SRC: 10}))


@pytest.mark.parametrize(("change", "total", "diagnostic"), [
    ({"at": 2 ** 53 + 1, "dur": 2}, 2 ** 53 + 2, "at"),
    ({"at": 2 ** 53, "dur": 5}, 2 ** 53 + 4, "programme"),
    ({"ss": 2 ** 53 + 1}, 10, "ss"),
    ({"pre": 2 ** 53 + 1}, 10, "pre"),
    ({"at": 1, "dur": 2}, 2 ** 53 + 1, "total"),
])
def test_lossy_integer_or_rounded_sum_cannot_hide_raw_bounds(change, total, diagnostic):
    data = sheet(**change)
    data["total"] = total
    assert any(diagnostic in error for error in check_transitions(data, CH, src_dur={SRC: 100}))
    with pytest.raises(ValueError, match=diagnostic):
        transitions(data, CH, src_dur={SRC: 100})


def test_exact_large_integer_endpoint_remains_valid():
    data = sheet(at=2 ** 53, dur=4)
    data["total"] = 2 ** 53 + 4
    known = {SRC: 100}
    assert check_transitions(data, CH, src_dur=known) == []
    assert transitions(data, CH, src_dur=known) == data


def test_exact_source_endpoint_comparison_cannot_hide_overrun():
    data = sheet(ss=2 ** 53, dur=5)
    known = {SRC: 2 ** 53 + 4}
    assert any("runs past its source" in e for e in check_transitions(data, CH, src_dur=known))
    result = transitions(data, CH, src_dur=known)
    assert result["amb"][0]["dur"] == 3.95
    assert check_transitions(result, CH, src_dur=known) == []


@pytest.mark.parametrize(("at", "dur", "total"), [
    (2 ** 53 + 1, 2, 2 ** 53 + 2),
    (2 ** 53, 5, 2 ** 53 + 4),
])
def test_cli_does_not_write_rounded_out_of_bounds_geometry(tmp_path, capsys, at, dur, total):
    cues, chapters, out, cache = [tmp_path / n for n in ("cues.json", "chapters.json", "out.json", "cache.json")]
    data = sheet(at=at, dur=dur)
    data["total"] = total
    cues.write_text(json.dumps(data))
    chapters.write_text(json.dumps(CH))
    cache.write_text(json.dumps({SRC: 100}))
    before = [p.read_bytes() for p in (cues, chapters, cache)]
    assert main(["transitions", str(cues), str(chapters), str(out), "--probe-cache", str(cache)]) == 1
    assert "geometry" in capsys.readouterr().err
    assert not out.exists()
    assert [p.read_bytes() for p in (cues, chapters, cache)] == before


def test_cache_preserves_exact_large_integer_duration_across_rewrite(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from opendubstage.mix import transitions as module

    cache_path = tmp_path / "cache.json"
    exact = 2 ** 53 + 3
    cache_path.write_text(json.dumps({SRC: exact, "unknown": None}))
    cache = module.ProbeCache(cache_path)
    assert type(cache(SRC)) is int and cache(SRC) == exact
    monkeypatch.setattr(module.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="4.25"))
    assert cache("another-invented-source") == 4.25
    persisted = json.loads(cache_path.read_text())
    assert type(persisted[SRC]) is int and persisted[SRC] == exact
    assert persisted["unknown"] is None
    assert module.ProbeCache(cache_path)(SRC) == exact


def test_cli_cached_lossless_integer_source_duration_never_rounds_up(tmp_path, monkeypatch):
    from fractions import Fraction
    from opendubstage.mix import transitions as module

    cues, chapters, out, cache = [tmp_path / n for n in ("cues.json", "chapters.json", "out.json", "cache.json")]
    exact = 2 ** 53 + 3
    cues.write_text(json.dumps(sheet(ss=2 ** 53, dur=4)))
    chapters.write_text(json.dumps(CH))
    cache.write_text(json.dumps({SRC: exact}))
    before = [p.read_bytes() for p in (cues, chapters, cache)]
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: pytest.fail("cached fixture must not probe"))
    assert main(["transitions", str(cues), str(chapters), str(out), "--probe-cache", str(cache)]) == 0
    cue = json.loads(out.read_text())["amb"][0]
    assert cue["ss"] == 2 ** 53 and cue["at"] == 1
    assert cue["dur"] == 2.95
    assert Fraction(cue["ss"]) + Fraction(cue["dur"]) <= Fraction(exact)
    assert [p.read_bytes() for p in (cues, chapters, cache)] == before
