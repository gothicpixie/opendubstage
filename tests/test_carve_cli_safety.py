"""Only tiny, invented nonmusical noise files; no recordings or generated music."""
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from opendubstage.cli import main
from opendubstage.mix import carve as sc

SR = 48000


@pytest.fixture
def sources(tmp_path):
    rng = np.random.default_rng(7)
    bed, side = tmp_path / "noise.wav", tmp_path / "sidechain.wav"
    sf.write(bed, rng.normal(0, .025, (4800, 2)), SR, subtype="PCM_16")
    sf.write(side, rng.normal(0, .03, 3100), SR, subtype="PCM_16")
    return bed, side


def run(sources, out, *flags):
    return main(["carve", *(str(p) for p in sources), str(out), *flags])


def source_bytes(sources):
    return [p.read_bytes() for p in sources]


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("alias", ["direct", "relative", "symlink", "hardlink"])
def test_refuses_input_alias_before_write(sources, tmp_path, monkeypatch, index, alias):
    original = source_bytes(sources)
    src = sources[index]
    out = tmp_path / "alias.wav"
    if alias == "direct":
        out = src
    elif alias == "relative":
        monkeypatch.chdir(tmp_path)
        out = Path(src.name)
    elif alias == "symlink":
        out.symlink_to(src)
    else:
        os.link(src, out)
    with pytest.raises(SystemExit):
        run(sources, out)
    assert source_bytes(sources) == original
    with pytest.raises(SystemExit):
        run(sources, out, "--overwrite")
    assert source_bytes(sources) == original


def test_refuses_existing_unrequested_output(sources, tmp_path):
    out = tmp_path / "existing.wav"
    out.write_bytes(b"invented existing derivative")
    before = source_bytes(sources)
    with pytest.raises(SystemExit):
        run(sources, out)
    assert out.read_bytes() == b"invented existing derivative"
    assert source_bytes(sources) == before


def test_refuses_output_symlink_even_to_unrelated_destination(sources, tmp_path):
    unrelated = tmp_path / "other.wav"
    unrelated.write_bytes(b"invented unrelated")
    out = tmp_path / "link.wav"
    out.symlink_to(unrelated)
    before = source_bytes(sources)
    with pytest.raises(SystemExit):
        run(sources, out)
    with pytest.raises(SystemExit):
        run(sources, out, "--overwrite")
    assert out.is_symlink() and unrelated.read_bytes() == b"invented unrelated"
    assert source_bytes(sources) == before


def test_default_write_failure_leaves_no_published_partial_output(sources, tmp_path, monkeypatch):
    out = tmp_path / "result.wav"
    before = source_bytes(sources)
    entries = set(tmp_path.iterdir())

    def partial(path, *args, **kwargs):
        Path(path).write_bytes(b"invented partial")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(sf, "write", partial)
    with pytest.raises(OSError, match="synthetic write failure"):
        run(sources, out)
    assert not out.exists()
    assert set(tmp_path.iterdir()) == entries
    assert source_bytes(sources) == before


def test_no_clobber_race_preserves_competing_output(sources, tmp_path, monkeypatch):
    out = tmp_path / "result.wav"
    original_write = sf.write
    before = source_bytes(sources)
    entries = set(tmp_path.iterdir())

    def compete(path, *args, **kwargs):
        out.write_bytes(b"invented competing output")
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(sf, "write", compete)
    with pytest.raises(SystemExit):
        run(sources, out)
    assert out.read_bytes() == b"invented competing output"
    assert set(tmp_path.iterdir()) == entries | {out}
    assert source_bytes(sources) == before


@pytest.mark.parametrize("overwrite", [False, True])
def test_new_and_explicit_regular_replacement_match_existing_dsp(sources, tmp_path, overwrite):
    out = tmp_path / "result.wav"
    if overwrite:
        out.write_bytes(b"invented previous derivative")
    before = source_bytes(sources)
    bed, sr = sf.read(sources[0], dtype="float32")
    side, sr2 = sf.read(sources[1], dtype="float32")
    assert sr == sr2 == SR
    padded = np.pad(side, (0, len(bed) - len(side)))
    expected = sc.carve_blocks(bed, padded, sr, 60 * sr)
    assert run(sources, out, *(["--overwrite"] if overwrite else [])) == 0
    result, result_sr = sf.read(out, dtype="float32")
    assert result_sr == SR and result.shape == bed.shape
    assert sf.info(out).subtype == "FLOAT"
    assert np.array_equal(result, expected)
    assert source_bytes(sources) == before
    assert set(tmp_path.iterdir()) == {*sources, out}


def test_explicit_replacement_write_failure_preserves_previous_output(sources, tmp_path, monkeypatch):
    out = tmp_path / "result.wav"
    out.write_bytes(b"invented old result")
    before = source_bytes(sources)
    entries = set(tmp_path.iterdir())

    def partial(path, *args, **kwargs):
        Path(path).write_bytes(b"invented partial")
        raise OSError("synthetic write failure")

    monkeypatch.setattr(sf, "write", partial)
    with pytest.raises(OSError, match="synthetic write failure"):
        run(sources, out, "--overwrite")
    assert out.read_bytes() == b"invented old result"
    assert set(tmp_path.iterdir()) == entries
    assert source_bytes(sources) == before


def test_atomic_no_clobber_when_competitor_appears_after_recheck(sources, tmp_path, monkeypatch):
    out = tmp_path / "result.wav"
    before = source_bytes(sources)
    original_link = os.link

    def race(staged, destination, *args, **kwargs):
        Path(destination).write_bytes(b"invented last-moment competitor")
        return original_link(staged, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(SystemExit, match="appeared during processing"):
        run(sources, out)
    assert out.read_bytes() == b"invented last-moment competitor"
    assert set(tmp_path.iterdir()) == {*sources, out}
    assert source_bytes(sources) == before


def test_explicit_overwrite_rechecks_late_input_hardlink(sources, tmp_path, monkeypatch):
    out = tmp_path / "result.wav"
    before = source_bytes(sources)
    original_write = sf.write

    def race(staged, *args, **kwargs):
        os.link(sources[1], out)
        return original_write(staged, *args, **kwargs)

    monkeypatch.setattr(sf, "write", race)
    with pytest.raises(SystemExit, match="distinct from both inputs"):
        run(sources, out, "--overwrite")
    assert out.samefile(sources[1])
    assert source_bytes(sources) == before
    assert set(tmp_path.iterdir()) == {*sources, out}


def test_input_replaced_during_render_refuses_publication(sources, tmp_path, monkeypatch):
    out = tmp_path / "result.wav"
    original_write = sf.write
    original_bed = sources[0].read_bytes()
    replacement = tmp_path / "replacement.wav"
    replacement.write_bytes(b"invented external replacement")

    def race(staged, *args, **kwargs):
        os.replace(replacement, sources[1])
        return original_write(staged, *args, **kwargs)

    monkeypatch.setattr(sf, "write", race)
    with pytest.raises(SystemExit, match="input identity changed"):
        run(sources, out)
    assert not out.exists()
    assert sources[0].read_bytes() == original_bed
    assert sources[1].read_bytes() == b"invented external replacement"
    assert set(tmp_path.iterdir()) == set(sources)


@pytest.mark.parametrize("kind", ["directory", "fifo", "dangling_symlink"])
def test_refuses_nonregular_output_without_writing(sources, tmp_path, kind):
    out = tmp_path / "result.wav"
    before = source_bytes(sources)
    if kind == "directory":
        out.mkdir()
    elif kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO unavailable")
        os.mkfifo(out)
    else:
        out.symlink_to(tmp_path / "missing.wav")
    st = out.lstat()
    with pytest.raises(SystemExit):
        run(sources, out, "--overwrite")
    assert out.lstat().st_ino == st.st_ino
    assert source_bytes(sources) == before


def test_failed_explicit_commit_preserves_previous_result(sources, tmp_path, monkeypatch):
    out = tmp_path / "result.wav"
    out.write_bytes(b"invented previous output")
    before = source_bytes(sources)

    def fail(*args, **kwargs):
        raise OSError("synthetic commit failure")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="synthetic commit failure"):
        run(sources, out, "--overwrite")
    assert out.read_bytes() == b"invented previous output"
    assert source_bytes(sources) == before
    assert set(tmp_path.iterdir()) == {*sources, out}
