"""Synthetic numeric evidence for memofix's annotated LF gap protection."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import stft

from opendubstage.restore import memofix as M


RATE = 16000
PARAMS = M.MemoParams()


def fixture():
    # Invented nonmusical noise with an envelope giving quiet energy frames.
    n = 2 * RATE
    signal = np.random.default_rng(1).normal(0, 0.05, n) * np.linspace(0.05, 1, n)
    _, times, _ = stft(signal, RATE, nperseg=PARAMS.nfft, noverlap=PARAMS.nfft - PARAMS.hop)
    return signal, times


@pytest.mark.parametrize("speech", [[(0, 2.1)], [(0, 1.6)]],
                         ids=["no-annotated-gaps", "too-few-annotated-gaps"])
def test_lf_subtraction_abstains_with_insufficient_annotated_gaps(speech):
    x, times = fixture()
    protected, gaps = M.speech_masks(times, speech, PARAMS.gap_guard)
    assert protected.any()
    assert gaps.sum() < 10
    y, report = M.memofix(x, RATE, speech, PARAMS, eq=False)
    assert report["gap_frames"] == 0  # zero usable LF profile frames, not inferred speech gaps
    assert report["speech_frames"] == protected.sum()
    np.testing.assert_allclose(y, x.astype(np.float32), atol=1e-7, rtol=1e-6)


def test_sufficient_annotated_gaps_keep_lf_processing():
    x, times = fixture()
    speech = [(0.65, 1.2)]
    protected, gaps = M.speech_masks(times, speech, PARAMS.gap_guard)
    assert gaps.sum() >= 10
    assert not (protected & gaps).any()
    y, report = M.memofix(x, RATE, speech, PARAMS, eq=False)
    assert report["gap_frames"] == gaps.sum()
    assert report["speech_frames"] == protected.sum()
    assert not np.allclose(y, x.astype(np.float32), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("speech", [None, []])
def test_unannotated_energy_gap_fallback_remains_available(speech):
    x, _ = fixture()
    y, report = M.memofix(x, RATE, speech, PARAMS, eq=False)
    assert report["gap_frames"] > 0
    assert not np.allclose(y, x.astype(np.float32), atol=1e-7, rtol=1e-6)


def test_cli_uses_annotated_abstention_without_real_media(tmp_path, monkeypatch, capsys):
    import json
    import soundfile
    from opendubstage.cli import main

    x, _ = fixture()
    words = tmp_path / "invented-words.json"
    words.write_text(json.dumps({"words": [[0, 2.1]]}))
    captured = {}

    def capture_write(dst, y, sr):
        captured.update(dst=dst, y=y, sr=sr)

    # File I/O is deliberately synthetic; the CLI parser, timing loader and DSP
    # are real. Neither the invented input nor output audio name is opened.
    monkeypatch.setattr(soundfile, "read", lambda *args, **kwargs: (x, RATE))
    monkeypatch.setattr(soundfile, "write", capture_write)
    assert main(["memofix", "invented-input.wav", "invented-output.wav",
                 "--words", str(words), "--no-eq"]) == 0
    assert json.loads(capsys.readouterr().out)["gap_frames"] == 0
    assert captured["dst"] == "invented-output.wav" and captured["sr"] == RATE
    np.testing.assert_allclose(captured["y"], x.astype(np.float32), atol=1e-7, rtol=1e-6)
