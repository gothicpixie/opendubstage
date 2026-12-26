"""Synthetic in-process QC and named delivery target regressions."""
import json
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from opendubstage.qc import mixqc

SR = 48000


def tone(seconds=4, level=0.1, sr=SR):
    return (level * np.sin(2 * np.pi * 1000 * np.arange(int(seconds * sr)) / sr)).astype("float32")


@pytest.mark.parametrize("channels", [1, 2])
def test_array_and_float_wav_reports_agree(tmp_path, channels):
    x = tone()
    if channels == 2:
        x = np.stack([x, x * 0.5], axis=1)
    path = tmp_path / "mix.wav"
    sf.write(path, x, SR, subtype="FLOAT")
    expected, p1 = mixqc.qc(path, log=None, block_s=1)
    actual, p2 = mixqc.qc_arrays(x, SR, log=None, block_s=1)
    expected.pop("runtime_s")
    actual.pop("runtime_s")
    assert actual == expected
    assert p1 == p2


def test_arrays_support_stems_and_cue_renders_without_mutating_sheet(tmp_path):
    dx, bg = tone(8), tone(8, level=0.08)
    mix = dx + bg
    sheet = {"cues": [{"role": "dialogue", "start": 0, "end": 8, "file": dx,
                       "fade_in": 0.1, "fade_out": 0.1}]}
    met, _ = mixqc.qc_arrays(mix, SR, cues=sheet, stems={"background": bg}, log=None)
    assert met["masking_mode"] == "stems"
    assert met["counts"]["masking"] == 1
    assert len(sheet["cues"]) == 1
    assert sheet["cues"][0]["file"] is dx
    assert np.array_equal(mix, dx + bg)


@pytest.mark.parametrize("bad", [np.zeros((64, 3)), np.array([np.nan]), np.empty(0),
                                np.ones(100, dtype=np.int16)])
def test_invalid_array_rejected(bad):
    with pytest.raises(ValueError):
        mixqc.qc_arrays(bad, SR, log=None)


def test_sample_rate_mismatch_rejected(tmp_path):
    x = tone()
    path = tmp_path / "stem.wav"
    sf.write(path, tone(sr=44100), 44100, subtype="FLOAT")
    with pytest.raises(ValueError, match="44100 Hz"):
        mixqc.qc_arrays(x, SR, stems={"dialogue": path}, log=None)


def test_streaming_preset_loudness_gate_differs_from_default():
    # A 1 kHz sine at amplitude 0.224 has approximately -16 LUFS, not -24.
    x = tone(level=0.224)
    met, _ = mixqc.qc_arrays(x, SR, thresholds=mixqc.Thresholds.preset("streaming-video"), log=None)
    assert met["integrated_lufs"] == pytest.approx(-16, abs=0.4)
    assert met["counts"]["loudness"] == 0
    default, _ = mixqc.qc_arrays(x, SR, log=None)
    assert default["counts"]["loudness"] == 1
    assert met["blocking_checks"] == default["blocking_checks"]
    assert met["lra_programme"] == default["lra_programme"]


def test_presets_are_independent_and_unknown_name_rejected():
    p = mixqc.Thresholds.preset("streaming-video")
    assert p.true_peak_max == -1.0
    p.lra_segment_max["*"] = 2
    assert mixqc.Thresholds.preset("streaming-video").lra_segment_max["*"] == 15
    assert mixqc.Thresholds.preset("public-radio") == mixqc.Thresholds()
    with pytest.raises(ValueError, match="unknown preset"):
        mixqc.Thresholds.preset("typo")


def test_true_peak_not_sample_peak_for_streaming():
    # 12 kHz at 48 kHz, quadrature phase: sample peak -3.9 dBFS,
    # reconstructed peak near -0.9 dBTP; no programme loudness limit here.
    x = (0.92 * np.sin(np.pi / 2 * np.arange(SR * 2) + np.pi / 4)).astype("float32")
    th = mixqc.Thresholds.preset("streaming-video")
    th.lufs_range = None
    met, probs = mixqc.qc_arrays(x, SR, thresholds=th, log=None)
    assert 20 * np.log10(np.abs(x).max()) < -1
    assert met["true_peak_dbtp"] > -1
    assert any("true peak" in p for p in probs)


def test_cli_streaming_preset_and_threshold_override(tmp_path):
    p = tmp_path / "mix.wav"
    out = tmp_path / "report.json"
    sf.write(p, tone(level=0.224), SR, subtype="FLOAT")
    args = [sys.executable, "-m", "opendubstage", "qc", str(p), "--json", str(out)]
    assert subprocess.run(args, capture_output=True).returncode == 1
    result = subprocess.run(args + ["--preset", "streaming-video"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text())["metrics"]["blocking_failures"] == 0
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps({"lufs_range": [-26, -22]}))
    assert subprocess.run(args + ["--preset", "streaming-video", "--thresholds", str(thresholds)],
                          capture_output=True).returncode == 1
