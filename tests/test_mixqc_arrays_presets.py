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


def test_finite_float64_extreme_is_rejected_before_dsp():
    samples = np.full(SR, 1e308, dtype=np.float64)
    with pytest.raises(ValueError, match="magnitude"):
        mixqc.qc_arrays(samples, SR, log=None)


@pytest.mark.skipif(np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
                    reason="platform longdouble has no extended range")
def test_finite_longdouble_extreme_is_rejected_before_conversion():
    samples = np.full(SR, np.longdouble("1e400"), dtype=np.longdouble)
    assert np.isfinite(samples).all()
    with pytest.raises(ValueError, match="magnitude"):
        mixqc.qc_arrays(samples, SR, log=None)


@pytest.mark.parametrize("where", ["stem", "cue"])
def test_finite_extreme_in_optional_audio_is_rejected(where):
    samples = np.full(SR, 1e308, dtype=np.float64)
    kwargs = ({"stems": {"dialogue": samples}} if where == "stem" else
              {"cues": {"cues": [{"role": "dialogue", "start": 0, "end": 1, "file": samples}]}})
    with pytest.raises(ValueError, match="magnitude"):
        mixqc.qc_arrays(tone(), SR, log=None, **kwargs)


def test_float64_wav_extreme_rejected_like_array(tmp_path):
    p = tmp_path / "extreme.wav"
    sf.write(p, np.full(SR, 1e308, dtype=np.float64), SR, subtype="DOUBLE")
    with pytest.raises(ValueError, match="magnitude"):
        mixqc.qc(p, log=None)


@pytest.mark.parametrize("kind", ["array", "path"])
def test_default_analysis_bands_have_actionable_sample_rate_error(tmp_path, kind):
    sr = 8000
    x = tone(sr=sr)
    p = tmp_path / "mix.wav"
    if kind == "path":
        sf.write(p, x, sr, subtype="FLOAT")
    with pytest.raises(ValueError, match=r"sample rate 8000 Hz.*4000 Hz"):
        if kind == "array":
            mixqc.qc_arrays(x, sr, log=None)
        else:
            mixqc.qc(p, log=None)


def test_lower_sample_rate_with_explicit_valid_bands():
    sr = 8000
    th = mixqc.Thresholds(mask_band=(500, 3000), tonal_band=(500, 3000))
    met, _ = mixqc.qc_arrays(tone(sr=sr), sr, thresholds=th, log=None)
    assert met["duration_s"] == 4


def test_overrange_audio_is_measured_not_normalized_and_strict_json():
    x = tone(level=2.0)
    met, probs = mixqc.qc_arrays(x, SR, log=None)
    assert met["true_peak_dbtp"] == pytest.approx(6.02, abs=0.3)
    assert any("true peak" in p for p in probs)
    json.dumps({"metrics": met, "problems": probs}, allow_nan=False)


def _speech_like_noise(seconds=6, seed=512):
    """Deterministic nonmusical signal for silent-versus-active QC tests."""
    return (0.02 * np.random.default_rng(seed).standard_normal(SR * seconds)).astype("float32")


def test_activity_excludes_zero_frames_without_losing_active_frames():
    quiet = np.zeros(SR * 4, dtype=np.float32)
    active = _speech_like_noise(2)
    assert not mixqc.activity(quiet, SR).any()
    mask = mixqc.activity(np.concatenate((quiet, active)), SR)
    assert not mask[:400].any()
    assert mask[400:].any()


@pytest.mark.parametrize("kind", ["file", "array"])
@pytest.mark.parametrize("explicit", [False, True])
def test_silent_dialogue_has_no_tonal_measurement_or_masking(kind, explicit, tmp_path):
    bg = _speech_like_noise()
    dx = np.zeros_like(bg)
    if kind == "file":
        def wav(name, x):
            path = tmp_path / (name + ".wav")
            sf.write(path, x, SR, subtype="FLOAT")
            return path
        mix = wav("mix", bg)
        dx = wav("silent", dx)
        bg = wav("background", bg)
    else:
        mix = bg
    cues = None
    stems = {"background": bg}
    if explicit:
        cues = {"cues": [{"role": "dialogue", "start": 0, "end": 6,
                           "file": dx, "speech_active": [[0, 6]]}]}
    else:
        stems["dialogue"] = dx
    if kind == "file":
        met, probs = mixqc.qc(mix, cues=cues, stems=stems, log=None)
    else:
        met, probs = mixqc.qc_arrays(mix, SR, cues=cues, stems=stems, log=None)
    assert met["tonal_db"] == {}
    assert met["counts"]["masking"] == 0
    assert met["counts"]["tonal"] == 0
    json.dumps({"metrics": met, "problems": probs}, allow_nan=False)


def test_muted_envelope_does_not_manufacture_a_tonal_measurement():
    source = _speech_like_noise()
    bg = _speech_like_noise(seed=513)
    cue = {"role": "dialogue", "start": 0, "end": 6, "file": source,
           "gain_env": "mute"}
    sheet = {"cues": [cue], "envelopes": {"mute": {"rate": 100, "values": [0] * 600}}}
    met, probs = mixqc.qc_arrays(bg, SR, cues=sheet, stems={"background": bg}, log=None)
    assert met["tonal_db"] == {}
    json.dumps({"metrics": met, "problems": probs}, allow_nan=False)


def test_active_class_retains_tonal_measurement_with_silent_class():
    dx = _speech_like_noise()
    met, probs = mixqc.qc_arrays(dx, SR,
                                 stems={"dialogue:narration": dx, "dialogue:silent": np.zeros_like(dx)},
                                 log=None)
    assert set(met["tonal_db"]) == {"narration"}
    assert np.isfinite(met["tonal_db"]["narration"])
    json.dumps({"metrics": met, "problems": probs}, allow_nan=False)


def test_nonfinite_processing_is_still_rejected():
    signal = _speech_like_noise()
    sheet = {"cues": [{"role": "dialogue", "start": 0, "end": 6, "file": signal,
                       "gain_env": "invalid"}],
             "envelopes": {"invalid": {"rate": 100, "values": [float("inf")] * 600}}}
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="nonfinite analysis"):
            mixqc.qc_arrays(signal, SR, cues=sheet, log=None)


@pytest.mark.parametrize("kind", ["mix", "stem", "cue"])
def test_masked_arrays_cannot_hide_out_of_range_samples(kind):
    source = _speech_like_noise()
    hidden = source.astype(np.float64)
    hidden[10] = 1e13
    mask = np.zeros(len(hidden), dtype=bool)
    mask[10] = True
    masked = np.ma.array(hidden, mask=mask)
    with pytest.raises(ValueError, match="masked"):
        if kind == "mix":
            mixqc.qc_arrays(masked, SR, log=None)
        elif kind == "stem":
            mixqc.qc_arrays(source, SR, stems={"dialogue": masked}, log=None)
        else:
            mixqc.qc_arrays(source, SR, cues={"cues": [{"role": "dialogue", "start": 0, "end": 6,
                                                         "file": masked}]}, log=None)


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("field,value", [
    ("true_peak_max", float("nan")), ("true_peak_max", float("inf")),
    ("true_peak_max", -float("inf")), ("mask_ratio_db", float("nan")),
    ("lufs_range", (float("nan"), -14.0)), ("mask_band", (1000.0, float("inf"))),
    ("lra_segment_max", {"*": float("inf")}), ("expected_lufs", float("nan")),
])
def test_nonfinite_thresholds_rejected_before_dsp(field, value, as_object, monkeypatch):
    th = {"lufs_range": None, field: value}
    if as_object:
        th = mixqc.Thresholds(**th)
    source = np.random.default_rng(12).uniform(-2, 2, SR * 4)
    monkeypatch.setattr(mixqc, "analyse", lambda *a, **k: pytest.fail("invalid limits reached DSP"))
    with pytest.raises(ValueError, match=field):
        mixqc.qc_arrays(source, SR, thresholds=th, log=None)


def test_threshold_json_rejects_nonfinite_override_before_audio_read(tmp_path, monkeypatch):
    path = tmp_path / "thresholds.json"
    path.write_text('{"lufs_range": null, "true_peak_max": NaN}')
    monkeypatch.setattr(mixqc, "qc", lambda *a, **k: pytest.fail("invalid limits reached QC"))
    with pytest.raises(ValueError, match="true_peak_max"):
        mixqc.main(["fixture-not-loaded.wav", "--preset", "streaming-video", "--thresholds", str(path)])


def test_explicit_disabled_checks_remain_supported():
    source = np.random.default_rng(12).uniform(-2, 2, SR * 4)
    th = mixqc.Thresholds(lufs_range=None, expected_lufs=None, lra_segment_max={"*": None}, blocking=())
    met, probs = mixqc.qc_arrays(source, SR, thresholds=th, log=None)
    assert met["blocking_failures"] == 0
    assert met["blocking_checks"] == []
    assert any("true peak" in p for p in probs)


def test_plain_ndarray_view_prevents_subclass_reduction_bypass():
    class MisleadingArray(np.ndarray):
        def min(self, *a, **k):
            return 0.0
        def max(self, *a, **k):
            return 0.0
    x = _speech_like_noise().astype(np.float64)
    x[10] = 1e13
    with pytest.raises(ValueError, match="magnitude"):
        mixqc.qc_arrays(x.view(MisleadingArray), SR, log=None)
    ordinary = _speech_like_noise()
    before = ordinary.copy()
    expected, _ = mixqc.qc_arrays(ordinary, SR, log=None)
    actual, _ = mixqc.qc_arrays(ordinary.view(MisleadingArray), SR, log=None)
    expected.pop("runtime_s"); actual.pop("runtime_s")
    assert actual == expected
    np.testing.assert_array_equal(ordinary, before)


@pytest.mark.parametrize("bad", [True, "-1", None, 10**400])
def test_true_peak_requires_finite_numeric_limit(bad):
    with pytest.raises(ValueError, match="true_peak_max"):
        mixqc.Thresholds.from_dict({"true_peak_max": bad})


class _MisreportedDtype(np.ndarray):
    @property
    def dtype(self):
        return np.dtype("float64")


@pytest.mark.parametrize("kind", ["mix", "stem", "cue"])
@pytest.mark.parametrize("dtype", [np.int16, np.complex128])
def test_subclass_cannot_spoof_nonfloating_pcm_dtype(kind, dtype):
    source = _speech_like_noise()
    invalid = np.ones(len(source), dtype=dtype)
    if dtype is np.complex128:
        invalid *= 1 + 2j
    spoofed = invalid.view(_MisreportedDtype)
    with pytest.raises(ValueError, match="floating-point normalized samples"):
        if kind == "mix":
            mixqc.qc_arrays(spoofed, SR, log=None)
        elif kind == "stem":
            mixqc.qc_arrays(source, SR, stems={"dialogue": spoofed}, log=None)
        else:
            mixqc.qc_arrays(source, SR, cues={"cues": [{"role": "dialogue", "start": 0, "end": 6,
                                                         "file": spoofed}]}, log=None)


def test_actual_float_dtype_subclass_still_valid_and_not_mutated():
    source = _speech_like_noise()
    before = source.copy()
    expected, _ = mixqc.qc_arrays(source, SR, log=None)
    actual, _ = mixqc.qc_arrays(source.view(_MisreportedDtype), SR, log=None)
    expected.pop("runtime_s"); actual.pop("runtime_s")
    assert actual == expected
    np.testing.assert_array_equal(source, before)
