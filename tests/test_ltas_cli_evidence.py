"""Synthetic nonmusical noise and silence: LTAS CLI evidence validity only."""
import json

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import lfilter

from opendubstage.cli import main
from opendubstage.match import ltasmatch as C


def wave(path, x, sr):
    sf.write(path, np.asarray(x, np.float32), sr, subtype="FLOAT")
    return str(path)


def noise(sr, seed=2):
    return np.random.default_rng(seed).normal(0, .03, max(8192, sr)).astype(np.float32)


def run(ref, src, capsys, *flags):
    assert main(["ltasmatch", ref, src, "--json", "--all-frames", *flags]) == 0
    out = capsys.readouterr().out
    return json.loads(out, parse_constant=lambda value: pytest.fail(f"nonfinite JSON: {value}"))


@pytest.mark.parametrize("which", ["reference", "source"])
@pytest.mark.parametrize("all_frames", [False, True])
def test_refuses_silence_without_filter_or_json(tmp_path, capsys, which, all_frames):
    sr = 8000
    x = noise(sr)
    ref = wave(tmp_path / "ref.wav", np.zeros_like(x) if which == "reference" else x, sr)
    src = wave(tmp_path / "src.wav", np.zeros_like(x) if which == "source" else x, sr)
    with pytest.raises(SystemExit, match="no measurable.*energy"):
        main(["ltasmatch", ref, src, "--json", *(["--all-frames"] if all_frames else [])])
    assert not capsys.readouterr().out


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_refuses_nonfinite_decoded_signal(tmp_path, capsys, value):
    sr = 48000
    x = noise(sr)
    ref = wave(tmp_path / "ref.wav", x, sr)
    x[100] = value
    src = wave(tmp_path / "src.wav", x, sr)
    with pytest.raises(SystemExit, match="nonfinite"):
        main(["ltasmatch", ref, src, "--json", "--all-frames"])
    assert not capsys.readouterr().out


@pytest.mark.parametrize("sr", [8000, 16000, 32000, 48000, 96000])
def test_level_scaled_identical_noise_uses_only_real_bands(tmp_path, capsys, sr):
    x = noise(sr)
    ref = wave(tmp_path / "ref.wav", x, sr)
    src = wave(tmp_path / "src.wav", x * .25, sr)
    result = run(ref, src, capsys)
    centers = result["centers_hz"]
    lo, hi = C.band_edges(centers)
    bins = np.fft.rfftfreq(4096, 1 / sr)
    assert all(h < sr / 2 and np.any((bins >= l) & (bins < h)) for l, h in zip(lo, hi))
    indices = [C.THIRD_OCTAVE.index(c) for c in centers]
    assert np.all(np.diff(indices) == 1)
    assert result["reference_sample_rate_hz"] == result["source_sample_rate_hz"] == sr
    assert len(result["before"]["dev_db"]) == len(centers) == len(result["after"]["dev_db"])
    assert all(lo[0] <= float(f) <= hi[-1] and float(f) < sr / 2 for f in result["gains_db"])
    assert result["before"]["max_abs_dev_db"] < .05
    assert result["eq"] == "anull"
    if sr == 48000:
        assert centers == list(C.THIRD_OCTAVE)
        assert list(map(int, result["gains_db"])) == list(C.OCTAVE_EQ)


@pytest.mark.parametrize("source_sr,reference_sr", [(16000, 48000), (48000, 16000)])
def test_mixed_rates_model_at_actual_source_rate(tmp_path, capsys, source_sr, reference_sr):
    x = noise(source_sr)
    b, a = C.peq_coeffs(2100, -5., 1.4, source_sr)
    colored = lfilter(b, a, x)
    ref = wave(tmp_path / "ref.wav", noise(reference_sr, seed=3), reference_sr)
    src = wave(tmp_path / "src.wav", colored, source_sr)
    result = run(ref, src, capsys, "--half-octave")
    centers = result["centers_hz"]
    assert result["source_sample_rate_hz"] == source_sr
    assert result["reference_sample_rate_hz"] == reference_sr
    lo, hi = C.band_edges(centers)
    common_nyquist = min(source_sr, reference_sr) / 2
    assert hi[-1] < common_nyquist
    eqf = list(map(float, result["gains_db"]))
    assert all(lo[0] <= f <= hi[-1] and f < common_nyquist for f in eqf)
    g = list(result["gains_db"].values())
    # Model-reported after deviation must use the actual source filter rate.
    before_samples, _ = sf.read(src, dtype="float32")
    ref_samples, _ = sf.read(ref, dtype="float32")
    before = C.to_db(C.ltas_power(before_samples.astype(float), source_sr, centers=centers)[0], centers=centers)
    target = C.to_db(C.ltas_power(ref_samples.astype(float), reference_sr, centers=centers)[0], centers=centers)
    after = C.deviation(before + C.eq_band_response(g, eqf, centers=centers, sr=source_sr), target, centers=centers)
    assert result["after"] == after
    assert all(np.isfinite(g))


def test_insufficient_common_bands_are_rejected(tmp_path, capsys):
    ref = wave(tmp_path / "ref.wav", noise(200), 200)
    src = wave(tmp_path / "src.wav", noise(48000), 48000)
    with pytest.raises(SystemExit, match="insufficient common"):
        main(["ltasmatch", ref, src, "--json"])
    assert not capsys.readouterr().out


@pytest.mark.parametrize("flag,value", [("--gmax", "nan"), ("--gmax", "inf"), ("--gmax", "-1"), ("--protect-below", "nan")])
def test_invalid_finite_gain_controls_fail_closed(tmp_path, capsys, flag, value):
    ref = wave(tmp_path / "ref.wav", noise(8000), 8000)
    src = wave(tmp_path / "src.wav", noise(8000), 8000)
    with pytest.raises(SystemExit, match="finite.*nonnegative"):
        main(["ltasmatch", ref, src, "--json", flag, value])
    assert not capsys.readouterr().out


def test_finite_float32_extremes_use_safe_analysis_precision(tmp_path, capsys):
    sr = 8000
    x = noise(sr) * 1e37
    ref = wave(tmp_path / "ref.wav", x, sr)
    src = wave(tmp_path / "src.wav", x * .25, sr)
    result = run(ref, src, capsys)
    assert result["eq"] == "anull"
    assert result["before"]["max_abs_dev_db"] < .05


def test_ffmpeg_fallback_preserves_native_rate(tmp_path, capsys):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe unavailable")
    sr = 16000
    wav = wave(tmp_path / "noise.wav", noise(sr), sr)
    encoded = str(tmp_path / "noise.m4a")
    subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-c:a", "aac", "-ar", str(sr), encoded], check=True)
    _, decoded_sr = C._mono(encoded)
    assert decoded_sr == sr
    result = run(wav, encoded, capsys)
    assert result["source_sample_rate_hz"] == sr
    assert C.band_edges(result["centers_hz"])[1][-1] < sr / 2
