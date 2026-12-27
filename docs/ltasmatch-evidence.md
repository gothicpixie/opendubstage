# LTAS CLI: report only measured common-band evidence

`opendubstage ltasmatch REFERENCE SOURCE` remains an offline analysis-only
tool. Both files are decoded to mono at their native sample rates. SoundFile
handles its supported containers; the fallback uses ffprobe's first audio
stream sample rate and maps the same stream in ffmpeg, rather than assuming
48 kHz. The standalone `decode` helper's explicit resampling behavior is
unchanged. The CLI uses float64 arithmetic to avoid overflow when squaring
finite float32 decoded samples; it does not normalize or repair the files.

The CLI selects the longest contiguous run of default 1/3-octave bands whose
complete band edges are strictly below both Nyquists and contain at least one
4096-point FFT bin in **each** input. This retains the existing neighboring-band
smoothing on a contiguous grid. A valid run must include at least two bands in
the 200–6300 Hz level reference range and two candidate EQ centers. EQ centers
must be inside the common measured band edges and below both Nyquists. The
peaking fit and reported modeled response are calculated at the **source's
actual decoded sample rate**, not at an assumed rate. This allows comparisons
at common supported lower or mixed rates without treating missing bands as
numerical-floor observations. The EQ string is for application at the source
rate; applying after a sample-rate change needs a new analysis/fit.

If there are too few frames/bands, nonfinite decoded samples or invalid
measurement/fit values, or no energy above the existing numerical floor
(1e-30 in the summed LTAS accumulator) in the level reference bands, the CLI
returns nonzero without a filter recommendation or JSON report. Silence and
a canceled mono downmix are therefore not treated as a measured shape. An
energy gate without speech contrast retains the existing all-frame fallback;
this remains an energy heuristic, not verification of audible speech. The
provided gain limit and optional protection frequency must be finite and
nonnegative. Strict JSON never emits NaN or Infinity.

JSON retains `eq`, `gains_db`, `before` and `after`, and adds
`centers_hz` (the ordered centers corresponding to the deviation arrays),
`reference_sample_rate_hz` and `source_sample_rate_hz`. The gain map contains
only eligible EQ centers. At normal fully supported 48 kHz, the full prior
band/center sets remain available. The library-level explicit measurement/fit
APIs and defaults are unchanged.

These restrictions establish valid measurement support, not a proof of
perceptual improvement, speaker identity, true peak, source rights or
appropriate creative decisions. This tool still reads complete decoded
signals into memory and emits a proposed filter rather than rendering audio.
Normal verification uses only invented noise and silence.
