# `opendubstage qc` thresholds and cue-sheet schema

## Cue-sheet format (times in seconds on the programme timeline)

```json
{"duration": 3600.0,
 "cues": [{"id": "n1", "role": "dialogue", "class": "narration",
           "start": 12.0, "end": 40.5, "fade_in": 0.1, "fade_out": 0.3,
           "file": "cue.wav", "file_offset": 0.0, "gain_env": "duck",
           "speech_active": [[12.4, 18.0]], "natural_end": false}],
 "envelopes": {"duck": {"rate": 100, "values": [], "db": false}},
 "stems": {"dialogue": "dx.wav", "background": "bg.wav"},
 "segments": [{"start": 0, "end": 600, "type": "narrated"}],
 "scenes": [0.0, 600.0]}
```

`role` ∈ dialogue | music | ambience | effects. `class` is the dialogue voice class (narration,
host, actuality, bridge, live…). `speech_active` is derived from `file` when absent. `stems`
are full-length files aligned with the mix (used for masking and tonal checks). `scenes` are
boundaries where level jumps are allowed.

## `Thresholds` defaults (with sources)

| Field | Default | Source |
|---|---|---|
| `lra_programme` | (4.0, 18.0) LU | [NFLX] near-field range; [3343] LRA is descriptive |
| `lra_segment_max` | {"*": 15.0}; set narrated ≤ 10 (strict ≤ 7), live ≤ 15 | [NFLX] dialogue ≤ 7; [AUPH] talk ≈ 5 |
| `jump_lu` | 5.0 | [JND] ~1 LU; [A85] ±2 LU tolerance → > 2× is audible |
| `jump_window_s` / `jump_speech_s` / `jump_max_gap_s` / `jump_scene_s` / `jump_floor_lufs` | 0.4 / 1.5 / 1.5 / 2.0 / −45 | [3341] momentary; practice |
| `mask_band` | (1000, 4000) Hz | [SHIR] consonant cues |
| `mask_ratio_db` | −10.0 (strict −14 in 1.2–4.8 kHz) | [TORC] |
| `mask_min_s` / `mask_smooth_s` | 3.0 / 1.0 | sustained stretches only |
| `click_ratio` / `click_win_ms` / `click_ref_ms` / `click_min_dbfs` | 8.0 / 5 / 50 / −60 | practice; only edges with fades < 50 ms can click |
| `hard_stop_fade_s` / `hard_stop_end_s` / `hard_stop_tail_db` | 1.5 / 0.5 / −30 | [BYERS]; practice |
| `dead_air_dbfs` / `dead_air_s` / `dead_air_edge_s` | −60 / 3.0 / 5.0 (strict −50 / 2.0) | `silencedetect` convention; practice |
| `tonal_band` / `tonal_dev_db` | (1000, 4000) / 4.0 | a 4 dB presence difference reads as a different voice |
| `lufs_range` | (−26, −22) for a −24 programme; set wider (−27…−16) when anchoring on dialogue and reporting the programme | [PRSS] [A85] |
| `true_peak_max` | −2.0 dBTP | [PRSS] [NFLX]; R128/TD1004 allow −1 but lossy codecs overshoot |
| `expected_lufs` / `expected_tol` | None / 0.5 | cross-check against the mixer's own report |
| `blocking` | ("loudness", "dead_air", "click", "masking") | tune per programme |

Source keys: [R128] EBU R 128 · [3341]/[3342]/[3343] EBU Tech · [1770] ITU-R BS.1770-4 ·
[A85] ATSC A/85 · [NFLX] Netflix v1.5 · [TD1004] AES TD1004.1.15-10 · [TORC] Torcoli et al.
AES 146 (2019) · [SHIR] Shirley & Kendrick (BBC R&D / Salford) · [JND] loudness JND · [PRSS]
PRSS spec · [AUPH] Auphonic 2019 · [BYERS] NPR Training checklist 2018.

## Named delivery presets

`Thresholds.preset("public-radio")` is the existing default (-24 ±2 LUFS programme integrated, -2 dBTP).
`Thresholds.preset("streaming-video")` targets -16 ±2 LUFS programme integrated and ≤ -1 dBTP.
The latter uses the upper end of the AES TD1004 streaming range (-16 to -20 LUFS) and its
-1 dBTP recommendation; ±2 LU is a local QC tolerance, not a platform requirement.
Neither preset certifies a specific distributor, EBU R128, or ATSC A/85 compliance.
Dialogue-anchored measurements and mastering remain separate from the programme-integrated meter;
the preset does not change LRA, speech/masking checks or the blocking/advisory split.
For very short clips under 400 ms the existing integrated meter cannot produce a gated block;
its -70 LUFS fallback is not a valid measurement. True peak is the existing 4x oversampled
estimate, not a guarantee of encoded-file peak compliance.

```sh
opendubstage qc mix.wav --preset streaming-video --json qc.json
```

An optional `--thresholds T.json` overrides only the fields provided in the selected preset.
All numeric limits (including ranges and per-segment values) must be finite, whether supplied by JSON,
a Python dictionary or a `Thresholds` object. The documented explicit skips (`lufs_range=None`,
`expected_lufs=None`, a per-segment LRA limit of `None`, and custom `blocking`) remain available;
NaN/Infinity cannot silently disable a comparison.
For in-process QC, use `from opendubstage.qc import qc_arrays, Thresholds` and call
`qc_arrays(mix, sample_rate, stems={"dialogue": dx, "background": bg}, thresholds=Thresholds.preset("streaming-video"))`.
Use finite floating-point normalized PCM, mono `(frames,)` or frames-first `(frames, 1 or 2)`;
values outside ±1 (up to a conservative supported magnitude of 1e12, +240 dBFS) are
retained for clipping checks, not silently normalized. Larger or nonfinite samples are rejected
for both file and array input before DSP. Masked arrays are unsupported: supply explicit PCM,
not hidden values; ordinary ndarray subclasses are read as plain array views so validation and DSP see
the same samples. Nonfinite analysis/report metrics also fail rather than being delivered as valid JSON. The default 1–4 kHz analysis bands require a sample rate
strictly above 8 kHz; a lower sample rate needs explicit narrower bands and must still support
K-weighting. All array stems
and array-valued cue `file` entries use the supplied integer sample rate in Hz; file stems
and cue renders may also be used at the same rate. No temporary WAVs are needed.

## Checks (in the order they run)

1. `loudness`: integrated (BS.1770-4 gating) and true peak (4× oversampling); optional cross-check with another meter.
2. `lra`: programme and per segment type (Tech 3342: short-term, −70 absolute / −20 relative gates, 95th − 10th percentile).
3. `dead_air`: sample peak below the floor for longer than allowed; head and tail exempt.
4. `jump`: momentary max within 1.5 s each side of a voice-to-voice edit; scenes exempt.
5. `masking`: background (music + ambience) vs dialogue energy in the band while speech is active, median-smoothed over 1 s, speech pauses ≤ 1 s bridged; needs stems or per-cue renders.
6. `tonal`: presence-band share per dialogue class vs the mean of the classes. Exact-zero frames do not infer speech; a class with no measurable full-band or presence-band energy (including explicitly annotated silent or muted dialogue) has no tonal entry, not a fabricated dB value. Invalid nonfinite analysis still fails.
7. `click`: max |x[n] − x[n−1]| within ±5 ms of a cue edge vs the RMS of the difference over ±50 ms.
8. `hard_stop`: non-dialogue cues whose rendered tail is still within 30 dB of the cue's median level at a fade shorter than 1.5 s.

Each problem is `"[check] H:MM:SS message"`; `metrics["events"]` holds the same findings as
structured records. The mix is read in blocks, so programme length is not limited by RAM
(a 190-minute mix ran in ~2 minutes in practice).

## Mastering chain that satisfies the gate

```
measure dialogue-gated loudness on DX + LIVE-speech  (ebur128=peak=true:dualmono=true)
→ one linear gain to −24 LUFS
→ alimiter=limit=0.74:attack=5:release=50:level=false:latency=true   (−2.6 dBFS sample ≈ ≤ −2.3 dBTP)
→ 24-bit WAV; encode; re-measure true peak on the encoded file (≤ −2 dBTP)
```

No `loudnorm`, no `dynaudnorm` on the bus. LRA is reported, not clamped.

## Cross-checking a model reviewer against the gate

Match each of the model's timestamped notes to the nearest problem of the same kind within
±15 s; print a caught / missed table per complaint kind (dead_air, masking, level, edge,
tone). The misses tell you which human or model listens must stay in the gate.
