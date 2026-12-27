# Local listening trial metadata (experimental v1)

The quality-learning loop begins with a metadata contract, not a model, DSP
pipeline or quality claim. `opendubstage.listening.validate_manifest()` and
`opendubstage listening-check` validate a strict JSON record against independent
local context. They do not read recordings, infer audible events, call a provider,
render, apply edits, or promote a candidate. No new dependencies.

## Schema and units

The complete synthetic example is [`trial-v1.json`](../tests/fixtures/listening/trial-v1.json).
Keys are exact and required, including explicit nulls. Unknown keys and schema
versions are rejected; v1 cannot silently interpret a future version. SHA-256
digests are lowercase 64-digit hex. IDs and versions are short opaque ASCII
tokens; never use actual names or paths. All frame indices are integers in the
exact JSON interoperable range (0–2^53−1); spans are half-open `[start,end)`
relative to the source, not floating seconds. Samples in one frame share a time
position across channels. Duration is exactly `frames / sample_rate_hz` seconds;
`timeline_start_frame` is an absolute offset in the same sample timebase. Frame
count, positive integer Hz, mono/stereo channel count, and timeline start must
match a derivative. These declarations do not independently verify real file
metadata, BWF chunks or picture sync; future renderer checks must do so.

| Record | Required information and constraints |
| --- | --- |
| `source` | Actual byte `sha256` pinned separately by the caller; exact source identity, lineage, consent and scope also matched to independently established source metadata; `consent: local_only`; sorted nonoverlapping `permitted_spans` and `protected_spans`. Empty permitted list permits no observation/edit. Protected regions may intersect permitted listening spans but not proposed edits. |
| `candidate` | Null until a derivative exists; otherwise distinct byte hash, exact parent `source_sha256`, and matching timeline identity. A byte-identical candidate is the source/no-op. |
| `brief` | Bounded text for dialogue, music, ambience, continuity and performance intent. |
| `observations` | Unique ID, source digest, permitted frame span, sorted zero-based audio channel indices (`[]` for other modalities), evidence `audio`, `transcript`, `visual` or `metric`, listener ID/version/kind, status `observed`, `unknown` or `abstain`. Observed requires nonempty claim and finite confidence 0–1. Unknown/abstain must have null claim and confidence. Context windows can overlap. |
| `plan` | Recognizes only `noop` and `spectral_repair` as descriptive operation IDs. No-op has no edit span/candidate; repair must be enclosed by permitted span, disjoint from protected regions, with referenced observed audio evidence covering the scope. Empty parameter object only; executable commands and model-supplied code explicitly unsupported. The subsequent compiler (#18) defines actual bounded parameters and prerequisites. |
| `qc` | Candidate digest, unique metric with fixed unit (`true_peak` dBTP, `integrated_loudness` LUFS, `loudness_range` LU, `sample_peak` dBFS), independent measurement tool ID/version, status `pass`, `fail` or `unknown`; finite value required for pass/fail, null for unknown. These are reported values, not thresholds inferred or verified by the contract. Absent metrics are missing, not passing. |
| `ratings` | Candidate digest, independent listener ID/version/kind (`human` or `model`, never `mock` as genuine rating), distinct dimensions `intelligibility`, `naturalness`, `emotional_fit`, `sonic_continuity`, `technical_compliance`; outcomes `better`, `tie`, `worse`, `abstain`, `unknown`. No duplicate listener/dimension or observer self-rating; no averages or promotion. |
| `decision` | `undecided` with null reviewer identity/version, or explicit `keep_source` / `reject_candidate` with registered human reviewer and reason. `accept_candidate` is recognized but **always rejected in v1**: render safety and independent A/B gates (#19, #20) are not available yet. A receipt is not permission to edit. |

## Trust, canonical serialization and privacy

Supply the source SHA-256 from independently verified bytes, a separate trusted
source-context JSON object (exactly the nine fields of `source`, including
`sha256`, `lineage_sha256`, `frames`, `sample_rate_hz`, `channels`,
`timeline_start_frame`, `consent`, `permitted_spans`, `protected_spans`), and an independent
local listener registry mapping opaque ID to `version`, `kind` (`human`, `model`,
`mock`, `measurement`) and declared `modalities` list. The manifest is untrusted; its source metadata must be exactly equal to the
separate trusted source object and both hashes must match the independently
pinned byte digest. Strict validation of both objects prevents type coercion.
Do not extract expected metadata from the manifest: a separate file alone
does not establish provenance or permission. Obtain clock, lineage, consent
and frame-region scope from independently verified local records. Missing or
unknown consent/scope is not an authorization. The manifest's listener kind,
ID, version and modality must match the independent registry. The
registry itself is a trust input, not verified identity or a capability probe.
Never construct it from provider self-attestation. In particular, a transcript
or picture observation cannot substitute for audio evidence, and a mock transport
observation is explicitly marked mock, not real listening. The golden example's
human and measurement entries represent invented metadata, not actual judgments.

For locally saved records, a successful validation returns immutable canonical
ASCII JSON bytes (UTF-8 compatible, sorted object keys, compact separators,
Python JSON number spelling, nonfinite values forbidden), with the SHA-256 of
those bytes. Object key order is irrelevant; list order and numeric spelling
within the validated Python types are meaningful. `to_dict()` returns a fresh
copy. The CLI rejects duplicate keys and malformed UTF-8, bounds each metadata
input to 1 MiB, and emits only schema version and manifest hash. It neither
rewrites input nor saves anything. The canonical hash detects changes relative
to a separately retained digest; it is not a signature, proof of chronology or
immutable history store. #21 adds append-only ingestion and corrections with
provenance. Retain exact canonical bytes with independently established source context and a recorded trusted registry version
locally; do not reinterpret an existing record under changed context. Explicit
migration to later schemas must produce a distinct digest and retain ancestry.

Do not embed raw audio, image data, transcripts, credentials, sensitive names or
production paths in reports. Brief/claim/reason fields may contain private
information and cannot be reliably scrubbed by a structural schema. Keep full
records and registry outside Git, restrict filesystem access, redact text and
replace identifiers/digests as needed before sharing; a redacted record is a new
record, not the original receipt. `local_only` is the only accepted consent in
v1. It does not grant rights or enable uploads; actual permission is independent.
An external adapter needs explicit separately scoped opt-in (provider, exact
recording, windows, purpose, cost and retention) and a later schema; there is no
paid fallback or implicit transmission.

## Offline use

```python
from opendubstage.listening import validate_manifest

# Explicitly invented fixture metadata; NOT a real listening result.
import json
from pathlib import Path
fixture = json.loads(Path("tests/fixtures/listening/trial-v1.json").read_text())
registry = {
    "mock-listener": {"version": "1", "kind": "mock", "modalities": ["audio"]},
    "human-reviewer": {"version": "1", "kind": "human", "modalities": ["audio"]},
    "mock-meter": {"version": "1", "kind": "measurement", "modalities": ["metric"]},
}
import hashlib
source_hash = hashlib.sha256(b"synthetic source identity").hexdigest()
# Independent invented source context; do not derive this from a trial.
expected_source = {
    "sha256": source_hash, "lineage_sha256": source_hash,
    "frames": 96000, "sample_rate_hz": 48000, "channels": 2,
    "timeline_start_frame": 0, "consent": "local_only",
    "permitted_spans": [[1000, 96000]], "protected_spans": [[0, 1500]],
}
receipt = validate_manifest(fixture, expected_source_sha256=source_hash,
                            expected_source=expected_source, trusted_listeners=registry)
print(receipt.sha256)
```

For a locally provided manifest and independently established source-context and registry JSON:

```sh
opendubstage listening-check trial.json --source-sha256 "$SOURCE_SHA256" --expected-source source.json --trusted-listeners listeners.json
```

Exit 0 validates metadata only; exit 2 rejects invalid/unreadable metadata. No
provider or media is required for CI, no permissions are granted, and no actual
perception, DSP safety, approval, or quality gain is established by these tests.
