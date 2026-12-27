"""Version 1 local-only listening-trial metadata, not a listener or renderer.

All spans are half-open integer audio frames relative to the source start;
channels are zero-based. Duration is exactly frames/sample_rate_hz seconds.
The caller supplies the source digest, source metadata and listener registry independently
of the untrusted manifest. Neither a matching digest nor a declared listener
capability proves a recording was heard. See docs/listening-contract.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "opendubstage.listening.trial/1"
MODALITIES = ("audio", "transcript", "visual", "metric")
DIMENSIONS = ("intelligibility", "naturalness", "emotional_fit", "sonic_continuity", "technical_compliance")
METRIC_UNITS = {"true_peak": "dBTP", "integrated_loudness": "LUFS", "loudness_range": "LU", "sample_peak": "dBFS"}
# Recognition only, not an execution registry. #18 will compile bounds and
# prerequisites. V1 spectral repair carries no free-form DSP parameters.
OPERATIONS = ("noop", "spectral_repair")
IDENTITY = ("frames", "sample_rate_hz", "channels", "timeline_start_frame")
SOURCE_FIELDS = IDENTITY + ("sha256", "lineage_sha256", "consent", "permitted_spans", "protected_spans")
MAX_INT = (1 << 53) - 1  # exactly interoperable with JSON/IEEE754 consumers
MAX_BYTES = 1 << 20  # metadata only; never embed media


@dataclass(frozen=True)
class ValidatedManifest:
    """Immutable canonical snapshot; retrieval returns a new decoded copy."""

    canonical: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self.canonical)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _object(value: Any, fields: tuple[str, ...], label: str) -> dict:
    _require(type(value) is dict and set(value) == set(fields), f"invalid {label} fields")
    return value


def _list(value: Any, label: str) -> list:
    _require(type(value) is list, f"invalid {label} list")
    return value


def _integer(value: Any, low: int, high: int, label: str) -> None:
    _require(type(value) is int and low <= value <= high, f"invalid {label} integer")


def _number(value: Any, label: str) -> None:
    _require(type(value) in (int, float), f"invalid {label} number")
    if type(value) is int:
        _integer(value, -MAX_INT, MAX_INT, label)
    else:
        _require(math.isfinite(value), f"nonfinite {label}")


def _enum(value: Any, options: tuple[str, ...], label: str) -> None:
    _require(type(value) is str and value in options, f"invalid {label}")


def _digest(value: Any, label: str) -> None:
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, f"invalid {label} digest")


def _token(value: Any, label: str) -> None:
    _require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value) is not None,
             f"invalid {label} token")


def _text(value: Any, label: str) -> None:
    _require(type(value) is str and 0 < len(value.strip()) <= 2048 and len(value) <= 2048,
             f"invalid {label} text")
    # Reject lone surrogates and control characters other than plain whitespace.
    _require(not any(0xD800 <= ord(c) <= 0xDFFF or (ord(c) < 32 and c not in "\t\n\r") for c in value),
             f"invalid {label} characters")


def _span(value: Any, frames: int) -> tuple[int, int]:
    _require(type(value) is list and len(value) == 2, "invalid frame span")
    start, end = value
    _integer(start, 0, frames, "span start")
    _integer(end, 0, frames, "span end")
    _require(start < end, "empty or reversed frame span")
    return start, end


def _spans(value: Any, frames: int) -> list[tuple[int, int]]:
    spans = [_span(span, frames) for span in _list(value, "spans")]
    _require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "unsorted or overlapping spans")
    return spans


def _covers(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _identity(value: dict) -> None:
    _integer(value["frames"], 1, MAX_INT, "frames")
    _integer(value["sample_rate_hz"], 1, MAX_INT, "sample rate")
    _integer(value["channels"], 1, 2, "channels")
    _integer(value["timeline_start_frame"], 0, MAX_INT - value["frames"], "timeline start")


def _listener(identifier: Any, version: Any, registry: Mapping[str, Any], *,
              modality: str | None = None, human: bool = False) -> dict:
    _token(identifier, "listener ID")
    _token(version, "listener version")
    _require(identifier in registry, "listener not in independent registry")
    entry = _object(registry[identifier], ("version", "kind", "modalities"), "listener registry entry")
    _token(entry["version"], "registered version")
    _require(entry["version"] == version, "listener version mismatch")
    _enum(entry["kind"], ("human", "model", "mock", "measurement"), "listener kind")
    modalities = _list(entry["modalities"], "registered modalities")
    for item in modalities:
        _enum(item, MODALITIES, "registered modality")
    _require(len(set(modalities)) == len(modalities), "duplicate registered modality")
    _require(modality is None or modality in modalities, "unregistered listener modality")
    _require(not human or entry["kind"] == "human", "human reviewer required")
    return entry


def _source(value: Any, expected_digest: str) -> dict:
    source = _object(value, SOURCE_FIELDS, "source")
    _identity(source)
    _digest(source["sha256"], "source")
    _digest(source["lineage_sha256"], "source lineage")
    _require(source["sha256"] == expected_digest, "source digest mismatch")
    _enum(source["consent"], ("local_only",), "consent")
    _spans(source["permitted_spans"], source["frames"])
    _spans(source["protected_spans"], source["frames"])
    return source


def validate_manifest(data: dict[str, Any], *, expected_source_sha256: str,
                      expected_source: dict[str, Any],
                      trusted_listeners: Mapping[str, Any]) -> ValidatedManifest:
    """Validate metadata against independent local context; no I/O or execution.

    The source context and registry are caller-supplied trust boundaries, not
    proof of authentic perception, permission or human identity. Callers must
    independently establish byte identity, clock, lineage, consent and scope,
    and listener provenance. Never construct either context from untrusted
    manifest or provider assertions. This contract does not authorize a render or acceptance.
    """
    root = _object(data, ("schema", "source", "candidate", "brief", "observations", "plan", "qc",
                          "ratings", "decision"), "trial")
    _enum(root["schema"], (SCHEMA,), "schema version")
    _digest(expected_source_sha256, "expected source")
    trusted_source = _source(expected_source, expected_source_sha256)
    source = _source(root["source"], expected_source_sha256)
    _require(source == trusted_source, "source metadata mismatch")
    frames = source["frames"]
    permitted = _spans(source["permitted_spans"], frames)
    protected = _spans(source["protected_spans"], frames)
    candidate = root["candidate"]
    if candidate is not None:
        _object(candidate, IDENTITY + ("sha256", "source_sha256"), "candidate")
        _identity(candidate)
        _digest(candidate["sha256"], "candidate")
        _require(candidate["source_sha256"] == source["sha256"], "candidate lineage mismatch")
        _require(all(source[key] == candidate[key] for key in IDENTITY), "candidate timeline/layout mismatch")
        _require(candidate["sha256"] != source["sha256"], "candidate identical to source; use no-op")
    brief = _object(root["brief"], ("dialogue", "music", "ambience", "continuity", "performance"), "brief")
    for key in brief:
        _text(brief[key], "brief")
    observations = {}
    for raw in _list(root["observations"], "observations"):
        obs = _object(raw, ("id", "source_sha256", "span", "channel_indices", "evidence", "status", "claim",
                            "confidence", "listener_id", "listener_version", "listener_kind"), "observation")
        _token(obs["id"], "observation id")
        _require(obs["id"] not in observations, "duplicate observation ID")
        _require(obs["source_sha256"] == source["sha256"], "observation digest mismatch")
        span = _span(obs["span"], frames)
        _require(any(_covers(p, span) for p in permitted), "observation outside permitted spans")
        _enum(obs["evidence"], MODALITIES, "evidence modality")
        channels = _list(obs["channel_indices"], "channel indices")
        for ch in channels:
            _integer(ch, 0, source["channels"] - 1, "channel index")
        _require(channels == sorted(set(channels)), "unsorted or duplicate channels")
        _require(bool(channels) == (obs["evidence"] == "audio"), "audio channels required only for audio evidence")
        _enum(obs["status"], ("observed", "unknown", "abstain"), "observation status")
        entry = _listener(obs["listener_id"], obs["listener_version"], trusted_listeners, modality=obs["evidence"])
        _require(obs["listener_kind"] == entry["kind"], "listener kind mismatch")
        if obs["status"] == "observed":
            _text(obs["claim"], "claim")
            _number(obs["confidence"], "confidence")
            _require(0 <= obs["confidence"] <= 1, "confidence outside [0,1]")
        else:
            _require(obs["claim"] is None and obs["confidence"] is None, "unknown/abstain cannot assert evidence")
        observations[obs["id"]] = obs
    plan = _object(root["plan"], ("operation", "span", "params", "observation_ids", "rationale"), "plan")
    _enum(plan["operation"], OPERATIONS, "operation")
    _object(plan["params"], (), "operation parameters")
    _text(plan["rationale"], "plan rationale")
    refs = _list(plan["observation_ids"], "observation IDs")
    for ref in refs:
        _token(ref, "observation reference")
        _require(ref in observations, "missing observation reference")
    _require(len(set(refs)) == len(refs), "duplicate observation reference")
    if plan["operation"] == "noop":
        _require(plan["span"] is None and candidate is None, "no-op cannot contain edit span or candidate")
    else:
        span = _span(plan["span"], frames)
        _require(any(_covers(p, span) for p in permitted), "edit outside permitted spans")
        _require(not any(span[0] < p[1] and p[0] < span[1] for p in protected), "edit overlaps protected span")
        _require(any(observations[r]["status"] == "observed" and observations[r]["evidence"] == "audio"
                     and _covers(tuple(observations[r]["span"]), span) for r in refs), "missing scoped audio evidence")
    qc = _list(root["qc"], "QC")
    measures = set()
    for raw in qc:
        measure = _object(raw, ("candidate_sha256", "metric", "unit", "value", "status", "tool_id", "tool_version"), "QC measurement")
        _require(candidate is not None and measure["candidate_sha256"] == candidate["sha256"], "QC candidate mismatch")
        tool = _listener(measure["tool_id"], measure["tool_version"], trusted_listeners, modality="metric")
        _require(tool["kind"] == "measurement", "QC requires registered measurement tool")
        _enum(measure["metric"], tuple(METRIC_UNITS), "QC metric")
        _require(measure["metric"] not in measures, "duplicate QC metric")
        measures.add(measure["metric"])
        _require(measure["unit"] == METRIC_UNITS[measure["metric"]], "QC unit mismatch")
        _enum(measure["status"], ("pass", "fail", "unknown"), "QC status")
        if measure["status"] == "unknown":
            _require(measure["value"] is None, "unknown QC cannot assert value")
        else:
            _number(measure["value"], "QC value")
    ratings = _list(root["ratings"], "ratings")
    seen_ratings = set()
    for raw in ratings:
        rating = _object(raw, ("candidate_sha256", "listener_id", "listener_version", "listener_kind", "dimension", "outcome"), "rating")
        _require(candidate is not None and rating["candidate_sha256"] == candidate["sha256"], "rating candidate mismatch")
        entry = _listener(rating["listener_id"], rating["listener_version"], trusted_listeners, modality="audio")
        _require(rating["listener_kind"] == entry["kind"], "rating listener kind mismatch")
        _require(entry["kind"] in ("human", "model"), "rating requires non-mock human or model provenance")
        _require(not any(observation["listener_id"] == rating["listener_id"] for observation in observations.values()),
                 "observer cannot also rate own proposal")
        _enum(rating["dimension"], DIMENSIONS, "rating dimension")
        _enum(rating["outcome"], ("better", "tie", "worse", "abstain", "unknown"), "rating outcome")
        key = (rating["listener_id"], rating["dimension"])
        _require(key not in seen_ratings, "duplicate rating")
        seen_ratings.add(key)
    decision = _object(root["decision"], ("choice", "reviewer_id", "reviewer_version", "reason"), "human decision")
    _enum(decision["choice"], ("undecided", "keep_source", "accept_candidate", "reject_candidate"), "decision choice")
    _text(decision["reason"], "decision reason")
    if decision["choice"] == "undecided":
        _require(decision["reviewer_id"] is None and decision["reviewer_version"] is None, "undecided has no reviewer")
    else:
        _listener(decision["reviewer_id"], decision["reviewer_version"], trusted_listeners, human=True)
    if decision["choice"] in ("accept_candidate", "reject_candidate"):
        _require(candidate is not None, "decision requires candidate")
    if decision["choice"] == "accept_candidate":
        _require(bool(qc) and all(q["status"] == "pass" for q in qc), "missing or failed QC blocks acceptance")
        # Full perceptual acceptance and threshold/comparator policy belong to #20.
        # V1 stores keep/reject/undecided only; accepting needs a later schema.
        _require(False, "candidate acceptance unsupported by schema v1")
    canonical = json.dumps(root, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    _require(len(canonical) <= MAX_BYTES, "metadata too large")
    return ValidatedManifest(canonical)


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("invalid JSON constant")


def _load(path: Path) -> Any:
    with path.open("rb") as file:
        content = file.read(MAX_BYTES + 1)
    _require(len(content) <= MAX_BYTES, "metadata too large")
    return json.loads(content.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate local-only listening trial metadata (no audio or provider calls)")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--source-sha256", required=True, help="independently verified source digest")
    parser.add_argument("--expected-source", required=True, type=Path, help="independently established source metadata JSON")
    parser.add_argument("--trusted-listeners", required=True, type=Path, help="independent local listener registry JSON")
    args = parser.parse_args(argv)
    try:
        listeners = _load(args.trusted_listeners)
        _require(type(listeners) is dict, "invalid listener registry")
        receipt = validate_manifest(_load(args.manifest), expected_source_sha256=args.source_sha256,
                                    expected_source=_load(args.expected_source), trusted_listeners=listeners)
    except (OSError, ValueError, TypeError, RecursionError):
        # Do not echo user-supplied text, paths, or tokens into logs.
        print("listening-check: invalid or unreadable metadata", file=sys.stderr)
        return 2
    print(json.dumps({"schema": SCHEMA, "manifest_sha256": receipt.sha256}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
