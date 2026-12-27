"""Synthetic metadata only; no provider, media, or perception claims."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from opendubstage.cli import main

MANIFEST = Path(__file__).parent / "fixtures/listening/trial-v1.json"
SOURCE = hashlib.sha256(b"synthetic source identity").hexdigest()
CANDIDATE = hashlib.sha256(b"synthetic candidate identity").hexdigest()
TRUST = {"mock-listener": {"version": "1", "kind": "mock", "modalities": ["audio"]},
         "human-reviewer": {"version": "1", "kind": "human", "modalities": ["audio"]},
         "mock-meter": {"version": "1", "kind": "measurement", "modalities": ["metric"]}}


TRUSTED_SOURCE = {"sha256": SOURCE, "lineage_sha256": SOURCE, "frames": 96000,
                  "sample_rate_hz": 48000, "channels": 2, "timeline_start_frame": 0,
                  "consent": "local_only", "permitted_spans": [[1000, 96000]],
                  "protected_spans": [[0, 1500]]}


def example():
    return json.loads(MANIFEST.read_text())


def validate(data, trust=TRUST, expected_source=TRUSTED_SOURCE):
    from opendubstage.listening import validate_manifest
    return validate_manifest(data, expected_source_sha256=SOURCE, expected_source=expected_source, trusted_listeners=trust)


def test_golden_roundtrip_and_snapshot():
    data = example()
    receipt = validate(data)
    assert receipt.canonical == MANIFEST.read_bytes().rstrip(b"\n")
    assert receipt.sha256 == hashlib.sha256(receipt.canonical).hexdigest()
    assert validate(dict(reversed(list(data.items())))).canonical == receipt.canonical
    data["source"]["frames"] = 1000
    result = receipt.to_dict()
    result["source"]["frames"] = 1000
    assert receipt.to_dict()["source"]["frames"] == 96000


@pytest.mark.parametrize("path,value", [
    (("schema",), "opendubstage.listening.trial/2"),
    (("source", "sha256"), CANDIDATE),
    (("source", "frames"), True),
    (("source", "sample_rate_hz"), 0),
    (("source", "channels"), 3),
    (("source", "permitted_spans"), [[0, 500], [499, 96000]]),
    (("source", "protected_spans"), [[0, 96001]]),
    (("source", "consent"), "upload_allowed"),
    (("source", "credentials"), "do not echo this"),
    (("candidate", "frames"), 90000),
    (("candidate", "source_sha256"), CANDIDATE),
    (("candidate", "timeline_start_frame"), 1),
    (("observations", 0, "source_sha256"), CANDIDATE),
    (("observations", 0, "span"), [1000, 96001]),
    (("observations", 0, "confidence"), float("nan")),
    (("observations", 0, "confidence"), float("inf")),
    (("observations", 0, "confidence"), 10**400),
    (("observations", 0, "confidence"), True),
    (("observations", 0, "listener_kind"), "human"),
    (("observations", 0, "listener_version"), "invented"),
    (("observations", 0, "listener_id"), "invented"),
    (("observations", 0, "evidence"), "visual"),
    (("observations", 0, "channel_indices"), [2]),
    (("observations", 0, "channel_indices"), []),
    (("plan", "operation"), "shell"),
    (("plan", "span"), [0, 2000]),
    (("plan", "observation_ids"), ["missing"]),
    (("plan", "params"), {"code": "arbitrary"}),
    (("qc", 0, "value"), float("inf")),
    (("qc", 0, "value"), None),
    (("qc", 0, "unit"), "seconds"),
    (("qc", 0, "tool_version"), "invented"),
    (("qc", 0, "tool_id"), "human-reviewer"),
    (("ratings", 0, "listener_id"), "mock-listener"),
    (("ratings", 0, "listener_kind"), "model"),
    (("ratings", 0, "dimension"), "quality"),
    (("decision", "reviewer_id"), "mock-listener"),
])
def test_invalid_field_rejected(path, value):
    data = example()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        validate(data)


def test_absence_is_explicit_unknown_not_pass():
    data = example()
    data["observations"][0].update(status="unknown", confidence=None, claim=None)
    data["qc"][0].update(status="unknown", value=None)
    data["plan"] = {"operation": "noop", "span": None, "params": {}, "observation_ids": [], "rationale": "uncertain"}
    data["candidate"] = None
    data["qc"] = []
    data["ratings"] = []
    data["decision"] = {"choice": "undecided", "reviewer_id": None, "reviewer_version": None, "reason": "await review"}
    assert validate(data).to_dict()["observations"][0]["status"] == "unknown"
    data["observations"][0]["claim"] = "heard something"
    with pytest.raises(ValueError):
        validate(data)


def test_no_listener_self_attestation_or_missing_evidence():
    with pytest.raises(ValueError):
        validate(example(), trust={})
    data = example()
    data["observations"] = []
    with pytest.raises(ValueError):
        validate(data)


def test_hard_qc_failure_cannot_be_accepted():
    data = example()
    data["decision"]["choice"] = "accept_candidate"
    data["qc"][0]["status"] = "fail"
    with pytest.raises(ValueError):
        validate(data)
    data["qc"][0].update(status="unknown", value=None)
    with pytest.raises(ValueError):
        validate(data)


def test_cli_validation_is_read_only_and_does_not_echo_payload(tmp_path, capsys):
    manifest = tmp_path / "trial.json"
    manifest.write_bytes(MANIFEST.read_bytes())
    listeners = tmp_path / "listeners.json"
    listeners.write_text(json.dumps(TRUST))
    expected = tmp_path / "source.json"
    expected.write_text(json.dumps(TRUSTED_SOURCE))
    argv = ["listening-check", str(manifest), "--source-sha256", SOURCE, "--expected-source", str(expected), "--trusted-listeners", str(listeners)]
    assert main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"schema": "opendubstage.listening.trial/1", "manifest_sha256": validate(example()).sha256}
    assert manifest.read_bytes() == MANIFEST.read_bytes()
    manifest.write_text('{"schema":"private_marker","schema":"duplicate"}')
    assert main(argv) == 2
    out = capsys.readouterr()
    assert not out.out and "private_marker" not in out.err
    manifest.write_text('{"bad":1e999}')
    assert main(argv) == 2


def test_transcript_observation_cannot_support_audio_edit():
    data = example()
    data["observations"][0].update(evidence="transcript", channel_indices=[])
    trust = {**TRUST, "mock-listener": {"version": "1", "kind": "mock", "modalities": ["transcript"]}}
    with pytest.raises(ValueError, match="missing scoped audio evidence"):
        validate(data, trust)
    data["plan"] = {"operation": "noop", "span": None, "params": {}, "observation_ids": ["o1"], "rationale": "no audio"}
    data["candidate"] = None
    data["qc"] = []
    data["ratings"] = []
    assert validate(data, trust).to_dict()["observations"][0]["evidence"] == "transcript"


def test_candidate_acceptance_waits_for_later_evidence_gates():
    data = example()
    data["decision"]["choice"] = "accept_candidate"
    with pytest.raises(ValueError, match="unsupported by schema v1"):
        validate(data)


def test_overlapping_observation_context_and_touching_protected_edge_are_valid():
    data = example()
    obs = {**data["observations"][0], "id": "o2", "span": [1500, 3000]}
    data["observations"].append(obs)
    data["plan"]["span"] = [1500, 3000]
    data["plan"]["observation_ids"] = ["o2"]
    assert validate(data).to_dict()["plan"]["span"] == [1500, 3000]


def test_receipt_keeps_human_model_and_mock_provenance_distinct():
    data = example()
    assert validate(data).to_dict()["observations"][0]["listener_kind"] == "mock"
    assert validate(data).to_dict()["ratings"][0]["listener_kind"] == "human"
    trust = {**TRUST, "mock-listener": {"version": "1", "kind": "model", "modalities": ["audio"]}}
    with pytest.raises(ValueError, match="kind mismatch"):
        validate(data, trust)
    data["observations"][0]["listener_kind"] = "model"
    assert validate(data, trust).sha256 != validate(example()).sha256


@pytest.mark.parametrize("field,value", [
    ("sample_rate_hz", 1), ("timeline_start_frame", 9), ("frames", 96001),
    ("channels", 1), ("lineage_sha256", "a" * 64),
    ("permitted_spans", [[0, 96000]]), ("protected_spans", []),
])
def test_independent_source_metadata_cannot_be_relabelled(field, value):
    data = example()
    data["source"][field] = value
    if field in ("sample_rate_hz", "timeline_start_frame", "frames", "channels"):
        data["candidate"][field] = value
    if field == "channels":
        data["observations"][0]["channel_indices"] = [0]
    with pytest.raises(ValueError, match="source metadata mismatch"):
        validate(data)


def test_forged_scope_cannot_move_edit_into_protected_window():
    data = example()
    data["source"].update(permitted_spans=[[0, 96000]], protected_spans=[])
    data["observations"][0]["span"] = [0, 100]
    data["plan"]["span"] = [0, 100]
    with pytest.raises(ValueError, match="source metadata mismatch"):
        validate(data)


@pytest.mark.parametrize("field,value", [
    ("timeline_start_frame", False), ("channels", 2.0),
    ("consent", "unknown"), ("sha256", CANDIDATE),
    ("protected_spans", [[0, 1500.0]]),
])
def test_trusted_source_must_be_strictly_typed_and_digest_pinned(field, value):
    expected = copy.deepcopy(TRUSTED_SOURCE)
    expected[field] = value
    with pytest.raises(ValueError):
        validate(example(), expected_source=expected)


def test_cli_requires_independent_scope_and_rejects_forged_span(tmp_path, capsys):
    manifest = tmp_path / "trial.json"
    data = example()
    data["source"]["protected_spans"] = []
    manifest.write_text(json.dumps(data))
    expected = tmp_path / "source.json"
    expected.write_text(json.dumps(TRUSTED_SOURCE))
    listeners = tmp_path / "listeners.json"
    listeners.write_text(json.dumps(TRUST))
    argv = ["listening-check", str(manifest), "--source-sha256", SOURCE, "--trusted-listeners", str(listeners)]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert main(argv + ["--expected-source", str(expected)]) == 2
    assert "protected_spans" not in capsys.readouterr().err
