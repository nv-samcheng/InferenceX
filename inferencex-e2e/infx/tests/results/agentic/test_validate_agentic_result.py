"""Tests for the agentic aiperf result validity gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from infx.results.agentic.validate_agentic_result import validate_result


def _write_aggregate(tmp_path: Path, aggregate: dict, *, per_run: bool = False) -> Path:
    artifact_dir = tmp_path / "aiperf_artifacts"
    output_dir = artifact_dir / "run_0" if per_run else artifact_dir
    output_dir.mkdir(parents=True)
    with open(output_dir / "profile_export_aiperf.json", "w") as f:
        json.dump(aggregate, f)
    return artifact_dir


def test_passes_when_request_error_rate_is_within_limit(tmp_path: Path):
    artifact_dir = _write_aggregate(
        tmp_path,
        {
            "request_count": {"avg": 90},
            "error_request_count": {"avg": 10},
            "completed_request_count": {"avg": 100},
        },
    )

    assert validate_result(artifact_dir, 0.10) == []


def test_fails_when_request_error_rate_exceeds_limit(tmp_path: Path):
    artifact_dir = _write_aggregate(
        tmp_path,
        {
            "request_count": {"avg": 2},
            "error_request_count": {"avg": 65},
            "completed_request_count": {"avg": 67},
        },
    )

    errors = validate_result(artifact_dir, 0.10)
    assert errors == [
        "aiperf request error rate exceeded the benchmark limit: 65/67 = 97.015% > 10.000%"
    ]


def test_treats_missing_error_count_as_zero(tmp_path: Path):
    artifact_dir = _write_aggregate(
        tmp_path,
        {"request_count": {"avg": 12}},
    )

    assert validate_result(artifact_dir, 0.10) == []


def test_supports_per_run_artifact_layout(tmp_path: Path):
    artifact_dir = _write_aggregate(
        tmp_path,
        {"request_count": {"avg": 12}},
        per_run=True,
    )

    assert validate_result(artifact_dir, 0.10) == []


def test_fails_when_aggregate_is_missing(tmp_path: Path):
    artifact_dir = tmp_path / "aiperf_artifacts"
    artifact_dir.mkdir()
    (artifact_dir / "profile_export.jsonl").write_text('{"partial": true}\n')

    errors = validate_result(artifact_dir, 0.10)

    assert len(errors) == 1
    assert errors[0].endswith("profile_export_aiperf.json not found")


def test_strict_replay_checks_raw_and_aggregate_cancellations(tmp_path: Path) -> None:
    aggregate = {"request_count": {"avg": 12}, "completed_request_count": {"avg": 12}}
    directory = _write_aggregate(tmp_path, aggregate)
    raw = directory / "profile_export.jsonl"
    assert validate_result(directory, 0, check_cancellations=True)
    raw.write_text("")
    assert validate_result(directory, 0, check_cancellations=True)
    raw.write_text(json.dumps({"error": "cancelled"}))
    assert validate_result(directory, 0, check_cancellations=True)
    raw.write_text((json.dumps({"error": None}) + "\n") * 12)
    assert not validate_result(directory, 0, check_cancellations=True)
    warmup = {"metadata": {"benchmark_phase": "warmup"}}
    raw.write_text(json.dumps(warmup) + "\n" + raw.read_text())
    assert not validate_result(directory, 0, check_cancellations=True)
    aggregate["cancelled_request_count"] = {"avg": 1}
    (directory / "profile_export_aiperf.json").write_text(json.dumps(aggregate))
    assert validate_result(directory, 0, check_cancellations=True)


@pytest.mark.parametrize(
    "flags",
    [
        {"was_cancelled": True},
        {"metadata": {"submission_valid": False}},
        {"metadata": {"submission_invalid_reasons": ["overflow"]}},
        {"context_overflow_count": {"avg": 1}},
        {"skipped_context_overflow_count": {"avg": 1}},
        {"warmup_metrics": {"error_request_count": {"avg": 1}}},
        {"error_summary": [{"count": 1}]},
    ],
)
def test_strict_agentx_run_flags(tmp_path: Path, flags: dict) -> None:
    directory = _write_aggregate(tmp_path, {"request_count": {"avg": 1}, **flags})
    (directory / "profile_export.jsonl").write_text('{"error": null}\n')
    assert validate_result(directory, 0, check_cancellations=True)
    assert not validate_result(directory, 0)


@pytest.mark.parametrize("phase", ["warmup", "profiling"])
@pytest.mark.parametrize(
    "flag", ["was_cancelled", "context_overflow_skip", "context_overflow", "skipped"]
)
def test_strict_agentx_per_record_flags(tmp_path: Path, phase: str, flag: str) -> None:
    directory = _write_aggregate(
        tmp_path,
        {"request_count": {"avg": 1}, "metadata": {"submission_valid": True}},
    )
    raw = directory / "profile_export.jsonl"
    records = [{"metadata": {"benchmark_phase": p}} for p in ("warmup", "profiling")]
    raw.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert not validate_result(directory, 0, check_cancellations=True)
    records[int(phase == "profiling")]["metadata"][flag] = True
    raw.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert validate_result(directory, 0, check_cancellations=True)
