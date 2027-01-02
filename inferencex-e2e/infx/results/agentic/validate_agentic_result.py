"""Validate whether an aiperf agentic replay produced benchmarkable results."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _resolve_aggregate_path(artifact_dir: Path) -> Path:
    """Find aiperf's aggregate JSON in the direct or per-run artifact layout."""
    direct = artifact_dir / "profile_export_aiperf.json"
    if direct.is_file():
        return direct

    if artifact_dir.is_dir():
        for child in sorted(artifact_dir.iterdir()):
            candidate = child / "profile_export_aiperf.json"
            if child.is_dir() and candidate.is_file():
                return candidate

    return direct


def _metric_avg(aggregate: dict[str, Any], name: str) -> float | None:
    """Read an aggregate metric's numeric average, if present."""
    metric = aggregate.get(name)
    if metric is None:
        return None
    if not isinstance(metric, dict):
        raise ValueError(f"{name} must be an object")

    value = metric.get("avg")
    if value is None:
        return None
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError(f"{name}.avg must be numeric")

    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}.avg must be a finite non-negative number")
    return value


def invalid_record(record: dict[str, Any]) -> bool:
    """AgentX can mark a cancelled or skipped request without setting error."""
    return (
        any(
            record.get(key)
            for key in (
                "error",
                "error_summary",
                "cancelled",
                "canceled",
                "was_cancelled",
                "was_canceled",
                "context_overflow",
                "context_overflow_skip",
                "skipped",
                "submission_invalid_reasons",
            )
        )
        or record.get("cancellation_time_ns") is not None
        or record.get("submission_valid", True) is not True
    )


def check_strict_export(aggregate: dict[str, Any]) -> None:
    metadata = aggregate.get("metadata", {})
    if not isinstance(metadata, dict) or invalid_record(metadata) or invalid_record(aggregate):
        raise ValueError("invalid submission, cancellation or error in run summary")
    # Overflows skipped by AgentX need not appear in the JSONL or request counts.
    for section in (aggregate, aggregate.get("warmup_metrics")):
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ValueError("invalid aggregate metrics")
        for metric in (
            "error_request_count",
            "cancelled_request_count",
            "canceled_request_count",
            "skipped_request_count",
            "context_overflow_count",
            "skipped_context_overflow_count",
        ):
            if _metric_avg(section, metric):
                raise ValueError(f"nonzero {metric}")


def validate_result(
    artifact_dir: Path, failed_request_threshold: float, *, check_cancellations: bool = False
) -> list[str]:
    """Return validation errors for an aiperf artifact directory."""
    aggregate_path = _resolve_aggregate_path(artifact_dir)
    if not aggregate_path.is_file():
        return [f"{aggregate_path} not found"]

    try:
        with open(aggregate_path) as f:
            aggregate = json.load(f)
        if not isinstance(aggregate, dict):
            return [f"{aggregate_path} must contain a JSON object"]

        successes = _metric_avg(aggregate, "request_count")
        errors = _metric_avg(aggregate, "error_request_count") or 0.0
        completed = _metric_avg(aggregate, "completed_request_count")
        if successes is None:
            return ["request_count.avg is missing"]
        if check_cancellations:
            check_strict_export(aggregate)
            if completed is not None and completed != successes + errors:
                return ["inconsistent request accounting"]
            raw = aggregate_path.parent / "profile_export.jsonl"
            raw_rows = 0
            with raw.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict) or invalid_record(row):
                        return ["invalid, failed, skipped or cancelled raw request"]
                    meta = row.get("metadata", {})
                    if not isinstance(meta, dict) or invalid_record(meta):
                        return ["invalid, skipped or cancelled request metadata"]
                    phase = meta.get("benchmark_phase", "profiling")
                    if phase == "warmup":
                        continue
                    if phase != "profiling":
                        return ["unexpected request phase"]
                    raw_rows += 1
            if raw_rows != successes + errors:
                return ["raw and aggregate request counts differ"]
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return [f"failed to read {aggregate_path}: {exc}"]

    if completed is None:
        completed = successes + errors
    if completed <= 0:
        return ["aiperf completed zero requests"]

    error_rate = errors / completed
    if error_rate > failed_request_threshold:
        return [
            (
                "aiperf request error rate exceeded the benchmark limit: "
                f"{errors:g}/{completed:g} = {error_rate:.3%} > "
                f"{failed_request_threshold:.3%}"
            )
        ]

    print(
        "Validated aiperf request error rate: "
        f"{errors:g}/{completed:g} = {error_rate:.3%} <= "
        f"{failed_request_threshold:.3%}"
    )
    return []


def main() -> int:
    """Validate the artifact dir from argv against the error threshold and return 1 on any error, else 0."""
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument(
        "--failed-request-threshold",
        type=float,
        required=True,
        help="Maximum accepted error fraction, inclusive",
    )
    parser.add_argument("--check-cancellations", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.failed_request_threshold <= 1:
        parser.error("--failed-request-threshold must be between 0 and 1")

    errors = validate_result(
        args.artifact_dir,
        args.failed_request_threshold,
        check_cancellations=args.check_cancellations,
    )
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
