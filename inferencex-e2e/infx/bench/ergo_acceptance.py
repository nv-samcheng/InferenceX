"""Read SGLang's native draft counts from a SPEED-Bench AIPerf raw export."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from infx.bench.env import BenchError
from infx.results.agentic.spec_decode import parse
from infx.results.agentic.validate_agentic_result import invalid_record


def draft_counts(root: Path, *, gamma: int) -> tuple[int, int, int, int]:
    """Require one completed event stream per prompt, with explicit draft counts."""
    with (root / "prompts.jsonl").open() as stream:
        pending = Counter(json.loads(line)["text"] for line in stream)
    correct = proposed = verifies = generated = 0
    with (root / "aiperf_artifacts" / "profile_export_raw.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            metadata = record.get("metadata", {})
            if (
                record.get("status") != 200
                or invalid_record(record)
                or not isinstance(metadata, dict)
                or invalid_record(metadata)
                or metadata.get("benchmark_phase", "profiling") != "profiling"
            ):
                raise BenchError("Failed SPEED-Bench response")
            prompt = record["payload"]["prompt"]
            if isinstance(prompt, list):
                (prompt,) = prompt
            if not pending[prompt]:
                raise BenchError("Unexpected or repeated SPEED-Bench prompt")
            pending[prompt] -= 1
            details = None
            usage = None
            finished = done = False
            for event in record["responses"]:
                for packet in event["packets"]:
                    if packet["name"] != "data":
                        continue
                    if done:
                        raise BenchError("Response data after the end of the stream")
                    if packet["value"].strip() == "[DONE]":
                        done = True
                        continue
                    chunk = json.loads(packet["value"])
                    if chunk.get("error"):
                        raise BenchError("SPEED-Bench stream reported an error")
                    if chunk.get("usage") is not None and not chunk.get("choices"):
                        if usage is not None or not finished:
                            raise BenchError("Duplicate or premature final usage")
                        usage = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        if (reason := choice.get("finish_reason")) is not None:
                            if reason not in ("stop", "length") or finished:
                                raise BenchError("Invalid SPEED-Bench finish reason")
                            finished = True
                    spec = (chunk.get("sglext") or {}).get("spec_tokens_details")
                    if spec is not None:
                        if details is not None:
                            raise BenchError("Duplicate draft counts")
                        details = spec
            if not (finished and done and isinstance(details, dict)):
                raise BenchError("Missing completion or draft counts")
            c, p, v = (
                details[key]
                for key in ("spec_num_correct_drafts", "spec_num_proposed_drafts", "spec_verify_ct")
            )
            # DSpark verifies gamma draft tokens and one bonus per step.
            if any(type(n) is not int for n in (c, p, v)) or not (
                0 <= c <= p and v > 0 and p == gamma * v
            ):
                raise BenchError("Invalid SGLang draft counts")
            # One prefill token and at least one token per verification. Stop or
            # length clipping can discard some correct drafts in the final block.
            completion = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if type(completion) is not int or not 1 + v <= completion <= min(4096, 1 + v + c):
                raise BenchError("Missing or invalid final completion usage")
            generated += completion
            correct += c
            proposed += p
            verifies += v
    if any(pending.values()) or not proposed:
        raise BenchError("Incomplete SPEED-Bench prompt coverage")
    return correct, proposed, verifies, generated


def reconcile_counters(
    before: dict[str, str], after: dict[str, str], *, requests: int, generated: int, verifies: int
) -> None:
    """Check independent G, R and V deltas. Equal G-R-V alone can hide extra traffic."""
    if before.keys() != after.keys() or not before:
        raise BenchError("Inconsistent SPEED-Bench endpoints")
    expected = {
        "generation_tokens": generated,
        "num_requests": requests,
        "spec_verify_calls": verifies,
    }
    totals = dict.fromkeys(expected, 0)
    for url, text in after.items():
        start, end = parse(before[url]), parse(text)
        for metric in expected:
            for family in (f"sglang:{metric}", f"sglang_{metric}"):
                previous, current = start.get(family, {}), end.get(family, {})
                for labels in previous.keys() | current.keys():
                    if dict(labels).get("engine_type") == "prefill":
                        continue
                    initial = previous.get(labels, 0.0)
                    final = current.get(labels)
                    if (
                        final is None
                        or not initial.is_integer()
                        or not final.is_integer()
                        or not 0 <= initial <= final
                    ):
                        raise BenchError(f"Missing, reset or invalid SPEED-Bench counter: {metric}")
                    totals[metric] += int(final - initial)
    if totals != expected:
        raise BenchError(f"SPEED-Bench usage disagrees with counters: {expected} vs {totals}")
