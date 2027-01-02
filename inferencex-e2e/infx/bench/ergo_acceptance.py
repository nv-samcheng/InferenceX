"""Read SGLang's native draft counts from a SPEED-Bench AIPerf raw export."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from infx.bench.env import BenchError


def draft_counts(root: Path) -> tuple[int, int, int]:
    """Require one completed event stream per prompt, with explicit draft counts."""
    with (root / "prompts.jsonl").open() as stream:
        pending = Counter(json.loads(line)["text"] for line in stream)
    correct = proposed = verifies = 0
    with (root / "aiperf_artifacts" / "profile_export_raw.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("status") != 200 or record.get("error"):
                raise BenchError("Failed SPEED-Bench response")
            prompt = record["payload"]["prompt"]
            if isinstance(prompt, list):
                (prompt,) = prompt
            if not pending[prompt]:
                raise BenchError("Unexpected or repeated SPEED-Bench prompt")
            pending[prompt] -= 1
            details = None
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
            if any(type(n) is not int for n in (c, p, v)) or not (0 <= c <= p and p >= v > 0):
                raise BenchError("Invalid SGLang draft counts")
            correct += c
            proposed += p
            verifies += v
    if any(pending.values()) or not proposed:
        raise BenchError("Incomplete SPEED-Bench prompt coverage")
    return correct, proposed, verifies
