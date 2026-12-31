"""Summarize optional non-streaming native response markers, outside official scoring.

Use --expected 396 for a fresh native run with GPQA enabled and --expected 0
for timed jobs or native runs without GPQA. Supply the head log first, then
any other server logs. No request identifiers, answers or raw lines are emitted.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

MARK = re.compile(rb"(?<!\w)ERGO_NATIVE_LIMITS\b")
FIELDS = re.compile(
    rb"ERGO_NATIVE_LIMITS count=1 reason=([a-z_]+) requested=([0-9]{1,9}) "
    rb"limit=(-?[0-9]{1,9}) completion_tokens=(-?[0-9]{1,9})"
)


def summarize(stream, expected):
    counts = Counter()
    observed = 0
    digest = hashlib.sha256()
    for raw in stream:
        digest.update(raw)
        matches = list(MARK.finditer(raw))
        if not matches:
            continue
        observed += len(matches)
        item = FIELDS.fullmatch(raw[matches[0].start() :].rstrip())
        if len(matches) != 1 or not item:
            counts["malformed"] += len(matches)
            continue
        reason = item[1].decode()
        requested, limit, used = map(int, item.groups()[1:])
        if reason in ("abort", "content_filter", "tool_calls"):
            key = reason
        elif reason not in ("length", "stop") or used < 0 or limit < 0:
            key = "unknown"
        elif requested != 262144 or limit != 131072 or used > limit:
            key = "out_of_range"
        else:
            key = reason + ("_at_cap" if used == limit else "_below_cap")
        counts[key] += 1
    valid = sum(
        counts[r + t] for r in ("length", "stop") for t in ("_at_cap", "_below_cap")
    )
    return dict(
        sha256=digest.hexdigest(),
        expected=expected,
        observed=observed,
        counts=dict(counts),
        consistent=observed == expected == valid,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expected", type=int, required=True, choices=[0, 396])
    ap.add_argument("logs", type=Path, nargs="+")
    args = ap.parse_args()
    reports = []
    for i, path in enumerate(args.logs):
        with path.open("rb") as f:
            reports.append(summarize(f, args.expected if i == 0 else 0))
    ok = all(r["consistent"] for r in reports)
    print(
        json.dumps(
            {"diagnostic_consistent": ok, "logs": reports}, indent=2, sort_keys=True
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
