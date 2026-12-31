from __future__ import annotations

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple


class Rates(NamedTuple):
    p90_intvty: Decimal
    tput_per_gpu: Decimal
    output_tput_per_gpu: Decimal


# InferenceX API, Ergo FP4 AgentX, run 50923158855 attempt 1, MI355X vLLM.
TARGETS = {
    1: ("450131", Rates(Decimal("502.51256281407035"), Decimal("3559.61895"), Decimal("21.87784"))),
    4: ("450133", Rates(Decimal("393.70078740157476"), Decimal("4602.2215"), Decimal("31.81338"))),
    8: ("450135", Rates(Decimal("310.5590062111801"), Decimal("7860.68243"), Decimal("56.08377"))),
    16: (
        "450130",
        Rates(Decimal("241.5458937198068"), Decimal("14219.49559"), Decimal("90.05933")),
    ),
    32: (
        "450132",
        Rates(Decimal("142.2475106685633"), Decimal("28818.56333"), Decimal("167.11056")),
    ),
    64: (
        "450134",
        Rates(Decimal("59.84440454817475"), Decimal("44119.13515"), Decimal("319.6941")),
    ),
}


def positive(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ValueError("expected a JSON number")
    number = Decimal(value)
    if not number.is_finite() or number <= 0:
        raise ValueError("rates and latency must be finite and positive")
    return number


def rates(result: dict[str, Any]) -> Rates:
    expected = {
        "model": "Amazon-FMR/Ergo",
        "framework": "sglang",
        "precision": "fp4",
        "hw": "gb300",
        "scenario_type": "agentic-coding",
    }
    if any(result[key] != value for key, value in expected.items()):
        raise ValueError("expected an Ergo FP4 GB300 SGLang AgentX result")
    if result["dataset"]["loader"] != "semianalysis_cc_traces_weka_062126":
        raise ValueError("unexpected AgentX dataset")
    for key in ("conc", "num_gpus", "num_requests_successful"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(f"expected a positive integer for {key}")
    metrics = result["request_metrics"]
    itl = positive(metrics["latency"]["full_response_itl"]["p90"])
    # Mirror the dashboard's JS Number reciprocal of serialized full-response ITL.
    seconds = float(itl)
    if not (0 < seconds < math.inf and math.isfinite(1 / seconds)):
        raise ValueError("invalid full-response ITL")
    per_gpu = metrics["throughput"]["per_gpu"]
    return Rates(
        Decimal(str(1 / seconds)),
        positive(per_gpu["total_tput_tps"]),
        positive(per_gpu["output_tput_tps"]),
    )


def matches(measured: Rates, target: Rates) -> bool:
    return (
        measured.p90_intvty >= target.p90_intvty
        and measured.tput_per_gpu > target.tput_per_gpu
        and measured.output_tput_per_gpu > target.output_tput_per_gpu
    )


def thresholds(target: Rates, uplift_percent: int) -> Rates:
    if uplift_percent not in (0, 20, 30):
        raise ValueError("expected an uplift percentage of 0, 20 or 30")
    factor = Decimal(100 + uplift_percent) / 100
    return Rates(*(value * factor for value in target))


def compare(paths: list[Path], uplift_percent: int = 0) -> dict[str, Any]:
    required = {c: thresholds(target, uplift_percent) for c, (_, target) in TARGETS.items()}
    runs = []
    covered: set[int] = set()
    for path in paths:
        payload = path.read_bytes()
        result = json.loads(payload, parse_float=Decimal)
        measured = rates(result)
        hits = [c for c, threshold in required.items() if matches(measured, threshold)]
        covered.update(hits)
        runs.append(
            {
                "score_sha256": hashlib.sha256(payload).hexdigest(),
                "conc": result["conc"],
                "num_gpus": result["num_gpus"],
                "rates": measured._asdict(),
                "matched_mi355x_concurrency": hits,
            }
        )
    return {
        "scope": "Numerical comparison only. Verify full AgentX protocol, builds and quality separately.",
        "uplift_percent": uplift_percent,
        "required_rates": {c: threshold._asdict() for c, threshold in required.items()},
        "mi355x": {
            c: {"row_id": row, "rates": target._asdict()} for c, (row, target) in TARGETS.items()
        },
        "gb300": runs,
        "uncovered": sorted(TARGETS.keys() - covered),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare official Ergo FP4 AgentX aggregates.")
    parser.add_argument("scores", nargs="+", type=Path, help="InferenceX *_concN.json score files")
    parser.add_argument(
        "--require-all", action="store_true", help="exit 1 if a target is uncovered"
    )
    parser.add_argument(
        "--uplift-percent",
        type=int,
        default=0,
        choices=(0, 20, 30),
        help="increase all three MI355X thresholds by this percentage (default 0)",
    )
    args = parser.parse_args()
    try:
        report = compare(args.scores, args.uplift_percent)
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, default=str, allow_nan=False, indent=2))
    if args.require_all and report["uncovered"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
