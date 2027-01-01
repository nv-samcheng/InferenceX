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


TTFT_SECONDS = {
    1: Decimal("0.56923"),
    4: Decimal("0.34544"),
    8: Decimal("0.49921"),
    16: Decimal("1.31234"),
    32: Decimal("1.20324"),
    64: Decimal("1.66771"),
}
LEVELS = {1: 0, 2: 30, 3: 50}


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
    if result["is_multinode"] or result["disagg"]:
        counts = [result["num_prefill_gpu"], result["num_decode_gpu"]]
        if any(type(n) is not int or n < 0 for n in counts) or sum(counts) != result["num_gpus"]:
            raise ValueError("GPU count disagrees with prefill and decode roles")
    metrics = result["request_metrics"]
    itl = positive(metrics["latency"]["full_response_itl"]["p90"])
    # Mirror the dashboard's JS Number reciprocal of serialized full-response ITL.
    seconds = float(itl)
    if not (0 < seconds < math.inf and math.isfinite(1 / seconds)):
        raise ValueError("invalid full-response ITL")
    per_gpu = metrics["throughput"]["per_gpu"]
    for kind in ("total", "output"):
        total = positive(metrics["throughput"][kind]["tokens_per_second"])
        per_device = positive(per_gpu[f"{kind}_tput_tps"])
        # Both official fields are rounded independently to five decimals.
        gpus = result["num_gpus"]
        if abs(total - per_device * gpus) > Decimal("0.000005") * (1 + gpus):
            raise ValueError(f"{kind} throughput disagrees with GPU count")
    return Rates(
        Decimal(str(1 / seconds)),
        positive(per_gpu["total_tput_tps"]),
        positive(per_gpu["output_tput_tps"]),
    )


def thresholds(target: Rates, uplift_percent: int) -> Rates:
    if uplift_percent not in LEVELS.values():
        raise ValueError("expected an uplift percentage of 0, 30 or 50")
    factor = Decimal(100 + uplift_percent) / 100
    return Rates(*(value * factor for value in target))


def requirement(conc: int, level: int) -> dict[str, Any]:
    target = thresholds(TARGETS[conc][1], LEVELS[level])
    limit = TTFT_SECONDS[conc]
    return {
        "rates": target._asdict(),
        "throughput_operator": ">" if level == 1 else ">=",
        "ttft_strictly_below_s": limit if level == 1 else min(Decimal(1), limit),
    }


def checks(conc: int, measured: Rates, ttft: Decimal, level: int) -> dict[str, bool]:
    goal = requirement(conc, level)
    passed = {"p90_ttft_s": ttft < goal["ttft_strictly_below_s"]}
    for name, actual in measured._asdict().items():
        minimum = goal["rates"][name]
        strict = level == 1 and name != "p90_intvty"
        passed[name] = actual > minimum if strict else actual >= minimum
    return passed


def load_score(path: Path, *, any_concurrency: bool = False) -> dict[str, Any]:
    payload = path.read_bytes()
    result = json.loads(payload, parse_float=Decimal)
    measured = rates(result)
    if not any_concurrency and result["conc"] not in TARGETS:
        raise ValueError(f"{path} has no MI355X target at concurrency {result['conc']}")
    latency = result["request_metrics"]["latency"]
    return {
        "score_sha256": hashlib.sha256(payload).hexdigest(),
        "conc": result["conc"],
        "num_gpus": result["num_gpus"],
        "parallelism": {
            k: v
            for k, v in result.items()
            if k
            in (
                "tp",
                "ep",
                "pp",
                "dp_attention",
                "is_multinode",
                "disagg",
                "num_prefill_gpu",
                "num_decode_gpu",
                "dcp_size",
                "pcp_size",
            )
            or k.startswith(("prefill_", "decode_"))
        },
        "num_requests_successful": result["num_requests_successful"],
        "p90_full_response_itl_s": latency["full_response_itl"]["p90"],
        "p90_ttft_s": positive(latency["ttft"]["p90"]),
        "rates": measured._asdict(),
    }


def improvements(run: dict[str, Any], reference: dict[str, Any]) -> dict[str, Decimal]:
    return {
        **{key: 100 * (value / reference["rates"][key] - 1) for key, value in run["rates"].items()},
        "ttft_reduction": 100 * (1 - run["p90_ttft_s"] / reference["p90_ttft_s"]),
    }


def grade(
    run: dict[str, Any], row: int, reference: dict[str, Any], control: dict[str, Any] | None
) -> tuple[dict[str, Any], list[int]]:
    graded: dict[str, Any] = {"vs_mi355x_pct": improvements(run, reference)}
    if control is not None:
        graded["vs_baseline_pct"] = improvements(run, control)
    graded["checks"] = {}
    matched = []
    for level in LEVELS:
        passed = checks(row, Rates(**run["rates"]), run["p90_ttft_s"], level)
        graded["checks"][level] = passed
        if all(passed.values()):
            matched.append(level)
    graded["matched_levels"] = matched
    return graded, matched


def compare(
    paths: list[Path],
    uplift_percent: int = 0,
    *,
    baselines: list[Path] | None = None,
    any_concurrency: bool = False,
) -> dict[str, Any]:
    if uplift_percent not in LEVELS.values():
        raise ValueError("expected an uplift percentage of 0, 30 or 50")
    chosen = next(level for level, percent in LEVELS.items() if percent == uplift_percent)
    references = {
        c: {"row_id": row, "rates": target._asdict(), "p90_ttft_s": TTFT_SECONDS[c]}
        for c, (row, target) in TARGETS.items()
    }
    stock = {}
    for path in baselines or []:
        control = load_score(path)
        c = control["conc"]
        if c in stock:
            raise ValueError(f"multiple baseline scores at concurrency {c}")
        stock[c] = control
    if stock and any_concurrency and TARGETS.keys() - stock.keys():
        missing = sorted(TARGETS.keys() - stock.keys())
        raise ValueError(f"missing baseline at concurrency {missing}")

    runs = []
    covered: dict[int, set[int]] = {level: set() for level in LEVELS}
    for path in paths:
        run = load_score(path, any_concurrency=any_concurrency)
        c = run["conc"]
        if any_concurrency:
            # Each run is graded against every MI355X row; a row counts only if this one run
            # meets all four conditions for it.
            run["mi355x_rows"] = {}
            for row in TARGETS:
                graded, matched = grade(run, row, references[row], stock.get(row))
                run["mi355x_rows"][row] = graded
                for level in matched:
                    covered[level].add(row)
            run["matched_mi355x_concurrency"] = [
                row for row, graded in run["mi355x_rows"].items()
                if chosen in graded["matched_levels"]
            ]
        else:
            if stock and c not in stock:
                raise ValueError(f"missing baseline at concurrency {c}")
            graded, matched = grade(run, c, references[c], stock.get(c))
            run.update(graded)
            for level in matched:
                covered[level].add(c)
            run["matched_mi355x_concurrency"] = [c] if chosen in matched else []
        runs.append(run)
    return {
        "scope": "Numerical comparison only. Verify full AgentX protocol, builds and quality separately.",
        "any_concurrency": any_concurrency,
        "uplift_percent": uplift_percent,
        "mi355x": references,
        "sglang_baseline": stock,
        "gb300": runs,
        "levels": {
            level: {
                "uplift_percent": percent,
                "requirements": {c: requirement(c, level) for c in TARGETS},
                "coverage": f"{len(covered[level])}/{len(TARGETS)}",
                "covered": sorted(covered[level]),
                "uncovered": sorted(TARGETS.keys() - covered[level]),
            }
            for level, percent in LEVELS.items()
        },
        "uncovered": sorted(TARGETS.keys() - covered[chosen]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare official Ergo FP4 AgentX aggregates.")
    parser.add_argument("scores", nargs="+", type=Path, help="InferenceX *_concN.json score files")
    parser.add_argument(
        "--baseline", action="append", type=Path, help="repeat once per concurrency"
    )
    parser.add_argument(
        "--require-all", action="store_true", help="exit 1 if a target is uncovered"
    )
    parser.add_argument(
        "--any-concurrency",
        action="store_true",
        help="grade every run against all six MI355X rows regardless of its client concurrency",
    )
    parser.add_argument(
        "--uplift-percent",
        type=int,
        default=0,
        choices=tuple(LEVELS.values()),
        help="select the level for --require-all and uncovered (default 0)",
    )
    args = parser.parse_args()
    try:
        report = compare(
            args.scores,
            args.uplift_percent,
            baselines=args.baseline,
            any_concurrency=args.any_concurrency,
        )
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, default=str, allow_nan=False, indent=2))
    if args.require_all and report["uncovered"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
