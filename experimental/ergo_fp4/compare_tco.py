"""Offline-only cross-concurrency comparison of official Ergo AgentX aggregate scores.

All decimals are serialized as strings. Chart interactivity uses the dashboard's
binary64 reciprocal of the serialized full-response P90 ITL. No serving code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from decimal import Decimal as D, localcontext
from pathlib import Path

MI_PRICE, GB_PRICE = D("1.50"), D("2.31")
# InferenceX Ergo FP4 AgentX, vLLM MI355X, run 50923158855 attempt 1.
# Exact prior.csv fields: C, row, tok/s/user, total/s/GPU, output/s/GPU, TTFT s.
REFERENCE = (
    (1, "450131", "502.51256281407035", "3559.61895", "21.87784", "0.56923"),
    (4, "450133", "393.70078740157476", "4602.2215", "31.81338", "0.34544"),
    (8, "450135", "310.5590062111801", "7860.68243", "56.08377", "0.49921"),
    (16, "450130", "241.5458937198068", "14219.49559", "90.05933", "1.31234"),
    (32, "450132", "142.2475106685633", "28818.56333", "167.11056", "1.20324"),
    (64, "450134", "59.84440454817475", "44119.13515", "319.6941", "1.66771"),
)
DATASET = "semianalysis_cc_traces_weka_062126"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def number(v):
    check(
        type(v) in (D, int) and D(v).is_finite() and v > 0, "expected positive number"
    )
    return D(v)


def score(path: Path):
    data = path.read_bytes()
    s = json.loads(data, parse_float=D)
    for field, value in dict(
        model="Amazon-FMR/Ergo",
        hw="gb300",
        framework="sglang",
        precision="fp4",
        scenario_type="agentic-coding",
    ).items():
        check(s[field] == value, f"unexpected {field}")
    check(s["dataset"]["loader"] == DATASET, "unexpected AgentX dataset")
    for key in ("num_gpus", "conc", "num_requests_successful"):
        check(type(s[key]) is int and s[key] > 0, f"invalid {key}")
    n = s["num_gpus"]
    if s["disagg"] or s["is_multinode"] or s.get("num_prefill_gpu"):
        p, d = s["num_prefill_gpu"], s["num_decode_gpu"]
        check(
            type(p) is int and type(d) is int and p >= 0 and d >= 0 and p + d == n,
            "prefill plus decode GPU count mismatch",
        )
        check(not s["disagg"] or min(p, d) > 0, "disaggregation needs both roles")
    lat = s["request_metrics"]["latency"]
    tput = s["request_metrics"]["throughput"]
    for kind in ("total", "output"):
        aggregate = number(tput[kind]["tokens_per_second"])
        per_gpu = number(tput["per_gpu"][f"{kind}_tput_tps"])
        # These are independently rounded to 5 decimal places in the official score.
        check(
            abs(per_gpu * n - aggregate) <= D("0.000005") * (n + 1),
            f"{kind} GPU denominator mismatch",
        )
    itl = number(lat["full_response_itl"]["p90"])
    check(0 < float(itl) < math.inf and math.isfinite(1 / float(itl)), "invalid ITL")
    parallelism = {
        k: v
        for k, v in s.items()
        if k
        in (
            "tp",
            "ep",
            "dp_attention",
            "pp",
            "is_multinode",
            "disagg",
            "num_prefill_gpu",
            "num_decode_gpu",
        )
        or k.startswith(("prefill_", "decode_"))
    }
    return dict(
        score_sha256=hashlib.sha256(data).hexdigest(),
        gb_conc=s["conc"],
        inference_gpus=n,
        completed=s["num_requests_successful"],
        duration_s=number(tput["duration_seconds"]),
        gb_p90_full_response_itl_s=itl,
        gb_p90_tok_s_user=D(str(1 / float(itl))),
        gb_total_tok_s_gpu=number(tput["per_gpu"]["total_tput_tps"]),
        gb_output_tok_s_gpu=number(tput["per_gpu"]["output_tput_tps"]),
        gb_p90_ttft_s=number(lat["ttft"]["p90"]),
        gb_p90_e2el_s=number(lat["e2el"]["p90"]),
        parallelism=parallelism,
    )


def matchup(gb, ref):
    """One score versus one row. Never combine metrics across deployments."""
    conc, row_id, *values = ref
    target_i, target_total, target_out, limit = map(D, values)
    i, total, out, ttft = (
        gb[k]
        for k in (
            "gb_p90_tok_s_user",
            "gb_total_tok_s_gpu",
            "gb_output_tok_s_gpu",
            "gb_p90_ttft_s",
        )
    )
    # Compare by cross multiplication so repeating decimals cannot flip a tie.
    x, y, latency = (
        i > target_i,
        total * MI_PRICE > target_total * GB_PRICE,
        ttft < limit,
    )
    return dict(
        mi_reference_conc=conc,
        mi_row=row_id,
        mi_p90_tok_s_user=target_i,
        mi_total_tok_s_gpu=target_total,
        mi_output_tok_s_gpu=target_out,
        mi_p90_ttft_s=limit,
        mi_usd_gpu_h=MI_PRICE,
        gb_usd_gpu_h=GB_PRICE,
        mi_million_tokens_usd=target_total * 3600 / MI_PRICE / 10**6,
        gb_million_tokens_usd=total * 3600 / GB_PRICE / 10**6,
        gb_total_tok_s_gpu_must_exceed=target_total * GB_PRICE / MI_PRICE,
        interactivity_delta_pct=100 * (i / target_i - 1),
        total_delta_pct=100 * (total / target_total - 1),
        output_delta_pct=100 * (out / target_out - 1),
        ttft_delta_pct=100 * (ttft / limit - 1),
        tokens_per_usd_delta_pct=100
        * (total * MI_PRICE / (target_total * GB_PRICE) - 1),
        ttft_headroom_s=limit - ttft,
        interactivity_gt=x,
        tco_gt=y,
        ttft_lt=latency,
        ttft_lt_1s=ttft < 1,
        upper_right=x and y,
        chart_win=x and y and latency,
        raw_win=i >= target_i and total > target_total and out > target_out and latency,
    )


def compare(paths):
    with localcontext() as ctx:
        ctx.prec = 40
        runs = []
        for path in paths:
            item = score(path)
            item["comparisons"] = [matchup(item, ref) for ref in REFERENCE]
            runs.append(item)
        covered = {
            flag: sorted(
                {
                    c["mi_reference_conc"]
                    for s in runs
                    for c in s["comparisons"]
                    if c[flag]
                }
            )
            for flag in ("upper_right", "chart_win", "raw_win")
        }
        return dict(
            scope="Numerical only. Confirm duration, GPU inventory, correctness, integrity and reproduction separately.",
            covered=covered,
            runs=runs,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "scores", type=Path, nargs="+", help="Official *_concN.json score files"
    )
    p.add_argument("--csv", type=Path, help="Also write all pairs to this CSV")
    p.add_argument("--require-all", choices=["chart_win", "raw_win"])
    args = p.parse_args()
    try:
        result = compare(args.scores)
        if args.csv:
            with args.csv.open("w", newline="") as fh:
                writer = None
                for s in result["runs"]:
                    base = {
                        k: v
                        for k, v in s.items()
                        if k not in ("comparisons", "parallelism")
                    }
                    for c in s["comparisons"]:
                        row = {**base, **c}
                        if writer is None:
                            writer = csv.DictWriter(fh, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
        print(json.dumps(result, default=str, allow_nan=False, indent=2))
    except (KeyError, ValueError, TypeError, OSError, ArithmeticError) as e:
        p.error(str(e))
    if args.require_all and len(result["covered"][args.require_all]) != len(REFERENCE):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
