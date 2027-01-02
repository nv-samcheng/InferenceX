"""Read-only scoring for a full Ergo FP4 fleet deployment (Python 3.11+, PyYAML).

Run alongside qualify.py pair (launch/build checks) and compare.py (MI targets).
Each --reference LABEL=DIR is a prior timed run directory, not a rounded summary.
The speed comparison is unavailable without references. Exit 0 for passing measured
checks, 1 for a missed gate, 2 for missing, inconsistent or malformed evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

Json = dict[str, Any]
WINDOW = 3600
AGENTX = "1.0.15"
CURVES = Path(__file__).resolve().parents[2] / "inferencex-e2e/infx/golden_al_distribution"
CURVE = CURVES / "ergo-mxfp8__dspark__ergo-dspark__probabilistic-default.yaml"


def require(condition: object, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def read(path: Path) -> Json:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timed_curve(version: str, *, reference: bool) -> Path:
    if reference and version == "1.0.14":
        return CURVES / "ergo-mxfp8__dspark__ergo-dspark__probabilistic-block.yaml"
    require(version == AGENTX, "unexpected AgentX version")
    return CURVE


def golden(run: Path, block: int, curve: Path = CURVE) -> float:
    cfg = read(run / "reference.json")
    env = cfg["client_env"]
    require(
        env["MODEL"] == "Amazon-FMR/Ergo"
        and env["MODEL_PREFIX"] == "ergo"
        and env["FRAMEWORK"] == "sglang"
        and env["SPEC_ALGORITHM"] == "dspark"
        and env["SPEC_DRAFT_MODEL"] == "Amazon-FMR/Ergo-dspark"
        and env["THINKING_MODE"] == "thinking_on",
        "unexpected DSpark configuration",
    )
    roles = list(cfg["official"]["roles"].values())
    if variant := cfg["official"]["ergo_fleet"].get("variant"):
        roles.append(variant)
    require(
        type(block) is int
        and roles
        and all(
            role["args"]["speculative-algorithm"] == "DSPARK"
            and role["args"]["speculative-draft-model-path"] == env["SPEC_DRAFT_MODEL"]
            and role["args"]["speculative-dspark-block-size"] == block
            and not role["args"].get("speculative-use-block-verification")
            for role in roles
        ),
        "inconsistent standard DSpark roles",
    )
    cells = yaml.safe_load(curve.read_text())["ergo-mxfp8"][env["THINKING_MODE"]]
    require(block in cells, f"no golden acceptance for draft length {block}")
    target = float(cells[block])
    require(float(cfg["golden_acceptance_length"]) == target, "reference golden mismatch")
    return target


def check_launch(run: Path, mode: Json, gpus: int) -> None:
    require(
        mode["config_sha256"] == digest(run / "reference.json") and mode["servers"] * 4 == gpus,
        "inconsistent launch receipt",
    )
    for i in range(mode["servers"]):
        rank = read(run / f"server-rank{i}.json")
        simulation = {
            k: v
            for k, v in rank["env"].items()
            if k.startswith("SGLANG_SIMULATE_")
            or k == "SGLANG_OPT_DSPARK_SIM_BONUS_FROM_ACCEPT_PROBS"
        }
        require(
            rank["slurm_job_id"] == mode["slurm_job_id"]
            and rank["config_sha256"] == mode["config_sha256"]
            and rank["mode"] == mode["mode"]
            and "SGLANG_DSPARK_USE_GREEDY_DRAFT" not in rank["env"]
            and not any(
                a.partition("=")[0] == "--speculative-use-block-verification" for a in rank["argv"]
            )
            and simulation == mode["simulation"],
            f"inconsistent launch on server {i}",
        )


def phase(log: str, conc: int) -> Json:
    """Cancelled requests can be absent from the JSONL even when was_cancelled is false."""
    [row] = re.findall(r"PhaseRecordsStats\(phase=CreditPhase.PROFILING,.*", log)
    fields = dict(re.findall(r"\b(\w+)=(\d+|True|False)\b", row))
    start, stop, end = (int(fields[k]) for k in ("start_ns", "sent_end_ns", "requests_end_ns"))
    require(start < stop <= end and fields["timeout_triggered"] == "True", "profiling timer")
    require(fields["was_cancelled"] == "False", "aborted profiling phase")
    [sent] = re.findall(r"Phase profiling \(profiling\) sending complete \| sent=([\d,]+)", log)
    [warm] = re.findall(
        r"Phase warmup \(warmup\) complete \| completed=([\d,]+), cancelled=0, errors=0", log
    )
    require(f"TrajectorySource: built {conc} trajectories from 393 traces" in log, "Weka replay")
    require(
        f"slots for phase profiling: peak_open={conc} (target concurrency {conc})" in log,
        "profiling concurrency",
    )
    total = int(sent.replace(",", ""))
    completed = int(fields["final_requests_completed"])
    reported = int(fields["final_requests_cancelled"])
    grace_timeout = fields["grace_period_timeout_triggered"] == "True"
    unreturned = 0
    if grace_timeout and "Timeout waiting 10.0s for cancelled credits to return" in log:
        # A forced drain can omit credits from both the JSONL and the final cancellation count.
        unreturned = max(0, total - completed - reported)
    return dict(
        send_ns=[start, stop],
        end_ns=end,
        drift_ns=stop - start - WINDOW * 10**9,
        drain_seconds=(end - stop) / 1e9,
        grace_timeout=grace_timeout,
        warmup=int(warm.replace(",", "")),
        sent=total,
        completed=completed,
        reported_cancelled=reported,
        unreturned_cancellations=unreturned,
        cancelled=reported + unreturned,
        errors=int(fields["final_request_errors"]),
    )


def drain_deadline(stop_ns: int, grace_seconds: float) -> int:
    # Adding a float duration to an epoch timestamp would lose nanosecond precision.
    return stop_ns + int(grace_seconds * 10**9)


def failed_request(row: Json) -> bool:
    meta = row["metadata"]
    return bool(
        row.get("error")
        or meta.get("error")
        or meta.get("was_failed")
        or meta["was_cancelled"]
        or meta.get("context_overflow_skip")
    )


def profile(path: Path, window: Json, gpus: int) -> Json:
    start, stop = window["send_ns"]
    ids: set[str] = set()
    ttft, itl, e2el = [], [], []
    inputs = outputs = warmup = warm_end = errors = length_mismatches = 0
    early = late = after_drain = in_drain = after_30s = 0
    first, last = math.inf, 0
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            m = row["metadata"]
            require(m["x_request_id"] not in ids, f"duplicate request {i}")
            ids.add(m["x_request_id"])
            if failed_request(row):
                errors += 1
                continue
            a, b = m["request_start_ns"], m["request_end_ns"]
            require(0 < a < b, f"invalid request times {i}")
            if m["benchmark_phase"] == "warmup":
                warmup += 1
                warm_end = max(warm_end, b)
                continue
            require(m["benchmark_phase"] == "profiling", "unexpected phase")
            early += a < start
            late += a > stop
            after_drain += b > window["end_ns"]
            in_drain += b > stop
            after_30s += b > stop + 30 * 10**9
            first, last = min(first, a), max(last, b)
            e2el.append((b - a) / 1e9)
            metrics = row["metrics"]
            inp = metrics["input_sequence_length"]["value"]
            out = metrics["output_sequence_length"]["value"]
            require(
                type(inp) is int and type(out) is int and inp >= 0 and out > 0,
                f"invalid token counts {i}",
            )
            length_mismatches += any(
                k in metrics and metrics[k]["value"] != value
                for k, value in (("usage_prompt_tokens", inp), ("usage_completion_tokens", out))
            )
            inputs += inp
            outputs += out
            t = metrics["time_to_first_token"]
            require(
                t["unit"] == "ms" and math.isfinite(t["value"]) and t["value"] >= 0,
                f"invalid TTFT {i}",
            )
            ttft.append(t["value"])
            if out > 1:
                v = metrics["full_response_inter_token_latency"]
                require(
                    v["unit"] == "ms" and math.isfinite(v["value"]) and v["value"] > 0,
                    f"invalid ITL {i}",
                )
                itl.append(v["value"])
    require(warmup == window["warmup"] > 0 and warm_end <= start, "warmup accounting")
    require(len(ttft) >= len(itl) >= 2, "insufficient per-request evidence")
    sec = statistics.quantiles(itl, n=10, method="inclusive")[8] / 1000
    span = (last - first) / 1e9
    return dict(
        requests=len(ttft),
        itl_samples=len(itl),
        input_tokens=inputs,
        output_tokens=outputs,
        export_errors=errors,
        length_mismatches=length_mismatches,
        early_starts=early,
        late_starts=late,
        after_drain=after_drain,
        warmup_last_ns=warm_end,
        first_start_ns=first,
        last_end_ns=last,
        drain_completions=in_drain,
        finished_after_30s_grace=after_30s,
        span_seconds=span,
        p90_ttft_ms=statistics.quantiles(ttft, n=10, method="inclusive")[8],
        p90_e2el_s=statistics.quantiles(e2el, n=10, method="inclusive")[8],
        chart_tps=1 / round(sec, 5),
        raw_tps=1 / sec,
        total_tps_per_gpu=(inputs + outputs) / span / gpus,
        output_tps_per_gpu=outputs / span / gpus,
    )


def timed(run: Path, price: float, *, reference: bool = False) -> Json:
    client = run / "client"
    mode, layout = read(run / "server-mode.json"), read(run / "layout.json")
    [file] = client.glob("*_conc*.json")
    score = read(file)
    conc, gpus = score["conc"], score["num_gpus"]
    out = client / f"conc_{conc}"
    art = out / "aiperf_artifacts"
    raw, aggregate = art / "profile_export.jsonl", art / "profile_export_aiperf.json"
    export = read(aggregate)
    version = export["aiperf_version"]
    curve = timed_curve(version, reference=reference)
    metadata = client / "metadata.json"
    hashes = set((client / "SHA256SUMS").read_text().splitlines())
    for path in (raw, aggregate, out / "benchmark.log", file, client / "status.json", metadata):
        require(f"{digest(path)}  ./{path.relative_to(client)}" in hashes, f"digest {path.name}")
    status = read(client / "status.json")
    meta = read(metadata)
    require(
        status["job_id"] == meta["job_id"] == mode["slurm_job_id"]
        and status["point"] == meta["point"] == mode["point"]
        and meta["reference_sha256"] == mode["config_sha256"]
        and meta["agentx"] == version,
        "timed job identity",
    )
    require(
        status["replay_rc"] == status["score_rc"] == 0 and status["signal"] is None,
        "client failure",
    )
    require(mode["launch_verified"] and mode["mode"] == "agentx", "timed launch")
    block = mode["block_size"]
    target = golden(run, block, curve)
    sim = mode["simulation"]
    require(
        float(sim["SGLANG_SIMULATE_ACC_LEN"]) == target
        and sim["SGLANG_SIMULATE_ACC_METHOD"] == "match-expected"
        and sim["SGLANG_SIMULATE_ACC_TOKEN_MODE"] == "real-draft-token",
        "simulation",
    )
    require(
        gpus
        == layout["physical_gpus"]
        == len(set(layout["servers"])) * 4
        == score["num_prefill_gpu"] + score["num_decode_gpu"]
        > 0,
        "GPU denominator",
    )
    check_launch(run, mode, gpus)
    config = export["input_config"]
    [plan] = config["phases"]
    [dataset] = config["datasets"]
    require(
        plan["duration"] == plan["agentic_warmup_grace_period"] == WINDOW
        and plan["warmup_requests_per_lane"] == 10
        and plan["concurrency"] == conc
        and plan["timing_mode"] == "agentic_replay",
        "profiling configuration",
    )
    require(
        config["endpoint"]["extra"]
        == dict(
            chat_template_kwargs={"thinking": True}, temperature=1, top_p=0.99, ignore_eos=True
        ),
        "sampling configuration",
    )
    require(
        dataset["entries"] == 393
        and dataset["dataset"] == "semianalysis_cc_traces_weka_062126"
        and export["run_info"]["random_seed"] == 42,
        "trace mismatch",
    )
    window = phase((out / "benchmark.log").read_text(), conc)
    deadline = drain_deadline(window["send_ns"][1], plan["grace_period"])
    m = profile(raw, window, gpus)
    realized = acceptance(run / "metrics.before.json", run / "metrics.after.json", block, target)
    stats = score["request_metrics"]
    latency, rates = stats["latency"], stats["throughput"]
    require(
        m["requests"] == export["request_count"]["avg"] == score["num_requests_successful"]
        and m["input_tokens"] == stats["tokens"]["input"]["total"]
        and m["output_tokens"] == stats["tokens"]["output_actual"]["total"],
        "request totals",
    )
    require(
        m["chart_tps"] == 1 / latency["full_response_itl"]["p90"]
        and round(m["p90_ttft_ms"] / 1000, 5) == latency["ttft"]["p90"]
        and round(m["span_seconds"], 5) == rates["duration_seconds"]
        and all(
            round(m[f"{k}_tps_per_gpu"], 5) == rates["per_gpu"][f"{k}_tput_tps"]
            for k in ("total", "output")
        ),
        "stored score disagrees with raw replay",
    )
    checks = dict(
        window=abs(window["drift_ns"]) <= 2_000_000,
        submission=export["metadata"]["submission_valid"] is True,
        accounting=(
            window["sent"] == window["completed"] + window["cancelled"]
            and window["completed"] == m["requests"]
            and realized["requests"] == window["warmup"] + window["sent"]
        ),
        # The grace timer can fire after all credits have already returned.
        drain_complete=m["last_end_ns"] <= deadline,
        zero_cancellations=window["cancelled"] == 0 and not export["was_cancelled"],
        zero_errors=not (
            window["errors"]
            or m["export_errors"]
            or m["length_mismatches"]
            or export["error_summary"]
            or export.get("error_request_count", {}).get("avg", 0)
        ),
        boundaries=not (m["early_starts"] or m["late_starts"] or m["after_drain"]),
        realized_acceptance=abs(realized["ratio"] - 1) <= 0.02,
        ttft=m["p90_ttft_ms"] < 1000,
    )
    return dict(
        job=status["job_id"],
        point=status["point"],
        concurrency=conc,
        agentx_version=version,
        curve=curve.stem,
        draft_tokens=block,
        golden_acceptance_length=target,
        gpus=gpus,
        allocated_gpus=layout["allocated_gpus"],
        fingerprint=score["recipe_fingerprint"],
        grace_seconds=plan["grace_period"],
        usd_per_gpu_hour=price,
        million_tokens_per_dollar=round(m["total_tps_per_gpu"], 5) * 3600 / price / 1e6,
        requests_sha256=digest(raw),
        score_sha256=digest(file),
        realized_acceptance=realized,
        failed_checks=[k for k, ok in checks.items() if not ok],
        **window,
        **m,
    )


def counters(path: Path) -> dict[str, list[int]]:
    """Read SGLang request-completion counters, excluding the prefill side."""
    result = {}
    for endpoint, scrape in read(path).items():
        counts = [0, 0, 0]
        for i, name in enumerate(("generation_tokens", "num_requests", "spec_verify_calls")):
            for labels, value in re.findall(
                rf"^sglang[:_]{name}(?:_total)?(\{{.*?\}})?\s+(\S+)", scrape, re.M
            ):
                if 'engine_type="prefill"' not in labels:
                    count = float(value)
                    require(count.is_integer() and count >= 0, "invalid counter")
                    counts[i] += int(count)
        result[endpoint] = counts
    return result


def acceptance(before: Path, after: Path, block: int, target: float) -> Json:
    a, b = counters(before), counters(after)
    require(a.keys() == b.keys(), "endpoints changed")
    delta = [[y - x for x, y in zip(a[k], b[k], strict=True)] for k in a]
    require(all(min(row) >= 0 for row in delta), "counter reset")
    tokens, requests, steps = map(sum, zip(*delta, strict=True))
    require(
        steps > 0 and steps <= tokens - requests <= (1 + block) * steps, "invalid DSpark counters"
    )
    length = (tokens - requests) / steps
    return dict(
        requests=requests,
        accepted=tokens - requests - steps,
        steps=steps,
        length=length,
        ratio=length / target,
    )


def matches(folder: Path, task: str, count: int) -> dict[str, int]:
    """Reapply the pinned lm-eval filters to raw responses, not the reported scores."""
    patterns = {"strict-match": r"(?:Answer|ANSWER|answer)\s*:\s*\**\s*\(?([A-D])\b"}
    if task == "gsm8k":
        patterns = {
            "strict-match": r"#### (\-?[0-9\.,]+)",
            "flexible-extract": r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
        }
    docs: dict[int, str] = {}
    rows: dict[str, dict[int, bool]] = {k: {} for k in patterns}
    [file] = folder.glob(f"samples_{task}_*.jsonl")
    with file.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            key, idx = row["filter"], row["doc_id"]
            require(type(idx) is int and idx not in rows[key], "duplicate sample")
            require(docs.setdefault(idx, row["doc_hash"]) == row["doc_hash"], "doc mismatch")
            found = re.findall(patterns[key], row["resps"][0][0])
            answer = "".join(found[-1]) if found else "[invalid]"
            require([answer] == row["filtered_resps"], f"{task} filter mismatch")
            target = row["target"]
            if task == "gsm8k":
                answer, target = (
                    re.sub(r"(?s).*#### |\.$", "", s.replace(",", "").replace("$", ""))
                    for s in (answer, target)
                )
            require((answer == target) == row["exact_match"], f"{task} score mismatch")
            rows[key][idx] = answer == target
    require(all(set(group) == set(range(count)) for group in rows.values()), f"incomplete {task}")
    return {name: sum(group.values()) for name, group in rows.items()}


def native(run: Path, reference: Json, replay: Json) -> Json:
    mode = read(run / "server-mode.json")
    root = run / "quality"
    report = read(root / "quality.json")
    block = replay["draft_tokens"]
    target = replay["golden_acceptance_length"]
    require(
        mode["mode"] == report["mode"] == "native"
        and mode["launch_verified"]
        and mode["simulation"] == {}
        and mode["block_size"] == block
        and golden(run, block) == target,
        "not a verified Native service",
    )
    require(
        mode["slurm_job_id"] == report["job_id"] != replay["job"]
        and mode["build_source"] == reference["build_source"]
        and mode["config_sha256"] == report["config_sha256"]
        and report["recipe_fingerprint"] == replay["fingerprint"]
        and report["concurrency"] == replay["concurrency"]
        and report["physical_gpus"] == replay["gpus"],
        "mismatched timed/Native pair",
    )
    check_launch(run, mode, replay["gpus"])
    gate = root / "speed/al_gate"
    speed = acceptance(gate / "metrics_before.json", gate / "metrics_after.json", block, target)
    export = read(gate / "aiperf_artifacts/profile_export_aiperf.json")
    [plan] = export["input_config"]["phases"]
    with (gate / "aiperf_artifacts/profile_export.jsonl").open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    require(
        all(
            not failed_request(r) and r["metadata"]["benchmark_phase"] == "profiling" for r in rows
        ),
        "SPEED-Bench error",
    )
    require(
        len(rows) == len({r["metadata"]["x_request_id"] for r in rows}) == 80
        and plan["requests"] == export["request_count"]["avg"] == speed["requests"] == 80
        and plan["concurrency"] == 64
        and export["aiperf_version"] == AGENTX
        and not (export["error_summary"] or export["was_cancelled"])
        and not export.get("error_request_count", {}).get("avg", 0),
        "SPEED-Bench accounting",
    )
    check = report["speed"]
    validation = read(root / "speed/validation.json")
    require(
        all(r["agentx_version"] == AGENTX for r in (replay, report, validation))
        and all(
            r["curve"] == CURVE.stem
            and r["golden_acceptance_length"] == target
            and r["draft_tokens"] == block
            for r in (replay, report, check, validation)
        )
        and validation["curve_sha256"] == digest(CURVE)
        and check["thinking_mode"] == "thinking_on"
        and check["accepted_tokens"] == speed["accepted"]
        and check["verifications"] == speed["steps"]
        and check["ratio"] == round(speed["ratio"], 4),
        "SPEED-Bench AL mismatch",
    )
    gsm = matches(root / "eval", "gsm8k", 1319)
    gpqa = matches(root / "eval", "gpqa_diamond", 396)["strict-match"]
    require(
        report["gpqa_required"]
        and math.isclose(gpqa / 396, report["gpqa_diamond"]["score"])
        and math.isclose(gsm["strict-match"] / 1319, report["gsm8k"]["score"])
        and math.isclose(gsm["flexible-extract"] / 1319, report["gsm8k"]["flexible"]),
        "Native scores disagree with lm-eval responses",
    )
    checks = dict(
        status=report["status"] == "pass" and not report["errors"],
        speed=check["status"] == "pass" and 0.95 <= speed["ratio"] <= 1.05,
        gsm8k=min(gsm.values()) >= 1188,
        gpqa=gpqa >= 317,
    )
    return dict(
        job=report["job_id"],
        speed=speed,
        gsm8k_correct=gsm,
        gpqa_correct=gpqa,
        failed_checks=[k for k, ok in checks.items() if not ok],
    )


def comparison(current: Json, prior: Json) -> Json:
    require(
        current["job"] != prior["job"]
        and current["point"] == prior["point"]
        and current["concurrency"] == prior["concurrency"]
        and current["draft_tokens"] == prior["draft_tokens"]
        and current["gpus"] == prior["gpus"],
        "not a distinct comparable deployment",
    )
    keys = (
        "chart_tps",
        "raw_tps",
        "total_tps_per_gpu",
        "output_tps_per_gpu",
        "million_tokens_per_dollar",
        "p90_ttft_ms",
        "p90_e2el_s",
    )
    delta = {k: 100 * (current[k] / prior[k] - 1) for k in keys}
    return dict(
        job=prior["job"],
        delta_pct=delta,
        prior_agentx_version=prior["agentx_version"],
        prior_curve=prior["curve"],
        prior_golden_acceptance_length=prior["golden_acceptance_length"],
        prior_failed_checks=prior["failed_checks"],
        prior_grace_seconds=prior["grace_seconds"],
        prior_cancelled=prior["cancelled"],
        both_speeds_ok=all(abs(current[k] - prior[k]) <= prior[k] * 0.03 for k in keys[:2]),
        cost_floor_met=delta["million_tokens_per_dollar"] >= 0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timed", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--price", required=True, type=float, help="USD per serving GPU-hour")
    parser.add_argument("--grace-seconds", required=True, type=int, help="expected profiling grace")
    parser.add_argument("--reference", action="append", default=[], metavar="LABEL=DIR")
    args = parser.parse_args()
    try:
        require(math.isfinite(args.price) and args.price > 0, "invalid price")
        current = timed(args.timed, args.price)
        if current["grace_seconds"] != args.grace_seconds:
            current["failed_checks"].append("grace_seconds")
        quality = native(args.native, read(args.timed / "server-mode.json"), current)
        refs = {}
        for item in args.reference:
            label, path = item.split("=", 1)
            require(label and path and label not in refs, "missing or duplicate reference")
            refs[label] = comparison(current, timed(Path(path), args.price, reference=True))
        speed = all(r["both_speeds_ok"] for r in refs.values()) if refs else None
        print(
            json.dumps(
                dict(timed=current, native=quality, vs=refs, speed_ok=speed),
                indent=2,
                allow_nan=False,
            )
        )
        return int(bool(current["failed_checks"] or quality["failed_checks"] or speed is False))
    except (
        IndexError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        ArithmeticError,
        yaml.YAMLError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
