"""Join timed and native evidence for each deployment and report reproduced levels."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import offload
import yaml
from compare import LEVELS, TARGETS, compare
from pack_server import load_pins
from score_release import AGENTX, CURVE, drain_deadline, failed_request

from infx.results.agentic import build_result, spec_decode
from infx.results.agentic.artifacts import load_records_with_accounting
from infx.results.agentic.common import round_floats
from infx.results.agentic.validate_agentic_result import validate_result
from infx.srt_slurm import al_gate

HERE = Path(__file__).resolve().parent
WINDOW = 3600
TRACES = "393"
# Counter-derived acceptance on aggregated runs sits 0.05-0.2% below the golden value.
REVIEW_DEVIATION = 0.005
MAX_DEVIATION = 0.02
Json = dict[str, Any]


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read(path: Path) -> Json:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def option(argv: list[str], flag: str) -> str:
    require(argv.count(flag) == 1, f"expected one {flag}")
    return argv[argv.index(flag) + 1]


def golden(cfg: Json, block: int) -> float:
    env = cfg["client_env"]
    gate = al_gate.plan(cfg["official"], env["FRAMEWORK"], env)
    require(
        gate is not None
        and gate.get("curve") == CURVE.stem
        and gate["draft_tokens"] == block
        and env["THINKING_MODE"] == "thinking_on",
        "expected the standard DSpark gate at the launched depth",
    )
    return gate["golden_acceptance_length"]


def phase(log: str) -> Json:
    """Check that the profiling send window ran to its timer and account for every request."""
    require(
        re.search(
            rf"Phase profiling \(profiling\) started .*target: {WINDOW}\.0s duration",
            log,
        ),
        "profiling target duration",
    )
    require(
        re.search(r"Timeout of [\d.]+s elapsed for event 'profiling phase sending'", log),
        "profiling timer did not expire",
    )
    rows = re.findall(r"PhaseRecordsStats\(phase=CreditPhase.PROFILING,.*", log)
    require(len(rows) == 1, "expected one profiling phase record")
    f = dict(re.findall(r"\b(\w+)=(\d+|True|False)\b", rows[0]))
    require(
        f["timeout_triggered"] == "True" and f["was_cancelled"] == "False",
        "phase aborted",
    )
    start, stop, end = (int(f[k]) for k in ("start_ns", "sent_end_ns", "requests_end_ns"))
    drift = stop - start - WINDOW * 10**9
    require(start < stop <= end and abs(drift) < 10**9, "send window differs from 3600 s")
    sent = re.findall(r"Phase profiling \(profiling\) sending complete \| sent=([\d,]+)", log)
    require(len(sent) == 1, "missing sent count")
    total = int(sent[0].replace(",", ""))
    completed = int(f["final_requests_completed"])
    cancelled = int(f["final_requests_cancelled"])
    unreturned = 0
    if total > completed + cancelled and f["grace_period_timeout_triggered"] == "True":
        # The client may give up waiting for the credits it cancelled at the end of the drain.
        left = re.findall(
            r"Phase profiling timed out, cancelling all credits\. Stats: "
            r"sent=(\d+), completed=(\d+), cancelled=(\d+), in_flight=(\d+)",
            log,
        )
        if len(left) == 1 and "Timeout waiting 10.0s for cancelled credits to return" in log:
            at_sent, at_done, at_cancelled, flying = map(int, left[0])
            if (
                at_sent == total
                and at_done + at_cancelled + flying == total
                and at_done <= completed
                and at_cancelled <= cancelled
            ):
                unreturned = total - completed - cancelled
                cancelled += unreturned
    require(total == completed + cancelled and completed > 0, "unaccounted requests")
    require(
        not cancelled or f["grace_period_timeout_triggered"] == "True",
        "early cancellation",
    )
    return dict(
        sent=total,
        completed=completed,
        cancelled=cancelled,
        errors=int(f["final_request_errors"]),
        send_ns=[start, stop],
        end_ns=end,
        grace_period_timeout=f["grace_period_timeout_triggered"] == "True",
        timer_drift_ns=drift,
        drain_s=(end - stop) / 1e9,
        **({"unreturned_cancellations": unreturned} if unreturned else {}),
    )


def check_fleet_replay(
    log: str, stats: Json, records: list[Json], accounting: Json, export: Json
) -> None:
    """Check the resolved AgentX profile and credits, including those absent from JSONL."""
    phases = export["input_config"]["phases"]
    require(
        export["aiperf_version"] == AGENTX
        and export["input_config"]["scenario"] == "agentx"
        and export["metadata"]["submission_valid"] is True
        and export["run_info"]["random_seed"] == 42
        and len(phases) == 1
        and phases[0]["kind"] == "profiling"
        and phases[0]["duration"] == WINDOW
        and phases[0]["warmup_requests_per_lane"] == 10
        and phases[0]["agentic_warmup_grace_period"] == WINDOW
        and phases[0]["grace_period"] == 480,
        "unexpected AgentX profile or grace period",
    )
    warmup = re.findall(
        r"Phase warmup \(warmup\) complete \| completed=([\d,]+), cancelled=0, errors=0\b", log
    )
    require(
        len(warmup) == 1
        and int(warmup[0].replace(",", "")) == accounting["records_warmup_dropped"] > 0,
        "incomplete warmup or warmup errors/cancellations",
    )
    require(
        not export["was_cancelled"]
        and not export["error_summary"]
        and not export.get("error_request_count", {}).get("avg", 0)
        and stats["cancelled"] == stats["errors"] == accounting["records_error_dropped"] == 0
        and stats["sent"] == stats["completed"] == len(records) == export["request_count"]["avg"],
        "fleet replay has missing, failed or cancelled requests",
    )
    start, stop = stats["send_ns"]
    deadline = min(stats["end_ns"], drain_deadline(stop, phases[0]["grace_period"]))
    require(abs(stats["timer_drift_ns"]) <= 2_000_000, "send window drift exceeds 2 ms")
    for record in records:
        meta = record["metadata"]
        require(
            not failed_request(record)
            and start <= meta["request_start_ns"] <= stop
            and meta["request_start_ns"] < meta["request_end_ns"] <= deadline,
            "cancelled, skipped or out-of-window profiling record",
        )


def load_check(log: str, conc: int) -> None:
    """The client must have opened every requested lane over the full corpus."""
    built = re.findall(r"TrajectorySource: built (\d+) trajectories from (\d+) traces", log)
    slots = re.findall(
        r"Session-tree slots for phase profiling: peak_open=(\d+) \(target concurrency (\d+)\)",
        log,
    )
    require(
        built == [(str(conc), TRACES)],
        "client did not build the requested trajectories",
    )
    require(
        slots == [(str(conc), str(conc))],
        "client did not reach the requested concurrency",
    )


def scrapes(run: Path, stage: str) -> dict[str, str]:
    fleet = run / f"metrics.{stage}.json"
    if fleet.is_file():
        return read(fleet)
    return {"server": (run / f"metrics.{stage}.prom").read_text()}


def realized_acceptance(run: Path) -> float:
    before, after = scrapes(run, "before"), scrapes(run, "after")
    require(before.keys() == after.keys(), "metrics endpoints changed")
    reading = spec_decode.READERS["sglang"](spec_decode.increase(before, after))
    if reading is None or reading[1] <= 0:
        raise ValueError("no speculative counters")
    accepted, steps = reading
    return 1 + accepted / steps


def fleet_traffic(run: Path, layout: Json) -> dict[str, float]:
    """Requests completed by every fleet worker."""
    before, after = scrapes(run, "before"), scrapes(run, "after")
    urls = {w["name"]: f"http://{w['head_ip']}:{w['port']}/metrics" for w in layout["workers"]}
    require(set(urls.values()) == before.keys() == after.keys(), "fleet scrapes incomplete")
    traffic = {}
    for name, url in urls.items():
        delta = spec_decode.increase({url: before[url]}, {url: after[url]})
        series = delta.get("sglang:num_requests", []) + delta.get("sglang_num_requests", [])
        traffic[name] = sum(value for _, value in series)
    return traffic


def missing_markers(run: Path, cfg: Json, layout: Json) -> list[str]:
    """Engagement messages that an enabled option should have logged on each worker."""
    reviewed = yaml.safe_load((HERE / "reviewed.yaml").read_text()) or {}
    table = reviewed.get("expect") or {}
    every = reviewed.get("expect_every_rank") or {}
    hosts = {}
    roles = dict(cfg["official"]["roles"])
    if "ergo_fleet" in cfg["official"]:
        lead = "decode0" if "decode" in roles else "agg0"
        logs = []
        variant = cfg["official"]["ergo_fleet"].get("variant")
        for w in layout["workers"]:
            key = w["role"]
            if variant and w["idx"] >= variant["first"]:
                key = "variant"
                roles[key] = variant
            # Each attention-DP group logs on its own first host.
            groups = roles[w["role"]].get("args", {}).get("attn-dp-size", 1)
            span = len(w["nodes"]) // groups
            for i in range(groups):
                rank = w["first"] + i * span
                hosts[w["name"] + (f"/dp{i}" if groups > 1 else "")] = range(rank + 1, rank + span)
                logs.append(
                    (
                        w["name"] + (f"/dp{i}" if groups > 1 else ""),
                        key,
                        "server.log" if w["name"] == lead and not i else f"server-rank{rank}.log",
                    )
                )
    else:
        logs = [("agg", "agg", "server.log")]
        hosts["agg"] = range(1, len(layout.get("servers", [])))
    missing = []
    for name, role, log in logs:
        env = roles[role]["env"]
        wanted = [m for k, m in table.items() if env.get(k, "0") not in ("0", "")]
        if wanted:
            text = (run / log).read_text(errors="replace")
            missing += [f"{name}: {m}" for m in wanted if m not in text]
        patterns = [m for k, m in every.items() if env.get(k, "0") not in ("0", "")]
        if patterns:
            # Options that fall back rank by rank must engage on all four ranks of every host.
            for i, part in enumerate([log, *(f"server-rank{r}.log" for r in hosts[name])]):
                text = (run / part).read_text(errors="replace")
                for m in patterns:
                    ranks = {
                        r
                        for line in text.splitlines()
                        if re.search(m, line)
                        for r in re.findall(r"\bTP(\d+)\b", line.split("]")[0])
                    }
                    if len(ranks) < 4:
                        missing.append(f"{name} host {i}: {m} on {len(ranks)} of 4 ranks")
    return missing


def fallbacks(run: Path) -> list[str]:
    """Log messages showing that an enabled option fell back to another path."""
    reviewed = yaml.safe_load((HERE / "reviewed.yaml").read_text()) or {}
    patterns = reviewed.get("fallbacks") or []
    if not patterns:
        return []
    pattern = re.compile("|".join(f"(?:{p})" for p in patterns))
    found = {}
    for log in sorted(run.glob("server*.log")):
        text = log.read_text(errors="replace")
        if pattern.search(text):
            for line in text.splitlines():
                if pattern.search(line):
                    found.setdefault(log.name, line.split("] ", 1)[-1].strip()[:160])
                    break
    return [f"{log}: {line}" for log, line in found.items()]


def finished(run: Path) -> None:
    for name in ("exit", "controller.status", "client.status"):
        require((run / name).read_text().strip() == "0", f"{run.name}: {name} is not 0")


def timed(run: Path) -> Json:
    """Verify one full-window deployment and recompute its score from the raw export."""
    finished(run)
    cfg, mode, layout = (
        read(run / n) for n in ("reference.json", "server-mode.json", "layout.json")
    )
    require(cfg["ergo_mode"] == mode["mode"] == "agentx", "not a timed deployment")
    client = run / "client"
    status, meta = read(client / "status.json"), read(client / "metadata.json")
    require(
        status["replay_rc"] == status["score_rc"] == 0 and status["signal"] is None,
        "replay or scoring failed",
    )
    job = mode["slurm_job_id"]
    require(job == status["job_id"] == meta["job_id"], "client job mismatch")
    require(
        cfg["key"] == status["point"] == meta["point"] == mode["point"],
        "point mismatch",
    )
    require(meta["reference_sha256"] == digest(run / "reference.json"), "reference mismatch")
    env = meta["env"]
    conc = int(cfg["client_env"]["CONC"])
    require(env["CONC"] == str(conc) and env["DURATION"] == str(WINDOW), "client settings")
    require(
        env["RECIPE_FINGERPRINT"] == cfg["client_env"]["RECIPE_FINGERPRINT"],
        "client fingerprint",
    )
    out = client / f"conc_{conc}"
    argv = meta["argv"]
    require(
        argv == shlex.split((out / "benchmark_command.txt").read_text()),
        "command mismatch",
    )
    require(option(argv, "--benchmark-duration") == str(WINDOW), "window argument")
    require(option(argv, "--concurrency") == str(conc), "concurrency argument")
    require(option(argv, "--warmup-grace-period") == str(WINDOW), "warmup grace argument")
    is_fleet = "ergo_fleet" in cfg["official"]
    if is_fleet:
        require(
            option(argv, "--benchmark-grace-period")
            == env.get("AIPERF_BENCHMARK_GRACE_PERIOD")
            == cfg["client_env"].get("AIPERF_BENCHMARK_GRACE_PERIOD")
            == "480",
            "benchmark grace argument",
        )
    require("--random-seed" not in argv, "non-default seed")
    require(
        json.loads(option(argv, "--extra-inputs"))
        == {
            "temperature": 1,
            "top_p": 0.99,
            "chat_template_kwargs": {"thinking": True},
        },
        "sampling settings",
    )

    block = mode["block_size"]
    target = golden(cfg, block)
    require(
        float(cfg["golden_acceptance_length"]) == target,
        "acceptance differs from curve",
    )
    require(
        float(mode["simulation"]["SGLANG_SIMULATE_ACC_LEN"]) == target,
        "launched acceptance",
    )

    scores = list(client.glob("*_conc*.json"))
    require(len(scores) == 1, "expected one score")
    art = out / "aiperf_artifacts"
    listed = set((client / "SHA256SUMS").read_text().splitlines())
    for path in (
        scores[0],
        client / "metadata.json",
        client / "status.json",
        out / "benchmark.log",
        art / "profile_export.jsonl",
        art / "profile_export_aiperf.json",
    ):
        require(
            f"{digest(path)}  ./{path.relative_to(client)}" in listed,
            f"checksum {path.name}",
        )
    log = (out / "benchmark.log").read_text()
    stats = phase(log)
    load_check(log, conc)
    with contextlib.redirect_stdout(io.StringIO()):
        errors = validate_result(art, float(env["AIPERF_FAILED_REQUEST_THRESHOLD"]))
    require(not errors, f"official validation failed: {errors}")
    records, accounting = load_records_with_accounting(art / "profile_export.jsonl")
    export = read(art / "profile_export_aiperf.json")
    require(meta["agentx"] == export["aiperf_version"] == AGENTX, "wrong AgentX version")
    if is_fleet:
        check_fleet_replay(log, stats, records, accounting, export)
    fresh = round_floats(
        build_result(
            records,
            export,
            {},
            env,
            request_accounting=accounting,
        )
    )
    stored = read(scores[0])
    for key in (
        "conc",
        "num_gpus",
        "tp",
        "ep",
        "disagg",
        "recipe_fingerprint",
        "request_accounting",
    ):
        require(fresh[key] == stored[key], f"recomputed {key} differs")
    for key in ("latency", "throughput"):
        require(
            fresh["request_metrics"][key] == stored["request_metrics"][key],
            f"recomputed {key} differs",
        )
    require(stored["recipe_fingerprint"] == env["RECIPE_FINGERPRINT"], "score fingerprint")
    require(
        stored["num_gpus"] == cfg["physical_gpus"] == layout["physical_gpus"],
        "score denominator differs from serving GPUs",
    )
    if layout["client"] not in layout["servers"]:
        require(env.get("CUDA_VISIBLE_DEVICES") == "", "dedicated client can see GPUs")
    source = mode["build_source"]
    baseline = cfg["key"].endswith("baselinefinal")
    require(
        source["InferenceX"] == cfg["infx_revision"] == meta["infx_revision"]
        and source["baseline"] is baseline
        and all(
            source[repo]["commit"] == pin for repo, pin in load_pins(baseline=baseline).items()
        ),
        "server sources differ from the pinned release",
    )
    realized = realized_acceptance(run)
    deviation = abs(realized / target - 1)
    require(
        deviation <= MAX_DEVIATION,
        f"realized acceptance {realized:.4f} vs golden {target}",
    )
    review = []
    if deviation > REVIEW_DEVIATION:
        review.append("realized acceptance deviates from golden")
    if accounting["records_error_dropped"] or stats["errors"]:
        review.append("failed requests")
    if stats["cancelled"] > max(2, conc // 6 + 2):
        review.append("many drain cancellations")
    latency = stored["request_metrics"]["latency"]
    fleet = dict(layout=f"TP{stored['tp']} EP{stored['ep']}")
    roles = cfg["official"]["roles"].values()
    if any(r["env"].get("SGLANG_OPT_ERGO_EP8_REPLICAS", "0") != "0" for r in roles):
        text = (run / "server.log").read_text(errors="replace")
        rounds = {int(n) for n in re.findall(r"dynamic replica selection (\d+)", text)}
        fleet["replica_selections"] = max(rounds, default=0)
        if len(rounds) < 2:
            review.append("expert replicas were not refreshed after the first selection")
    for name, role in cfg["official"]["roles"].items():
        if role["env"].get("SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL", "0") != "0":
            placed = run / ("server-rank0.log" if name == "prefill" else "server.log")
            text = placed.read_text(errors="replace")
            rounds = {int(n) for n in re.findall(r"Ergo expert balance round (\d+)", text)}
            fleet["placement_rounds"] = max(rounds, default=0)
            if len(rounds) < 2:
                review.append("expert placement was not refreshed after the first round")
    if "ergo_fleet" in cfg["official"]:
        fleet.pop("layout")
        fleet.update(layout=cfg["layout_label"], worker_requests=fleet_traffic(run, layout))
        if cfg["client_env"]["KV_OFFLOADING"] == "dram":
            fleet["offload"] = offload.audit(run, cfg, layout)
            require(
                env["KV_OFFLOAD_DRAM_SIZE"] == fleet["offload"]["declared"]
                and fresh["kv_offload_dram_gb"] == stored["kv_offload_dram_gb"],
                "scored offload pool differs from the declaration",
            )
        if not all(fleet["worker_requests"].values()):
            review.append("a fleet worker served no requests")
        variant = cfg["official"]["ergo_fleet"].get("variant")
        if variant:
            done = fleet["worker_requests"]
            moved = sum(done[w["name"]] for w in layout["workers"] if w["idx"] >= variant["first"])
            fleet["variant_share"] = round(moved / max(sum(done.values()), 1), 4)
    review += [f"missing log marker {m}" for m in missing_markers(run, cfg, layout)]
    review += [f"fallback logged in {m}" for m in fallbacks(run)]
    return dict(
        job=job,
        point=cfg["key"].removesuffix("final"),
        score=str(scores[0]),
        conc=conc,
        serving_gpus=stored["num_gpus"],
        reserved_gpus=layout["allocated_gpus"],
        **fleet,
        dspark_depth=block,
        golden_acceptance=target,
        realized_acceptance=round(realized, 4),
        tail=dict(
            p95_full_response_itl_s=latency["full_response_itl"].get("p95"),
            p95_ttft_s=latency["ttft"].get("p95"),
            p99_full_response_itl_ms=export.get("full_response_inter_token_latency", {}).get("p99"),
            p99_ttft_ms=export.get("time_to_first_token", {}).get("p99"),
            max_ttft_ms=export.get("time_to_first_token", {}).get("max"),
            p90_e2e_norm_intvty=latency.get("e2e_norm_intvty", {}).get("p90"),
        ),
        review=review,
        dropped_errors=accounting["records_error_dropped"],
        recipe_fingerprint=stored["recipe_fingerprint"],
        commits={
            "InferenceX": source["InferenceX"],
            "sglang": source["sglang"]["commit"],
            "sgl-nvidia-mega": source["sgl-nvidia-mega"]["commit"],
        },
        **stats,
    )


def pair(run: Path, native: Path) -> Json:
    result = timed(run)
    finished(native)
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(HERE / "quality/compare_runs.py"),
            str(run),
            str(native),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    verdict = read(native / "quality/quality.json")
    require(verdict["status"] == "pass", "native validation failed")
    require(verdict["concurrency"] == result["conc"], "native concurrency differs")
    require(
        verdict["agentx_version"] == AGENTX
        and verdict["speed"]["curve"] == CURVE.stem
        and verdict["speed"]["golden_acceptance_length"] == result["golden_acceptance"],
        "Native protocol differs from timed replay",
    )
    if "offload" in result:
        other = offload.audit(native, read(native / "reference.json"), read(native / "layout.json"))
        require(other == result["offload"], "Native and timed offload capacities differ")
    result["native"] = dict(
        job=verdict["job_id"],
        acceptance=verdict["speed"]["acceptance_length"],
        acceptance_ratio=verdict["speed"]["ratio"],
        gsm8k=verdict["gsm8k"]["score"],
        gsm8k_flexible=verdict["gsm8k"]["flexible"],
        gpqa_diamond=verdict["gpqa_diamond"].get("score"),
    )
    return result


def reproduced(first: Json, again: Json, targets: list[int], baselines: list[Path]) -> Json:
    """Levels reached against the same target by both deployments of one locked recipe."""
    require(first["commits"] == again["commits"], "reproduction used other commits")
    require(first["point"] == again["point"], "reproduction used another point")
    require(first["recipe_fingerprint"] == again["recipe_fingerprint"], "recipe changed")
    jobs = [first["job"], first["native"]["job"], again["job"], again["native"]["job"]]
    require(len(set(jobs)) == 4, "reproduction must be an independent deployment")
    report = compare(
        [Path(first["score"]), Path(again["score"])],
        baselines=baselines,
        targets=targets,
    )
    a, b = report["gb300"]
    levels = {
        c: sorted(set(a["targets"][c]["matched_levels"]) & set(b["targets"][c]["matched_levels"]))
        for c in targets
    }
    return dict(first=first, reproduction=again, levels=levels, comparison=report["gb300"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("timed", help="check one timed deployment")
    one.add_argument("run", type=Path)
    two = sub.add_parser("pair", help="check a timed deployment and its native twin")
    two.add_argument("run", type=Path)
    two.add_argument("native", type=Path)
    full = sub.add_parser("report", help="count levels reproduced across a locked selection")
    full.add_argument(
        "selection",
        type=Path,
        help='JSON list of {"targets": [..], "first": [timed, native], "reproduction": [..]}',
    )
    full.add_argument("--baseline", action="append", type=Path, default=[])
    full.add_argument("--revision", required=True, help="full InferenceX commit under test")
    args = parser.parse_args()
    try:
        if args.action == "timed":
            out: Json = timed(args.run)
        elif args.action == "pair":
            out = pair(args.run, args.native)
        else:
            pins = {"InferenceX": args.revision, **load_pins(baseline=False)}
            rows, covered = [], {level: set() for level in LEVELS}
            for entry in json.loads(args.selection.read_text()):
                root = args.selection.parent
                first = pair(*(root / p for p in entry["first"]))
                again = pair(*(root / p for p in entry["reproduction"]))
                require(first["commits"] == pins, f"{first['point']} used other commits")
                row = reproduced(first, again, entry["targets"], args.baseline)
                for c, levels in row["levels"].items():
                    for level in levels:
                        covered[level].add(c)
                rows.append(row)
            out = dict(
                commits=pins,
                coverage={level: f"{len(hits)}/{len(TARGETS)}" for level, hits in covered.items()},
                covered={level: sorted(hits) for level, hits in covered.items()},
                selections=rows,
            )
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"qualification failed: {exc}\n")
    print(json.dumps(out, default=str, indent=2))


if __name__ == "__main__":
    main()
