"""Run InferenceX's one-point AgentX plan with pre-staged offline dependencies."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shlex
import socket
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from infx.bench import proc
from infx.bench.agentic import run
from infx.bench.agentic.replay import replay_argv
from infx.bench.agentic.venv import Runtime
from infx.results.agentic import _gpu_shape
from infx.results.agentic.artifacts import find_server_log_paths

LOADER = "semianalysis_cc_traces_weka_062126"


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path: Path, data: object) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan_for(
    point: str,
    cfg: Mapping[str, Any],
    base: Mapping[str, str],
    result: Path,
    host: str,
    port: str,
    runtime: Runtime,
    layout: Mapping[str, Any] | None = None,
) -> tuple[run.Plan, dict[str, str], list[str]]:
    require(cfg["key"] == point and cfg["ergo_mode"] == "agentx", "point mismatch")
    env = {**base, **cfg["client_env"], **cfg["official"]["benchmark"]["env"]}
    require(env["EVAL_ONLY"] == "false", "expected a timed profile")
    require(env["IS_MULTINODE"] in ("1", "true"), "invalid topology")
    roles = cfg["official"]["roles"]
    fleet = cfg["official"].get("ergo_fleet")
    moved = {"HEAD:30000": f"{host}:{port}"}
    if fleet:
        require(
            layout is not None and host == layout["hosts"][0] and port == str(layout["router_port"]),
            "fleet layout",
        )
        serving = sum(roles[r]["nodes"] * n for r, n in fleet["workers"].items())
        topology = {}
        for role in fleet["workers"]:
            group = [w for w in layout["workers"] if w["role"] == role]
            require(len(group) == fleet["workers"][role], "fleet worker count")
            topology[f"SRT_{role.upper()}_ENDPOINTS"] = ",".join(
                f"{w['head_ip']}:{w['port']}" for w in group
            )
            for w in group:
                moved[f"W{w['name'].upper()}:30000"] = f"{w['head_ip']}:{w['port']}"
        moved = {"HEAD:8000": f"{host}:{port}", **moved}
        if "decode" in roles:
            topology["INFERENCEX_DECODE_MEMORY_MIB"] = str(
                920000 * roles["decode"]["nodes"] * fleet["workers"]["decode"]
            )
    else:
        serving = roles["agg"]["nodes"]
        topology = {"SRT_AGG_ENDPOINTS": f"{host}:{port}"}
    env.update(
        IS_MULTINODE="true",
        RESULT_DIR=str(result),
        AGENTIC_OUTPUT_DIR=str(result),
        RESULT_FILENAME=point,
        SRT_FRONTEND_HOST=host,
        SRT_FRONTEND_PORT=port,
        INFERENCEX_WORKER_MEMORY_MIB=str(920000 * serving),
        **topology,
        TOKENIZER=base["MODEL_DIR"],
        AIPERF_RUNTIME_DIR=str(runtime.root),
        AIPERF_FAILED_REQUEST_THRESHOLD="0.10",
        REQUIRE_POWER="0",
    )
    plan = run.Plan.from_env(env)
    require(env["ENABLE_AGENTX_POWER"] == "1" and plan.power == "missing", "power contract")
    gpu_count = _gpu_shape(env)[1]
    prefix = "fleet" if fleet else f"tp{gpu_count}"
    require(
        gpu_count == cfg["physical_gpus"]
        and re.fullmatch(f"{prefix}c{plan.replay.concurrency}[a-z]*", point) is not None,
        "service GPU count/concurrency",
    )
    require(
        plan.replay.duration == 3600
        and plan.replay.warmup_grace_period == "3600"
        and (not fleet or plan.replay.benchmark_grace_period == "480")
        and plan.replay.loader == LOADER
        and not plan.replay.unsafe_override
        and plan.chat_budget is None,
        "invalid replay configuration",
    )
    require(
        env["AIPERF_EXPERIMENTAL_FAST"] == "0"
        and env["THINKING_MODE"] == "thinking_on"
        and env["AIPERF_HTTP_TCP_USER_TIMEOUT"] == "900000"
        and plan.required_metric_prefix == "sglang:",
        "benchmark defaults",
    )
    argv = replay_argv(plan.replay, runtime.agentx)
    pattern = re.compile("|".join(map(re.escape, moved)))
    expected = [str(runtime.agentx)] + [
        pattern.sub(lambda m: moved[m[0]], s)
        .replace("/path/to/Ergo", base["MODEL_DIR"])
        .replace("/output/aiperf_artifacts", str(plan.replay.artifact_dir))
        for s in cfg["example_argv"][1:]
    ]
    require(argv == expected, "pinned replay_argv mismatch")
    env.update(
        RESULT_DIR=str(plan.result_dir),
        RESULT_FILENAME=plan.result_filename,
        AGENTIC_OUTPUT_DIR=str(plan.output_dir),
        PYTHONPATH=proc.pythonpath(env),
    )
    return plan, env, argv


@contextlib.contextmanager
def score_output(log: Path) -> Iterator[None]:
    # _score calls external official CLIs. Capture stdout and stderr of each.
    sys.stdout.flush()
    sys.stderr.flush()
    old = [os.dup(1), os.dup(2)]
    with log.open("xb") as stream:
        try:
            for fd in (1, 2):
                os.dup2(stream.fileno(), fd)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd, original in enumerate(old, 1):
                os.dup2(original, fd)
                os.close(original)


def main(mode: str) -> int:
    point, job = os.environ["POINT"], os.environ["SLURM_JOB_ID"]
    source = Path(os.environ["RELEASE"]) / "reference" / f"{point}.json"
    cfg = json.loads(source.read_text())
    root = Path(os.environ["RUN"])
    result = root / "client"
    runtime = Runtime(Path(os.environ["AX"]))
    layout = None
    if "ergo_fleet" in cfg["official"]:
        layout = json.loads((root / "layout.json").read_text())
    plan, env, argv = plan_for(
        point,
        cfg,
        dict(os.environ),
        result,
        os.environ["HEAD"],
        os.environ["PORT"],
        runtime,
        layout,
    )
    # Only the allow-listed clean environment provided by client.sh is present.
    meta = dict(
        point=point,
        job_id=job,
        template=cfg["patch"].get("template", "fleet"),
        reference_sha256=digest(source),
        physical_gpus=cfg["physical_gpus"],
        recipe_fingerprint_source="SHA-256 of standalone SRT configuration and benchmark environment",
        infx_revision=cfg["infx_revision"],
        argv=argv,
        power_contract=plan.power,
        env={k: v for k, v in env.items() if k not in ("OPENAI_API_KEY", "_")},
        host=socket.gethostname(),
        arch=platform.machine(),
        python=platform.python_version(),
    )
    if mode == "render":
        print(json.dumps(meta, sort_keys=True, indent=2))
        return 0
    require(mode in ("stage", "run") and runtime.active(), "unexpected venv or mode")
    meta["agentx"] = importlib.metadata.version("agentx-harness")
    transport = importlib.metadata.distribution("agentx-harness").locate_file(
        "aiperf/transports/base_transports.py"
    )
    meta["transport_sha256"] = digest(transport)
    require(
        sys.version_info[:2] == (3, 11)
        and meta["agentx"] == "1.0.15"
        and meta["transport_sha256"]
        == "3384f8fab4c12f0b0163fc90c3efef2166c0c4494d36279db06082bb4401ce01"
        and platform.machine() == "aarch64",
        "unexpected client platform",
    )
    tokenizer = Path(env["MODEL_DIR"], "tokenizer.json")
    require(tokenizer.is_file(), "missing tokenizer")
    meta["installed_sha256"] = digest(runtime.root / "installed.txt")
    meta["weka_sha256"] = digest(result / "weka.json")
    meta["tokenizer_sha256"] = digest(tokenizer)
    require(
        json.loads((result / "weka.json").read_text())["status"] == "PASS", "dataset not verified"
    )
    if mode == "stage":
        write_json(
            result / "prepared.json", dict(meta, cpus_allowed=sorted(os.sched_getaffinity(0)))
        )
        return 0
    prepared = json.loads((result / "prepared.json").read_text())
    prepared.pop("cpus_allowed")
    require(prepared == meta, "stage and replay environment differ")
    meta["cpus_allowed"] = sorted(os.sched_getaffinity(0))
    require(
        (root / "server.ready").exists() and not (root / "server.stop").exists(),
        "server unavailable",
    )
    plan.result_dir.mkdir()
    (plan.result_dir / "server.log").symlink_to("../../server.log")
    require(
        [p.resolve() for p in find_server_log_paths(plan.result_dir)]
        == [(root / "server.log").resolve()],
        "ambiguous scoring logs",
    )
    (plan.result_dir / "benchmark_command.txt").write_text(shlex.join(argv) + "\n")
    write_json(result / "metadata.json", meta)
    status: dict[str, object] = dict(
        point=point, job_id=job, start_utc=now(), replay_rc=None, score_rc=None, end_utc=None
    )
    status_path = result / "status.json"
    write_json(status_path, status)
    print(f"Starting {point} replay at {status['start_utc']}", flush=True)
    with proc.DeferSignals() as signals:
        rc = proc.tee(argv, plan.result_dir / "benchmark.log", env)
    received: int | None = signals.received
    status.update(replay_rc=rc, replay_end_utc=now(), signal=received)
    write_json(status_path, status)
    if received:
        return 128 + received
    print(f"Replay rc={rc}. Running official InferenceX score.", flush=True)
    try:
        with score_output(result / "score.log"):
            score_rc: int = run._score(plan, str(runtime.python), env, rc)
            status["score_rc"] = score_rc
    except Exception:
        status["score_rc"] = 1
        raise
    finally:
        status["end_utc"] = now()
        write_json(status_path, status)
    print(json.dumps(status, sort_keys=True), flush=True)
    return score_rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
