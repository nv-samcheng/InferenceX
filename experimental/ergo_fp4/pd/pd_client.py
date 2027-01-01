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

MODEL_DIR = os.environ["MODEL_DIR"]
LOADER = "semianalysis_cc_traces_weka_062126"
HOST_MEMORY_MIB = 920000
POINT = re.compile(r"(?:p[48]x[1-9]d[48]x[1-9]|a8x[2-9])c([1-9][0-9]*)[a-z]*")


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


def roles(layout: Mapping[str, Any]) -> list[str]:
    """Worker roles in layout order: prefill and decode, or the pool's agg."""
    return list(dict.fromkeys(w["role"] for w in layout["workers"]))


def endpoints(layout: Mapping[str, Any], role: str) -> list[str]:
    return [f"{w['ips'][0]}:{w['port']}" for w in layout["workers"] if w["role"] == role]


def endpoint_env(layout: Mapping[str, Any]) -> dict[str, str]:
    router = layout["router"]
    env = dict(SRT_FRONTEND_HOST=router["ip"], SRT_FRONTEND_PORT=str(router["port"]))
    if roles(layout) == ["agg"]:
        env["SRT_AGG_ENDPOINTS"] = ",".join(endpoints(layout, "agg"))
    else:
        env.update(
            SRT_PREFILL_ENDPOINTS=",".join(endpoints(layout, "prefill")),
            SRT_DECODE_ENDPOINTS=",".join(endpoints(layout, "decode")),
        )
    return env


def pinned_argv(
    cfg: Mapping[str, Any], layout: Mapping[str, Any], agentx: str, artifacts: str
) -> list[str]:
    """The rendered command with its router and worker placeholders bound to this layout."""
    router = layout["router"]
    urls = {f"http://ROUTER:{router['port']}": f"http://{router['ip']}:{router['port']}"}
    for role in roles(layout):
        for i, endpoint in enumerate(endpoints(layout, role)):
            placeholder = f"http://{role.upper()}{i}:{cfg['worker_port']}/metrics"
            urls[placeholder] = f"http://{endpoint}/metrics"
    return [agentx] + [
        urls.get(s, s)
        .replace("/path/to/Ergo", MODEL_DIR)
        .replace("/output/aiperf_artifacts", artifacts)
        for s in cfg["example_argv"][1:]
    ]


def plan_for(
    point: str,
    cfg: Mapping[str, Any],
    layout: Mapping[str, Any],
    base: Mapping[str, str],
    result: Path,
    runtime: Runtime,
) -> tuple[run.Plan, dict[str, str], list[str]]:
    require(cfg["key"] == point and cfg["ergo_mode"] == "agentx", "point mismatch")
    env = {**base, **cfg["client_env"], **cfg["official"]["benchmark"]["env"]}
    pooled = roles(layout) == ["agg"]
    require(
        env["IS_MULTINODE"] in ("1", "true") and env["DISAGG"] == ("false" if pooled else "true"),
        "invalid topology",
    )
    hosts = {
        role: sum(len(w["nodes"]) for w in layout["workers"] if w["role"] == role)
        for role in roles(layout)
    }
    memory = dict(INFERENCEX_WORKER_MEMORY_MIB=str(HOST_MEMORY_MIB * sum(hosts.values())))
    if not pooled:
        memory["INFERENCEX_DECODE_MEMORY_MIB"] = str(HOST_MEMORY_MIB * hosts["decode"])
    env.update(
        endpoint_env(layout),
        IS_MULTINODE="true",
        RESULT_DIR=str(result),
        AGENTIC_OUTPUT_DIR=str(result),
        RESULT_FILENAME=point,
        **memory,
        TOKENIZER=MODEL_DIR,
        AIPERF_RUNTIME_DIR=str(runtime.root),
        AIPERF_FAILED_REQUEST_THRESHOLD="0.10",
        REQUIRE_POWER="0",
    )
    plan = run.Plan.from_env(env)
    require(env["ENABLE_AGENTX_POWER"] == "1" and plan.power == "missing", "power contract")
    match = POINT.fullmatch(point)
    require(
        match is not None
        and int(match.group(1)) == plan.replay.concurrency
        and _gpu_shape(env)[1] == cfg["physical_gpus"] == layout["physical_gpus"],
        "service GPU count/concurrency",
    )
    require(
        plan.replay.duration == 3600
        and plan.replay.warmup_grace_period == "3600"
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
    expected = pinned_argv(cfg, layout, str(runtime.agentx), str(plan.replay.artifact_dir))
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


def serving(root: Path, layout: Mapping[str, Any]) -> bool:
    workers = [root / w["name"] for w in layout["workers"]]
    return (
        all((d / "server.ready").is_file() and not (d / "server.stop").exists() for d in workers)
        and (root / "router.ready").is_file()
    )


def main(mode: str) -> int:
    point, job = os.environ["POINT"], os.environ["SLURM_JOB_ID"]
    source = Path(os.environ["RELEASE"]) / "reference" / f"{point}.json"
    cfg = json.loads(source.read_text())
    root = Path(os.environ["RUN"])
    layout = json.loads((root / "layout.json").read_text())
    result = root / "client"
    runtime = Runtime(Path(os.environ["AX"]))
    require(
        mode == "render"
        or (
            socket.gethostname().split(".")[0] == layout["client"]
            and os.environ["CUDA_VISIBLE_DEVICES"] == ""
        ),
        "client placement",
    )
    plan, env, argv = plan_for(point, cfg, layout, dict(os.environ), result, runtime)
    meta = dict(
        point=point,
        job_id=job,
        templates=cfg["templates"],
        reference_sha256=digest(source),
        layout_sha256=digest(root / "layout.json"),
        physical_gpus=cfg["physical_gpus"],
        role_gpus={
            r: sum(w["tp"] for w in layout["workers"] if w["role"] == r) for r in roles(layout)
        },
        recipe_fingerprint_source=(
            f"SHA-256 of the {'pool' if roles(layout) == ['agg'] else 'PD'} SRT configuration"
            " and benchmark environment"
        ),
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
    require(
        sys.version_info[:2] == (3, 11)
        and meta["agentx"] == "1.0.14"
        and platform.machine() == "aarch64",
        "unexpected client platform",
    )
    require(Path(MODEL_DIR, "tokenizer.json").is_file(), "missing tokenizer")
    meta["installed_sha256"] = digest(runtime.root / "installed.txt")
    meta["weka_sha256"] = digest(result / "weka.json")
    meta["tokenizer_sha256"] = digest(Path(MODEL_DIR, "tokenizer.json"))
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
    require(serving(root, layout), "server unavailable")
    plan.result_dir.mkdir()
    # KV capacity in the score comes from the decode head, which holds the served context, or
    # from the first pool worker, as every pool worker serves the same recipe.
    scored = next(w["name"] for w in layout["workers"] if w["role"] in ("decode", "agg"))
    (plan.result_dir / "server.log").symlink_to(f"../../{scored}/server.log")
    require(
        [p.resolve() for p in find_server_log_paths(plan.result_dir)]
        == [(root / scored / "server.log").resolve()],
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
