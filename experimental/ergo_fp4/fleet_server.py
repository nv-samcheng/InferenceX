"""Launch, attest and supervise a fleet of SGLang workers behind one router.

One process runs on each serving host. Global rank 0 also hosts the router and any KV store
master, and publishes readiness for the whole fleet.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import ipaddress
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import server as common

Json = dict[str, Any]
HERE = Path(__file__).resolve().parent
require, publish, utc = common.require, common.publish, common.utc
SGL_ROUTER = "/opt/sglang/bin/sgl-router"
SGL_ROUTER_VERSION = "sgl-router 0.1.0"
SGL_ROUTER_SHA256 = "dfad5d087a58f02d8c90c1ac5e90bfe286b387c16b77762495088fd40a1279e0"
SESSION_ARGS = [
    "--policy", "session_aware", "--session-id-header", "x-correlation-id",
    "--session-idle-secs", "14400",
]
PROXY_KEYS = {"http_proxy", "https_proxy", "all_proxy"}


def read(path: Path) -> Json:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def order(cfg: Json) -> list[str]:
    return sorted(cfg["official"]["roles"], reverse=True)


def lead(cfg: Json) -> str:
    return order(cfg)[-1]


def service_ports(cfg: Json) -> dict[str, int]:
    """Allocate endpoints within each mode's half of the sealed port range."""
    if "port_base" not in cfg:
        # Retain the unsealed reference layout for standalone planner diagnostics.
        return dict(worker=30000, router=8000, store=50051, metrics=9003)
    base = cfg["port_base"]
    require(type(base) is int and 10000 <= base <= 32000 and base % 100 == 0, "port range")
    require(cfg["ergo_mode"] in ("agentx", "native"), "port mode")
    start = base + (100 if cfg["ergo_mode"] == "native" else 0)
    # Leave space for the DP controller above rendezvous and direct KV per-rank sockets.
    return dict(
        router=start,
        store=start + 2,
        metrics=start + 3,
        bootstrap=start + 4,
        fabric=start + 5,
        rendezvous=start + 10,
        nccl=start + 30,
        direct=start + 50,
        worker=start + 90,
    )


def place(cfg: Json, hosts: list[str], ips: list[str]) -> Json:
    """Assign consecutive hosts to each worker in role order."""
    roles, fleet = cfg["official"]["roles"], cfg["official"]["ergo_fleet"]
    require(len(hosts) == len(set(hosts)) == len(set(ips)) == cfg["nodes"], "host inventory")
    for ip in ips:
        address = ipaddress.IPv4Address(ip)
        require(not (address.is_loopback or address.is_unspecified), "unroutable address")
    ports = service_ports(cfg)
    workers, at = [], 0
    for role in order(cfg):
        width = roles[role]["nodes"]
        for i in range(fleet["workers"][role]):
            workers.append(
                dict(
                    role=role,
                    idx=i,
                    name=f"{role}{i}",
                    first=at,
                    nodes=hosts[at : at + width],
                    ips=ips[at : at + width],
                    head_ip=ips[at],
                    port=ports["worker"],
                )
            )
            at += width
    require(
        4 * at == cfg["physical_gpus"] and at + cfg["dedicated_client"] == len(hosts),
        "fleet size",
    )
    return dict(ips=ips, workers=workers, router_ip=ips[0], router_port=ports["router"], ports=ports)


def assignment(layout: Json, rank: int) -> tuple[Json, int]:
    for w in layout["workers"]:
        if w["first"] <= rank < w["first"] + len(w["nodes"]):
            return w, rank - w["first"]
    raise ValueError("rank outside the fleet")


def store_of(cfg: Json) -> Json | None:
    return cfg["official"]["ergo_fleet"].get("kvstore")


def worker_role(cfg: Json, w: Json) -> Json:
    """Settings of one worker. The last workers of an aggregate fleet may run a variant of the role."""
    role = cfg["official"]["roles"][w["role"]]
    variant = cfg["official"]["ergo_fleet"].get("variant")
    if variant and w["idx"] >= variant["first"]:
        return {**role, "args": variant["args"], "env": variant["env"]}
    return role


def launch(cfg: Json, sha: str, layout: Json, rank: int, model: str, draft: str, mode: str) -> Json:
    common.check_fingerprint(cfg)
    w, local = assignment(layout, rank)
    role = worker_role(cfg, w)
    ports = service_ports(cfg)
    require(layout["ports"] == ports and w["port"] == ports["worker"], "unexpected service port")
    if "port_base" in cfg and w["role"] != "agg":
        args = {**role["args"], "disaggregation-bootstrap-port": ports["bootstrap"]}
        env = dict(role["env"])
        if any(key.startswith("SGLANG_OPT_HICACHE_FABRIC_") for key in env):
            env["SGLANG_OPT_HICACHE_FABRIC_PORT"] = str(ports["fabric"])
        direct = "SGLANG_OPT_MOONCAKE_DIRECT_KV"
        if direct in env:
            require("port=" not in env[direct], "unexpected direct KV port")
            env[direct] += f",port={ports['direct']}"
        role = {**role, "args": args, "env": env}
    single = {
        **cfg,
        "official": {**cfg["official"], "roles": {"agg": role}},
        "physical_gpus": 4 * role["nodes"],
    }
    spec = common.launch_payload(
        single, sha, w["head_ip"], w["port"], local, model, draft, mode, ports=ports
    )
    ip = w["ips"][local]
    values = {
        "{HOST_IP}": ip,
        "{HEAD_IP}": w["head_ip"],
        "{WORKER}": str(w["idx"]),
    }
    store = store_of(cfg)
    env = spec["env"]
    if w["role"] == "prefill":
        # Decode hosts are split evenly among the prefill workers.
        lenders = [x for d in layout["workers"] if d["role"] == "decode" for x in d["ips"]]
        share = len(lenders) // cfg["official"]["ergo_fleet"]["workers"]["prefill"]
        values["{DECODE_HOSTS}"] = ",".join(lenders[w["idx"] * share : (w["idx"] + 1) * share])
    if w["role"] != "agg":
        env["MC_TCP_BIND_ADDRESS"] = ip
    if store:
        values["{KV_MASTER}"] = f"{layout['ips'][0]}:{layout['ports']['store']}"
        if w["role"] in store["clients"]:
            env.update(MC_TCP_BIND_ADDRESS=ip, MOONCAKE_LOCAL_HOSTNAME=ip)

    def fill(text: str) -> str:
        for key, value in values.items():
            text = text.replace(key, value)
        return text

    spec.update(
        argv=[fill(a) for a in spec["argv"]],
        env={k: fill(v) for k, v in env.items()},
        worker=w["name"],
        role=w["role"],
        global_rank=rank,
        physical_gpus=cfg["physical_gpus"],
    )
    return spec


def router_spec(spec: Json) -> Json:
    """Limit serving to the reviewed built-in policies, without extra routing inputs."""
    require(
        spec.get("kind") == "sgl-router" and set(spec) <= {"kind", "args"},
        "unknown router setting",
    )
    args = spec.get("args", [])
    require(args in ([], SESSION_ARGS), "unreviewed sgl-router arguments")
    return {"kind": "sgl-router", "args": list(args)}


def router_argv(cfg: Json, layout: Json) -> list[str]:
    router = router_spec(cfg["official"]["ergo_fleet"]["router"])
    return [
        SGL_ROUTER,
        "--model-id",
        common.MODEL,
        "--no-tokenizer",
        "--host",
        "0.0.0.0",
        "--port",
        str(layout["router_port"]),
        "--request-timeout-secs",
        "14400",
        "--stream-idle-timeout-secs",
        "3600",
        "--stale-request-timeout-secs",
        "14400",
        "--retry-max-attempts",
        "1",
        "--disable-circuit-breaker",
        "--shutdown-drain-secs",
        "0",
        "--worker-urls",
        *(f"http://{w['head_ip']}:{w['port']}" for w in layout["workers"]),
        *router["args"],
    ]


def store_argv(cfg: Json, layout: Json, rank: int) -> Json:
    """Commands of the KV store processes on one host. Binary paths are resolved at launch."""
    store = store_of(cfg)
    if not store:
        return {}
    w, local = assignment(layout, rank)
    out: Json = {}
    if rank == 0:
        out["master"] = [
            "mooncake_master",
            f"--rpc_port={layout['ports']['store']}",
            f"--metrics_port={layout['ports']['metrics']}",
            *store["master_args"],
        ]
    size = store["gib_per_rank"].get(w["role"], 0)
    if size and not store["in_process"]:
        out["providers"] = [
            [
                "fleet/kv_provider.py",
                w["ips"][local],
                f"{layout['ips'][0]}:{layout['ports']['store']}",
                str(4 * size / store["segments"]),
                store["protocol"],
                store["devices"],
            ]
        ] * store["segments"]
    return out


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index("--" + name) + 1]


def verify(run: Path, mode: str) -> Json:
    cfg = read(run / "reference.json")
    sha = digest(run / "reference.json")
    layout = read(run / "layout.json")
    hosts = (run / "nodes.txt").read_text().splitlines()
    require(cfg["ergo_build"] == 1 and hosts == layout["hosts"], "unexpected deployment")
    expected = place(cfg, hosts, layout["ips"])
    require(all(layout[k] == v for k, v in expected.items()), "fleet placement mismatch")
    count = cfg["physical_gpus"] // 4
    first = read(run / "server-rank0.json")
    model, draft = (
        flag(first["argv"], "model-path"),
        flag(first["argv"], "speculative-draft-model-path"),
    )
    source = read(run / "build-0.json")["source"]
    policies = cfg["official"].get("ergo_deepgemm", {})
    for rank in range(count):
        name = f"server-rank{rank}"
        spec, started = read(run / f"{name}.json"), read(run / f"{name}.started.json")
        for key, value in launch(cfg, sha, layout, rank, model, draft, mode).items():
            require(spec.get(key) == value, f"{name} spec mismatch in {key}")
        proof = common.build_proof(run, rank, cfg["infx_revision"])
        receipt = read(run / f"build-{rank}.json")
        require(receipt["source"] == source, "server ranks used different sources")
        require(started["build"] == proof == spec["build"], "rank build evidence mismatch")
        require(
            all(spec["infrastructure"][k] == v for k, v in proof.items()),
            "launch commit",
        )
        selected = common.deepgemm_proof(receipt, policies.get(spec["role"]), spec["env"])
        require(
            selected == spec.get("deepgemm", {}) == started.get("deepgemm", {}),
            "DeepGEMM evidence",
        )
        require(
            spec.get("store", {}) == store_argv(cfg, layout, rank),
            f"{name} KV store mismatch",
        )
        if mode == "native":
            require(
                started.get("native_limits") == common.native_limits(spec["env"]),
                f"{name} native limits",
            )
        require(
            spec["hostname"] == hosts[rank] == started["hostname"]
            and spec["slurm_job_id"] == started["slurm_job_id"] == first["slurm_job_id"]
            and started["pid"] > 0
            and started["global_rank"] == rank
            and started["mode"] == mode
            and started["argv_verified"] is True
            and started["config_sha256"] == sha
            and started["simulation"]
            == common.simulation(spec["env"])
            == common.simulation(first["env"]),
            f"{name} attestation mismatch",
        )
        if spec["rank"]:
            continue
        argv = spec["argv"]
        fields = read(run / "workers" / spec["worker"] / "server_info.before.json")["fields"]
        wanted = dict(
            served_model_name=common.MODEL,
            speculative_algorithm="DSPARK",
            model_path=model,
            speculative_draft_model_path=draft,
            speculative_draft_model_revision=common.DRAFT_REVISION,
            speculative_dspark_block_size=int(flag(argv, "speculative-dspark-block-size")),
            tp_size=int(flag(argv, "tensor-parallel-size")),
            ep_size=int(flag(argv, "expert-parallel-size")),
            dtype="bfloat16",
            enable_fp32_lm_head=True,
            kv_cache_dtype="fp8_e4m3",
        )
        if spec["role"] != "agg":
            wanted["disaggregation_mode"] = spec["role"]
        for key, value in wanted.items():
            require(
                fields.get(key) == value,
                f"{spec['worker']} server_info mismatch in {key}",
            )
    router = read(run / "router.json")
    require(
        router["argv"] == router_argv(cfg, layout)
        and router["slurm_job_id"] == first["slurm_job_id"]
        and router["hostname"] == hosts[0]
        and router["pid"] > 0,
        "router evidence mismatch",
    )
    require(
        router["version"] == SGL_ROUTER_VERSION
        and router["sha256"] == {"sgl-router": SGL_ROUTER_SHA256}
        and router["process"]["sha256"] == SGL_ROUTER_SHA256
        and router["process"]["argv"] == router["argv"]
        and router["process"]["proxy_keys"] == []
        and router["process"]["executable"] == router["resolved_path"],
        "wrong sgl-router executable, arguments or proxy environment",
    )
    return dict(
        point=cfg["key"],
        mode=mode,
        servers=count,
        workers=len(layout["workers"]),
        block_size=int(flag(first["argv"], "speculative-dspark-block-size")),
        slurm_job_id=first["slurm_job_id"],
        simulation=common.simulation(first["env"]),
        config_sha256=sha,
        launch_verified=True,
        build_source=source,
    )


def spawn(argv: list[str], log: Path, **kwargs: Any) -> subprocess.Popen[bytes]:
    with log.open("xb") as out:
        return subprocess.Popen(
            argv, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, **kwargs
        )


def wait_for(test: Any, seconds: float, what: str, signals: list[int], procs: list[Any]) -> None:
    deadline = time.monotonic() + seconds
    while not test():
        if signals or any(p.poll() is not None for p in procs):
            raise RuntimeError(f"interrupted while waiting for {what}")
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        time.sleep(1)


def listening(ip: str, port: int) -> bool:
    try:
        socket.create_connection((ip, port), 3).close()
        return True
    except OSError:
        return False


def store_env(store: Json, ip: str) -> dict[str, str]:
    # Store processes keep the image environment, without transport settings of the engines.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MC_", "MOONCAKE_"))}
    return {
        **common.launch_env({"env": {}}, env),
        "MC_TCP_BIND_ADDRESS": ip,
        **store["provider_env"],
    }


def start_store(
    run: Path, cfg: Json, layout: Json, rank: int, signals: list[int], procs: list[Any]
) -> None:
    store = store_of(cfg)
    if not store:
        return
    for limit, value in (
        (resource.RLIMIT_NOFILE, 1048576),
        (resource.RLIMIT_MEMLOCK, resource.RLIM_INFINITY),
    ):
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass
    plan = store_argv(cfg, layout, rank)
    if "master" in plan:
        home = Path(importlib.util.find_spec("mooncake").submodule_search_locations[0])
        procs.append(
            spawn(
                [str(home / plan["master"][0]), *plan["master"][1:]],
                run / "kvstore-master.log",
                env=store_env(store, layout["ips"][0]),
            )
        )
    wait_for(
        lambda: listening(layout["ips"][0], layout["ports"]["store"]), 900, "KV store master", signals, procs
    )
    if not store["deferred"]:
        mount_store(run, cfg, layout, rank, signals, procs)
        count = cfg["physical_gpus"] // 4
        wait_for(
            lambda: all((run / f"kvstore-{i}.ready").exists() for i in range(count)),
            1800,
            "peer KV store providers",
            signals,
            procs,
        )


def mount_store(
    run: Path, cfg: Json, layout: Json, rank: int, signals: list[int], procs: list[Any]
) -> None:
    env = store_env(store_of(cfg), layout["ips"][rank])
    marks = []
    for i, (script, *args) in enumerate(store_argv(cfg, layout, rank).get("providers", [])):
        marks.append(Path(os.environ["TMPDIR"]) / f"provider{i}.up")
        procs.append(
            spawn(
                [sys.executable, "-B", str(HERE / script), *args, str(marks[-1])],
                run / f"kvstore-{rank}-{i}.log",
                env=env,
            )
        )
    wait_for(lambda: all(m.exists() for m in marks), 900, "KV store providers", signals, procs)
    (run / f"kvstore-{rank}.ready").touch()


def store_mounted(run: Path, cfg: Json) -> bool:
    return not store_of(cfg) or all(
        (run / f"kvstore-{i}.ready").exists() for i in range(cfg["physical_gpus"] // 4)
    )


def router_process(pid: int) -> Json:
    """Inspect the running binary without retaining any environment values."""
    root = Path("/proc") / str(pid)
    exe = root / "exe"
    variables = (root / "environ").read_bytes().split(b"\0")
    require(b"RUST_LOG=info" in variables, "missing router process environment")
    keys = (os.fsdecode(item.partition(b"=")[0]).lower() for item in variables)
    return {
        "executable": str(exe.readlink()),
        "sha256": digest(exe),
        "argv": [os.fsdecode(x) for x in (root / "cmdline").read_bytes().split(b"\0")[:-1]],
        "proxy_keys": [k for k in keys if k in PROXY_KEYS],
    }


def router_inventory(layout: Json, workers: list[Json]) -> bool:
    """Confirm all static URLs registered with the right role before any client starts."""
    expected = {
        f"http://{w['head_ip']}:{w['port']}": "plain" if w["role"] == "agg" else w["role"]
        for w in layout["workers"]
    }
    return (
        len(workers) == len(expected)
        and {w["url"].rstrip("/"): w["mode"] for w in workers} == expected
        and all(
            (w.get("runtime") or {}).get("registered") and w["runtime"]["healthy"]
            for w in workers
        )
    )


def capture_router(run: Path, layout: Json, stage: str) -> bool:
    ip, port = layout["router_ip"], layout["router_port"]
    workers = common.get(ip, port, "workers")
    metrics = common.get(ip, port, "metrics")
    if workers:
        publish(run / f"router-workers.{stage}.json", workers)
    if metrics:
        publish(run / f"router-metrics.{stage}.prom", metrics)
    return bool(workers and metrics and router_inventory(layout, json.loads(workers)))


def start_router(
    run: Path, cfg: Json, layout: Json, job: str, host: str, signals: list[int]
) -> Any:
    argv = router_argv(cfg, layout)
    env = {
        key: value for key, value in common.launch_env({"env": {}}, os.environ).items()
        if key.lower() not in PROXY_KEYS
    }
    env["RUST_LOG"] = "info"
    exe = Path(SGL_ROUTER).resolve(strict=True)
    sums = {"sgl-router": digest(exe)}
    version = subprocess.check_output([SGL_ROUTER, "--version"], text=True, env=env).strip()
    require(
        version == SGL_ROUTER_VERSION and sums["sgl-router"] == SGL_ROUTER_SHA256,
        "sgl-router differs from the reference image",
    )
    proc = spawn(argv, run / "router.log", cwd=run, env=env)

    def up() -> bool:
        try:
            ip, port = layout["router_ip"], layout["router_port"]
            models = json.loads(common.get(ip, port, "v1/models") or b"{}")
            workers = json.loads(common.get(ip, port, "workers") or b"[]")
        except ValueError:
            return False
        return router_inventory(layout, workers) and any(
            m.get("id") == common.MODEL for m in models.get("data", [])
        )

    try:
        wait_for(up, 600, "router readiness", signals, [proc])
        publish(
            run / "router.json",
            dict(
                argv=argv, version=version, sha256=sums, pid=proc.pid,
                hostname=host, slurm_job_id=job, resolved_path=str(exe),
                process=router_process(proc.pid),
            ),
        )
    except BaseException:
        common.terminate_group(proc)
        raise
    return proc


def gather(run: Path, layout: Json, stage: str) -> None:
    scrapes = {
        f"http://{w['head_ip']}:{w['port']}/metrics": (
            run / "workers" / w["name"] / f"metrics.{stage}.prom"
        ).read_text()
        for w in layout["workers"]
    }
    publish(run / f"metrics.{stage}.json", json.dumps(scrapes).encode())


def supervise(
    run: Path,
    cfg: Json,
    layout: Json,
    spec: Json,
    proc: Any,
    helpers: list[Any],
    signals: list[int],
    result: Json,
) -> None:
    rank, count = spec["global_rank"], cfg["physical_gpus"] // 4
    w, local = assignment(layout, rank)
    home = run / "workers" / w["name"]
    checks = spec["health_check"]
    deadline = time.monotonic() + checks["interval_seconds"] * checks["max_attempts"]
    probe, confirmed = 0.0, False
    deferred = bool((store_of(cfg) or {}).get("deferred"))

    def alive() -> None:
        if signals:
            raise InterruptedError(f"signal {signals[0]}")
        if any(p.poll() is not None for p in (proc, *helpers)):
            raise RuntimeError("engine or helper exited early")
        if any((run / f"server-rank{i}.failed").exists() for i in range(count)):
            raise RuntimeError("failed server rank")

    while True:
        alive()
        now = time.monotonic()
        if not confirmed:
            if now >= deadline:
                raise TimeoutError("SGLang startup timeout")
            if deferred and (home / "ready").exists():
                # Segments mounted after loading do not compete with it for host memory.
                mount_store(run, cfg, layout, rank, signals, helpers)
                deferred = False
            if local == 0 and now >= probe:
                probe = now + checks["interval_seconds"]
                ready = home / "ready"
                if not ready.exists():
                    started = all(
                        (run / f"server-rank{w['first'] + i}.started.json").is_file()
                        for i in range(len(w["nodes"]))
                    )
                    if started and common.ready(home, spec, w["head_ip"], w["port"]):
                        publish(ready, dict(worker=w["name"]))
                if (
                    rank == 0
                    and all(
                        (run / "workers" / x["name"] / "ready").exists() for x in layout["workers"]
                    )
                    and store_mounted(run, cfg)
                ):
                    helpers.append(
                        start_router(
                            run,
                            cfg,
                            layout,
                            spec["slurm_job_id"],
                            spec["hostname"],
                            signals,
                        )
                    )
                    require(capture_router(run, layout, "before"), "missing router inventory")
                    gather(run, layout, "before")
                    publish(run / "server-mode.json", verify(run, spec["mode"]))
                    publish(
                        run / "server.ready",
                        dict(
                            host=layout["router_ip"],
                            port=layout["router_port"],
                            model=common.MODEL,
                            point=spec["point"],
                            mode=spec["mode"],
                            servers=count,
                        ),
                    )
            confirmed = (run / "server.ready").is_file()
            if confirmed:
                result["ready_seen_utc"] = utc()
        if (run / "server.stop").exists():
            require(confirmed or (run / "server.ready").is_file(), "stop before readiness")
            break
        time.sleep(1)
    result.update(stop_seen_utc=utc(), alive_at_stop=True)
    if rank == 0:
        # Capture counters before the shutdown barrier releases any remote worker.
        result["router_post_metrics"] = capture_router(run, layout, "after")
    if local == 0:
        result["post_metrics"] = common.capture(home, spec, w["head_ip"], w["port"], "after")
    publish(run / f"server-rank{rank}.alive.json", result)
    limit = time.monotonic() + 50
    while not all((run / f"server-rank{i}.alive.json").is_file() for i in range(count)):
        if signals or time.monotonic() >= limit:
            raise TimeoutError("shutdown barrier incomplete")
        time.sleep(0.25)
    if rank == 0:
        try:
            gather(run, layout, "after")
            publish(run / "server.snapshots.done", {"post_metrics": True})
        except OSError:
            publish(run / "server.snapshots.done", {"post_metrics": False})


def serve(opt: argparse.Namespace) -> None:
    rank, job, run = (
        int(os.environ["SLURM_PROCID"]),
        os.environ["SLURM_JOB_ID"],
        opt.run_dir,
    )
    prefix = f"server-rank{rank}"
    node = socket.gethostname().split(".")[0]
    signals: list[int] = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda n, f: signals.append(n))
    result: Json = dict(
        global_rank=rank,
        hostname=node,
        slurm_job_id=job,
        start_utc=utc(),
        alive_at_stop=False,
    )
    proc, helpers = None, []
    try:
        cfg, layout = read(run / "reference.json"), read(run / "layout.json")
        sha = digest(run / "reference.json")
        require(sha == digest(opt.config), "reference differs from verified batch release")
        spec = launch(cfg, sha, layout, rank, opt.model, opt.draft, opt.mode)
        require(
            spec["point"] == os.environ["POINT"]
            and layout["hosts"][rank] == node
            and layout["ips"][rank] == socket.gethostbyname(node)
            and cfg["physical_gpus"] == 4 * int(os.environ["SERVERS"]),
            "server placement mismatch",
        )
        require(
            not any((run / f).exists() for f in ("server.ready", "server.stop", f"{prefix}.json")),
            "stale run",
        )
        for path in (opt.model, opt.draft):
            require(Path(path, "config.json").is_file(), "missing local model config")
        parent = {k: v for k, v in os.environ.items() if not k.startswith(("MC_", "MOONCAKE_"))}
        env = common.launch_env(spec, parent)
        receipt = read(run / f"build-{rank}.json")
        require(
            read(HERE / "server-source/manifest.json") == receipt["source"],
            "wrong source bundle",
        )
        require(
            receipt["build_script_sha256"] == digest(HERE / "build_server.py"),
            "wrong builder",
        )
        spec["build"] = common.build_proof(run, rank, cfg["infx_revision"])
        policy = cfg["official"].get("ergo_deepgemm", {}).get(spec["role"])
        selected = common.deepgemm_proof(receipt, policy, spec["env"])
        if selected:
            spec["deepgemm"] = selected
        store = store_argv(cfg, layout, rank)
        if store:
            spec["store"] = store
        keys = (
            "HF_HUB_OFFLINE",
            "HOME",
            "TMPDIR",
            *common.BUILD_ENV,
            "CUDA_VERSION",
            "CUDA_VISIBLE_DEVICES",
        )
        spec.update(
            hostname=node,
            slurm_job_id=job,
            head=opt.head,
            inherited_keys=sorted(
                k for k in env if k.startswith(("SGLANG_", "NCCL_")) and k not in spec["env"]
            ),
            cpus_allowed=sorted(os.sched_getaffinity(0)),
            script_sha256=digest(Path(__file__)),
            infrastructure={k: env[k] for k in keys if k in env},
        )
        publish(run / f"{prefix}.json", spec)
        with (run / f"{prefix}.gpu.json").open("xb") as out:
            subprocess.run(
                ["python3", "-B", str(HERE / "server.py"), "gpu-check"],
                stdout=out,
                env=env,
                timeout=240,
                check=True,
            )
        start_store(run, cfg, layout, rank, signals, helpers)
        if signals or (run / "server.stop").exists():
            raise InterruptedError("cancelled before launch")
        w, local = assignment(layout, rank)
        if local == 0:
            (run / "workers" / w["name"]).mkdir(parents=True)
        # The scorer reads engine metadata from the first generating worker.
        log = "server.log" if w["name"] == lead(cfg) + "0" and local == 0 else f"{prefix}.log"
        proc = spawn(spec["argv"], run / log, env=env)
        result.update(common.attest(spec, proc.pid))
        publish(run / f"{prefix}.started.json", result)
        supervise(run, cfg, layout, spec, proc, helpers, signals, result)
        result["status"] = "STOP_REQUESTED"
    except BaseException as exc:
        result.update(status="FAILED", error=type(exc).__name__)
        publish(run / f"{prefix}.failed", result)
        raise
    finally:
        for helper in helpers:
            try:
                os.killpg(helper.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if proc is not None:
            result["engine_returncode"] = common.terminate_group(proc)
        for helper in helpers:
            try:
                helper.wait(timeout=2)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(helper.pid, signal.SIGKILL)
                helper.wait(timeout=15)
        result["signals"] = signals
        publish(run / f"{prefix}.exit.json", result)


def role_of(config: Path, rank: int) -> str:
    cfg = read(config)
    for role in order(cfg):
        width = (
            cfg["official"]["roles"][role]["nodes"] * cfg["official"]["ergo_fleet"]["workers"][role]
        )
        if rank < width:
            return role
        rank -= width
    raise ValueError("rank outside the fleet")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "role":
        print(role_of(Path(sys.argv[2]), int(sys.argv[3])))
    elif sys.argv[1] == "place":
        target = Path(sys.argv[2])
        current = read(target / "layout.json")
        hosts = current["hosts"]
        current.update(
            place(
                read(target / "reference.json"),
                hosts,
                [socket.gethostbyname(h) for h in hosts],
            )
        )
        (target / "layout.json").write_text(json.dumps(current, indent=2) + "\n")
    else:
        raise SystemExit("usage: fleet_server.py role CONFIG RANK | place RUN")
