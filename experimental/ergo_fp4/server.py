from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import importlib.metadata
import json
import os
import platform
import re
import signal
import socket
import subprocess
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

Json = dict[str, Any]

MODEL = "Amazon-FMR/Ergo"
REVISION = "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
DRAFT_REVISION = "dd6ea892381880c614a3b6167efb37ebd6dc781f"
BONUS = "SGLANG_OPT_DSPARK_SIM_BONUS_FROM_ACCEPT_PROBS"
STRICT_RUNTIME = "SGLANG_ENABLE_ERGO_STRICT_RUNTIME"
NATIVE_LIMIT_KEYS = ("SGLANG_LOG_ERGO_NATIVE_LIMITS", "SGLANG_MAX_NEW_TOKENS_LIMIT")
UNSET_AT_LAUNCH = {
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "PYTHONOPTIMIZE",
    "XDG_CACHE_HOME",
    "TORCH_EXTENSIONS_DIR",
    "SGLANG_CACHE_DIR",
    "SGLANG_JIT_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "CUTE_DSL_CACHE_DIR",
    "SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_BUILD_DIR",
    "SGLANG_DG_CACHE_DIR",
    "DG_JIT_CACHE_DIR",
    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
    "SGLANG_DSPARK_USE_GREEDY_DRAFT",
}
KERNEL_KEYS = ("SGLANG_OPT_ERGO_MEGA_MOE_DP", "SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE")


def simulation(env: Mapping[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k.startswith("SGLANG_SIMULATE_") or k == BONUS}


def launch_env(spec: Json, parent: Mapping[str, str]) -> dict[str, str]:
    require(STRICT_RUNTIME not in spec["env"], "recipe cannot override runtime policy")
    # Ignore ambient simulation settings.
    result = dict(parent)
    for key in simulation(parent):
        del result[key]
    # Pin both launch controls to the recipe, including absent settings.
    for key in NATIVE_LIMIT_KEYS:
        result.pop(key, None)
    result.update(spec["env"])
    require(not UNSET_AT_LAUNCH.intersection(result), "unexpected Python, cache or draft override")
    return result


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def check_fingerprint(cfg: Json) -> None:
    recipe = cfg["official"]
    client = cfg["client_env"].copy()
    # Both services share the timed recipe identity. Check the mode before normalizing it.
    expected = "true" if cfg["ergo_mode"] == "native" else "false"
    require(client["EVAL_ONLY"] == expected, "EVAL_ONLY and deployment mode disagree")
    client["EVAL_ONLY"] = "false"
    fingerprint = client.pop("RECIPE_FINGERPRINT", None)
    canonical = json.dumps([recipe, client], sort_keys=True, separators=(",", ":"))
    require(
        fingerprint == hashlib.sha256(canonical.encode()).hexdigest(),
        "recipe fingerprint does not match the serving and benchmark configuration",
    )


def mode_env(cfg: Json, mode: str, head_ip: str) -> dict[str, str]:
    env = role_env(cfg, mode, head_ip)
    check_fingerprint(cfg)
    return env


def role_env(cfg: Json, mode: str, head_ip: str) -> dict[str, str]:
    recipe = cfg["official"]
    agg = recipe["roles"]["agg"]
    args = agg["args"]
    size = args["speculative-dspark-block-size"]
    env = {**recipe["environment"], **agg["env"], "HEAD_NODE_IP": head_ip}
    require(mode in ("agentx", "native") and cfg["ergo_mode"] == mode, "wrong serving mode")
    require(
        cfg["client_env"]["THINKING_MODE"] == "thinking_on"
        and args["speculative-algorithm"] == "DSPARK"
        and args["speculative-draft-model-path"] == MODEL + "-dspark"
        and args["served-model-name"] == MODEL
        and type(size) is int
        and size > 0,
        "unexpected Ergo recipe",
    )
    require(
        not args.get("speculative-use-block-verification")
        and not args.get("speculative-adaptive")
        and "speculative-accept-threshold-acc" not in args
        and "speculative-accept-threshold-single" not in args,
        "expected standard DSpark verification",
    )
    require(
        args["dtype"] == "bfloat16"
        and args["enable-fp32-lm-head"] is True
        and args["kv-cache-dtype"] == "fp8_e4m3"
        and args.get("swa-kv-cache-dtype", env.get("SGLANG_OPT_SWA_KV_CACHE_DTYPE")) == "bf16",
        "unexpected precision",
    )
    controls = simulation(env)
    if mode == "native":
        for key in controls:
            del env[key]
    else:
        controls.pop(BONUS, None)
        # The recipe builder resolves this value from the InferenceX golden curve.
        length = float(cfg["golden_acceptance_length"])
        require(1 <= length <= size + 1, "invalid acceptance length")
        require(
            controls
            == {
                "SGLANG_SIMULATE_ACC_LEN": f"{length:g}",
                "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
            },
            "expected AgentX golden over DSpark block size",
        )
    return env


BUILD_KEYS = {
    "SGLANG_BUILD_COMMIT": "sglang",
    "SGL_NVIDIA_MEGA_COMMIT": "sgl-nvidia-mega",
}
BUILD_ENV = (*BUILD_KEYS, "VIRTUAL_ENV", STRICT_RUNTIME)


def build_proof(run: Path, rank: int, revision: str) -> dict[str, str]:
    receipt = json.loads((run / f"build-{rank}.json").read_bytes())
    source = receipt["source"]
    require(source["InferenceX"] == revision, "wrong InferenceX revision")
    expected_env = {} if source["baseline"] else {STRICT_RUNTIME: "1"}
    require(receipt["runtime_env"] == expected_env, "wrong runtime policy")
    require(
        receipt["draft_options"] == {"fp8_nextn_moe": False, "greedy_draft": False},
        "unexpected draft options",
    )
    pins = {key: source[repo]["commit"] for key, repo in BUILD_KEYS.items()}
    require(
        all(re.fullmatch("[0-9a-f]{40}", pin) for pin in (*pins.values(), revision)),
        "invalid source revision",
    )
    imports = receipt["imports"]
    site = Path(imports["sglang"]).parents[1]
    runtime = Path(receipt["venv"])
    require(
        runtime.is_absolute()
        and ".." not in runtime.parts
        and site == runtime / "lib/python3.12/site-packages",
        "invalid serving venv",
    )
    for name in (
        "sglang",
        "sgl_nvidia_mega",
        *([] if source["baseline"] else ["deep_gemm"]),
        "sglang.srt.models.ergo",
        "sglang.srt.layers.moe.ergo_mega_moe",
    ):
        relative = Path(imports[name]).relative_to(site)
        require(
            ".." not in relative.parts and relative.parts[0] == name.split(".")[0],
            "wrong import path",
        )
    return {**pins, "VIRTUAL_ENV": str(runtime), **expected_env}


def deepgemm_proof(receipt: Json, policy: Json | None, env: Json) -> dict[str, str]:
    wide, tuned = (env.get(key, "0") for key in KERNEL_KEYS)
    if wide == tuned == "0":
        require(policy is None, "unused DeepGEMM policy")
        return {}
    require(
        (wide, tuned) in (("broadcast", "0"), ("0", "1")),
        "conflicting DeepGEMM policies",
    )
    name = "wide-exact-v2" if wide == "broadcast" else "tp8-tuned"
    digest = receipt["mega_check"]["policies"][name]
    selected = {"name": name, "sha256": digest}
    require(policy == (selected if wide == "broadcast" else None), "DeepGEMM policy mismatch")
    return selected


def native_limits(env: Mapping[str, str]) -> dict[str, str | None]:
    """Capture only these launch controls. A null value means the key was absent."""
    return {k: env.get(k) for k in NATIVE_LIMIT_KEYS}


def attest(spec: Json, pid: int) -> Json:
    # Read only child launch evidence. Do not persist the full process environment.
    proc = Path("/proc") / str(pid)
    # procfs can expose an empty command line briefly during exec.
    for _ in range(100):
        cmdline = (proc / "cmdline").read_bytes()
        if cmdline:
            break
        time.sleep(0.01)
    argv = cmdline.rstrip(b"\0").split(b"\0")
    require(argv == [os.fsencode(v) for v in spec["argv"]], "child argv mismatch")
    env = {}
    builds = {}
    limits = {}
    kernel = {}
    path_prefix = None
    for item in (proc / "environ").read_bytes().split(b"\0"):
        key, _, value = item.partition(b"=")
        name = os.fsdecode(key)
        if spec["mode"] == "native" and name in NATIVE_LIMIT_KEYS:
            require(name not in limits, "duplicate native limit control")
            limits[name] = value.decode()
        require(name not in UNSET_AT_LAUNCH, f"unexpected child override {name}")
        if name in KERNEL_KEYS:
            kernel[name] = os.fsdecode(value)
        if "build" in spec:
            if name in BUILD_ENV:
                builds[name] = os.fsdecode(value)
            elif name == "PATH":
                path_prefix = os.fsdecode(value).split(os.pathsep, 1)[0]
        if key.startswith(b"SGLANG_SIMULATE_") or key == BONUS.encode():
            env[key.decode()] = value.decode()
    require(builds == spec.get("build", {}), "child import path or source commit mismatch")
    if builds:
        require(path_prefix == builds["VIRTUAL_ENV"] + "/bin", "wrong child interpreter")
    require(env == simulation(spec["env"]), "child simulation configuration mismatch")
    extra = {}
    require(
        kernel == {k: v for k, v in spec["env"].items() if k in KERNEL_KEYS},
        "child DeepGEMM controls mismatch",
    )
    if "deepgemm" in spec:
        extra["deepgemm"] = spec["deepgemm"]
    if spec["mode"] == "native":
        require(
            native_limits(limits) == native_limits(spec["env"]), "native limit controls mismatch"
        )
        extra["native_limits"] = native_limits(limits)
    return dict(
        pid=pid,
        **extra,
        launch_utc=utc(),
        argv_verified=True,
        build=builds,
        simulation=env,
        mode=spec["mode"],
        config_sha256=spec["config_sha256"],
    )


def verify(run: Path, mode: str) -> Json:
    def read(name: str) -> Json:
        entry: Json = json.loads((run / name).read_bytes())
        return entry

    cfg = read("reference.json")
    count = cfg["official"]["roles"]["agg"]["nodes"]
    require(count > 0, "no serving ranks")
    nodes = (run / "nodes.txt").read_text().splitlines()
    first = read("server-rank0.json")
    argv: list[str] = first["argv"]

    def flag(key: str) -> str:
        return argv[argv.index("--" + key) + 1]

    common_source = None
    for rank in range(count):
        name = f"server-rank{rank}"
        spec = read(name + ".json")
        started = read(name + ".started.json")
        expected = launch_spec(
            run / "reference.json",
            first["env"]["HEAD_NODE_IP"],
            flag("port"),
            rank,
            flag("model-path"),
            flag("speculative-draft-model-path"),
            mode,
        )
        if cfg["ergo_build"] == 1:
            proof = build_proof(run, rank, cfg["infx_revision"])
            receipt = read(f"build-{rank}.json")
            if common_source is None:
                common_source = receipt["source"]
            require(receipt["source"] == common_source, "server ranks used different sources")
            require(started["build"] == proof == spec["build"], "rank build evidence mismatch")
            policy = cfg["official"].get("ergo_deepgemm", {}).get("agg")
            selected = deepgemm_proof(receipt, policy, spec["env"])
            require(
                selected == spec.get("deepgemm", {}) == started.get("deepgemm", {}),
                "DeepGEMM launch evidence mismatch",
            )
            require(
                all(spec["infrastructure"][k] == v for k, v in proof.items()),
                "launch commit does not match build",
            )
        if mode == "native":
            require(
                started.get("native_limits") == native_limits(spec["env"]),
                f"{name} native limit controls mismatch",
            )
        for key, value in expected.items():
            require(spec.get(key) == value, f"{name} spec mismatch in {key}")
        require(
            spec["hostname"] == nodes[rank] == started["hostname"]
            and spec["slurm_job_id"] == started["slurm_job_id"] == first["slurm_job_id"]
            and started["pid"] > 0
            and started["rank"] == rank
            and started["mode"] == mode
            and started["argv_verified"] is True
            and started["config_sha256"] == spec["config_sha256"]
            and started["simulation"] == simulation(spec["env"]),
            f"{name} attestation mismatch",
        )
    fields = read("server_info.before.json")["fields"]
    block = int(flag("speculative-dspark-block-size"))
    for key, value in dict(
        served_model_name=MODEL,
        speculative_algorithm="DSPARK",
        model_path=flag("model-path"),
        speculative_draft_model_path=flag("speculative-draft-model-path"),
        speculative_draft_model_revision=DRAFT_REVISION,
        speculative_dspark_block_size=block,
        tp_size=int(flag("tensor-parallel-size")),
        ep_size=int(flag("expert-parallel-size")),
        dtype="bfloat16",
        enable_fp32_lm_head=True,
        kv_cache_dtype="fp8_e4m3",
    ).items():
        require(fields.get(key) == value, "server_info mismatch in " + key)
    return dict(
        point=cfg["key"],
        mode=mode,
        servers=count,
        block_size=block,
        slurm_job_id=first["slurm_job_id"],
        simulation=simulation(first["env"]),
        config_sha256=first["config_sha256"],
        launch_verified=True,
        build_source=common_source,
    )


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def encode(data: object) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def publish(path: Path, data: Json | bytes) -> None:
    tmp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    if isinstance(data, bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(encode({"utc": utc(), **data}))
    tmp.replace(path)


def launch_spec(
    config: Path,
    head_ip: str,
    port: int | str,
    rank: int,
    model: str,
    draft: str,
    mode: str = "agentx",
) -> Json:
    raw = config.read_bytes()
    cfg = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    mode_env(cfg, mode, head_ip)
    return launch_payload(cfg, digest, head_ip, port, rank, model, draft, mode)


def launch_payload(
    cfg: Json,
    digest: str,
    head_ip: str,
    port: int | str,
    rank: int,
    model: str,
    draft: str,
    mode: str,
    *,
    ports: dict[str, int] | None = None,
) -> Json:
    """Build one worker's launch. Callers check the fingerprint of the full reference."""
    endpoints = ports or {}
    recipe = cfg["official"]
    agg = recipe["roles"]["agg"]
    args = agg["args"].copy()
    count = agg["nodes"]
    if not 0 <= rank < count or cfg["physical_gpus"] != count * 4:
        raise ValueError("invalid serving rank or shape")
    # Preserve the draft revision when mapping HF repositories to local snapshots.
    argv = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        "--served-model-name",
        args.pop("served-model-name"),
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--nccl-port",
        str(endpoints.get("nccl", 17500) + rank),
        "--enable-metrics",
    ]
    if count > 1:
        argv.extend(
            [
                "--dist-init-addr",
                f"{head_ip}:{endpoints.get('rendezvous', 8300)}",
                "--nnodes",
                str(count),
                "--node-rank",
                str(rank),
            ]
        )
    if args["speculative-draft-model-revision"] != DRAFT_REVISION:
        raise ValueError("wrong draft revision")
    args["speculative-draft-model-path"] = draft
    for key, value in sorted(args.items()):
        if value is False or value is None:
            continue
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.extend(map(str, value if isinstance(value, list) else [value]))
    return dict(
        point=cfg["key"],
        rank=rank,
        servers=count,
        physical_gpus=cfg["physical_gpus"],
        config_sha256=digest,
        recipe_sha256=cfg["source_sha256"],
        image=cfg["client_env"]["IMAGE"],
        main_revision=REVISION,
        draft_revision=DRAFT_REVISION,
        argv=argv,
        mode=mode,
        env=role_env(cfg, mode, head_ip),
        health_check=recipe["health_check"],
    )


def gpu_check() -> None:
    """Separate short process so no CUDA context survives into engine loading."""
    import torch

    if platform.machine() != "aarch64" or torch.cuda.device_count() != 4:
        raise RuntimeError("expected aarch64 and four visible GPUs")
    versions: dict[str, str | None] = {}
    for package in (
        "sglang",
        "torch",
        "triton",
        "flashinfer-python",
        "transformers",
        "nvidia-cutlass-dsl",
        "sgl-kernel",
        "sgl-nvidia-mega",
        "sgl-deep-gemm",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    devices = []
    for i in range(4):
        name = torch.cuda.get_device_name(i)
        cap = torch.cuda.get_device_capability(i)
        if "GB300" not in name or cap != (10, 3):
            raise RuntimeError(f"unexpected CUDA device {i} {name} {cap}")
        value = torch.full((4096,), 7, dtype=torch.int32, device=f"cuda:{i}").sum().item()
        if value != 4096 * 7:
            raise RuntimeError("CUDA memory verification failed")
        devices.append(dict(index=i, name=name, capability=cap, readback=value))
    print(
        encode(
            dict(
                utc=utc(),
                hostname=socket.gethostname(),
                arch=platform.machine(),
                python=platform.python_version(),
                cuda=torch.version.cuda,
                versions=versions,
                devices=devices,
            )
        ),
        end="",
    )


def get(head: str, port: int, path: str, timeout: float = 5) -> bytes | None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://{head}:{port}/{path}", timeout=timeout) as response:
            if response.status == 200:
                payload: bytes = response.read()
                return payload
    except (OSError, TimeoutError, http.client.HTTPException):
        pass
    return None


def capture(run: Path, spec: Json, head: str, port: int, stage: str) -> bool:
    # Save only aggregate metrics and allowlisted engine settings.
    # Qualification reads the final counters, so allow a busy engine more time.
    metrics = get(head, port, "metrics", 20 if stage == "after" else 5)
    if metrics is not None:
        publish(run / f"metrics.{stage}.prom", metrics)
    allowed = {flag[2:].replace("-", "_") for flag in spec["argv"] if flag.startswith("--")}
    allowed.update(
        (
            "tp_size",
            "ep_size",
            "dp_size",
            "pp_size",
            "version",
            "max_total_num_tokens",
            "max_req_input_len",
            "max_req_len",
            "avg_spec_accept_length",
            "avg_spec_accept_rate",
            "spec_total_num_accept_tokens",
            "spec_total_num_forward_ct",
            "spec_accept_length",
            "spec_accept_rate",
            "max_total_tokens",
            "frontend",
            "startup_time",
            "swa_kv_cache_dtype",
            "speculative_use_block_verification",
            "speculative_use_rejection_sampling",
            "speculative_draft_kv_cache_dtype",
            "speculative_draft_model_quantization",
        )
    )
    for url in ("server_info", "get_server_info"):
        try:
            info = json.loads(get(head, port, url) or b"")
        except ValueError:
            continue
        if not isinstance(info, dict):
            continue

        def select(items: Json) -> Json:
            return {
                k: v
                for k, v in items.items()
                if k in allowed and isinstance(v, (str, bool, float, int, type(None)))
            }

        fields = select(info)
        for key in ("server_args", "internal_states", "scheduler_infos"):
            value = info.get(key)
            if isinstance(value, dict):
                fields[key] = select(value)
            elif isinstance(value, list):
                fields[key] = [select(i) for i in value if isinstance(i, dict)]
        publish(run / f"server_info.{stage}.json", dict(endpoint=url, fields=fields))
        break
    if stage == "after":
        # Lifetime counters include warmup. Poll only after the benchmark.
        values: list[dict[str, float]] = []
        try:
            loads = json.loads(get(head, port, "v1/loads") or b"null")
        except ValueError:
            loads = None

        def numeric_loads(obj: object) -> None:
            if isinstance(obj, list):
                for item in obj:
                    numeric_loads(item)
            elif isinstance(obj, dict):
                selected = {
                    k: v
                    for k, v in obj.items()
                    if k in ("accept_length", "accept_rate") and isinstance(v, (int, float))
                }
                if selected:
                    values.append(selected)
                for child in obj.values():
                    numeric_loads(child)

        numeric_loads(loads)
        publish(
            run / "loads.after.json",
            dict(endpoint="v1/loads", available=loads is not None, cumulative_speculative=values),
        )
    return (
        metrics is not None
        and b"sglang:" in metrics
        and (run / f"server_info.{stage}.json").is_file()
    )


def ready(run: Path, spec: Json, head: str, port: int) -> bool:
    if get(head, port, "health") is None:
        return False
    try:
        models = json.loads(get(head, port, "v1/models") or b"{}").get("data", [])
    except (ValueError, AttributeError):
        return False
    if not any(isinstance(item, dict) and item.get("id") == MODEL for item in models):
        return False
    return capture(run, spec, head, port, "before")


def supervise(
    run: Path,
    spec: Json,
    proc: subprocess.Popen[bytes],
    head: str,
    port: int,
    signals: list[int],
    result: Json,
) -> None:
    rank, count = spec["rank"], spec["servers"]
    checks = spec["health_check"]
    start = time.monotonic()
    deadline = start + checks["interval_seconds"] * checks["max_attempts"]
    next_probe = start
    confirmed = False
    while True:
        if signals:
            raise InterruptedError(f"signal {signals[0]}")
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited early rc={proc.returncode}")
        if any((run / f"server-rank{i}.failed").exists() for i in range(count)):
            raise RuntimeError("failed server rank")
        now = time.monotonic()
        if not confirmed:
            if now >= deadline:
                raise TimeoutError("SGLang startup timeout")
            if rank == 0 and now >= next_probe:
                next_probe = now + checks["interval_seconds"]
                if (
                    all((run / f"server-rank{i}.started.json").is_file() for i in range(count))
                    and ready(run, spec, head, port)
                    and proc.poll() is None
                ):
                    publish(run / "server-mode.json", verify(run, spec["mode"]))
                    publish(
                        run / "server.ready",
                        dict(
                            host=head,
                            port=port,
                            model=MODEL,
                            point=spec["point"],
                            mode=spec["mode"],
                            servers=count,
                        ),
                    )
                elif int(now - start) % 120 < checks["interval_seconds"]:
                    print(utc(), "awaiting health, model or metrics", int(now - start), flush=True)
            confirmed = (run / "server.ready").is_file()
            if confirmed:
                result["ready_seen_utc"] = utc()
        if (run / "server.stop").exists():
            if not confirmed:
                raise RuntimeError("stop before readiness")
            break
        time.sleep(1)

    # All ranks must remain alive for the final aggregate snapshot.
    result["stop_seen_utc"] = utc()
    if proc.poll() is not None:
        raise RuntimeError("engine exited before shutdown barrier")
    result["alive_at_stop"] = True
    publish(run / f"server-rank{rank}.alive.json", result)
    if rank == 0:
        result["post_metrics"] = capture(run, spec, head, port, "after")
        publish(run / "server.snapshots.done", {"post_metrics": result["post_metrics"]})
    limit = time.monotonic() + 45
    while not (
        (run / "server.snapshots.done").exists()
        and all((run / f"server-rank{i}.alive.json").is_file() for i in range(count))
    ):
        if signals or time.monotonic() >= limit:
            raise TimeoutError("shutdown barrier incomplete")
        time.sleep(0.25)


def terminate_group(proc: subprocess.Popen[bytes]) -> int:
    # Only the child session created below. Peers and other jobs are untouched.
    for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.25)
        except ProcessLookupError:
            break
    # Releasing hundreds of GiB of pinned host memory can delay exit.
    return proc.wait(timeout=30)


def serve(opt: argparse.Namespace) -> None:
    rank = int(os.environ["SLURM_PROCID"])
    job = os.environ["SLURM_JOB_ID"]
    run = opt.run_dir
    prefix = f"server-rank{rank}"
    node = socket.gethostname().split(".")[0]
    signals: list[int] = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda n, f: signals.append(n))
    result: Json = dict(
        rank=rank, hostname=node, slurm_job_id=job, start_utc=utc(), alive_at_stop=False
    )
    proc = None
    try:
        head_ip = socket.gethostbyname(opt.head)
        spec = launch_spec(opt.config, head_ip, opt.port, rank, opt.model, opt.draft, opt.mode)
        require(
            spec["config_sha256"]
            == hashlib.sha256((run / "reference.json").read_bytes()).hexdigest(),
            "reference differs from verified batch release",
        )
        nodes = (run / "nodes.txt").read_text().splitlines()
        if (
            spec["point"] != os.environ["POINT"]
            or spec["servers"] != int(os.environ["SERVERS"])
            or nodes[rank] != node
            or nodes[0] != opt.head
            or head_ip.startswith("127.")
        ):
            raise ValueError("server placement mismatch")
        if (
            (run / "server.ready").exists()
            or (run / "server.stop").exists()
            or (run / f"{prefix}.json").exists()
        ):
            raise RuntimeError("stale run directory")
        for local in (opt.model, opt.draft):
            if not Path(local, "config.json").is_file():
                raise FileNotFoundError("missing local model config")
        env = launch_env(spec, os.environ)
        cfg = json.loads((run / "reference.json").read_bytes())
        build = cfg["ergo_build"]
        require(str(build) == os.environ["ERGO_BUILD"] and build in (0, 1), "wrong build mode")
        if build == 1:
            receipt = json.loads((run / f"build-{rank}.json").read_bytes())
            release = Path(os.environ["RELEASE"])
            manifest = json.loads((release / "server-source/manifest.json").read_bytes())
            require(manifest == receipt["source"], "wrong source bundle")
            require(
                receipt["build_script_sha256"]
                == hashlib.sha256((release / "build_server.py").read_bytes()).hexdigest(),
                "wrong builder",
            )
            spec["build"] = build_proof(run, rank, cfg["infx_revision"])
            policy = cfg["official"].get("ergo_deepgemm", {}).get("agg")
            selected = deepgemm_proof(receipt, policy, spec["env"])
            if selected:
                spec["deepgemm"] = selected
        inherited = sorted(
            k for k in env if k.startswith(("SGLANG_", "NCCL_")) and k not in spec["env"]
        )
        spec.update(
            hostname=node,
            slurm_job_id=job,
            head=opt.head,
            inherited_keys=inherited,
            cpus_allowed=sorted(os.sched_getaffinity(0)),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            infrastructure={
                k: env[k]
                for k in (
                    "HF_HUB_OFFLINE",
                    "HOME",
                    "TMPDIR",
                    *BUILD_ENV,
                    "CUDA_VERSION",
                    "CUDA_VISIBLE_DEVICES",
                )
                if k in env
            },
        )
        publish(run / f"{prefix}.json", spec)
        with (run / f"{prefix}.gpu.json").open("xb") as out:
            subprocess.run(
                ["python3", "-B", __file__, "gpu-check"],
                stdout=out,
                env=env,
                timeout=240,
                check=True,
            )
        if signals or (run / "server.stop").exists():
            raise InterruptedError("cancelled before launch")
        with (run / ("server.log" if rank == 0 else f"{prefix}.log")).open("xb") as out:
            proc = subprocess.Popen(
                spec["argv"], env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
            )
        result.update(attest(spec, proc.pid))
        publish(run / f"{prefix}.started.json", result)
        supervise(run, spec, proc, head_ip, opt.port, signals, result)
        result["status"] = "STOP_REQUESTED"
    except BaseException as exc:
        result.update(status="FAILED", error=type(exc).__name__)
        publish(run / f"{prefix}.failed", result)
        raise
    finally:
        if proc is not None:
            result["engine_returncode"] = terminate_group(proc)
        result["signals"] = signals
        publish(run / f"{prefix}.exit.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("gpu-check")
    check = actions.add_parser("verify")
    check.add_argument("--run-dir", type=Path, required=True)
    check.add_argument("--mode", required=True, choices=("agentx", "native"))
    for mode in ("serve", "render"):
        p = actions.add_parser(mode)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument(
            "--mode", required=mode == "serve", default="agentx", choices=("agentx", "native")
        )
        p.add_argument("--model", default="Ergo-" + REVISION[:10])
        p.add_argument("--draft", default="Ergo-dspark-" + DRAFT_REVISION[:10])
        p.add_argument("--port", type=int, default=30000)
        if mode == "serve":
            p.add_argument("--head", required=True)
            p.add_argument("--run-dir", type=Path, required=True)
        else:
            p.add_argument("--head", default="192.0.2.1")
            p.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    if args.action in ("serve", "verify"):
        reference = json.loads((args.run_dir / "reference.json").read_bytes())
        if "ergo_fleet" in reference["official"]:
            import sys

            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import fleet_server

            serve, verify = fleet_server.serve, fleet_server.verify
    if args.action == "serve":
        serve(args)
    elif args.action == "verify":
        print(encode(verify(args.run_dir, args.mode)), end="")
    elif args.action == "gpu-check":
        gpu_check()
    else:
        print(
            encode(
                launch_spec(
                    args.config, args.head, args.port, args.rank, args.model, args.draft, args.mode
                )
            ),
            end="",
        )
