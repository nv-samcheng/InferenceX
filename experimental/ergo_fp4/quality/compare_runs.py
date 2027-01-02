from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
Json = dict[str, Any]


def read(path: Path) -> Json:
    return json.loads(path.read_text())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def endpoint_arg(args: list[str], key: str, expected: int) -> None:
    index = args.index(key) + 1
    require(args[index] == str(expected), f"wrong {key} endpoint")
    args[index] = "PORT" + key


def stable(rank: Json, ports: dict[str, int] | None = None) -> Json:
    args = rank["argv"].copy()
    env = rank["env"].copy()
    head = env.pop("HEAD_NODE_IP")
    ports = ports or {}
    if "rendezvous" in ports:
        endpoint_arg(args, "--port", ports["worker"])
        endpoint_arg(args, "--nccl-port", ports["nccl"] + rank["rank"])
        if rank["role"] != "agg":
            endpoint_arg(args, "--disaggregation-bootstrap-port", ports["bootstrap"])
        fabric = "SGLANG_OPT_HICACHE_FABRIC_PORT"
        if fabric in env:
            require(env[fabric] == str(ports["fabric"]), "wrong fabric port")
            env[fabric] = "FABRIC_PORT"
        direct = "SGLANG_OPT_MOONCAKE_DIRECT_KV"
        if direct in env:
            suffix = f",port={ports['direct']}"
            require(env[direct].endswith(suffix), "wrong direct KV port")
            env[direct] = env[direct].removesuffix(suffix) + ",port=DIRECT_PORT"
    if "--dist-init-addr" in args:
        idx = args.index("--dist-init-addr") + 1
        require(args[idx] == f"{head}:{ports.get('rendezvous', 8300)}", "unexpected rendezvous endpoint")
        args[idx] = "HEAD:RENDEZVOUS"
    for name in list(env):
        if (
            name.startswith("SGLANG_SIMULATE_")
            or name == "SGLANG_OPT_DSPARK_SIM_BONUS_FROM_ACCEPT_PROBS"
        ):
            require(rank["mode"] == "agentx", "native acceptance was overridden")
            del env[name]
    fields = (
        "rank",
        "servers",
        "physical_gpus",
        "recipe_sha256",
        "image",
        "main_revision",
        "draft_revision",
        "script_sha256",
        "inherited_keys",
    )
    return dict(argv=args, env=env, **{k: rank[k] for k in fields})


def build_identity(build: Json, revision: str) -> Json:
    require(build["source"]["InferenceX"] == revision, "wrong IX commit")
    packages = build["package_files"]
    expected = {"sglang", "sgl_nvidia_mega"}
    if not build["source"]["baseline"]:
        expected.add("deep_gemm")
    require(set(packages) == expected, "missing installed package")
    for record in packages.values():
        require(
            record["files"] > 0 and bool(re.fullmatch("[0-9a-f]{64}", record["sha256"])),
            "invalid installed package receipt",
        )
    fields = (
        "source",
        "runtime_env",
        "image_sglang",
        "image_dependencies",
        "python",
        "versions",
        "draft_options",
        "wheels",
        "package_files",
        "konly_sha256",
        "rust_from_image",
        "build_script_sha256",
    )
    identity = {key: build[key] for key in fields}
    if not build["source"]["baseline"]:
        probe = build["mega_check"]
        for key in ("native_sha256", "policies", "prims_ts", "torch", "cuda"):
            identity[key] = probe[key]
    return identity


def fleet_identity(run: Path, cfg: Json, job: str) -> list[Json]:
    """Launch records with placement-specific addresses replaced by their positions."""
    layout = read(run / "layout.json")
    names = {ip: f"HOST{i}" for i, ip in enumerate(layout["ips"])}
    pattern = re.compile(r"(?<![0-9.])(" + "|".join(map(re.escape, names)) + r")(?![0-9])")

    ports = layout.get("ports", {})

    def neutral(value: Any) -> Any:
        # server.py verify has already matched all literal endpoints to the sealed plan.
        text = pattern.sub(lambda m: names[m[0]], json.dumps(value))
        if "rendezvous" in ports:
            for role in ("store", "worker"):
                text = re.sub(rf"(HOST[0-9]+):{ports[role]}(?![0-9])", rf"\1:{role}", text)
            text = text.replace(f'"--rpc_port={ports["store"]}"', '"--rpc_port=STORE"')
            text = text.replace(f'"--metrics_port={ports["metrics"]}"', '"--metrics_port=METRICS"')
        return json.loads(text)

    records = []
    for i in range(cfg["physical_gpus"] // 4):
        rank = read(run / f"server-rank{i}.json")
        require(rank["slurm_job_id"] == job, "server job identity mismatch")
        record = stable(rank, ports)
        record.update(worker=rank["worker"], store=rank.get("store", {}))
        records.append(neutral(record))
    router = read(run / "router.json")
    if "rendezvous" in ports and "--port" in router["argv"]:
        endpoint_arg(router["argv"], "--port", ports["router"])
    records.append(
        neutral(dict(router=router["argv"], sha256=router["sha256"], version=router["version"]))
    )
    return records


def compare(timed: Path, native: Path) -> Json:
    configs = []
    for run, mode in ((timed, "agentx"), (native, "native")):
        cfg = read(run / "reference.json")
        require(cfg.pop("ergo_mode") == mode, "wrong deployment mode")
        require(
            cfg["client_env"].pop("EVAL_ONLY") == str(mode == "native").lower(),
            "wrong EVAL_ONLY",
        )
        key = cfg.pop("key")
        require(key == read(run / "server-mode.json")["point"], "wrong deployment key")
        configs.append(cfg)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE.parent / "server.py"),
                "verify",
                "--run-dir",
                str(run),
                "--mode",
                mode,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    require(configs[0] == configs[1], "timed and native recipes differ")
    cfg = configs[0]
    subprocess.run(
        [sys.executable, "-B", str(HERE / "quality.py"), "audit", str(native)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    modes = [read(run / "server-mode.json") for run in (timed, native)]
    jobs = [m["slurm_job_id"] for m in modes]
    require(jobs[0] != jobs[1], "independent launches required")
    rank_hashes = []
    builds = []
    if "ergo_fleet" in cfg["official"]:
        a, b = (
            fleet_identity(run, cfg, job) for run, job in zip((timed, native), jobs, strict=True)
        )
        require(a == b, "fleet workers or router differ")
        rank_hashes = [
            hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest() for r in a
        ]
        for i in range(cfg["physical_gpus"] // 4):
            pair = [
                build_identity(read(run / f"build-{i}.json"), cfg["infx_revision"])
                for run in (timed, native)
            ]
            require(pair[0] == pair[1], "rebuild artifacts differ")
            builds.append(pair[0])
        require(all(item == builds[0] for item in builds), "rebuild artifacts differ")
        return dict(
            jobs=jobs,
            rank_sha256=rank_hashes,
            matched=True,
            recipe_fingerprint=cfg["client_env"]["RECIPE_FINGERPRINT"],
            build=builds[0],
        )
    for i in range(cfg["official"]["roles"]["agg"]["nodes"]):
        ranks = [read(run / f"server-rank{i}.json") for run in (timed, native)]
        require(
            [rank["slurm_job_id"] for rank in ranks] == jobs,
            "server job identity mismatch",
        )
        a, b = map(stable, ranks)
        require(a == b, f"rank {i} differs")
        rank_hashes.append(hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest())
        if cfg["ergo_build"]:
            for run in (timed, native):
                build = read(run / f"build-{i}.json")
                builds.append(build_identity(build, cfg["infx_revision"]))
    require(all(item == builds[0] for item in builds), "rebuild artifacts differ")
    return dict(
        jobs=jobs,
        rank_sha256=rank_hashes,
        matched=True,
        recipe_fingerprint=cfg["client_env"]["RECIPE_FINGERPRINT"],
        build=builds[0] if builds else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare service settings and native gate evidence."
    )
    parser.add_argument("timed", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.timed, args.native), indent=2))
