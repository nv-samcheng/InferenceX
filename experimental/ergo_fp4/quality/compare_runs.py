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


def stable(rank: Json) -> Json:
    args = rank["argv"].copy()
    env = rank["env"].copy()
    head = env.pop("HEAD_NODE_IP")
    if "--dist-init-addr" in args:
        idx = args.index("--dist-init-addr") + 1
        require(args[idx] == f"{head}:8300", "unexpected rendezvous endpoint")
        args[idx] = "HEAD:8300"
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
    require(set(packages) == {"sglang", "sgl_nvidia_mega"}, "missing installed package")
    for record in packages.values():
        require(
            record["files"] > 0 and bool(re.fullmatch("[0-9a-f]{64}", record["sha256"])),
            "invalid installed package receipt",
        )
    fields = (
        "source",
        "image_sglang",
        "python",
        "wheels",
        "package_files",
        "rust_from_image",
        "build_script_sha256",
    )
    identity = {key: build[key] for key in fields}
    if "grid_combine" in build:
        identity["grid_combine"] = {
            key: build["grid_combine"][key] for key in ("header", "original", "installed")
        }
    return identity


def compare(timed: Path, native: Path) -> Json:
    configs = []
    for run, mode in ((timed, "agentx"), (native, "native")):
        cfg = read(run / "reference.json")
        require(cfg.pop("ergo_mode") == mode, "wrong deployment mode")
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
    for i in range(cfg["official"]["roles"]["agg"]["nodes"]):
        ranks = [read(run / f"server-rank{i}.json") for run in (timed, native)]
        require([rank["slurm_job_id"] for rank in ranks] == jobs, "server job identity mismatch")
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
