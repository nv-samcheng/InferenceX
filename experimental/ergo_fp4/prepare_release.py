from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import build_server
import fleet_server
import server
from client import plan_for
from fleet_render import POINT as FLEET_POINT
from pack_server import load_pins, srt_revision
from quality.quality import plan as quality_plan
from render import POINT, for_mode, resolve_point

from infx.bench.agentic.venv import Runtime
from infx.launch.ergo import check_preflight

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(p: Path) -> str:
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def read_checksums(path: Path, names: set[str]) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if name not in names or name in result or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError(f"unexpected checksum in {path}")
        result[name] = sha
    if set(result) != names:
        raise ValueError(f"incomplete checksum list in {path}")
    return result


def check_quality_inputs(manifest: Path, revision: str) -> None:
    checks = read_checksums(
        manifest,
        {
            "./InferenceX.txt",
            "./data-receipt.json",
            "./data/hf_home.tar",
            "./data/hf_home.tar.sha256",
            "./eval-r1/installed.txt",
            "./eval-r1/runtime.tar",
            "./eval-r1/runtime.tar.sha256",
            "./speed/speedbench_coding.jsonl",
        },
    )
    if checks["./InferenceX.txt"] != hashlib.sha256(f"{revision}\n".encode()).hexdigest():
        raise ValueError("Native inputs built from another InferenceX revision")
    if checks["./eval-r1/installed.txt"] != digest(HERE / "quality/eval-requirements.txt"):
        raise ValueError("Native runtime did not use pinned dependencies")


def launch_plan(reference: Path) -> dict[str, Any]:
    """Exercise the serving and client planners with documentation-only addresses."""
    cfg = json.loads(reference.read_text())
    mode = cfg["ergo_mode"]
    model, draft = "/path/to/Ergo", "/path/to/Ergo-dspark"
    hosts = [f"host{i}" for i in range(cfg["nodes"])]
    ips = [f"192.0.2.{i + 1}" for i in range(len(hosts))]
    ranks = range(cfg["physical_gpus"] // 4)
    result: dict[str, Any] = {"mode": mode, "EVAL_ONLY": cfg["client_env"]["EVAL_ONLY"]}
    baseline = cfg["key"].endswith(("baselinefinal", "baselinequality"))
    result["runtime_env"] = {} if baseline else {server.STRICT_RUNTIME: "1"}
    layout = None
    port = 30000
    if "ergo_fleet" in cfg["official"]:
        layout = fleet_server.place(cfg, hosts, ips)
        port = layout["router_port"]
        result["ports"] = layout["ports"]
        result["router"] = fleet_server.router_argv(cfg, layout)
        router = cfg["official"]["ergo_fleet"]["router"]
        if router["kind"] == "sgl-router":
            result["router_version"] = fleet_server.SGL_ROUTER_VERSION
            result["router_sha256"] = {"sgl-router": fleet_server.SGL_ROUTER_SHA256}
        else:
            result["router_version"] = cfg["infx_revision"]
            result["router_sha256"] = router["sha256"]
        sha = digest(reference)
        specs = [fleet_server.launch(cfg, sha, layout, i, model, draft, mode) for i in ranks]
        result["store"] = [fleet_server.store_argv(cfg, layout, i) for i in ranks]
    else:
        specs = [server.launch_spec(reference, ips[0], port, i, model, draft, mode) for i in ranks]
    for spec in specs:
        env = server.launch_env(spec, result["runtime_env"])
        if bool(server.simulation(env)) != (mode == "agentx"):
            raise ValueError("wrong synthetic acceptance mode")
    result["servers"] = specs
    if mode == "native":
        result["minimum_seconds_after_ready"] = 3000
        result["quality"] = quality_plan(reference)
    else:
        # Allow time for warmup, a full send window, drain, scoring and shutdown.
        result["minimum_seconds_after_ready"] = 5200 + 5 * int(cfg["client_env"]["CONC"])
        _, _, result["agentx"] = plan_for(
            cfg["key"],
            cfg,
            {"MODEL_DIR": model, "ENABLE_AGENTX_POWER": "1"},
            Path("/output"),
            hosts[0],
            str(port),
            Runtime(Path("/path/to/client")),
            layout,
        )
    return result


def prepare(
    point: str,
    mode: str,
    source: Path,
    client: Path,
    traces: Path,
    destination: Path,
    server_sha256: Path,
    quality_sha256: Path | None,
    port_base: int | None = None,
) -> None:
    fleet = FLEET_POINT.fullmatch(point) is not None
    if not (fleet or POINT.fullmatch(point)):
        raise ValueError(f"unknown point {point}")
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("Prepare the release from a clean checkout.")
    bundle = json.loads((source / "manifest.json").read_text())
    if bundle["InferenceX"] != revision or bundle["srt-slurm"] != srt_revision(ROOT):
        raise ValueError("Pack both serving repositories with this InferenceX revision.")
    baseline = point.endswith("baseline")
    if bundle["baseline"] != baseline:
        raise ValueError("wrong stock/optimized source selection")
    if not baseline and digest(source / "headers.tar.gz") != bundle["headers_sha256"]:
        raise ValueError("DeepGEMM header archive checksum mismatch")
    pins = load_pins(baseline=baseline)
    for name in ("sglang", "sgl-nvidia-mega"):
        if pins[name] != bundle[name]["commit"]:
            raise ValueError(f"unexpected {name} revision")
        archive = source / f"{name}.tar.gz"
        if digest(archive) != bundle[name]["sha256"]:
            raise ValueError(f"{name} archive checksum mismatch")
        with tarfile.open(archive) as tar:
            if tar.pax_headers.get("comment") != bundle[name]["commit"]:
                raise ValueError(f"{name} Git revision mismatch")
    runtime = read_checksums(client, {"runtime.tar", "installed.txt"})
    if runtime["installed.txt"] != digest(HERE / "requirements-client.txt"):
        raise ValueError("client runtime did not use pinned dependencies")
    read_checksums(traces, {"weka-processed.tar", "weka-resolved.tar"})
    if (mode == "native") != (quality_sha256 is not None):
        raise ValueError("supply --quality-sha256 for Native only")
    if quality_sha256 is not None:
        check_quality_inputs(quality_sha256, revision)
    read_checksums(server_sha256, {"server.tar"})
    build = json.loads(server_sha256.with_name("build.json").read_text())
    if build["source"] != bundle or build["build_script_sha256"] != digest(
        HERE / "build_server.py"
    ):
        raise ValueError("server build does not match pinned sources")
    config = for_mode(resolve_point(ROOT / "inferencex-e2e", point, revision), mode)
    key = point + ("final" if mode == "agentx" else "quality")
    config["key"] = key
    if fleet:
        if port_base is None:
            raise ValueError("supply --port-base for each fleet pair")
        config["port_base"] = port_base
    release = destination / key
    release.mkdir(mode=0o700, parents=True)
    (release / "reference").mkdir()
    reference = release / "reference" / f"{key}.json"
    reference.write_text(json.dumps(config, indent=2) + "\n")
    plan = launch_plan(reference)
    if plan["runtime_env"] != build["runtime_env"]:
        raise ValueError("server runtime policy differs from the build")
    (release / "launch-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for name in (
        "check_weka.py",
        "client.py",
        "client.sh",
        "server.py",
        "server.sh",
        "build_server.py",
    ):
        shutil.copyfile(HERE / name, release / name)
    if fleet:
        shutil.copyfile(HERE / "fleet_server.py", release / "fleet_server.py")
        for file in sorted((HERE / "fleet").rglob("*.py")):
            target = release / file.relative_to(HERE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
    if quality_sha256 is not None:
        (release / "quality").mkdir()
        shutil.copyfile(quality_sha256, release / "quality/QA_SHA256SUMS")
        for file in sorted((HERE / "quality").iterdir()):
            if file.suffix in {".py", ".sh", ".txt", ".json"}:
                shutil.copyfile(file, release / "quality" / file.name)
        if not (release / "quality/client_quality.sh").is_file():
            raise ValueError("missing native validation scripts")
    shutil.copyfile(ROOT / "inferencex-e2e/benchmarks/check_env.sh", release / "check_env.sh")
    shutil.copyfile(client, release / "client.sha256")
    shutil.copyfile(traces, release / "weka.sha256")
    shutil.copyfile(server_sha256, release / "server.sha256")
    shutil.copyfile(server_sha256.with_name("build.json"), release / "build.json")
    (release / "server-source").mkdir()
    shutil.copyfile(source / "manifest.json", release / "server-source/manifest.json")
    preflight = server_sha256.with_name("preflight.json")
    if preflight.exists():
        shutil.copyfile(preflight, release / "preflight.json")
        cpu = check_preflight(release, revision, plan["runtime_env"])
        if cpu.mega_check and (
            cpu.mega_check.policies != build_server.POLICIES
            or cpu.mega_check.prims_ts != build_server.PRIMS_SHA256
        ):
            raise ValueError("ARM preflight differs from pinned DeepGEMM or Prims kernels")
    else:
        print("Planning only: missing ARM preflight.json; cannot submit.", file=sys.stderr)
    subprocess.run(
        [
            "git",
            "-C",
            ROOT / "inferencex-e2e",
            "archive",
            "--format=tar.gz",
            f"--output={release / 'infx-client.tar.gz'}",
            revision,
            "infx",
            "benchmarks/runtime_settings.sh",
            "benchmarks/multi_node/runtime_settings.sh",
            "benchmarks/check_env.sh",
        ],
        check=True,
    )
    with tarfile.open(release / "infx-client.tar.gz") as tar:
        if tar.pax_headers.get("comment") != revision:
            raise ValueError("client Git revision mismatch")
    for script in release.rglob("*.sh"):
        subprocess.run(["bash", "-n", script], check=True)
    checks = release / "SHA256SUMS"
    checks.write_text(
        "".join(
            f"{digest(file)}  {file.relative_to(release)}\n"
            for file in sorted(release.rglob("*"))
            if file.is_file()
        )
    )
    print(
        json.dumps(
            dict(
                point=key,
                nodes=config["nodes"],
                revision=revision,
                manifest=digest(checks),
            )
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("point", help="Key in points.yaml or fleet.yaml")
    parser.add_argument("mode", choices=["agentx", "native"])
    parser.add_argument("source", type=Path, help="Output of pack_server.py")
    parser.add_argument("client", type=Path, help="runtime.sha256 from build_client.py")
    parser.add_argument("traces", type=Path, help="weka.sha256 from prepare_data.py")
    parser.add_argument("destination", type=Path, help="Parent directory of fresh point releases")
    parser.add_argument(
        "--server-sha256", required=True, type=Path, help="server.sha256 beside build.json"
    )
    parser.add_argument("--quality-sha256", type=Path, help="Native only: quality/QA_SHA256SUMS")
    parser.add_argument("--port-base", type=int, help="First port in a private 200-port fleet range")
    ns = parser.parse_args()
    prepare(
        ns.point,
        ns.mode,
        ns.source,
        ns.client,
        ns.traces,
        ns.destination.resolve(),
        ns.server_sha256,
        ns.quality_sha256,
        ns.port_base,
    )
