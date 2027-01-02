from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from infx.bench.proc import status
from infx.launch import proc

_TERM_NOTICE_SECONDS = 120
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Placement(BaseModel):
    model_config = ConfigDict(strict=True)

    key: str
    nodes: int = Field(ge=1, le=18)
    physical_gpus: int = Field(gt=0)
    dedicated_client: bool
    ergo_mode: Literal["native", "agentx"]
    ergo_build: int
    infx_revision: str = Field(pattern=r"^[0-9a-f]{40}$")


class _Plan(BaseModel):
    model_config = ConfigDict(strict=True)

    mode: Literal["native", "agentx"]
    minimum_seconds_after_ready: int = Field(gt=0)
    runtime_env: dict[str, str]


class _Site(BaseModel):
    model_config = ConfigDict(strict=True)

    root: str = Field(alias="R", pattern=r"^/[a-zA-Z0-9_./-]+$")
    prefix: str = Field(alias="JOB_PREFIX", pattern=r"^[a-zA-Z0-9_-]+$")
    account: str = Field(alias="EXPECTED_ACCOUNT", min_length=1)
    lease: str = Field(alias="LEASE_PREFIX", min_length=1)


class _Package(BaseModel):
    model_config = ConfigDict(strict=True)

    files: int = Field(gt=0)
    sha256: _Digest


class _Build(BaseModel):
    model_config = ConfigDict(strict=True)

    source: dict[str, object]
    runtime_env: dict[str, str]
    build_script_sha256: _Digest
    package_files: dict[str, _Package]
    wheels: dict[str, _Digest]


class _MegaCheck(BaseModel):
    model_config = ConfigDict(strict=True)

    native: str
    native_sha256: _Digest
    policies: dict[str, _Digest]
    prims_ts: _Digest


class _Preflight(BaseModel):
    model_config = ConfigDict(strict=True)

    machine: Literal["aarch64"]
    server_sha256: _Digest
    venv: str = Field(pattern=r"^/.+/venv$")
    versions: dict[str, str]
    package_origins: dict[str, str]
    mega_check: _MegaCheck | None = None
    plugins: dict[str, object] | None = None
    launch_help_sha256: _Digest | None = None


def check_preflight(release: Path, revision: str, runtime_env: dict[str, str]) -> _Preflight:
    """Bind the CPU verification to the exact archive and build used by the job."""
    metadata = json.loads((release / "build.json").read_bytes())
    report = json.loads((release / "preflight.json").read_bytes())
    build = _Build.model_validate(metadata)
    cpu = _Preflight.model_validate(report)
    if any(k not in report or report[k] != v for k, v in metadata.items()):
        raise ValueError("ARM preflight differs from build.json")
    if (release / "server.sha256").read_text() != f"{cpu.server_sha256}  server.tar\n":
        raise ValueError("ARM preflight covers a different server archive")
    baseline = release.name.endswith(("baselinefinal", "baselinequality"))
    expected = {} if baseline else {"SGLANG_ENABLE_ERGO_STRICT_RUNTIME": "1"}
    builder = hashlib.sha256((release / "build_server.py").read_bytes()).hexdigest()
    if (
        build.source != json.loads((release / "server-source/manifest.json").read_bytes())
        or build.source.get("InferenceX") != revision
        or build.source.get("baseline") is not baseline
        or build.build_script_sha256 != builder
        or build.runtime_env != expected
        or runtime_env != expected
    ):
        raise ValueError("ARM preflight source, builder or runtime policy mismatch")
    site = Path(cpu.venv) / "lib/python3.12/site-packages"
    packages = {"sglang": "sglang", "sgl_nvidia_mega": "sgl_nvidia_mega"}
    if not baseline:
        packages["sgl_deep_gemm"] = "deep_gemm"
        if (
            not cpu.mega_check
            or cpu.mega_check.native != str(site / "deep_gemm/_C.so")
            or set(cpu.mega_check.policies) != {"stock", "tp8-tuned", "wide-exact-v2"}
        ):
            raise ValueError("ARM preflight lacks the installed DeepGEMM checks")
        plugins = {
            "available": {
                "nvidia_megakernel": "sgl_nvidia_mega.plugin:register",
                "msa": "sglang_msa_mono:register_specs",
            },
            "imported": [],
            "registered": 0,
            "patched": 0,
        }
        if cpu.plugins != plugins or not cpu.launch_help_sha256:
            raise ValueError("ARM preflight missing strict plugin or cold server CLI checks")
    origins = {name: str(site / name / "__init__.py") for name in packages.values()}
    versions = {}
    for wheel in build.wheels:
        dist, version, _ = wheel.split("-", 2)
        versions[dist] = version
    if (
        build.package_files.keys() != origins.keys()
        or cpu.package_origins != origins
        or len(build.wheels) != len(packages)
        or versions.keys() != packages.keys()
        or versions != cpu.versions
    ):
        raise ValueError("ARM preflight package inventory or origin mismatch")
    return cpu


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("release", type=Path, help="sealed scripts/<generation>/<point> directory")
    parser.add_argument("--pin", required=True, help="trusted SHA-256 of the sealed SHA256SUMS")
    parser.add_argument("--qos", required=True, choices=("normal", "short"))
    parser.add_argument("--time-limit", required=True, help="Slurm wall time in HH:MM:SS")
    parser.add_argument("--exclude", help="Slurm hosts to exclude")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true", help="print the job name and argv as JSON")
    action.add_argument("--submit", action="store_true", help="submit locally at a non-leased site")
    action.add_argument(
        "--lease", nargs=argparse.REMAINDER, help="site lease command and arguments"
    )


def _verify(release: Path, pin: str, *, plan_only: bool) -> tuple[_Site, _Placement, _Plan]:
    point = release.name
    if not re.fullmatch(r"(?:tp[48]|fleet)c[1-9][0-9]*[a-z]*(?:final|quality)", point):
        raise ValueError("invalid Ergo point")
    if not re.fullmatch(r"g[1-9][0-9]*", release.parent.name):
        raise ValueError("invalid release generation")
    manifest = (release / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != pin:
        raise ValueError("release digest mismatch")
    reference = f"reference/{point}.json"
    required = {"batch.sh", "stage.sh", "site.sh", "check_env.sh", "launch-plan.json", reference}
    check_arm = not plan_only or (release / "preflight.json").exists()
    if check_arm:
        required.update(
            {
                "preflight.json",
                "build.json",
                "build_server.py",
                "server.sha256",
                "server-source/manifest.json",
            }
        )
    for row in manifest.decode().splitlines():
        digest, name = row.split("  ", 1)
        path = release / name
        if not path.resolve().is_relative_to(release) or path.is_symlink() or not path.is_file():
            raise ValueError(f"invalid release path: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"checksum mismatch: {name}")
        required.discard(name)
    if required:
        raise ValueError(f"unsealed release files: {sorted(required)}")

    # Never source site.sh on the packing host; it describes the submission host.
    site = {}
    for line in (release / "site.sh").read_text().splitlines():
        export, assignment = shlex.split(line)
        key, value = assignment.split("=", 1)
        if export != "export" or key in site:
            raise ValueError("expected one export per site variable")
        site[key] = value
    cfg = _Placement.model_validate_json((release / reference).read_bytes())
    plan = _Plan.model_validate_json((release / "launch-plan.json").read_bytes())
    suffix = "final" if cfg.ergo_mode == "agentx" else "quality"
    if (
        cfg.key != point
        or not point.endswith(suffix)
        or cfg.ergo_build != 1
        or plan.mode != cfg.ergo_mode
    ):
        raise ValueError("inconsistent release key, service mode or build")
    if 4 * (cfg.nodes - cfg.dedicated_client) != cfg.physical_gpus:
        raise ValueError("serving GPUs and client placement disagree with the allocation")
    if check_arm:
        check_preflight(release, cfg.infx_revision, plan.runtime_env)
    else:
        print("Planning only: no sealed ARM preflight; submission is disabled.", file=sys.stderr)
    return _Site.model_validate(site), cfg, plan


def submit(args: argparse.Namespace) -> int:
    try:
        release = args.release.resolve(strict=True)
        site, cfg, plan = _verify(release, args.pin, plan_only=args.plan)
        gen = release.parent.name
        name = f"{site.prefix}-{cfg.key}-{gen}"
        remote = Path(site.root) / "scripts" / gen / cfg.key
        limit = args.time_limit
        if not re.fullmatch(r"[0-9]{2}:[0-5][0-9]:[0-5][0-9]", limit) or not (
            "01:30:00" <= limit <= ("02:00:00" if args.qos == "short" else "04:00:00")
        ):
            raise ValueError("invalid deployment time limit for the selected QoS")
        hours, minutes, seconds = map(int, limit.split(":"))
        usable = hours * 3600 + minutes * 60 + seconds - _TERM_NOTICE_SECONDS
        if usable <= plan.minimum_seconds_after_ready:
            raise ValueError("time limit leaves no room for startup before the required run")
        argv = [
            "sbatch",
            f"--account={site.account}",
            "--partition=batch",
            f"--qos={args.qos}",
            f"--nodes={cfg.nodes}",
            f"--segment={cfg.nodes}",
            "--ntasks-per-node=1",
            "--gres=gpu:4",
            "--exclusive",
            "--mem=0",
            f"--time={limit}",
            "--no-requeue",
            f"--signal=B:TERM@{_TERM_NOTICE_SECONDS}",
            f"--chdir={site.root}",
            f"--output={site.root}/logs/{cfg.key}-{gen}-%j.log",
        ]
        if args.exclude:
            argv.append(f"--exclude={args.exclude}")
        argv.append(f"--wrap=exec bash {remote}/batch.sh {cfg.key} {gen} {args.pin}")
        if args.plan:
            print(json.dumps({"job_name": name, "submit_argv": argv}))
            return 0
        if args.submit:
            if site.lease != "none" or not release.samefile(remote):
                raise ValueError("direct submission requires an unleased site and its shared root")
            return status(proc.run([*argv, f"--job-name={name}"]).returncode)
        if not args.lease or site.lease == "none":
            raise ValueError("supply the site lease command for a leased release")
        request = [
            "--job-name",
            name,
            "--partition",
            "batch",
            "--submit-argv-json",
            json.dumps(argv),
        ]
        return status(proc.run([*args.lease, *request]).returncode)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
