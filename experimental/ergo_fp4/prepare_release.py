from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

from fleet_render import POINT as FLEET_POINT
from pack_server import load_pins
from render import POINT, resolve_point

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


def prepare(
    point: str, mode: str, source: Path, client: Path, traces: Path, destination: Path
) -> None:
    fleet = FLEET_POINT.fullmatch(point) is not None
    if not (fleet or POINT.fullmatch(point)):
        raise ValueError(f"unknown point {point}")
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("Prepare the release from a clean checkout.")
    bundle = json.loads((source / "manifest.json").read_text())
    if bundle["InferenceX"] != revision:
        raise ValueError("Pack both serving repositories with this InferenceX revision.")
    pins = load_pins(baseline=point.endswith("baseline"))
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
    config = resolve_point(ROOT / "inferencex-e2e", point, revision)
    config["ergo_mode"] = mode
    key = point + ("final" if mode == "agentx" else "quality")
    config["key"] = key
    release = destination / key
    release.mkdir(mode=0o700, parents=True)
    (release / "reference").mkdir()
    (release / "reference" / f"{key}.json").write_text(json.dumps(config, indent=2) + "\n")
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
    if mode == "native":
        (release / "quality").mkdir()
        for file in sorted((HERE / "quality").iterdir()):
            if file.suffix in {".py", ".sh", ".txt", ".json"}:
                shutil.copyfile(file, release / "quality" / file.name)
        if not (release / "quality/client_quality.sh").is_file():
            raise ValueError("missing native validation scripts")
    shutil.copyfile(ROOT / "inferencex-e2e/benchmarks/check_env.sh", release / "check_env.sh")
    shutil.copyfile(client, release / "client.sha256")
    shutil.copyfile(traces, release / "weka.sha256")
    (release / "server-source").mkdir()
    for name in ("manifest.json", "sglang.tar.gz", "sgl-nvidia-mega.tar.gz"):
        shutil.copyfile(source / name, release / "server-source" / name)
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
    ns = parser.parse_args()
    prepare(ns.point, ns.mode, ns.source, ns.client, ns.traces, ns.destination.resolve())
