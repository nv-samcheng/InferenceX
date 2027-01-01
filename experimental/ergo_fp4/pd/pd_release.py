from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent
ROOT = RECIPE.parents[1]
sys.path.insert(0, str(RECIPE))

from pack_server import load_pins  # noqa: E402
from pd_layout import role_reference  # noqa: E402
from pd_render import POINT, POOL, resolve_point  # noqa: E402
from prepare_release import digest, git, read_checksums  # noqa: E402

PD_FILES = (
    "pd_batch.sh",
    "pd_client.py",
    "pd_client.sh",
    "pd_layout.py",
    "pd_router.py",
    "pd_server.sh",
    "pd_smoke.py",
)
RECIPE_FILES = ("build_server.py", "check_weka.py", "server.py", "server.sh")
QUALITY_FILES = ("pd_quality.sh", "pd_quality.py", "pd_speed.py")
# Opt-in flags absent from the V3 pins. A pinned SGLang without them would ignore the setting.
PINNED_FLAGS = {
    "SGLANG_OPT_ERGO_CTX_FA4": "the FA4 context attention",
    "SGLANG_OPT_ERGO_PD_PACK": "the Ergo mixed-TP sender",
    "SGLANG_OPT_ERGO_SWA_CHUNK_EVICTION": "the SWA chunk eviction policy",
}


def prepare(
    point: str, mode: str, source: Path, client: Path, traces: Path, destination: Path
) -> None:
    if not (POINT.fullmatch(point) or POOL.fullmatch(point)):
        raise ValueError(f"unknown point {point}")
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("Prepare the release from a clean checkout.")
    bundle = json.loads((source / "manifest.json").read_text())
    if bundle["InferenceX"] != revision:
        raise ValueError("Pack both serving repositories with this InferenceX revision.")
    pins = load_pins(baseline=False)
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
    if runtime["installed.txt"] != digest(RECIPE / "requirements-client.txt"):
        raise ValueError("client runtime did not use pinned dependencies")
    read_checksums(traces, {"weka-processed.tar", "weka-resolved.tar"})
    points = yaml.safe_load((RECIPE / "points.yaml").read_text())
    specs = yaml.safe_load((HERE / "points.yaml").read_text())
    config = resolve_point(ROOT / "inferencex-e2e", point, specs[point], points, revision)
    with tarfile.open(source / "sglang.tar.gz") as tar:
        member = tar.extractfile("python/sglang/srt/environ.py")
        if member is None:
            raise ValueError("missing SGLang environment definitions")
        defined = member.read().decode()
    for role in config["official"]["roles"].values():
        for flag, feature in PINNED_FLAGS.items():
            if flag in role["env"] and f"{flag} =" not in defined:
                raise ValueError(f"the pinned SGLang lacks {feature}")
    config["ergo_mode"] = mode
    key = point + ("final" if mode == "agentx" else "quality")
    config["key"] = key
    release = destination / key
    release.mkdir(mode=0o700, parents=True)
    (release / "reference").mkdir()
    (release / "reference" / f"{key}.json").write_text(json.dumps(config, indent=2) + "\n")
    for role in config["layout"]:
        derived = role_reference(config, role)
        (release / "reference" / f"{derived['key']}.json").write_text(
            json.dumps(derived, indent=2) + "\n"
        )
    for name in PD_FILES:
        shutil.copyfile(HERE / name, release / name)
    for name in RECIPE_FILES:
        shutil.copyfile(RECIPE / name, release / name)
    if mode == "native":
        for name in QUALITY_FILES:
            shutil.copyfile(HERE / name, release / name)
        (release / "quality").mkdir()
        for file in sorted((RECIPE / "quality").iterdir()):
            if file.suffix in {".py", ".sh", ".txt", ".json"}:
                shutil.copyfile(file, release / "quality" / file.name)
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
            dict(point=key, nodes=config["nodes"], revision=revision, manifest=digest(checks))
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("point", help="Key in pd/points.yaml")
    parser.add_argument("mode", choices=["agentx", "native"])
    parser.add_argument("source", type=Path, help="Output of pack_server.py")
    parser.add_argument("client", type=Path, help="runtime.sha256 from build_client.py")
    parser.add_argument("traces", type=Path, help="weka.sha256 from prepare_data.py")
    parser.add_argument("destination", type=Path, help="Parent directory of fresh point releases")
    ns = parser.parse_args()
    prepare(ns.point, ns.mode, ns.source, ns.client, ns.traces, ns.destination.resolve())
