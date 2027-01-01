from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import socket
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

GPUS_PER_HOST = 4


def require(ok: bool, detail: object) -> None:
    if not ok:
        raise RuntimeError(detail)


def fingerprint(recipe: dict[str, Any], env: dict[str, str]) -> str:
    """Same canonical form as the recipe fingerprint checked by server.py."""
    canonical = json.dumps([recipe, env], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def role_reference(config: dict[str, Any], role: str) -> dict[str, Any]:
    """Single-role reference that the recipe's server.py serves and verifies unchanged."""
    official = copy.deepcopy(config["official"])
    official["roles"] = {"agg": official["roles"][role]}
    env = {k: v for k, v in config["client_env"].items() if k != "RECIPE_FINGERPRINT"}
    env["RECIPE_FINGERPRINT"] = fingerprint(official, env)
    tp = config["layout"][role]["tp"]
    return dict(
        key=f"{config['key']}-{role}",
        ergo_mode=config["ergo_mode"],
        ergo_build=config["ergo_build"],
        golden_acceptance_length=config["golden_acceptance_length"],
        official=official,
        client_env=env,
        physical_gpus=tp,
        nodes=tp // GPUS_PER_HOST,
        dedicated_client=False,
        source_sha256=config["source_sha256"][role],
        infx_revision=config["infx_revision"],
    )


def check_release(release: Path, point: str) -> list[object]:
    """Verify the PD reference against its role references and return the batch shape."""
    config = json.loads((release / "reference" / f"{point}.json").read_text())
    for role in config["layout"]:
        derived = json.loads((release / "reference" / f"{point}-{role}.json").read_text())
        require(derived == role_reference(config, role), f"{role} reference differs")
    source = json.loads((release / "server-source" / "manifest.json").read_text())
    env = config["client_env"]
    require(
        config["key"] == point
        and point.endswith({"agentx": "final", "native": "quality"}[config["ergo_mode"]])
        and config["ergo_build"] == 1
        and (release / "build_server.py").is_file()
        and source["InferenceX"] == config["infx_revision"]
        and env["DURATION"] == "3600"
        and env["AIPERF_EXPERIMENTAL_FAST"] == "0",
        "release",
    )
    servers = sum(shape["nodes"] * shape["workers"] for shape in config["layout"].values())
    return [config["nodes"], servers, config["ergo_mode"], config["ergo_build"]]


def assign(
    reference: dict[str, Any],
    hosts: list[str],
    resolve: Callable[[str], str] = socket.gethostbyname,
) -> dict[str, Any]:
    """Workers take hosts in layout order: prefill before decode, or the pool's aggregate
    workers. A dedicated client host comes last. Otherwise the client shares the last worker's
    rank host without head services, or the first host when that worker has one host."""
    require(len(hosts) == reference["nodes"] == len(set(hosts)), "host count")
    workers = []
    cursor = 0
    for role, shape in reference["layout"].items():
        require(shape["nodes"] * GPUS_PER_HOST == shape["tp"], f"{role} TP must fill whole hosts")
        for index in range(shape["workers"]):
            nodes = hosts[cursor : cursor + shape["nodes"]]
            cursor += shape["nodes"]
            ips = [resolve(n) for n in nodes]
            require(not any(ip.startswith("127.") for ip in ips), "loopback worker address")
            workers.append(
                dict(
                    role=role,
                    name=f"{role}{index}",
                    key=f"{reference['key']}-{role}",
                    tp=shape["tp"],
                    nodes=nodes,
                    ips=ips,
                    port=reference["worker_port"],
                )
            )
    dedicated = reference["dedicated_client"]
    require(cursor + int(dedicated) == len(hosts), "host count does not match the serving layout")
    gpus = sum(w["tp"] for w in workers)
    require(gpus == reference["physical_gpus"], "serving GPU count")
    last = workers[-1]["nodes"]
    shared = last[-1] if len(last) > 1 else hosts[0]
    return dict(
        hosts=hosts,
        workers=workers,
        servers=hosts[:cursor],
        router=dict(host=hosts[0], ip=resolve(hosts[0]), port=reference["router_port"]),
        client=hosts[cursor] if dedicated else shared,
        physical_gpus=gpus,
        allocated_gpus=GPUS_PER_HOST * len(hosts),
    )


def expand(nodelist: str) -> list[str]:
    out = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True)
    return out.splitlines()


def fields(line: str) -> dict[str, str]:
    return dict(t.split("=", 1) for t in line.split() if "=" in t)


def time_limit(reference: dict[str, Any]) -> str:
    """A timed pool keeps the aggregate limit; other releases run four hours."""
    timed_pool = list(reference["layout"]) == ["agg"] and reference["ergo_mode"] == "agentx"
    return "02:15:00" if timed_pool else "04:00:00"


def place(run: Path) -> dict[str, Any]:
    """Check the allocation against the reference and record the worker layout."""
    env = os.environ
    reference = json.loads((run / "reference.json").read_text())
    hosts = (run / "nodes.txt").read_text().splitlines()
    require(reference["key"] == env["POINT"], "point")
    job = fields((run / "scontrol.txt").read_text())
    for key, value in dict(
        JobId=env["J"],
        JobName=env["SLURM_JOB_NAME"],
        JobState="RUNNING",
        Account=env["EXPECTED_ACCOUNT"],
        Partition="batch",
        QOS="normal",
        NumNodes=str(len(hosts)),
        TimeLimit=time_limit(reference),
    ).items():
        require(job.get(key) == value, (key, job.get(key), value))
    require(job["UserId"].split("(")[0] == env["EXPECTED_USER"], "ownership")
    if env["LEASE_PREFIX"] != "none":
        require(job["Comment"].startswith(env["LEASE_PREFIX"]), "ownership")
    require(f"gres/gpu={GPUS_PER_HOST * len(hosts)}" in job["AllocTRES"].split(","), "GPU count")
    require(hosts == expand(job["NodeList"]), "placement")
    require(all(re.fullmatch(r"nvl72[a-z0-9]+-T[0-9]+", h) for h in hosts), "unexpected hostname")
    blocks = [
        line
        for line in (run / "topology.txt").read_text().splitlines()
        if hosts[0].split("-")[0] + "-" in line and "BlockName=" in line and "Nodes=" in line
    ]
    valid = [line for line in blocks if set(hosts) <= set(expand(fields(line)["Nodes"]))]
    require(len(valid) == 1, (hosts, valid))
    (run / "domain.txt").write_text(valid[0] + "\n")
    layout = assign(reference, hosts)
    layout["domain"] = fields(valid[0])
    (run / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    return layout


def bind(layout: dict[str, Any], worker: str, rank: int) -> str:
    """Address of this worker rank, checked against the local host name."""
    entry = next(w for w in layout["workers"] if w["name"] == worker)
    require(entry["nodes"][rank] == socket.gethostname().split(".")[0], "worker rank placement")
    ip: str = entry["ips"][rank]
    return ip


def main() -> None:
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("place").add_argument("run", type=Path)
    release = actions.add_parser("check-release")
    release.add_argument("release", type=Path)
    release.add_argument("point")
    render = actions.add_parser("render")
    render.add_argument("reference", type=Path)
    render.add_argument("hosts", nargs="+")
    address = actions.add_parser("bind")
    address.add_argument("layout", type=Path)
    address.add_argument("worker")
    address.add_argument("rank", type=int)
    ns = parser.parse_args()
    if ns.action == "place":
        print(json.dumps(place(ns.run)))
    elif ns.action == "check-release":
        print(*check_release(ns.release, ns.point))
    elif ns.action == "render":
        reference = json.loads(ns.reference.read_text())
        print(json.dumps(assign(reference, ns.hosts, lambda h: "192.0.2.1"), indent=2))
    else:
        print(bind(json.loads(ns.layout.read_text()), ns.worker, ns.rank))


if __name__ == "__main__":
    main()
