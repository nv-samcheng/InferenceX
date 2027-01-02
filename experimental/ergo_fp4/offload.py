from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from infx.bench.env import parse_size_gb

Json = dict[str, Any]
FABRIC = "SGLANG_OPT_HICACHE_FABRIC_"
# One KV head per rank at attention TP8: (K + V) * layers * head width * item size.
TOKEN_BYTES = {"full": 4096, "swa": 24576, "draft": 2560}
POOL = re.compile(r"Allocating (\w+) hierarchical KV host pool: (\d+) tokens")
MAPPED = re.compile(r"rank totals ([\d.]+) local, ([\d.]+) remote")
LENT = re.compile(r"\(([\d.]+) of ([\d.]+) GB used\)")


def require(ok: object, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def host_pools(log: Path, offset: int, role: Json, backup: int) -> tuple[int, float, float]:
    """Logical bytes and local/remote placement in decimal GB on four serving ranks."""
    ranks = range(4 * offset, 4 * offset + 4)
    pools: dict[int, dict[str, int]] = {tp: {} for tp in ranks}
    mapping: dict[int, list[tuple[float, float]]] = {tp: [] for tp in ranks}
    lent: list[float] = []
    args, env = role["args"], role["env"]
    budget = float(env.get(FABRIC + "LEND_GB", 0))
    with log.open(errors="replace") as lines:
        for line in lines:
            if "GB used)" in line and (m := LENT.search(line)):
                require(float(m[2]) == budget, f"{log.name}: wrong lender budget")
                lent.append(float(m[1]))
            if "KV host pool:" not in line and "HiCache fabric mapping:" not in line:
                continue
            tag = re.search(r"\bTP(\d+) EP\d+ PID\d+\]", line)
            require(tag and int(tag[1]) in ranks, f"{log.name}: wrong KV rank")
            tp = int(tag[1])
            if m := POOL.search(line):
                require(m[1] not in pools[tp], f"{log.name}: duplicate KV pool")
                pools[tp][m[1]] = int(m[2])
            elif m := MAPPED.search(line):
                mapping[tp].append((float(m[1]), float(m[2])))
            else:
                raise ValueError(f"{log.name}: unknown KV allocation")
    require(bool(lent) == bool(budget), f"{log.name}: missing or unexpected lender")
    peak = max(lent, default=0)
    require(peak <= budget, f"{log.name}: exceeded lender budget")
    # Rank totals and lender peaks are printed to 0.1 GB. Bound each independently.
    local = peak + (0.05 if lent else 0)
    remote = 0.0
    logical = 0
    for tp, tokens in pools.items():
        expected = bool(backup or args.get("enable-hierarchical-cache"))
        require(
            tokens.keys() == (TOKEN_BYTES.keys() if expected else set()), f"{log.name}: KV pools"
        )
        nbytes = sum(TOKEN_BYTES[k] * n for k, n in tokens.items())
        if expected:
            require(min(tokens.values()) > 0, f"{log.name}: empty KV pool")
            require(args["tensor-parallel-size"] == 8 * args.get("attn-dp-size", 1), "KV geometry")
        if backup:
            require(nbytes == backup, f"{log.name}: TP{tp} retraction {nbytes} != {backup}")
        logical += nbytes
        if FABRIC + "LENDERS" in env:
            require(len(mapping[tp]) == len(TOKEN_BYTES), f"{log.name}: incomplete KV mapping")
            here, there = mapping[tp][-1]
            require(here + there + 0.1 >= nbytes / 1e9, f"{log.name}: incomplete KV placement")
            local += here + 0.05
            remote += there
        else:
            require(not mapping[tp], f"{log.name}: unexpected KV mapping")
            local += nbytes / 1e9
    return logical, local, remote - peak


def audit(run: Path, cfg: Json, layout: Json) -> Json:
    """Check offload capacity on both sides of a fleet comparison, without counting loans twice."""
    official = cfg["official"]
    store = official["ergo_fleet"].get("kvstore", {})
    logical = 0
    balance = tolerance = 0.0
    upper: dict[int, float] = {}
    providers = set()
    for worker in layout["workers"]:
        name = worker["role"]
        role = official["roles"][name]
        backup = cfg["patch"]["roles"][name].get("retraction-bytes-per-rank", 0)
        for offset, node in enumerate(worker["nodes"]):
            rank = worker["first"] + offset
            require(node == layout["servers"][rank] and rank not in upper, "offload placement")
            lead = offset == 0 and worker["name"] in ("agg0", "decode0")
            log = run / ("server.log" if lead else f"server-rank{rank}.log")
            size, local, delta = host_pools(log, offset, role, backup)
            balance += delta
            if FABRIC + "LENDERS" in role["env"]:
                tolerance += 4 * 0.05
            if FABRIC + "LEND_GB" in role["env"]:
                tolerance += 0.05
            if gib := store.get("gib_per_rank", {}).get(name):
                segments = store["segments"]
                segment = int(4 * gib / segments * (1 << 30))
                for i in range(segments):
                    path = run / f"kvstore-{rank}-{i}.log"
                    providers.add(path)
                    data = path.read_text(errors="replace")
                    require(
                        re.findall(r"Allocated NUMA-segmented buffer: (\d+) bytes", data)
                        == [str(segment)]
                        and re.findall(r"^setup (\S+)", data, re.MULTILINE) == ["0"],
                        f"{path.name}: Mooncake allocation",
                    )
                size += segments * segment
                local += segments * segment / 1e9
            logical += size
            platform = (run / f"platform-{rank}.log").read_text()
            mem = re.search(r"^MemTotal:\s+(\d+) kB", platform, re.MULTILINE)
            require(mem and local <= min(960, int(mem[1]) * 1024 / 1e9), f"host {rank}: KV cap")
            upper[rank] = math.ceil(local * 1e6) / 1e6
    require(providers == set(run.glob("kvstore-[0-9]*-*.log")), "unexpected store provider")
    require(len(upper) * 4 == cfg["physical_gpus"], "missing serving host")
    require(abs(balance) <= tolerance + 1e-6, "KV borrower and lender totals differ")
    key = "KV_OFFLOAD_DRAM_SIZE"
    declared = cfg["client_env"][key]
    require(declared == official["benchmark"]["env"][key], "inconsistent DRAM declaration")
    require(round(logical / 1e9) == parse_size_gb(key, declared), f"{logical} bytes != {declared}")
    return dict(declared=declared, logical_bytes=logical, physical_upper_gb=upper)
