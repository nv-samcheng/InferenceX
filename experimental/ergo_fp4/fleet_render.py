"""Resolve a fleet of SGLang workers behind one router into a release reference."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import yaml
import render
from render import admit, check

from infx.bench.agentic.replay import ReplayConfig, replay_argv
from infx.results.agentic import _gpu_shape
from infx.srt_slurm.synthetic_acceptance import SGLANG_VARIABLES, build_overrides
from infx.srt_slurm.variants import deep_merge

HERE = Path(__file__).resolve().parent
POINT = re.compile(r"fleetc([1-9][0-9]{0,3})[a-z]*")
Json = dict[str, Any]
MAX_HOSTS = 18
CATALOG = "points.yaml"
# Worker geometry and cache plumbing that a fleet role may set directly.
FLEET_ARGS = {
    "tensor-parallel-size",
    "expert-parallel-size",
    "attn-dp-size",
    "enable-dp-lm-head",
    "load-balance-method",
    "disable-decode-cuda-graph",
    "cuda-graph-bs-decode",
    "max-prefill-tokens",
    "prefill-max-requests",
    "swa-full-tokens-ratio",
    "enable-hierarchical-cache",
    "hicache-size",
    "hicache-ratio",
    "hicache-io-backend",
    "hicache-mem-layout",
    "hicache-write-policy",
    "hicache-host-memory-mode",
    "hicache-storage-backend",
    "hicache-storage-prefetch-policy",
    "hicache-storage-backend-extra-config",
    "enable-unified-cache-external-linker",
    "unified-cache-external-linker-backend",
    "unified-cache-external-linker-config",
    "disaggregation-decode-enable-radix-cache",
    "disaggregation-decode-radix-cache-prompt-only",
    "disaggregation-decode-extra-slots",
    "optimistic-prefill-attempts",
}
FLEET_ENV = re.compile(
    r"(MC|MOONCAKE)_[A-Z0-9_]+|SGLANG_(DISAGGREGATION|DISAGG|MOONCAKE)_[A-Z0-9_]+"
)
TRANSPORT = {
    "MC_FORCE_MNNVL": "1",
    "SGLANG_MOONCAKE_CUSTOM_MEM_POOL": "NVLINK",
    "MC_USE_TENT": "0",
    "MC_USE_TEV1": "0",
    "MC_ENABLE_PARALLEL_REG_MR": "0",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "100000",
    "SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE": "100000",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "100000",
}
# Settings that a variant of an aggregated worker shares with the rest of its pool.
SHARED_ARGS = {
    "tensor-parallel-size",
    "expert-parallel-size",
    "attn-dp-size",
    "speculative-dspark-block-size",
    "enable-hierarchical-cache",
    "hicache-size",
}
ROUTER_KEYS = {
    "sgl-router": {"kind", "args", "buckets"},
    "pool": {"kind", "policy", "params", "tokens_per_byte"},
    "custom": {"kind", "module", "params"},
}
STORE_KEYS = {
    "gib_per_rank",
    "clients",
    "segments",
    "deferred",
    "devices",
    "protocol",
    "master_args",
    "provider_env",
    "in_process",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("fleet_" + path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def role_spec(name: str, spec: Json, base: Json) -> Json:
    check(
        set(spec) <= {"base", "workers", "args", "env", "deepgemm", "retraction-bytes-per-rank"},
        f"unknown {name} setting",
    )
    check(
        type(spec.get("workers")) is int and spec["workers"] >= 1,
        f"{name} worker count",
    )
    args, env = spec.get("args") or {}, spec.get("env") or {}
    extra = render.reviewed()
    admit(
        {k: v for k, v in args.items() if k not in FLEET_ARGS},
        render.ARGS,
        extra["args"],
        "serving argument",
    )
    for key in env:
        check(
            not render.LOCKED_ENV.search(key) or key in render.ENV,
            f"locked environment key {key}",
        )
    admit(
        {k: v for k, v in env.items() if not FLEET_ENV.fullmatch(k)},
        render.ENV,
        extra["env"],
        "environment key",
    )
    role = copy.deepcopy(base["official"]["roles"]["agg"])
    for key in SGLANG_VARIABLES:
        role["env"].pop(key)
    if name != "agg":
        role["env"].update(TRANSPORT)
    role = deep_merge(role, {"args": args, "env": env})
    role["args"] = {
        k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v
        for k, v in role["args"].items()
    }
    a, e = role["args"], role["env"]
    check(all(isinstance(v, str) for v in e.values()), "non-string role environment")
    tp = a["tensor-parallel-size"]
    check(
        type(tp) is int and tp % 4 == 0 and 4 <= tp <= 4 * MAX_HOSTS,
        f"{name} tensor parallelism",
    )
    ep = a["expert-parallel-size"]
    check(type(ep) is int and ep > 0 and tp % ep == 0, f"{name} expert parallelism")
    role["nodes"] = tp // 4
    if name != "agg":
        a.update({"disaggregation-mode": name, "disaggregation-transfer-backend": "mooncake"})
        if name == "prefill":
            a["disaggregation-bootstrap-port"] = 8998
    check(int(a.get("stream-interval", 1)) <= 60, "stream interval above 60")
    check("SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS" not in e, "fused prefill FFN norms")
    # Same boundary rule as single-worker recipes: graphs may cross the sequence-parallel
    # threshold only on the sequence-parallel graph path.
    threshold = int(e.get("SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS", "2048"))
    if a.get("moe-a2a-backend") == "none" and e.get("SGLANG_OPT_ERGO_SP_PREFILL_GRAPH") == "1":
        buckets = a.get("cuda-graph-bs-prefill") or []
        check(
            a.get("disable-prefill-cuda-graph") is False
            and a.get("cuda-graph-backend-prefill") == "breakable"
            and all(type(b) is int and b > 0 for b in buckets)
            and buckets == sorted(set(buckets))
            and threshold - 1 in buckets
            and buckets[-1] == a.get("cuda-graph-max-bs-prefill"),
            f"{name}: sequence-parallel graphs need ordered buckets up to the limit",
        )
    elif not a.get("disable-prefill-cuda-graph") and a.get("moe-a2a-backend") == "megamoe":
        limit = a.get("cuda-graph-max-bs-prefill", 0)
        if e.get("SGLANG_OPT_ERGO_SP_PREFILL_GRAPH") == "1":
            buckets = a.get("cuda-graph-bs-prefill") or []
            peer = int(e.get("SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS", 0))
            check(
                a.get("disable-attn-tp-gather") is True
                and threshold - 1 in buckets
                and (not peer or peer > limit or peer - 1 in buckets),
                f"{name}: sequence-parallel graphs need buckets below each threshold",
            )
        else:
            check(
                0 < limit < threshold,
                f"{name}: prefill graphs cross the sequence-parallel threshold",
            )
    lifted = render.superseded(role)
    if e.get("SGLANG_OPT_ERGO_EP8_REPLICAS", "0") != "0" and "replicas" not in lifted:
        # Replica placement is voted on during prefill, which a decode worker never runs.
        votes = name == "agg" or (
            name == "decode" and e.get("SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE") == "1"
        )
        check(
            votes and tp == ep == 8,
            f"{name}: EP8 replicas need an aggregated TP8 worker or decode-driven refresh",
        )
        check(
            render.replicas_complete(e),
            f"{name}: incomplete replicas",
        )
        check(
            a.get("disable-prefill-cuda-graph") is True
            or 0 < a.get("cuda-graph-max-bs-prefill", 0) < 4096,
            f"{name}: EP8 replica voting requires prefill graph buckets below 4096 rows",
        )
        check(
            a.get("chunked-prefill-size", 0) >= 4096,
            f"{name}: EP8 replicas need 4096-row chunks",
        )
    if "persistent-experts" in lifted:
        pass
    elif e.get("SGLANG_OPT_ERGO_PE8_MEGA") == "1":
        check(tp == ep == 8, f"{name}: PE8 requires TP8")
        check(
            all(e.get(k) == v for k, v in render.PE8.items()),
            f"{name}: incomplete PE8 settings",
        )
        check(
            e.get("SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS") != "1",
            f"{name}: PE8 requires the FP32 push boundary",
        )
    else:
        check(
            not {"SGLANG_OPT_ERGO_PE_T16", "SGLANG_OPT_ERGO_PE8_COALESCED"} & e.keys(),
            f"{name}: tile and coalescing options require the persistent expert path",
        )
    return role


def variant_spec(name: str, spec: Json, base: Json, role: Json) -> Json:
    """Settings of the last workers of a pool, which may differ from the others."""
    variant = spec["variant"]
    check(name == "agg" and set(variant) <= {"workers", "args", "env"}, "unknown variant setting")
    count = variant.get("workers")
    check(type(count) is int and 0 < count < spec["workers"], "variant worker count")
    args = variant.get("args") or {}
    check(not SHARED_ARGS & args.keys(), "a variant keeps the pool's shape, depth and host cache")
    merged = {
        **{k: v for k, v in spec.items() if k != "variant"},
        "args": {**(spec.get("args") or {}), **args},
        "env": {**(spec.get("env") or {}), **(variant.get("env") or {})},
    }
    other = role_spec(name, merged, base)
    render.check_combinations(other, spec.get("deepgemm"))
    if "deepgemm" in spec:
        render.deepgemm_policy(spec["deepgemm"], other["env"])
    check_borrowing({name: other}, {name: spec["workers"]})
    check(other != role, "the variant equals the other workers")
    check(
        all(type(r["args"].get("max-running-requests")) is int for r in (role, other)),
        "a pool with a variant needs max-running-requests",
    )
    return {"first": spec["workers"] - count, "args": other["args"], "env": other["env"]}


def router_spec(spec: Json, roles: dict[str, Json], counts: dict[str, int]) -> Json:
    kind = spec.get("kind")
    check(kind in ROUTER_KEYS and set(spec) <= ROUTER_KEYS[kind], "unknown router setting")
    out = copy.deepcopy(spec)
    if kind == "pool":
        check(set(roles) == {"agg"}, "the pool router serves aggregated workers")
        policy = out.setdefault("policy", "default")
        out.setdefault("params", {})
        files = [HERE / "fleet/pool_router.py", HERE / f"fleet/policies/{policy}.py"]
        check(
            re.fullmatch(r"[a-z0-9_]+", policy) is not None and files[1].is_file(),
            "unknown policy",
        )
        module(files[1]).make_policy(copy.deepcopy(out["params"]))
        out["sha256"] = {f.name: digest(f) for f in files}
    elif kind == "custom":
        name = out.get("module", "")
        out.setdefault("params", {})
        file = HERE / f"fleet/routers/{name}.py"
        check(
            re.fullmatch(r"[a-z0-9_]+", name) is not None and file.is_file(),
            "unknown router module",
        )
        module(file).check(copy.deepcopy(out["params"]), copy.deepcopy(roles), dict(counts))
        out["sha256"] = {file.name: digest(file)}
    else:
        out["args"] = [str(x) for x in out.get("args", [])]
        check(
            not {"--worker-urls", "--host", "--port", "--bucket-config"} & set(out["args"]),
            "reserved router flag",
        )
    return out


def store_spec(spec: Json, roles: dict[str, Json]) -> Json:
    check(set(spec) <= STORE_KEYS and "gib_per_rank" in spec, "unknown KV store setting")
    out = {
        "clients": sorted(roles),
        "segments": 4,
        "deferred": False,
        "protocol": "rdma",
        "master_args": [],
        "provider_env": {},
        "in_process": False,
        "devices": "",
        **copy.deepcopy(spec),
    }
    size = out["gib_per_rank"]
    if not isinstance(size, dict):
        size = out["gib_per_rank"] = dict.fromkeys(sorted(roles), size)
    check(
        set(size) <= roles.keys()
        and set(out["clients"]) <= roles.keys()
        and all(v > 0 for v in size.values())
        and size
        and out["segments"] > 0,
        "invalid KV store",
    )
    out["master_args"] = [str(x) for x in out["master_args"]]
    check(
        all(FLEET_ENV.fullmatch(k) for k in out["provider_env"]),
        "unknown KV provider environment",
    )
    return out


def check_borrowing(roles: dict[str, Json], counts: dict[str, int]) -> None:
    """Host cache memory may be borrowed only from decode hosts of the same fleet."""
    prefix = "SGLANG_OPT_HICACHE_FABRIC_"
    for name, role in roles.items():
        env = role["env"]
        check(
            env.get(prefix + "LENDERS", "{DECODE_HOSTS}") == "{DECODE_HOSTS}"
            and (name == "prefill" or prefix + "LENDERS" not in env)
            and (name == "decode" or prefix + "LEND_GB" not in env),
            f"{name}: only prefill may borrow host memory, and only from {{DECODE_HOSTS}}",
        )
        if prefix + "LENDERS" in env:
            decode = roles["decode"]
            want = float(env.get(prefix + "GB", 0)) * 4 * role["nodes"] * counts[name]
            have = float(decode["env"].get(prefix + "LEND_GB", 0))
            have *= decode["nodes"] * counts["decode"]
            check(0 < want <= have, f"prefill borrows {want:.0f} GB, decode lends {have:.0f} GB")
            check(role["args"].get("enable-hierarchical-cache"), "borrowing needs HiCache")


def host_pool_gb(role: Json) -> float:
    """Declared host cache per rank. `--hicache-size` sizes only the target pools, so a
    borrowing role, whose draft pool is large, also declares the draft KV beside them."""
    size, env = role["args"]["hicache-size"], role["env"]
    if "SGLANG_OPT_HICACHE_FABRIC_LENDERS" not in env:
        return size
    ratio = env.get("SGLANG_HICACHE_SWA_HOST_RATIO")
    check(ratio is not None, "borrowing needs SGLANG_HICACHE_SWA_HOST_RATIO")
    window = float(env.get("SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO", 0)) or 1.0
    # Bytes per token and KV head: 4096 full attention, 24576 sliding window, 2560 draft.
    return size * (1 + 2560 * min(window, 1.0) / (4096 + 24576 * float(ratio)))


def resolve(ix: Path, point: str, patch: Json, revision: str) -> Json:
    match = POINT.fullmatch(point)
    if match is None:
        raise ValueError(point)
    check(not point.endswith("baseline"), "stock controls use a single worker")
    conc = match[1]
    check(set(patch) <= {"roles", "router", "kvstore", "client"}, "unknown fleet key")
    names = sorted(patch["roles"], reverse=True)  # prefill before decode
    check(
        names in (["agg"], ["prefill", "decode"]),
        "fleet roles are agg, or prefill and decode",
    )
    disagg = names != ["agg"]
    catalog = yaml.safe_load((HERE / CATALOG).read_text())
    bases, roles, policies, variant = {}, {}, {}, None
    for name in names:
        full = spec = patch["roles"][name]
        if "variant" in spec:
            spec = {k: v for k, v in spec.items() if k != "variant"}
        check(spec.get("base") in catalog, f"{name}: unknown base recipe")
        bases[name] = render.resolve(ix, spec["base"], catalog[spec["base"]], revision)
        roles[name] = role_spec(name, spec, bases[name])
        render.check_combinations(roles[name], spec.get("deepgemm"))
        if "variant" in full:
            variant = variant_spec(name, full, bases[name], roles[name])
        if "deepgemm" in spec:
            policies[name] = render.deepgemm_policy(spec["deepgemm"], roles[name]["env"])
    check(
        len({r["args"]["speculative-dspark-block-size"] for r in roles.values()}) == 1,
        "every role needs the same DSpark depth",
    )
    check(
        len(
            {
                r["args"]["tensor-parallel-size"] // r["args"].get("attn-dp-size", 1)
                for r in roles.values()
            }
        )
        == 1,
        "Mooncake transfer of draft KV needs equal attention tensor parallelism",
    )
    lead = names[-1]
    config = copy.deepcopy(bases[lead])
    official, env = config["official"], config["client_env"]
    official["roles"] = roles
    counts = {n: patch["roles"][n]["workers"] for n in names}
    for name in names:
        if any("{DECODE_HOSTS}" in v for v in roles[name]["env"].values()):
            check(
                name == "prefill"
                and roles["decode"]["nodes"] * counts["decode"] % counts[name] == 0,
                "{DECODE_HOSTS} needs decode hosts divisible among prefill workers",
            )
    check_borrowing(roles, counts)
    fleet: Json = {
        "workers": counts,
        "router": router_spec(patch["router"], roles, counts),
    }
    if "kvstore" in patch:
        fleet["kvstore"] = store_spec(patch["kvstore"], roles)
    if variant:
        check(fleet["router"]["kind"] == "pool", "a variant needs the pool router")
        fleet["variant"] = variant
    check(
        variant or fleet["router"].get("policy") != "overflow",
        "the overflow policy needs a pool with a variant",
    )
    official["ergo_fleet"] = fleet
    official.pop("ergo_deepgemm", None)
    if policies:
        official["ergo_deepgemm"] = policies

    env.pop("RECIPE_FINGERPRINT")
    env.update(DISAGG="true" if disagg else "false", CONC=conc, CONC_LIST=conc)
    # A short grace can cancel long responses issued near the end of the send window.
    env["AIPERF_BENCHMARK_GRACE_PERIOD"] = "600"
    endpoints, total, label = {}, 0, []
    host_gb = store_gib = 0.0
    for prefix in ("PREFILL", "DECODE"):
        name = prefix.lower() if disagg else "agg"
        a = roles[name]["args"]
        tp = a["tensor-parallel-size"]
        count = counts[name] if disagg or prefix == "PREFILL" else 0
        total += tp * count
        dp = "true" if a.get("attn-dp-size", 1) > 1 else "false"
        fields = dict(
            NUM_WORKERS=count,
            GPUS_PER_WORKER=tp,
            TP=tp,
            EP=a["expert-parallel-size"],
            DP_ATTN=dp,
        )
        env.update({f"{prefix}_{k}": str(v) for k, v in fields.items()})
    for name in names:
        a, count = roles[name]["args"], counts[name]
        tp = a["tensor-parallel-size"]
        endpoints[f"SRT_{name.upper()}_ENDPOINTS"] = ",".join(
            f"W{name.upper()}{i}:30000" for i in range(count)
        )
        if a.get("enable-hierarchical-cache"):
            check("hicache-size" in a, f"{name}: state hicache-size explicitly")
            host_gb += host_pool_gb(roles[name]) * tp * count
        backup = patch["roles"][name].get("retraction-bytes-per-rank")
        ratio_backup = (
            name == "decode"
            and not a.get("enable-hierarchical-cache")
            and not a.get("disaggregation-decode-enable-radix-cache")
            and a.get("hicache-ratio", 0) > 0
        )
        if backup is not None or ratio_backup:
            check(
                ratio_backup and type(backup) is int and backup > 0,
                "declare measured retraction-bytes-per-rank for ratio-based decode backup",
            )
            host_gb += backup * tp * count / 1e9
        store_gib += fleet.get("kvstore", {}).get("gib_per_rank", {}).get(name, 0) * tp * count
        dp = f" DP{a['attn-dp-size']}" if a.get("attn-dp-size", 1) > 1 else ""
        shape = f"TP{tp}{dp} EP{a['expert-parallel-size']}"
        if variant:
            label.append(f"{variant['first']}x {name} {shape}")
            label.append(f"{count - variant['first']}x {name} variant {shape}")
        else:
            label.append(f"{count}x {name} {shape}")
    bench = official["benchmark"]
    for key in (
        "KV_OFFLOAD_BACKEND",
        "KV_OFFLOAD_BACKEND_METADATA",
        "KV_OFFLOAD_DRAM_SIZE",
    ):
        env.pop(key, None)
    bench["env"].pop("KV_OFFLOAD_DRAM_SIZE", None)
    env["KV_OFFLOADING"] = "none"
    if host_gb or store_gib:
        backend = "mooncake" if "kvstore" in fleet else "hicache"
        # HiCache takes decimal GB, while the Mooncake providers allocate binary GiB.
        if not host_gb and store_gib.is_integer():
            size = f"{int(store_gib)}GiB"
        else:
            size = f"{round(host_gb + store_gib * (1 << 30) / 1e9)}GB"
        env.update(
            KV_OFFLOADING="dram",
            KV_OFFLOAD_BACKEND=backend,
            KV_OFFLOAD_BACKEND_METADATA=json.dumps({"name": backend}),
            KV_OFFLOAD_DRAM_SIZE=size,
        )
        bench["env"]["KV_OFFLOAD_DRAM_SIZE"] = size
    placement = patch.get("client", "dedicated")
    check(placement in ("dedicated", "colocated"), "unknown client placement")
    dedicated = placement == "dedicated"
    bench.pop("placement", None)
    if dedicated:
        bench["placement"] = {"node": "dedicated"}
    nodes = total // 4 + int(dedicated)
    check(nodes <= MAX_HOSTS, "a fleet must fit in one NVL72 domain")
    check(_gpu_shape(env)[1] == total, "physical GPU count")

    values = build_overrides(official, "sglang", env)
    check(
        values[::2] == ["--set"] * (len(SGLANG_VARIABLES) * len(roles)),
        "golden AL override missing",
    )
    for pair in values[1::2]:
        key, value = pair.split("=", 1)
        _, name, _, var = key.split(".")
        check(
            var in SGLANG_VARIABLES and var not in roles[name]["env"],
            "unexpected acceptance setting",
        )
        roles[name]["env"][var] = json.loads(value)
        if variant:
            variant["env"][var] = json.loads(value)
    client = dict(
        env,
        TOKENIZER="/path/to/Ergo",
        SRT_FRONTEND_HOST="HEAD",
        SRT_FRONTEND_PORT="8000",
        **endpoints,
    )
    argv = render_argv(client)
    canonical = json.dumps([official, env], sort_keys=True, separators=(",", ":"))
    env["RECIPE_FINGERPRINT"] = hashlib.sha256(canonical.encode()).hexdigest()
    config.update(
        key=point,
        golden_acceptance_length=roles[lead]["env"]["SGLANG_SIMULATE_ACC_LEN"],
        selector={n: b["selector"] for n, b in bases.items()},
        patch=patch,
        example_argv=argv,
        physical_gpus=total,
        nodes=nodes,
        dedicated_client=dedicated,
        source_sha256=hashlib.sha256(
            "".join(b["source_sha256"] for b in bases.values()).encode()
        ).hexdigest(),
        layout_label=" + ".join(label),
    )
    return config


def render_argv(client: dict[str, str]) -> list[str]:
    return replay_argv(ReplayConfig.from_env(client, Path("/output")), "agentx")
