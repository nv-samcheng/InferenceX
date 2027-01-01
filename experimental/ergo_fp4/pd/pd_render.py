from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from render import FEATURES, check, resolve  # noqa: E402

from pd_layout import fingerprint  # noqa: E402

from infx.bench.agentic.replay import ReplayConfig, replay_argv  # noqa: E402
from infx.results.agentic import _gpu_shape  # noqa: E402
from infx.srt_slurm.synthetic_acceptance import SGLANG_VARIABLES, build_overrides  # noqa: E402

POINT = re.compile(r"p([48])x([1-9])d([48])x([1-9])c([1-9][0-9]*)[a-z]*")
# A pool runs m identical TP8 aggregate workers behind one router.
POOL = re.compile(r"a8x([2-9])c([1-9][0-9]*)[a-z]*")
ROLES = ("prefill", "decode")
ROUTER_PORT = 8000
WORKER_PORT = 30000
BOOTSTRAP_PORT = 8998
ROLE_ARGS = {
    "chunked-prefill-size",
    "cuda-graph-backend-prefill",
    "cuda-graph-bs-prefill",
    "cuda-graph-max-bs-decode",
    "cuda-graph-max-bs-prefill",
    "disable-decode-cuda-graph",
    "disable-prefill-cuda-graph",
    "disaggregation-decode-enable-radix-cache",
    "disaggregation-decode-extra-slots",
    "disaggregation-decode-radix-cache-prompt-only",
    "disaggregation-decode-retraction-backup",
    "enable-hierarchical-cache",
    "hicache-io-backend",
    "hicache-mem-layout",
    "hicache-size",
    "hicache-write-policy",
    "max-prefill-tokens",
    "max-running-requests",
    "mem-fraction-static",
    "prefill-decode-interval",
    "prefill-decode-interval-min-bs",
    "schedule-policy",
    "shortest-prefill-aging-factor",
    "speculative-dspark-block-size",
}
ROLE_ENV = {
    "SGLANG_DISAGG_STAGING_BUFFER",
    "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS",
    "SGLANG_ERGO_SP_REPLICATED_SHARED",
    "SGLANG_HICACHE_SWA_HOST_RATIO",
    "SGLANG_OPT_ERGO_CTX_FA4",
    "SGLANG_OPT_ERGO_PD_PACK",
    "SGLANG_OPT_ERGO_SP_PREFILL_GRAPH",
    "SGLANG_OPT_ERGO_SWA_CHUNK_EVICTION",
}
# Opt-in role settings and the only value a point may give each.
ROLE_FLAGS = {
    "SGLANG_OPT_ERGO_CTX_FA4": FEATURES["SGLANG_OPT_ERGO_CTX_FA4"],
    "SGLANG_OPT_ERGO_SWA_CHUNK_EVICTION": "1",
}
MOONCAKE_ENV = {
    "MC_FORCE_MNNVL": "1",
    "SGLANG_MOONCAKE_CUSTOM_MEM_POOL": "NVLINK",
    "MC_USE_TENT": "0",
    "MC_USE_TEV1": "0",
    "MC_ENABLE_PARALLEL_REG_MR": "0",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "100000",
    "SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE": "100000",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "100000",
}
SHAPE_FIELDS = ("NUM_WORKERS", "GPUS_PER_WORKER", "TP", "EP", "PP_SIZE", "DCP_SIZE", "PCP_SIZE")
# sgl-router from the serving image. With one worker per role the router classifies each
# worker from /server_info and forwards every request to both, so no routing policy applies.
ROUTER_ARGV = [
    "/opt/sglang/bin/sgl-router",
    "--model-id",
    "Amazon-FMR/Ergo",
    "--no-tokenizer",
    "--host",
    "0.0.0.0",
    "--port",
    str(ROUTER_PORT),
    "--request-timeout-secs",
    "14400",
    "--stream-idle-timeout-secs",
    "3600",
    "--stale-request-timeout-secs",
    "14400",
    "--retry-max-attempts",
    "1",
    "--disable-circuit-breaker",
    "--shutdown-drain-secs",
    "0",
]
# Scheduling limits a pool may set on its aggregate template.
POOL_ARGS = {
    "cuda-graph-max-bs-decode",
    "max-running-requests",
    "prefill-decode-interval",
    "prefill-decode-interval-min-bs",
}
# Stock session affinity on the conversation header AgentX sends with every turn. The router's default
# routing keeps a session on its worker while that worker is admissible, a pool sets no admission
# limit, and the idle timeout outlasts the job. The image's router refuses pressure-guard flags
# outside its legacy routing.
POOL_ROUTER = {
    "policy": "session_aware",
    "session-id-header": "x-correlation-id",
    "session-idle-secs": 14400,
}


def overlay(base: dict[str, Any], change: dict[str, Any] | None) -> dict[str, Any]:
    """Apply a point override where None removes the key."""
    out = dict(base)
    for key, value in (change or {}).items():
        if value is None:
            check(key in out, f"cannot remove absent setting {key}")
            out.pop(key)
        else:
            out[key] = value
    return out


def check_precision(name: str, role: dict[str, Any]) -> None:
    args, env = role["args"], role["env"]
    check(
        args["dtype"] == "bfloat16"
        and args["enable-fp32-lm-head"] is True
        and args["kv-cache-dtype"] == "fp8_e4m3"
        and args.get("swa-kv-cache-dtype", env.get("SGLANG_OPT_SWA_KV_CACHE_DTYPE")) == "bf16"
        and args["speculative-algorithm"] == "DSPARK",
        f"{name} role changes the Ergo precision recipe",
    )


def role_config(
    ix: Path, name: str, tp: int, spec: dict[str, Any], points: dict[str, Any], revision: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    check(set(spec) <= {"template", "args", "env"}, f"unknown {name} key")
    check(set(spec.get("args", {})) <= ROLE_ARGS, f"unsupported {name} serving argument")
    check(set(spec.get("env", {})) <= ROLE_ENV, f"unsupported {name} environment key")
    check(
        all(spec.get("env", {}).get(key) in (None, value) for key, value in ROLE_FLAGS.items()),
        f"{name} opt-in setting differs from its supported value",
    )
    template = spec["template"]
    base = resolve(ix, template, points[template], revision)
    check(base["physical_gpus"] == tp, f"{name} template {template} is not TP{tp}")
    role = copy.deepcopy(base["official"]["roles"]["agg"])
    for key in SGLANG_VARIABLES:
        role["env"].pop(key)
    role["args"] = overlay(role["args"], spec.get("args"))
    role["env"] = overlay(role["env"], spec.get("env"))
    role["args"].update(
        {
            "disaggregation-mode": name,
            "disaggregation-transfer-backend": "mooncake",
        }
    )
    if name == "prefill":
        role["args"]["disaggregation-bootstrap-port"] = BOOTSTRAP_PORT
    role["env"].update(MOONCAKE_ENV)
    check(all(isinstance(v, str) for v in role["env"].values()), "non-string role environment")
    check_precision(name, role)
    return role, base


def check_roles(roles: dict[str, dict[str, Any]], tps: dict[str, int]) -> None:
    prefill, decode = roles["prefill"], roles["decode"]
    blocks = {r["args"]["speculative-dspark-block-size"] for r in roles.values()}
    check(len(blocks) == 1, "prefill and decode must use the same DSpark block size")
    check(
        prefill["args"]["speculative-draft-model-path"]
        == decode["args"]["speculative-draft-model-path"],
        "prefill and decode must use the same draft model",
    )
    if decode["args"].get("disaggregation-decode-enable-radix-cache"):
        check(
            not decode["args"].get("enable-hierarchical-cache")
            and "SGLANG_HICACHE_SWA_HOST_RATIO" not in decode["env"],
            "decode radix cache with sliding-window KV excludes HiCache",
        )
    pack = prefill["env"].get("SGLANG_OPT_ERGO_PD_PACK", "off")
    if tps["prefill"] != tps["decode"]:
        check(
            tps["prefill"] == 4
            and pack in ("direct", "pack")
            and "SGLANG_DISAGG_STAGING_BUFFER" not in prefill["env"]
            and "SGLANG_DISAGG_STAGING_BUFFER" not in decode["env"],
            "mixed TP needs the TP4 Ergo direct sender without staging",
        )
    else:
        check(pack == "off", "the Ergo mixed-TP sender applies only to TP4 prefill")


def size_decode_gathers(decode: dict[str, Any]) -> None:
    """Grow the NVLink verify and draft gathers to the decode batch rows."""
    rows = int(decode["args"]["max-running-requests"])
    block = int(decode["args"]["speculative-dspark-block-size"])
    env = decode["env"]
    for key, need in (
        ("SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS", rows * (block + 1)),
        ("SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS", rows * block),
    ):
        if int(env.get(key, "0")) > 0:
            env[key] = str(max(int(env[key]), need))


def hicache_pool_gb(roles: dict[str, dict[str, Any]], layout: dict[str, dict[str, int]]) -> int:
    total = 0
    for name, role in roles.items():
        if role["args"].get("enable-hierarchical-cache"):
            ranks = layout[name]["tp"] * layout[name]["workers"]
            total += int(role["args"]["hicache-size"]) * ranks
    return total


def client_env(
    base: dict[str, str], layout: dict[str, dict[str, int]], conc: int, pool: int
) -> dict[str, str]:
    env = {k: v for k, v in base.items() if k != "RECIPE_FINGERPRINT"}
    for key in ("KV_OFFLOAD_BACKEND", "KV_OFFLOAD_BACKEND_METADATA", "KV_OFFLOAD_DRAM_SIZE"):
        env.pop(key, None)
    env.update(DISAGG="true", IS_MULTINODE="1", CONC=str(conc), CONC_LIST=str(conc))
    for name in ROLES:
        tp, workers = layout[name]["tp"], layout[name]["workers"]
        fields = dict(
            NUM_WORKERS=workers, GPUS_PER_WORKER=tp, TP=tp, EP=tp, PP_SIZE=1, DCP_SIZE=1, PCP_SIZE=1
        )
        env.update({f"{name.upper()}_{k}": str(fields[k]) for k in SHAPE_FIELDS})
        env[f"{name.upper()}_DP_ATTN"] = "false"
    if pool:
        env.update(
            KV_OFFLOADING="dram",
            KV_OFFLOAD_BACKEND="hicache",
            KV_OFFLOAD_BACKEND_METADATA=json.dumps({"name": "hicache"}),
            KV_OFFLOAD_DRAM_SIZE=f"{pool}GB",
        )
    else:
        env["KV_OFFLOADING"] = "none"
    return env


def apply_acceptance(recipe: dict[str, Any], env: dict[str, str]) -> None:
    """Pin the golden acceptance of the DSpark block in every role, as the recipe builder does."""
    roles = recipe["roles"]
    overrides = build_overrides(recipe, "sglang", env)
    check(
        overrides[::2] == ["--set"] * len(roles) * len(SGLANG_VARIABLES),
        "golden AL override missing",
    )
    for pair in overrides[1::2]:
        name, value = pair.split("=", 1)
        role, key = re.fullmatch(r"roles\.(prefill|decode|agg)\.env\.(\w+)", name).groups()
        check(key in SGLANG_VARIABLES and key not in roles[role]["env"], "unexpected acceptance")
        roles[role]["env"][key] = json.loads(value)


def resolve_pd(
    ix: Path, point: str, spec: dict[str, Any], points: dict[str, Any], revision: str
) -> dict[str, Any]:
    match = POINT.fullmatch(point)
    if match is None:
        raise ValueError(point)
    ptp, pworkers, dtp, dworkers, conc = map(int, match.groups())
    check(pworkers == dworkers == 1, "routing policy is defined for one worker per role")
    check(set(spec) <= {"prefill", "decode", "client"}, "unknown point key")
    check(set(spec.get("client", {})) <= {"dedicated"}, "unknown client key")
    layout = {
        "prefill": dict(tp=ptp, workers=pworkers, nodes=ptp // 4),
        "decode": dict(tp=dtp, workers=dworkers, nodes=dtp // 4),
    }
    roles, bases = {}, {}
    for name in ROLES:
        roles[name], bases[name] = role_config(
            ix, name, layout[name]["tp"], spec[name], points, revision
        )
        check(roles[name]["nodes"] == layout[name]["nodes"], f"{name} topology")
    check_roles(roles, {name: layout[name]["tp"] for name in ROLES})
    recipe = copy.deepcopy(bases["decode"]["official"])
    recipe["roles"] = roles
    # The PD layout places the client, so the template's client host does not carry over.
    recipe["benchmark"].pop("placement", None)
    pool = hicache_pool_gb(roles, layout)
    bench = recipe["benchmark"]["env"]
    bench.pop("KV_OFFLOAD_DRAM_SIZE", None)
    if pool:
        bench["KV_OFFLOAD_DRAM_SIZE"] = f"{pool}GB"
    env = client_env(bases["decode"]["client_env"], layout, conc, pool)
    gpus = sum(layout[name]["tp"] * layout[name]["workers"] for name in ROLES)
    check(_gpu_shape(env)[1] == gpus, "physical GPU count")
    apply_acceptance(recipe, env)
    size_decode_gathers(roles["decode"])
    dedicated = spec.get("client", {}).get("dedicated", False)
    check(type(dedicated) is bool, "client.dedicated must be true or false")
    if dedicated:
        recipe["benchmark"]["placement"] = {"node": "dedicated"}
    cli_env = dict(
        env,
        TOKENIZER="/path/to/Ergo",
        SRT_FRONTEND_HOST="ROUTER",
        SRT_FRONTEND_PORT=str(ROUTER_PORT),
        SRT_PREFILL_ENDPOINTS=",".join(f"PREFILL{i}:{WORKER_PORT}" for i in range(pworkers)),
        SRT_DECODE_ENDPOINTS=",".join(f"DECODE{i}:{WORKER_PORT}" for i in range(dworkers)),
    )
    cli = replay_argv(ReplayConfig.from_env(cli_env, Path("/output")), "agentx")
    env["RECIPE_FINGERPRINT"] = fingerprint(recipe, env)
    nodes = sum(layout[name]["nodes"] * layout[name]["workers"] for name in ROLES)
    return dict(
        key=point,
        ergo_mode="agentx",
        ergo_build=1,
        golden_acceptance_length=roles["decode"]["env"]["SGLANG_SIMULATE_ACC_LEN"],
        point=spec,
        templates={name: bases[name]["key"] for name in ROLES},
        layout=layout,
        official=recipe,
        client_env=env,
        example_argv=cli,
        physical_gpus=gpus,
        nodes=nodes + int(dedicated),
        dedicated_client=dedicated,
        router_argv=ROUTER_ARGV,
        router_port=ROUTER_PORT,
        worker_port=WORKER_PORT,
        bootstrap_port=BOOTSTRAP_PORT,
        source_sha256={name: bases[name]["source_sha256"] for name in ROLES},
        infx_revision=revision,
    )


def pool_role(
    ix: Path, spec: dict[str, Any], points: dict[str, Any], revision: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    check(set(spec) <= {"template", "args"}, "unknown agg key")
    check(set(spec.get("args", {})) <= POOL_ARGS, "unsupported agg serving argument")
    template = spec["template"]
    base = resolve(ix, template, points[template], revision)
    check(base["physical_gpus"] == 8, f"agg template {template} is not TP8")
    role = copy.deepcopy(base["official"]["roles"]["agg"])
    for key in SGLANG_VARIABLES:
        role["env"].pop(key)
    role["args"] = overlay(role["args"], spec.get("args"))
    args = role["args"]
    rows, graphs = args["max-running-requests"], args.get("cuda-graph-max-bs-decode")
    check(
        type(rows) is int
        and rows > 0
        and (graphs is None or (type(graphs) is int and graphs >= rows))
        and args.get("cuda-graph-bs-decode", [graphs])[-1] == graphs,
        "decode graphs must end at their limit and cover the running-request cap",
    )
    for key in ("prefill-decode-interval", "prefill-decode-interval-min-bs"):
        check(type(args.get(key, 0)) is int and args.get(key, 0) >= 0, f"invalid {key}")
    check_precision("agg", role)
    return role, base


def pool_router_argv(router: dict[str, Any]) -> list[str]:
    check(router == POOL_ROUTER, "the pool router must use stock conversation affinity")
    return [
        *ROUTER_ARGV,
        "--policy",
        router["policy"],
        "--session-id-header",
        router["session-id-header"],
        "--session-idle-secs",
        str(router["session-idle-secs"]),
    ]


def pool_client_env(
    base: dict[str, str], layout: dict[str, dict[str, int]], conc: int, pool: int
) -> dict[str, str]:
    """The template's client environment counting every pool worker. The official shape lists
    two-host aggregate workers in the PREFILL_* fields with no decode workers."""
    env = {k: v for k, v in base.items() if k not in ("RECIPE_FINGERPRINT", "KV_OFFLOAD_DRAM_SIZE")}
    check(
        (env["IS_MULTINODE"], env["DISAGG"], env["PREFILL_NUM_WORKERS"], env["DECODE_NUM_WORKERS"])
        == ("1", "false", "1", "0")
        and env["PREFILL_TP"] == env["PREFILL_EP"] == env["PREFILL_GPUS_PER_WORKER"] == "8",
        "aggregate template shape",
    )
    check((env["KV_OFFLOADING"] == "dram") == bool(pool), "DRAM offload declaration")
    env.update(
        CONC=str(conc), CONC_LIST=str(conc), PREFILL_NUM_WORKERS=str(layout["agg"]["workers"])
    )
    if pool:
        env["KV_OFFLOAD_DRAM_SIZE"] = f"{pool}GB"
    return env


def resolve_pool(
    ix: Path, point: str, spec: dict[str, Any], points: dict[str, Any], revision: str
) -> dict[str, Any]:
    match = POOL.fullmatch(point)
    if match is None:
        raise ValueError(point)
    workers, conc = map(int, match.groups())
    check(set(spec) == {"agg", "router"}, "a pool point needs agg and router keys only")
    layout = {"agg": dict(tp=8, workers=workers, nodes=2)}
    role, base = pool_role(ix, spec["agg"], points, revision)
    router_argv = pool_router_argv(spec["router"])
    recipe = copy.deepcopy(base["official"])
    recipe["roles"] = {"agg": role}
    # The pool layout places the client on a serving host.
    recipe["benchmark"].pop("placement", None)
    pool = hicache_pool_gb(recipe["roles"], layout)
    bench = recipe["benchmark"]["env"]
    bench.pop("KV_OFFLOAD_DRAM_SIZE", None)
    if pool:
        bench["KV_OFFLOAD_DRAM_SIZE"] = f"{pool}GB"
    env = pool_client_env(base["client_env"], layout, conc, pool)
    gpus = 8 * workers
    check(_gpu_shape(env)[1] == gpus, "physical GPU count")
    apply_acceptance(recipe, env)
    size_decode_gathers(role)
    cli_env = dict(
        env,
        TOKENIZER="/path/to/Ergo",
        SRT_FRONTEND_HOST="ROUTER",
        SRT_FRONTEND_PORT=str(ROUTER_PORT),
        SRT_AGG_ENDPOINTS=",".join(f"AGG{i}:{WORKER_PORT}" for i in range(workers)),
    )
    cli = replay_argv(ReplayConfig.from_env(cli_env, Path("/output")), "agentx")
    env["RECIPE_FINGERPRINT"] = fingerprint(recipe, env)
    return dict(
        key=point,
        ergo_mode="agentx",
        ergo_build=1,
        golden_acceptance_length=role["env"]["SGLANG_SIMULATE_ACC_LEN"],
        point=spec,
        templates={"agg": base["key"]},
        layout=layout,
        official=recipe,
        client_env=env,
        example_argv=cli,
        physical_gpus=gpus,
        nodes=2 * workers,
        dedicated_client=False,
        router_argv=router_argv,
        router_port=ROUTER_PORT,
        worker_port=WORKER_PORT,
        source_sha256={"agg": base["source_sha256"]},
        infx_revision=revision,
    )


def resolve_point(
    ix: Path, point: str, spec: dict[str, Any], points: dict[str, Any], revision: str
) -> dict[str, Any]:
    """Render a prefill/decode point or an aggregate pool point of pd/points.yaml."""
    if POOL.fullmatch(point):
        return resolve_pool(ix, point, spec, points, revision)
    return resolve_pd(ix, point, spec, points, revision)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="InferenceX checkout")
    parser.add_argument("point")
    parser.add_argument("output", type=Path)
    ns = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(ns.root), "rev-parse", "HEAD"], text=True
    ).strip()
    here = Path(__file__).resolve().parent
    points = yaml.safe_load((here.parent / "points.yaml").read_text())
    specs = yaml.safe_load((here / "points.yaml").read_text())
    cfg = resolve_point(ns.root / "inferencex-e2e", ns.point, specs[ns.point], points, revision)
    ns.output.write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
