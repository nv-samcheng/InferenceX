from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from infx.bench.agentic.replay import ReplayConfig, replay_argv
from infx.results.agentic import _gpu_shape
from infx.srt_slurm.synthetic_acceptance import SGLANG_VARIABLES, build_overrides
from infx.srt_slurm.variants import deep_merge

MASTER_KEY = "ergo-fp4-gb300-sglang-agentic-dspark"
POINT = re.compile(r"tp(4|8)c(1|4|8|16|32|64)[a-z]*")
ARGS = {
    "chunked-prefill-size",
    "cuda-graph-backend-prefill",
    "cuda-graph-max-bs-decode",
    "cuda-graph-max-bs-prefill",
    "disable-attn-tp-gather",
    "disable-prefill-cuda-graph",
    "max-running-requests",
    "mem-fraction-static",
    "prefill-decode-interval",
    "prefill-decode-interval-min-bs",
    "schedule-policy",
    "speculative-dspark-block-size",
}
ENV = {
    "SGLANG_ERGO_SP_REPLICATED_SHARED",
    "SGLANG_HICACHE_SWA_HOST_RATIO",
    "SGLANG_OPT_BQV_VERIFY",
    "SGLANG_OPT_DSPARK_COMMIT_PROJ_TP_COLUMNS",
    "SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS",
    "SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE",
    "SGLANG_OPT_ERGO_PE_PRUNE_FC2",
    "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP",
    "SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV",
    "SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR",
    "SGLANG_OPT_ERGO_TOP_P_SM103_PLAN",
    "SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS",
}


def check(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


def resolve(ix: Path, point: str, patch: dict[str, Any], revision: str) -> dict[str, Any]:
    match = POINT.fullmatch(point)
    if match is None:
        raise ValueError(point)
    tp, conc = map(int, match.groups())
    master = yaml.safe_load((ix / "configs/nvidia-master.yaml").read_text())[MASTER_KEY]
    rows = {
        f"tp{row['worker']['tp']}c{row['conc-list'][0]}": row
        for group in master["scenarios"]["agentic-coding"]
        for row in group["search-space"]
    }
    row = rows[patch["template"]]
    filename, selector = row["srt-recipe"].split(":")
    source = ix / "benchmarks/multi_node/srt-slurm-recipes" / master["srt-recipe-dir"] / filename
    data = yaml.safe_load(source.read_text())
    cfg = deep_merge(data["base"], data[selector])
    check(set(patch) <= {"template", "env", "args"}, "unknown patch key")
    check(set(patch.get("args", {})) <= ARGS, "unsupported serving argument")
    check(set(patch.get("env", {})) <= ENV, "unsupported environment key")
    role = deep_merge(cfg["roles"]["agg"], {k: v for k, v in patch.items() if k != "template"})
    cfg["roles"]["agg"] = role
    args = role["args"]
    if not args.get("enable-hierarchical-cache") and row["kv-offloading"] == "dram":
        check(not any(a.startswith("hicache-") for a in args), "unused HiCache configuration")
        row["kv-offloading"] = "none"
        row.pop("kv-offload-backend")
        cfg["benchmark"]["env"].pop("KV_OFFLOAD_DRAM_SIZE")
    check(
        row["worker"]["ep"]
        == row["worker"]["tp"]
        == tp
        == args["tensor-parallel-size"]
        == args["expert-parallel-size"]
        == 4 * role["nodes"],
        "topology",
    )
    check(all(isinstance(v, str) for v in role["env"].values()), "non-string role environment")
    env = dict(
        MODEL=master["model"],
        MODEL_PREFIX=master["model-prefix"],
        FRAMEWORK=master["framework"],
        PRECISION=master["precision"],
        IS_MULTINODE="1",
        EVAL_ONLY="false",
        IS_AGENTIC="1",
        SCENARIO_TYPE="agentic-coding",
        DISAGG="false",
        RUNNER_TYPE="gb300",
        IMAGE=master["image"],
        THINKING_MODE="thinking_on",
        SPEC_DECODING=row["spec-decoding"],
        SPEC_ALGORITHM="dspark",
        SPEC_DRAFT_MODEL=args["speculative-draft-model-path"],
        DURATION="3600",
        CONC=str(conc),
        CONC_LIST=str(conc),
        AIPERF_EXPERIMENTAL_FAST="0",
        AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS="3600",
        AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING="1",
        AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID="false",
        KV_OFFLOADING=row["kv-offloading"],
        **cfg["benchmark"]["env"],
    )
    if "kv-offload-backend" in row:
        env.update(
            KV_OFFLOAD_BACKEND=row["kv-offload-backend"]["name"],
            KV_OFFLOAD_BACKEND_METADATA=json.dumps(row["kv-offload-backend"]),
        )
    for name in ["PREFILL", "DECODE"]:
        fields = dict(
            NUM_WORKERS=int(name == "PREFILL"),
            GPUS_PER_WORKER=tp,
            TP=tp,
            EP=tp,
            PP_SIZE=1,
            DCP_SIZE=1,
            PCP_SIZE=1,
            DP_ATTN="false",
        )
        env.update({f"{name}_{k}": str(v) for k, v in fields.items()})
    check(_gpu_shape(env)[1] == tp, "physical GPU count")
    vals = build_overrides(cfg, "sglang", env)
    check(vals[::2] == ["--set"] * len(SGLANG_VARIABLES), "golden AL override missing")
    for pair in vals[1::2]:
        name, value = pair.split("=", 1)
        name = name.removeprefix("roles.agg.env.")
        check(name in SGLANG_VARIABLES and name not in role["env"], "unexpected acceptance setting")
        role["env"][name] = json.loads(value)
    dedicated = cfg["benchmark"].get("placement", {}).get("node") == "dedicated"
    cli_env = dict(
        env,
        TOKENIZER="/path/to/Ergo",
        SRT_FRONTEND_HOST="HEAD",
        SRT_FRONTEND_PORT="30000",
        SRT_AGG_ENDPOINTS="HEAD:30000",
    )
    cli = replay_argv(ReplayConfig.from_env(cli_env, Path("/output")), "agentx")
    # Standalone experiments have no dashboard row. Hash the effective recipe and client settings.
    canonical = json.dumps([cfg, env], sort_keys=True, separators=(",", ":"))
    env["RECIPE_FINGERPRINT"] = hashlib.sha256(canonical.encode()).hexdigest()
    return dict(
        key=point,
        ergo_mode="agentx",
        ergo_build=1,
        golden_acceptance_length=role["env"]["SGLANG_SIMULATE_ACC_LEN"],
        selector=selector,
        patch=patch,
        official=cfg,
        client_env=env,
        example_argv=cli,
        physical_gpus=tp,
        nodes=role["nodes"] + int(dedicated),
        dedicated_client=dedicated,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        infx_revision=revision,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="InferenceX checkout")
    parser.add_argument("point")
    parser.add_argument("output", type=Path)
    ns = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(ns.root), "rev-parse", "HEAD"], text=True
    ).strip()
    patches = yaml.safe_load(Path(__file__).with_name("points.yaml").read_text())
    cfg = resolve(ns.root / "inferencex-e2e", ns.point, patches[ns.point], revision)
    ns.output.write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
