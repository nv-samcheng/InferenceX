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
POINT = re.compile(r"tp(4|8)c([1-9][0-9]*)[a-z]*")
ARGS = {
    "chunked-prefill-size",
    "cuda-graph-backend-prefill",
    "cuda-graph-bs-decode",
    "cuda-graph-bs-prefill",
    "cuda-graph-max-bs-decode",
    "cuda-graph-max-bs-prefill",
    "disable-attn-tp-gather",
    "disable-prefill-cuda-graph",
    "max-running-requests",
    "mem-fraction-static",
    "prefill-decode-interval",
    "prefill-decode-interval-min-bs",
    "schedule-policy",
    "shortest-prefill-aging-factor",
    "speculative-dspark-block-size",
}
PE8 = {
    "SGLANG_OPT_ERGO_PE8_MEGA": "1",
    "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS": "1",
    "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS": "2",
    "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST": "1",
    "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP": "2",
    "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD": "2",
    "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL": "1",
    "SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY": "1",
    "SGLANG_OPT_ERGO_PE_RAW_TAIL": "1",
    "SGLANG_OPT_ERGO_PE_PRUNE_FC2": "1",
    "SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM": "1",
}
VERIFY_SP = {
    "SGLANG_OPT_ERGO_VERIFY_SEQ_PARALLEL_MIN_ROWS": "136",
    "SGLANG_OPT_ERGO_VERIFY_RS_NORM": "1",
    "SGLANG_OPT_ERGO_VERIFY_MOE_RS_NORM": "1",
    "SGLANG_OPT_ERGO_VERIFY_RS_GATHER": "1",
}
FEATURES = {
    **VERIFY_SP,
    "ERGO_DG_GRID_COMBINE": "1",
    "SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M_MAX_ROWS": "64",
    "SGLANG_ERGO_LONG_TEXT_THREADS": "4",
    "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS": "4096",
    "SGLANG_ERGO_TOKEN_CACHE_MIN_CHARS": "64",
    "SGLANG_LOG_ERGO_NATIVE_LIMITS": "1",
    "SGLANG_OPT_DSPARK_PACKED_Q_MIN_BATCH": "8",
    "SGLANG_OPT_BQV_SCHEDULE_V2": "3",
    "SGLANG_OPT_ERGO_DRAFT_OWNER_ROWS": "1",
    "SGLANG_OPT_DSPARK_TP_TOP_P": "1",
    "SGLANG_OPT_ERGO_CTX_FA4": "8",
    "SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL": "1",
    "SGLANG_OPT_ERGO_MATCHED_COMMIT_COLUMNS": "1",
    "SGLANG_OPT_ERGO_SPARSE_VERIFY_MASK": "1",
    "SGLANG_OPT_ERGO_UP_RELU2_TP8_MID": "1",
    "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT": "0",
    "SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS": "1",
    "SGLANG_OPT_ERGO_PE8_COALESCED": "1",
    "SGLANG_OPT_ERGO_PE_T16": "1",
    "SGLANG_OPT_ERGO_PREBUILD_AIR_TOP_P_SPLIT": "1",
    "SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER": "1",
    "SGLANG_OPT_ERGO_SP_FP32_MOE_BLEND": "1",
    "SGLANG_OPT_ERGO_SP_PREFILL_GRAPH": "1",
    "SGLANG_OPT_ERGO_UP_RELU2_TP8_M16": "1",
}
# Bits 1-8 schedule Q8 (DS7) verification and bit 16 Q7 (DS6) B1-4, so each value serves one block size.
BQV_SCHEDULES = {"3": 7, "9": 7, "16": 6}
EP8_XOR = {
    "SGLANG_OPT_ERGO_EP8_REPLICAS": "8",
    "SGLANG_OPT_ERGO_EP_REPLICAS_MIN_ROWS": "1",
    "SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS": "8",
    "SGLANG_OPT_ERGO_EP8_REPLICAS_XOR": "1",
    "SGLANG_OPT_ERGO_EP8_REPLICAS_STEP_VOTES": "2",
}
ENV = {
    *EP8_XOR,
    "ERGO_DG_SPLIT_HINTS",
    "SGLANG_OPT_ERGO_PE8_STABLE",
    *PE8,
    *FEATURES,
    "SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS",
    "SGLANG_ERGO_SP_REPLICATED_SHARED",
    "SGLANG_HICACHE_SWA_HOST_RATIO",
    "SGLANG_OPT_BQV_SEGMENT",
    "SGLANG_OPT_BQV_VERIFY",
    "SGLANG_OPT_DSPARK_COMMIT_PROJ_TP_COLUMNS",
    "SGLANG_OPT_ERGO_BCG_QK_MIN_TOKENS",
    "SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS",
    "SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE",
    "SGLANG_OPT_ERGO_PE_T32_DEPTH",
    "SGLANG_OPT_ERGO_PE_WIDE_ALL",
    "SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV",
    "SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR",
    "SGLANG_OPT_ERGO_SP_PREFILL_BM128_ROWS",
    "SGLANG_OPT_ERGO_TOP_P_SM103_PLAN",
    "SGLANG_OPT_ERGO_TOP_P_SM103_RADIX",
    "SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS",
}


def check(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


def check_extensions(tp: int, role: dict[str, Any], patch: dict[str, str]) -> None:
    """Check the combinations used by the opt-in two-host recipes."""
    args, env = role["args"], role["env"]
    aging = args.get("shortest-prefill-aging-factor")
    if aging is not None:
        # Stock SGLang SPF aging: bounded positive factor, only with shortest-prefill-first.
        check(
            args.get("schedule-policy") == "shortest-prefill-first"
            and type(aging) in (int, float)
            and 0 < aging <= 1,
            "shortest-prefill-aging-factor needs shortest-prefill-first and 0 < factor <= 1",
        )
    buckets = args.get("cuda-graph-bs-prefill")
    sp_min = env.get("SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS", "2048")
    if "SGLANG_OPT_ERGO_SP_PREFILL_GRAPH" in patch:
        check(
            tp == 8
            and args["moe-a2a-backend"] == "megamoe"
            and args.get("disable-attn-tp-gather") is True
            and args.get("disable-prefill-cuda-graph") is False
            and args.get("cuda-graph-backend-prefill") == "breakable"
            and env.get("SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL") == "1"
            and sp_min in ("513", "1025", "2048")
            and "SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS" not in env,
            "SP graph requires the TP8 sequence-parallel prefill recipe",
        )
        check(
            isinstance(buckets, list)
            and all(type(b) is int and b > 0 for b in buckets)
            and buckets == sorted(set(buckets))
            # Keep all live counts below the threshold in replicated buckets.
            and int(sp_min) - 1 in buckets
            and 2047 in buckets
            and 2048 in buckets
            and buckets[-1] == args.get("cuda-graph-max-bs-prefill") == 6144,
            "SP graph needs ordered buckets at the SP threshold and through 6144",
        )
        # deep_merge deletes nulls. Validate explicitly supplied settings too.
        key = "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS"
        if key in env or key in patch:
            peer = env.get(key)
            check(
                peer in ("2048", "4096") and int(peer) >= int(sp_min) and int(peer) - 1 in buckets,
                "SP graph needs a supported peer exchange threshold and the bucket just below it",
            )
    else:
        check("cuda-graph-bs-prefill" not in args, "explicit buckets require SP graph")
        check(
            "SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS" not in patch,
            "custom SP threshold requires an SP graph",
        )
    tile_key = "SGLANG_OPT_ERGO_SP_PREFILL_BM128_ROWS"
    if tile_key in patch:
        check(
            patch.get("SGLANG_OPT_ERGO_SP_PREFILL_GRAPH") == "1"
            and args.get("expert-parallel-size") == 8
            and args.get("speculative-dspark-block-size") == 7
            and args["dtype"] == "bfloat16"
            and env.get("SGLANG_ERGO_PREFILL_SEQ_PARALLEL") == "1"
            and env.get("SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK") == "3840"
            and "DG_MEGA_MOE_TILES" not in env,
            "SP BM128 requires the TP8 EP8 DS7 SP graph recipe with automatic tiles",
        )
        # The selector uses physical rows per rank. The full measured allowlist
        # also works on sparse grids, which may omit intermediate widths.
        measured = [str(m) for m in range(112, 225, 16)]
        available = {str((n + 7) // 8) for n in buckets if n >= int(sp_min)}
        value = env.get(tile_key)
        requested = value.split(",") if isinstance(value, str) else []
        check(
            requested == [m for m in measured if m in requested]
            and bool(available.intersection(requested))
            and (requested == measured or set(requested) <= available),
            "SP BM128 rows must select measured widths active on the SP prefill grid",
        )
    decode = args.get("cuda-graph-bs-decode")
    if decode is not None:
        check(
            isinstance(decode, list)
            and all(type(b) is int and b > 0 for b in decode)
            and bool(decode)
            and decode == sorted(set(decode))
            and decode[-1] == args.get("cuda-graph-max-bs-decode"),
            "decode graph sizes must be ordered and end at the decode graph limit",
        )
    extra = patch.keys() & FEATURES.keys()
    original = {"SGLANG_OPT_ERGO_PE_PRUNE_FC2", "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP"}
    pe = bool(patch.keys() & (PE8.keys() - original))
    if "SGLANG_OPT_ERGO_PE8_STABLE" in patch:
        check(
            pe and patch["SGLANG_OPT_ERGO_PE8_STABLE"] == "1"
            and patch.get("SGLANG_OPT_ERGO_PE8_COALESCED") == "1",
            "stable PE8 requires coalesced producers",
        )
    depth = patch.get("SGLANG_OPT_ERGO_PE_T32_DEPTH")
    if depth is not None:
        check(
            pe and patch.get("SGLANG_OPT_ERGO_PE_T16") == "1"
            and depth in ("6", "7")
            and int(depth) == args.get("speculative-dspark-block-size"),
            "PE T32 needs PE8 with T16 and a DS6 or DS7 depth equal to the block size",
        )
    if "SGLANG_OPT_ERGO_PE_WIDE_ALL" in patch:
        check(
            patch["SGLANG_OPT_ERGO_PE_WIDE_ALL"] == "1" and depth is not None,
            "PE wide-all needs PE T32",
        )
    if "SGLANG_OPT_ERGO_TOP_P_SM103_RADIX" in patch:
        # SGLang ignores radix under local TP top-p; the measured radix rows kept the stock plan.
        check(
            patch["SGLANG_OPT_ERGO_TOP_P_SM103_RADIX"] == "1"
            and "SGLANG_OPT_ERGO_TOP_P_SM103_PLAN" not in env
            and env.get("SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL") != "1",
            "SM103 radix top-p needs the stock launch plan and global TP top-p",
        )
    if "SGLANG_OPT_BQV_SEGMENT" in patch:
        check(patch["SGLANG_OPT_BQV_SEGMENT"] == "0", "BQV segment must keep the stock B65-128 schedule")
    if "ERGO_DG_SPLIT_HINTS" in patch:
        check(
            patch["ERGO_DG_SPLIT_HINTS"] == "1"
            and "ERGO_DG_GRID_COMBINE" not in patch
            and patch.get("SGLANG_OPT_ERGO_EP8_REPLICAS") == "8"
            and env.get("SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M") == "19"
            and env.get("SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK") == "3840",
            "split hints require the EP8 replicated MegaMoE recipe",
        )
    if EP8_XOR.keys() & patch.keys():
        check(all(patch.get(k) == v for k, v in EP8_XOR.items()), "incomplete EP8 settings")
        check(
            tp == 8 and role["nodes"] == 2
            and args["moe-a2a-backend"] == "megamoe"
            and env.get("SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR") == "1"
            and env.get("SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE") == "1",
            "EP8 needs TP8 MegaMoE with the token-major fused gate",
        )
        # The SP verify side route accepts local shards. Its composition
        # with replicated XOR dispatch has no GPU parity evidence yet.
        check(
            env.get("SGLANG_OPT_ERGO_VERIFY_SEQ_PARALLEL_MIN_ROWS", "0") == "0",
            "EP8 does not support sequence-parallel verify",
        )
        # The inner graph cannot contribute histogram votes to the eager refresh.
        check(
            args.get("disable-prefill-cuda-graph")
            or 0 < args.get("cuda-graph-max-bs-prefill", 0) < 4096,
            "EP8 voting requires graph buckets below 4096",
        )
    if not (pe or extra):
        return
    check(tp == 8 and role["nodes"] == 2, "extensions require TP8")
    # The standard peer threshold also works for eager prefill. Only
    # permit a lower threshold on a validated SP graph with its boundary.
    fixed = extra.copy()
    if patch.get("SGLANG_OPT_ERGO_SP_PREFILL_GRAPH") == "1":
        fixed.discard("SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS")
    fixed.discard("SGLANG_OPT_BQV_SCHEDULE_V2")
    check(all(patch[k] == FEATURES[k] for k in fixed), "unexpected feature setting")
    check(
        ("ERGO_DG_GRID_COMBINE" in extra) == ("SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M_MAX_ROWS" in extra),
        "incomplete grid combine options",
    )
    if "ERGO_DG_GRID_COMBINE" in extra:
        check(
            not pe and "SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER" in extra
            and 64 <= args["max-running-requests"] <= 80
            and args["speculative-dspark-block-size"] == 7
            and args["moe-a2a-backend"] == "megamoe"
            and env.get("SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M") == "19"
            and env.get("SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK") == "3840",
            "grid combine requires the TP8 C64-C80 recipe",
        )
    if "SGLANG_OPT_BQV_SCHEDULE_V2" in extra:
        block = BQV_SCHEDULES.get(patch["SGLANG_OPT_BQV_SCHEDULE_V2"])
        check(
            env.get("SGLANG_OPT_BQV_VERIFY") == "1" and block == args["speculative-dspark-block-size"],
            "BQV schedule needs BQV verification and its block size",
        )
    if "SGLANG_OPT_ERGO_DRAFT_OWNER_ROWS" in extra:
        check(
            env.get("SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT") == "1"
            and env.get("SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL") == "1"
            and args["speculative-dspark-block-size"] == 7,
            "draft owner rows require vocabulary-parallel DS7 with local TP top-p",
        )
    if extra & {"SGLANG_OPT_ERGO_PE8_COALESCED", "SGLANG_OPT_ERGO_PE_T16"}:
        check(
            env.get("SGLANG_OPT_ERGO_PERSISTENT_EXPERTS") == "1",
            "persistent expert options require persistent experts",
        )
    if "SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL" in extra:
        check("SGLANG_OPT_DSPARK_TP_TOP_P" in extra, "local top-p requires TP top-p")
    if pe:
        check(all(patch.get(k) == v for k, v in PE8.items()), "incomplete PE8 settings")
        check(
            args["moe-a2a-backend"] == "megamoe"
            and env.get("SGLANG_OPT_ERGO_AR_NORM_FUSION") == "1"
            and env.get("SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS") != "1",
            "PE8 requires the mixed FP32 push boundary",
        )
    if extra & VERIFY_SP.keys():
        # F8 uses DS7, with eight target rows per active request. The
        # measured transition is B16 replicated to B17 sequence parallel.
        check(
            env.get("SGLANG_OPT_ERGO_VERIFY_SEQ_PARALLEL_MIN_ROWS") == "136"
            and env.get("SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM") == "1"
            and env.get("SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL") == "1"
            and args.get("moe-a2a-backend") == "megamoe"
            and args.get("dtype") == "bfloat16"
            and args.get("speculative-algorithm") == "DSPARK"
            and args.get("speculative-dspark-block-size") == 7
            and not args.get("enable-dp-attention", False)
            and type(args.get("max-running-requests")) is int
            and args["max-running-requests"] >= 17
            and decode is not None and 16 in decode and decode[-1] >= 17,
            "SP verify requires TP8 DS7 MegaMoE, multimem and a B16 graph boundary",
        )
        # Either reduce-scatter consumer can publish to the gather plane.
        attn = "SGLANG_OPT_ERGO_VERIFY_RS_NORM" in extra
        moe = "SGLANG_OPT_ERGO_VERIFY_MOE_RS_NORM" in extra
        if moe:
            check(
                args.get("enable-shared-experts-attn-tp") is True
                and env.get("SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS") == "1",
                "SP verify MoE needs the TP-sharded shared expert and fused FFN output",
            )
        if "SGLANG_OPT_ERGO_VERIFY_RS_GATHER" in extra:
            check(attn or moe, "SP verify gather requires a reduce-scatter producer")
    if "SGLANG_OPT_ERGO_SP_FP32_MOE_BLEND" in extra:
        check(
            args["dtype"] == "bfloat16"
            and args["moe-a2a-backend"] == "megamoe"
            and env.get("SGLANG_ERGO_PREFILL_SEQ_PARALLEL") == "1"
            and env.get("SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL") == "1"
            and env.get("SGLANG_ERGO_SP_REPLICATED_SHARED") == "1"
            and "SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS" not in env,
            "SP FP32 blend requires BF16 sequence-parallel MegaMoE with a replicated shared expert",
        )
    if "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS" in extra:
        check(
            args["disable-attn-tp-gather"]
            and env.get("SGLANG_ERGO_SP_REPLICATED_SHARED") == "1"
            and env.get("SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV") == "5",
            "peer attention requires the TP8 sequence-parallel recipe",
        )
    if "SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS" in extra:
        check(
            args["moe-a2a-backend"] == "megamoe"
            and env.get("SGLANG_OPT_ERGO_AR_NORM_FUSION") == "1",
            "wide rows require fused MegaMoE",
        )
    if "SGLANG_OPT_DSPARK_PACKED_Q_MIN_BATCH" in extra:
        check(args["speculative-dspark-block-size"] == 7, "packed Q requires DS7")
        check(env.get("SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT") == "1", "packed Q requires draft Prims-TS")
    if "SGLANG_OPT_ERGO_UP_RELU2_TP8_M16" in extra:
        check(
            env.get("SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE") == "1"
            and env.get("SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER") == "1",
            "M16 uses the early-trigger shared expert",
        )
    if "SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER" in extra:
        check(env.get("SGLANG_OPT_SPEC_VERIFY_FAST_PROBS") == "1", "prebuild needs fast verify")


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
    check(set(patch) <= {"template", "env", "args", "client"}, "unknown patch key")
    check(set(patch.get("args", {})) <= ARGS, "unsupported serving argument")
    check(set(patch.get("env", {})) <= ENV, "unsupported environment key")
    if "client" in patch:
        # A colocated CPU client runs on the head serving host instead of reserving a GB300 host.
        check(patch["client"] == "colocated", "client placement must be colocated")
        cfg["benchmark"].pop("placement", None)
    role = deep_merge(cfg["roles"]["agg"], {k: v for k, v in patch.items() if k in ("env", "args")})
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
    check_extensions(tp, role, patch.get("env", {}))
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
