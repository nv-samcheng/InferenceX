from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from build_server import POLICIES
from infx.bench.agentic.replay import ReplayConfig, replay_argv
from infx.results.agentic import _gpu_shape
from infx.srt_slurm.synthetic_acceptance import SGLANG_VARIABLES, build_overrides
from infx.srt_slurm.variants import deep_merge

MASTER_KEY = "ergo-fp4-gb300-sglang-agentic-dspark"
# Any client concurrency may be compared with any MI355X target.
POINT = re.compile(r"tp(4|8)c([1-9][0-9]{0,3})[a-z]*")
GRID = {1, 4, 8, 16, 32, 64}
HERE = Path(__file__).resolve().parent
# Precision, model identity, topology and acceptance controls that no review file can admit.
LOCKED_ARGS = {
    "context-length",
    "data-parallel-size",
    "disaggregation-mode",
    "dp-size",
    "enable-dp-attention",
    "enable-eplb",
    "enable-fp32-lm-head",
    "enable-mixed-chunk",
    "ep",
    "ep-size",
    "expert-parallel-size",
    "init-expert-location",
    "json-model-override-args",
    "load-format",
    "model-path",
    "pipeline-parallel-size",
    "pp-size",
    "random-seed",
    "served-model-name",
    "speculative-accept-threshold-acc",
    "speculative-accept-threshold-single",
    "speculative-adaptive",
    "speculative-algorithm",
    "speculative-draft-load-format",
    "speculative-draft-model-path",
    "speculative-draft-model-revision",
    "speculative-draft-window-size",
    "speculative-num-draft-tokens",
    "speculative-num-steps",
    "speculative-use-block-verification",
    "tensor-parallel-size",
    "tp",
    "tp-size",
}
LOCKED_ARG_PATTERN = re.compile(r"dtype|quant|fp8|fp4|int8")
LOCKED_ENV = re.compile(
    r"SIMULATE|SIM_BONUS|DTYPE|ACCEPTANCE|PRECISION|REDUCTION_FP32|BF16Q_FP8KV|Q_BF16_STRICT|"
    r"MAX_NEW_TOKENS_LIMIT|QUANT|FP4_KV|NVFP4|BUILD_COMMIT|MEGA_COMMIT|ALLOW_OVERWRITE|"
    r"RAGGED_VERIFY|INT8|W4A4|XK_EXTEND|PREFILL_FUSE_FFN_OUT_NORMS|FP8_COMBINE|ADAPTIVE_SPEC|"
    r"SPEC_ADAPTIVE|DG_CACHE_DIR|ERGO_STRICT_RUNTIME|DSPARK_USE_GREEDY_DRAFT"
)
ARGS = {
    "chunked-prefill-size",
    "cuda-graph-backend-prefill",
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
EP8_REPLICAS = {
    "SGLANG_OPT_ERGO_EP8_REPLICAS": "8",
    "SGLANG_OPT_ERGO_EP_REPLICAS_MIN_ROWS": "1",
    "SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS": "16",
    "SGLANG_OPT_ERGO_EP8_REPLICAS_XOR": "1",
    "SGLANG_OPT_ERGO_EP8_REPLICAS_STEP_VOTES": "2",
}


def replicas_complete(env: dict[str, str]) -> bool:
    """Eight XOR replica slots with step voting, over the built-in or the exchange row range."""
    if env.get("SGLANG_OPT_ERGO_EP8_REPLICAS_EXCHANGE", "0") == "0":
        return all(env.get(k) == v for k, v in EP8_REPLICAS.items())
    low = env.get("SGLANG_OPT_ERGO_EP_REPLICAS_MIN_ROWS", "1")
    high = env.get("SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS", "8")
    return (
        env.get("SGLANG_OPT_ERGO_EP8_REPLICAS") == "8"
        and env.get("SGLANG_OPT_ERGO_EP8_REPLICAS_XOR") == "1"
        and env.get("SGLANG_OPT_ERGO_EP8_REPLICAS_STEP_VOTES") in ("1", "2")
        and low.isdigit()
        and high.isdigit()
        and 0 < int(low) <= int(high)
    )


FEATURES = {
    "SGLANG_ERGO_LONG_TEXT_THREADS": "4",
    "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS": "4096",
    "SGLANG_ERGO_TOKEN_CACHE_MIN_CHARS": "64",
    "SGLANG_LOG_ERGO_NATIVE_LIMITS": "1",
    "SGLANG_OPT_DSPARK_PACKED_Q_MIN_BATCH": "8",
    "SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS": "1",
    "SGLANG_OPT_ERGO_PE8_COALESCED": "1",
    "SGLANG_OPT_ERGO_PE_T16": "1",
    "SGLANG_OPT_ERGO_PREBUILD_AIR_TOP_P_SPLIT": "1",
    "SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER": "1",
    "SGLANG_OPT_ERGO_SP_PREFILL_GRAPH": "1",
    "SGLANG_OPT_ERGO_UP_RELU2_TP8_M16": "1",
}
ENV = {
    *PE8,
    *EP8_REPLICAS,
    *FEATURES,
    "SGLANG_ERGO_SP_REPLICATED_SHARED",
    "SGLANG_HICACHE_SWA_HOST_RATIO",
    "SGLANG_OPT_BQV_VERIFY",
    "SGLANG_OPT_DSPARK_COMMIT_PROJ_TP_COLUMNS",
    "SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS",
    "SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE",
    "SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV",
    "SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR",
    "SGLANG_OPT_ERGO_TOP_P_SM103_PLAN",
    "SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS",
}


def check(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


# Built-in combination rules that reviewed runtime code may supersede.
RULES = {"replicas", "persistent-experts", "features", "prefill-graphs"}


def reviewed() -> dict[str, dict[str, Any]]:
    table = yaml.safe_load((HERE / "reviewed.yaml").read_text()) or {}
    table = {k: table.get(k) or {} for k in ("args", "env", "superseded")}
    for rule, triggers in table["superseded"].items():
        check(rule in RULES, f"unknown rule {rule}")
        for key in triggers:
            check(key in table["env"] or key in table["args"], f"unreviewed trigger {key}")
    for key in table["args"]:
        check(
            key not in LOCKED_ARGS and not LOCKED_ARG_PATTERN.search(key), f"locked argument {key}"
        )
    for key in table["env"]:
        check(not LOCKED_ENV.search(key), f"locked environment key {key}")
    return table


def admit(overrides: dict[str, Any], builtin: set[str], extra: dict[str, Any], what: str) -> None:
    for key, value in overrides.items():
        if key in extra:
            allowed = extra[key]
            check(allowed == "any" or value in allowed, f"unreviewed {what} value for {key}")
        else:
            check(key in builtin, f"unsupported {what} {key}")


def superseded(role: dict[str, Any]) -> set[str]:
    """Rules lifted for a recipe that enables one of their reviewed triggers."""
    settings = {**role["args"], **role["env"]}
    return {
        rule
        for rule, triggers in reviewed()["superseded"].items()
        if any(k in settings and settings[k] in values for k, values in triggers.items())
    }


def deepgemm_policy(name: str, env: dict[str, str]) -> dict[str, str]:
    check(
        name == "wide-exact-v2"
        and env.get("SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M") == "19"
        and env.get("SGLANG_OPT_ERGO_MEGA_MOE_DP") == "broadcast"
        and env.get("SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE", "0") == "0",
        f"Unsupported DeepGEMM selection {name}",
    )
    return {"name": name, "sha256": POLICIES[name]}


def check_combinations(role: dict[str, Any], policy: str | None = None) -> None:
    """Refuse combinations of opt-in runtime features that were not reviewed together."""
    args, env = role["args"], role["env"]

    def on(key: str) -> bool:
        return env.get("SGLANG_OPT_" + key, "0") not in ("0", "")

    tp = args["tensor-parallel-size"]
    width = tp // args.get("attn-dp-size", 1)
    spv = int(env.get("SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS", "0"))
    for key, default in (("ERGO_TP_EXPERTS", 128), ("ERGO_WIDE_TP_EXPERTS", 0)):
        if on(key):
            check(
                width == 8 and args.get("disable-attn-tp-gather") is True,
                f"{key} needs attention TP8 without gather",
            )
            rows = int(env.get(f"SGLANG_OPT_{key}_MAX_ROWS", default))
            check(not spv or 0 < rows < spv, f"{key} and SP verify row ranges overlap")
    check(
        not (on("ERGO_OWNER_TAIL") and on("DSPARK_FUSED_MARKOV_STEP")),
        "the owner tail and the fused Markov step exclude each other",
    )
    check(
        not (on("ERGO_FUSED_VERIFY") and (on("ERGO_PD_OVERLAP") or on("ERGO_EP8_REPLICAS"))),
        "fused verify excludes overlapped passes and expert replicas",
    )
    check(
        not on("ERGO_EXPERT_BALANCE_PREFILL") or tp == width == args["expert-parallel-size"] == 8,
        "expert placement was reviewed for TP8 EP8 only",
    )
    check(
        not on("DSPARK_FUSED_MARKOV_STEP")
        or args.get("max-running-requests", 0) <= 8
        # The official FlashInfer template enables the fused step without a batch limit.
        or args.get("moe-a2a-backend") == "none",
        "the fused Markov step was reviewed for at most eight running requests",
    )
    check(
        not on("ERGO_SPARSE_W2")
        or (
            on("ERGO_TP_EXPERTS")
            and on("ERGO_TP_EXPERTS_SCHED")
            and not on("ERGO_PD_OVERLAP")
            and int(env.get("SGLANG_OPT_ERGO_TP_EXPERTS_MAX_ROWS", "128")) <= 128
        ),
        "sparse FC2 needs scheduled TP experts up to 128 rows on a full GPU",
    )
    check(
        not any(on(k) for k in ("ERGO_DECODE_PAUSE", "ERGO_DECODE_PAUSE_DP", "TAIL_BUDGET_GATE")),
        "decode pausing and tail-budget admission are not admitted",
    )
    check(
        not on("ERGO_WIDE_TP_EXPERTS") or args.get("speculative-dspark-block-size") == 7,
        "wide TP experts serve only multiples of eight rows and need DSpark depth 7",
    )
    if on("KV_RETAIN_KEEP_BACK") or on("KV_RETAIN_PROMPT_ONLY") or on("HICACHE_DRAFT_WINDOW_RATIO"):
        check(
            not args.get("enable-unified-cache-external-linker")
            and not args.get("hicache-storage-backend")
            and (
                args.get("disaggregation-mode") == "decode"
                or (
                    args.get("enable-hierarchical-cache")
                    and args.get("hicache-write-policy") == "write_back"
                )
            ),
            "KV retention needs write-back HiCache without an external store",
        )
    check(
        not on("ERGO_SPARSE_W2_REPLACE") or on("ERGO_SPARSE_W2"),
        "releasing dense FC2 weights needs sparse FC2",
    )
    check(
        not on("ERGO_DRAFT")
        or (
            width == 8
            and on("DFLASH_AR_NORM_FUSION")
            and not on("ERGO_PD_OVERLAP")
            and args.get("disaggregation-mode") != "prefill"
            and args.get("speculative-dspark-block-size") in (7, 8)
        ),
        "the draft stages need attention groups of eight at DSpark depth 7 or 8 on a full GPU",
    )
    check(
        not on("ERGO_SP_FUSED_MIN_TOKENS")
        or (
            tp == width == args["expert-parallel-size"] == 8
            and args.get("disaggregation-mode") != "decode"
            and args.get("moe-a2a-backend") == "megamoe"
            and args.get("disable-attn-tp-gather") is True
            and args.get("enable-shared-experts-attn-tp") is True
            and env.get("SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL") == "1"
            and env.get("SGLANG_ERGO_SP_REPLICATED_SHARED") == "1"
            and env.get("SGLANG_ERGO_FUSE_QK_NORM") == "1"
            and int(env.get("SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS", "0")) > 0
            and not on("ERGO_EP8_REPLICAS")
            and not on("ERGO_PERSISTENT_EXPERTS")
            and not on("ERGO_PD_OVERLAP")
        ),
        "fused prefill needs the TP8 sequence-parallel recipe with peer attention",
    )
    check(
        not on("ERGO_SPLIT_EXPERTS")
        or (
            tp == args["expert-parallel-size"] == 16
            and width == 8
            and on("ERGO_MEGA_MOE_DP")
            and 0 < spv <= 224
            and not on("ERGO_EXPERT_BALANCE_PREFILL")
            and not on("ERGO_EP8_REPLICAS")
        ),
        "split experts need row-sharded verify from at most 224 rows on two attention groups of eight",
    )
    if policy is not None:
        check(
            width == 8 and args["expert-parallel-size"] == tp and tp in (16, 32),
            "wide-exact-v2 needs 16 or 32 ranks in attention groups of eight",
        )


def check_extensions(tp: int, role: dict[str, Any], patch: dict[str, str]) -> None:
    """Check the combinations used by the opt-in two-host recipes."""
    args, env = role["args"], role["env"]
    buckets = args.get("cuda-graph-bs-prefill")
    lifted = superseded(role)
    # Thresholds other than the defaults must be admitted in reviewed.yaml.
    admitted = reviewed()["env"]
    sp_key = "SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS"
    peer_key = "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS"
    threshold = int(env.get(sp_key, "2048"))
    peer = int(env.get(peer_key, "4096"))
    if "prefill-graphs" in lifted:
        pass
    elif "SGLANG_OPT_ERGO_SP_PREFILL_GRAPH" in patch and args["moe-a2a-backend"] == "none":
        check(
            args.get("disable-prefill-cuda-graph") is False
            and args.get("cuda-graph-backend-prefill") == "breakable"
            and isinstance(buckets, list)
            and all(type(b) is int and b > 0 for b in buckets)
            and buckets == sorted(set(buckets))
            and threshold - 1 in buckets
            and buckets[-1] == args.get("cuda-graph-max-bs-prefill"),
            "SP graph needs ordered buckets below the SP threshold and up to the limit",
        )
    elif "SGLANG_OPT_ERGO_SP_PREFILL_GRAPH" in patch:
        check(
            tp == 8
            and args["moe-a2a-backend"] == "megamoe"
            and args.get("disable-attn-tp-gather") is True
            and args.get("disable-prefill-cuda-graph") is False
            and args.get("cuda-graph-backend-prefill") == "breakable"
            and env.get("SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL") == "1"
            and (threshold == 2048 or (sp_key in admitted and threshold > 1))
            and "SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS" not in env,
            "SP graph requires the TP8 sequence-parallel prefill recipe",
        )
        check(
            isinstance(buckets, list)
            and all(type(b) is int and b > 0 for b in buckets)
            and buckets == sorted(set(buckets))
            and threshold - 1 in buckets
            and (threshold != 2048 or 2048 in buckets)
            and buckets[-1] == args.get("cuda-graph-max-bs-prefill") == 6144,
            "SP graph needs ordered buckets at the SP threshold and through 6144",
        )
        if peer_key in env:
            check(peer - 1 in buckets, "SP graph needs a bucket just below peer exchange")
    elif "cuda-graph-bs-prefill" in args:
        check(
            isinstance(buckets, list)
            and buckets
            and all(type(b) is int and b > 0 for b in buckets)
            and buckets == sorted(set(buckets))
            and buckets[-1] == args.get("cuda-graph-max-bs-prefill")
            and buckets[-1] < min(threshold, 2048),
            "explicit buckets must be ordered, end at the limit and stay below 2048",
        )
    extra = patch.keys() & FEATURES.keys()
    original = {"SGLANG_OPT_ERGO_PE_PRUNE_FC2", "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP"}
    pe = bool(patch.keys() & (PE8.keys() - original))
    replicas = bool(patch.keys() & EP8_REPLICAS.keys())
    if "replicas" in lifted:
        replicas = False
    if "persistent-experts" in lifted:
        pe = False
        extra = extra - {"SGLANG_OPT_ERGO_PE_T16", "SGLANG_OPT_ERGO_PE8_COALESCED"}
    if "features" in lifted:
        extra = set()
    if not (pe or extra or replicas):
        return
    check(tp == 8 and role["nodes"] == 2, "extensions require TP8")
    check(
        all(patch[k] == FEATURES[k] or k in admitted for k in extra),
        "unexpected feature setting",
    )
    if "SGLANG_OPT_ERGO_PE_T16" in extra:
        check(pe, "T16 requires the persistent expert path")
    if "SGLANG_OPT_ERGO_PE8_COALESCED" in extra:
        check(pe, "coalescing requires the persistent expert path")
    if replicas:
        # Breakable prefill graphs capture only the inner model. During replay
        # the outer refresh counter advances without the per-layer route votes.
        # Keep the largest replay below the default EP8 voting threshold.
        limit = args.get("cuda-graph-max-bs-prefill")
        check(
            args.get("disable-prefill-cuda-graph") is True
            or (type(limit) is int and 0 < limit < 4096),
            "EP8 replica voting requires prefill graph buckets below 4096 rows",
        )
        check(
            args.get("chunked-prefill-size", 0) >= 4096,
            "EP8 replica voting requires prefill chunks of at least 4096 rows",
        )
        check(
            not pe
            and env.get("SGLANG_OPT_ERGO_PE8_MEGA", "0") == "0"
            and env.get("SGLANG_OPT_ERGO_PERSISTENT_EXPERTS", "0") == "0",
            "routed replicas cannot use persistent experts",
        )
        check(
            replicas_complete(patch)
            and args["moe-a2a-backend"] == "megamoe"
            and env.get("SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE") == "1"
            and env.get("SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR") == "1",
            "EP8 XOR requires eight slots, step voting and a fused token-major gate",
        )
    if pe:
        check(all(patch.get(k) == v for k, v in PE8.items()), "incomplete PE8 settings")
        check(
            args["moe-a2a-backend"] == "megamoe"
            and env.get("SGLANG_OPT_ERGO_AR_NORM_FUSION") == "1"
            and env.get("SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS") != "1",
            "PE8 requires the mixed FP32 push boundary",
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
    if "SGLANG_OPT_ERGO_UP_RELU2_TP8_M16" in extra:
        check(
            env.get("SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE") == "1"
            and env.get("SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER") == "1",
            "M16 uses the early-trigger shared expert",
        )
    if "SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER" in extra:
        check(env.get("SGLANG_OPT_SPEC_VERIFY_FAST_PROBS") == "1", "prebuild needs fast verify")


@functools.lru_cache(maxsize=1)
def master_entry(contents: bytes) -> dict[str, Any]:
    return yaml.safe_load(contents)[MASTER_KEY]


def resolve(ix: Path, point: str, patch: dict[str, Any], revision: str) -> dict[str, Any]:
    match = POINT.fullmatch(point)
    if match is None:
        raise ValueError(point)
    tp, conc = map(int, match.groups())
    check(conc in GRID or not point.endswith("baseline"), "stock controls stay on the MI355X grid")
    master = copy.deepcopy(master_entry((ix / "configs/nvidia-master.yaml").read_bytes()))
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
    check(set(patch) <= {"template", "env", "args", "client", "deepgemm"}, "unknown patch key")
    extra = reviewed()
    admit(patch.get("args", {}), ARGS, extra["args"], "serving argument")
    admit(patch.get("env", {}), ENV, extra["env"], "environment key")
    role = deep_merge(cfg["roles"]["agg"], {k: patch[k] for k in ("env", "args") if k in patch})
    if "client" in patch:
        check(patch["client"] in ("dedicated", "colocated"), "unknown client placement")
        if patch["client"] == "dedicated":
            cfg["benchmark"]["placement"] = {"node": "dedicated"}
        else:
            cfg["benchmark"].pop("placement", None)
    cfg["roles"]["agg"] = role
    args = role["args"]
    if not args.get("enable-hierarchical-cache") and row["kv-offloading"] == "dram":
        check(not any(a.startswith("hicache-") for a in args), "unused HiCache configuration")
        row["kv-offloading"] = "none"
        row.pop("kv-offload-backend")
        cfg["benchmark"]["env"].pop("KV_OFFLOAD_DRAM_SIZE")
    elif "hicache-size" in patch.get("args", {}):
        check(row["kv-offloading"] == "dram", "template declares no KV offload")
        cfg["benchmark"]["env"]["KV_OFFLOAD_DRAM_SIZE"] = f"{args['hicache-size'] * tp}GB"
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
    check_combinations(role, patch.get("deepgemm"))
    if "deepgemm" in patch:
        check(not point.endswith("baseline"), "stock controls use the image DeepGEMM")
        cfg["ergo_deepgemm"] = {"agg": deepgemm_policy(patch["deepgemm"], role["env"])}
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


def stock_role(ix: Path, template: str) -> tuple[str, dict[str, Any]]:
    config = resolve(ix, template, {"template": template}, "0" * 40)
    return template, config["official"]


def for_mode(config: dict[str, Any], mode: str) -> dict[str, Any]:
    check(mode in ("agentx", "native"), "unknown deployment mode")
    client = dict(config["client_env"], EVAL_ONLY=str(mode == "native").lower())
    return dict(config, ergo_mode=mode, client_env=client)


def resolve_point(ix: Path, point: str, revision: str) -> dict[str, Any]:
    """Resolve a catalogued single-worker or fleet point that keeps its template's arithmetic."""
    import exact

    points = yaml.safe_load((HERE / "points.yaml").read_text())
    if point.startswith("fleetc"):
        import fleet_render

        fleets = yaml.safe_load((HERE / "fleet.yaml").read_text()) or {}
        config = fleet_render.resolve(ix, point, fleets[point], revision)
        used = {r: points[s["base"]]["template"] for r, s in fleets[point]["roles"].items()}
    else:
        config = resolve(ix, point, points[point], revision)
        used = {"agg": points[point]["template"]}
    exact.check_point(config, {r: stock_role(ix, t) for r, t in used.items()})
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="InferenceX checkout")
    parser.add_argument("point")
    parser.add_argument("output", type=Path)
    ns = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(ns.root), "rev-parse", "HEAD"], text=True
    ).strip()
    cfg = resolve_point(ns.root / "inferencex-e2e", ns.point, revision)
    ns.output.write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
