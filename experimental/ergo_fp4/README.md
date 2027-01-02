# Amazon Ergo FP4 with SGLang on GB300 NVL72

Use one of the seven named points from [fleet.yaml](fleet.yaml) for both timed inference and native quality. Each point specifies an InferenceX SRT template, client concurrency and optional server overrides. The templates come from the [GB300 Ergo SRT variants](../../inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/ergo/sglang/gb300-fp4/agentx/agg-variants.yaml) and the corresponding [master search space](../../inferencex-e2e/configs/nvidia-master.yaml). These standalone recipes leave the production matrix unchanged.

The renderer merges the template and overrides using InferenceX's SRT merge rules. It resolves the [golden DSpark acceptance curve](../../inferencex-e2e/infx/golden_al_distribution/README.md) from the resulting block size and thinking mode. AgentX uses the real draft token with simulated acceptance. Native validation removes the simulation controls. Both deployments use the original model checkpoints, BF16 activations, FP32 LM head, FP8 E4M3 full-attention cache and BF16 sliding-window cache.

The [InferenceX curve selector](../../inferencex-e2e/infx/golden_al_distribution/identities.yaml#L40-L64) matches `ergo`, `dspark` and standard verification to [the probabilistic standard curve](../../inferencex-e2e/infx/golden_al_distribution/ergo-mxfp8__dspark__ergo-dspark__probabilistic-default.yaml). `speculative-dspark-block-size` sets draft depth, **not** block verification. At depth 7 with thinking on, the standard target is 4.03. Omitting the verifier selects the block collection (4.07), which is not valid for these servers. The MXFP8 label describes the reference collection. The [GB300 serving recipe](../../inferencex-e2e/configs/nvidia-master.yaml#L9770-L9779) retains the original FP4 target and BF16 draft weights.

## Reproduction scope

All seven fleet deployments use the stock SGLang router for both timing and
Native quality. The two aggregate fleets keep their worker settings and use
the built-in load policy. The five disaggregated fleets keep their original
router settings. Their prefill workers no longer use the time-budget queue
reordering extension. Multi-group decode uses the upstream request-count
balancer without a token weight. Record these differences in comparisons.

The seven routed release configurations in [FLEET.md](FLEET.md#release-routing)
use AgentX 1.0.15 and PyArrow 26.0.1 in an [isolated client](BUILD_INPUTS.md)
for timing and Native SPEED-Bench. This matches the
[Ergo harness constraint](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/configs/agentx-harness-versions.yaml#L6)
and [standard verification selector](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/infx/golden_al_distribution/identities.yaml#L79-L90)
at upstream revision `455bd6599eb85657cc5be5ae7502edfca42ada8d`.
Use the release commands, not the repository-wide client bootstrap.

These standalone experiments are **not an official InferenceX submission**.
The [upstream checklist](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md#L70-L77)
also requires upstream recipe coverage and running the engine image as
shipped absent a waiver. The offline source wheels here test the branches,
not the image's baked packages. A different image, harness, acceptance
target or serving recipe needs a separate run, not a rescore of these jobs.

## Point selection

The number of simultaneous **AgentX clients** is the integer after `c` in the point key and may differ from the concurrency of the MI355X row it is compared with. The server can admit a different number of requests. When moving a recipe to another client count, resize `max-running-requests`, `cuda-graph-max-bs-decode` and the NVLink gather buffers together. The optional key `client: dedicated` or `client: colocated` overrides the template's client placement. For every point in `points.yaml`, TP and EP both equal the number of serving GPUs. The target, draft, prefill and decode all use that same group. A separate CPU client occupies another four-GPU host at some points. Those four reserved GPUs do no inference. Check `physical_gpus`, `allocated_gpus`, rank placement and the scorer denominator before comparing results.

[reviewed.yaml](reviewed.yaml) lists further serving arguments and environment settings admitted after review, each with its admitted values. The renderer refuses settings that control precision, model identity, topology or acceptance. The optional `deepgemm: wide-exact-v2` selects a compiled-in dispatch policy from the pinned Mega source distribution. Its header digest is part of the fingerprint. The tuned TP8 path uses `SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE=1`; the [installed-package check](build_server.py) verifies both policies and stock dispatch. No runtime source edits are required.

[FLEET.md](FLEET.md) describes points in [fleet.yaml](fleet.yaml) that serve through several routed workers, including disaggregated prefill and decode.

Choose one point per deployment. The suffix `baseline` selects [unmodified upstream sources](baseline_pins.json). Every other key selects the [optimized server pins](server_pins.json). Both use this InferenceX checkout for data, configuration, scoring and quality validation. The keys identify experiments. Eligibility for reporting requires the corresponding full profile, quality run, precision evidence and fresh-clone replay. Stock controls stay at the six MI355X concurrencies. Pass one stock score per MI355X target to [compare.py](compare.py).

| Point | Clients | TP = EP = serving GPUs | Allocated GPUs | Max running requests | DSpark block | Golden AL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tp8c1baseline` | 1 | 8 | 8 | 1 | 7 | 4.03 |
| `tp8c4baseline` | 4 | 8 | 8 | 14 | 7 | 4.03 |
| `tp8c8baseline` | 8 | 8 | 8 | 14 | 7 | 4.03 |
| `tp8c16baseline` | 16 | 8 | 8 | 24 | 7 | 4.03 |
| `tp8c32baseline` | 32 | 8 | 12 | 36 | 7 | 4.03 |
| `tp4c64baseline` | 64 | 4 | 4 | 48 | 6 | 3.88 |
| `tp8c1template` | 1 | 8 | 8 | 1 | 7 | 4.03 |
| `tp8c36template` | 36 | 8 | 12 | 36 | 7 | 4.03 |

## Numerical precision

Keep the original target and draft weights, activations, computation, accumulation
and cache dtypes. Require lossless reconstruction for any change to data representation.
The published controls and kernel-level checks constrain arithmetic. They do not
establish bit-for-bit identity of complete model outputs, which is outside this
qualification. Record the per-rank observations on every fresh deployment.

The official templates compute differently from one another, so each is its own reference. `tp8c14`, `tp8c24` and `tp8c36` share one arithmetic and differ only in buffer capacities. `tp8c1` and the TP4 MegaMoE templates form separate families. A recipe keeps all kernel settings of its template.

[exact.py](exact.py) compares every resolved role with its template before a recipe is rendered or prepared for release, and refuses any difference that [exact.yaml](exact.yaml) does not list:

- **Free settings** decide which requests run together, how batches are padded, where bytes are stored and how the host runs. They include admission limits, the prefill interval, scheduling policy, decode graph sizes, `--disable-attn-tp-gather`, one fixed DSpark depth with its golden acceptance length, cache sizing and disaggregation. Prefill chunks stay at 4,096 tokens or more. Prefill graphs use the breakable backend below 2,048 tokens, where eager prefill takes the same replicated path, unless an exact option covers larger graphs.
- **Exact options** are opt-in features that require bitwise parity with the unmodified component on GB300. Each entry in `exact.yaml` records the evidence and the template families, fleet roles, DSpark depths, row counts, chunk sizes and companion settings it covers. These checks constrain the recipe, not the executed kernels. Verify the tactics and outputs selected by the pinned runtime separately.

| Option | Main controls |
| --- | --- |
| Token-major router GEMV and fused gate dispatch | `SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR`, `SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE` |
| Wider shared up-projection tile at 16 rows | `SGLANG_OPT_ERGO_UP_RELU2_TP8_M16` |
| Column-sharded draft commit projection and packed DSpark queries | `SGLANG_OPT_DSPARK_COMMIT_PROJ_TP_COLUMNS`, `SGLANG_OPT_DSPARK_PACKED_Q_MIN_BATCH` |
| Parallel tokenization, token cache threshold and early top-p plan construction | `SGLANG_ERGO_LONG_TEXT_THREADS`, `SGLANG_ERGO_TOKEN_CACHE_MIN_CHARS`, `SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER` |
| Ergo support in the direct Mooncake linker | `--enable-unified-cache-external-linker`, `--unified-cache-external-linker-backend`, `--unified-cache-external-linker-config` |
| Faster offload through the direct Mooncake linker | `SGLANG_OPT_LINKER_OFFLOAD` |
| Faster reads through the direct Mooncake linker | `SGLANG_OPT_LINKER_FETCH` |
| Parallel prompt encoding | `SGLANG_OPT_ERGO_BATCH_ENCODE_THREADS` |
| Request-owned DSpark verify tail | `SGLANG_OPT_ERGO_OWNER_TAIL`, `SGLANG_ERGO_OWNER_TAIL_CFG`, `SGLANG_OPT_ERGO_TOP_P_SM103_RADIX` |
| Bind the owner tail to the attention group | `SGLANG_OPT_ERGO_OWNER_TAIL`, `SGLANG_ERGO_OWNER_TAIL_CFG` |
| Faster DSpark draft graph stages | `SGLANG_OPT_ERGO_DRAFT`, `SGLANG_OPT_ERGO_DRAFT_CFG` |
| Alternative schedules for verify attention | `SGLANG_OPT_BQV_SCHEDULE_V2` |
| Vectorized per-row norms in verify | `SGLANG_OPT_ERGO_VERIFY_VECTOR_NORMS` |
| Owner-packed attention output projection | `SGLANG_OPT_ERGO_WO_OWNER_MIN_ROWS` |
| Vector mailbox for QKV projection and preloaded sliding-window inputs | `SGLANG_OPT_ERGO_GB_QKV_VECTOR_MAILBOX`, `SGLANG_OPT_ERGO_SWA_VERIFY_PRELOAD` |
| Tuned MegaMoE launch parameters | `SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE` |
| Replicated hot experts across eight ranks | `SGLANG_OPT_ERGO_EP8_REPLICAS`, `SGLANG_OPT_ERGO_EP8_REPLICAS_XOR`, `SGLANG_OPT_ERGO_EP8_REPLICAS_EXCHANGE` and others |
| Decode-driven replica refresh on disaggregated decode workers | `SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE` |
| Learned expert placement for prefill | `SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL`, `SGLANG_OPT_ERGO_EXPERT_BALANCE_VERIFY`, `SGLANG_OPT_ERGO_EXPERT_BALANCE_SWAPS` and others |
| MegaMoE across several attention groups of eight | `--attn-dp-size`, `--tensor-parallel-size`, `--expert-parallel-size` and others |
| Output-split experts over sixteen ranks | `SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS`, `SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS_CFG` |
| Output-split experts over eight ranks | `SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS8`, `SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS8_CFG` |
| Per-token savings in sequence-parallel prefill | `SGLANG_OPT_ERGO_PREFILL_STRICT_NORMS`, `SGLANG_OPT_ERGO_PREFILL_PEER_EMBED`, `SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS` |
| Wider launches for multi-request context attention | `SGLANG_OPT_TRTLLM_MHA_CTX_GROUPS` |
| Rescheduled sequence-parallel prefill | `SGLANG_OPT_ERGO_SP_EXACT_OVERLAP`, `SGLANG_OPT_ERGO_SP_EXACT_QKV`, `SGLANG_OPT_ERGO_SP_EXACT_UP` |
| Owner-side output and shared-down projections in sequence-parallel prefill | `SGLANG_OPT_ERGO_SP_OWNER_WO`, `SGLANG_OPT_ERGO_SP_OWNER_DOWN` |
| Row-sharded verify with the stock arithmetic | `SGLANG_OPT_ERGO_XSP_MIN_TOKENS`, `SGLANG_OPT_ERGO_XSP_MAX_TOKENS`, `SGLANG_OPT_ERGO_XSP_CFG` |
| Expert replicas inside row-sharded verify | `SGLANG_OPT_ERGO_XSP_MIN_TOKENS` |
| Row-sharded verify up to 1,024 rows | `SGLANG_OPT_ERGO_XSP_WIDE` |
| Keep the multimem reduction inside sequence-parallel prefill graphs | `SGLANG_OPT_ERGO_SP_PREFILL_GRAPH` |
| Manage the profiling pool lifetime during MoE autotuning | `SGLANG_OPT_ERGO_MOE_TUNE_ONCE` |
| Exact load-back span for prefill ranking | `SGLANG_OPT_EXACT_LOAD_BACK_SPAN` |
| Shorter prefill loop for KV handoff | `SGLANG_OPT_DISAGG_PREFILL_FENCED_SEND`, `SGLANG_OPT_DISAGG_PREFILL_LATE_INTAKE_MS`, `SGLANG_OPT_TRTLLM_MHA_CTX_HOST_OFFSETS` |
| Copy KV pages directly into mapped decode buffers | `SGLANG_OPT_MOONCAKE_DIRECT_KV` |
| Extend the prefill host pool with decode host memory | `SGLANG_OPT_HICACHE_FABRIC_LENDERS`, `SGLANG_OPT_HICACHE_FABRIC_GB`, `SGLANG_OPT_HICACHE_FABRIC_LOCAL_GB` and others |
| Checkpoint-aware KV retention | `SGLANG_OPT_KV_RETAIN_KEEP_BACK`, `SGLANG_OPT_KV_RETAIN_MIN_LEN`, `SGLANG_OPT_KV_RETAIN_SPARSE` and others |
| Further trims of the single-request decode path | `SGLANG_OPT_ERGO_AR_NORM_SMALL_ATTN`, `SGLANG_OPT_ERGO_QKV_LEADER_LOADS`, `SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_POSTINIT` and others |
| Single-request decode path for persistent experts | `SGLANG_OPT_ERGO_PE8_FRONT`, `SGLANG_ERGO_PE8_FRONT_CHECK_CASES`, `SGLANG_OPT_ERGO_PE_RAW_PRELOAD` and others |

Other opt-in features of the pinned runtime stay off. `qualify.py` flags a timed run that lacks an expected engagement message listed in [reviewed.yaml](reviewed.yaml), on any rank for options that can fall back rank by rank, or that logs a fallback listed there, and reports P95 and P99 latencies, the longest TTFT and P90 E2E-normalized interactivity. The recipes in [test_fixtures.yaml](test_fixtures.yaml) exercise the renderer's combination checks and cannot be deployed. Stock MegaMoE adds partial sums with unordered atomics, so repeated runs of one recipe can differ. Options that replace or reschedule MegaMoE were compared with it under a test-only fixed-order sum, which no recipe enables.

## Candidates

The seven release keys, in order of increasing client concurrency, are
`fleetc40stock`, `fleetc56stock`, `fleetc63twinpd`, `fleetc137xsptwin`,
`fleetc172widefastpd`, `fleetc200directpd` and `fleetc380twinwidepdb`.
Keep the last two as separate candidates for MI64, not two arms of one measurement.
[Fleet routing](FLEET.md#routers) and all quality gates apply to each pair.

Keys ending in `template` are unmodified templates that fleet roles start from. Keys ending in `baseline` are historical single-worker controls. Only the seven fleet keys are release candidates. The table names the main changes; [fleet.yaml](fleet.yaml) and [points.yaml](points.yaml) hold every setting.

- **Single-request decode path**: front pass for persistent experts, exact commit columns, radix top-p, tail graph and related trims for one request on `tp8c1`.
- **Decode stack**: request-owned verify tail, fused gate, alternative verify attention schedules, vectorized norms, faster draft stages and related trims.
- **Wide expert parallelism**: MegaMoE across attention groups of eight ranks with the `wide-exact-v2` DeepGEMM policy. The reference for each group is one standalone eight-rank worker of the same template holding the same batch. Subgroup and fixed-order kernel checks do not prove bitwise equality of a full multi-worker deployment.
- **Prefill stack**: per-token savings, wider context-attention launches, learned expert placement, shortest prefill first and a host cache extended onto decode hosts.
- **Small-batch options** on single workers: fused gate and token-major router, wider up-projection tile, tokenizer options and early top-p plan construction.

| MI355X target | Point | Role | Template | Layout | Changes from the template |
| ---: | --- | --- | --- | --- | --- |
| 1 | `fleetc40stock` | primary | `tp8c1` | 7x agg TP8 EP8 | One concurrent request per worker, single-request decode path with second-round trims, sequence-parallel prefill graphs, shared KV store. |
| 4 | `fleetc56stock` | primary | `tp8c1` | 7x agg TP8 EP8 + 1x agg variant TP8 EP8 | Seven single-request workers with second-round trims, sequence-parallel prefill graphs, faster linker reads, shared KV store. The eighth worker has a local limit of 12 concurrent requests. The router receives the same endpoint information for all eight. |
| 8 | `fleetc63twinpd` | primary | `tp8c36` | 1x prefill TP8 EP8 + 2x decode TP16 DP2 EP16 | Prefill: prefill stack, overlapped prefill with QKV and up exchange, sequence-parallel prefill graphs. Decode: up to 28 requests per group, wide expert parallelism, decode stack, output-split experts, row-sharded verify up to 224 rows. |
| 16 | `fleetc137xsptwin` | primary | `tp8c36` | 1x prefill TP8 EP8 + 2x decode TP16 DP2 EP16 | Prefill: prefill stack, overlapped prefill with QKV and up exchange, sequence-parallel prefill graphs. Decode: up to 28 requests per group, wide expert parallelism, decode stack, output-split experts, row-sharded verify up to 224 rows. |
| 32 | `fleetc172widefastpd` | primary | `tp8c36` | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | Prefill: prefill stack, overlapped prefill with QKV and up exchange, sequence-parallel prefill graphs. Decode: up to 64 requests per group, wide expert parallelism, decode stack, row-sharded verify up to 512 rows. |
| 64 | `fleetc200directpd` | primary | `tp8c36` | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | Prefill: prefill stack, overlapped prefill with QKV and up exchange, sequence-parallel prefill graphs. Decode: up to 128 requests, decode stack, tuned MegaMoE, row-sharded verify up to 1024 rows, direct KV copy. |
| 64 | `fleetc380twinwidepdb` | alternate | `tp8c36` | 2x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | Prefill: prefill stack, overlapped prefill with QKV and up exchange, sequence-parallel prefill graphs. Decode: up to 112 requests per group, wide expert parallelism, decode stack, row-sharded verify up to 896 rows, learned placement. Session-aware routing. |

To isolate one change, repeat both deployments with identical sources, image, models, trace and hardware topology. Changed placement and trace mix can confound a comparison.

To inspect the resolved topology, command and synthetic acceptance settings, set `POINT_BASE` to the chosen key and `REPORT` to a new file outside the checkout. Run from the InferenceX root with the [packing environment](SOURCE_BUILD.md).

```bash
set -eo pipefail
source inferencex-e2e/benchmarks/check_env.sh
check_env_vars POINT_BASE REPORT
export PYTHONPATH="$PWD/inferencex-e2e"
python -B experimental/ergo_fp4/render.py "$PWD" "$POINT_BASE" "$REPORT"
python -B -m unittest discover -s experimental/ergo_fp4
```

## Prepare the build inputs

1. Follow [source checkout and packing](SOURCE_BUILD.md#optimized-release) in an empty directory with the reported InferenceX SHA. Keep the environment variables and fresh checkouts. Set `R` to a new shared directory mounted on all job hosts.
2. Use the [prebuilt image and snapshots](RUN_ON_SLURM.md#site-inputs). Reuse a verified ARM64 squashfs with its recorded `base.sha256`. If an import is needed, the commands here pin the ARM64 child manifest, not a new image build.
3. [Build and install the server](SOURCE_BUILD.md#build-and-install-offline) once on CPU in that image. [Prepare the benchmark inputs](BUILD_INPUTS.md) once on networked ARM64 CPU. This includes the [Native environment](quality/QUALITY.md), CPython 3.11.18 and [locked AgentX 1.0.15](requirements-client.txt), all 393 Weka sessions and verified Arrow shards.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars R
mkdir -p "$R/images"
test ! -e "$R/images/base.sqsh"
child=sha256:62920d25cf3931da0cf619614c7385b0fee91f8ba280094ca6fcfef4ab3bbe5f
enroot import -o "$R/images/base.sqsh" "docker://docker.io#lmsysorg/sglang@$child"
(cd "$R/images" && sha256sum base.sqsh > base.sha256)
```

Keep the snapshots and all build outputs read-only during measurement. On a separate packing host, keep the original server-source bundle and copy back `server.sha256` and its siblings `build.json` and `preflight.json`, plus `client/runtime.sha256`, `inputs/weka.sha256` and `quality/QA_SHA256SUMS` at the same relative paths. Prepare both services from the same clean checkout.

## Prepare the timed and native releases

Use the same exact [server pins](server_pins.json) and SRT revision at all seven points.
Choose a distinct `PORT_BASE` for each pair as described in [FLEET.md](FLEET.md#placement-and-accounting).
The paired jobs share the base number and use different endpoints. For the seven
keys above, example bases in order are 20100, 20300, 20500, 20700, 20900, 21100 and 21300.
The sealed launch plans give the actual ports and resolved flags.


Choose the point key in `POINT_BASE`. Set `GEN` to a new run generation such as `g1`. Set `PACK_ROOT` to the local mirror of the receipts, or to `$R` on shared storage. The release tool verifies the three Git identities, checks archive hashes and includes the InferenceX client exported directly from that checkout. It appends `final` and `quality` to keep the two job directories separate. The client concurrency is the integer after `c`. The server's maximum active requests can differ.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE IX_SHA PACK_ROOT POINT_BASE GEN
ports=()
if [[ $POINT_BASE == fleetc* ]]; then
    check_env_vars PORT_BASE
    ports=(--port-base "$PORT_BASE")
fi
if [[ $POINT_BASE == *baseline ]]; then
    check_env_vars BASELINE_BUNDLE
    bundle="$BASELINE_BUNDLE"
    server=server-stock
else
    check_env_vars BUNDLE
    bundle="$BUNDLE"
    server=server
fi
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
export PYTHONPATH="$IX/inferencex-e2e"
receipts="$PACK_ROOT/integration/$IX_SHA"
for mode in agentx native; do
    quality=()
    if [[ $mode == native ]]; then
        quality=(--quality-sha256 "$receipts/quality/QA_SHA256SUMS")
    fi
    python -B "$RECIPE/prepare_release.py" "$POINT_BASE" "$mode" "$bundle" \
        "$receipts/client/runtime.sha256" "$receipts/inputs/weka.sha256" \
        "$PACK_ROOT/scripts/$GEN" --server-sha256 "$receipts/$server/server.sha256" "${ports[@]}" "${quality[@]}"
done
for key in "${POINT_BASE}final" "${POINT_BASE}quality"; do
    (cd "$PACK_ROOT/scripts/$GEN/$key" && sha256sum -c --quiet SHA256SUMS && sha256sum SHA256SUMS)
done
```

The planner checks and seals the ARM CPU receipt when present. Without it, the output is for offline planning only. Rebuild both releases in a fresh generation with the original `preflight.json` before submitting; do not add it to an existing seal.

Review both `launch-plan.json` files before allocation. These contain the actual planners' outputs with example addresses, including per-rank arguments, effective role environments, router command, KV provider commands and either AgentX argv or the Native quality plan. Compare them with the runtime evidence using the actual placement. `reference/$key.json` records the underlying recipe with its golden settings in both modes. The shared fingerprint hashes the canonical timed recipe. Native requires `EVAL_ONLY=true` instead of `false` and removes all simulation settings, including the bonus, when constructing each rank's launch. The manifest and build receipts identify sources and binaries separately.

## Run and check

Compare the timing exports only after checking the raw request counts, phase timestamps
and all validators. Preserve late completions, timeout flags and nonzero process exits
even if the send window was complete. A stopped client does not certify clean shutdown.
For archival rechecks without access to original baseline directories, omit the
`--reference` arguments and report both speeds against the stored full-precision values
separately. An empty reference set leaves `speed_ok` unset.


Run the [Slurm steps](RUN_ON_SLURM.md) separately for both keys with the corresponding manifest hashes. Each serving host verifies the preinstalled server archive before starting SGLang. Use a fresh server, scratch directory and results directory per deployment. The front end serves direct HTTP on the head rank, through a router for fleet points. A dedicated client host, when configured, contributes zero serving GPUs.

The timed client uses the [AgentX profile](../../inferencex-e2e/docs/agentx-standalone.md) with an uncapped trace, seed 42, 10 warmup requests per lane, a 3,600-second warmup grace and a 3,600-second profiling window. Fleet profiles explicitly allow `--benchmark-grace-period 480` instead of the 30-second default. This is a **drain limit**, not more send time. Disclose it when comparing runs. Throughput includes the actual drain through the last response. The client checks the command against InferenceX replay generation, records the exact invocation and runs the InferenceX scorer. This standalone deployment has no power producer and sets `REQUIRE_POWER=0`. Do not report power efficiency from these runs.

For every point, check the profile phase duration, successful requests, errors, drain cancellations, build receipts and `client/status.json`. Require the official scorer and [native quality gates](quality/QUALITY.md) to pass, including SPEED-Bench, GSM8K and GPQA Diamond when applicable. Verify the two deployments with `quality/compare_runs.py`. Use only the resulting full-hour score files in [the MI355X comparison](COMPARE.md). A single GB300 measurement must meet the interactivity, total throughput, output throughput and P90 TTFT requirements of one MI355X row, at any client concurrency. Report coverage independently at levels 1, 2 and 3. Use `--uplift-percent 50` for the stretch objective and repeat `--baseline` once per unmodified SGLang control. The [comparison tool](COMPARE.md) checks the numerical criteria only.

### Qualify a release pair

Use `qualify.py pair` for both fleets and single-worker deployments.
The additional `score_release.py` replay and its `--reference` inputs are
**fleet only**. Use the same fleet point and acceptance protocol for each tolerance comparison. Supply
stock scores to [compare.py](COMPARE.md) separately.

Both services and matching tolerance references require AgentX 1.0.15 and the standard-verification DSpark
curve. Only `--reference` accepts a timed AgentX 1.0.14 run measured with
the `probabilistic-block` curve and standard verification. Its original
target, harness, cancellations and failed checks are reported alongside
the deltas. It cannot qualify either service or a reproduction. Keep protocol-mismatched deltas separate and exclude them from all tolerance verdicts.

Run from the pinned packing environment after the [job and cleanup checks](RUN_ON_SLURM.md#check-the-run).
Set `TIMED_RUN` and `NATIVE_RUN` to collected directories and `PRIOR` to the full
timed run directory of the same point. Repeat `--reference` for each baseline.
If only one baseline exists, omit `SECOND_PRIOR`. Keep each command's stdout
and exit status. `score_release.py` returns 1 on a gate miss and 2 for invalid
or incomplete evidence. It does not replace `qualify.py pair` or independent
checks of numerical precision, placement, cache allocations and kernel logs.

```bash
set -eo pipefail
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE TIMED_RUN NATIVE_RUN PRIOR
export PYTHONPATH="$IX/inferencex-e2e"
python -B "$RECIPE/qualify.py" pair "$TIMED_RUN" "$NATIVE_RUN"
refs=(--reference "primary=$PRIOR")
if [[ -n $SECOND_PRIOR ]]; then refs+=(--reference "repeat=$SECOND_PRIOR"); fi
python -B "$RECIPE/score_release.py" "$TIMED_RUN" "$NATIVE_RUN" \
    --grace-seconds 480 --price 2.31 "${refs[@]}"
```

Require zero request errors and cancellations, P90 TTFT strictly below 1 s
and both P90 speeds within 3% of every supplied baseline. In addition to
the AgentX timer checks, release scoring requires the measured sending
interval to be within 2 ms of 3,600 s. Preserve the signed difference.
Chart speed uses
the reciprocal of P90 full-response ITL rounded to five decimals in seconds;
raw speed uses the reciprocal before rounding. For this comparison use
USD 2.31 per serving GB300-hour and all input and output tokens from the
earliest profiling request start through the last completion. This is
separate from the full-precision [MI355X levels](COMPARE.md).

### Verify the AgentX window

Set `TIMED_RUN` to the collected timed job directory. Check the configured 3,600 seconds, timer expiry and actual wall-clock timestamps independently. This example uses integer nanoseconds. It reports any shortfall, including sub-millisecond differences from timer scheduling. Preserve the unmodified scorer output and report deviations. Review any cancellations at grace timeout against the raw records. The request drain and the interval between the first and last successful responses are separate from the send window.

```bash
set -eo pipefail
(cd "${TIMED_RUN:?}/client" && sha256sum --quiet -c SHA256SUMS)
python -IB - "$TIMED_RUN/client" <<'PY'
import json, re, sys
from pathlib import Path

root = Path(sys.argv[1])
status = json.loads((root / "status.json").read_bytes())
meta = json.loads((root / "metadata.json").read_bytes())
assert status["job_id"] == meta["job_id"] and status["point"] == meta["point"]
assert status["replay_rc"] == status["score_rc"] == 0 and status["signal"] is None
args = meta["argv"]
assert args.count("--benchmark-duration") == 1
assert args[args.index("--benchmark-duration") + 1] == meta["env"]["DURATION"] == "3600"
log = (root / ("conc_" + meta["env"]["CONC"]) / "benchmark.log").read_text()
assert re.search(r"Phase profiling \(profiling\) started .*target: 3600\.0s duration", log)
assert re.search(r"Timeout of [\d.]+s elapsed for event 'profiling phase sending'", log)
record, = re.findall(r"PhaseRecordsStats\(phase=CreditPhase.PROFILING,.*", log)
fields = dict(re.findall(r"\b(\w+)=(\d+|True|False)\b", record))
assert fields["timeout_triggered"] == "True" and fields["was_cancelled"] == "False"
start, stop, end = (int(fields[k]) for k in ("start_ns", "sent_end_ns", "requests_end_ns"))
assert start < stop <= end
sent, = re.findall(r"Phase profiling \(profiling\) sending complete \| sent=([\d,]+)", log)
completed = int(fields["final_requests_completed"])
cancelled = int(fields["final_requests_cancelled"])
sent = int(sent.replace(",", ""))
if sent > completed + cancelled and "for cancelled credits to return" in log:
    # Credits cancelled at the end of the drain that the client stopped waiting for.
    left, = re.findall(r"cancelling all credits\. Stats: sent=(\d+), completed=(\d+), "
                       r"cancelled=(\d+), in_flight=(\d+)", log)
    assert int(left[0]) == sent == sum(map(int, left[1:]))
    cancelled = sent - completed
assert sent == completed + cancelled
assert completed > 0 and fields["final_request_errors"] == "0"
assert cancelled == 0 and int(fields["final_request_errors"]) == 0
print(status["job_id"], "completed", completed, "cancelled", cancelled, "send_ns", stop - start,
      "offset_ns", stop - start - 3600 * 10**9, "drain_ns", end - stop)
PY
```
