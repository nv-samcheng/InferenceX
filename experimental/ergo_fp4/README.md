# Amazon Ergo FP4 with SGLang on GB300 NVL72

Use one named point from [points.yaml](points.yaml) for both timed inference and native quality. Each point specifies an InferenceX SRT template, client concurrency and optional server overrides. The templates come from the [GB300 Ergo SRT variants](../../inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/ergo/sglang/gb300-fp4/agentx/agg-variants.yaml) and the corresponding [master search space](../../inferencex-e2e/configs/nvidia-master.yaml). These standalone recipes leave the production matrix unchanged.

The renderer merges the template and overrides using InferenceX's SRT merge rules. It resolves the [golden DSpark acceptance curve](../../inferencex-e2e/infx/golden_al_distribution/README.md) from the resulting block size and thinking mode. AgentX uses the real draft token with simulated acceptance. Native validation removes the simulation controls. Both deployments use the original model checkpoints, BF16 activations, FP32 LM head, FP8 E4M3 full-attention cache and BF16 sliding-window cache.

The [InferenceX curve selector](../../inferencex-e2e/infx/golden_al_distribution/identities.yaml#L40-L51) matches model prefix `ergo` and method `dspark` to `ergo-mxfp8__dspark__ergo-dspark__probabilistic-block`. The MXFP8 label describes the upstream reference collection. The [GB300 serving recipe](../../inferencex-e2e/configs/nvidia-master.yaml#L9770-L9779) retains the original FP4 target and BF16 draft weights.

## Point selection

The number of simultaneous **AgentX clients** is the integer after `c` in the point key and may differ from the concurrency of the MI355X row it is compared with. The server can admit a different number of requests. When moving a recipe to another client count, resize `max-running-requests`, `cuda-graph-max-bs-decode` and the NVLink gather buffers together. The optional key `client: dedicated` or `client: colocated` overrides the template's client placement. For every point in `points.yaml`, TP and EP both equal the number of serving GPUs. The target, draft, prefill and decode all use that same group. A separate CPU client occupies another four-GPU host at some points. Those four reserved GPUs do no inference. Check `physical_gpus`, `allocated_gpus`, rank placement and the scorer denominator before comparing results.

[reviewed.yaml](reviewed.yaml) lists further serving arguments and environment settings admitted after review, each with its admitted values. The renderer refuses settings that control precision, model identity, topology or acceptance. The optional key `deepgemm: NAME` selects a pinned patch set from [deepgemm](deepgemm/overlays.json) for the image's DeepGEMM. The renderer embeds the patch and its file digests in the resolved recipe, so they are part of the recipe fingerprint. No catalogued point selects one.

[FLEET.md](FLEET.md) describes points in [fleet.yaml](fleet.yaml) that serve through several routed workers, including disaggregated prefill and decode.

Choose one point per deployment. The suffix `baseline` selects [unmodified upstream sources](baseline_pins.json). Every other key selects the [optimized server pins](server_pins.json). Both use this InferenceX checkout for data, configuration, scoring and quality validation. The keys identify experiments. Eligibility for reporting requires the corresponding full profile, quality run, precision evidence and fresh-clone replay. Stock controls stay at the six MI355X concurrencies. Pass one stock score per MI355X target to [compare.py](compare.py).

| Point | Clients | TP = EP = serving GPUs | Allocated GPUs | Max running requests | DSpark block | Golden AL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tp8c1baseline` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c4baseline` | 4 | 8 | 8 | 14 | 7 | 4.07 |
| `tp8c8baseline` | 8 | 8 | 8 | 14 | 7 | 4.07 |
| `tp8c16baseline` | 16 | 8 | 8 | 24 | 7 | 4.07 |
| `tp8c32baseline` | 32 | 8 | 12 | 36 | 7 | 4.07 |
| `tp4c64baseline` | 64 | 4 | 4 | 48 | 6 | 3.96 |
| `tp8c1off` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c4gatetile` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4host` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4fastshort` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c10gatefour` | 10 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c10gatesoon` | 10 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c9gatefour` | 9 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c10four` | 10 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c8gateshortpre` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c17stockmin` | 17 | 8 | 8 | 24 | 7 | 4.07 |
| `tp8c17cfgeight` | 17 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c17cfgsoon` | 17 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c17gateeight` | 17 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c17off` | 17 | 8 | 8 | 24 | 7 | 4.07 |
| `tp8c16pgivshortpre` | 16 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c36stockiv` | 36 | 8 | 12 | 36 | 7 | 4.07 |
| `tp8c36ivsixteen` | 36 | 8 | 12 | 36 | 7 | 4.07 |
| `tp8c36eageriv` | 36 | 8 | 12 | 36 | 7 | 4.07 |
| `tp8c64highivpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c68highivpre` | 68 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spfswarivshortpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |

## Bitwise identity

Every deployable recipe keeps the arithmetic of the official template it starts from. For identical inputs, batch shape and random state, the target and draft models must return bitwise-identical results to the [unmodified sources](baseline_pins.json) running that template with the same free settings. No recipe skips arithmetic.

The official templates compute differently from one another, so each is its own reference. `tp8c14`, `tp8c24` and `tp8c36` share one arithmetic and differ only in buffer capacities. `tp8c1` and the TP4 MegaMoE templates form separate families. A recipe keeps all kernel settings of its template.

[exact.py](exact.py) compares every resolved role with its template before a recipe is rendered or prepared for release, and refuses any difference that [exact.yaml](exact.yaml) does not list:

- **Free settings** decide which requests run together, how batches are padded, where bytes are stored and how the host runs. They include admission limits, the prefill interval, scheduling policy, decode graph sizes, `--disable-attn-tp-gather`, one fixed DSpark depth with its golden acceptance length, cache sizing and disaggregation. Prefill chunks stay at 4,096 tokens or more. Prefill graphs use the breakable backend below 2,048 tokens, where eager prefill takes the same replicated path.
- **Exact options** are opt-in runtime features shown to return the same bits as the unmodified component on GB300. Each entry in `exact.yaml` records the evidence and the template families, DSpark depths and row counts it covers.

| Option | Control | Scope |
| --- | --- | --- |
| Token-major router GEMV and fused gate dispatch | `SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR`, `SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE` | TP8 MegaMoE |
| Wider shared up-projection tile at 16 rows | `SGLANG_OPT_ERGO_UP_RELU2_TP8_M16` | TP8 MegaMoE |
| Column-sharded draft commit projection | `SGLANG_OPT_DSPARK_COMMIT_PROJ_TP_COLUMNS` | TP8, depth 6 or 7, up to 112 verify rows |
| Packed DSpark queries | `SGLANG_OPT_DSPARK_PACKED_Q_MIN_BATCH` | TP8 MegaMoE, depth 7 |
| Shared KV store through the direct Mooncake linker | `--enable-unified-cache-external-linker` | Fleet roles |
| Parallel tokenization and a lower token cache threshold | `SGLANG_ERGO_LONG_TEXT_THREADS`, `SGLANG_ERGO_TOKEN_CACHE_MIN_CHARS` | Host |
| Top-p plan construction during initialization | `SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER`, `SGLANG_OPT_ERGO_PREBUILD_AIR_TOP_P_SPLIT` | Host |
| [Native limit diagnostic](quality/QUALITY.md#optional-gpqa-limit-audit) | `SGLANG_LOG_ERGO_NATIVE_LIMITS` | Logging |

Other opt-in features of the pinned runtime stay off. `qualify.py` flags a timed run that lacks an expected engagement message listed in [reviewed.yaml](reviewed.yaml), and reports P95 and P99 latencies, the longest TTFT and P90 E2E-normalized interactivity. The recipes in [test_fixtures.yaml](test_fixtures.yaml) exercise the renderer's combination checks and cannot be deployed. Stock MegaMoE adds partial sums with unordered atomics, so repeated runs of one recipe can differ. Compare components in isolation on fixed inputs.

## Candidates

"Short graphs" means `--disable-attn-tp-gather` with breakable prefill graphs limited to 2,047 tokens. "Small-batch options" are the fused gate and token-major router, the wider up-projection tile, the tokenizer options and early construction of the cluster top-p plan. Alternates describe their difference from the primary candidate.

| MI355X target | Point | Role | Template | Layout | Changes from the template |
| ---: | --- | --- | --- | --- | --- |
| 1 | `tp8c1off` | primary | `tp8c1` | TP8 EP8 | Unchanged template. |
| 4 | `tp8c4gatetile` | primary | `tp8c14` | TP8 EP8 | Admit 4, interval 1, short graphs, small-batch options. |
| 4 | `tp8c4host` | alternate | `tp8c14` | TP8 EP8 | Same scheduling with only the tokenizer options. |
| 4 | `tp8c4fastshort` | alternate | `tp8c14` | TP8 EP8 | Same scheduling without runtime options. |
| 4 | `fleetc24gatepool` | alternate | `tp8c14` | 4x agg TP8 EP8 | Four workers sharing a KV store, no router limit. |
| 4 | `fleetc17gatepool` | alternate | `tp8c14` | 3x agg TP8 EP8 | Three workers sharing a KV store, no router limit. |
| 8 | `tp8c10gatefour` | primary | `tp8c14` | TP8 EP8 | Admit 4, interval 24 from 2 requests, short graphs, small-batch options, transparent huge pages off. |
| 8 | `tp8c10gatesoon` | alternate | `tp8c14` | TP8 EP8 | Interval 12. |
| 8 | `tp8c9gatefour` | alternate | `tp8c14` | TP8 EP8 | Nine clients. |
| 8 | `tp8c10four` | alternate | `tp8c14` | TP8 EP8 | Without runtime options. |
| 8 | `tp8c8gateshortpre` | alternate | `tp8c14` | TP8 EP8 | Admit 8, interval 1, fused gate. |
| 8 | `fleetc43gatepool` | alternate | `tp8c14` | 4x agg TP8 EP8 | Four workers sharing a KV store, admit 8 each, interval 32. |
| 8 | `fleetc21gatepool` | alternate | `tp8c14` | 2x agg TP8 EP8 | Two workers sharing a KV store, admit 8 each, interval 32. |
| 16 | `tp8c17stockmin` | primary | `tp8c24` | TP8 EP8 | Apply the prefill interval from 3 requests. |
| 16 | `tp8c17cfgeight` | alternate | `tp8c24` | TP8 EP8 | Admit 8, short graphs. |
| 16 | `tp8c17cfgsoon` | alternate | `tp8c24` | TP8 EP8 | Admit 8, short graphs, interval 56. |
| 16 | `tp8c17gateeight` | alternate | `tp8c24` | TP8 EP8 | Admit 8, short graphs, small-batch options. |
| 16 | `tp8c17off` | alternate | `tp8c24` | TP8 EP8 | Unchanged template. |
| 16 | `fleetc37stockpool` | alternate | `tp8c14` | 2x agg TP8 EP8 | Two workers sharing a KV store, admit 8 each, interval 64 from 3 requests. |
| 16 | `tp8c16pgivshortpre` | alternate | `tp8c24` | TP8 EP8 | Sixteen clients, interval 48, short graphs, fused gate. |
| 32 | `tp8c36stockiv` | primary | `tp8c36` | TP8 EP8 | Interval 24 from 8 requests, short graphs, SWA host ratio 0.32, transparent huge pages off. |
| 32 | `tp8c36ivsixteen` | alternate | `tp8c36` | TP8 EP8 | Interval 16 from 4 requests. |
| 32 | `tp8c36eageriv` | alternate | `tp8c36` | TP8 EP8 | Eager prefill with attention gather. |
| 64 | `tp8c64highivpre` | primary | `tp8c36` | TP8 EP8 | Admit 64, interval 8, shortest prefill first, short graphs, SWA host ratio 0.56. |
| 64 | `tp8c68highivpre` | alternate | `tp8c36` | TP8 EP8 | 68 clients, interval 12, aging factor 0.02. |
| 64 | `tp8c64spfswarivshortpre` | alternate | `tp8c36` | TP8 EP8 | SWA host ratio 0.16. |

To isolate one change, repeat both deployments with identical sources, image, models, trace and hardware topology. For example, `tp8c10four` and `tp8c10gatefour` differ only in the small-batch options, and `tp8c17off` and `tp8c17stockmin` only in the batch size from which the prefill interval applies. Changed placement and trace mix can confound a comparison.

To inspect the resolved topology, command and synthetic acceptance settings, set `POINT_BASE` to the chosen key and `REPORT` to a new file outside the checkout. Run from the InferenceX root with Python 3.11 and PyYAML.

```bash
set -eo pipefail
source inferencex-e2e/benchmarks/check_env.sh
check_env_vars POINT_BASE REPORT
export PYTHONPATH="$PWD/inferencex-e2e"
python3.11 -B experimental/ergo_fp4/render.py "$PWD" "$POINT_BASE" "$REPORT"
python3.11 -B experimental/ergo_fp4/test_points.py
python3.11 -B experimental/ergo_fp4/test_compare.py
python3.11 -B experimental/ergo_fp4/test_release.py
python3.11 -B experimental/ergo_fp4/test_fleet.py
python3.11 -B experimental/ergo_fp4/test_exact.py
(cd experimental/ergo_fp4 && python3.11 -B -m unittest test_attest)
```

## Prepare the build inputs

1. Follow [SOURCE_BUILD.md](SOURCE_BUILD.md) in an empty working directory. Use the reported InferenceX SHA and its two locked server revisions. Keep the resulting environment variables and fresh checkouts.
2. Set `R` to a new absolute shared directory mounted on all job hosts. Set `BUILD` to an empty absolute local build directory on a networked Linux ARM64 host with Python 3.11 or later, GCC, curl and GNU tar. Use local storage for package installation and trace preparation. Set `IX` and `RECIPE` on this host to the same clean checkout and recipe directory. Keep the build outputs outside the repositories.
3. Import the image from [RUN_ON_SLURM.md](RUN_ON_SLURM.md) on ARM64 with Enroot and provide the pinned target and draft checkpoints. The image import below pins the Linux ARM64 child manifest of that image index. The job needs four GB300 GPUs per host in a single NVL72 segment.

Run on the ARM64 host. For offline trace preparation, set `WEKA_ARCHIVE` to a previously verified `weka-resolved.tar` and `WEKA_DIGEST` to its SHA-256. This option regenerates all processed Arrow files from the original Hub snapshot. With both variables unset the script fetches the pinned revision. The client uses CPython 3.11.18, AgentX-Harness 1.0.14 and the pinned dependency set in [requirements-client.txt](requirements-client.txt). The installer checks the entire package list against that lock. The dataset preparer verifies the SHA-256 of the uncapped Weka source, the count of 393 sessions, their order and the digest of every processed Arrow shard. The preparer uses the pinned datasets JSON codec and the original chunk boundaries to handle individual records exceeding the PyArrow JSON reader limit. Reuse the same validated trace snapshot across points.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE IX_SHA R BUILD
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
dest="$R/integration/$IX_SHA/client"
mkdir -p "$R/images" "$R/integration/$IX_SHA"
mkdir "$dest" "$R/integration/$IX_SHA/inputs"
python3 -IB "$RECIPE/build_client.py" "$BUILD/client" \
    "$IX/inferencex-e2e/infx/bench/agentic/requirements.txt"
cp "$BUILD/client"/{runtime.tar,runtime.sha256,installed.txt} "$dest/"
(cd "$dest" && sha256sum -c runtime.sha256)
if [[ -n $WEKA_ARCHIVE || -n $WEKA_DIGEST ]]; then
    check_env_vars WEKA_ARCHIVE WEKA_DIGEST
    printf '%s  %s\n' "$WEKA_DIGEST" "$WEKA_ARCHIVE" | sha256sum -c -
    mkdir -p "$BUILD/inputs/hf"
    tar --no-same-owner -xf "$WEKA_ARCHIVE" -C "$BUILD/inputs/hf"
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi
HF_HUB_DISABLE_XET=1 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 \
    "$BUILD/client/venv/bin/python" -B "$RECIPE/prepare_data.py" "$BUILD/inputs"
cp "$BUILD/inputs"/{weka-processed.tar,weka-resolved.tar,weka.sha256,weka.json} "$R/integration/$IX_SHA/inputs/"
(cd "$R/integration/$IX_SHA/inputs" && sha256sum -c weka.sha256)
child=sha256:62920d25cf3931da0cf619614c7385b0fee91f8ba280094ca6fcfef4ab3bbe5f
enroot import -o "$R/images/base.sqsh" "docker://docker.io#lmsysorg/sglang@$child"
(cd "$R/images" && sha256sum base.sqsh > base.sha256)
```

Follow [quality/QUALITY.md](quality/QUALITY.md) to build the native quality environment and prepare its inputs under `$R/integration/$IX_SHA/quality`. Keep the checkpoint, client and quality inputs read-only during measurement. On a separate packing host, transfer only the two checksum manifests needed below and the server source bundle. Run from a clean checkout at the same InferenceX revision.

## Prepare the timed and native releases

Choose the point key in `POINT_BASE`. Set `GEN` to a new run generation such as `g1`. The example assumes the packing host can see the shared paths. The release tool verifies the three Git identities, checks archive hashes and includes the InferenceX client exported directly from that checkout. It appends `final` and `quality` to keep the two job directories separate. The client concurrency is the integer after `c`. The server's maximum active requests can differ.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE IX_SHA R POINT_BASE GEN
if [[ $POINT_BASE == *baseline ]]; then
    check_env_vars BASELINE_BUNDLE
    bundle="$BASELINE_BUNDLE"
else
    check_env_vars BUNDLE
    bundle="$BUNDLE"
fi
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
export PYTHONPATH="$IX/inferencex-e2e"
python3.11 -c 'import yaml'
for mode in agentx native; do
    python3.11 -B "$RECIPE/prepare_release.py" "$POINT_BASE" "$mode" "$bundle" \
        "$R/integration/$IX_SHA/client/runtime.sha256" "$R/integration/$IX_SHA/inputs/weka.sha256" "$R/scripts/$GEN"
done
for key in "${POINT_BASE}final" "${POINT_BASE}quality"; do
    (cd "$R/scripts/$GEN/$key" && sha256sum -c --quiet SHA256SUMS && sha256sum SHA256SUMS)
done
```

The packing host needs Python 3.11 with PyYAML (tested with 6.0.2). Review each `reference/$key.json` for the fully resolved rank environment, topology, golden acceptance, template overrides and expected AgentX command. The standalone recipe fingerprint hashes the effective SRT configuration and benchmark environment. The release manifest and build receipts additionally identify source and binary inputs.

## Run and check

Run the [Slurm steps](RUN_ON_SLURM.md) separately for both keys with the corresponding manifest hashes. Each serving host builds both wheels from the supplied source bundle before starting SGLang. Use a fresh server, scratch directory and results directory per point. The front end serves direct HTTP on the head rank, through a router for fleet points. A dedicated client host, when configured, contributes zero serving GPUs.

The timed client uses the [AgentX profile](../../inferencex-e2e/docs/agentx-standalone.md) with an uncapped trace, the default seed and warmup, a 3,600-second warmup grace period and a 3,600-second profiling window. It checks the command against InferenceX replay generation, records the exact invocation and runs the InferenceX scorer. This standalone deployment has no power producer and sets `REQUIRE_POWER=0`. Do not report power efficiency from these runs.

For every point, check the profile phase duration, successful requests, errors, drain cancellations, build receipts and `client/status.json`. Require the official scorer and [native quality gates](quality/QUALITY.md) to pass, including SPEED-Bench, GSM8K and GPQA Diamond when applicable. Verify the two deployments with `quality/compare_runs.py`. Use only the resulting full-hour score files in [the MI355X comparison](COMPARE.md). A single GB300 measurement must meet the interactivity, total throughput, output throughput and P90 TTFT requirements of one MI355X row, at any client concurrency. Report coverage independently at levels 1, 2 and 3. Use `--uplift-percent 50` for the stretch objective and repeat `--baseline` once per unmodified SGLang control. The [comparison tool](COMPARE.md) checks the numerical criteria only.

### Verify the AgentX window

Set `TIMED_RUN` to the collected timed job directory. Check the configured 3,600 seconds, timer expiry and actual wall-clock timestamps independently. This example uses integer nanoseconds. It reports any shortfall, including sub-millisecond differences from timer scheduling. Preserve the unmodified scorer output and report deviations. Review any cancellations at grace timeout against the raw records. The request drain and the interval between the first and last successful responses are separate from the send window.

```bash
set -eo pipefail
(cd "${TIMED_RUN:?}/client" && sha256sum --quiet -c SHA256SUMS)
python3.11 -IB - "$TIMED_RUN/client" <<'PY'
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
assert int(sent.replace(",", "")) == completed + cancelled
assert completed > 0 and fields["final_request_errors"] == "0"
assert not cancelled or fields["grace_period_timeout_triggered"] == "True"
print(status["job_id"], "completed", completed, "cancelled", cancelled, "send_ns", stop - start,
      "offset_ns", stop - start - 3600 * 10**9, "drain_ns", end - stop)
PY
```
