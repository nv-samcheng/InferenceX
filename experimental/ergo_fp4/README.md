# Amazon Ergo FP4 with SGLang on GB300 NVL72

Use one named point from [points.yaml](points.yaml) for both timed inference and native quality. Each point specifies an InferenceX SRT template, client concurrency and optional server overrides. The templates come from the [GB300 Ergo SRT variants](../../inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/ergo/sglang/gb300-fp4/agentx/agg-variants.yaml) and the corresponding [master search space](../../inferencex-e2e/configs/nvidia-master.yaml). These standalone recipes leave the production matrix unchanged.

The renderer merges the template and overrides using InferenceX's SRT merge rules. It resolves the [golden DSpark acceptance curve](../../inferencex-e2e/infx/golden_al_distribution/README.md) from the resulting block size and thinking mode. AgentX uses the real draft token with simulated acceptance. Native validation removes the simulation controls. Both deployments use the original model checkpoints, BF16 activations, FP32 LM head, FP8 E4M3 full-attention cache and BF16 sliding-window cache.

The [InferenceX curve selector](../../inferencex-e2e/infx/golden_al_distribution/identities.yaml#L40-L51) matches model prefix `ergo` and method `dspark` to `ergo-mxfp8__dspark__ergo-dspark__probabilistic-block`. The MXFP8 label describes the upstream reference collection. The [GB300 serving recipe](../../inferencex-e2e/configs/nvidia-master.yaml#L9770-L9779) retains the original FP4 target and BF16 draft weights.

## Point selection

| Point key | Serving GPUs | Client concurrency | Max running requests | DSpark block | Golden AL |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tp8c4` | 8 | 4 | 1 | 7 | 4.07 |
| `tp8c8` | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c11cap` | 8 | 11 | 3 | 7 | 4.07 |
| `tp8c24capoff` | 8 | 24 | 6 | 7 | 4.07 |
| `tp8c24capboth` | 8 | 24 | 6 | 7 | 4.07 |
| `tp8c40` | 8 | 40 | 36 | 7 | 4.07 |
| `tp4c40` | 4 | 40 | 24 | 6 | 3.96 |
| `tp8c13` | 8 | 13 | 2 | 7 | 4.07 |
| `tp8c14mem` | 8 | 14 | 1 | 7 | 4.07 |
| `tp8c15` | 8 | 15 | 2 | 7 | 4.07 |
| `tp8c21` | 8 | 21 | 4 | 7 | 4.07 |
| `tp8c24three` | 8 | 24 | 3 | 7 | 4.07 |
| `tp8c44` | 8 | 44 | 12 | 7 | 4.07 |
| `tp8c50` | 8 | 50 | 10 | 7 | 4.07 |
| `tp4c24` | 4 | 24 | 5 | 6 | 3.96 |
| `tp4c48` | 4 | 48 | 24 | 6 | 3.96 |
| `tp4c52` | 4 | 52 | 22 | 6 | 3.96 |
| `tp4c10` | 4 | 10 | 1 | 7 | 4.07 |
| `tp4c48blk` | 4 | 48 | 24 | 8 | 4.28 |
| `tp8c21blk` | 8 | 21 | 4 | 8 | 4.28 |
| `tp8c24iv` | 8 | 24 | 2 | 7 | 4.07 |
| `tp8c24ivblk` | 8 | 24 | 2 | 8 | 4.28 |
| `tp8c32iv` | 8 | 32 | 4 | 7 | 4.07 |
| `tp8c32ivblk` | 8 | 32 | 4 | 8 | 4.28 |
| `tp8c44blk` | 8 | 44 | 12 | 8 | 4.28 |
| `tp8c44blkcappg` | 8 | 44 | 16 | 8 | 4.28 |
| `tp8c50blkiv` | 8 | 50 | 16 | 8 | 4.28 |
| `tp8c50pgfuse` | 8 | 50 | 16 | 8 | 4.28 |
| `tp8c50blkcappg` | 8 | 50 | 16 | 8 | 4.28 |
| `tp8c56` | 8 | 56 | 16 | 7 | 4.07 |
| `tp8c56blk` | 8 | 56 | 16 | 8 | 4.28 |
| `tp4c32six` | 4 | 32 | 6 | 6 | 3.96 |
| `tp4c32iv` | 4 | 32 | 7 | 6 | 3.96 |
| `tp4c48pg` | 4 | 48 | 24 | 6 | 3.96 |
| `tp4c50pgfuse` | 4 | 50 | 24 | 6 | 3.96 |
| `tp4c52pg` | 4 | 52 | 22 | 6 | 3.96 |
| `tp4c56pgfuse` | 4 | 56 | 28 | 6 | 3.96 |
| `tp4c64` | 4 | 64 | 32 | 6 | 3.96 |
| `tp4c64pg` | 4 | 64 | 32 | 6 | 3.96 |
| `tp8c14stk` | 8 | 14 | 1 | 7 | 4.07 |
| `tp4c32ivbqv` | 4 | 32 | 7 | 8 | 4.28 |
| `tp4c32ivpg` | 4 | 32 | 7 | 6 | 3.96 |
| `tp4c32sixpgfuse` | 4 | 32 | 6 | 6 | 3.96 |
| `tp4c32sixbqv` | 4 | 32 | 6 | 8 | 4.28 |
| `tp4c48bqv` | 4 | 48 | 24 | 8 | 4.28 |
| `tp4c48bqvsix` | 4 | 48 | 24 | 6 | 3.96 |
| `tp8c50blkcapstack` | 8 | 50 | 16 | 8 | 4.28 |
| `tp8c56gstack` | 8 | 56 | 16 | 7 | 4.07 |

The `tp4c48blk` candidate tests a longer DSpark block with a matching golden curve. It increases the logits gather capacity to 216 columns for 24 active sequences with nine target positions each. Verify the native acceptance gate independently for each block length.

These configurations test whether keeping fewer requests active during decode can protect P90 interactivity as more clients issue requests. The `tp8c14mem` override allocates a larger fraction of memory to the static pool. At `tp8c15`, prefill deferral can begin with one decoding request. The higher-concurrency TP4 configurations use shorter prefill intervals to give waiting prompts more frequent opportunities to run. Review P90 time to first token and request drain alongside interactivity. A point in this table is a candidate until its own timed and native runs pass validation.

`tp8c24capoff` and `tp8c24capboth` form a matched pair. On `tp8c24capboth`, `tp8c21` and `tp8c24three`, the token-major router GEMV uses BF16 inputs and FP32 reduction. For eligible TP8 launches with one to eight rows, a single kernel combines sigmoid top-8 routing with the existing FP8 activation quantization for FP4 experts. Other shapes use the standard gate path. The server limits active requests independently of AgentX concurrency. A lower limit can improve full-response interactivity while increasing queueing and time to first token. Report time to first token and end-to-end latency alongside throughput and interactivity.

### Test the higher-concurrency points

The two C50 recipes below both limit the active batch to 16. Each uses eight DSpark proposals, a 48-step prefill interval and a minimum decode batch of eight for deferral. Both use the same golden acceptance length of 4.28.

- `tp8c50blkiv` is the scheduler control.
- `tp8c50pgfuse` adds breakable prefill graphs up to 2,560 tokens and two existing prefill fusions. One combines the feed-forward output and normalization operations. The other combines Q/K normalization, RoPE and KV store on eligible eager TP8 passes. Compare the aggregate effect of these three changes with the scheduler control.

`tp8c44blkcappg` and `tp8c50blkcappg` also enable breakable prefill graphs. Their intervals are 56 and 64 steps respectively, with a minimum decode batch of four. A comparison between these two changes both concurrency and the scheduling policy.

Use `tp4c48` and `tp4c48pg` to measure the effect of breakable prefill graphs on four GPUs with 24 active requests. The graph variant enables capture for passes through 2,047 tokens. The corresponding pairs at C52 and C64 are `tp4c52` / `tp4c52pg` and `tp4c64` / `tp4c64pg`. Check cancellations at drain in every run. The output and total throughput constraints both apply to the same job.

The C24 and C32 TP8 points with longer prefill intervals exercise the interactivity trade-off. They can keep decode moving while new prompts wait. Include time to first token alongside throughput. A change in client concurrency can also change the mix of trace lengths, even with the same seed and data.

Run the checks below from the InferenceX root on the packing host. They regenerate the upstream AgentX commands, check each point's golden acceptance length and verify that removing the simulation controls gives the corresponding native environment. They also exercise the reference thresholds. Runtime quality and throughput still require complete jobs on the cluster.

```bash
PYTHONPATH="$PWD/inferencex-e2e" python3.11 -B experimental/ergo_fp4/test_points.py
python3.11 -B experimental/ergo_fp4/test_compare.py
```

### Small-batch decode

Compare `tp8c14mem` and `tp8c14stk` on the same source and dataset. Each uses 14 concurrent clients, one active request, block size 7 and a golden acceptance length of 4.07. The latter selects an SM103 cluster launch for small top-p sampling batches, skips the unused FC2 flag publication for the raw-tail PDL consumer and shards the draft commit projection by output column with an all-gather. The GEMM still uses full-K BF16 inputs and FP32 accumulation. Its scheduling can change floating-point rounding. No model tensor is compressed.

### Sequence-parallel prefill

The points with `SGLANG_ERGO_SP_REPLICATED_SHARED=1` gather the BF16 shared expert weights once before prefill. Each GPU computes its local token rows with the complete weights during sequence-parallel extends. This trades GPU memory for less communication. Account for the extra memory when selecting admission limits. The full-width GEMM can change the summation order.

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
check_env_vars IX RECIPE IX_SHA R BUNDLE POINT_BASE GEN
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
export PYTHONPATH="$IX/inferencex-e2e"
python3.11 -c 'import yaml'
for mode in agentx native; do
    python3.11 -B "$RECIPE/prepare_release.py" "$POINT_BASE" "$mode" "$BUNDLE" \
        "$R/integration/$IX_SHA/client/runtime.sha256" "$R/integration/$IX_SHA/inputs/weka.sha256" "$R/scripts/$GEN"
done
for key in "${POINT_BASE}final" "${POINT_BASE}quality"; do
    (cd "$R/scripts/$GEN/$key" && sha256sum -c --quiet SHA256SUMS && sha256sum SHA256SUMS)
done
```

The packing host needs Python 3.11 with PyYAML (tested with 6.0.2). Review each `reference/$key.json` for the fully resolved rank environment, topology, golden acceptance, template overrides and expected AgentX command. The standalone recipe fingerprint hashes the effective SRT configuration and benchmark environment. The release manifest and build receipts additionally identify source and binary inputs.

## Run and check

Run the [Slurm steps](RUN_ON_SLURM.md) separately for both keys with the corresponding manifest hashes. Each serving host builds both wheels from the supplied source bundle before starting SGLang. Use a fresh server, scratch directory and results directory per point. The front end serves direct HTTP on the head rank. A dedicated client host, when configured, contributes zero serving GPUs.

The timed client uses the [AgentX profile](../../inferencex-e2e/docs/agentx-standalone.md) with an uncapped trace, the default seed and warmup, a 3,600-second warmup grace period and a 3,600-second profiling window. It checks the command against InferenceX replay generation, records the exact invocation and runs the InferenceX scorer. This standalone deployment has no power producer and sets `REQUIRE_POWER=0`. Do not report power efficiency from these runs.

For every point, check the profile phase duration, successful requests, errors, drain cancellations, build receipts and `client/status.json`. Require the official scorer and [native quality gates](quality/QUALITY.md) to pass, including SPEED-Bench, GSM8K and GPQA Diamond when applicable. Verify the two deployments with `quality/compare_runs.py`. Use only the resulting full-hour score files in [the MI355X comparison](COMPARE.md). A single GB300 measurement must meet all three thresholds for each matched reference.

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
