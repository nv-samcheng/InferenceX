# Prefill/decode disaggregated Ergo FP4

A point `p<P>x<m>d<D>x<n>c<C>` in [points.yaml](points.yaml) runs `m` prefill workers at TP`P` and
`n` decode workers at TP`D` behind one router, with AgentX concurrency `C`. Each role starts from a
standalone template in [../points.yaml](../points.yaml) and lists only its role changes. The
precision recipe is unchanged. The InferenceX recipe builder applies the golden acceptance of the
DSpark block to both roles. `p8x1d8x1c184` is the 16-GPU point measured for the concurrency-64
row. `p8x1d8x1c176` keeps that layout and gives the prefill worker FA4 context attention
(`SGLANG_OPT_ERGO_CTX_FA4=8`), a 120 GB host cache per rank, SWA host ratio 0.04 and static memory
fraction 0.95. `p8x1d8x1c176pol` adds the prefill SWA chunk eviction policy
(`SGLANG_OPT_ERGO_SWA_CHUNK_EVICTION=1`). `p4x1d8x1c64` only illustrates a mixed-TP layout: its
single TP4 prefill worker saturates at concurrency 64, so it is not a release candidate.

Prefill hosts come first and decode hosts follow. The CPU client shares the last decode host,
which runs no head services, or the first prefill host when the decode worker has a single host.
A point can instead set `client: {dedicated: true}`. On OCI-JHB an idle dedicated client host can
trigger the idle-GPU reaper when it holds a quarter or more of the allocated GPUs. The client
checks its host and runs with `CUDA_VISIBLE_DEVICES` empty. The router is `sgl-router` from the
serving image on the first prefill host. It reads each worker's role from `/server_info`. KV
moves over Mooncake on MNNVL. Throughput per GPU counts every prefill and decode GPU. A TP4
prefill with a TP8 decode needs the Ergo direct sender in the pinned SGLang
(`SGLANG_OPT_ERGO_PD_PACK=pack`, no staging buffer). The release tool refuses a point that sets
`SGLANG_OPT_ERGO_PD_PACK`, `SGLANG_OPT_ERGO_CTX_FA4` or `SGLANG_OPT_ERGO_SWA_CHUNK_EVICTION` when
the pinned SGLang does not define it.

## Aggregate pools

A point `a8x<m>c<C>` runs `m` identical TP8 aggregate workers behind the same router, with AgentX
concurrency `C` over the pool. Its `agg` entry names a TP8 template in
[../points.yaml](../points.yaml) and may change only the running-request cap, the decode graph limit
and the prefill-decode interval with its minimum batch. The cap bounds each worker's decode batch;
requests beyond it wait in that worker's queue. Its `router` entry must select the router's stock
session affinity on the `X-Correlation-ID` header, which AgentX sends with every turn of a
conversation. Each conversation then stays on one worker and reuses that worker's radix and host
caches. The router's default routing keeps a conversation on its worker while that worker is
admissible, and a pool sets no admission limit, because a moved conversation would prefill its whole
context again on another worker. The idle timeout outlasts the job. `a8x3c43capfive` runs three
workers of `tp8c24lowbsixwidecolo` at a cap of five running requests, with decode graphs up to five,
for the concurrency-8 row. `a8x3c40capsix` runs the same workers at concurrency 40 with six running
requests and decode graphs up to six, which trades a little interactivity for a shorter first-token
tail. `a8x3c38capsixfa` runs those workers with FA4 context attention (`SGLANG_OPT_ERGO_CTX_FA4=8`)
at concurrency 38, to shorten long prefills.

Workers take consecutive host pairs. The router runs on the first worker's head host and the
client shares the last worker's second host. Throughput per GPU counts every worker GPU. The
official shape lists the workers as `PREFILL_NUM_WORKERS` two-host aggregate workers with no decode
workers, the declared DRAM offload covers every worker rank, and the scored KV capacity comes from
the first worker. A timed pool release keeps the aggregate time limit of 02:15:00; its native
release and every prefill/decode release use 04:00:00.

## Worker references

Every worker rank runs the recipe's [server.sh](../server.sh) and [server.py](../server.py)
unchanged against `reference/<key>-<role>.json`. [pd_layout.py](pd_layout.py) derives that
reference from `reference/<key>.json` with the same role arguments and environment and a recipe
fingerprint over that role. The job derives both again at start and stops on any difference. Each
worker keeps its own build receipts, launch attestation, `server-mode.json` and logs under
`$RUN/<worker>`.

## Prepare and seal the release

Prepare the build inputs and image as in [../README.md](../README.md). Use the same variables.
The block seals two releases of the point: the timed AgentX key `${POINT_BASE}final` and its
native quality key `${POINT_BASE}quality`. It needs Python 3.11 or later as `python3`, with PyYAML.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE IX_SHA R POINT_BASE GEN BUNDLE
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
export PYTHONPATH="$IX/inferencex-e2e"
python3 -c 'import yaml'
site_vars=(R MAIN DRAFT JOB_PREFIX EXPECTED_ACCOUNT EXPECTED_CLUSTER EXPECTED_USER
           EXPECTED_SQSH_SHA MAIN_RECEIPT_SHA DRAFT_RECEIPT_SHA LEASE_PREFIX)
check_env_vars "${site_vars[@]}"
for mode in agentx native; do
    python3 -B "$RECIPE/pd/pd_release.py" "$POINT_BASE" "$mode" "$BUNDLE" \
        "$R/integration/$IX_SHA/client/runtime.sha256" "$R/integration/$IX_SHA/inputs/weka.sha256" \
        "$R/scripts/$GEN"
done
mkdir -p "$R/logs" "$R/runs"
for key in "${POINT_BASE}final" "${POINT_BASE}quality"; do
    (
        cd "$R/scripts/$GEN/$key"
        sha256sum --quiet -c SHA256SUMS
        test -z "$(find . -type l -print -quit)"
        python3 -I -B - "$RECIPE/RUN_ON_SLURM.md" "$key" "$IX_SHA" <<'PY'
import json, sys
from pathlib import Path
doc = Path(sys.argv[1]).read_text()
ref = json.loads(Path("reference", sys.argv[2] + ".json").read_text())
if ref["key"] != sys.argv[2] or ref["infx_revision"] != sys.argv[3]:
    raise ValueError("wrong release or revision")
fence = chr(96) * 3
start = "<!-- begin stage.sh -->\n" + fence + "bash\n"
end = fence + "\n<!-- end stage.sh -->"
if doc.count(start) != 1 or doc.count(end) != 1:
    raise ValueError("stage.sh")
with open("stage.sh", "x") as f:
    f.write(doc.split(start)[1].split(end)[0])
PY
        set -C
        for name in "${site_vars[@]}"; do
            printf 'export %s=%q\n' "$name" "${!name}"
        done > site.sh
        for f in pd_*.sh stage.sh site.sh; do bash -n "$f"; done
        sha256sum stage.sh site.sh >> SHA256SUMS
        sha256sum --quiet -c SHA256SUMS
        printf '%s ' "$key"
        sha256sum SHA256SUMS
    )
done
```

Keep each printed manifest digest as the `PIN` of its key.

## Submit

The allocation has `nodes` hosts from the reference in one NVL72 segment. Use the site's lease
manager with the same arguments where one is required. Keep the time limit of the block:
[pd_layout.py](pd_layout.py) checks it and stops the batch at placement otherwise.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars R POINT GEN PIN EXPECTED_ACCOUNT JOB_PREFIX
release="$R/scripts/$GEN/$POINT"
[[ $POINT =~ ^(p[48]x[1-9]d[48]x[1-9]|a8x[2-9])c[1-9][0-9]*[a-z]*(final|quality)$ ]]
[[ $GEN =~ ^g[1-9][0-9]*$ ]]
LIMIT=$([[ $POINT == a* && $POINT == *final ]] && echo 02:15:00 || echo 04:00:00)
[[ $R =~ ^/[a-zA-Z0-9_./-]+$ && $PIN =~ ^[0-9a-f]{64}$ ]]
(cd "$release" && printf '%s  SHA256SUMS\n' "$PIN" | sha256sum -c - && sha256sum --quiet -c SHA256SUMS)
N=$(python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["nodes"])' \
    "$release/reference/$POINT.json")
[[ $N =~ ^[1-9]$ ]]
sbatch --account="$EXPECTED_ACCOUNT" --partition=batch --qos=normal \
    --job-name="$JOB_PREFIX-$POINT-$GEN" --nodes="$N" --segment="$N" \
    --ntasks-per-node=1 --gres=gpu:4 --mem=0 --time="$LIMIT" --no-requeue \
    --signal=B:TERM@120 --chdir="$R" --output="$R/logs/$POINT-$GEN-%j.log" \
    --wrap="exec bash $release/pd_batch.sh $POINT $GEN $PIN"
```

[pd_batch.sh](pd_batch.sh) follows the aggregate batch script: it checks the allocation,
probes scratch, runs the platform and image stages of `stage.sh`, stages the client, starts each
worker in its own step through [pd_server.sh](pd_server.sh), starts the router once every worker
is ready, sends the [functional check](pd_smoke.py) through the router and then runs the timed
[client](pd_client.py) or, for a native release, the [quality gates](#native-quality-gates).
Commands go to `commands.sh` and phase events to `events.log`.

## Check the run

Set `TIMED_RUN` to the collected run directory. Score it with the official InferenceX scorer
output in `client/`, as for aggregate points.

```bash
set -eo pipefail
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars TIMED_RUN
for f in exit client.status router.status; do test "$(cat "$TIMED_RUN/$f")" = 0; done
awk '$2 != 0 {exit 1}' "$TIMED_RUN/controller.status"
(cd "$TIMED_RUN/client" && sha256sum --quiet -c SHA256SUMS)
python3 -I -B - "$TIMED_RUN" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
layout = json.loads((run / "layout.json").read_text())
for worker in layout["workers"]:
    mode = json.loads((run / worker["name"] / "server-mode.json").read_text())
    if not mode["launch_verified"] or mode["servers"] != len(worker["nodes"]):
        raise ValueError(worker["name"])
    print(worker["name"], worker["tp"], mode["point"], mode["simulation"])
if not json.loads((run / "smoke.json").read_text())["passed"]:
    raise ValueError("functional check")
PY
```

## Native quality gates

A timed point is valid only with a native release of the same point, `${POINT_BASE}quality`,
which the seal block above prepares next to the timed key. Submit it with the block above,
`POINT=${POINT_BASE}quality` and its own `PIN`. The servers run without simulated
acceptance and each worker's `server-mode.json` attests it. After the functional check,
[pd_quality.sh](pd_quality.sh) runs [pd_quality.py](pd_quality.py) on the client host with no
visible GPUs:

- SPEED-Bench: the official `infx.bench al-gate` through the router, scraping every worker's
  `/metrics`. [pd_speed.py](pd_speed.py) computes the acceptance length with the official reader
  and also requires prefill-only `engine_type` labels on prefill workers, no counter resets, one
  request per prompt on each role, decode generation equal to the client's completion tokens and
  no decode retractions. A mislabelled or missing worker would bias the official sum silently.
- GSM8K and GPQA Diamond at the point's concurrency through the router, checked by the recipe's
  `quality.py` with the prefill/decode topology (`tp`/`ep` come from the prefill role).

The verdict is `$RUN/quality/quality.json`, with the client's host, GPU mask and CPU affinity
in `placement-stage.json` and `placement-run.json`. Recompute it from the run directory with
`pd_quality.py audit "$RUN"` in the staged client runtime.
