# Amazon Ergo FP4 on GB300 NVL72

Rebuild the [three pinned sources](SOURCE_BUILD.md), then [prepare the client and both releases](README.md).
Run each configuration twice, once with a fresh server for a **3,600-second AgentX profile** and once
with another fresh server for [native validation](quality/QUALITY.md). The point name determines client
concurrency. The SRT role determines the number of active requests, tensor and expert parallelism,
and DSpark block size. Keep those settings identical between deployments. The timed server uses the
matching golden curve. The native server removes simulated acceptance.

## Site inputs

These commands assume Bash, GNU coreutils, Python 3, Slurm with Pyxis and a single NVL72 segment.
Use absolute shared paths containing only letters, digits, periods, slashes, underscores and hyphens.
Keep private site settings, receipts, job logs and data outside the repositories.

| Variable | Value |
| --- | --- |
| `IX`, `RECIPE`, `IX_SHA` | Clean InferenceX checkout, `$IX/experimental/ergo_fp4` and its full commit ID |
| `R` | Shared directory owned by the job user. Include `images/base.sqsh`, `images/base.sha256`, `integration/$IX_SHA/{client,inputs,quality}` and `scripts/$GEN`. |
| `POINT_BASE`, `GEN` | Exact key in [points.yaml](points.yaml) or [fleet.yaml](fleet.yaml) and generation such as `g1` |
| `MAIN` | Read-only `Amazon-FMR/Ergo` snapshot `6c3135eb42c8ef2ae46eb693e1a503f57432ff26` |
| `DRAFT` | Read-only `Amazon-FMR/Ergo-dspark` snapshot `dd6ea892381880c614a3b6167efb37ebd6dc781f` |
| `JOB_PREFIX`, `EXPECTED_USER` | Unique job prefix with letters, digits, hyphens and underscores, and the Slurm job owner |
| `EXPECTED_ACCOUNT`, `EXPECTED_CLUSTER` | Authorized Slurm account and cluster name |
| `LEASE_PREFIX` | Required prefix of the Slurm job comment assigned by the site's lease manager. Supply `none` if the site has no lease system. |
| `EXPECTED_SQSH_SHA` | SHA-256 of the imported ARM64 squashfs, recorded at import |
| `MAIN_RECEIPT_SHA`, `DRAFT_RECEIPT_SHA` | SHA-256 of each installer's `README.download.md` with the expected `at revision ...` line. For a different installer, verify the same snapshot revisions and files independently before staging and supply `none` for the missing receipts. |

Use the ARM64 image `lmsysorg/sglang:ergo-optimization-gb300-fab0560@sha256:6abf22b5698bfb1aa7ee56789f548368e3a715be6e3fa67534d960b53e93ecf0`.
[Image import](README.md) selects the ARM64 child manifest. The job checks the local copy of
`base.sqsh` against the recorded file digest. This digest can depend on the importer. Keep the
image and snapshots immutable throughout the comparison.

Record the Enroot version, ARM64 manifest and image configuration digests alongside the
squashfs checksum. Submit from a clean shell and keep a private record of any site-specific
NCCL and SGLang overrides, including inherited settings. Exclude credentials and access tokens.
Compare these settings across jobs before attributing a difference to a source change.
The placement checks below assume OCI-JHB host naming, a single NVL72 block and a
batch allocation of 1.5 to 4 hours under normal QoS, or up to 2 hours under short QoS.
Choose a limit that covers startup, warmup and the full run. A job that reaches its limit fails.
Set `QOS=short` and `TIME_LIMIT=02:00:00` for a short allocation. `EXCLUDE` optionally lists hosts
to avoid. These settings affect placement only.

## Seal the two releases

Use the same private root and generation supplied to `prepare_release.py`. This block extracts the
two command listings below verbatim and records the site inputs in each release. Use a fresh release
directory for each generation. Verify the original manifest before adding site files and keep the
new manifest digest with the submission record. If a separate packing host transfers the release,
verify the manifest digest supplied by that host before unpacking or editing.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE IX_SHA POINT_BASE GEN
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
test -z "$(git -C "$IX" status --porcelain)"
site_vars=(R MAIN DRAFT JOB_PREFIX EXPECTED_ACCOUNT EXPECTED_CLUSTER EXPECTED_USER
           EXPECTED_SQSH_SHA MAIN_RECEIPT_SHA DRAFT_RECEIPT_SHA LEASE_PREFIX)
check_env_vars "${site_vars[@]}"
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
for name in ("batch.sh", "stage.sh"):
    fence = chr(96) * 3
    start = "<!-- begin " + name + " -->\n" + fence + "bash\n"
    end = fence + "\n<!-- end " + name + " -->"
    if doc.count(start) != 1 or doc.count(end) != 1:
        raise ValueError(name)
    with open(name, "x") as f:
        f.write(doc.split(start)[1].split(end)[0])
PY
        set -C
        for name in "${site_vars[@]}"; do
            printf 'export %s=%q\n' "$name" "${!name}"
        done > site.sh
        for f in batch.sh stage.sh site.sh; do bash -n "$f"; done
        sha256sum batch.sh stage.sh site.sh >> SHA256SUMS
        sha256sum --quiet -c SHA256SUMS
        printf '%s ' "$key"
        sha256sum SHA256SUMS
    )
done
```

## Submit one attempt

Choose `POINT` as `${POINT_BASE}final` for AgentX or `${POINT_BASE}quality` for native.
Supply its recorded digest as `PIN`. Each attempt requests exactly `nodes` hosts in one segment.
The leading hosts run SGLang with four GPUs each, including the draft. Single-worker points
use one or two hosts. [Fleet points](FLEET.md) use as many as their workers need. A dedicated
CPU client, where requested by the recipe, runs on one additional host. Keep both allocated and
serving GPU counts. Divide throughput by all GPUs participating in inference.
When `CLIENT` differs from `HEAD`, the timed and native client wrappers set
`CUDA_VISIBLE_DEVICES=` in their clean environments. Verify the empty value in
`client/metadata.json` under `env` for dedicated AgentX clients. Colocated clients
and SGLang retain their existing device visibility.

Run once for each mode on the submission host. Where a site lease manager is required, pass the
same `sbatch` arguments through that manager with the recorded job name and lease comment.
Use the site's authorized submission mechanism. Do not submit both ways.
Keep `exec` in `--wrap` so a batch-shell TERM reaches the process with the cleanup trap.
Preserve `events.log`, `cleanup.log` and `exit` for every attempt. A forced interruption
can leave scratch data behind. Check job-specific cleanup before reusing the hosts.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars R POINT GEN PIN EXPECTED_ACCOUNT JOB_PREFIX
release="$R/scripts/$GEN/$POINT"
[[ $POINT =~ ^(tp[48]|fleet)c[1-9][0-9]*[a-z]*(final|quality)$ && $GEN =~ ^g[1-9][0-9]*$ ]]
[[ $R =~ ^/[a-zA-Z0-9_./-]+$ && $PIN =~ ^[0-9a-f]{64}$ ]]
(cd "$release" && printf '%s  SHA256SUMS\n' "$PIN" | sha256sum -c - && sha256sum --quiet -c SHA256SUMS)
N=$(python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["nodes"])' \
    "$release/reference/$POINT.json")
[[ $N =~ ^[1-9][0-9]?$ ]] && (( N <= 18 ))
sbatch --account="$EXPECTED_ACCOUNT" --partition=batch --qos="${QOS:-normal}" \
    --job-name="$JOB_PREFIX-$POINT-$GEN" --nodes="$N" --segment="$N" \
    --ntasks-per-node=1 --gres=gpu:4 --mem=0 --time="${TIME_LIMIT:-04:00:00}" --no-requeue \
    --signal=B:TERM@120 --chdir="$R" --output="$R/logs/$POINT-$GEN-%j.log" \
    ${EXCLUDE:+--exclude="$EXCLUDE"} \
    --wrap="exec bash $release/batch.sh $POINT $GEN $PIN"
```

The batch script probes all allocated hosts, including a separate CPU client if present.
It selects the first writable node-local directory available on every host. It tests
`/raid/scratch`, then `/raid/tmp`, then `/tmp`. Use independent local disks with sufficient space on
each host. The probe accepts ext-family, XFS and Btrfs filesystems. It records the
eligible paths by rank in `raid.log` and the chosen job directory in `scratch.txt`.
Record this choice for both arms of a controlled comparison. If there is no common
directory the job stops before staging.

On each serving node [server.sh](server.sh) builds and installs both wheels offline in fresh
scratch before starting the server. The client runs directly on the host. The job records the
`srun` arguments in `commands.sh` and the timed client records its exact invocation in
`client/conc_<C>/benchmark_command.txt`. Check the [results](#check-the-run) after both jobs.


Use a fresh scratch directory for every launch. The server sets `XDG_CACHE_HOME` to
`$W/engine/cache` and the wheel build sets `SGLANG_CACHE_DIR` to `$W/engine/build/cache`.
Preserve the build receipts and server logs in `RUN`. A wheel hash identifies the
packaged code. To attribute a change to a generated kernel, capture the generated
code and compiler details separately in a diagnostic job before scratch cleanup.
Check the final `batch_end` event for a successful controller and cleanup, and
check `cleanup.log` for every host. Leave unmarked or mismatched directories alone.

## Commands inside the allocation

<!-- begin batch.sh -->
```bash
#!/bin/bash
set -eo pipefail
umask 077
export TZ=UTC
[[ $# == 3 && $1 =~ ^(tp[48]|fleet)c[1-9][0-9]*[a-z]*(final|quality)$ &&
    $2 =~ ^g[1-9][0-9]*$ && $3 =~ ^[0-9a-f]{64}$ ]] || exit 2
export POINT=$1 GEN=$2
pin=$3
cd "$(dirname -- "$0")"
printf '%s  SHA256SUMS\n' "$pin" | sha256sum -c -
for f in check_env.sh batch.sh stage.sh site.sh; do
    [[ -f $f && ! -L $f ]]
    grep -Fxq "$(sha256sum "$f")" SHA256SUMS
done
sha256sum --quiet -c SHA256SUMS
source ./check_env.sh
source ./site.sh
check_env_vars R MAIN DRAFT JOB_PREFIX EXPECTED_ACCOUNT EXPECTED_CLUSTER EXPECTED_USER \
    EXPECTED_SQSH_SHA MAIN_RECEIPT_SHA DRAFT_RECEIPT_SHA LEASE_PREFIX \
    SLURM_JOB_ID SLURM_JOB_NAME SLURM_JOB_PARTITION SLURM_JOB_NUM_NODES \
    SLURM_JOB_NODELIST SLURM_JOB_END_TIME
export J="$SLURM_JOB_ID"
[[ $J =~ ^[0-9]+$ && $JOB_PREFIX =~ ^[a-zA-Z0-9_-]+$ ]]
for p in "$R" "$MAIN" "$DRAFT"; do
    [[ $p =~ ^/[a-zA-Z0-9_./-]+$ && -d $p ]]
done
export RELEASE="$R/scripts/$GEN/$POINT" RUN="$R/runs/$POINT-$GEN-$J"
[[ $PWD -ef $RELEASE && $(id -un) == "$EXPECTED_USER" && $(stat -c %u "$R") == "$(id -u)" ]]
[[ $SLURM_JOB_NAME == "$JOB_PREFIX-$POINT-$GEN" && $SLURM_JOB_PARTITION == batch ]]
cluster=$SLURM_CLUSTER_NAME
if [[ -z $cluster ]]; then cluster=$(scontrol show config | awk '/^ClusterName/ {print $3}'); fi
[[ $cluster == "$EXPECTED_CLUSTER" ]]
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONOPTIMIZE
for k in ${!SGLANG_@} ${!AIPERF_@} ${!AGENTX_@} ${!AGENTIC_@} ${!HF_@} ${!ERGO_@} ${!MC_@} ${!MOONCAKE_@}; do unset "$k"; done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
layout_args=$(python3 -I -B - "$POINT" <<'PY'
import json, sys
from pathlib import Path
point = sys.argv[1]
with open("reference/" + point + ".json") as f:
    cfg = json.load(f)
gpus, extra = cfg["physical_gpus"], cfg["dedicated_client"]
roles, fleet = cfg["official"]["roles"], cfg["official"].get("ergo_fleet")
if (fleet is not None) != point.startswith("fleet"):
    raise ValueError("point and topology disagree")
if fleet:
    width, hosts, port = gpus, sum(roles[r]["nodes"] * n for r, n in fleet["workers"].items()), 8000
else:
    width, hosts, port = int(point[2]), roles["agg"]["nodes"], 30000
if (cfg["key"] != point or type(gpus) is not int or gpus != width or gpus % 4
        or type(extra) is not bool or cfg["nodes"] != gpus//4 + extra or hosts != gpus//4):
    raise ValueError("configuration and physical GPU count disagree")
if cfg["ergo_build"] != 1 or not Path("build_server.py").is_file():
    raise ValueError("source build required")
source = json.loads(Path("server-source/manifest.json").read_text())
if source["InferenceX"] != cfg["infx_revision"]:
    raise ValueError("InferenceX revision mismatch")
if cfg["client_env"]["DURATION"] != "3600" or cfg["client_env"]["AIPERF_EXPERIMENTAL_FAST"] != "0":
    raise ValueError("expected a full AgentX window")
if not point.endswith({"agentx": "final", "native": "quality"}[cfg["ergo_mode"]]):
    raise ValueError("point and mode disagree")
print(cfg["nodes"], gpus//4, cfg["ergo_mode"], cfg["ergo_build"], port)
PY
)
read -r N SERVERS ERGO_MODE ERGO_BUILD PORT <<<"$layout_args"
export SERVERS ERGO_MODE ERGO_BUILD PORT
[[ $SLURM_JOB_NUM_NODES == "$N" && $SLURM_JOB_END_TIME =~ ^[0-9]+$ ]]
case "$ERGO_MODE" in
    agentx) client_script="$RELEASE/client.sh"; required_seconds=3900;;
    native) client_script="$RELEASE/quality/client_quality.sh"; required_seconds=3000;;
    *) exit 2;;
esac
[[ -f $client_script && -f $RELEASE/server.sh && -f $RELEASE/stage.sh ]]
mkdir -p "$R/runs"
mkdir -m700 "$RUN"
event() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$RUN/events.log"; }
record_cmd() { printf '%q ' "$@" >>"$RUN/commands.sh"; printf '\n' >>"$RUN/commands.sh"; }
event "batch_start $POINT $GEN $J $pin"
printf '%s\n' "$ERGO_MODE" >"$RUN/ergo_mode.txt"
printf '%s\n' "$ERGO_BUILD" >"$RUN/ergo_build.txt"
cp SHA256SUMS "$RUN/"
cp "reference/$POINT.json" "$RUN/reference.json"
scontrol show job -o "$J" >"$RUN/scontrol.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" >"$RUN/nodes.txt"
scontrol show topology >"$RUN/topology.txt"
python3 -I -B - "$N" <<'PY'
from pathlib import Path
import json, os, re, subprocess, sys
p = Path(os.environ["RUN"])
n = int(sys.argv[1])
def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)
def kv(s):
    return dict(t.split("=",1) for t in s.split() if "=" in t)
cfg = json.loads((p/"reference.json").read_text())
k = int(os.environ["SERVERS"])
require(cfg["key"]==os.environ["POINT"] and cfg["nodes"]==n and cfg["physical_gpus"]==4*k and
        cfg["dedicated_client"]==(n>k), "shape")
j = kv((p/"scontrol.txt").read_text())
for field, value in dict(JobId=os.environ["J"], JobName=os.environ["SLURM_JOB_NAME"], JobState="RUNNING",
                         Account=os.environ["EXPECTED_ACCOUNT"], Partition="batch",
                         NumNodes=str(n)).items():
    require(j.get(field)==value, (field,j.get(field),value))
require(j["QOS"] in ("normal","short"), ("QOS",j["QOS"]))
limit=re.fullmatch(r"0?([1-4]):([0-5][0-9]):([0-5][0-9])", j["TimeLimit"])
require(limit and 5400 <= sum(int(x)*m for x,m in zip(limit.groups(),(3600,60,1))) <= 14400, ("TimeLimit",j["TimeLimit"]))
require(j["UserId"].split("(")[0]==os.environ["EXPECTED_USER"], "ownership")
lease = os.environ["LEASE_PREFIX"]
if lease != "none":
    require(j["Comment"].startswith(lease),"ownership")
require(f"gres/gpu={4*n}" in j["AllocTRES"].split(","), "GPU count")
def expand(s):
    return subprocess.check_output(["scontrol","show","hostnames",s],universal_newlines=True).splitlines()
hosts=(p/"nodes.txt").read_text().splitlines()
require(hosts==expand(j["NodeList"]) and len(set(hosts))==len(hosts)==n, "placement")
require(all(re.fullmatch(r"nvl72[a-z0-9]+-T[0-9]+",h) for h in hosts),"unexpected hostname")
blocks=[line for line in (p/"topology.txt").read_text().splitlines()
        if hosts[0].split("-")[0]+"-" in line and "BlockName=" in line and "Nodes=" in line]
valid=[line for line in blocks if set(hosts)<=set(expand(kv(line)["Nodes"]))]
require(len(valid)==1, (hosts,valid))
(p/"domain.txt").write_text(valid[0]+"\n")
layout=dict(hosts=hosts,domain=kv(valid[0]),head=hosts[0],servers=hosts[:k],
            client=hosts[k] if n>k else hosts[0],physical_gpus=4*k,allocated_gpus=4*n)
(p/"layout.json").write_text(json.dumps(layout,indent=2)+"\n")
print(layout)
PY
if [[ -f fleet_server.py ]]; then python3 -B fleet_server.py place "$RUN"; fi
mapfile -t nodes <"$RUN/nodes.txt"
export HEAD="${nodes[0]}" CLIENT="${nodes[0]}"
if (( N > SERVERS )); then CLIENT="${nodes[SERVERS]}"; fi
server_hosts=$(IFS=,; echo "${nodes[*]:0:SERVERS}")
export MODEL_DIR="$MAIN" DRAFT_DIR="$DRAFT"
event "placement servers=$server_hosts client=$CLIENT"
step=(srun --jobid="$J" --overlap --ntasks-per-node=1 --kill-on-bad-exit=1)
all=("${step[@]}" --mem=0 --nodes="$N" --ntasks="$N" --gres=gpu:4)
serve=("${step[@]}" --nodes="$SERVERS" --ntasks="$SERVERS" --nodelist="$server_hosts" --gres=gpu:4)
client=("${step[@]}" --cpu-bind=none --mem=0 --nodes=1 --ntasks=1 --nodelist="$CLIENT")
roots=(/raid/scratch /raid/tmp /tmp)
"${all[@]}" -c1 bash -c '
    for p in "$@"; do
        [[ -d $p && -w $p && -x $p && $(realpath -e "$p") == "$p" ]] || continue
        case "$(stat -f -c %T "$p")" in
            ext2/ext3|ext4|xfs|btrfs) printf "%s %s\n" "$SLURM_PROCID" "$p" ;;
        esac
    done
' scratch-probe "${roots[@]}" >"$RUN/raid.log" 2>"$RUN/raid.err"
prefix=
for p in "${roots[@]}"; do
    for ((i=0; i<N; i++)); do
        grep -Fxq "$i $p" "$RUN/raid.log" || continue 2
    done
    prefix=$p
    break
done
[[ -n $prefix ]] || { event no_common_scratch; exit 25; }
export W="$prefix/$JOB_PREFIX-$J"
echo "$W" >"$RUN/scratch.txt"
controller= client_pid= image_pid=
stop_local_step() {
    local pid=$1 grace=$2 i
    [[ -n $pid ]] || return 0
    for ((i=0; i<grace; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null
        for ((i=0; i<10; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null; fi
    fi
    wait "$pid"
}
cleanup() {
    local code=$? ctrl=0 scratch=0
    trap - EXIT TERM INT
    set +e
    event "cleanup_start code=$code"
    if [[ -n $controller ]]; then
        touch "$RUN/server.stop"
        event server_stop
    fi
    stop_local_step "$client_pid" 0
    stop_local_step "$image_pid" 0
    if [[ -n $controller ]]; then
        stop_local_step "$controller" 110
        ctrl=$?
        echo "$ctrl" >"$RUN/controller.status"
        if [[ $code == 0 && $ctrl != 0 ]]; then code=91; fi
    fi
    timeout -k 5s 60s "${all[@]}" -c1 bash "$RELEASE/stage.sh" clean >"$RUN/cleanup.log" 2>&1
    scratch=$?
    if [[ $code == 0 && $scratch != 0 ]]; then code=92; fi
    event "batch_end exit=$code controller=$ctrl cleanup=$scratch"
    echo "$code" >"$RUN/exit"
    exit "$code"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
record_cmd "${all[@]}" -c2 bash "$RELEASE/stage.sh" platform
"${all[@]}" -c2 bash "$RELEASE/stage.sh" platform
event "platform_pass scratch=$W"
record_cmd "${serve[@]}" --mem=0 -c4 bash "$RELEASE/stage.sh" image
"${serve[@]}" --mem=0 -c4 bash "$RELEASE/stage.sh" image >"$RUN/image-step.log" 2>&1 &
image_pid=$!
record_cmd "${client[@]}" bash "$client_script" stage
"${client[@]}" bash "$client_script" stage >"$RUN/client-stage.log" 2>&1 &
client_pid=$!
event stage_start
while [[ -n $image_pid || -n $client_pid ]]; do
    if [[ -n $image_pid ]] && ! kill -0 "$image_pid" 2>/dev/null; then
        rc=0; wait "$image_pid" || rc=$?
        image_pid=
        event "image_stage_exit $rc"
        [[ $rc == 0 ]] || exit "$rc"
    fi
    if [[ -n $client_pid ]] && ! kill -0 "$client_pid" 2>/dev/null; then
        rc=0; wait "$client_pid" || rc=$?
        client_pid=
        event "client_stage_exit $rc"
        [[ $rc == 0 ]] || exit "$rc"
    fi
    if [[ -n $image_pid || -n $client_pid ]]; then sleep 3; fi
done
mounts="$R:$R,$W:$W,$W/hf_engine:/hf_hub_cache,$MAIN:$MAIN:ro,$DRAFT:$DRAFT:ro"
launch=("${serve[@]}" --cpu-bind=none --mem=920000M --container-image="$W/base.sqsh" --container-remap-root
        --no-container-mount-home --no-container-entrypoint --container-writable
        --container-mounts="$mounts" --container-workdir="$W/work"
        bash "$RELEASE/server.sh")
record_cmd "${launch[@]}"
event server_start
"${launch[@]}" >"$RUN/controller.log" 2>&1 &
controller=$!
server_alive() {
    kill -0 "$controller" 2>/dev/null && [[ ! -e "$RUN/server.stop" &&
        -z $(compgen -G "$RUN/server-rank*.failed") ]]
}
start=$SECONDS
while [[ ! -e $RUN/server.ready ]]; do
    server_alive || { event server_failed; exit 21; }
    if (( SECONDS-start > 7200 )); then event readiness_timeout; exit 22; fi
    sleep 3
done
event server_ready
server_alive || exit 23
if [[ $ERGO_MODE == agentx && $POINT =~ ^(tp[48]|fleet)c([0-9]+) ]]; then
    # Warmup grows with the client count.
    required_seconds=$(( required_seconds + 5 * BASH_REMATCH[2] ))
fi
if (( SLURM_JOB_END_TIME-$(date +%s) < required_seconds )); then event insufficient_time; exit 24; fi
record_cmd "${client[@]}" bash "$client_script" run
event client_start
"${client[@]}" bash "$client_script" run >"$RUN/client-run.log" 2>&1 &
client_pid=$!
while kill -0 "$client_pid" 2>/dev/null; do
    server_alive || { event server_failed_during_client; exit 25; }
    sleep 5
done
rc=0; wait "$client_pid" || rc=$?
client_pid=
echo "$rc" >"$RUN/client.status"
event "client_exit $rc"
server_alive || exit 26
exit "$rc"
```
<!-- end batch.sh -->

## Per-host commands

<!-- begin stage.sh -->
```bash
#!/bin/bash
set -eo pipefail
umask 077
export TZ=UTC
source "$(dirname -- "$0")/check_env.sh"
check_env_vars SLURM_JOB_ID SLURM_JOB_NAME SLURM_PROCID EXPECTED_USER JOB_PREFIX POINT GEN R W \
    RUN MAIN DRAFT SERVERS EXPECTED_SQSH_SHA MAIN_RECEIPT_SHA DRAFT_RECEIPT_SHA
job=$SLURM_JOB_ID
rank=$SLURM_PROCID
host=$(hostname -s)
[[ $job =~ ^[0-9]+$ && $rank =~ ^[0-9]+$ && $(id -un) == "$EXPECTED_USER" ]]
[[ $JOB_PREFIX =~ ^[a-zA-Z0-9_-]+$ && $SLURM_JOB_NAME == "$JOB_PREFIX-$POINT-$GEN" ]]
[[ $RUN == "$R/runs/$POINT-$GEN-$job" && $W =~ ^(/raid/scratch|/raid/tmp|/tmp)/$JOB_PREFIX-$job$ ]]
[[ $(sed -n "$((rank+1))p" "$RUN/nodes.txt") == "$host" ]]
case "$1" in
platform)
    exec >"$RUN/platform-$rank.log" 2>&1
    date -u +%FT%TZ
    echo "job=$job rank=$rank host=$host"
    hostname
    uname -m
    grep -E "^(MemTotal|MemAvailable|SwapTotal):" /proc/meminfo
    echo "SLURM_MEM_PER_NODE=$SLURM_MEM_PER_NODE"
    [[ $(uname -m) == aarch64 ]]
    nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total,uuid --format=csv
    nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader >"$RUN/gpu-$rank.csv"
    awk -F', *' '$1 !~ /GB300$/ || $2!="10.3" {exit 1} END {if (NR!=4) exit 1}' "$RUN/gpu-$rank.csv"
    nvidia-smi --query-compute-apps=pid --format=csv,noheader >"$RUN/compute-pids-$rank.txt"
    if [[ -s "$RUN/compute-pids-$rank.txt" ]]; then echo "GPU occupied, refusing launch"; exit 12; fi
    echo "No compute PIDs"
    nvidia-smi topo -m
    python3 -I -B - <<'PY'
import ctypes
lib = ctypes.CDLL('libcuda.so.1')
count, version = ctypes.c_int(), ctypes.c_int()
for fn, arg in ((lib.cuInit,0), (lib.cuDeviceGetCount,ctypes.byref(count)), (lib.cuDriverGetVersion,ctypes.byref(version))):
    rc = fn(arg)
    if rc:
        raise RuntimeError(f"{fn.__name__} returned {rc}")
print("CUDA driver API version",version.value,"visible GPUs", count.value)
if count.value != 4:
    raise RuntimeError("CUDA visibility")
PY
    [[ $(realpath -e "${W%/*}") == "${W%/*}" ]]
    mkdir -m700 "$W"
    printf '%s' "$job" >"$W/.owner"
    mkdir -m700 "$W"/{hf_engine,work,tmp,cache}
    df -h "$W"
    date -u +%FT%TZ
    ;;
image)
    exec >"$RUN/stage-$rank.log" 2>&1
    date -u +%FT%TZ
    [[ $(cat "$W/.owner") == "$job" && $rank -lt $SERVERS ]]
    echo "$host rank=$rank, main=$MAIN, draft=$DRAFT"
    check_revision() {
        local path=$1 hash=$2 revision=$3
        if [[ $hash != none ]]; then
            [[ $hash =~ ^[0-9a-f]{64}$ ]]
            printf '%s  %s\n' "$hash" "$path/README.download.md" | sha256sum -c -
            grep -F "at revision $revision" "$path/README.download.md"
        fi
    }
    check_revision "$MAIN" "$MAIN_RECEIPT_SHA" 6c3135eb42c8ef2ae46eb693e1a503f57432ff26
    check_revision "$DRAFT" "$DRAFT_RECEIPT_SHA" dd6ea892381880c614a3b6167efb37ebd6dc781f
    [[ -r $MAIN/model.safetensors.index.json && -r $DRAFT/model.safetensors ]]
    cd "$W"
    pin=$EXPECTED_SQSH_SHA
    [[ $pin =~ ^[0-9a-f]{64}$ ]]
    [[ $(cat "$R/images/base.sha256") == "$pin  base.sqsh" ]]
    cp -- "$R/images/base.sqsh" base.sqsh
    chmod 0400 base.sqsh
    sha256sum base.sqsh | tee "$RUN/image-$rank.sha256"
    [[ $(cat "$RUN/image-$rank.sha256") == "$pin  base.sqsh" ]]
    date -u +%FT%TZ
    ;;
clean)
    python3 -I -B - <<'PY'
import os, shutil, socket
from pathlib import Path
p, j = Path(os.environ["W"]), os.environ["SLURM_JOB_ID"]
if (p.name != os.environ["JOB_PREFIX"]+"-"+j or p.parent.as_posix() not in ("/raid/scratch","/raid/tmp","/tmp")
        or p.parent.resolve(strict=True) != p.parent or p.is_symlink()):
    raise RuntimeError("unsafe scratch path")
if p.exists():
    marker = p / ".owner"
    if (not p.is_dir() or p.stat().st_uid != os.getuid() or marker.is_symlink() or not marker.is_file()
            or marker.stat().st_uid != os.getuid() or marker.read_text() != j):
        raise RuntimeError("wrong scratch owner")
    shutil.rmtree(p)
print(socket.gethostname(),p,"removed or absent",not p.exists())
PY
    ;;
*) exit 2;;
esac
```
<!-- end stage.sh -->

## Check the run

Set `TIMED_RUN` and `NATIVE_RUN` to the two collected directories under `$R/runs`.
Require successful Slurm accounting and a clean exit from both controllers and both clients.
Keep `layout.json`, `build-*.json`, `server-rank*.json`, `server-mode.json` and `reference.json`
for each job. Compare the three revisions, archive and package hashes, model snapshots,
parallelism, client concurrency, precision and engine settings across both runs.
Check each rank's graph capture and opt-in kernel messages. For recipes with flat
router GEMV buckets, check when the 64-row variant first loads relative to prefill
graph capture and profiling. Retain any in-window compilation stalls in the score.
For top-p prebuild recipes, verify that the requested plans loaded before serving
and inspect warnings about a fallback. Record initialization time separately.

```bash
set -eo pipefail
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE TIMED_RUN NATIVE_RUN
for d in "$TIMED_RUN" "$NATIVE_RUN"; do
    for f in exit controller.status client.status; do test "$(cat "$d/$f")" = 0; done
done
(cd "$TIMED_RUN/client" && sha256sum --quiet -c SHA256SUMS)
PYTHONPATH="$IX/inferencex-e2e" python3.11 -B "$RECIPE/quality/compare_runs.py" \
    "$TIMED_RUN" "$NATIVE_RUN"
```

Check the [AgentX timer](README.md), official score, successful requests and any errors
or drain cancellations from the raw logs. Separate the 3,600-second send window from
warmup, request drain and scoring time. Reject early exits and incomplete profiles.
Check top-level `error` fields in `profile_export.jsonl` separately for warmup and
profiling. Reconcile both with phase counts and inspect missing outputs even when
the phase log reports zero errors. A cancelled request may have no exported row.
Use the unmodified official score. Require [SPEED-Bench acceptance, GSM8K and applicable GPQA
Diamond](quality/QUALITY.md) on the paired native deployment with no simulation settings.
`qualify.py pair "$TIMED_RUN" "$NATIVE_RUN"` runs these checks together.
Use the [comparison](COMPARE.md) against each MI355X target. Keep raw logs and site files private.
