# Amazon Ergo FP4 on GB300 NVL72

Use the [release instructions](README.md) to stage a clean three-revision build. Run the same point twice, once with `ergo_mode=agentx` for the official 3,600-second AgentX window and once with `ergo_mode=native` for quality. Each gets a distinct release key and a new server. Keep `ergo_build=1` for both. The server derives launch flags from the SRT role and removes simulated acceptance settings in native mode.

## Inputs

Use Bash inside a finite Slurm job with Pyxis and one NVL72 segment. For `N` use the release JSON field `nodes`, including the dedicated client when requested. Use a single job per attempt. The job options below assume the site account, partition and job name are supplied by the scheduler owner.

```text
--nodes=N --segment=N --ntasks-per-node=1 --gres=gpu:4 --mem=0
--qos=normal --time=04:00:00 --no-requeue --signal=B:TERM@120
```

Export these values into the job. Use absolute paths without spaces, commas or colons.

| Variable | Value |
| --- | --- |
| `R` | Shared root with `images/base.sqsh` and `images/base.sha256`, runtime at `integration/<InferenceX SHA>/client`, inputs, native quality data, and staged releases |
| `POINT`, `GEN` | Use the exact key returned by `prepare_release.py`, `${POINT_BASE}final` for AgentX or `${POINT_BASE}quality` for native. Pass the generation directory name, such as `g1`. The reference file is `$R/scripts/$GEN/$POINT/reference/$POINT.json`. |
| `PIN` | SHA-256 of that release's `SHA256SUMS` before transfer |
| `MAIN` | Read-only `Amazon-FMR/Ergo` snapshot `6c3135eb42c8ef2ae46eb693e1a503f57432ff26` |
| `DRAFT` | Read-only `Amazon-FMR/Ergo-dspark` snapshot `dd6ea892381880c614a3b6167efb37ebd6dc781f` |

The ARM64 base image is `lmsysorg/sglang:ergo-optimization-gb300-fab0560@sha256:6abf22b5698bfb1aa7ee56789f548368e3a715be6e3fa67534d960b53e93ecf0`. Record `sha256sum base.sqsh > base.sha256` inside `$R/images` at import. The container receives this image and both model snapshots. The client runs directly on the host. Only the serving GPUs contribute to throughput.

## Job steps

The commands below are for an existing allocation. The absolute paths and job name depend on the site. The native and timed clients stage their own pinned inputs in parallel with the image copy. The per-host checks use a temporary helper stored in the run directory. Preserve that directory with the recorded command arguments. The local model installer must verify the pinned snapshots before the job. The image checksum is the one recorded when importing the ARM64 child manifest in [README.md](README.md).

Run this block inside the job on the shared filesystem. It verifies placement and image checksums, stages the client, starts one service process on each serving node and stops the service after the client exits. The service shim runs `python3 "$RELEASE/build_server.py" "$RELEASE/server-source" "$W/engine/build"` inside the container on each serving node, sources `$W/engine/build/env.sh` and starts `server.py serve`.

```bash
set -eo pipefail
umask 077
export TZ=UTC
export RELEASE="$R/scripts/$GEN/$POINT"
cd "$RELEASE"
source ./check_env.sh
check_env_vars R GEN POINT PIN MAIN DRAFT SLURM_JOB_ID SLURM_JOB_NUM_NODES \
    SLURM_JOB_NODELIST SLURM_JOB_END_TIME
[[ $POINT =~ ^tp[48]c[1-9][a-z0-9]*$ && $GEN =~ ^g[1-9][0-9]*$ ]]
[[ $SLURM_JOB_ID =~ ^[0-9]+$ && $PIN =~ ^[a-f0-9]{64}$ ]]
printf '%s  SHA256SUMS\n' "$PIN" | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONOPTIMIZE
for k in ${!SGLANG_@} ${!AIPERF_@} ${!AGENTX_@} ${!AGENTIC_@} ${!HF_@} ${!ERGO_@}; do unset "$k"; done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export J="$SLURM_JOB_ID" N="$SLURM_JOB_NUM_NODES" PORT=30000
export RUN="$R/runs/$POINT-$GEN-$J"
mkdir -p "$R/runs"
mkdir -m700 "$RUN"
cp SHA256SUMS "$RUN/"
cp "reference/$POINT.json" "$RUN/reference.json"
scontrol show job -o "$J" >"$RUN/scontrol.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" >"$RUN/nodes.txt"
scontrol show topology >"$RUN/topology.txt"
layout=$(python3 -I -B - <<'PY'
import json, os, subprocess
from pathlib import Path
run = Path(os.environ["RUN"])
cfg = json.loads((run / "reference.json").read_text())
source = json.loads(Path("server-source/manifest.json").read_text())
hosts = (run / "nodes.txt").read_text().splitlines()
k = cfg["official"]["roles"]["agg"]["nodes"]
if not (cfg["key"] == os.environ["POINT"] and cfg["ergo_build"] == 1
        and source["InferenceX"] == cfg["infx_revision"]
        and cfg["physical_gpus"] == 4*k == int(cfg["key"][2])
        and cfg["nodes"] == int(os.environ["N"]) == len(set(hosts)) == len(hosts)
        and len(hosts) == k + int(cfg["dedicated_client"])):
    raise ValueError("point, placement or revision mismatch")
for line in (run / "topology.txt").read_text().splitlines():
    row = dict(x.split("=", 1) for x in line.split() if "=" in x)
    if "BlockName" in row and hosts[0].split("-")[0] + "-" in row.get("Nodes", ""):
        members = subprocess.check_output(["scontrol", "show", "hostnames", row["Nodes"]])
        if set(hosts) <= set(members.decode().split()):
            break
else:
    raise ValueError("expected one base block")
(run / "domain.txt").write_text(line + "\n")
(run / "layout.json").write_text(json.dumps(dict(
    hosts=hosts, domain=row, head=hosts[0], servers=hosts[:k],
    client=hosts[k] if len(hosts) > k else hosts[0],
    physical_gpus=4*k, allocated_gpus=4*len(hosts)), indent=2) + "\n")
print(k, cfg["ergo_mode"])
PY
)
read -r SERVERS ERGO_MODE <<<"$layout"
export SERVERS ERGO_MODE ERGO_BUILD=1
case "$ERGO_MODE" in
  agentx) client_script="$RELEASE/client.sh"; required_seconds=3900;;
  native) client_script="$RELEASE/quality/client_quality.sh"; required_seconds=9500;;
  *) exit 2;;
esac
event() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$RUN/events.log"; }
record_cmd() { printf '%q ' "$@" >>"$RUN/commands.sh"; printf '\n' >>"$RUN/commands.sh"; }
event "batch_start $POINT $GEN $J $PIN"
printf '%s\n' "$ERGO_MODE" >"$RUN/ergo_mode.txt"
printf '%s\n' "$ERGO_BUILD" >"$RUN/ergo_build.txt"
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
prefix=/raid/tmp
if ! "${all[@]}" -c1 bash -c 'test -d /raid/tmp && test -w /raid/tmp' >"$RUN/raid.log" 2>&1; then
    prefix=/tmp
fi
export W="$prefix/ergo-$J"
echo "$W" >"$RUN/scratch.txt"
cat >"$RUN/stage.sh" <<'HOST'
set -eo pipefail
umask 077
source "$RELEASE/check_env.sh"
check_env_vars R W RUN RELEASE POINT GEN SERVERS MAIN DRAFT SLURM_JOB_ID SLURM_PROCID
export TZ=UTC
job=$SLURM_JOB_ID
rank=$SLURM_PROCID
host=$(hostname -s)
[[ $job =~ ^[0-9]+$ && $rank =~ ^[0-9]+$ ]]
[[ $RUN == "$R/runs/$POINT-$GEN-$job" && $W =~ ^(/raid)?/tmp/ergo-$job$ ]]
[[ $(sed -n "$((rank+1))p" "$RUN/nodes.txt") == "$host" ]]
case "$1" in
platform)
    exec >"$RUN/platform-$rank.log" 2>&1
    date -u +%FT%TZ
    echo "job=$job rank=$rank host=$host"
    hostname
    uname -m
    grep -E "^(MemTotal|MemAvailable|SwapTotal):" /proc/meminfo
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
    [[ -r $MAIN/model.safetensors.index.json && -r $DRAFT/model.safetensors ]]
    cd "$W"
    cp -- "$R/images/base.sqsh" base.sqsh
    chmod 0400 base.sqsh
    sha256sum base.sqsh | tee "$RUN/image-$rank.sha256"
    cmp "$RUN/image-$rank.sha256" "$R/images/base.sha256"
    date -u +%FT%TZ
    ;;
clean)
    python3 -I -B - <<'PY'
import os, shutil, socket
from pathlib import Path
p, j = Path(os.environ["W"]), os.environ["SLURM_JOB_ID"]
if p.name != "ergo-"+j or p.parent.as_posix() not in ("/tmp","/raid/tmp") or p.is_symlink():
    raise RuntimeError("unsafe scratch path")
if p.exists():
    if p.stat().st_uid != os.getuid() or (p/".owner").read_text()!=j:
        raise RuntimeError("wrong scratch owner")
    shutil.rmtree(p)
print(socket.gethostname(),p,"removed or absent",not p.exists())
PY
    ;;
*) exit 2;;
esac
HOST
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
        stop_local_step "$controller" 85
        ctrl=$?
        echo "$ctrl" >"$RUN/controller.status"
        if [[ $code == 0 && $ctrl != 0 ]]; then code=91; fi
    fi
    timeout -k 5s 60s "${all[@]}" -c1 bash "$RUN/stage.sh" clean >"$RUN/cleanup.log" 2>&1
    scratch=$?
    if [[ $code == 0 && $scratch != 0 ]]; then code=92; fi
    event "batch_end exit=$code controller=$ctrl cleanup=$scratch"
    echo "$code" >"$RUN/exit"
    exit "$code"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
record_cmd "${all[@]}" -c2 bash "$RUN/stage.sh" platform
"${all[@]}" -c2 bash "$RUN/stage.sh" platform
event "platform_pass scratch=$W"
record_cmd "${serve[@]}" --mem=0 -c4 bash "$RUN/stage.sh" image
"${serve[@]}" --mem=0 -c4 bash "$RUN/stage.sh" image >"$RUN/image-step.log" 2>&1 &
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
        ! -e "$RUN/server-rank0.failed" && ! -e "$RUN/server-rank1.failed" ]]
}
start=$SECONDS
while [[ ! -e $RUN/server.ready ]]; do
    server_alive || { event server_failed; exit 21; }
    if (( SECONDS-start > 7200 )); then event readiness_timeout; exit 22; fi
    sleep 3
done
event server_ready
server_alive || exit 23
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

## Check the run

Require successful Slurm accounting and `$RUN/exit` equal to zero. Keep every `build-*.json`, `server-rank*.json` and `server-mode.json`. Compare the three source revisions, per-rank import paths, model revisions, TP, EP, DSpark block, precision and client concurrency across both jobs. For AgentX retain `client/status.json`, `client/score.log`, the score JSON and the raw profile. For native require empty simulation settings, a passing `quality/quality.json`, SPEED-Bench acceptance, GSM8K and GPQA Diamond at evaluation concurrency 16 or above. An early server exit or a shortened profile invalidates the run. After both runs, copy the scoring outputs to the analysis host for the [comparison](COMPARE.md). Keep raw logs private.
