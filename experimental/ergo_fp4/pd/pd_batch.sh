#!/bin/bash
set -eo pipefail
umask 077
export TZ=UTC
[[ $# == 3 && $1 =~ ^(p[48]x[1-9]d[48]x[1-9]|a8x[2-9])c[1-9][0-9]*[a-z]*(final|quality)$ &&
    $2 =~ ^g[1-9][0-9]*$ && $3 =~ ^[0-9a-f]{64}$ ]] || exit 2
export POINT=$1 GEN=$2
pin=$3
cd "$(dirname -- "$0")"
printf '%s  SHA256SUMS\n' "$pin" | sha256sum -c -
for f in check_env.sh pd_batch.sh stage.sh site.sh; do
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
for k in ${!SGLANG_@} ${!AIPERF_@} ${!AGENTX_@} ${!AGENTIC_@} ${!HF_@} ${!ERGO_@} ${!MC_@}; do
    unset "$k"
done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
shape=$(python3 -I -B pd_layout.py check-release "$RELEASE" "$POINT")
read -r N SERVERS ERGO_MODE ERGO_BUILD <<<"$shape"
export SERVERS ERGO_MODE ERGO_BUILD PORT=30000
[[ $SLURM_JOB_NUM_NODES == "$N" && $SLURM_JOB_END_TIME =~ ^[0-9]+$ ]]
case "$ERGO_MODE" in
    agentx) client_script="$RELEASE/pd_client.sh"; required_seconds=3900;;
    native) client_script="$RELEASE/pd_quality.sh"; required_seconds=9500;;
    *) exit 2;;
esac
[[ -f $client_script ]]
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
python3 -I -B pd_layout.py place "$RUN"
listing=$(python3 -I -B -c '
import json, sys
layout = json.load(open(sys.argv[1]))
print(layout["client"], layout["router"]["host"])
for w in layout["workers"]:
    print(w["name"], w["key"], len(w["nodes"]), w["nodes"][0], ",".join(w["nodes"]))
' "$RUN/layout.json")
workers=()
{
    read -r CLIENT ROUTER_HOST
    while read -r name key count head hosts; do
        mkdir -m700 "$RUN/$name"
        cp "reference/$key.json" "$RUN/$name/reference.json"
        tr , '\n' <<<"$hosts" >"$RUN/$name/nodes.txt"
        workers+=("$name $key $count $head $hosts")
    done
} <<<"$listing"
[[ -n $CLIENT && -n $ROUTER_HOST && ${#workers[@]} -ge 2 ]]
mapfile -t nodes <"$RUN/nodes.txt"
server_hosts=$(IFS=,; echo "${nodes[*]:0:SERVERS}")
export MODEL_DIR="$MAIN" DRAFT_DIR="$DRAFT"
event "placement servers=$server_hosts router=$ROUTER_HOST client=$CLIENT"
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
mounts="$R:$R,$W:$W,$W/hf_engine:/hf_hub_cache,$MAIN:$MAIN:ro,$DRAFT:$DRAFT:ro"
container=(--container-image="$W/base.sqsh" --container-name="$JOB_PREFIX-$J" --container-remap-root
    --no-container-mount-home --no-container-entrypoint --container-writable
    --container-mounts="$mounts" --container-workdir="$W/work")
controllers=() client_pid= image_pid= router_pid=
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
    local code=$? ctrl=0 rc pid scratch=0 w
    trap - EXIT TERM INT
    set +e
    event "cleanup_start code=$code"
    if (( ${#controllers[@]} )); then
        for w in "${workers[@]}"; do touch "$RUN/${w%% *}/server.stop"; done
        event server_stop
    fi
    stop_local_step "$client_pid" 0
    stop_local_step "$image_pid" 0
    stop_local_step "$router_pid" 30
    echo "$?" >"$RUN/router.status"
    for pid in "${controllers[@]}"; do
        stop_local_step "$pid" 85
        rc=$?
        echo "$pid $rc" >>"$RUN/controller.status"
        if [[ $rc != 0 ]]; then ctrl=$rc; fi
    done
    if [[ $code == 0 && $ctrl != 0 ]]; then code=91; fi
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
for w in "${workers[@]}"; do
    read -r name key count head hosts <<<"$w"
    launch=("${step[@]}" --nodes="$count" --ntasks="$count" --nodelist="$hosts" --gres=gpu:4
        --cpu-bind=none --mem=920000M "${container[@]}"
        env "POINT=$key" "HEAD=$head" "SERVERS=$count" "WORKER=$name" "PD_RUN=$RUN"
        bash "$RELEASE/pd_server.sh")
    record_cmd "${launch[@]}"
    "${launch[@]}" >"$RUN/$name/controller.log" 2>&1 &
    controllers+=($!)
    event "server_start $name"
done
server_alive() {
    local pid w d
    for pid in "${controllers[@]}"; do kill -0 "$pid" 2>/dev/null || return 1; done
    for w in "${workers[@]}"; do
        d="$RUN/${w%% *}"
        [[ ! -e $d/server.stop ]] || return 1
        compgen -G "$d/server-rank*.failed" >/dev/null && return 1
    done
    if [[ -n $router_pid ]]; then
        kill -0 "$router_pid" 2>/dev/null && [[ ! -e $RUN/router.exit.json ]] || return 1
    fi
    return 0
}
all_ready() {
    local w
    for w in "${workers[@]}"; do [[ -e $RUN/${w%% *}/server.ready ]] || return 1; done
}
start=$SECONDS
until all_ready; do
    server_alive || { event server_failed; exit 21; }
    if (( SECONDS-start > 7200 )); then event readiness_timeout; exit 22; fi
    sleep 3
done
event server_ready
router=("${step[@]}" --nodes=1 --ntasks=1 --nodelist="$ROUTER_HOST" --cpu-bind=none --mem=0
    "${container[@]}" python3 -I -B "$RELEASE/pd_router.py" --run-dir "$RUN")
record_cmd "${router[@]}"
"${router[@]}" >"$RUN/router-step.log" 2>&1 &
router_pid=$!
start=$SECONDS
until [[ -e $RUN/router.ready ]]; do
    server_alive || { event router_failed; exit 21; }
    if (( SECONDS-start > 600 )); then event router_timeout; exit 22; fi
    sleep 3
done
event router_ready
record_cmd python3 -I -B "$RELEASE/pd_smoke.py" --run-dir "$RUN"
python3 -I -B "$RELEASE/pd_smoke.py" --run-dir "$RUN" >"$RUN/smoke.log" 2>&1 || {
    event smoke_failed
    exit 27
}
event smoke_pass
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
