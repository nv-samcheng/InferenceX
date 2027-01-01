#!/usr/bin/env bash
set -eo pipefail
umask 077
source "$(dirname "$0")/check_env.sh"
check_env_vars W RUN RELEASE POINT HEAD PORT SERVERS SLURM_JOB_ID SLURM_PROCID MODEL_DIR DRAFT_DIR ERGO_MODE ERGO_BUILD
export HOME="$W/engine/home" TMPDIR="$W/engine/tmp" XDG_CACHE_HOME="$W/engine/cache"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/hf_hub_cache PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
unset PYTHONOPTIMIZE PYTHONSTARTUP
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$W/engine/work"
cd "$W/engine/work"
role=agg
if [[ -f "$RELEASE/fleet_server.py" ]]; then
    role=$(python3 -B "$RELEASE/fleet_server.py" role "$RELEASE/reference/$POINT.json" "$SLURM_PROCID")
fi
if [[ "$ERGO_BUILD" == 1 ]]; then
    python3 "$RELEASE/build_server.py" "$RELEASE/server-source" "$W/engine/build" \
        --config "$RELEASE/reference/$POINT.json" --role "$role" \
        >"$RUN/build-$SLURM_PROCID.log" 2>&1
    source "$W/engine/build/env.sh"
    cp "$W/engine/build/build.json" "$RUN/build-$SLURM_PROCID.json"
elif [[ -d "$RELEASE/server-source" || "$ERGO_BUILD" != 0 ]]; then
    echo "ERGO_BUILD=1 required with a server source bundle" >&2
    exit 2
fi
exec python3 -B -u "$RELEASE/server.py" serve --mode "$ERGO_MODE" --config "$RELEASE/reference/$POINT.json" \
    --run-dir "$RUN" --head "$HEAD" --model "$MODEL_DIR" --draft "$DRAFT_DIR" --port "$PORT"
