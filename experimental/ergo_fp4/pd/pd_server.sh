#!/usr/bin/env bash
set -eo pipefail
umask 077
here=$(dirname "$0")
source "$here/check_env.sh"
check_env_vars PD_RUN WORKER SLURM_PROCID
ip=$(python3 -I -B "$here/pd_layout.py" bind "$PD_RUN/layout.json" "$WORKER" "$SLURM_PROCID")
printf '%s %s\n' "$(hostname -s)" "$ip" >"$PD_RUN/$WORKER/transfer-$SLURM_PROCID.txt"
export MC_TCP_BIND_ADDRESS=$ip RUN="$PD_RUN/$WORKER"
exec bash "$here/server.sh"
