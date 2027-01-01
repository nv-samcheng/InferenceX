#!/usr/bin/env bash
set -eo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/check_env.sh"
check_env_vars R W RUN RELEASE POINT MAIN SLURM_JOB_ID ERGO_MODE
[[ $# == 1 && ( $1 == stage || $1 == run ) && $ERGO_MODE == native ]]
revision=$(python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["infx_revision"])' "$RUN/reference.json")
[[ $revision =~ ^[0-9a-f]{40}$ ]]
artifact_root="$R/integration/$revision"
ax="$W/ax"
if [[ $1 == stage ]]; then
    mkdir "$ax" "$RUN/quality"
    mkdir "$ax"/{hf,ix,home,tmp,mmap,work}
    (cd "$artifact_root/client" && sha256sum -c "$RELEASE/client.sha256")
    tar --no-same-owner -C "$ax" -xf "$artifact_root/client/runtime.tar"
    tar --no-same-owner -C "$ax/ix" -xzf "$RELEASE/infx-client.tar.gz"
    python_bins=("$ax"/python/cpython-3.11.*/bin/python3.11)
    [[ ${#python_bins[@]} == 1 && -x ${python_bins[0]} ]]
    ln -s "${python_bins[0]}" "$ax/venv/bin/python"
    sed -i "s|^home = .*|home = $(dirname -- "${python_bins[0]}")|" "$ax/venv/pyvenv.cfg"
    cp "$ax/installed.txt" "$RELEASE/client.sha256" "$RUN/quality/"
fi
cd "$ax/work"
# The client shares a serving host and never uses its GPUs.
exec env -i CUDA_VISIBLE_DEVICES= HOME="$ax/home" TMPDIR="$ax/tmp" PATH="$ax/venv/bin:/usr/bin:/bin" \
    VIRTUAL_ENV="$ax/venv" PYTHONPATH="$ax/ix" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 TZ=UTC LANG=C.UTF-8 HF_HOME="$ax/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    AIPERF_RUNTIME_DIR="$ax" AIPERF_DATASET_MMAP_CACHE_DIR="$ax/mmap" \
    SLURM_JOB_ID="$SLURM_JOB_ID" POINT="$POINT" MAIN="$MAIN" RUN="$RUN" RELEASE="$RELEASE" \
    SPEED_DATASET="$artifact_root/quality/speed/speedbench_coding.jsonl" \
    EVAL_RUNTIME_DIR="$artifact_root/quality/eval-r1" EVAL_DATA_DIR="$artifact_root/quality/data" \
    "$ax/venv/bin/python" "$here/pd_quality.py" "$1" "$RUN"
