#!/usr/bin/env bash
set -eo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../check_env.sh"
check_env_vars R W RUN RELEASE HEAD CLIENT POINT PORT MAIN SLURM_JOB_ID ERGO_MODE
[[ $# == 1 && ( $1 == stage || $1 == run ) && $ERGO_MODE == native ]]
ax="$W/ax"
artifact_root=$(python3 -I -B - "$R" "$RUN/reference.json" <<'PYCLIENT'
import json, re, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[2]).read_text())
rev = cfg["infx_revision"]
if cfg["ergo_build"] not in (0, 1) or not re.fullmatch(r"[0-9a-f]{40}", rev):
    raise ValueError("invalid build or revision")
root = Path(sys.argv[1])
print(root / "integration" / rev if cfg["ergo_build"] else root)
PYCLIENT
)
if [[ $1 == stage ]]; then
    client_root="$artifact_root/client"
    mkdir "$ax" "$RUN/quality"
    mkdir "$ax"/{hf,ix,home,tmp,mmap,work}
    (cd "$artifact_root/quality" && sha256sum --strict -c "$here/QA_SHA256SUMS")
    cp "$here/QA_SHA256SUMS" "$RUN/quality/"
    (cd "$client_root" && sha256sum -c "$RELEASE/client.sha256")
    tar --no-same-owner -C "$ax" -xf "$client_root/runtime.tar"
    tar --no-same-owner -C "$ax/ix" -xzf "$RELEASE/infx-client.tar.gz"
    python_bins=("$ax"/python/cpython-3.11.*/bin/python3.11)
    [[ ${#python_bins[@]} == 1 && -x ${python_bins[0]} ]]
    ln -s "${python_bins[0]}" "$ax/venv/bin/python"
    sed -i "s|^home = .*|home = $(dirname -- "${python_bins[0]}")|" "$ax/venv/pyvenv.cfg"
    cp "$ax/installed.txt" "$RELEASE/client.sha256" "$RUN/quality/"
fi
cd "$ax/work"
mask=()
if [[ $CLIENT != "$HEAD" ]]; then
    mask+=(CUDA_VISIBLE_DEVICES=)
fi
exec env -i "${mask[@]}" HOME="$ax/home" TMPDIR="$ax/tmp" PATH="$ax/venv/bin:/usr/bin:/bin" \
    VIRTUAL_ENV="$ax/venv" PYTHONPATH="$ax/ix" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 TZ=UTC LANG=C.UTF-8 HF_HOME="$ax/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    AIPERF_RUNTIME_DIR="$ax" AIPERF_DATASET_MMAP_CACHE_DIR="$ax/mmap" \
    SLURM_JOB_ID="$SLURM_JOB_ID" POINT="$POINT" MAIN="$MAIN" RUN="$RUN" RELEASE="$RELEASE" \
    BASE_URL="http://$HEAD:$PORT" SPEED_DATASET="$artifact_root/quality/speed/speedbench_coding.jsonl" \
    EVAL_GPQA_TIMEOUT_S=14400 EVAL_RUNTIME_DIR="$artifact_root/quality/eval-r1" EVAL_DATA_DIR="$artifact_root/quality/data" \
    "$ax/venv/bin/python" "$here/quality.py" "$1" "$RUN"
