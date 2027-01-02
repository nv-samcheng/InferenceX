#!/usr/bin/env bash
set -eo pipefail
umask 077

if [[ $# != 8 ]]; then
    echo "Usage: bash speed.sh IX_ROOT MAIN_MODEL_PATH BASE_URL SPEED_DATASET OUT_DIR BLOCK_SIZE METRICS_URLS CURVE" >&2
    exit 2
fi
ix="$(realpath -e "$1")"
source "$ix/benchmarks/check_env.sh"
model="$(realpath -e "$2")"
base_url="$3"
dataset="$(realpath -e "$4")"
output="$(realpath -m "$5")"
block_size="$6"
# A routed fleet sends requests to BASE_URL and reads counters from every worker.
metrics_urls=$7
curve=$8
check_env_vars VIRTUAL_ENV TMPDIR ix model base_url dataset output block_size metrics_urls curve EVAL_ONLY
[[ $EVAL_ONLY == true ]]

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="$(realpath -e "$VIRTUAL_ENV/..")"
[[ "$(realpath -e "$VIRTUAL_ENV")" == "$runtime/venv" ]]
mkdir -p "$output"
cd "$output"
mask=()
if [[ -v CUDA_VISIBLE_DEVICES && -z $CUDA_VISIBLE_DEVICES ]]; then
    mask+=(CUDA_VISIBLE_DEVICES=)
fi
exec env -i "${mask[@]}" PATH="$runtime/venv/bin:/usr/bin:/bin" HOME="$output" TMPDIR="$TMPDIR" LANG=C.UTF-8 TZ=UTC \
    PYTHONPATH="$ix" PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HOME="$output/hf" \
    AIPERF_RUNTIME_DIR="$runtime" AIPERF_DATASET_MMAP_CACHE_DIR="$output/mmap" \
    AIPERF_SERVER_URL="$base_url" AIPERF_SERVER_METRICS_URLS="$metrics_urls" \
    EVAL_ONLY="$EVAL_ONLY" AL_GATE=true AL_GATE_TIMEOUT_S=1800 AL_GATE_DRAFT_TOKENS="$block_size" \
    AL_GATE_CURVE="$curve" AL_GATE_DATASET="$dataset" AL_GATE_OUTPUT_DIR="$output" RESULT_FILENAME=speed \
    THINKING_MODE=thinking_on MODEL="$model" SERVED_MODEL_NAME=Amazon-FMR/Ergo FRAMEWORK=sglang \
    "$runtime/venv/bin/python" "$here/validate_speed.py"
