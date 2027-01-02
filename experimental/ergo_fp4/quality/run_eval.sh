#!/usr/bin/env bash
set -eo pipefail
umask 077
if [[ $# != 5 ]]; then
    echo "Usage: run_eval.sh BASE_URL CONCURRENCY IX_ROOT OUTPUT_DIR MODEL_PATH" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
endpoint=$1
conc=$2
ix=$(realpath "$3")
out=$(realpath -m "$4")
model=$(realpath "$5")
source "$ix/benchmarks/check_env.sh"
check_env_vars EVAL_RUNTIME_DIR EVAL_DATA_DIR PREFILL_TP PREFILL_EP DECODE_TP DECODE_EP SPEC_DECODING IS_MULTINODE
check_env_vars RUNNER_TYPE IS_AGENTIC FRAMEWORK PRECISION MODEL_PREFIX EVAL_GPQA_TIMEOUT_S
test -r "$model/config.json"
mkdir -p "$out"
[[ -z $(ls -A "$out") ]] || { echo "Non-empty QA output directory" >&2; exit 2; }
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export HOME="$scratch/home" TMPDIR="$scratch/tmp" HF_HOME="$scratch/hf"
mkdir "$HOME" "$TMPDIR" "$HF_HOME"
unset PYTHONHOME VIRTUAL_ENV HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE HF_MODULES_CACHE
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN TRANSFORMERS_CACHE
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$ix" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MODEL_PATH="$model" MODEL=Amazon-FMR/Ergo MODEL_NAME=Amazon-FMR/Ergo
export OPENAI_API_KEY=EMPTY
(
    cd "$EVAL_RUNTIME_DIR"
    sha256sum -c runtime.tar.sha256
    tar -xf runtime.tar -C "$scratch"
    cp runtime.tar.sha256 "$out/"
)
(
    cd "$EVAL_DATA_DIR"
    sha256sum -c hf_home.tar.sha256
    tar -xf hf_home.tar -C "$HF_HOME"
    cp hf_home.tar.sha256 "$out/"
)
cp "$scratch/"{installed.txt,sources.sha256,python-dir.txt} "$out/"
python_bin="$scratch/python/$(cat "$scratch/python-dir.txt")/bin"
ln -s "$python_bin/python3.12" "$scratch/venv/bin/python"
sed -i "s|^home = .*|home = $python_bin|" "$scratch/venv/pyvenv.cfg"
export PATH="$scratch/venv/bin:$PATH"
cd "$out"
"$scratch/venv/bin/python" -P "$here/ergo_eval.py" "$endpoint" "$conc" 2>&1 | tee eval.log
