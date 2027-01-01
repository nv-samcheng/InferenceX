#!/usr/bin/env bash
set -eo pipefail
umask 077
source "$(dirname "$0")/check_env.sh"
mode=$1
check_env_vars mode R W RUN RELEASE HEAD POINT PORT SLURM_JOB_ID MODEL_DIR
[[ $mode == stage || $mode == run || $mode == render ]]
AX=$W/ax
OUT=$RUN/client
if [[ $mode == stage ]]; then
    mkdir "$AX" "$OUT"
    mkdir -p "$AX"/{hf,ix,home,tmp,mmap,work}
    revision=$(python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["infx_revision"])' "$RUN/reference.json")
    [[ $revision =~ ^[0-9a-f]{40}$ ]]
    client_root="$R/integration/$revision/client"
    trace_root="$R/integration/$revision/inputs"
    (cd "$client_root"; sha256sum -c "$RELEASE/client.sha256")
    (cd "$trace_root"; sha256sum -c "$RELEASE/weka.sha256")
    tar --no-same-owner -C "$AX" -xf "$client_root/runtime.tar"
    tar --no-same-owner -C "$AX/ix" -xzf "$RELEASE/infx-client.tar.gz"
    for x in processed resolved; do
        tar --no-same-owner -C "$AX/hf" -xf "$trace_root/weka-$x.tar"
    done
    p=python/cpython-3.11.18-linux-aarch64-gnu/bin
    ln -s "../../$p/python3.11" "$AX/venv/bin/python"
    sed -i "s|^home = .*|home = $AX/$p|" "$AX/venv/pyvenv.cfg"
    cp "$AX/installed.txt" "$OUT/installed.txt"
    cp "$RELEASE/client.sha256" "$OUT/runtime.sha256"
fi
if [[ $mode == render ]]; then
    py=$(command -v python3.11)
else
    py="$AX/venv/bin/python"
fi
cd "$AX/work"
export FRAMEWORK=sglang
source "$AX/ix/benchmarks/runtime_settings.sh"
source "$AX/ix/benchmarks/multi_node/runtime_settings.sh"
clean=(env -i "HOME=$AX/home" "TMPDIR=$AX/tmp" "PATH=$AX/venv/bin:/usr/bin:/bin"
    "PYTHONPATH=$AX/ix" PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1
    "VIRTUAL_ENV=$AX/venv" "AX=$AX" "AIPERF_DATASET_MMAP_CACHE_DIR=$AX/mmap"
    "HF_HOME=$AX/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TZ=UTC LANG=C.UTF-8
    "MODEL_DIR=$MODEL_DIR" "POINT=$POINT" "RUN=$RUN" "RELEASE=$RELEASE" "HEAD=$HEAD" "PORT=$PORT" "SLURM_JOB_ID=$SLURM_JOB_ID")
# The client is CPU-only, on a dedicated host and on the head serving host alike.
clean+=(CUDA_VISIBLE_DEVICES=)
for name in OPENAI_API_KEY EVAL_ENDPOINT_READY_TIMEOUT_SECONDS EVAL_MODEL_STABILIZATION_SECONDS \
    AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID \
    AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS ENABLE_AGENTX_POWER VLLM_ENGINE_READY_TIMEOUT_S \
    SGLANG_TORCH_PROFILER_DIR VLLM_TORCH_PROFILER_DIR; do
    clean+=("$name=${!name}")
done
if [[ $mode == stage ]]; then
    "${clean[@]}" "$py" -I -B -u "$RELEASE/check_weka.py" > "$OUT/weka.json"
    "${clean[@]}" "$AX/venv/bin/agentx" profile --help >/dev/null
fi
rc=0
"${clean[@]}" "$py" "$RELEASE/client.py" "$mode" || rc=$?
if [[ $mode == run ]]; then
    (cd "$OUT"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS)
fi
exit "$rc"
