#!/usr/bin/env bash
set -eo pipefail
umask 077
source "$(dirname "$0")/check_env.sh"
check_env_vars W RUN RELEASE POINT HEAD PORT SERVERS SLURM_JOB_ID SLURM_PROCID MODEL_DIR DRAFT_DIR ERGO_MODE ERGO_BUILD
[[ $ERGO_BUILD == 1 ]]
case "$POINT" in
    *baselinefinal|*baselinequality) unset SGLANG_ENABLE_ERGO_STRICT_RUNTIME ;;
    *) export SGLANG_ENABLE_ERGO_STRICT_RUNTIME=1 ;;
esac
export VIRTUAL_ENV="$W/engine/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
[[ $(command -v python3) == "$VIRTUAL_ENV/bin/python3" ]]
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/hf_hub_cache PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONOPTIMIZE XDG_CACHE_HOME \
    TORCH_EXTENSIONS_DIR SGLANG_CACHE_DIR SGLANG_JIT_CACHE_DIR TRITON_CACHE_DIR \
    CUDA_CACHE_PATH CUTE_DSL_CACHE_DIR SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_BUILD_DIR \
    SGLANG_DG_CACHE_DIR DG_JIT_CACHE_DIR
mkdir "$W/engine"/{work,probe-home,probe-tmp,home,tmp}
cd "$W/engine/work"
report="$RUN/build-$SLURM_PROCID.json"
HOME="$W/engine/probe-home" TMPDIR="$W/engine/probe-tmp" \
    python3 -IB "$RELEASE/build_server.py" verify "$W/engine" "$report" \
    >"$RUN/build-$SLURM_PROCID.log" 2>&1
commits=$(python3 -IB - "$report" <<'PY'
import json, sys
from pathlib import Path
source = json.loads(Path(sys.argv[1]).read_text())["source"]
print(source["sglang"]["commit"], source["sgl-nvidia-mega"]["commit"])
PY
)
read -r SGLANG_BUILD_COMMIT SGL_NVIDIA_MEGA_COMMIT <<< "$commits"
export SGLANG_BUILD_COMMIT SGL_NVIDIA_MEGA_COMMIT
export HOME="$W/engine/home" TMPDIR="$W/engine/tmp"
exec python3 -B -u "$RELEASE/server.py" serve --mode "$ERGO_MODE" --config "$RELEASE/reference/$POINT.json" \
    --run-dir "$RUN" --head "$HEAD" --model "$MODEL_DIR" --draft "$DRAFT_DIR" --port "$PORT"
