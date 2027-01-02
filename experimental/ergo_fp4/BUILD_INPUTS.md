# ARM64 benchmark inputs

Build once per InferenceX revision, **before reserving GPUs**. The same
archives serve every timed and Native job in that release. Use the pinned,
clean `IX` checkout and `IX_SHA` from [SOURCE_BUILD.md](SOURCE_BUILD.md).
Set `R` to a fresh absolute shared run directory and `TMPDIR` to a
writable absolute scratch directory on the ARM64 worker. These commands need
Linux aarch64, Python 3.11+, Bash, GNU tar, curl, a C compiler, network
access for pinned dependencies and datasets, and about 30 GiB of free
local temporary space. The packing step can run on a different host.

For Ergo, [the direct client requirements](requirements-agentx.txt) combine
the [model-specific harness constraint](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/configs/agentx-harness-versions.yaml#L6)
with the [AgentX dataset requirements](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/infx/bench/agentic/requirements.txt).
Install these alongside [the exact package lock](requirements-client.txt):
AgentX 1.0.15, datasets 5.2.0 and PyArrow 26.0.1. Do not use the fork's
global bootstrap or a prior client archive. Both timed `agentx` and Native
SPEED-Bench `aiperf` use this prebuilt environment. The separate lm-eval
environment has its own [lock](quality/eval-requirements.txt).

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX IX_SHA R
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
test -z "$(git -C "$IX" status --porcelain)"
mkdir -p "$R/build"
cp "$IX/inferencex-e2e/benchmarks/check_env.sh" "$R/build/"
git -C "$IX" archive --format=tar -o "$R/build/inputs.tar" "$IX_SHA" \
    experimental/ergo_fp4 inferencex-e2e/infx inferencex-e2e/benchmarks/check_env.sh
sed -n '/^<!-- begin build-inputs.sh -->$/,/^<!-- end build-inputs.sh -->$/p' \
    "$IX/experimental/ergo_fp4/BUILD_INPUTS.md" | sed '1,2d; /^```$/,$d' > "$R/build/build-inputs.sh"
bash -n "$R/build/build-inputs.sh"
(cd "$R/build" && sha256sum inputs.tar build-inputs.sh check_env.sh > inputs.sha256)
```

If using separate hosts, transfer those four files to the same relative
paths on the ARM64 host and verify the manifest against the packing host.
On a networked ARM64 CPU worker, run:

```bash
set -eo pipefail
cd "$R/build"
sha256sum --strict -c inputs.sha256
source ./check_env.sh
check_env_vars IX_SHA R TMPDIR
export TMPDIR
bash build-inputs.sh "$IX_SHA" "$PWD/inputs.tar" "$R"
```

By default the builder fetches the uncapped, pinned public Weka snapshot.
To use an existing raw snapshot instead, export `WEKA_ARCHIVE` (absolute
path to `weka-resolved.tar`) and `WEKA_DIGEST` (its trusted SHA-256).
Both paths reprocess the original JSONL, verify the 393 sessions and all
four Arrow shards, and produce the same offline trace. No benchmark result
or existing Python environment is an input. Keep the entire output under
`$R/integration/$IX_SHA` read-only during the jobs. Transfer only manifests
and receipts back to the packing host if needed.

<!-- begin build-inputs.sh -->
```bash
#!/usr/bin/env bash
set -eo pipefail
umask 077
source "$(dirname -- "$0")/check_env.sh"
rev=$1
archive=$2
root=$3
check_env_vars rev archive root TMPDIR
[[ $(uname -m) == aarch64 && $rev =~ ^[0-9a-f]{40}$ && $archive = /* && $root = /* && $TMPDIR = /* ]]
python3 -IB - "$archive" "$rev" <<'PY'
import sys
import tarfile

with tarfile.open(sys.argv[1]) as source:
    if source.pax_headers.get("comment") != sys.argv[2]:
        raise ValueError("InferenceX archive revision mismatch")
PY
out="$root/integration/$rev"
mkdir -p "$out"
for name in client inputs quality; do test ! -e "$out/$name"; done
work=$(mktemp -d "$TMPDIR/ergo-inputs.XXXXXXXX")
trap '[[ -d $work && $work == /*/ergo-inputs.???????? ]] && rm -r -- "$work"' EXIT
cd "$work"
export HOME="$work/home" TMPDIR="$work/tmp" LANG=C.UTF-8 TZ=UTC
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_DISABLE_PROGRESS_BARS=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
mkdir "$HOME" "$TMPDIR" artifacts artifacts/{client,inputs,quality}
tar --no-same-owner -xf "$archive"
e2e="$work/inferencex-e2e"
recipe="$work/experimental/ergo_fp4"
q="$recipe/quality"
qa="$work/artifacts/quality"
python3 -IB "$recipe/build_client.py" "$work/client" "$recipe/requirements-agentx.txt"
cmp client/installed.txt "$recipe/requirements-client.txt"
cp client/{runtime.tar,runtime.sha256,installed.txt} artifacts/client/
(
    if [[ -n $WEKA_ARCHIVE || -n $WEKA_DIGEST ]]; then
        check_env_vars WEKA_ARCHIVE WEKA_DIGEST
        [[ $WEKA_ARCHIVE = /* && $WEKA_DIGEST =~ ^[0-9a-f]{64}$ ]]
        printf '%s  %s\n' "$WEKA_DIGEST" "$WEKA_ARCHIVE" | sha256sum --strict -c -
        mkdir -p inputs/hf
        tar --no-same-owner -xf "$WEKA_ARCHIVE" -C inputs/hf
        export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    fi
    HF_HUB_DISABLE_XET=1 client/venv/bin/python -B "$recipe/prepare_data.py" "$work/inputs"
)
cp inputs/{weka-resolved.tar,weka-processed.tar,weka.sha256,weka.json} artifacts/inputs/
bash "$q/build_eval.sh" "$e2e" "$work/lm" "$qa/eval-r1"
cmp lm/installed.txt "$q/eval-requirements.txt"
cp lm/installed.txt "$qa/eval-r1/"
python3 -IB "$q/prepare_data.py" fetch "$work/raw"
lm/venv/bin/python -IB "$q/prepare_data.py" build "$work/raw" "$e2e" "$qa/data" > "$qa/data-receipt.json"
PYTHONPATH="$e2e" lm/venv/bin/python -B "$q/prepare_speed.py" --output-dir "$qa/speed"
(cd "$qa/speed" && echo '94870ae8db8116713b03bc390825bc53a9d24bd9c2f36f29ea5b95ed9ca7640a  speedbench_coding.jsonl' | sha256sum -c -)
(cd "$qa/data" && sha256sum --strict -c hf_home.tar.sha256)
(cd "$qa/eval-r1" && sha256sum --strict -c runtime.tar.sha256)
printf '%s\n' "$rev" > "$qa/InferenceX.txt"
(cd "$qa" && find . -type f ! -name QA_SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > QA_SHA256SUMS)
cp -r artifacts/{client,inputs,quality} "$out/"
(cd "$out/client" && sha256sum --strict -c runtime.sha256)
(cd "$out/inputs" && sha256sum --strict -c weka.sha256)
(cd "$out/quality" && sha256sum --strict -c QA_SHA256SUMS)
cd "$out"
sha256sum client/runtime.sha256 inputs/weka.sha256 inputs/weka.json quality/QA_SHA256SUMS > inputs.sha256
printf 'Verified benchmark inputs at InferenceX %s\n' "$rev"
```
<!-- end build-inputs.sh -->
