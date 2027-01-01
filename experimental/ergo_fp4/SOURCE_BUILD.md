# Rebuild the Amazon Ergo server

Start in an empty directory on the packing host with Bash, Git, Python 3.11 or later as `python3`,
and PyYAML.
Set `IX_SHA` to the **full InferenceX commit ID** reported for the run. Use the exact
revisions for SGLang and sgl-nvidia-mega from that checkout's [server pins](server_pins.json).
Compare them with the two reported server commit IDs. Keep all build outputs outside the checkouts.
The commands below fetch the specified commits even when the branch heads have moved.

## Optimized release

```bash
set -eo pipefail
umask 077
export SRC="$PWD"
[[ $IX_SHA =~ ^[0-9a-f]{40}$ ]]
export IX_SHA
branch=ergo-fp4-gb300-25x2
git clone --depth=1 --no-checkout --single-branch --branch "$branch" \
    https://github.com/nv-samcheng/InferenceX.git InferenceX
export IX="$SRC/InferenceX"
git -C "$IX" fetch --depth=1 origin "$IX_SHA"
git -C "$IX" checkout --detach "$IX_SHA"
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
export RECIPE="$IX/experimental/ergo_fp4"
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX_SHA SRC IX RECIPE
for repo in sglang sgl-nvidia-mega; do
    sha=$(python3 -IB -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
        "$RECIPE/server_pins.json" "$repo")
    [[ $sha =~ ^[0-9a-f]{40}$ ]]
    git clone --depth=1 --no-checkout --single-branch --branch "$branch" \
        "https://github.com/nv-samcheng/$repo.git" "$SRC/$repo"
    git -C "$SRC/$repo" fetch --depth=1 origin "$sha"
    git -C "$SRC/$repo" checkout --detach "$sha"
    test "$(git -C "$SRC/$repo" rev-parse HEAD)" = "$sha"
done
export BUNDLE="$SRC/artifacts/server-source"
python3 -B "$RECIPE/pack_server.py" "$SRC/sglang" "$SRC/sgl-nvidia-mega" "$BUNDLE"
cat "$BUNDLE/manifest.json"
```

## Unmodified baseline

Keep the same InferenceX revision, client dependencies, data and hardware platform.
Use separate clean upstream checkouts at the [stock pins](baseline_pins.json). Each
point ending in `baseline` uses these sources and its own SRT settings. Check the
resolved arguments before attributing a difference to any single code change.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX_SHA SRC IX RECIPE
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
mkdir "$SRC/baseline"
for repo in sglang sgl-nvidia-mega; do
    sha=$(python3 -IB -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
        "$RECIPE/baseline_pins.json" "$repo")
    [[ $sha =~ ^[0-9a-f]{40}$ ]]
    stock="$SRC/baseline/$repo"
    git init -q "$stock"
    git -C "$stock" remote add origin "https://github.com/sgl-project/$repo.git"
    git -C "$stock" fetch --depth=1 origin "$sha"
    git -C "$stock" checkout --detach "$sha"
    test "$(git -C "$stock" rev-parse HEAD)" = "$sha"
done
export BASELINE_BUNDLE="$SRC/artifacts/baseline-source"
python3 -B "$RECIPE/pack_server.py" "$SRC/baseline/sglang" \
    "$SRC/baseline/sgl-nvidia-mega" "$BASELINE_BUNDLE" --baseline
cat "$BASELINE_BUNDLE/manifest.json"
```

Use `$BUNDLE` for optimized points and `$BASELINE_BUNDLE` for stock points in
[release preparation](README.md). Each source bundle contains the tracked packaging
inputs and a manifest with all three Git revisions and both archive SHA-256 values.
Keep this manifest with the [job records](RUN_ON_SLURM.md).


## Per-host build

[The Slurm job](RUN_ON_SLURM.md) runs these commands on **each serving host**
before starting the target and draft. To check a build separately, run the same
commands inside the pinned ARM64 image with a read-only release directory
`RELEASE`, node-local scratch directory `W`, shared output directory `RUN`
and node rank `SLURM_PROCID`. Use a new scratch directory per launch.

```bash
set -eo pipefail
source "$RELEASE/check_env.sh"
check_env_vars W RUN RELEASE SLURM_PROCID POINT
export HOME="$W/engine/home" TMPDIR="$W/engine/tmp" XDG_CACHE_HOME="$W/engine/cache"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/hf_hub_cache PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
unset PYTHONOPTIMIZE PYTHONSTARTUP
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$W/engine/work"
cd "$W/engine/work"
python3 "$RELEASE/build_server.py" "$RELEASE/server-source" "$W/engine/build" \
    --config "$RELEASE/reference/$POINT.json" \
    >"$RUN/build-$SLURM_PROCID.log" 2>&1
source "$W/engine/build/env.sh"
cp "$W/engine/build/build.json" "$RUN/build-$SLURM_PROCID.json"
```

The image supplies CPython 3.12, PyTorch, CUDA, DeepGEMM in `/dg`, native dependency
wheels and the unchanged SGLang Rust extensions. Each launch builds the Python and
JIT source distributions as two wheels offline, installs into a new directory and
checks the installed package files against the wheels before adding the Rust
extensions. The `package_files` receipt records file counts and a digest of each
package’s path-to-SHA-256 map. A child interpreter checks the import locations.
The server compiles CUDA JIT
kernels when warming up. Review each `build-*.json` for the source commits, wheel
hashes, Rust extension hashes and the paths of the loaded modules. The package
version reported by the offline build can be `0.0.0` because the archive omits
Git metadata. Identify the deployment by the full revisions and file hashes.

## Grid barrier and eight-chunk combine for intermediate verification batches

Compare tp8c64spgrep with tp8c64spgrepgrid on the same release.
The second sets ERGO_DG_GRID_COMBINE=1 and
SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M_MAX_ROWS=64 in profiling and native
evaluation. The launcher verifies the custom DeepGEMM header digest and the
private JIT cache. The normal client, SGLang and Mega archives are unchanged.

With the existing mask 19, local rows 1 through 16 keep mailbox dispatch.
At 17 through 64 the host drops mailbox bit 16. In the selected broadcast
kernel with flags 3, the header disables the last-arriver optimization.
Eight-chunk combine uses its original grid barrier. The dispatch, main-loop
and epilogue register budgets become 112/40/176 and input scale loads use
EVICT_LAST. The compile-time guard selects MXFP8 × MXFP4 ReLU² per-expert
post-norm, BM64, TP8 E256 top-8, 3840 capacity, 150 SMs, SM100f or SM103.
The compile-time option leaves all other templates unchanged. Raising
the row limit also changes host flag selection on eligible local-output
and small extend launches. The full-server comparison tests the combined
change. Unordered FP32 norm atomics can differ between repetitions.
