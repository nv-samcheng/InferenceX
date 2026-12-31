# Rebuild the Amazon Ergo server

Use the three full commit IDs reported with the run. In a new empty directory, set
`IX_SHA` to the InferenceX revision. The lock file in that revision pins the two
server repositories. The example uses HTTPS for read-only access and Python 3.11 on
the packing host.

```bash
set -eo pipefail
export SRC=$PWD
git clone --depth=1 --no-checkout --single-branch --branch ergo-fp4-gb300-20-v3 https://github.com/nv-samcheng/InferenceX.git
git -C InferenceX fetch --depth=1 origin "$IX_SHA"
git -C InferenceX checkout --detach "$IX_SHA"
test "$(git -C InferenceX rev-parse HEAD)" = "$IX_SHA"
export IX="$SRC/InferenceX"
export RECIPE="$IX/experimental/ergo_fp4"
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX_SHA SRC IX RECIPE
for repo in sglang sgl-nvidia-mega; do
    sha=$(python3.11 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
        "$RECIPE/server_pins.json" "$repo")
    git clone --depth=1 --no-checkout --single-branch --branch ergo-fp4-gb300-20-v3 "https://github.com/nv-samcheng/$repo.git"
    git -C "$repo" fetch --depth=1 origin "$sha"
    git -C "$repo" checkout --detach "$sha"
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
done
export BUNDLE="$SRC/artifacts/server-source"
python3.11 "$RECIPE/pack_server.py" "$SRC/sglang" "$SRC/sgl-nvidia-mega" "$BUNDLE"
cat "$BUNDLE/manifest.json"
```

Use the resulting directory in [release preparation](README.md).
Each archive contains only the tracked packaging inputs from its commit.
The server manifest records the Git revisions and archive SHA-256 values.
Keep the release checksum file with the command and job records.

## Per-host build

[The Slurm job](RUN_ON_SLURM.md) runs these commands on **each serving host**
before starting the target and draft. To check a build separately, run the same
commands inside the pinned ARM64 image with a read-only release directory
`RELEASE`, node-local scratch directory `W`, shared output directory `RUN`
and node rank `SLURM_PROCID`. Use a new scratch directory per launch.

```bash
set -eo pipefail
source "$RELEASE/check_env.sh"
check_env_vars W RUN RELEASE SLURM_PROCID
export HOME="$W/engine/home" TMPDIR="$W/engine/tmp" XDG_CACHE_HOME="$W/engine/cache"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/hf_hub_cache PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
unset PYTHONOPTIMIZE PYTHONSTARTUP
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$W/engine/work"
cd "$W/engine/work"
python3 "$RELEASE/build_server.py" "$RELEASE/server-source" "$W/engine/build" \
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
