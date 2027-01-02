# Rebuild the Amazon Ergo server

Start in an empty directory on a networked packing host with Bash, Git, Python 3.12
and `uv` on `PATH`. Use the same prebuilt ARM64 image for the server build and serving.
Set `IX_SHA` to the **full InferenceX commit ID** reported for the run. Use the exact
revisions for SGLang and sgl-nvidia-mega from that checkout's [server pins](server_pins.json).
Compare them with the two reported server commit IDs. Keep all build outputs outside the checkouts.
The commands below fetch the specified commits even when the branch heads have moved.

## Optimized release

These network clone commands require published branches. Verify that each branch is available before using them. A local-only candidate is not reproducible from the forks.

```bash
set -eo pipefail
umask 077
export SRC="$PWD"
[[ $IX_SHA =~ ^[0-9a-f]{40}$ ]]
export IX_SHA
ix_branch=ergo-integrate4-01a2cf81-v1
sglang_branch=ergo-integrate4-01a2cf81-v1
mega_branch=ergo-integrate4-01a2cf81-v1
git clone --depth=1 --no-checkout --single-branch --branch "$ix_branch" \
    https://github.com/nv-samcheng/InferenceX.git InferenceX
export IX="$SRC/InferenceX"
git -C "$IX" fetch --depth=1 origin "$IX_SHA"
git -C "$IX" checkout --detach "$IX_SHA"
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
git -C "$IX" submodule update --init --depth 1 -- inferencex-e2e/utils/srt-slurm
test "$(git -C "$IX/inferencex-e2e/utils/srt-slurm" rev-parse HEAD)" = ecadb98b869fd2820708ce2f1a3c42ec18a1fa3f
test -z "$(git -C "$IX" status --porcelain)"
export UV_PROJECT_ENVIRONMENT="$SRC/ix-env"
uv sync --project "$IX/inferencex-e2e" --locked --extra recipes
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export RECIPE="$IX/experimental/ergo_fp4"
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX_SHA SRC IX RECIPE
for repo in sglang sgl-nvidia-mega; do
    case "$repo" in
        sglang) server_branch=$sglang_branch ;;
        sgl-nvidia-mega) server_branch=$mega_branch ;;
    esac
    sha=$(python -IB -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
        "$RECIPE/server_pins.json" "$repo")
    [[ $sha =~ ^[0-9a-f]{40}$ ]]
    git clone --depth=1 --no-checkout --single-branch --branch "$server_branch" \
        "https://github.com/nv-samcheng/$repo.git" "$SRC/$repo"
    git -C "$SRC/$repo" fetch --depth=1 origin "$sha"
    git -C "$SRC/$repo" checkout --detach "$sha"
    test "$(git -C "$SRC/$repo" rev-parse HEAD)" = "$sha"
done
export BUNDLE="$SRC/artifacts/server-source"
python -IB "$RECIPE/pack_server.py" "$SRC/sglang" "$SRC/sgl-nvidia-mega" "$BUNDLE"
cat "$BUNDLE/manifest.json"
(cd "$IX/inferencex-e2e" && infx generate \
    --config-key ergo-fp4-gb300-sglang-agentic-dspark --output-dir "$SRC/templates")
test -s "$SRC/templates/manifest.json"
```

The SRT submodule is `ecadb98b869fd2820708ce2f1a3c42ec18a1fa3f`.
`infx generate` writes the stock templates. The [release planner](prepare_release.py)
resolves the fleet overrides and writes per-mode effective commands. The packer
fetches CUTLASS `2c85f497547eb441f0fe80bfb0fb2e6f9add1719` and DeepJIT
`3732a3b9a0a2e5126396908a362ba5abdf043b2f` using the pinned Mega header
fetcher. Keep `headers.tar.gz` with the two Git archives and `manifest.json`.
The wheel build validates the uncompressed header archive against Mega's pin.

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
    sha=$(python -IB -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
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
python -IB "$RECIPE/pack_server.py" "$SRC/baseline/sglang" \
    "$SRC/baseline/sgl-nvidia-mega" "$BASELINE_BUNDLE" --baseline
cat "$BASELINE_BUNDLE/manifest.json"
```

Use `$BUNDLE` for optimized points and `$BASELINE_BUNDLE` for stock points in
[release preparation](README.md). Each source bundle contains the tracked packaging
inputs and a manifest with all three Git revisions and both archive SHA-256 values.
Keep this manifest with the [job records](RUN_ON_SLURM.md).


## Build and install offline

Run once **before GPU allocation** on Linux aarch64 inside the [pinned image](README.md).
Use a CPU worker with at least 128 GiB of memory and a fresh container. The image
provides CPython 3.12.16, pip, setuptools, PyTorch 2.15.0+cu134, CUDA 13.4,
GCC 13, FlashInfer 0.7.7, the remaining runtime dependencies and four Rust
extensions. No image build, Rust toolchain or serving-host install is needed.

Mount `BUNDLE` and `IX` read-only and `R` writable at the same absolute paths
inside the image, or transfer the bundle and the pinned `build_server.py` and
`check_env.sh` to equivalent paths and verify their hashes. Set `SOURCE` to
`$BUNDLE` and `DEST` to `$R/integration/$IX_SHA/server`. For an optional
unmodified control use `$BASELINE_BUNDLE` and `$R/integration/$IX_SHA/server-stock`.
Set `W` to an empty writable local directory. `RECIPE` and `IX` refer to the
same checkout as on the packing host.

<!-- begin build-server.sh -->
```bash
#!/usr/bin/env bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE W SOURCE DEST
baseline=$(python3 -IB -c 'import json,sys; print(json.load(open(sys.argv[1]))["baseline"])' \
    "$SOURCE/manifest.json")
case "$baseline" in
    True) unset SGLANG_ENABLE_ERGO_STRICT_RUNTIME ;;
    False) export SGLANG_ENABLE_ERGO_STRICT_RUNTIME=1 ;;
    *) exit 2 ;;
esac
export HOME="$W/home" TMPDIR="$W/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONOPTIMIZE XDG_CACHE_HOME \
    TORCH_EXTENSIONS_DIR SGLANG_CACHE_DIR SGLANG_JIT_CACHE_DIR TRITON_CACHE_DIR \
    CUDA_CACHE_PATH CUTE_DSL_CACHE_DIR SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_BUILD_DIR \
    SGLANG_DG_CACHE_DIR DG_JIT_CACHE_DIR
mkdir "$HOME" "$TMPDIR" "$W/engine"
cd "$W"
python3 -IB "$RECIPE/build_server.py" build "$SOURCE" "$W/build" "$DEST" \
    --rust-root /sgl-workspace/sglang/python/sglang
(cd "$DEST" && sha256sum --strict -c server.sha256 && sha256sum build.json wheels/*.whl)
tar --no-same-owner -xf "$DEST/server.tar" -C "$W/engine"
cmp "$DEST/build.json" "$W/engine/build.json"
"$W/engine/venv/bin/python3" -IB "$RECIPE/build_server.py" verify \
    "$W/engine" "$DEST/preflight.json" --cpu-only
cat "$DEST/preflight.json"
```
<!-- end build-server.sh -->

The builder installs SGLang, Mega and `sgl-deep-gemm` wheels from source
in a private venv and verifies every installed package file against the wheels.
For the optimized server, `konly_sha256` records the digest of the packaged
`sglang/kernels/jit/csrc/attention/trtllm_konly.cu` verified against the Git
archive. This source is a separate JIT specialization, not an edit to FlashInfer.
SGLang's `prebuilt` mode includes the four hash-checked ARM64 Rust modules.
A paths-only `.pth` exposes CUTLASS DSL and the image's dependency directory
after the private packages, without running the image's editable-install hooks.
Build and verification reject extra .pth files and compare the path list to the sealed receipt.
Only the optional stock control uses the image's `/dg` and adds the same four
Rust files at build time. Do not source a relocated activation script; use the
venv's `bin/python3` as in [server.sh](server.sh).

The optimized build and both serving modes set
`SGLANG_ENABLE_ERGO_STRICT_RUNTIME=1` **before importing SGLang**. This
opts out of import-time method replacements in the fork. It is a package
invariant, not a role override. The unmodified control leaves it unset.
Check `runtime_env` in the build, preflight and launch plan, and `build`
in every server-rank record and child attestation. The AgentX and evaluation
clients do not import the serving stack or use this flag.

Before allocating GPUs, verify `plugins` in the optimized `preflight.json`.
`available` must list exactly the installed Mega wheel's `nvidia_megakernel`
(`sgl_nvidia_mega.plugin:register`) and the pinned image's `msa`
(`sglang_msa_mono:register_specs`). The verifier runs SGLang's `load_plugins()`
in strict mode. Both modules must remain unloaded (`imported: []`) and both
`registered` and `patched` must be zero. Require the same result from every
`build-<rank>.json`. Use built-in platform selection: no `sglang.srt.platforms`
entry points and neither `SGLANG_PLUGINS` nor `SGLANG_PLATFORM` set.

Keep the build log, wheels and receipts. Write `preflight.json` beside the
original `server.tar` and `server.sha256`: the CPU verifier rehashes that
archive and compares its build metadata to the extracted runtime. It records
the machine, archive digest, package origins and versions. For optimized
builds it checks the native extension and dispatch policies and runs
`python -IB -m sglang.launch_server --help` in a fresh process, recording
`launch_help_sha256` only after reaching the server argument parser.
Return `build.json`, `server.sha256` and `preflight.json` to the packing
host. These records do not establish GPU imports or rank startup.
The [job](RUN_ON_SLURM.md) checks `server.tar` before
extracting it onto each host. Each rank rechecks package digests, import paths,
versions, the native binding and policies before starting SGLang. Check
`draft_options` in each `build-<rank>.json`: the imported SGLang defaults
for `SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE` and `SGLANG_DSPARK_USE_GREEDY_DRAFT`
must both be false. The launched process must not override either. These
checks do not replace verification of actual dtypes and kernel arithmetic.
The image's
SGLang commit is **not** the deployed revision. Identify deployments by the
three full Git SHAs and receipts, not a version inferred without Git metadata.
CUDA kernels still JIT during startup and warmup.

## Optional arithmetic diagnostics

Use a separate allocation of four GB300 hosts in one NVLink domain, four ranks
per host, with the same verified venv on each host. Run once on each host
with a distinct `SLURM_PROCID` from 0 through 3, the same `HEAD` and two
free ports starting at `PORT`, fresh private `HOME` and `TMPDIR`, the clean
checkouts `SGLANG` and `MEGA`, target snapshot `MAIN` and an empty shared
`RESULTS`. Use the same image, unset the same compiler-cache overrides and
run the GPU import check as in [server.sh](server.sh) before testing.

```bash
set -eo pipefail
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars SLURM_PROCID HEAD PORT SGLANG MEGA MAIN RESULTS VIRTUAL_ENV HOME TMPDIR
[[ $(command -v python3) == "$VIRTUAL_ENV/bin/python3" ]]
export NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1
export SGLANG_ENABLE_ERGO_STRICT_RUNTIME=1
launch=(python3 -IB -m torch.distributed.run --nnodes=4 --nproc-per-node=4
    --node-rank="$SLURM_PROCID" --master-addr="$HEAD" --max-restarts=0)
"${launch[@]}" --master-port="$PORT" --log-dir="$RESULTS/prims-$SLURM_PROCID" \
    --redirects=3 --no-python python3 -IB "$SGLANG/test/manual/kernels/ergo_prims_parity.py"
"${launch[@]}" --master-port="$((PORT+1))" --log-dir="$RESULTS/mega-$SLURM_PROCID" \
    --redirects=3 --no-python python3 -IB "$MEGA/test/kernels/ergo_moe_bits.py" \
    --model "$MAIN" --output "$RESULTS/moe"
```

Retain all per-rank logs, the Prims-TS case records and `moe/` including
`cases.jsonl`, input digests and `summary.json`. Report which kernels, shapes
and rank groups were exercised on identical inputs. These comparisons do
not prove bitwise equality of a complete deployment.
