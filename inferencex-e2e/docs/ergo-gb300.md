# Amazon Ergo FP4 on GB300 from source

Start with this InferenceX revision and the two sibling repositories below.
Record all three full HEADs. The procedure uses non-editable installs. Reading
a recipe, importing a package or rendering a job does not verify GPU results.

```sh
git clone --branch agentx/ergo-fp4-gb300-source-handoff-0102 --single-branch https://github.com/nv-samcheng/sglang.git
git clone --branch agentx/ergo-fp4-gb300-source-handoff-0102 --single-branch https://github.com/nv-samcheng/sgl-nvidia-mega.git
git -C sglang checkout --detach c4cfeac9a022fd4334797dec8f8088194509a1f9
git -C sgl-nvidia-mega checkout --detach 649d6a7dc30f1a6ecdb099b2e80e86ba31065710
git -C InferenceX submodule update --init inferencex-e2e/utils/srt-slurm
git -C InferenceX submodule status inferencex-e2e/utils/srt-slurm
for repo in sglang sgl-nvidia-mega InferenceX; do git -C "$repo" rev-parse HEAD; git -C "$repo" status --porcelain; done
```

Require unmodified tracked files and NVIDIA/srt-slurm
`ecadb98b869fd2820708ce2f1a3c42ec18a1fa3f`. Never install from a previous run.

## Server provisioning

Use a fresh ARM64 Linux environment with CUDA 13.4.1 development tools,
cuDNN, Python 3.12 development headers and venv, uv, git, curl, a C++20
compiler, CMake, Ninja, pkg-config, rustup, Rust 1.92 and the router's pinned
toolchain. Install the system SDKs up front. On Ubuntu these include
libdw-dev, libelf-dev, libunwind-dev, libboost-dev, libssl-dev,
libcurl4-openssl-dev, libnuma-dev, libibverbs-dev, librdmacm-dev, rdma-core,
ibverbs-providers, libnl-route-3-dev, libprotobuf-dev, libgrpc++-dev,
protobuf-compiler and protobuf-compiler-grpc. Provide numactl, ffmpeg,
libgl1, libsndfile1 and libgomp1. Allow access to the upstream package
indexes, crates, GitHub and the pinned CUTLASS and DeepJIT sources during
provisioning. From the common parent in a fresh shell run the following.

```bash
set -e
python3.12 -m venv server
source server/bin/activate
mkdir wheels
bash sglang/sgl-router/scripts/build.sh "$VIRTUAL_ENV/bin/sgl-router"
uv pip install 'setuptools>=77' 'setuptools-rust>=1.11' 'setuptools-scm>=8' wheel ninja \
  'torch==2.15.0+cu134' --extra-index-url https://download.pytorch.org/whl/cu134 --index-strategy unsafe-best-match
python -m pip wheel --no-build-isolation --no-deps ./sgl-nvidia-mega/ergo_deepgemm ./sgl-nvidia-mega -w wheels
(cd sglang/rust && SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=1.0.0.dev0+ergo.2 \
  python -m pip wheel --no-build-isolation --no-deps ../python -w ../../wheels)
uv pip install --no-deps --default-index https://docs.sglang.ai/whl/cu134/ 'sglang-kernel==0.4.12'
uv pip install --no-deps --default-index https://flashinfer.ai/whl/ 'flashinfer-cubin==0.7.7'
uv pip install --extra-index-url https://download.pytorch.org/whl/cu134 --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu134/ wheels/*.whl 'sglang[ergo]==1.0.0.dev0+ergo.2' 'torch==2.15.0+cu134'
uv pip check
sha256sum wheels/*.whl
FLASHINFER_CUDA_ARCH_LIST=10.3a python -I sgl-nvidia-mega/test_ergo_install.py
python -I -c 'from sglang.srt.presets.ergo import check_install; check_install()'
sgl-router --version
command -v mooncake_master
python -I -m sglang.launch_server --help
deactivate
```

The WEKA loader uses PyArrow 26.0.1 as pinned in the client requirements.
The wheel version and the GPU architecture above are build and inspection
inputs. Serving selects its own defaults. The matching packages are
sgl-nvidia-mega 0.1.0.dev0+ergo.2, sgl-deep-gemm 0.2.9+ergo.1,
Mooncake 0.3.14 and FlashInfer 0.7.7. Provide a writable home for normal
first-use JIT work. Preserve target and draft precision as documented in
`sglang/docs/ergo-gb300.md`.

## Submission host

Use a different shell with Python 3.12, uv, make, wget and dpkg-deb.
Recipe generation works without a running cluster. Site setup is needed
for submission. Supply a runner inventory for the site with
`--runner-config` if its RDMA devices differ from gb300-nv.

```bash
cd InferenceX/inferencex-e2e
uv sync --frozen --no-editable --extra recipes
uv pip install ./utils/srt-slurm
.venv/bin/infx generate --config-key 'ergo-fp4-gb300-sglang*' --output-dir ergo-recipes
make -C utils/srt-slurm setup ARCH=aarch64
```

The setup target writes `utils/srt-slurm/srtslurm.yaml`. Verify that
`srtctl_root` points at this checkout's absolute `utils/srt-slurm` path.
A non-editable srtctl installation needs this configuration even for local
rendering. Without it, srtctl looks for the ARM tools in the Python
installation. Use the generated site file with both commands below.
A site should configure its own account, partition and network settings
before submitting. Keep checkout paths accessible on the compute nodes.
Regenerate scripts at the destination because Slurm embeds local paths.

The scheduler has its own host-side orchestration environment. Its upstream
submodule does not ship a lockfile. Generate that lock once during setup
and record its digest. Keep the outer InferenceX lock unchanged. On an
ARM64 compute-compatible host with the same shared filesystem, run the
following from `inferencex-e2e` before submitting any jobs.

```bash
(
  set -e
  cd utils/srt-slurm
  export UV_PROJECT_ENVIRONMENT="$PWD/.venv-compute"
  bin/uv lock --python 3.12
  sha256sum uv.lock
  bin/uv sync --frozen --python 3.12 --no-dev --no-editable
  bin/uv pip check --python .venv-compute/bin/python
  UV_OFFLINE=1 UV_NO_BUILD=1 UV_PYTHON_DOWNLOADS=never \
    bin/uv sync --frozen --no-editable --python 3.12 --no-dev --check
)
```

Require no changes in the offline check. Keep the provisioned interpreter,
lock and environment available on compute nodes. The submission below
passes the same sync policy to Slurm through the normal job environment.
This applies to the host scheduler. All inference packages and both
benchmark interpreters must already be installed separately.

Read `ergo-recipes/manifest.json` for the five generated filenames.
All server nodes have four GB300s. Only the inference GPUs count toward
the published per-GPU metrics. Record the client placement separately.

| Concurrency | Nodes incl. client | Inference GPUs | Client | Workers and KV |
| ---: | ---: | ---: | --- | --- |
| 1 | 2 | 8 | head | TP8 EP8, GPU |
| 16 | 5 | 16 | dedicated | 2 × TP8 EP8, load-based router and Mooncake DRAM |
| 32 | 5 | 16 | dedicated | 2 × TP8 EP8, load-based router and Mooncake DRAM |
| 96 | 3 | 8 | dedicated | TP8 EP8, HiCache DRAM |
| 192 | 7 | 24 | dedicated | TP8 EP8 prefill, TP16 EP16 attention DP2 decode, HiCache and Mooncake transfer |

For C192 the allocation order is two prefill nodes, four decode nodes and
the client. Keep the Slurm job node list visible to the workers.

## Client provisioning

Provision the complete client tree from this revision of
`InferenceX/inferencex-e2e` at `/infmax-workspace` in the client environment.
Use that working directory for the steps below. The default Python 3.12
interpreter for the client must include the upstream evaluation dependencies.
Keep it isolated from the server interpreter. The AgentX interpreter has
its own requirements and must be provisioned ahead of the run.

```sh
uv venv --python 3.11 .agentx/venv
uv pip install --python .agentx/venv/bin/python -r infx/bench/agentic/requirements.txt
uv pip check --python .agentx/venv/bin/python
cp infx/bench/agentic/requirements.txt .agentx/image-requirements.txt
.agentx/venv/bin/python -m infx.bench agentic --help
python3 -m pip install 'lm-eval[api,hf] @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@b315ef3b05176acc9732bb7fdec116abe1ecc476' 'huggingface-hub>=1.5,<2' 'PyYAML==6.0.3'
python3 -m pip check
python3 -m infx.bench.eval.ergo_chat --help
uv run --no-project --python 3.12 --with datasets --with numpy --with pandas --with tiktoken \
  python -m infx.bench.speedbench --output-dir al_gate_dataset
```

Reserve about 35 GB for preparing the SPEED-Bench prompts. Provide access
through the site's normal credential mechanism to Amazon-FMR/Ergo,
Amazon-FMR/Ergo-dspark, semianalysisai/cc-traces-weka-062126, GSM8K,
SPEED-Bench and gated GPQA Diamond. Verify both model revisions. The draft
is pinned at `dd6ea892381880c614a3b6167efb37ebd6dc781f`.
Record the resolved target snapshot. Missing access blocks validation.

## Standard SRT launch and evidence

The deployment alias `ergo-sglang:gb300-ttft16-v2` represents the above
packages. No prebuilt artifact is distributed here. The Slurm site must
provide its own packaged runtime, Pyxis/Enroot, NVLink, RDMA, compatible
drivers and site account, partition and telemetry settings. Supply the
same resolved site reference in both container fields. From the submission
checkout, render C1 by reading its filename from the generated manifest.

```bash
recipe=ergo-recipes/$(.venv/bin/python -c 'import json; print(next(r["file"] for r in json.load(open("ergo-recipes/manifest.json"))["recipes"] if r["matrix"]["conc"] == [1]))')
site="$PWD/utils/srt-slurm/srtslurm.yaml"
SRTSLURM_CONFIG="$site" .venv/bin/srtctl render -f "$recipe" --to rendered-c1 --no-preflight --yes
UV_NO_EDITABLE=1 UV_FROZEN=1 UV_OFFLINE=1 UV_NO_BUILD=1 UV_PYTHON_DOWNLOADS=never \
  SRTSLURM_CONFIG="$site" .venv/bin/srtctl apply -f "$recipe" --serve-only \
  --set model.container="${IMAGE:?site artifact required}" --set identity.container.image="$IMAGE" \
  --set benchmark.env.IMAGE="$IMAGE"
```

Define IMAGE as the site's artifact reference before submission. A service
start alone is a readiness check. For each fresh service, the native
InferenceX evaluation uses one concurrency per invocation, 1,319 GSM8K
and 396 GPQA Diamond samples plus independent SPEED-Bench acceptance
measurements. The SPEED report stores accepted and offered draft tokens from the server's
per-request speculative details. Use `acceptance_ratio` for that fraction.
The existing `ratio` field compares measured length with the golden length.
Check the separate report even when the job succeeds, as CI treats that gate
as report-only.
For standalone timed replay omit `--serve-only` and keep each recipe's
3,600 seconds and real acceptance. Use the same site reference for both
container fields and the benchmark metadata. Collect the raw
JSONL and aggregate from the persisted job logs. Require complete request
accounting and zero failures and cancellations, including server logs.

The separate CI throughput planner uses golden lengths 4.07 for block 7 and
4.28 for block 8. Compare only runs with the same method. Save per-run
P90 chart and raw tokens/s/user, P90 TTFT, total tokens per dollar,
client placement, cold-start evidence, package origins and checksums.
No source-level check alone certifies numerical quality or throughput.
