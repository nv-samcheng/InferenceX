# Amazon Ergo GB300 deployment

Use the three repositories as sibling directories. Check out this InferenceX
commit and the two source revisions below. The production image contains
the server, router, native kernels, Mooncake services and a separate AgentX
client. Build once on an Arm64 host with BuildKit. Only the build needs
access to the public package indexes, container registries and GitHub.

| Repository | Required revision |
| --- | --- |
| [sglang](https://github.com/nv-samcheng/sglang/commit/394b5341b67d644c1120299ff198e9705fc164a2) | `394b5341b67d644c1120299ff198e9705fc164a2` |
| [sgl-nvidia-mega](https://github.com/nv-samcheng/sgl-nvidia-mega/commit/52cbf7e9a9247c3466576ef78ed48f4daa56aaec) | `52cbf7e9a9247c3466576ef78ed48f4daa56aaec` |
| NVIDIA/srt-slurm | `ecadb98b869fd2820708ce2f1a3c42ec18a1fa3f` via the InferenceX submodule |

```sh
git -C InferenceX submodule update --init inferencex-e2e/utils/srt-slurm
docker buildx build --platform linux/arm64 --build-context mega=./sgl-nvidia-mega --build-context inferencex=./InferenceX -f sglang/docker/Dockerfile.ergo -t ergo-sglang:gb300-ttft16-v1 --load ./sglang
```

The runtime uses CUDA 13.4.1, Torch 2.15.0+cu134, sglang-kernel
0.4.12+cu134, FlashInfer 0.7.7 and its official cubins, Mooncake 0.3.14,
sgl-nvidia-mega 0.1.0.dev0+ergo.1 and sgl-deep-gemm 0.2.9+ergo.1.
The latter builds with the pinned public CUTLASS and DeepJIT revisions
in `ergo_deepgemm/setup.py`. The client uses agentx-harness 1.0.14.
The server selects defaults from its role, capacity and hardware.
See `docs/ergo-gb300.md` in SGLang for the precision contract.

## Prepare the cluster

Use a GB300 NVLink domain with four GPUs per node, CUDA 13.4 compatible
drivers, RDMA, Slurm and Pyxis/Enroot. Provide the image through the cluster
registry or a shared Enroot image. Record the actual published digest with the
results. The local build tag is a deployment default. Supply model and dataset
access through the site's credential mechanism. The model identifiers are
`Amazon-FMR/Ergo` and `Amazon-FMR/Ergo-dspark`. Record the resolved target
snapshot alongside the draft revision in the recipe. AgentX reads
`semianalysisai/cc-traces-weka-062126`. Give processes a writable home for
normal framework JIT compilation. Power collection uses the site's
DCGM exporter and ACPI metrics.

On the submission host, run the following once from the common parent.
Use a Python 3.12 environment, uv, make, wget, dpkg-deb and the usual
srt-slurm prerequisites.

```sh
cd InferenceX/inferencex-e2e
uv sync --frozen
uv pip install -e utils/srt-slurm
make -C utils/srt-slurm setup ARCH=aarch64
.venv/bin/infx generate --config-key 'ergo-fp4-gb300-sglang*' --output-dir ergo-recipes
```

Check the Slurm account, partition, network and container settings in
`utils/srt-slurm/srtslurm.yaml`. Use the inventory for the actual cluster
with `infx generate --runner-config` if the default gb300-nv RDMA device
names differ. The manifest maps each concurrency to one file.

| Client concurrency | Inference GPUs | Server topology | KV tier |
| ---: | ---: | --- | --- |
| 1 | 8 | TP8 EP8 direct, single-request control | GPU |
| 16 | 16 | 2 × TP8 EP8, load-based router | Mooncake DRAM |
| 32 | 16 | 2 × TP8 EP8, load-based router | Mooncake DRAM |
| 96 | 8 | TP8 EP8 direct | HiCache DRAM |
| 192 | 24 | TP8 EP8 prefill, TP16 EP16 attention DP2 decode | HiCache DRAM and Mooncake transfer |

The benchmark reserves one additional client node. The disaggregated
allocation must have the two prefill nodes first, the four decode nodes
next and the optional client last. Keep the Slurm job node list visible
inside the image. Worker request capacity and benchmark concurrency are
separate quantities.

## Launch

From `inferencex-e2e`, select one file from the manifest. For example, use
the single-request control for a service smoke test. Use the cluster's
published image reference in both image fields if the local tag is unavailable.

```sh
recipe=ergo-recipes/ergo-fp4-gb300-sglang-agentic-dspark-4b4ecab102c6.yaml
.venv/bin/srtctl render -f "$recipe" --to rendered-c1 --no-preflight --yes
.venv/bin/srtctl apply -f "$recipe" --serve-only
```

For an immutable registry image append
`--set model.container=IMAGE --set identity.container.image=IMAGE` to the
apply command, replacing IMAGE with the same cluster reference twice.
Confirm the selected preset in every worker log and check model readiness
before admitting traffic. With the same recipe, omit `--serve-only` for
one standalone 3,600-second AgentX replay with native DSPARK verification.
Start a fresh service for each point.

The standalone runs use real acceptance. The standard InferenceX CI
throughput workflow separately plans golden acceptance lengths of 4.07 for
block 7 and 4.28 for block 8. Keep those runs separate from real acceptance
and quality evaluation. No throughput acceptance override is present in
the deployment files. Compare only like-for-like runs, including all
inference GPUs, cache resources, request failures and warmup exclusions.

Before promoting an image, retain its digest, the three source commits,
the resolved weights, a successful cold start for each role, precision and
quality comparisons for target and draft, and complete timed runs with
P90 interactivity, P90 TTFT and total tokens per dollar from each run.
Validate a rebuild from clean checkouts. Host tests and rendered recipes
alone cannot certify these results.
