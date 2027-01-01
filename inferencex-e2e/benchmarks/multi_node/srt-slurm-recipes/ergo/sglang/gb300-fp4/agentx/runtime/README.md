# Amazon Ergo FP4 on GB300 NVL72

Use [review.py](../../../../../../../../../experimental/ergo_fp4/review.py) for the six AgentX deployments. It checks
the [review matrix](../../../../../../../../configs/ergo-fp4-runtime-review.yaml) and both SRT variant files against the serving
configuration, then packages the workers, fleet router, KV services, client
and native evaluations. The production sweep stays unchanged.

| MI355X target | Point | AgentX clients | Serving / reserved GPUs | Worker layout | DSpark block | Decode selection |
| ---: | --- | ---: | ---: | --- | ---: | --- |
| 1 | `fleetc14pausepool` | 14 | 16 / 20 | 2 × TP8 EP8 | 7 | pausepool |
| 4 | `fleetc17slackpool` | 17 | 16 / 20 | 2 × TP8 EP8 | 7 | slackpool |
| 8 | `fleetc42midtail` | 42 | 24 / 28 | 3 × TP8 EP8 | 7 | midtail |
| 16 | `tp8c25gatepause` | 25 | 8 / 8 | TP8 EP8 | 7 | admission gate and decode pausing |
| 32 | `fleetc190widepd` | 190 | 24 / 28 | P TP8 EP8 + D TP16 EP16 attention DP2 | 8 | wide-ep-group |
| 64 | `fleetc196pd` | 196 | 16 / 20 | P TP8 EP8 + D TP8 EP8 | 7 | grid-combine-local |

The target and draft share each serving group. Count all prefill and decode
GPUs in both throughput denominators. Each dedicated CPU client reserves a host
with four GPUs hidden from the client. C25 colocates the client.

## Reproduce from frozen sources

Use a new empty directory. Set `IX_SHA` to the full InferenceX commit ID from
the run. For a first run, resolve the side branch once and record that ID.

```bash
set -eo pipefail
branch=agentx/ergo-fp4-runtime-review-0101
export IX_SHA
IX_SHA=$(git ls-remote --exit-code https://github.com/nv-samcheng/InferenceX.git "refs/heads/$branch" | cut -f1)
printf 'InferenceX %s\n' "$IX_SHA"
```

1. Run the [optimized release commands](../../../../../../../../../experimental/ergo_fp4/SOURCE_BUILD.md#optimized-release)
   in this directory. They fetch the three commits and pack the runtime and
   kernels. The [server pins](../../../../../../../../../experimental/ergo_fp4/server_pins.json) select
   [SGLang 2e3962af](https://github.com/nv-samcheng/sglang/tree/2e3962affd603c66c3b210e71ab1731a1d88fe95)
   and [Mega 0091d446](https://github.com/nv-samcheng/sgl-nvidia-mega/tree/0091d4461c42661100d1badd74f0df782568c87c).
   The ARM64 image provides the base dependencies. The server installs both
   wheels offline. The Mega wheel ships complete CUDA headers selected by
   role and checked against [SHA-256 digests](../../../../../../../../../experimental/ergo_fp4/deepgemm/variants.json).
2. Follow [build inputs](../../../../../../../../../experimental/ergo_fp4/README.md#prepare-the-build-inputs)
   and [native inputs](../../../../../../../../../experimental/ergo_fp4/quality/QUALITY.md#prepare-the-clients)
   on ARM64. Use the exact [image, target and draft revisions](../../../../../../../../../experimental/ergo_fp4/RUN_ON_SLURM.md#site-inputs).
   Keep the packing host's checkout clean. Set `R` to the shared run root.
3. Run the following in the packing shell. The first command renders six JSON
   configurations without using GPUs. The second creates twelve deployment
   bundles for a new generation. Use `--target 32` on either command to select
   only the MI32 target. Use a new output path for every invocation.

```bash
set -eo pipefail
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX IX_SHA RECIPE BUNDLE R SRC
export PYTHONPATH="$IX/inferencex-e2e"
export GEN=g1
python3.11 -B "$RECIPE/review.py" "$SRC/artifacts/resolved"
inputs="$R/integration/$IX_SHA"
python3.11 -B "$RECIPE/review.py" "$R/scripts/$GEN" --prepare \
    "$BUNDLE" "$inputs/client/runtime.sha256" "$inputs/inputs/weka.sha256"
```

4. Set `POINT_BASE` to one table entry. Follow [seal both releases](../../../../../../../../../experimental/ergo_fp4/RUN_ON_SLURM.md#seal-the-two-releases)
   and [submit one attempt](../../../../../../../../../experimental/ergo_fp4/RUN_ON_SLURM.md#submit-one-attempt) for
   each of `${POINT_BASE}final` and `${POINT_BASE}quality` with its own manifest
   digest. The runbook contains the complete batch and per-host commands.
   Repeat for each target. Use a fresh server for every deployment.
5. [Check each run](../../../../../../../../../experimental/ergo_fp4/RUN_ON_SLURM.md#check-the-run), then pair
   the 3,600-second AgentX send window with its native deployment. Verify the
   matching golden AL, SPEED-Bench, GSM8K and GPQA Diamond when applicable
   (client concurrency at least 16). Repeat from new clones of the same three
   SHAs with a fresh run root. Follow [qualification](../../../../../../../../../experimental/ergo_fp4/COMPARE.md#qualification)
   to score the two independent pairs together. Keep the exact source manifest
   and raw evidence with each run. A successful build or render alone does
   not establish benchmark performance.

## Inspect the SRT worker configurations

[Aggregate variants](agg-variants.yaml) and [disaggregated variants](disagg-variants.yaml)
describe the workers before automatic golden acceptance selection. SRT counts
hosts per role and uses a router frontend for multiple workers. The standalone
[fleet implementation](../../../../../../../../../experimental/ergo_fp4/FLEET.md) counts hosts per worker and adds
the measured scheduling policies, KV providers, host substitutions and per-role
JIT selection. The generic generator below is for review only. Launch the
bundles above to reproduce the deployment.

From the InferenceX checkout with Git and uv installed, run

```bash
set -eo pipefail
git submodule update --init --depth 1 inferencex-e2e/utils/srt-slurm
cd inferencex-e2e
uv run --locked --extra recipes infx generate \
    --config-file configs/ergo-fp4-runtime-review.yaml \
    --config-key 'ergo-fp4-gb300-sglang-agentic-dspark-review-*' \
    --output-dir "$SRC/artifacts/srt"
```
