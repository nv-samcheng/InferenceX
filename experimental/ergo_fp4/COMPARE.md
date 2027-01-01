# Compare Ergo FP4 AgentX scores with MI355X

Run from the InferenceX checkout using Python 3.11. Set `SCORES` to a directory of official InferenceX `*_concN.json` aggregates and `BASE` to one unmodified SGLang aggregate per MI355X concurrency. Keep pilot scores in a separate directory.

```bash
controls=()
for file in "${BASE:?}"/*_conc*.json
do
    controls+=(--baseline "$file")
done
python3.11 -B experimental/ergo_fp4/compare.py "${controls[@]}" --require-all --uplift-percent 50 "${SCORES:?}"/*_conc*.json > "$SCORES/comparison.json"
```

Omit the baseline arguments for a numerical comparison against MI355X alone. Every run is compared with all six MI355X targets. Repeat `--target N` to restrict the comparison. If baselines are supplied, each must be an unmodified run at one MI355X concurrency, unique at that concurrency, and together they must cover every compared target. Each run includes its score SHA-256, client concurrency, GPU count and parallelism. Under `targets`, each MI355X row has four checks per level and improvements against that row and its stock control. Positive improvement means higher rates or lower TTFT. Exact decimals are JSON strings.

The `levels` table reports **independent coverage out of six**. Multiple successes for one target count once per level, and one run may cover several targets. `best_per_target` names the run with the highest level and then the largest minimum proportional headroom over that level's four gates. It is a reporting aid. `--uplift-percent` selects 0 (default), 30 or 50 for the top-level `uncovered` field and `--require-all` exit status. Incomplete coverage with that flag exits 1 after writing the report.

## What counts as a numerical match

One GB300 run must meet all four conditions of an MI355X row. The run may use a different client concurrency and a different parallelism configuration. No metric is transferred between runs. The per-GPU denominator must include all GPUs serving the run, including any dedicated draft, prefill or decode GPUs. The script checks reported role counts and the independently rounded total and per-GPU fields. The AgentX scorer in this checkout divides both rates by the sum of prefill and decode GPUs. The public dashboard divides the output rate of disaggregated rows by decode GPUs only, so a score carrying that convention is rejected. Confirm the reported counts against the deployment separately.

## Selected deployments

These experiments were catalogued before the first deployment of this revision. A target may list several candidates, and only some of them need to be deployed. Points whose names end in `ctl` turn off a tail-budget scheduling policy for a controlled comparison. An entry in this table makes no performance claim.

| MI355X target | Clients | Point | Layout | Serving GPUs | Reserved GPUs | DSpark block | Golden AL |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 14 | `fleetc14pausepool` | 2x agg TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 1 | 15 | `fleetc15pausepool` | 2x agg TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 4 | 7 | `tp8c7lowc` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 4 | 8 | `tp8c8lowc` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 4 | 8 | `tp8c8lowcctl` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 4 | 16 | `fleetc16poolctl` | 2x agg TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 4 | 16 | `fleetc16slackpool` | 2x agg TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 4 | 17 | `fleetc17slackpool` | 2x agg TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 8 | 15 | `tp8c15lowc` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 8 | 15 | `tp8c15lowcctl` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 8 | 42 | `fleetc42midtail` | 3x agg TP8 EP8 | 24 | 28 | 7 | 4.07 |
| 8 | 42 | `fleetc42poolctl` | 3x agg TP8 EP8 | 24 | 28 | 7 | 4.07 |
| 8 | 44 | `fleetc44midtail` | 3x agg TP8 EP8 | 24 | 28 | 7 | 4.07 |
| 8 | 68 | `fleetc68widepd` | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 7 | 4.07 |
| 8 | 76 | `fleetc76widepd` | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 7 | 4.07 |
| 16 | 24 | `tp8c24sparse` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 16 | 24 | `tp8c24sparseoff` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 16 | 25 | `tp8c25ctl` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 16 | 25 | `tp8c25gatepause` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 16 | 26 | `tp8c26gatepause` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 16 | 26 | `tp8c26gatepausex` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 16 | 27 | `tp8c27sparse` | TP8 EP8 | 8 | 8 | 7 | 4.07 |
| 16 | 47 | `fleetc47midtail` | 2x agg TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 16 | 47 | `fleetc47poolctl` | 2x agg TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 16 | 102 | `fleetc102pdpause` | 1x prefill TP8 EP8 + 3x decode TP8 EP8 | 32 | 36 | 7 | 4.07 |
| 16 | 160 | `fleetc160widepd` | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 7 | 4.07 |
| 16 | 170 | `fleetc170widepdpause` | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 7 | 4.07 |
| 32 | 49 | `tp8c49hybrid` | TP8 EP8 | 8 | 12 | 7 | 4.07 |
| 32 | 51 | `tp8c51hybrid` | TP8 EP8 | 8 | 12 | 7 | 4.07 |
| 32 | 51 | `tp8c51hybridctl` | TP8 EP8 | 8 | 12 | 7 | 4.07 |
| 32 | 182 | `fleetc182widepd` | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 8 | 4.28 |
| 32 | 190 | `fleetc190widepd` | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 8 | 4.28 |
| 64 | 94 | `tp8c94stackbpf` | TP8 EP8 | 8 | 12 | 7 | 4.07 |
| 64 | 94 | `tp8c94stackd` | TP8 EP8 | 8 | 12 | 8 | 4.28 |
| 64 | 94 | `tp8c94stackdten` | TP8 EP8 | 8 | 12 | 8 | 4.28 |
| 64 | 94 | `tp8c94stackdthirteen` | TP8 EP8 | 8 | 12 | 8 | 4.28 |
| 64 | 190 | `fleetc190pd` | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 64 | 196 | `fleetc196pd` | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 7 | 4.07 |
| 64 | 208 | `fleetc208pdwindow` | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 7 | 4.07 |

Preserve all trials, including failed ones. Identify any alternate selected after observing results. Lock one full recipe fingerprint and the three source revisions for each selected point, then repeat the [clean build](SOURCE_BUILD.md), timed deployment and native validation from a new directory. Retain both trial records and count only levels reached on both runs for the same MI355X target.

Each serving host runs four model ranks. When the load generator runs on the CPU of an additional host, that host reserves four GPUs. Check placement, server logs and device use to establish that these four GPUs perform no inference before excluding them from the denominator. Report the full allocation alongside the serving count, and report request counts and drain cancellations for every run.

## Numerical thresholds

| Level | P90 interactivity | Total and output throughput per GPU | P90 TTFT |
| --- | --- | --- | --- |
| 1 | ≥ MI355X | Both > MI355X | < MI355X |
| 2 | ≥ 1.3 × MI355X | Both ≥ 1.3 × MI355X | < MI355X and < 1 s |
| 3 | ≥ 1.5 × MI355X | Both ≥ 1.5 × MI355X | < MI355X and < 1 s |

## Published reference

Select Ergo FP4, MI355X, vLLM and `agentic_traces` in the [public API](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Ergo). These rows come from [run 50923158855, attempt 1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/50923158855/attempts/1), dated 2026-12-22. All rates are tokens per second, and TTFT is in seconds.

| Concurrency | Record | P90/user | Total/GPU | Output/GPU | P90 TTFT |
| --- | --- | --- | --- | --- | --- |
| 1 | 450131 | 502.51256281407035 | 3559.61895 | 21.87784 | 0.56923 |
| 4 | 450133 | 393.70078740157476 | 4602.2215 | 31.81338 | 0.34544 |
| 8 | 450135 | 310.5590062111801 | 7860.68243 | 56.08377 | 0.49921 |
| 16 | 450130 | 241.5458937198068 | 14219.49559 | 90.05933 | 1.31234 |
| 32 | 450132 | 142.2475106685633 | 28818.56333 | 167.11056 | 1.20324 |
| 64 | 450134 | 59.84440454817475 | 44119.13515 | 319.6941 | 1.66771 |

The [Amazon Ergo dashboard](https://inferencex.semianalysis.com/infx/inference/amazon-ergo) uses the reciprocal of the **serialized** P90 full-response inter-token latency in seconds. The script follows the [dashboard rate calculation](https://github.com/SemiAnalysisAI/InferenceX-app/blob/38d74f665a28e76fc3653221a5d2bd3247a69192/packages/db/src/etl/full-response-interactivity.ts#L157-L168) and [field mapping](https://github.com/SemiAnalysisAI/InferenceX-app/blob/38d74f665a28e76fc3653221a5d2bd3247a69192/packages/db/src/etl/agentic-v3-flatten.ts#L33-L39).

| Dashboard field | InferenceX input under `request_metrics` |
|---|---|
| `p90_intvty` | `1 / latency.full_response_itl.p90` |
| `tput_per_gpu` | `throughput.per_gpu.total_tput_tps` |
| `output_tput_per_gpu` | `throughput.per_gpu.output_tput_tps` |
| `p90_ttft` | `latency.ttft.p90` |

The scorer rounds latency to five decimal places in seconds. Its separate `latency.full_response_intvty.p90` field uses unrounded latency and can change a close comparison. This script uses all published digits and scales thresholds before display rounding.

## Qualification

Numerical matches alone cannot establish a win. Verify the tested commits, clean rebuild and replay from fresh clones, precision of both models, 3,600-second AgentX profiling window, matching golden acceptance curve and official request validation. Check native SPEED-Bench acceptance and GSM8K for the same deployment, plus GPQA Diamond when applicable. See [quality checks](quality/QUALITY.md). Use the AgentX phase records to verify the profiling window. Idle time and drain can change the successful request span.

[qualify.py](qualify.py) performs these checks on collected run directories. `timed RUN` verifies the exit codes, client checksums, the 3,600-second send window, the requested concurrency over all 393 traces, the golden acceptance length, the official validator and the GPU denominator, and recomputes the score from the raw export. It reports drain cancellations, tail latencies and the acceptance length realized by the engine counters. `pair TIMED NATIVE` adds the native gates and the deployment match.

```bash
export PYTHONPATH="$PWD/inferencex-e2e"
python3.11 -B experimental/ergo_fp4/qualify.py pair "$TIMED_RUN" "$NATIVE_RUN"
python3.11 -B experimental/ergo_fp4/qualify.py report "$SELECTION" --revision "$IX_SHA" "${controls[@]}"
```

`SELECTION` is a JSON list with one entry per locked point, such as `[{"targets": [16], "first": ["a/timed", "a/native"], "reproduction": ["b/timed", "b/native"]}]`. Paths are relative to that file. A level counts only when both independent deployments of the same commits and recipe reach it against the same target. Inspect any entries under `review` before reporting.
