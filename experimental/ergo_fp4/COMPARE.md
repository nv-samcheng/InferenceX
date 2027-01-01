# Compare Ergo FP4 AgentX scores with MI355X

Run from the InferenceX checkout using Python 3.11 or later as `python3`. Set `SCORES` to a directory of official InferenceX `*_concN.json` aggregates and `BASE` to one unmodified SGLang aggregate per concurrency. Keep pilot scores in a separate directory.

```bash
controls=()
for file in "${BASE:?}"/*_conc*.json
do
    controls+=(--baseline "$file")
done
python3 -B experimental/ergo_fp4/compare.py "${controls[@]}" --require-all --uplift-percent 50 "${SCORES:?}"/*_conc*.json > "$SCORES/comparison.json"
```

Add `--any-concurrency` when a score may cover an MI355X row measured at a different client concurrency, for example `python3 -B experimental/ergo_fp4/compare.py --any-concurrency "${controls[@]}" --require-all --uplift-percent 50 "${SCORES:?}"/*_conc*.json`. Omit the baseline arguments for a numerical comparison against MI355X alone. If supplied, baselines must be unique at each concurrency and cover every measured concurrency. Each run includes its score SHA-256, GPU count, parallelism, four checks per level and improvements against the references. Positive improvement means higher rates or lower TTFT. Exact decimals are JSON strings.

The `levels` table reports **independent coverage out of six**. Multiple successes at one concurrency count once per level. `--uplift-percent` selects 0 (default), 30 or 50 for the top-level `uncovered` field and `--require-all` exit status. Incomplete coverage with that flag exits 1 after writing the report.

## What counts as a numerical match

One GB300 run must meet all four conditions for the MI355X row. By default the run's client concurrency must equal the row's. With `--any-concurrency` every run is graded against all six rows, so a run at any client concurrency can cover any row; each run reports `mi355x_rows` with the checks, improvements and matched levels per row, and baselines must then cover all six rows. Different parallelism configurations are allowed. No metric is transferred between runs. The per-GPU denominator must include all GPUs serving the run, including any dedicated draft, prefill or decode GPUs. The script checks reported role counts and the independently rounded total and per-GPU fields. Confirm the reported counts against the deployment separately.

## First deployment and replication

These are the primary V2 experiments selected before the first deployment. All six use TP8, EP8, PP1, DSpark block 7 and the corresponding golden acceptance length of 4.07. The [full catalogue and controls](README.md#point-selection) include diagnostic and alternate configurations. An entry in this table makes no performance claim.

| Clients | Primary point | Serving GPUs | Reserved GPUs | Additional client-only hosts |
| ---: | --- | ---: | ---: | ---: |
| 1 | `tp8c1stkpre` | 8 | 8 | 0 |
| 4 | `tp8c4pe` | 8 | 8 | 0 |
| 8 | `tp8c8pepre` | 8 | 8 | 0 |
| 16 | `tp8c16pgivshortpre` | 8 | 8 | 0 |
| 32 | `tp8c32peerswarshort` | 8 | 12 | 1 |
| 64 | `tp8c64wideswarshortpre` | 8 | 12 | 1 |

The two serving hosts each run four model ranks. At 32 and 64 clients the load generator runs on the CPU of a third host that reserves four GPUs. Check placement, server logs and device use to establish that these four GPUs perform no inference before accepting eight as the denominator. Report the full allocation alongside the serving count.

Preserve all trials, including failed primaries. Identify any alternate selected after observing results. Lock one full recipe fingerprint and the three source revisions for each selected point, then repeat the [clean build](SOURCE_BUILD.md), timed deployment and native validation from a new directory. Retain both trial records and count only levels reached on both runs. Report C1 and C4 request counts because small changes to idle intervals can affect the number of completed turns.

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
