# Compare Ergo FP4 AgentX scores with MI355X

Use official InferenceX score aggregates. Keep pilots, initial measurements and independent reproductions in separate directories. The offline chart calculation and raw comparison use the same individual run for all metrics. Each score is compared with all six MI355X references.

```bash
python3.11 -B experimental/ergo_fp4/compare_tco.py --csv "$SCORES/pairs.csv" \
    --require-all chart_win "${SCORES:?}"/*_conc*.json > "$SCORES/comparison.json"
```

- A chart win requires strictly higher P90 interactivity, strictly more total tokens per dollar and strictly lower P90 TTFT. The hours cost $1.50 per MI355X and $2.31 per GB300. Total tokens per dollar equal total tokens/s/GPU times 3,600 divided by the hourly rate. The test uses cross multiplication of decimal values. GB300 must exceed 1.54 times the MI355X total rate.
- A raw win requires at least the MI355X interactivity, strictly higher total and output tokens/s/GPU and strictly lower P90 TTFT. Use `--require-all raw_win` to check coverage by that rule.
- `upper_right` checks only the two chart axes. `ttft_lt_1s` indicates the additional preference. Neither field replaces the full chart test.
- The client concurrency and number of GPUs may differ from the reference. Count all target, draft, prefill and decode GPUs, counting each GPU once. Check deployment evidence separately. Every rate in this comparison uses the total inference GPU count. A dedicated CPU load generator occupies an additional four-GPU host and contributes no inference GPUs.

To report changes from stock, provide one unmodified SGLang control at each reference concurrency. The older `compare.py` reports the raw rule and legacy uplift levels. Its levels are secondary diagnostics.

```bash
controls=()
for file in "${BASE:?}"/*_conc*.json
do
    controls+=(--baseline "$file")
done
python3.11 -B experimental/ergo_fp4/compare.py "${controls[@]}" "${SCORES:?}"/*_conc*.json > "$SCORES/raw.json"
```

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

`SELECTION` is a JSON list with one entry per locked point, such as `[{"targets": [16], "first": ["a/timed", "a/native"], "reproduction": ["b/timed", "b/native"]}]`. Paths are relative to that file. The report includes `reproduced_wins` for the chart and raw rules. Both independent deployments must pass a rule against the same target with identical source pins and recipe. The older level fields remain available as diagnostics. Inspect any entries under `review` before reporting.
