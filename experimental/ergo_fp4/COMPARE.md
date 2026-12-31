# Compare Ergo FP4 AgentX scores with MI355X

Run from the InferenceX checkout using Python 3.11. Set `SCORES` to a new absolute directory outside the checkout containing the official InferenceX aggregate JSON files for the runs under review. Keep a separate directory for pilots.

```bash
python3.11 experimental/ergo_fp4/compare.py --uplift-percent 20 --require-all "${SCORES:?}"/*_conc*.json > "$SCORES/comparison.json"
```

The report lists each input in command-line order and identifies it by SHA-256. Numeric rates are decimal strings. The `uncovered` list contains MI355X concurrency levels without a qualifying measurement. With `--require-all`, an incomplete set returns exit code 1 after writing the report. Omit this option to evaluate individual runs.

Use `--uplift-percent 30` to check the stretch goal. Omitting the option uses the published rates directly. The report includes both the original values and the scaled thresholds. Scaling uses decimal multiplication before any display rounding. At MI355X concurrency 16 the 20% interactivity threshold is exactly 289.85507246376816. A serialized P90 of 0.00345 seconds gives 289.8550724637681 on the dashboard, just below the threshold.

## What counts as a match

For a given MI355X row, **one GB300 run** must meet or exceed the scaled P90 interactivity threshold and strictly exceed the scaled thresholds for both total and output tokens per second per GPU. The comparison allows different concurrency and parallelism. A single run can cover several rows.

The [Amazon Ergo dashboard](https://inferencex.semianalysis.com/infx/inference/amazon-ergo) uses the reciprocal of the **serialized** P90 full-response inter-token latency in seconds. The script follows the [dashboard rate calculation](https://github.com/SemiAnalysisAI/InferenceX-app/blob/38d74f665a28e76fc3653221a5d2bd3247a69192/packages/db/src/etl/full-response-interactivity.ts#L157-L168) and [per-GPU field mapping](https://github.com/SemiAnalysisAI/InferenceX-app/blob/38d74f665a28e76fc3653221a5d2bd3247a69192/packages/db/src/etl/agentic-v3-flatten.ts#L33-L39).

| Dashboard rate | InferenceX input under `request_metrics` |
|---|---|
| `p90_intvty` | `1 / latency.full_response_itl.p90` |
| `tput_per_gpu` | `throughput.per_gpu.total_tput_tps` |
| `output_tput_per_gpu` | `throughput.per_gpu.output_tput_tps` |

The scorer rounds latency to five decimal places in seconds. Its separate `latency.full_response_intvty.p90` field uses the unrounded latency and can change a close comparison. The script performs no further rounding before comparing rates.

## Reference and limits

The embedded thresholds come from the [public API](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Ergo), [run 50923158855, attempt 1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/50923158855/attempts/1), dated 2026-12-22. Select Ergo FP4, MI355X, vLLM and `agentic_traces`. The report includes the six record IDs and their full published metrics for reproducibility if the live dashboard changes.

This script evaluates numerical coverage. Before counting a result, verify the tested commits, fresh build, original model and cache precision, 3,600-second AgentX profiling window, matching golden acceptance curve and successful scoring. Check native SPEED-Bench acceptance and GSM8K for the same deployment, plus GPQA Diamond where applicable. The successful request span can differ from 3,600 seconds due to idle time and drain. Use the AgentX phase records to verify the window.
