# First-token latency and cost comparison

## Source lineage and scope

This experiment extends the recipes at InferenceX `3e0bb3010c9fa8a30b3a9288b267d8b041ed5a52`, SGLang `a2b344e36a7bc40e4a1be521830a066c04815c28` and sgl-nvidia-mega `a501ae287582ff216aa3345ca46e1bd1072c7b76`.
The later public fleet implementation at InferenceX `dae9369dbbbd66b9fdfbfaa8399dac657091cfab`, SGLang `fb14c97e5b6b9051f888156107b0b66e1244bcbe` and sgl-nvidia-mega `a60d4a83cc5a2b1b1ccb3545b96d836c666e606c` provides the starting implementations for the worker pools and disaggregated servers. The upstream benchmark and scorer are unchanged. The recipes and runtime have prior AgentX exposure. This experiment is not blind.

The stock deployment uses [baseline_pins.json](baseline_pins.json). Optimized runs use [server_pins.json](server_pins.json). Record the full InferenceX revision together with these two IDs. Follow [the build instructions](SOURCE_BUILD.md) and [the run instructions](README.md#prepare-the-build-inputs) for each point, including the native deployment. Use a separate clean build and four distinct jobs for the first timed/native pair and the independent reproduction.

## Fixed comparisons

Only the points below are selected in this plan. Single workers use TP8 EP8, with the exception of the TP4 EP4 stock control. All deployments use PP1. DP is one except where indicated. The same workers run target and draft. The standalone diagnostic is outside all score comparisons.

| Point keys | Client load | Serving GPUs | Reason for selection |
| --- | --- | --- | --- |
| `tp8c1baseline`, `tp8c4baseline`, `tp8c8baseline`, `tp8c16baseline`, `tp8c32baseline`, `tp4c64baseline` | 1, 4, 8, 16, 32, 64 | 8 or 4 | Upstream SGLang controls at the reference client counts |
| `tp8c8free`, `tp8c8early`, `tp8c6early` | 8 or 6 | 8 | Eight concurrent requests fit the 64-row TP expert path with a seven-token draft and one bonus position. Six clients provide an underload check. |
| `fleetc16load`, `fleetc32load` | 16 or 32 | 16 | Two identical workers with eight slots each, one or two clients per slot and shared Mooncake storage |
| `fleetc128pd`, `fleetc192pd` | 128 or 192 | 16 | One TP8 prefill worker with 64 slots and one TP8 decode worker with 128 slots |
| `fleetc128widepd`, `fleetc192widepd` | 128 or 192 | 24 | Same slot counts with TP16 EP16 and two attention DP groups for decode |
| `tp8c8diag` | synthetic only | 8 | Unscored diagnostic for prefill work |

At low load, use FCFS, eight running slots, no extra router cap and zero forced decode intervals after extend chunks. The single-worker control uses the previous graph boundaries. Its treatment moves sequence-parallel and peer attention eligibility to 385 and 1,025 tokens with graph boundaries immediately below each threshold. The pooled comparison uses stock load-based routing. The shared cache and its capacity also change relative to the single worker, so that comparison cannot isolate the router.

For disaggregation, use stock routing and compare one client per decode slot with one per combined prefill and decode slot. Use the same token-cost estimator with a nominal 160 ms prefill quantum on both layouts. It limits requested chunk work and does not guarantee a wall-clock bound. The wider deployment also changes the speculative block and golden curve. Check the rendered role, transport, cache and precision settings at launch. Report total serving GPU counts and the four additional reserved GPUs on each dedicated client host.

## Evidence and decision rule

Freeze each point before running it. Do not derive scheduling parameters from evaluation targets or replay events. Report every completed run and explain any exclusion or retry. The [offline comparator](COMPARE.md) tests each full score independently against all six reference rows. Follow up numerical winners with matched native quality and fresh-clone reproduction. Count a reproduced win only if both deployments pass the same rule against the same row and satisfy the evidence checks. Record TTFT, interactivity, both throughput rates, errors, grace cancellations, E2E and latency tails, plus stock comparisons. Inspect per-session waiting times for starvation.

Keep checkpoint, activation, cache, compute and accumulation precision unchanged. Use reversible layouts for model and cache data. Some optional kernels change the order of FP32 sums. Verify active arithmetic and transport for each feature separately. Passing task-level accuracy checks alone cannot establish bitwise equality.

## Matched tests on one worker

All of these workers use TP8 EP8 and eight inference GPUs. The high-load points reserve a separate four-GPU host for the client. They use the same 64-slot maximum, 16K prefill chunks and shortest-prefill-first ordering with aging. The two offered loads bracket 64 slots at three quarters and one and a half times capacity. These points adapt existing AgentX-exposed templates. The high-load comparisons change one setting within each pair.

| Control | Variant | Difference |
| --- | --- | --- |
| `tp8c8early` | `tp8c8fcrows` | Project draft inputs from local prefill rows before gathering. Verify parity in a separate diagnostic. |
| `tp8c48serve` | `tp8c48ready` | Remove the eight-step forced decode interval used with at least sixteen running requests. |
| `tp8c96static` | `tp8c96serve` | Rebalance experts using observed prefill route counts over 1,048,576-token windows. |

Both C48 deployments use a seven-token draft. Both C96 deployments use an eight-token draft. These groups also differ in expert execution and graph capture. Compare within each pair and report any regression in latency, interactivity, throughput or quality.

## Transport checks

This branch removes budget-based decode pauses and admission gates. The DSpark column projection disables reduced-precision BF16 reduction for the duration of its narrower GEMM. The replicated projection remains available. Use identical source pins on every rank.

Two communication protocols previously changed the sign of some zero values. The paired SGLang push functions now encode and restore zero words before computation. The Mega TP expert mailbox reserves a BF16 NaN marker instead of negative zero. Both protocols preserve finite payloads including signed zeros. They are specific to floating-point inference. The SGLang push path quiets one signaling NaN code on collision, and the Mega path maps one reserved NaN to another NaN. These checks assume finite model data. Reject a run with non-finite model values. The protocols do not support arbitrary bit patterns as integer data.

Run these host checks from the source directory set by [SOURCE_BUILD.md](SOURCE_BUILD.md). They check payload handling and partial writes. They cannot establish device synchronization or model parity.

```bash
python3.11 -IB sglang/test/manual/ergo/test_push_zero_bits.py -v
python3.11 -IB sgl-nvidia-mega/test/unit/test_ergo_mailbox_bits.py -v
```

## Fixed worker at lower offered load

Before collecting the first scores, we selected two follow-ups in case the single-worker load range between 8 and 48 clients needed further measurement. These settings have prior AgentX exposure. The same server runs the 16, 32 and 48 client configurations. The client counts correspond to one quarter, one half and three quarters of the 64 available slots. Actual simultaneous requests and decode occupancy vary over time.

Use `tp8c16ready` and `tp8c32ready` with the same deployment and native checks as `tp8c48ready`. A YAML anchor keeps the complete serving settings identical. Use the 16 and 32 client stock runs as comparisons of whole deployments at the same offered load. Review the TTFT, interactivity, both throughput rates, waiting time and cancellation distributions. A change in load can change batching, cache pressure and the work processed within the fixed duration.

## Causal context at low load

Compare `tp8c8causal` with `tp8c8early` at eight clients. This changes only `SGLANG_OPT_ERGO_CTX_FA4` to 8. Eligible BF16 context calls use FA4 after unpacking the same E4M3 cache to BF16, with FP32 scales, accumulators and split scratch. The setting bounds the split policy. The actual split count depends on the live shape. The generation path and local draft projection settings are unchanged. Floating point reduction order can differ.

Use the isolated synthetic check to verify that gathered valid rows preserve every finite value, repeated dispatch agrees with the captured call and outputs are finite. The frozen screening rule compares the median of eight rank-level medians including the gather. Require lower times than the original context implementation at two or more query lengths behind a 131,072-token prefix and at most a five percent slowdown on each eligible cold shape. Run a complete deployment if these checks pass and low-load coverage needs improvement. Only the official scores enter the comparisons.

## Low-load response

The `tp8c2early`, `tp8c4early`, `tp8c6early` and `tp8c8early` clients exercise one quarter, one half, three quarters and all of the eight available worker slots. Keep every server argument identical. A client trajectory can create overlapping requests. The observed batch size can exceed the number of clients. The first stock single-client result motivated extending the original C6 and C8 pair to C2 and C4 before collecting the optimized C8 scores. This is a follow-up, with prior exposure. Start from the higher offered loads, then use the lower ones if contention limits low-load coverage. Compare throughput loss as well as latency and interactivity.

## Additional client loads on the same worker pool

Use `fleetc48load` and `fleetc64load` to complete the range of one to four clients per available worker slot on the two-worker service. The same routing policy, cache storage, eight running slots per worker and speculative settings apply to all four loads. The first two measurements used 16 and 32 clients. Each client may have a varying number of HTTP requests in flight. Client concurrency alone does not measure occupancy.

Check the 48-client service first if the earlier measurements leave midrange coverage open. Attempt 64 clients only if there is a remaining gap and both rates improve at 48 versus 32 without errors, cancellations, retractions, idle workers or signs of starvation. Check waiting time, latency tails and per-worker request counts. Use the same independent full validation as the lower loads. The workload was used in prior experiments.

## Full offered load on the interval-enabled worker

Use `tp8c64serve` to measure the 64-slot `tp8c48serve` configuration when offered 64 clients. The service remains unchanged at both client loads. Its interval remains eight decode steps when at least sixteen requests are running. Target and draft share eight GPUs. A dedicated client host reserves four additional GPUs.

This follow-up was selected after the first two 48-client measurements. The interval-enabled service had higher interactivity and throughput and lower aggregate TTFT and end-to-end latency. Its first-token latency was worse during bursts of overlapping requests. The two trials shared a fabric domain, so the aggregate differences alone cannot establish a scheduling benefit. The initial cost margin was small enough to warrant checking the service at full client load. Report the tails, per-session waiting time, retractions and cancellations.
