# Routed fleets

[fleet.yaml](fleet.yaml) defines points that serve through several SGLang workers behind one router. A fleet is either a set of aggregated workers (`agg`) or a disaggregated set of `prefill` and `decode` workers. Keys have the form `fleetc<clients><suffix>`. Prepare, run and qualify them with the same commands as single-worker points in [README.md](README.md) and [RUN_ON_SLURM.md](RUN_ON_SLURM.md).

| Point | Clients | Layout | Serving GPUs | Allocated GPUs | Golden AL |
| --- | ---: | --- | ---: | ---: | ---: |
| `fleetc40stock` | 40 | 7x agg TP8 EP8 | 56 | 60 | 4.03 |
| `fleetc56stock` | 56 | 7x agg TP8 EP8 + 1x agg variant TP8 EP8 | 64 | 64 | 4.03 |
| `fleetc63twinpd` | 63 | 1x prefill TP8 EP8 + 2x decode TP16 DP2 EP16 | 40 | 44 | 4.03 |
| `fleetc137xsptwin` | 137 | 1x prefill TP8 EP8 + 2x decode TP16 DP2 EP16 | 40 | 44 | 4.03 |
| `fleetc172widefastpd` | 172 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.03 |
| `fleetc200directpd` | 200 | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 4.03 |
| `fleetc380twinwidepdb` | 380 | 2x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 32 | 36 | 4.03 |
<!-- points -->

## Recipe format

```yaml
fleetc40example:
  roles:
    prefill:
      base: tp8c36template
      workers: 1
      args: {disable-decode-cuda-graph: true}
    decode:
      base: tp8c36template
      workers: 2
      args: {disaggregation-decode-enable-radix-cache: true}
  router: {kind: sgl-router}
  client: dedicated
```

Each role starts from a recipe in [points.yaml](points.yaml) and applies explicit `args` and `env` overrides. `null` removes a setting. `deepgemm` selects a pinned dispatch policy in the installed DeepGEMM wheel. Besides the settings admitted for single workers, a role may set its parallelism, cache and disaggregation plumbing, listed in [fleet_render.py](fleet_render.py). Disaggregated roles get Mooncake transfer over multi-node NVLink. All roles share one DSpark depth and one attention tensor-parallel width. Precision and acceptance controls stay locked. [exact.py](exact.py) checks every role against its template, and all roles must use templates of one family.

An `agg` role may add `variant: {workers: N, args: {...}, env: {...}}`. The last N workers of the fleet then apply those overrides on top of the role's own. They keep the role's base recipe, parallelism, DSpark depth, host cache size and DeepGEMM policy, and [exact.py](exact.py) checks them like any other worker. Each worker enforces its own `max-running-requests`. The router receives only worker URLs. [qualify.py](qualify.py) reports the share of requests that the variant workers served.

At launch the values `{HOST_IP}`, `{HEAD_IP}`, `{WORKER}`, `{KV_MASTER}` and `{DECODE_HOSTS}` are replaced by the addresses of that placement. `{DECODE_HOSTS}` is the share of decode hosts assigned to a prefill worker.

## Routers

All seven configurations send inference traffic to one stock Rust
`sgl-router` in both deployments. Worker endpoints are used separately
for telemetry and service checks. The only additional fleet executable in
the aggregate deployments is [the Mooncake KV provider](fleet/kv_provider.py)
alongside the store master. It handles storage and has no request routing role.

### Release routing

| Clients | Front-end policy | Worker settings |
| ---: | --- | --- |
| 40 | Default `power_of_two` | Seven TP8 workers, each running one request at a time. |
| 56 | Default `power_of_two` | Seven single-request workers and one worker with a running limit of 12. |
| 63, 137 | Default `power_of_two` for both stages | One prefill worker, two decode workers. |
| 172, 200 | Default `power_of_two` for both stages | One worker per stage. Both stages use the router. |
| 380 | Built-in `session_aware` for prefill, default `power_of_two` for decode | Two prefill workers, one decode worker. |

The default policy uses live load to choose among the available workers.
Both aggregate deployments rely on the same policy with no weighting,
per-worker queue settings or front-end admission rules. This changes the
policy for both historical aggregate comparisons. The five disaggregated
deployments preserve their router arguments, but all five drop a prefill
extension that could reorder waiting requests during chunking. Four of
these deployments (63, 137, 172 and 380) also return to upstream
`total_requests` dispatch within the decode worker.

Use the [pinned ARM64 image](RUN_ON_SLURM.md#site-inputs). Its
`/opt/sglang/bin/sgl-router` version is `sgl-router 0.1.0` with SHA-256
`dfad5d087a58f02d8c90c1ac5e90bfe286b387c16b77762495088fd40a1279e0`.
The shared arguments are
`--model-id Amazon-FMR/Ergo --no-tokenizer --host 0.0.0.0 --port <router-port> --request-timeout-secs 14400 --stream-idle-timeout-secs 3600 --stale-request-timeout-secs 14400 --retry-max-attempts 1 --disable-circuit-breaker --shutdown-drain-secs 0 --worker-urls`
followed by worker head URLs in placement order (`http://<head>:<worker-port>`).

C380 adds `--policy session_aware --session-id-header x-correlation-id --session-idle-secs 14400`.
This inherited nondefault prefill option binds online session headers.
The four-hour session lifetime matches the service timeout and was informed by
observed expiry of warmup bindings in an earlier C170 deployment. Report its
eligibility separately. No client-side session mapping is added.

Router shutdown and AgentX drain are independent. The seven profiles allow
480 seconds for outstanding responses after the 3,600-second send window.
AgentX can wait for a session join after the last reply. Include that
wait, export, scoring and cleanup when tracking GPU inactivity.
Use phase credit accounting **and** the per-request export. A router HTTP 200
does not establish that a streaming response finished.

## Shared KV store

`kvstore: {gib_per_rank: N}` starts a Mooncake master on the first serving host and DRAM segments on every serving host. `gib_per_rank` may map each role to its own size. `clients` lists the roles that use the store, `segments` sets the number of provider processes per host, and `deferred: true` mounts segments after the local worker is ready. Other keys are `devices`, `protocol`, `master_args`, `provider_env` and `in_process`. The role's own settings connect SGLang to `{KV_MASTER}`.

`KV_OFFLOAD_DRAM_SIZE` counts Mooncake segments in GiB, not decimal GB.
At 90 GiB per serving GPU this gives `5040GiB` for C40 and `5760GiB`
for C56. HiCache takes decimal GB. For a prefill role that borrows host
memory from decode hosts, include the draft KV held beside `--hicache-size`.
When both backends are present, convert to decimal GB and round only the
deployment total. This metadata affects the recipe fingerprint, not the
allocation commands or the number of serving GPUs.

With ratio-based decode retraction, `retraction-bytes-per-rank` declares
the logical host pool per GPU. It is metadata, not an engine argument.
SGLang determines this capacity after sizing the device pools, even with
hierarchical prefix caching off. Use a calibration launch on identical
hardware and count logged full, SWA and draft host slots per rank. At
attention TP8 their byte widths are respectively 4096, 24576 and 2560.

| Clients | Full and draft slots each | SWA slots | Retraction bytes per decode GPU | Deployment pool |
| --- | ---: | ---: | ---: | ---: |
| 63, 137 | 1161856 | 2240 | 7788363776 | 3448GB |
| 172 | 1517504 | 3840 | 10194878464 | 3362GB |
| 200 | 0 | 0 | 0 | 2552GB |
| 380 | 1506048 | 6080 | 10173677568 | 5266GB |

`qualify.py pair` checks both jobs against the declarations using the
server, provider and platform logs. It charges borrowed pages once, on
the lender, when checking physical placement. The per-host upper bound
adds 0.05 GB per cumulative mapping or peak printed to one decimal place.
Each serving host uses all four GPUs and is limited to the smaller of
960 GB and its reported physical memory. A dedicated client has no pool.
Retain the original evidence on any mismatch; do not edit the scored
result. Recalibrate and issue a separate release if capacity changes.

## Placement and accounting

Workers occupy consecutive hosts, prefill first. Each worker listens on its first host. The router listens on the first serving host. The client runs on a dedicated host by default, and a fleet with its client must fit in 18 hosts of one NVL72 domain.

Use a free block of 200 consecutive ports starting at `PORT_BASE`, a multiple
of 100 from 10000 through 32000. Pass the same value to both release planners.
The router listens at the base for timing and base + 100 for Native. Each service
uses offsets from its router for the KV master (+2), metrics (+3), bootstrap (+4),
HiCache fabric (+5), rendezvous (+10), NCCL (+30 plus the worker-local rank),
direct KV (+50 plus the rank) and worker HTTP (+90). Use exclusive placement.
Verify the sealed and live `ports` maps and the distinct Slurm jobs. The verifier
checks each literal endpoint before comparing paired services by endpoint role.

Both per-GPU rates divide by the GPUs of every worker. For disaggregated points the client sets `DISAGG=true` with both roles' worker counts. For aggregate deployments it sets `PREFILL_NUM_WORKERS` to the worker count and `DECODE_NUM_WORKERS=0`.

## Evidence

`layout.json` records the placement. `server-rank<N>.json` and `build-<N>.json` cover each serving host, and `router.json` the router. `server.log` is the log of the first generating worker. `workers/<name>/` holds each worker's engine settings and counters, and `metrics.{before,after}.json` combines the counters. At readiness, `router.json` records the live executable, SHA-256, argument vector and proxy variable names from procfs. Verification requires the same image executable, exact launch arguments and no HTTP, HTTPS or all-protocol proxy variables.

The server captures `router-workers.{before,after}.json` and
`router-metrics.{before,after}.prom` from the router after registration and
after client drain, before releasing the workers. Check the registered URL,
role and health of each worker, and the changes in route, status and dispatch
counters. Keep a missing or unhealthy snapshot visible in the report.

For each job match the client target to the first serving host and router
port. Reconcile `router.log` HTTP request events with the retained request
export, errors and per-worker counter deltas. Match timed request IDs
where present. Count Native calls per endpoint and stage when the client
reuses IDs. Include warmup, and keep readiness probes separate. Inspect the
actual worker destinations alongside the planned inventory. Archive both
deployment receipts even when a stage fails.

[qualify.py](qualify.py) sums acceptance counters over all generating workers and reports requests per worker. Native validation sends its requests through the router, reads counters from every worker and requires evaluation traffic on every generating worker. `quality/compare_runs.py` compares all workers, the KV store and the router across the two deployments.
