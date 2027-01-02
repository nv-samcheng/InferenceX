# Routed fleets

[fleet.yaml](fleet.yaml) defines points that serve through several SGLang workers behind one router. A fleet is either a pool of aggregated workers (`agg`) or a disaggregated set of `prefill` and `decode` workers. Keys have the form `fleetc<clients><suffix>`. Prepare, run and qualify them with the same commands as single-worker points in [README.md](README.md) and [RUN_ON_SLURM.md](RUN_ON_SLURM.md).

| Point | Clients | Layout | Serving GPUs | Allocated GPUs | Golden AL |
| --- | ---: | --- | ---: | ---: | ---: |
| `fleetc40exactpoolb` | 40 | 7x agg TP8 EP8 | 56 | 60 | 4.03 |
| `fleetc56overflowc` | 56 | 7x agg TP8 EP8 + 1x agg variant TP8 EP8 | 64 | 64 | 4.03 |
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
  router: {kind: sgl-router, args: [--decode-policy, power_of_two]}
  client: dedicated
```

Each role starts from a recipe in [points.yaml](points.yaml) and applies explicit `args` and `env` overrides. `null` removes a setting. `deepgemm` selects a pinned dispatch policy in the installed DeepGEMM wheel. Besides the settings admitted for single workers, a role may set its parallelism, cache and disaggregation plumbing, listed in [fleet_render.py](fleet_render.py). Disaggregated roles get Mooncake transfer over multi-node NVLink. All roles share one DSpark depth and one attention tensor-parallel width. Precision and acceptance controls stay locked. [exact.py](exact.py) checks every role against its template, and all roles must use templates of one family.

An `agg` role may add `variant: {workers: N, args: {...}, env: {...}}`. The last N workers of the pool then apply those overrides on top of the role's own. They keep the role's base recipe, parallelism, DSpark depth, host cache size and DeepGEMM policy, and [exact.py](exact.py) checks them like any other worker. Such a pool needs the `pool` router, which passes each worker's `max-running-requests` to the policy as `worker.cap`. [qualify.py](qualify.py) reports the share of requests that the variant workers served.

At launch the values `{HOST_IP}`, `{HEAD_IP}`, `{WORKER}`, `{KV_MASTER}` and `{DECODE_HOSTS}` are replaced by the addresses of that placement. `{DECODE_HOSTS}` is the share of decode hosts assigned to a prefill worker.

## Routers

A point has one fixed router configuration. The timed and native deployments run the same one, and no router accepts policy changes at run time.

- `sgl-router` runs the router in the container image with extra `args` and optional `buckets`.
- `pool` runs [fleet/pool_router.py](fleet/pool_router.py) for aggregated workers. Requests wait in one queue until the named `policy` from [fleet/policies](fleet/policies) assigns a worker. A policy error stops the deployment. The `overflow` policy takes no parameters and sends each request at once to the least-loaded worker below its own limit. With single-request workers and one wider variant, the variant takes a second request only while every other worker is busy. Among equally loaded workers it prefers one that has served the same prefix.

For prefix affinity the pool derives a key from the parsed prompt fields. It
does not infer the end of the prompt from the order or encoding of JSON fields.
Changing the output limit, metadata or key order cannot add them to that key.
The forwarded body retains its original encoding.

The digests of Python router code are part of the recipe fingerprint. Routers relay responses unchanged. Neither deployed policy uses expected completion length or a deadline.

### Release routing

| Clients | Router | Policy arguments and behavior |
| ---: | --- | --- |
| 40 | `fleet/pool_router.py` | `default '{"cap": 1}' 0.25`: FCFS, one request per worker, least load with prefix preference. |
| 56 | `fleet/pool_router.py` | `overflow '{}' 0.25 1,1,1,1,1,1,1,12`: FCFS, least load below each worker's capacity, prefix tie-break. No target overflow share. |
| 63, 137 | `sgl-router` | One prefill, two decode workers. No extra arguments; default `power_of_two` for both roles. |
| 172, 200 | `sgl-router` | One worker per role. Same defaults; the router still forwards requests. |
| 380 | `sgl-router` | Two prefill workers: `--policy session_aware --session-id-header x-correlation-id --session-idle-secs 14400`. The single decode worker retains `power_of_two`. |

The pool version is the InferenceX commit. Check the wrapper and policy hashes
in `router.json`. The initial estimate is 0.25 prompt tokens per byte, updated
from observed usage. The image supplies `sgl-router` 0.1.0 (SHA-256
`dfad5d087a58f02d8c90c1ac5e90bfe286b387c16b77762495088fd40a1279e0`).
Its common arguments are
`--model-id Amazon-FMR/Ergo --no-tokenizer --host 0.0.0.0 --port <router-port> --request-timeout-secs 14400 --stream-idle-timeout-secs 3600 --stale-request-timeout-secs 14400 --retry-max-attempts 1 --disable-circuit-breaker --shutdown-drain-secs 0 --worker-urls`
followed by worker head URLs in placement order (`http://<head>:<worker-port>`).

Multi-prefill affinity uses online session headers in `prefer` mode. New or
missing keys fall back to load-based selection. The four-hour idle lifetime
matches the service timeout; expiry of warmup bindings in a separate C170
deployment informed this choice. It is not a trace lookup or a per-request
output-length oracle. The service is SGLang, not Dynamo. The timed client
records the stock AgentX HTTP transport digest, not a Dynamo handler.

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

Both per-GPU rates divide by the GPUs of every worker. For disaggregated points the client sets `DISAGG=true` with both roles' worker counts. For pools it sets `PREFILL_NUM_WORKERS` to the pool size and `DECODE_NUM_WORKERS=0`.

## Evidence

`layout.json` records the placement. `server-rank<N>.json` and `build-<N>.json` cover each serving host, and `router.json` the router. `server.log` is the log of the first generating worker. `workers/<name>/` holds each worker's engine settings and counters, and `metrics.{before,after}.json` combines the counters. Python routers also write `router.jsonl` and `router.stats.json`.

[qualify.py](qualify.py) sums acceptance counters over all generating workers and reports requests per worker. Native validation sends its requests through the router, reads counters from every worker and requires evaluation traffic on every generating worker. `quality/compare_runs.py` compares all workers, the KV store and the router across the two deployments.
