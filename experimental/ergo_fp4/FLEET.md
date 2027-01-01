# Routed fleets

[fleet.yaml](fleet.yaml) defines points that serve through several SGLang workers behind one router. A fleet is either a pool of aggregated workers (`agg`) or a disaggregated set of `prefill` and `decode` workers. Keys have the form `fleetc<clients><suffix>`. Prepare, run and qualify them with the same commands as single-worker points in [README.md](README.md) and [RUN_ON_SLURM.md](RUN_ON_SLURM.md).

| Point | Clients | Layout | Serving GPUs | Allocated GPUs | Golden AL |
| --- | ---: | --- | ---: | ---: | ---: |
| `fleetc40exactpoolb` | 40 | 7x agg TP8 EP8 | 56 | 60 | 4.07 |
| `fleetc44exactpool` | 44 | 8x agg TP8 EP8 | 64 | 68 | 4.07 |
| `fleetc56overflowc` | 56 | 7x agg TP8 EP8 + 1x agg variant TP8 EP8 | 64 | 64 | 4.07 |
| `fleetc57overflowc` | 57 | 7x agg TP8 EP8 + 1x agg variant TP8 EP8 | 64 | 64 | 4.07 |
| `fleetc63twinpd` | 63 | 1x prefill TP8 EP8 + 2x decode TP16 DP2 EP16 | 40 | 44 | 4.07 |
| `fleetc137xsptwin` | 137 | 1x prefill TP8 EP8 + 2x decode TP16 DP2 EP16 | 40 | 44 | 4.07 |
| `fleetc66xspwide` | 66 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.07 |
| `fleetc172widefastpd` | 172 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.07 |
| `fleetc200directpd` | 200 | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc380twinwidepdb` | 380 | 2x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 32 | 36 | 4.07 |
| `fleetc180fastpd` | 180 | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 4.07 |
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

Each role starts from a recipe in [points.yaml](points.yaml) and applies explicit `args` and `env` overrides. `null` removes a setting. `deepgemm` selects a pinned overlay for that role. Besides the settings admitted for single workers, a role may set its parallelism, cache and disaggregation plumbing, listed in [fleet_render.py](fleet_render.py). Disaggregated roles get Mooncake transfer over multi-node NVLink. All roles share one DSpark depth and one attention tensor-parallel width. Precision and acceptance controls stay locked. [exact.py](exact.py) checks every role against its template, and all roles must use templates of one family.

An `agg` role may add `variant: {workers: N, args: {...}, env: {...}}`. The last N workers of the pool then apply those overrides on top of the role's own. They keep the role's base recipe, parallelism, DSpark depth, host cache size and DeepGEMM overlay, and [exact.py](exact.py) checks them like any other worker. Such a pool needs the `pool` router, which passes each worker's `max-running-requests` to the policy as `worker.cap`. [qualify.py](qualify.py) reports the share of requests that the variant workers served.

At launch the values `{HOST_IP}`, `{HEAD_IP}`, `{WORKER}`, `{KV_MASTER}`, `{ROUTER_NOTIFY}` and `{DECODE_HOSTS}` are replaced by the addresses of that placement. `{DECODE_HOSTS}` is the share of decode hosts assigned to a prefill worker.

## Routers

A point has one fixed router configuration. The timed and native deployments run the same one, and no router accepts policy changes at run time.

- `sgl-router` runs the router in the container image with extra `args` and optional `buckets`.
- `pool` runs [fleet/pool_router.py](fleet/pool_router.py) for aggregated workers. Requests wait in one queue until the named `policy` from [fleet/policies](fleet/policies) assigns a worker. A policy error stops the deployment. The `overflow` policy takes no parameters and sends each request at once to the least-loaded worker below its own limit. With single-request workers and one wider variant, the variant takes a second request only while every other worker is busy. Among equally loaded workers it prefers one that has served the same prefix.
- `custom` runs `fleet/routers/<module>.py` with `params`. The module provides `check(params, roles, workers)` for rendering. [pd_admission.py](fleet/routers/pd_admission.py) sends each request to the least-loaded decode worker and can hold requests in a global queue.

The digests of Python router code are part of the recipe fingerprint. Routers relay responses unchanged. GSM8K and GPQA send non-streaming requests, so a policy that counts late first tokens must estimate that time from admission or prefill completion for those requests.

## Shared KV store

`kvstore: {gib_per_rank: N}` starts a Mooncake master on the first serving host and DRAM segments on every serving host. `gib_per_rank` may map each role to its own size. `clients` lists the roles that use the store, `segments` sets the number of provider processes per host, and `deferred: true` mounts segments after the local worker is ready. Other keys are `devices`, `protocol`, `master_args`, `provider_env` and `in_process`. The role's own settings connect SGLang to `{KV_MASTER}`. The reported DRAM offload size includes these segments and every HiCache pool. For a prefill role that borrows host memory from decode hosts, it also counts the draft KV held beside `--hicache-size`.

## Placement and accounting

Workers occupy consecutive hosts, prefill first. Each worker serves on port 30000 of its first host. The router listens on port 8000 of the first serving host. The client runs on a dedicated host by default, and a fleet with its client must fit in 18 hosts of one NVL72 domain.

Both per-GPU rates divide by the GPUs of every worker. For disaggregated points the client sets `DISAGG=true` with both roles' worker counts. For pools it sets `PREFILL_NUM_WORKERS` to the pool size and `DECODE_NUM_WORKERS=0`.

## Evidence

`layout.json` records the placement. `server-rank<N>.json` and `build-<N>.json` cover each serving host, and `router.json` the router. `server.log` is the log of the first generating worker. `workers/<name>/` holds each worker's engine settings and counters, and `metrics.{before,after}.json` combines the counters. Python routers also write `router.jsonl` and `router.stats.json`.

[qualify.py](qualify.py) sums acceptance counters over all generating workers and reports requests per worker. Native validation sends its requests through the router, reads counters from every worker and requires evaluation traffic on every generating worker. `quality/compare_runs.py` compares all workers, the KV store and the router across the two deployments.
