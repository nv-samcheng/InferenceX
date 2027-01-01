# Routed fleets

[fleet.yaml](fleet.yaml) defines points that serve through several SGLang workers behind one router. A fleet is either a pool of identical aggregated workers (`agg`) or a disaggregated set of `prefill` and `decode` workers. Keys have the form `fleetc<clients><suffix>`. Prepare, run and qualify them with the same commands as single-worker points in [README.md](README.md) and [RUN_ON_SLURM.md](RUN_ON_SLURM.md).

| Point | Clients | Layout | Serving GPUs | Allocated GPUs | Golden AL |
| --- | ---: | --- | ---: | ---: | ---: |
| `fleetc22draftpool` | 22 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc22plainpool` | 22 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc22spfpool` | 22 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc23draftpool` | 23 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc23spfpool` | 23 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc24draftpool` | 24 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc36openleast` | 36 | 6x agg TP8 EP8 | 48 | 52 | 4.07 |
| `fleetc36openpool` | 36 | 6x agg TP8 EP8 | 48 | 52 | 4.07 |
| `fleetc40openpool` | 40 | 7x agg TP8 EP8 | 56 | 60 | 4.07 |
| `fleetc16cappool` | 16 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc16draftpool` | 16 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc16fastpool` | 16 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc17fastpool` | 17 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc25cappool` | 25 | 3x agg TP8 EP8 | 24 | 28 | 4.07 |
| `fleetc25fastopen` | 25 | 3x agg TP8 EP8 | 24 | 28 | 4.07 |
| `fleetc34draftopen` | 34 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc34poolopen` | 34 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc36draftopen` | 36 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc36fastopen` | 36 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc36poolopen` | 36 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc42hybdp` | 42 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.07 |
| `fleetc44hybdp` | 44 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.07 |
| `fleetc52draftpool` | 52 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc52plainpool` | 52 | 4x agg TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc76dpfour` | 76 | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 4.07 |
| `fleetc76widepd` | 76 | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 4.07 |
| `fleetc102sparsepd` | 102 | 1x prefill TP8 EP8 + 3x decode TP8 EP8 | 32 | 36 | 4.07 |
| `fleetc136densepd` | 136 | 1x prefill TP8 EP8 + 4x decode TP8 EP8 | 40 | 44 | 4.07 |
| `fleetc140dpfour` | 140 | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 4.07 |
| `fleetc160dpfour` | 160 | 1x prefill TP8 EP8 + 1x decode TP32 DP4 EP32 | 40 | 44 | 4.07 |
| `fleetc47ivpool` | 47 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc47sparsepool` | 47 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc47spfpool` | 47 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc48sparsepool` | 48 | 2x agg TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc70splitpd` | 70 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.07 |
| `fleetc74splitpd` | 74 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.07 |
| `fleetc182widepd` | 182 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.28 |
| `fleetc190widepd` | 190 | 1x prefill TP8 EP8 + 1x decode TP16 DP2 EP16 | 24 | 28 | 4.28 |
| `fleetc190pd` | 190 | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc196pd` | 196 | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 4.07 |
| `fleetc208pdwindow` | 208 | 1x prefill TP8 EP8 + 1x decode TP8 EP8 | 16 | 20 | 4.07 |
<!-- points -->

## Recipe format

```yaml
fleetc40example:
  roles:
    prefill:
      base: tp8c32peerspg
      workers: 1
      args: {speculative-dspark-block-size: 6, disable-decode-cuda-graph: true}
    decode:
      base: tp8c8pepre
      workers: 3
      args: {speculative-dspark-block-size: 6, disable-prefill-cuda-graph: true}
  router: {kind: custom, module: pd_admission, params: {cap: 4}}
  client: dedicated
```

Each role starts from a recipe in [points.yaml](points.yaml) and applies explicit `args` and `env` overrides. `null` removes a setting. `deepgemm` selects a pinned overlay for that role. Besides the settings admitted for single workers, a role may set its parallelism, cache and disaggregation plumbing, listed in [fleet_render.py](fleet_render.py). Disaggregated roles get Mooncake transfer over multi-node NVLink. All roles share one DSpark depth and one attention tensor-parallel width. Precision and acceptance controls stay locked.

At launch the values `{HOST_IP}`, `{HEAD_IP}`, `{WORKER}`, `{KV_MASTER}`, `{ROUTER_NOTIFY}` and `{DECODE_HOSTS}` are replaced by the addresses of that placement. `{DECODE_HOSTS}` is the share of decode hosts assigned to a prefill worker.

## Routers

A point has one fixed router configuration. The timed and native deployments run the same one, and no router accepts policy changes at run time.

- `sgl-router` runs the router in the container image with extra `args` and optional `buckets`.
- `pool` runs [fleet/pool_router.py](fleet/pool_router.py) for aggregated workers. Requests wait in one queue until the named `policy` from [fleet/policies](fleet/policies) assigns a worker. A policy error stops the deployment.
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
