# Amazon Ergo FP4 with SGLang on GB300 NVL72

**[Reproduce the six GB300 AgentX profiles](../../inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/ergo/sglang/gb300-fp4/agentx/runtime/README.md)** with [review.py](review.py). The full catalog below includes controls and additional experiments.

Use one named point from [points.yaml](points.yaml) for both timed inference and native quality. Each point specifies an InferenceX SRT template, client concurrency and optional server overrides. The templates come from the [GB300 Ergo SRT variants](../../inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/ergo/sglang/gb300-fp4/agentx/agg-variants.yaml) and the corresponding [master search space](../../inferencex-e2e/configs/nvidia-master.yaml). These standalone recipes leave the production matrix unchanged.

The renderer merges the template and overrides using InferenceX's SRT merge rules. It resolves the [golden DSpark acceptance curve](../../inferencex-e2e/infx/golden_al_distribution/README.md) from the resulting block size and thinking mode. AgentX uses the real draft token with simulated acceptance. Native validation removes the simulation controls. Both deployments use the original model checkpoints, BF16 activations, FP32 LM head, FP8 E4M3 full-attention cache and BF16 sliding-window cache.

The [InferenceX curve selector](../../inferencex-e2e/infx/golden_al_distribution/identities.yaml#L40-L51) matches model prefix `ergo` and method `dspark` to `ergo-mxfp8__dspark__ergo-dspark__probabilistic-block`. The MXFP8 label describes the upstream reference collection. The [GB300 serving recipe](../../inferencex-e2e/configs/nvidia-master.yaml#L9770-L9779) retains the original FP4 target and BF16 draft weights.

## Point selection

The number of simultaneous **AgentX clients** is the integer after `c` in the point key and may differ from the concurrency of the MI355X row it is compared with. The server can admit a different number of requests. When moving a recipe to another client count, resize `max-running-requests`, `cuda-graph-max-bs-decode` and the NVLink gather buffers together. The optional key `client: dedicated` or `client: colocated` overrides the template's client placement. For every point in `points.yaml`, TP and EP both equal the number of serving GPUs. The target, draft, prefill and decode all use that same group. A separate CPU client occupies another four-GPU host at some points. Those four reserved GPUs do no inference. Check `physical_gpus`, `allocated_gpus`, rank placement and the scorer denominator before comparing results.

[reviewed.yaml](reviewed.yaml) lists further serving arguments and environment settings admitted after review, each with its admitted values. Its `superseded` section names built-in combination rules that reviewed runtime code replaces when a listed setting is enabled. The renderer refuses settings that control precision, model identity, topology or acceptance. The optional key `deepgemm: NAME` selects a complete JIT header from the Mega wheel. The [variant name and file digests](deepgemm/variants.json) are part of the recipe fingerprint.

[FLEET.md](FLEET.md) describes points in [fleet.yaml](fleet.yaml) that serve through several routed workers, including disaggregated prefill and decode.

Choose one point per deployment. The suffix `baseline` selects [unmodified upstream sources](baseline_pins.json). Every other key selects the [optimized server pins](server_pins.json). Both use this InferenceX checkout for data, configuration, scoring and quality validation. The keys identify experiments. Eligibility for reporting requires the corresponding full profile, quality run, precision evidence and fresh-clone replay.

The short prefill graph configuration changes the prefill CUDA graph limit from 2,560 to 2,047 tokens. The default capture grid then ends at 1,792. This keeps the graph path below the default 2,048-token threshold for sequence parallelism. Several variants inherit this setting from a control. Inspect the resolved settings for the chosen key, verify the captured lengths in the server log and audit the executed arithmetic before accepting a result.

For C64, use `tp4c64baseline` for the upstream configuration and `tp8c64widebaseline` for a separate matched-topology test against `tp8c64wideshort`. Keep the two comparisons separate. Stock controls stay at the six MI355X concurrencies. Pass one stock score per MI355X target to [compare.py](compare.py).

| Point | Clients | TP = EP = serving GPUs | Allocated GPUs | Max running requests | DSpark block | Golden AL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tp8c1baseline` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp4c1meg` | 1 | 4 | 4 | 3 | 7 | 4.07 |
| `tp8c1off` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c1pepre` | 1 | 8 | 8 | 3 | 7 | 4.07 |
| `tp8c1proj` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c1prune` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c1stk` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c1stkgrouptwo` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c1stkmrrpre` | 1 | 8 | 8 | 3 | 7 | 4.07 |
| `tp8c1stkpre` | 1 | 8 | 8 | 1 | 7 | 4.07 |
| `tp8c4baseline` | 4 | 8 | 8 | 14 | 7 | 4.07 |
| `tp4c4fast` | 4 | 4 | 4 | 4 | 6 | 3.96 |
| `tp8c4eager` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4fastshort` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4gateshort` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4host` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4pe` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4pehostsix` | 4 | 8 | 8 | 4 | 6 | 3.96 |
| `tp8c4pehosttallseven` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4pehosttallsix` | 4 | 8 | 8 | 4 | 6 | 3.96 |
| `tp8c4pehost` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4pehostpre` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4pepre` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4petile` | 4 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c4sixshort` | 4 | 8 | 8 | 4 | 6 | 3.96 |
| `tp8c8baseline` | 8 | 8 | 8 | 14 | 7 | 4.07 |
| `tp8c8alignedshort` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8blockshort` | 8 | 8 | 8 | 8 | 8 | 4.28 |
| `tp8c8capshort` | 8 | 8 | 8 | 4 | 7 | 4.07 |
| `tp8c8fastshort` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8fastshortpre` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8gateshort` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8gateshortpre` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8paceshort` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8pe` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8pepre` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8petile` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8plain` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c8sixshort` | 8 | 8 | 8 | 8 | 6 | 3.96 |
| `tp8c8stackshort` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c16baseline` | 16 | 8 | 8 | 24 | 7 | 4.07 |
| `tp8c16capshort` | 16 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c16pgivshort` | 16 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c16pgivshortprexor` | 16 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c16pgivshortpre` | 16 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c16pgivspgpre` | 16 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c16pgshort` | 16 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c16pgshortpre` | 16 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c32baseline` | 32 | 8 | 12 | 36 | 7 | 4.07 |
| `tp4c32openplain` | 32 | 4 | 4 | 32 | 6 | 3.96 |
| `tp8c32holdplainshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32holdspfplainshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32paceplainshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32pacespfplainshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peerholdshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peershort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peershortpre` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peerswarshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peerswarshortpre` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peerwide` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peerwidepre` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32spfplainshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32stackplainshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32stackswarshort` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp8c32peerspg` | 32 | 8 | 12 | 32 | 7 | 4.07 |
| `tp4c64baseline` | 64 | 4 | 4 | 48 | 6 | 3.96 |
| `tp8c64widebaseline` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp4c64spf` | 64 | 4 | 4 | 64 | 6 | 3.96 |
| `tp4c64spfratio` | 64 | 4 | 4 | 64 | 6 | 3.96 |
| `tp8c64packed` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64packedpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64packedspf` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64packedspfpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spfswarivshort` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spfswarivshortpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spfswarshort` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spfswarshortpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64widechunkivshort` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64widechunkspfshort` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64wideshort` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64widespfshort` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64wideswarshort` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64wideswarshortpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64highivpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spghighiv` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spgivpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spgpre` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c64spgrep` | 64 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c1pecoal` | 1 | 8 | 8 | 3 | 7 | 4.07 |
| `tp8c9xorsplit` | 9 | 8 | 8 | 9 | 7 | 4.07 |
| `tp8c10xorsplit` | 10 | 8 | 8 | 10 | 7 | 4.07 |
| `tp8c17xorsplit` | 17 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c20xorsplit` | 20 | 8 | 8 | 16 | 7 | 4.07 |
| `tp8c36peerspg` | 36 | 8 | 12 | 36 | 7 | 4.07 |
| `tp8c8lowc` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c15lowc` | 15 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c25gatepause` | 25 | 8 | 8 | 20 | 7 | 4.07 |
| `tp8c26gatepause` | 26 | 8 | 8 | 20 | 7 | 4.07 |
| `tp8c26gatepausex` | 26 | 8 | 8 | 24 | 7 | 4.07 |
| `tp8c51hybrid` | 51 | 8 | 12 | 51 | 7 | 4.07 |
| `tp8c94stackd` | 94 | 8 | 12 | 64 | 8 | 4.28 |
| `tp8c94stackdten` | 94 | 8 | 12 | 64 | 8 | 4.28 |
| `tp8c94stackdthirteen` | 94 | 8 | 12 | 64 | 8 | 4.28 |
| `tp8c94stackbpf` | 94 | 8 | 12 | 64 | 7 | 4.07 |
| `tp8c27sparse` | 27 | 8 | 8 | 20 | 7 | 4.07 |
| `tp8c49hybrid` | 49 | 8 | 12 | 49 | 7 | 4.07 |
| `tp8c8lowcctl` | 8 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c15lowcctl` | 15 | 8 | 8 | 8 | 7 | 4.07 |
| `tp8c25ctl` | 25 | 8 | 8 | 7 | 7 | 4.07 |
| `tp8c51hybridctl` | 51 | 8 | 12 | 51 | 7 | 4.07 |
| `tp8c24sparse` | 24 | 8 | 8 | 7 | 7 | 4.07 |
| `tp8c24sparseoff` | 24 | 8 | 8 | 7 | 7 | 4.07 |
| `tp8c7lowc` | 7 | 8 | 8 | 8 | 7 | 4.07 |

## Controlled comparisons

Use the same point for AgentX and native evaluation. To compare two points, repeat both deployments with identical sources, image, models, trace and hardware topology except for the specific change under test. Record the absolute latency and both per-GPU rates for each trial. Changed placement, trace mix and graph scheduling can confound a comparison.

| Clients | Control | Variant | Deliberate change |
| ---: | --- | --- | --- |
| 1 | `tp8c1baseline` | `tp8c1off` | Runtime commits only. The recipe fingerprint is identical. |
| 1 | `tp8c1off` | `tp8c1prune` | Prune raw-tail FC2 flags. |
| 1 | `tp8c1prune` | `tp8c1proj` | Shard the draft commit projection across TP columns. |
| 1 | `tp8c1proj` | `tp8c1stk` | Enable the SM103 cluster top-p launch plan. |
| 1 | `tp8c1stk` | `tp8c1stkgrouptwo` | Persistent expert MMA unit group size from 4 to 2. |
| 4 | `tp8c4eager` | `tp8c4fastshort` | Breakable prefill CUDA graphs. |
| 4 | `tp8c4fastshort` | `tp8c4gateshort` | Token-major router GEMV and fused gate dispatch. |
| 8 | `tp8c8plain` | `tp8c8fastshort` | Breakable prefill CUDA graphs. |
| 8 | `tp8c8fastshort` | `tp8c8sixshort` or `tp8c8blockshort` | DSpark block size and the corresponding official acceptance curve. |
| 16 | `tp8c16pgshort` | `tp8c16pgivshort` | Prefill interval from 24 to 48 decode steps. |
| 32 | `tp8c32stackplainshort` | `tp8c32holdplainshort` | Prefill interval from 8 to 16 decode steps. |
| 32 | `tp8c32stackplainshort` | `tp8c32spfplainshort` | Shortest-prefill-first scheduling. |
| 32 | `tp8c32stackplainshort` | `tp8c32stackswarshort` | SWA host cache ratio from 0.04 to 0.32. |
| 64 | `tp8c64wideshort` | `tp8c64wideswarshort` | SWA host cache ratio from 0.04 to 0.16 under FCFS. |
| 64 | `tp8c64spfswarshort` | `tp8c64spfswarivshort` | Prefill interval from 0 to 8 decode steps. |
| 64 | `tp8c64wideshort` | `tp8c64widespfshort` | Shortest-prefill-first scheduling. |
| 64 | `tp8c64widespfshort` | `tp8c64spfswarshort` | SWA host cache ratio from 0.04 to 0.16. |
| 64 | `tp8c64widespfshort` | `tp8c64widechunkspfshort` | Prefill chunk from 16,384 to 8,192 tokens. |

### Additional controlled comparisons

| Clients | Control | Variant | Deliberate change |
| ---: | --- | --- | --- |
| 1 | `tp8c1stkpre` | `tp8c1stkmrrpre` | Increase server admission from 1 to 3, set maximum decode graph batch to 3 and disable attention TP gather. Keep one AgentX client. |
| 1 | `tp8c1stk` | `tp8c1stkpre` | Prebuild the SM103 cluster top-p plan. |
| 4 | `tp8c4fastshort` | `tp8c4host` | Use four threads for long fields and cache tokenizations from 64 characters. |
| 4 | `tp8c4fastshort` | `tp8c4pe` | Persistent experts for small batches with the TP8 MegaMoE fallback and FP32 rank reduction. |
| 4 | `tp8c4pe` | `tp8c4pehost` | Use four threads for long fields and cache tokenizations from 64 characters. |
| 4 | `tp8c4pehost` | `tp8c4pehostpre` | Prebuild the SM103 cluster top-p plan. |
| 4 | `tp8c4pe` | `tp8c4pepre` | Prebuild the SM103 cluster top-p plan. |
| 4 | `tp8c4pe` | `tp8c4petile` | Select the 16-row shared up-projection kernel at exactly 16 rows. |
| 8 | `tp8c8fastshort` | `tp8c8fastshortpre` | Prebuild the SM103 cluster top-p plan. |
| 8 | `tp8c8gateshort` | `tp8c8gateshortpre` | Prebuild the SM103 cluster top-p plan. |
| 8 | `tp8c8fastshort` | `tp8c8pe` | Persistent experts for small batches with the TP8 MegaMoE fallback and FP32 rank reduction. |
| 8 | `tp8c8pe` | `tp8c8pepre` | Prebuild the SM103 cluster top-p plan. |
| 8 | `tp8c8pe` | `tp8c8petile` | Select the 16-row shared up-projection kernel at exactly 16 rows. |
| 16 | `tp8c16pgshort` | `tp8c16capshort` | Server admission cap from 16 to 8, keeping 16 AgentX clients and a maximum decode graph batch of 16. |
| 16 | `tp8c16pgivshort` | `tp8c16pgivshortpre` | Prebuild the SM103 cluster top-p plan. Enable native limit counters in both modes. |
| 16 | `tp8c16pgshort` | `tp8c16pgshortpre` | Prebuild the SM103 cluster top-p plan. Enable native limit counters in both modes. |
| 32 | `tp8c32holdplainshort` | `tp8c32peerholdshort` | Sequence-parallel attention with replicated weights above the 4,096-token threshold (inclusive). |
| 32 | `tp8c32stackplainshort` | `tp8c32peershort` | Sequence-parallel attention with replicated weights above the 4,096-token threshold (inclusive). |
| 32 | `tp8c32peershort` | `tp8c32peershortpre` | Prebuild the SM103 cluster top-p plan. Enable native limit counters in both modes. |
| 32 | `tp8c32stackswarshort` | `tp8c32peerswarshort` | Sequence-parallel attention with replicated weights above the 4,096-token threshold (inclusive). |
| 32 | `tp8c32peerswarshort` | `tp8c32peerswarshortpre` | Prebuild the SM103 cluster top-p plan. Enable native limit counters in both modes. |
| 32 | `tp8c32peerswarshort` | `tp8c32peerwide` | Size all-reduce and norm staging by the local MegaMoE row width. |
| 32 | `tp8c32peerwide` | `tp8c32peerwidepre` | Prebuild the SM103 cluster top-p plan. Enable native limit counters in both modes. |
| 64 | `tp8c64widebaseline` | `tp8c64wideshort` | Runtime commits only. The recipe fingerprint is identical. |
| 64 | `tp8c64wideswarshort` | `tp8c64packed` | Pack DSpark Q for verify graph batch sizes of at least eight. |
| 64 | `tp8c64packed` | `tp8c64packedpre` | Prebuild the SM103 cluster top-p plan and split AIR top-p plan. Enable native limit counters in both modes. |
| 64 | `tp8c64spfswarshort` | `tp8c64packedspf` | Pack DSpark Q for verify graph batch sizes of at least eight. |
| 64 | `tp8c64packedspf` | `tp8c64packedspfpre` | Prebuild the SM103 cluster top-p plan and split AIR top-p plan. Enable native limit counters in both modes. |
| 64 | `tp8c64spfswarivshort` | `tp8c64spfswarivshortpre` | Prebuild the SM103 cluster top-p plan and split AIR top-p plan. Enable native limit counters in both modes. |
| 64 | `tp8c64spfswarshort` | `tp8c64spfswarshortpre` | Prebuild the SM103 cluster top-p plan and split AIR top-p plan. Enable native limit counters in both modes. |
| 64 | `tp8c64wideswarshort` | `tp8c64wideswarshortpre` | Prebuild the SM103 cluster top-p plan and split AIR top-p plan. Enable native limit counters in both modes. |

### Persistent experts and routed replicas

Use one optimized build for both arms. Keep the target, draft and all eight serving GPUs together on two four-GPU hosts. Keep FCFS and the prefill graph limit of 2,047. Each treatment below needs its own timed AgentX and standalone native runs. Preserve the same workload concurrency. At C4 the matched-depth comparisons isolate tile dispatch. A depth change also changes the official acceptance curve. Check both curves and report each configuration separately.

| Clients | Control | Treatment | Change |
| ---: | --- | --- | --- |
| 4 | `tp8c4pehost` | `tp8c4pehosttallseven` | Allow the 16-row persistent expert tile at depth 7 with AL 4.07. |
| 4 | `tp8c4pehostsix` | `tp8c4pehosttallsix` | Allow the same tile at depth 6 with AL 3.96. |
| 4 | `tp8c4pehost` | `tp8c4pehostsix` | Reduce draft depth from 7 to 6 with the larger tile disabled. |
| 4 | `tp8c4pehosttallseven` | `tp8c4pehosttallsix` | Reduce draft depth from 7 to 6 with the larger tile enabled. |
| 16 | `tp8c16pgivshortpre` | `tp8c16pgivshortprexor` | Enable eight replica slots per rank and balanced routing for 1–16 rows per rank. |

XOR dispatch with step voting in mode 2 applies only to eligible token-major calls with 1–8 rows per rank and at most 64 rows globally. Other eligible calls use the balanced gate without XOR or step votes. Check the logged schedule and row count for each worker. A schedule recorded during graph capture establishes the available path. Count actual replays separately.

At C4 verify that the 16-row tile is reached during decoding and that other sizes follow their original dispatch. `SGLANG_OPT_ERGO_PE8_COALESCED=1` separately enables coalesced transfers on the same persistent expert path for up to eight rows. At C16 the replica options form a single treatment. Check all eight workers for replica refreshes and verify the original expert payloads, including scales, after transfer in a separate diagnostic. Report the KV capacity in each arm. Replica routing and the persistent expert path cannot be enabled together.

### Cross-concurrency points

| Point | Base | Change |
| --- | --- | --- |
| `tp8c1pecoal` | `tp8c1pepre` | Enable coalesced transfers on the persistent expert path. |
| `tp8c9xorsplit`, `tp8c10xorsplit` | `tp8c16pgivshortprexor` | Admit as many requests as clients, set the prefill interval to 1 from two running requests, and select the `split-hints-e320` DeepGEMM variant. |
| `tp8c17xorsplit`, `tp8c20xorsplit` | `tp8c16pgivshortprexor` | Select the `split-hints-e320` DeepGEMM variant. |
| `tp8c36peerspg` | `tp8c32peerspg` | Admit 36 requests. |

The `split-hints-e320` variant changes warpgroup register budgets and two TMA cache hints for the 16-row MegaMoE kernel used with replica slots. Replica slots start empty and fill from live routing counts. Check that `server.log` records repeated `dynamic replica selection` rounds.

### Opt-in runtime features

The pinned runtime adds the following features. Each stays off unless a recipe sets its control. [reviewed.yaml](reviewed.yaml) lists the admitted values and the log message that shows a feature took effect. `qualify.py` flags a timed run that lacks an expected message. `check_combinations` in [render.py](render.py) refuses combinations that were not reviewed together. A recipe may move the sequence-parallel and peer exchange thresholds when [reviewed.yaml](reviewed.yaml) admits the new values and the capture grid keeps a bucket just below each threshold.

| Feature | Control | Log message |
| --- | --- | --- |
| Ergo: TP-sharded routed experts for small decode steps | `SGLANG_OPT_ERGO_TP_EXPERTS` | `Ergo TP experts enabled` |
| Ergo: fused attention chain for small verify steps | `SGLANG_OPT_ERGO_ATTN_CHAIN` | `Ergo attention chain on` |
| Ergo: per-row schedule for TP-sharded experts | `SGLANG_OPT_ERGO_TP_EXPERTS_SCHED` | `Ergo TP experts schedule enabled` |
| Ergo: low-batch non-MoE decode fusions | `SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP`, `SGLANG_OPT_ERGO_TP8_VOCAB_PUSH_INTO`, `SGLANG_OPT_ERGO_LM_HEAD_WARP_SPLITK`, `SGLANG_OPT_ERGO_SIDE_GLUE` | `Ergo LM head on warp split-K` |
| Ergo: request-owned DSpark verify tail | `SGLANG_OPT_ERGO_OWNER_TAIL` | `Ergo owner tail bound` |
| Ergo: row-sharded target verify for large decode steps | `SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS` | `Ergo SP verify on` |
| Scheduler: budgeted pausing of decoding requests and tail-budget admission gate | `SGLANG_OPT_ERGO_DECODE_PAUSE`, `SGLANG_OPT_ERGO_DECODE_PAUSE_DP`, `SGLANG_OPT_TAIL_BUDGET_GATE` | `Ergo decode pause enabled`; `Tail-budget gate enabled`; `Ergo decode pause runs per attention-DP group` |
| Scheduler: dual tail-budget policy for low concurrency | `SGLANG_OPT_ERGO_DECODE_PAUSE=lowc` |  |
| Ergo: parallel prompt encoding | `SGLANG_OPT_ERGO_BATCH_ENCODE_THREADS` |  |
| Ergo: FA4 context attention on SM103 | `SGLANG_OPT_ERGO_CTX_FA4` | `SM103 BF16 causal context using FA4` |
| Scheduler: exact load-back span for prefill ranking | `SGLANG_OPT_EXACT_LOAD_BACK_SPAN` |  |
| Cache: guard prompt-only retention after retraction and trim finished prefill windows | `--strip-thinking-cache`, `SGLANG_OPT_TRIM_FINISHED_PREFILL_SWA` |  |
| Cache: Ergo support in the direct Mooncake linker | `--enable-unified-cache-external-linker` |  |
| Scheduler: time-budgeted prefill chunking | `SGLANG_OPT_PREFILL_TIME_BUDGET` | `Prefill time budget enabled` |
| Disaggregation: shorter prefill loop for KV handoff | `SGLANG_OPT_TRTLLM_MHA_CTX_HOST_OFFSETS`, `SGLANG_OPT_DISAGG_PREFILL_FENCED_SEND`, `SGLANG_OPT_DISAGG_PREFILL_LATE_INTAKE_MS` | `PD prefill fenced last send on`; `PD prefill late intake on` |
| HiCache: extend the prefill host pool with decode host memory | `SGLANG_OPT_HICACHE_FABRIC_LENDERS`, `SGLANG_OPT_HICACHE_FABRIC_LEND_GB` | `HiCache fabric mapping`; `lending up to` |
| Ergo: wider attention all-reduce fusion | `SGLANG_OPT_ERGO_TP8_ATTN_AR_ROWS` |  |
| Ergo: MegaMoE across attention-DP groups | `SGLANG_OPT_ERGO_MEGA_MOE_DP`, `SGLANG_OPT_ERGO_DP_FAST_PATHS` |  |
| Ergo: request-owned verify tail inside attention-DP groups | `SGLANG_OPT_ERGO_DP_FAST_PATHS` |  |
| Ergo: row-sharded verify inside attention-DP groups | `SGLANG_OPT_ERGO_MEGA_MOE_DP` | `Ergo SP verify under attention DP: capturing` |
| Scheduler: token-weighted balancing across attention-DP groups | `SGLANG_DP_BALANCE_REQUEST_TOKENS` |  |
| Ergo: online expert placement learned from served traffic | `SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL` | `Ergo expert balance on` |
| Ergo: allow prefill-learned placement beside TP-sharded experts | `SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL` |  |
| Ergo: any decode graph bucket under attention DP | `SGLANG_OPT_ERGO_DP_ANY_BUCKET` |  |
| Scheduler: newest-first decode pausing | `SGLANG_OPT_ERGO_DECODE_PAUSE=newestfirst` |  |
| Scheduler: slack-aware decode pairing | `SGLANG_OPT_ERGO_DECODE_PAUSE=slackpair` |  |
| Ergo: per-token savings in sequence-parallel prefill | `SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS`, `SGLANG_OPT_ERGO_PREFILL_PEER_EMBED`, `SGLANG_OPT_ERGO_PREFILL_STRICT_NORMS`, `SGLANG_OPT_ERGO_PREFILL_LAST_ROWS`, `SGLANG_OPT_ERGO_CTX_FA4_WIDE`, `SGLANG_ERGO_SP_PEER_DIRECT_BF16` | `Ergo prefill savings` |
| Cache: checkpoint-aware KV retention | `SGLANG_OPT_KV_RETAIN_KEEP_BACK`, `SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO` | `kv_retention enabled` |
| Ergo: fused prefill and verify passes | `SGLANG_OPT_ERGO_FUSED_VERIFY` | `Fused prefill + verify on` |
| Ergo: hybrid expert- and tensor-parallel experts for small DP decode steps | `SGLANG_OPT_ERGO_WIDE_TP_EXPERTS` | `Ergo wide TP experts enabled` |
| Ergo: exact sparse FC2 for TP-sharded experts | `SGLANG_OPT_ERGO_SPARSE_W2` | `Ergo sparse W2 enabled` |

The `grid-combine-local` DeepGEMM variant adjusts register budgets, one TMA cache hint and a combine barrier for rank-local MegaMoE launches. The `wide-ep-group` variant applies the same tuning above eight expert-parallel ranks and confines each broadcast output row to the eight ranks of the sender's attention group. Scheduling features that spend a tail budget hold or pause a bounded share of requests. `qualify.py` reports P95 and P99 latencies, the longest TTFT and P90 E2E-normalized interactivity for every run.

### One-client alternative

Use `tp8c1pepre` to run one AgentX client with server admission and maximum decode graph batch both set to three. It uses persistent experts, the MegaMoE fallback, a prefill interval of one and breakable graphs through the 2,047-token limit. The renderer chooses the same SRT template as `tp8c4pepre` and sets benchmark concurrency from the C1 point key. Compare performance to `tp8c1stkpre` at C1 only. The two C1 recipes change multiple runtime settings together, so their difference cannot isolate one feature.

### Sequence-parallel prefill graphs

For each comparison, use the optimized build for both arms. Run the timed and native jobs separately for every arm. The graph treatment enables `SGLANG_OPT_ERGO_SP_PREFILL_GRAPH=1`, supplies an explicit capture grid and raises the prefill graph limit from 2,047 to 6,144 tokens. Report this as a combined change. The 16,384-token chunk limit is unchanged.

| Clients | Control | Variant | Deliberate change |
| ---: | --- | --- | --- |
| 16 | `tp8c16pgivshortpre` | `tp8c16pgivspgpre` | Enable prefill graphs through 6,144 with the prefill interval held at 48. |
| 32 | `tp8c32peerswarshort` | `tp8c32peerspg` | Enable prefill graphs through 6,144 with the peer path active from 4,096. |
| 64 | `tp8c64wideswarshortpre` | `tp8c64spgpre` | Enable prefill graphs through 6,144 under FCFS. |
| 64 | `tp8c64spgpre` | `tp8c64spgrep` | Replicate the BF16 shared expert on each rank. Keep FCFS and the 6,144-token graph limit. |
| 64 | `tp8c64spfswarivshortpre` | `tp8c64spgivpre` | Enable prefill graphs through 6,144 under shortest-prefill-first with interval 8. |
| 64 | `tp8c64spfswarivshortpre` | `tp8c64highivpre` | SWA host cache ratio from 0.16 to 0.56. |
| 64 | `tp8c64spgivpre` | `tp8c64spghighiv` | SWA host cache ratio from 0.16 to 0.56. |
| 64 | `tp8c64highivpre` | `tp8c64spghighiv` | Enable prefill graphs through 6,144 with SWA host cache ratio 0.56. |

Check all ranks for the 55 capture sizes at C16 and C64 or 56 at C32. Capture 2,047 so smaller requests cannot round into the sequence-parallel path at 2,048. At C32 capture 4,095 for the same reason at the peer exchange threshold of 4,096. Keep attention TP gather disabled. Audit actual live rows on every rank after padding, including the last rank and buffer reuse. Verify that padded rows do not enter expert dispatch and that the explicit FP32 addition is preserved. Count eager and graph forwards separately. A capture log alone cannot establish which path ran on a request.

For the sequence-parallel shared expert, `SGLANG_ERGO_SP_REPLICATED_SHARED=1` keeps a complete BF16 weight copy on each serving GPU. This trades memory for communication. Compare the KV pool sizes after weight loading and report any cache pressure or retractions. A full-width GEMM or a different split can change floating-point summation order. Keep the original computation and accumulation precision. All sequence-parallel graph recipes keep sequence-parallel prefill FFN norm fusion disabled to preserve the explicit FP32 addition in that path. Verify generated arithmetic before adding any fused alternative. The acceptance and accuracy checks complement an independent numerical audit.

The peer-attention option replicates BF16 QKV and output weights, adding about 18 GiB per rank. It changes how sequence-parallel ranks exchange projections and where the output projection rounds. Audit the full-width FP32 accumulation, BF16 boundary, rank layout and cache pressure. Record any changes in summation order and compare accuracy on a separate native deployment.

The persistent expert option uses a two-window schedule for one to eight decode or verify rows. The fused boundary carries a BF16 shared partial and an FP32 routed partial. Other shapes use the regular MegaMoE path. The smaller row reservation for local MegaMoE is incompatible with this boundary. Both the renderer and the runtime reject this combination.

Points ending in `pre` and `tp8c64spghighiv` move top-p plan construction into initialization. Report setup time separately and retain the entire official profiling window. At 16 or more clients these points also enable the [native limit diagnostic](quality/QUALITY.md#optional-gpqa-limit-audit). A difference between such a pair is the joint effect of the listed changes. Use the official native checks and audit the server logs in both modes. The counter emits no prompts or generated text.

To inspect the resolved topology, command and synthetic acceptance settings, set `POINT_BASE` to the chosen key and `REPORT` to a new file outside the checkout. Run from the InferenceX root with Python 3.11 and PyYAML.

```bash
set -eo pipefail
source inferencex-e2e/benchmarks/check_env.sh
check_env_vars POINT_BASE REPORT
export PYTHONPATH="$PWD/inferencex-e2e"
python3.11 -B experimental/ergo_fp4/render.py "$PWD" "$POINT_BASE" "$REPORT"
python3.11 -B experimental/ergo_fp4/test_points.py
python3.11 -B experimental/ergo_fp4/test_compare.py
python3.11 -B experimental/ergo_fp4/test_release.py
python3.11 -B experimental/ergo_fp4/test_fleet.py
(cd experimental/ergo_fp4 && python3.11 -B -m unittest test_attest)
```

## Prepare the build inputs

1. Follow [SOURCE_BUILD.md](SOURCE_BUILD.md) in an empty working directory. Use the reported InferenceX SHA and its two locked server revisions. Keep the resulting environment variables and fresh checkouts.
2. Set `R` to a new absolute shared directory mounted on all job hosts. Set `BUILD` to an empty absolute local build directory on a networked Linux ARM64 host with Python 3.11 or later, GCC, curl and GNU tar. Use local storage for package installation and trace preparation. Set `IX` and `RECIPE` on this host to the same clean checkout and recipe directory. Keep the build outputs outside the repositories.
3. Import the image from [RUN_ON_SLURM.md](RUN_ON_SLURM.md) on ARM64 with Enroot and provide the pinned target and draft checkpoints. The image import below pins the Linux ARM64 child manifest of that image index. The job needs four GB300 GPUs per host in a single NVL72 segment.

Run on the ARM64 host. For offline trace preparation, set `WEKA_ARCHIVE` to a previously verified `weka-resolved.tar` and `WEKA_DIGEST` to its SHA-256. This option regenerates all processed Arrow files from the original Hub snapshot. With both variables unset the script fetches the pinned revision. The client uses CPython 3.11.18, AgentX-Harness 1.0.14 and the pinned dependency set in [requirements-client.txt](requirements-client.txt). The installer checks the entire package list against that lock. The dataset preparer verifies the SHA-256 of the uncapped Weka source, the count of 393 sessions, their order and the digest of every processed Arrow shard. The preparer uses the pinned datasets JSON codec and the original chunk boundaries to handle individual records exceeding the PyArrow JSON reader limit. Reuse the same validated trace snapshot across points.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE IX_SHA R BUILD
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
dest="$R/integration/$IX_SHA/client"
mkdir -p "$R/images" "$R/integration/$IX_SHA"
mkdir "$dest" "$R/integration/$IX_SHA/inputs"
python3 -IB "$RECIPE/build_client.py" "$BUILD/client" \
    "$IX/inferencex-e2e/infx/bench/agentic/requirements.txt"
cp "$BUILD/client"/{runtime.tar,runtime.sha256,installed.txt} "$dest/"
(cd "$dest" && sha256sum -c runtime.sha256)
if [[ -n $WEKA_ARCHIVE || -n $WEKA_DIGEST ]]; then
    check_env_vars WEKA_ARCHIVE WEKA_DIGEST
    printf '%s  %s\n' "$WEKA_DIGEST" "$WEKA_ARCHIVE" | sha256sum -c -
    mkdir -p "$BUILD/inputs/hf"
    tar --no-same-owner -xf "$WEKA_ARCHIVE" -C "$BUILD/inputs/hf"
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi
HF_HUB_DISABLE_XET=1 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 \
    "$BUILD/client/venv/bin/python" -B "$RECIPE/prepare_data.py" "$BUILD/inputs"
cp "$BUILD/inputs"/{weka-processed.tar,weka-resolved.tar,weka.sha256,weka.json} "$R/integration/$IX_SHA/inputs/"
(cd "$R/integration/$IX_SHA/inputs" && sha256sum -c weka.sha256)
child=sha256:62920d25cf3931da0cf619614c7385b0fee91f8ba280094ca6fcfef4ab3bbe5f
enroot import -o "$R/images/base.sqsh" "docker://docker.io#lmsysorg/sglang@$child"
(cd "$R/images" && sha256sum base.sqsh > base.sha256)
```

Follow [quality/QUALITY.md](quality/QUALITY.md) to build the native quality environment and prepare its inputs under `$R/integration/$IX_SHA/quality`. Keep the checkpoint, client and quality inputs read-only during measurement. On a separate packing host, transfer only the two checksum manifests needed below and the server source bundle. Run from a clean checkout at the same InferenceX revision.

## Prepare the timed and native releases

Choose the point key in `POINT_BASE`. Set `GEN` to a new run generation such as `g1`. The example assumes the packing host can see the shared paths. The release tool verifies the three Git identities, checks archive hashes and includes the InferenceX client exported directly from that checkout. It appends `final` and `quality` to keep the two job directories separate. The client concurrency is the integer after `c`. The server's maximum active requests can differ.

```bash
set -eo pipefail
umask 077
source "$IX/inferencex-e2e/benchmarks/check_env.sh"
check_env_vars IX RECIPE IX_SHA R POINT_BASE GEN
if [[ $POINT_BASE == *baseline ]]; then
    check_env_vars BASELINE_BUNDLE
    bundle="$BASELINE_BUNDLE"
else
    check_env_vars BUNDLE
    bundle="$BUNDLE"
fi
test "$(git -C "$IX" rev-parse HEAD)" = "$IX_SHA"
export PYTHONPATH="$IX/inferencex-e2e"
python3.11 -c 'import yaml'
for mode in agentx native; do
    python3.11 -B "$RECIPE/prepare_release.py" "$POINT_BASE" "$mode" "$bundle" \
        "$R/integration/$IX_SHA/client/runtime.sha256" "$R/integration/$IX_SHA/inputs/weka.sha256" "$R/scripts/$GEN"
done
for key in "${POINT_BASE}final" "${POINT_BASE}quality"; do
    (cd "$R/scripts/$GEN/$key" && sha256sum -c --quiet SHA256SUMS && sha256sum SHA256SUMS)
done
```

The packing host needs Python 3.11 with PyYAML (tested with 6.0.2). Review each `reference/$key.json` for the fully resolved rank environment, topology, golden acceptance, template overrides and expected AgentX command. The standalone recipe fingerprint hashes the effective SRT configuration and benchmark environment. The release manifest and build receipts additionally identify source and binary inputs.

## Run and check

Run the [Slurm steps](RUN_ON_SLURM.md) separately for both keys with the corresponding manifest hashes. Each serving host builds both wheels from the supplied source bundle before starting SGLang. Use a fresh server, scratch directory and results directory per point. The front end serves direct HTTP on the head rank, through a router for fleet points. A dedicated client host, when configured, contributes zero serving GPUs.

The timed client uses the [AgentX profile](../../inferencex-e2e/docs/agentx-standalone.md) with an uncapped trace, the default seed and warmup, a 3,600-second warmup grace period and a 3,600-second profiling window. It checks the command against InferenceX replay generation, records the exact invocation and runs the InferenceX scorer. This standalone deployment has no power producer and sets `REQUIRE_POWER=0`. Do not report power efficiency from these runs.

For every point, check the profile phase duration, successful requests, errors, drain cancellations, build receipts and `client/status.json`. Require the official scorer and [native quality gates](quality/QUALITY.md) to pass, including SPEED-Bench, GSM8K and GPQA Diamond when applicable. Verify the two deployments with `quality/compare_runs.py`. Use only the resulting full-hour score files in [the MI355X comparison](COMPARE.md). A single GB300 measurement must meet the interactivity, total throughput, output throughput and P90 TTFT requirements of one MI355X row, at any client concurrency. Report coverage independently at levels 1, 2 and 3. Use `--uplift-percent 50` for the stretch objective and repeat `--baseline` once per unmodified SGLang control. The [comparison tool](COMPARE.md) checks the numerical criteria only.

### Verify the AgentX window

Set `TIMED_RUN` to the collected timed job directory. Check the configured 3,600 seconds, timer expiry and actual wall-clock timestamps independently. This example uses integer nanoseconds. It reports any shortfall, including sub-millisecond differences from timer scheduling. Preserve the unmodified scorer output and report deviations. Review any cancellations at grace timeout against the raw records. The request drain and the interval between the first and last successful responses are separate from the send window.

```bash
set -eo pipefail
(cd "${TIMED_RUN:?}/client" && sha256sum --quiet -c SHA256SUMS)
python3.11 -IB - "$TIMED_RUN/client" <<'PY'
import json, re, sys
from pathlib import Path

root = Path(sys.argv[1])
status = json.loads((root / "status.json").read_bytes())
meta = json.loads((root / "metadata.json").read_bytes())
assert status["job_id"] == meta["job_id"] and status["point"] == meta["point"]
assert status["replay_rc"] == status["score_rc"] == 0 and status["signal"] is None
args = meta["argv"]
assert args.count("--benchmark-duration") == 1
assert args[args.index("--benchmark-duration") + 1] == meta["env"]["DURATION"] == "3600"
log = (root / ("conc_" + meta["env"]["CONC"]) / "benchmark.log").read_text()
assert re.search(r"Phase profiling \(profiling\) started .*target: 3600\.0s duration", log)
assert re.search(r"Timeout of [\d.]+s elapsed for event 'profiling phase sending'", log)
record, = re.findall(r"PhaseRecordsStats\(phase=CreditPhase.PROFILING,.*", log)
fields = dict(re.findall(r"\b(\w+)=(\d+|True|False)\b", record))
assert fields["timeout_triggered"] == "True" and fields["was_cancelled"] == "False"
start, stop, end = (int(fields[k]) for k in ("start_ns", "sent_end_ns", "requests_end_ns"))
assert start < stop <= end
sent, = re.findall(r"Phase profiling \(profiling\) sending complete \| sent=([\d,]+)", log)
completed = int(fields["final_requests_completed"])
cancelled = int(fields["final_requests_cancelled"])
assert int(sent.replace(",", "")) == completed + cancelled
assert completed > 0 and fields["final_request_errors"] == "0"
assert not cancelled or fields["grace_period_timeout_triggered"] == "True"
print(status["job_id"], "completed", completed, "cancelled", cancelled, "send_ns", stop - start,
      "offset_ns", stop - start - 3600 * 10**9, "drain_ns", end - stop)
PY
```
