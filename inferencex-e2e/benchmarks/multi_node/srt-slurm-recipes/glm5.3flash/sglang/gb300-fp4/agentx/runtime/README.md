# GLM-5.3-Flash NVFP4 on GB300

Use the [four-point config](../../../../../../../../configs/glm53-runtime-review.yaml) to review the recipes with
[SGLang `41d59c3c75`](https://github.com/nv-samcheng/sglang/tree/41d59c3c754b59d431a826b844988bc6f81f24a2) and
[MegaKernel `ffc4fd0ee4`](https://github.com/nv-samcheng/sgl-nvidia-mega/tree/ffc4fd0ee43ab6f54ec93c7b7dd4dbc95df11cac).
This config is separate from the production sweep in `nvidia-master.yaml`.

**Image pending.** Both entries use a `registry.invalid` placeholder. Before
launch, pin the same built image by digest in both entries and confirm its
installed SGLang version. Give each job and phase a fresh, writable
`/ax/cache` mount on each node. No source overlay is needed.

| Point | Recipe | Workers | GPUs | Profile |
| --- | --- | --- | ---: | --- |
| TP4 C1 | [override_tp4_conc1](agg-mk-variants.yaml) | 1 × TP4 | 4 | `tp4-c1` |
| TP8 C1 | [override_tp8_conc1](agg-mk-variants.yaml) | 1 × TP8 | 8 | `tp8-c1` |
| TP16 C1 | [override_tp16_conc1](agg-mk-variants.yaml) | 1 × TP16 | 16 | `tp16-c1` |
| C61 | [override_2p4d_tp2_tp4_c61](disagg-variants.yaml) | 2 × TP2 prefill and 4 × TP4 decode | 20 | `c61` |

The [SGLang presets](https://github.com/nv-samcheng/sglang/blob/41d59c3c754b59d431a826b844988bc6f81f24a2/python/sglang/srt/presets/glm53_flash.py)
select kernel defaults before the first worker import. TP8 and TP16 share
`gb300-tp8-c1` and select different implementations through
`SGLANG_GLM53_FLASH_PROFILE`. C61 prefill has no decode preset. Explicit
overrides take priority. Check the resolved switches in the startup log.

Generate from `inferencex-e2e/` with the pinned srt-slurm submodule installed.

```bash
uv run --locked --extra recipes infx generate \
  --config-file configs/glm53-runtime-review.yaml \
  --config-key 'glm5.3flash-fp4-gb300-dynamo-sglang-agentic-*' \
  --output-dir ./glm53-runtime-review
```

InferenceX supplies the timed speculative acceptance settings. Native evaluation
uses `EVAL_ONLY=true` and clears simulation. Verify the 3,600-second send
interval, drain, kernel execution and native evaluation on the final image.
