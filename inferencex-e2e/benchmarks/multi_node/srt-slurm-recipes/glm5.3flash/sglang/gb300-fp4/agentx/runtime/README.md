# GLM-5.3-Flash NVFP4 on GB300

[Deployment pins](chart-launch.json) · [Client requirements](agentx.txt) · [Matrix](../../../../../../../../configs/glm53-runtime-review.yaml)

Use the [SGLang profile](https://github.com/nv-samcheng/sglang/blob/afdf6e3e7c0a344443b338512d9b0a595a716603/python/sglang/srt/presets/glm53_flash.py)
with [sgl-nvidia-mega](https://github.com/nv-samcheng/sgl-nvidia-mega/tree/dea672abd64e36621de78c7bc64683d83dcee6e2).
TP8 and TP16 share the `gb300-tp8-c1` preset. The `tp16-c1` profile selects the TP16 defaults
when SGLang loads. Explicit environment settings take precedence.

Bind both image placeholders to the same pinned base image and verify the full-package overlay
against `chart-launch.json`. Use `overlay_sha256` for C1, including its guarded Dynamo patch.
Use `c61_overlay_sha256` for disaggregated workers with the stock Dynamo handler.
Both overlays install the same SGLang and Mega packages.

Select the dedicated launcher with AgentX 1.0.14 and its pinned wheel. The general harness policy in this checkout
selects a later version and is outside this experiment.

From inferencex-e2e with the srt-slurm submodule initialized, use the following to inspect unbound recipes.

```bash
uv run --locked --extra recipes infx generate \
  --config-file configs/glm53-runtime-review.yaml \
  --config-key 'glm5.3flash-fp4-gb300-dynamo-sglang-agentic-*' \
  --output-dir ./glm53-tp16-preset
```

TP4, TP8 and TP16 use one aggregate worker at concurrency one. C61 uses two TP2 prefill and four TP4 decode workers.
Use four GB300 GPUs per node and isolated compiler caches per role and phase. Preserve the embedded NextN checkpoint.
Run the pinned Weka trace for 3600 seconds plus drain. Keep real draft tokens and match-expected 3.6 for timing.
Use EVAL_ONLY=true and remove simulation for separate native checks. Treat any shorter trial as a screen.
