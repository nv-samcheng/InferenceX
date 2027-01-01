# GLM-5.3-Flash NVFP4 on GB300

[Chart reference](chart-launch.json) · [Client requirements](agentx.txt) · [Matrix](../../../../../../../../configs/glm53-runtime-review.yaml)

Use the [SGLang profile](https://github.com/nv-samcheng/sglang/blob/afdf6e3e7c0a344443b338512d9b0a595a716603/python/sglang/srt/presets/glm53_flash.py)
with [sgl-nvidia-mega](https://github.com/nv-samcheng/sgl-nvidia-mega/tree/dea672abd64e36621de78c7bc64683d83dcee6e2).
TP8 and TP16 share the `gb300-tp8-c1` preset. The `tp16-c1` profile selects the TP16 defaults
when SGLang loads. Explicit environment settings take precedence.

Install the linked SGLang and Mega revisions at image build time. Bind both matrix image
placeholders to that same immutable image with stock Dynamo `1.9.0.dev20261210`.
Verify the image digest and the installed packages before launch. The base image, overlay
and patch fields in `chart-launch.json` describe a separate deployment. Do not apply those
overlays or the Dynamo patch to this image. The packaged runtime still uses its built-in hooks.

Select the dedicated launcher with AgentX 1.0.14 and its pinned wheel. The general harness policy in this checkout
selects a later version and is outside this experiment.

From inferencex-e2e with the srt-slurm submodule initialized, use the following to inspect unbound recipes.

```bash
uv run --locked --extra recipes infx generate \
  --config-file configs/glm53-runtime-review.yaml \
  --config-key 'glm5.3flash-fp4-gb300-dynamo-sglang-agentic-*' \
  --output-dir ./glm53-cache-defaults
```

TP4, TP8 and TP16 use one aggregate worker at concurrency one. C61 uses two TP2 prefill and four TP4 decode workers.
Use four GB300 GPUs per node. Preserve the embedded NextN checkpoint.
Let each framework choose its default compiler and JIT cache directories. Start with a clean,
writable home directory and leave cache path overrides unset in the launcher and container.
This applies to aggregate, prefill and decode workers in both timed and native runs.
Keep the model KV cache and HiCache settings in the recipes.
Run the pinned Weka trace for 3600 seconds plus drain. Keep real draft tokens and match-expected 3.6 for timing.
Use EVAL_ONLY=true and remove simulation for separate native checks. Treat any shorter trial as a screen.
