# GLM-5.3-Flash NVFP4 on GB300 (n16b)

Scope — full run candidate.

[Deployment identity and changes](chart-launch.json) · [Client requirements](agentx.txt) · [Matrix](../../../../../../../../configs/glm53-runtime-review.yaml)

Use SGLang `fd6514effe2aa8f1e995f5bf94333b7c36aa7dfa` and sgl-nvidia-mega `dea672abd64e36621de78c7bc64683d83dcee6e2`.
This configuration uses a full-package source overlay on the pinned base image. The pinned overlay also includes [a guarded Dynamo change](dynamo-early.json). Both arms require the same overlay. Only the enabled aggregate worker releases the redundant prompt reference early within the request.
Bind both image placeholders to the same verified local image. Check the image and any overlay against chart-launch.json.
Select the dedicated launcher with AgentX 1.0.14 and its pinned wheel. The general harness policy in this checkout
selects a later version and is outside this experiment.

From inferencex-e2e with the srt-slurm submodule initialized, use the following to inspect unbound recipes.

```bash
uv run --locked --extra recipes infx generate \
  --config-file configs/glm53-runtime-review.yaml \
  --config-key 'glm5.3flash-fp4-gb300-dynamo-sglang-agentic-*' \
  --output-dir ./glm53-n16b
```

TP4, TP8 and TP16 use one aggregate worker at concurrency one. C61 uses two TP2 prefill and four TP4 decode workers.
Use four GB300 GPUs per node and isolated compiler caches per role and phase. Preserve the embedded NextN checkpoint.
Run the pinned Weka trace for 3600 seconds plus drain. Keep real draft tokens and match-expected 3.6 for timing.
Use EVAL_ONLY=true and remove simulation for separate native checks. Treat any shorter trial as a screen.
