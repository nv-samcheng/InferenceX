# Amazon Ergo FP4 native validation

Use a separate deployment of the same release and the same point for validation. Start a fresh server with `ergo_build=1`, `ergo_mode=native` and `EVAL_ONLY=true`. Keep the same model snapshots, client concurrency, TP, EP, engine options and code revisions as the timed AgentX job. The native launch strips simulated acceptance controls. Every rank records launch evidence and the head records the resolved server parameters. The validation client calls `server.py verify` before sending requests.

## Prepare the clients

[BUILD_INPUTS.md](../BUILD_INPUTS.md) already builds these inputs with the timed client. Only for a separate Native input build, run the following in Bash from the pinned InferenceX checkout on a networked Linux ARM64 host. Supply absolute paths for the shared root `R` and an empty local build directory `BUILD`. Use local temporary storage for the Python environments. Keep the eval datasets, prompts, samples, logs and raw responses outside source control.

```bash
set -eo pipefail
umask 077
cd inferencex-e2e
export IX_ROOT="$PWD"
source benchmarks/check_env.sh
check_env_vars R BUILD
Q="$IX_ROOT/../experimental/ergo_fp4/quality"
QA_ROOT="$R/integration/$(git rev-parse HEAD)/quality"
mkdir -p "$QA_ROOT" "$BUILD"
bash "$Q/build_eval.sh" "$IX_ROOT" "$BUILD/lm" "$QA_ROOT/eval-r1"
cmp "$Q/eval-requirements.txt" "$BUILD/lm/installed.txt"
cp "$BUILD/lm/installed.txt" "$QA_ROOT/eval-r1/installed.txt"
python3 -IB "$Q/prepare_data.py" fetch "$BUILD/raw"
"$BUILD/lm/venv/bin/python" -IB "$Q/prepare_data.py" build "$BUILD/raw" "$IX_ROOT" "$QA_ROOT/data" > "$QA_ROOT/data-receipt.json"
PYTHONPATH="$IX_ROOT" "$BUILD/lm/venv/bin/python" -B "$Q/prepare_speed.py" --output-dir "$QA_ROOT/speed"
(cd "$QA_ROOT/speed" && echo '94870ae8db8116713b03bc390825bc53a9d24bd9c2f36f29ea5b95ed9ca7640a  speedbench_coding.jsonl' | sha256sum -c -)
(cd "$QA_ROOT/data" && sha256sum -c hf_home.tar.sha256)
(cd "$QA_ROOT/eval-r1" && sha256sum -c runtime.tar.sha256)
git rev-parse HEAD > "$QA_ROOT/InferenceX.txt"
(cd "$QA_ROOT" && find . -type f ! -name QA_SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > QA_SHA256SUMS)
(cd "$QA_ROOT" && sha256sum --strict -c QA_SHA256SUMS)
```

The SPEED-Bench preparer uses the pinned test shards and verifies the official ordered prompt digest. The full preparer is also available from `inferencex-e2e` with `uv run --no-project --exclude-newer PT12H --python 3.12 --with datasets --with numpy --with pandas --with tiktoken python -m infx.bench.speedbench --output-dir "$QA_ROOT/speed"`. Use one preparer per new directory. The [GSM8K and GPQA preparer](DATA.md) checks the OpenAI Parquet files and the GPQA authors' Diamond CSV against pinned digests. It validates the task inputs and both seeded GPQA permutations after loading the offline cache.

The prepared SPEED-Bench coding set must contain all 80 prompts with the digest in `infx/bench/speedbench.py`. The evaluation environment uses the lm-evaluation-harness revision in `infx/bench/eval/lm_eval.py`. The offline wrapper runs that module's `run` implementation with the installed harness, then stages its outputs and invokes the InferenceX validator with the requested concurrency. The client loads only local data during the job.

## Execute and verify

The [Slurm runbook](../RUN_ON_SLURM.md) invokes the following commands on the selected client host, first during staging and then after `server.ready`. They require the environment and per-job directories set by that runbook. The job verifies the release manifest and the main and draft revisions. Include this directory in the staged release at `$RELEASE/quality`, beside `check_env.sh`, `client.sha256`, `infx-client.tar.gz` and `server.py`. Run validation on an otherwise idle server. Do not send health-generation probes or any additional generation traffic during the gate.

```bash
bash "$RELEASE/quality/client_quality.sh" stage
bash "$RELEASE/quality/client_quality.sh" run
```

1. Native SPEED-Bench replays 80 streaming completion requests at concurrency 64 with maximum length 4096. The generation role selects the same [standard DSpark curve](../../../inferencex-e2e/infx/golden_al_distribution/ergo-mxfp8__dspark__ergo-dspark__probabilistic-default.yaml), depth and thinking mode as timed replay. `speed.sh` passes that identity into the isolated AgentX 1.0.15 client. Acceptance length is generated tokens minus completed requests divided by verification steps, using the before and settled-after counter deltas. The measured-to-golden ratio rounded to four decimals must be 0.95 through 1.05 inclusive. This checkout's underlying `al-gate` CLI reports measured verdicts without failing the process. The release wrapper requires `pass`, checks the request counts, counters, client version and curve digest, and stops before evaluation on any failure or timeout.
2. The client then runs all 1,319 GSM8K cases. Both strict match and flexible extraction must reach 0.90. A single eval concurrency of at least 16 requires GPQA Diamond in the same lm-eval invocation. The eval concurrency is the measured client concurrency of the point, whichever MI355X row the result is compared with. Its 198 questions run twice with shuffled choices and require strict match of at least 0.80. The client uses the standard InferenceX request limit of 262144 for GPQA on Ergo. The original SRT recipe caps generation at 131072 tokens. Retain that deployment setting and inspect any length-limited responses.
3. Successful runs require both client processes to exit successfully and `$RUN/quality/quality.json` to contain `"status": "pass"`. A missing report counts as incomplete. When comparing to the timed run, verify the same recipe fingerprint, code revisions and server arguments. Confirm identical effective engine settings except for simulated acceptance and placement. Never use native evaluation requests to calculate AgentX performance.

The SPEED-Bench timeout is 1,800 seconds. The combined GSM8K/GPQA call and each request in it use the [upstream 14,400-second timeout](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/infx/bench/eval/lm_eval.py#L31). The job's wall time remains an independent upper bound. Timing out does not waive any gate.

For [fleet points](../FLEET.md) requests go through the router and counters are summed over every generating worker. `eval_requests_per_worker` in the report shows the evaluation traffic of each worker, and a worker without traffic fails the audit.

### Optional GPQA limit audit

The native server records the two launch controls `SGLANG_LOG_ERGO_NATIVE_LIMITS` and `SGLANG_MAX_NEW_TOKENS_LIMIT` from the spawned server process. Check `native_limits` in each rank's launch evidence against the intended environment. A JSON null means the key was absent at launch. An inherited launch value does not establish the effective limit inside a tokenizer worker. Check the per-request diagnostic separately. Missing markers leave that diagnostic unverified.

For points that explicitly set `SGLANG_LOG_ERGO_NATIVE_LIMITS=1`, the head server records counts and lengths for non-streaming requests with a 262,144-token request limit. This diagnostic leaves generation limits and official evaluation unchanged. After both jobs have stopped, run the following from the InferenceX checkout. Supply the two absolute run directories as `TIMED` and `NATIVE`. This example uses two serving hosts and includes GPQA.

```bash
set -eo pipefail
source inferencex-e2e/benchmarks/check_env.sh
check_env_vars TIMED NATIVE
diag=experimental/ergo_fp4/diagnostics
python3.11 -B "$diag/test_native_limits.py"
python3.11 -B "$diag/native_limits.py" --expected 0 "$TIMED/server.log" "$TIMED/server-rank1.log"
python3.11 -B "$diag/native_limits.py" --expected 396 "$NATIVE/server.log" "$NATIVE/server-rank1.log"
```

Expect zero markers in native runs without GPQA. Inspect counts at the cap, unknown finish reasons, requests below the cap with a length stop and any missing, malformed or duplicate markers. A valid count does not establish accuracy, unique question coverage or speculative acceptance. Use the official native report for those checks.

For a **fleet** Native run with GPQA, use the following instead of the single-worker Native command. Run it on the complete directory after shutdown, without changing the deployment to enable logging.

```bash
python3.11 -B "$diag/test_fleet_native_limits.py"
python3.11 -B "$diag/fleet_native_limits.py" "$NATIVE"
```

The fleet diagnostic binds the layout and GPQA report to the Native job. It checks each aggregate or decode head against its own admissions, counting each request once across its eight attention ranks. `server.log` belongs to the first generating head, not necessarily rank zero. One-token prefill handoffs are counted separately, never as answers. Inspect `answer_counts` for `length_at_cap` separately from `stop_at_cap`; reaching the limit does not itself prove a length stop. Exit 0 means the marker counts agree, 1 means missing or inconsistent evidence (including logging disabled), and 2 means invalid or unsupported inputs. An empty count with logging disabled means **unknown**. Markers have no question identifiers; these checks cannot detect a missing marker replaced by a duplicate on the same worker and do not affect scoring.

For offline verification, set `RUN` to the collected native run directory, and `RELEASE` to the matching staged release. Use the Python 3.11 AgentX client environment with the same InferenceX revision. The audit reads existing artifacts without launching inference or rewriting results.

```bash
python3.11 -B "$RELEASE/server.py" verify --run-dir "$RUN" --mode native
PYTHONPATH="$IX_ROOT" python3.11 -B "$RELEASE/quality/quality.py" audit "$RUN"
(cd "$RUN/quality/eval" && PYTHONPATH="$IX_ROOT" python3.11 -B -m infx.evals.validate_scores \
  --expected-concs "$(python3.11 -c 'import json; print(json.load(open("meta_env.json"))["conc"])')")
```

To check a matched pair of deployments, set `TIMED_RUN` to the collected AgentX directory. The comparison verifies both services, their rendered command lines, recipe fingerprints, per-rank build receipts and the native verdict. For source builds, all ranks across both jobs must agree on source commits and archives, Python and image revisions, wheel hashes, installed package file counts and digests, Rust extensions and build script hash. Check the AgentX score and timing window separately.

```bash
PYTHONPATH="$IX_ROOT" python3.11 -B "$RELEASE/quality/compare_runs.py" "$TIMED_RUN" "$RUN"
```
