"""Validate the deployable Ergo matrix without requesting an allocation."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from infx.bench.agentic.run import Plan
from infx.bench.agentic.venv import REQUIREMENTS, Runtime, bootstrap
from infx.bench.env import BenchError
from infx.bench.eval import lm_eval
from infx.bench.eval.context import EvalContext
from infx.launch.drivers.srt.run import SrtRun
from infx.launch.request import MultiNodeRequest
from infx.matrix.generate import select_matrix_evals
from infx.results.agentic import _gpu_shape, _validate_kv_offload_env
from infx.srt_slurm.generate import generate_recipes, point_environment
from infx.srt_slurm.synthetic_acceptance import acceptance_length

ROOT = Path(__file__).resolve().parents[3]


def test_ergo_production(tmp_path: Path) -> None:
    manifest = generate_recipes(
        config_keys=["ergo-fp4-gb300-sglang*"],
        config_files=[ROOT / "configs/nvidia-master.yaml"],
        runner_file=ROOT / "configs/runners.yaml",
        output=tmp_path,
    )
    points = []
    for item in manifest["recipes"]:
        point = item["matrix"]
        recipe = yaml.safe_load((tmp_path / item["file"]).read_text())
        (conc,) = point["conc"]
        points.append(conc)
        plan = Plan.from_env({**recipe["benchmark"]["env"], "PORT": "8000"})
        assert plan.replay.duration == point["duration"] == 3600
        assert plan.replay.concurrency == conc
        assert recipe["benchmark"]["concurrencies"] == [conc]
        assert recipe["model"]["container"] == "ergo-sglang:gb300-ttft16-v2"
        assert recipe["resources"] == {"gpu_type": "gb300", "gpus_per_node": 4}
        for role, spec in recipe["roles"].items():
            args = spec["args"]
            tp = 16 if role == "decode" else 8
            assert args["tensor-parallel-size"] == args["expert-parallel-size"] == tp
            assert args["dtype"] == "bfloat16" and args["enable-fp32-lm-head"]
            assert args["kv-cache-dtype"] == "fp8_e4m3"
            assert args["swa-kv-cache-dtype"] == args["speculative-draft-kv-cache-dtype"] == "bf16"
            assert (
                args["speculative-draft-model-revision"]
                == "dd6ea892381880c614a3b6167efb37ebd6dc781f"
            )
            assert "speculative-draft-model-quantization" not in args
            if role == "prefill" or conc == 96:
                assert args["enable-hierarchical-cache"]
            if conc in (16, 32):
                assert args["unified-cache-external-linker-backend"] == "mooncake"
                assert spec["workers"] == 2
        env = point_environment(point)
        request = MultiNodeRequest.from_env(
            {
                **env,
                "RUNNER_NAME": "gb300-nv",
                "GITHUB_WORKSPACE": str(tmp_path),
                "RESULT_FILENAME": point["exp-name"],
            }
        )
        run = SrtRun(None, None, request, None, env, None, None)
        assert run.packaged_ergo
        client = recipe["benchmark"]["env"]
        assert client.get("KV_P2P_TRANSFER") == ("mooncake" if conc == 192 else None)
        assert plan.output_dir == Path("/logs")
        expected_gpus = {1: 8, 16: 16, 32: 16, 96: 8, 192: 24}[conc]
        assert _gpu_shape(client)[1] == expected_gpus
        assert _validate_kv_offload_env(client) == (
            point["kv-offloading"],
            point.get("kv-offload-backend"),
        )
        assert point["node-count"] == expected_gpus // 4 + (conc != 1)
        assert recipe["benchmark"].get("placement", {}).get("node", "head") == (
            "head" if conc == 1 else "dedicated"
        )
        for role in ("PREFILL", "DECODE"):
            tp = "16" if conc == 192 and role == "DECODE" else "8"
            assert client[f"{role}_TP"] == client[f"{role}_EP"] == tp
        assert acceptance_length(recipe, "sglang", env) == (4.07 if conc <= 32 else 4.28)
        assert acceptance_length(recipe, "sglang", {**env, "EVAL_ONLY": "true"}) is None
        emitted = json.dumps([recipe, item])
        for token in (
            "SGLANG_",
            "TORCH_EXTENSIONS_DIR",
            "CACHE_DIR",
            "CUDA_CACHE_PATH",
            "PYTHONPATH",
            "setup_script",
            "sitecustomize",
            "pip install",
            "git apply",
            "LD_PRELOAD",
            "/home/",
            "/scratch",
            ".patch",
            ".tar.gz",
            ".cache/",
        ):
            assert token not in emitted
    assert sorted(points) == [1, 16, 32, 96, 192]
    rows = [item["matrix"] for item in manifest["recipes"]]
    for mode in ("default", "all", "subset"):
        selected = select_matrix_evals(deepcopy(rows), mode=mode, root=ROOT)
        assert sorted(row["eval-conc"] for row in selected if row["run-eval"]) == sorted(points)
        assert all(row["conc"] == [row["eval-conc"]] for row in selected)


def test_image_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = Runtime(tmp_path)
    monkeypatch.setenv("INFX_AGENTX_PREBUILT", "1")
    with pytest.raises(BenchError, match="Missing"):
        bootstrap(runtime)
    marker = runtime.root / "image-requirements.txt"
    marker.write_bytes(REQUIREMENTS.read_bytes())
    with pytest.raises(BenchError, match="does not match"):
        bootstrap(runtime)
    runtime.python.parent.mkdir(parents=True)
    for program in (runtime.python, runtime.agentx, runtime.hf):
        program.touch(mode=0o755)
    assert bootstrap(runtime) == 0
    marker.write_text("stale")
    with pytest.raises(BenchError, match="does not match"):
        bootstrap(runtime)


ERGO = {"MODEL_PREFIX": "ergo", "FRAMEWORK": "sglang", "IS_AGENTIC": "1", "PRECISION": "fp4"}


@pytest.mark.parametrize("conc", [1, 16, 32, 96, 192])
@pytest.mark.parametrize("effective", [396, 395])
def test_ergo_native_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conc: int, effective: int
) -> None:
    calls = []

    def record(argv, environ, **_kwargs):
        calls.append(argv)
        assert "PYTHONPATH" not in environ
        result = {
            "n-samples": {"gsm8k": {"effective": 1319}, "gpqa_diamond": {"effective": effective}},
            "results": {
                task: {"exact_match,strict-match": 0.9} for task in ("gsm8k", "gpqa_diamond")
            },
        }
        (tmp_path / "results.json").write_text(json.dumps(result))
        return 0

    monkeypatch.setattr(lm_eval.proc, "call", record)
    ctx = EvalContext(
        "http://localhost",
        "Amazon-FMR/Ergo",
        conc,
        262144,
        tmp_path,
        None,
        {**ERGO, "OPENAI_API_KEY": "local"},
    )
    outcome = lm_eval.run(ctx)
    assert len(calls) == 1
    assert calls[0][1:7] == [
        "-m",
        "infx.bench.eval.ergo_chat",
        "--model",
        "infx-ergo-chat",
        "--apply_chat_template",
        "--tasks",
    ]
    assert calls[0][7:9] == ["gsm8k", "gpqa_diamond"]
    assert outcome.returncode == (0 if effective == 396 else 1)


def test_ergo_provisioning(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = {**ERGO, "OPENAI_API_KEY": "local", "AIPERF_RUNTIME_DIR": str(tmp_path)}
    monkeypatch.setattr(
        lm_eval, "install", lambda _: pytest.fail("must use the provisioned harness")
    )
    monkeypatch.setattr(lm_eval, "context_length", lambda _: 262144)
    origin = {
        "url": lm_eval.REPOSITORY + ".git",
        "vcs_info": {"vcs": "git", "commit_id": lm_eval.REF},
    }

    class Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps(origin)

    monkeypatch.setattr(lm_eval.metadata, "distribution", lambda _: Dist())
    assert lm_eval.prepare(env) == 262144
    origin["vcs_info"]["commit_id"] = "other"
    with pytest.raises(BenchError, match="official"):
        lm_eval.prepare(env)
    with pytest.raises(BenchError, match="Missing"):
        bootstrap(Runtime.for_job(env))


def test_prebuilt_interpreter_ignores_host_abi(tmp_path: Path) -> None:
    env = {"PYTHONPATH": str(tmp_path / "other-site-packages")}
    assert Runtime(tmp_path, prebuilt=True).pythonpath(env) == str(ROOT)
    assert env["PYTHONPATH"] in Runtime(tmp_path).pythonpath(env)


def test_raw_speed_drafts(tmp_path: Path) -> None:
    from infx.bench.ergo_acceptance import draft_counts

    directory = tmp_path / "aiperf_artifacts"
    directory.mkdir()
    (tmp_path / "prompts.jsonl").write_text(json.dumps({"text": "question"}))
    details = {"spec_num_correct_drafts": 4, "spec_num_proposed_drafts": 14, "spec_verify_ct": 2}
    packets = [
        {"name": "data", "value": json.dumps({"choices": [{"finish_reason": "stop"}]})},
        {"name": "data", "value": json.dumps({"sglext": {"spec_tokens_details": details}})},
        {"name": "data", "value": "[DONE]"},
    ]
    row = {"payload": {"prompt": ["question"]}, "status": 200, "responses": [{"packets": packets}]}
    path = directory / "profile_export_raw.jsonl"
    path.write_text(json.dumps(row))
    assert draft_counts(tmp_path, gamma=7) == (4, 14, 2)
    with pytest.raises(BenchError, match="Invalid"):
        draft_counts(tmp_path, gamma=8)
    for flag in ("was_cancelled", "context_overflow_skip"):
        path.write_text(json.dumps({**row, "metadata": {flag: True}}))
        with pytest.raises(BenchError, match="Failed"):
            draft_counts(tmp_path, gamma=7)
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(BenchError, match="repeated"):
        draft_counts(tmp_path, gamma=7)
    packets.pop()
    path.write_text(json.dumps(row))
    with pytest.raises(BenchError, match="Missing"):
        draft_counts(tmp_path, gamma=7)


def test_ergo_native_score_gate() -> None:
    from infx.evals.validate_scores import valid_ergo_score

    key = "exact_match,strict-match"
    assert valid_ergo_score({key: 0.9})
    assert not valid_ergo_score({"alias": "gpqa_diamond"})
    for bad in (None, -0.1, True, 1.1, "0.9", float("nan")):
        assert not valid_ergo_score({key: bad})
