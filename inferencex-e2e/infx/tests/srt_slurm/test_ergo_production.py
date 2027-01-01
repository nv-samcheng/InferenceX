"""Validate the deployable Ergo matrix without requesting an allocation."""

import json
from pathlib import Path

import pytest
import yaml

from infx.bench.agentic.run import Plan
from infx.bench.agentic.venv import REQUIREMENTS, Runtime, bootstrap
from infx.bench.env import BenchError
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
        assert recipe["model"]["container"] == "ergo-sglang:gb300-ttft16-v1"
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
