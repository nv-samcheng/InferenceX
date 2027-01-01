import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent
IX = RECIPE.parents[1] / "inferencex-e2e"
sys.path.insert(0, str(RECIPE))

import pd_quality  # noqa: E402
import pd_speed  # noqa: E402
from pd_layout import assign, role_reference  # noqa: E402
from pd_render import resolve_pd  # noqa: E402

POINT = "p8x1d8x1c184"
HOSTS = ["nvl72a-T01", "nvl72a-T02", "nvl72a-T03", "nvl72a-T04"]
ADDRESSES = {h: f"10.0.0.{i}" for i, h in enumerate(HOSTS, 1)}
JOB = "4242"
ACCEPTED, VERIFIES, PROMPTS = 24000.0, 8000.0, 80


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render() -> dict:
    points = yaml.safe_load((RECIPE / "points.yaml").read_text())
    specs = yaml.safe_load((HERE / "points.yaml").read_text())
    config = resolve_pd(IX, POINT, specs[POINT], points, "0" * 40)
    config.update(ergo_mode="native", key=POINT + "quality")
    return config


def native_run(root: Path, config: dict) -> Path:
    run = root / f"{config['key']}-g1-{JOB}"
    run.mkdir()
    (run / "reference.json").write_text(json.dumps(config))
    layout = assign(config, HOSTS, ADDRESSES.__getitem__)
    (run / "layout.json").write_text(json.dumps(layout))
    for worker in layout["workers"]:
        (run / worker["name"]).mkdir()
        reference = run / worker["name"] / "reference.json"
        reference.write_text(json.dumps(role_reference(config, worker["role"])))
        mode = dict(
            point=worker["key"],
            mode="native",
            launch_verified=True,
            simulation={},
            config_sha256=sha(reference),
            block_size=7,
            slurm_job_id=JOB,
        )
        (run / worker["name"] / "server-mode.json").write_text(json.dumps(mode))
    return run


def prom(engine: str, tokens: float, requests: float, verifies: float, retracted: float) -> str:
    labels = f'{{engine_type="{engine}",model_name="Amazon-FMR/Ergo"}}'
    lines = [
        f"sglang:generation_tokens_total{labels} {tokens}",
        f"sglang:num_requests_total{labels} {requests}",
    ]
    if engine != "prefill":
        lines.append(f"sglang:spec_verify_calls_total{labels} {verifies}")
    if retracted:
        lines.append(f"sglang:num_retracted_requests_total{labels} {retracted}")
    return "\n".join(lines) + "\n"


def speed_dir(root: Path, target: dict, **change: object) -> Path:
    """One finished al-gate directory for 1P + 1D with AL 1 + ACCEPTED / VERIFIES = 4.0."""
    out = root / "speed"
    artifacts = out / "al_gate" / "aiperf_artifacts"
    artifacts.mkdir(parents=True)
    tokens = ACCEPTED + PROMPTS + VERIFIES
    prefill, decode = target["prefill_metrics"][0], target["decode_metrics"][0]
    before = {
        prefill: prom("prefill", 50, 50, 0, 0),
        decode: prom("decode", 1000, 10, 300, 0),
    }
    after = {
        prefill: prom(change.get("prefill_engine", "prefill"), 50 + PROMPTS, 50 + PROMPTS, 0, 0),
        decode: prom(
            "decode",
            change.get("decode_tokens_after", 1000 + tokens),
            10 + PROMPTS,
            300 + VERIFIES,
            change.get("retracted", 0),
        ),
    }
    if change.get("drop_decode"):
        del before[decode], after[decode]
    (out / "al_gate" / "metrics_before.json").write_text(json.dumps(before))
    (out / "al_gate" / "metrics_after.json").write_text(json.dumps(after))
    export = {"request_count": {"avg": PROMPTS}, "error_request_count": {"avg": 0}}
    (artifacts / "profile_export_aiperf.json").write_text(json.dumps(export))
    usage = change.get("usage", tokens / PROMPTS)
    rows = [
        {
            "metadata": {"benchmark_phase": "profiling", "conversation_id": f"c{i}"},
            "metrics": {"usage_completion_tokens": {"value": usage}},
        }
        for i in range(PROMPTS)
    ]
    (artifacts / "profile_export.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    golden = target["golden_acceptance_length"]
    length = 1 + ACCEPTED / VERIFIES
    gate = dict(
        framework="sglang",
        curve=target["curve"],
        thinking_mode="thinking_on",
        draft_tokens=target["draft_tokens"],
        golden_acceptance_length=golden,
        accepted_tokens=ACCEPTED,
        verifications=VERIFIES,
        acceptance_length=round(length, 4),
        ratio=round(length / golden, 4),
        status=change.get("status", "pass"),
        error=None,
    )
    (out / "al_gate_speed.json").write_text(json.dumps(gate))
    return out


class PdQualityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = render()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = native_run(self.root, self.config)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_plan(self) -> None:
        target = pd_quality.plan(self.run_dir)
        layout = json.loads((self.run_dir / "layout.json").read_text())
        port = layout["workers"][0]["port"]
        self.assertEqual(target["point"], "p8x1d8x1c184quality")
        self.assertEqual(
            (target["concurrency"], target["gpqa_required"], target["tp"]), (184, True, 8)
        )
        self.assertEqual((target["draft_tokens"], target["golden_acceptance_length"]), (7, 4.07))
        self.assertEqual(target["router"], f"http://10.0.0.1:{layout['router']['port']}")
        self.assertEqual(target["prefill_metrics"], [f"http://10.0.0.1:{port}/metrics"])
        self.assertEqual(target["decode_metrics"], [f"http://10.0.0.3:{port}/metrics"])
        self.assertEqual(target["client_host"], "nvl72a-T04")
        self.assertEqual(
            {n: (w["role"], w["point"]) for n, w in target["workers"].items()},
            {
                "prefill0": ("prefill", "p8x1d8x1c184quality-prefill"),
                "decode0": ("decode", "p8x1d8x1c184quality-decode"),
            },
        )

    def test_plan_rejects_agentx_release(self) -> None:
        path = self.run_dir / "reference.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "ergo_mode": "agentx"}))
        with self.assertRaisesRegex(ValueError, "native release"):
            pd_quality.plan(self.run_dir)

    def test_plan_rejects_layout_mismatch(self) -> None:
        path = self.run_dir / "layout.json"
        layout = json.loads(path.read_text())
        layout["workers"][1]["tp"] = 4
        path.write_text(json.dumps(layout))
        with self.assertRaisesRegex(ValueError, "decode0 reference does not match the layout"):
            pd_quality.plan(self.run_dir)

    def test_native_requires_every_worker_attestation(self) -> None:
        target = pd_quality.plan(self.run_dir)
        self.assertEqual(set(pd_quality.native(self.run_dir, target)), {"prefill0", "decode0"})
        path = self.run_dir / "decode0" / "server-mode.json"
        mode = json.loads(path.read_text())
        path.write_text(json.dumps({**mode, "slurm_job_id": "4243"}))
        with self.assertRaisesRegex(ValueError, "different jobs"):
            pd_quality.native(self.run_dir, target)
        path.write_text(json.dumps({**mode, "simulation": {"SGLANG_SIMULATE_ACC_LEN": "4.07"}}))
        with self.assertRaisesRegex(ValueError, "missing native launch proof"):
            pd_quality.native(self.run_dir, target)

    def test_child_environments(self) -> None:
        target = pd_quality.plan(self.run_dir)
        env = {"VIRTUAL_ENV": "/ax/venv", "SPEED_DATASET": "/d.jsonl", "MAIN": "/m"}
        with mock.patch.dict(os.environ, env):
            speed = pd_quality.speed_env(target, self.root / "speed")
            evaluation = pd_quality.eval_env(self.run_dir, target)
        self.assertEqual(speed["AIPERF_SERVER_URL"], target["router"])
        self.assertEqual(
            speed["AIPERF_SERVER_METRICS_URLS"].split(","),
            target["prefill_metrics"] + target["decode_metrics"],
        )
        self.assertEqual((speed["AIPERF_RUNTIME_DIR"], speed["CUDA_VISIBLE_DEVICES"]), ("/ax", ""))
        self.assertEqual(
            {k: evaluation[k] for k in ("PREFILL_TP", "PREFILL_EP", "DECODE_TP", "DISAGG", "TP")},
            {"PREFILL_TP": "8", "PREFILL_EP": "8", "DECODE_TP": "8", "DISAGG": "true", "TP": "8"},
        )
        self.assertEqual(evaluation["RECIPE_FINGERPRINT"], target["recipe_fingerprint"])
        self.assertEqual(evaluation["CUDA_VISIBLE_DEVICES"], "")

    def test_speed_check_accepts_pd_counters(self) -> None:
        target = pd_quality.plan(self.run_dir)
        result = pd_speed.check_result(speed_dir(self.root, target), target, PROMPTS)
        self.assertEqual((result["acceptance_length"], result["ratio"]), (4.0, round(4 / 4.07, 4)))
        self.assertEqual(
            (result["prefill_requests"], result["decode_generation_tokens"]),
            (PROMPTS, ACCEPTED + PROMPTS + VERIFIES),
        )

    def test_speed_check_rejects_biased_gates(self) -> None:
        target = pd_quality.plan(self.run_dir)
        tokens = ACCEPTED + PROMPTS + VERIFIES
        cases = {
            "prefill endpoint .* engine_type": {"prefill_engine": "decode"},
            "decode retractions": {"retracted": 1},
            "client usage": {"usage": tokens / PROMPTS - 1},
            "generation_tokens decreased": {"decode_tokens_after": 999},
            "endpoints differ from the layout": {"drop_decode": True},
            "Expected status=pass": {"status": "below"},
        }
        for index, (message, change) in enumerate(cases.items()):
            with self.subTest(message):
                root = self.root / str(index)
                root.mkdir()
                with self.assertRaisesRegex(ValueError, message):
                    pd_speed.check_result(speed_dir(root, target, **change), target, PROMPTS)

    def test_audit_requires_both_client_steps(self) -> None:
        run = self.run_dir
        out = run / "quality"
        (out / "eval").mkdir(parents=True)
        inputs = {}
        for name, key in (("hf_home", "data_manifest"), ("runtime", "eval_manifest")):
            manifest = out / "eval" / f"{name}.tar.sha256"
            manifest.write_text(name)
            inputs[key] = sha(manifest)
        target = pd_quality.plan(run)
        speed = speed_dir(out, target)
        counters = pd_speed.check_result(speed, target, PROMPTS)
        validation = dict(
            counters,
            status="pass",
            concurrency=pd_quality.speedbench.REPLAY_CONCURRENCY,
            prompts_sha256=pd_quality.speedbench.PROMPTS_SHA256,
        )
        (speed / "validation.json").write_text(json.dumps(validation))
        prepared = dict(target, job_id=JOB, input_sha256=inputs)
        (out / "prepared.json").write_text(json.dumps(prepared))
        stages = {"speed": {"end_ns": 1, "returncode": 0}, "eval": {"start_ns": 2, "returncode": 0}}
        (out / "stages.json").write_text(json.dumps(stages))
        with (
            mock.patch.dict(os.environ, {"SLURM_JOB_ID": JOB, "CUDA_VISIBLE_DEVICES": ""}),
            mock.patch("socket.gethostname", return_value=target["client_host"]),
            mock.patch.object(pd_quality.quality, "eval_check", return_value={}),
        ):
            for phase in ("stage", "run"):
                pd_quality.quality.record_placement(run, phase)
            verdict = pd_quality.audit(run)
            self.assertEqual(verdict["status"], "pass", verdict["errors"])
            self.assertEqual(verdict["speed"], counters)
            for phase in ("stage", "run"):
                path = out / f"placement-{phase}.json"
                self.assertEqual(verdict["files_sha256"][f"quality/{path.name}"], sha(path))
                receipt = verdict["placement"][path.name]
                self.assertEqual(receipt["host"], target["client_host"])
                with self.subTest(phase=phase):
                    wrong = dict(receipt, phase="run" if phase == "stage" else "stage")
                    path.write_text(json.dumps(wrong))
                    invalid = pd_quality.audit(run)
                    self.assertEqual(invalid["status"], "fail")
                    self.assertIn(f"placement-{phase}: wrong client step", invalid["errors"])
                    path.write_text(json.dumps(receipt))

    def test_run_rechecks_stage_before_launch(self) -> None:
        run = self.run_dir
        (run / "quality").mkdir()
        stage = run / "quality" / "placement-stage.json"
        with (
            mock.patch.object(sys, "argv", ["pd_quality.py", "run", str(run)]),
            mock.patch.dict(os.environ, {"SLURM_JOB_ID": JOB, "CUDA_VISIBLE_DEVICES": ""}),
            mock.patch("socket.gethostname", return_value=pd_quality.plan(run)["client_host"]),
            mock.patch.object(pd_quality, "launch") as launch,
        ):
            pd_quality.quality.record_placement(run, "stage")
            receipt = json.loads(stage.read_text())
            receipt["host"] = receipt["client"] = HOSTS[0]
            stage.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "wrong native client host"):
                pd_quality.main()
            launch.assert_not_called()

    def test_recipe_placement_receipts_fit_the_pd_layout(self) -> None:
        (self.run_dir / "quality").mkdir()
        env = {"SLURM_JOB_ID": JOB, "CUDA_VISIBLE_DEVICES": ""}
        record, check = pd_quality.quality.record_placement, pd_quality.quality.check_placement
        with mock.patch.dict(os.environ, env):
            with mock.patch("socket.gethostname", return_value="nvl72a-T04.cluster"):
                record(self.run_dir, "stage")
                check(self.run_dir, "stage", JOB)
                with (
                    mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
                    self.assertRaisesRegex(ValueError, "empty CUDA mask"),
                ):
                    record(self.run_dir, "run")
            with (
                mock.patch("socket.gethostname", return_value="nvl72a-T01"),
                self.assertRaisesRegex(ValueError, "wrong native client host"),
            ):
                record(self.run_dir, "run")


if __name__ == "__main__":
    unittest.main()
