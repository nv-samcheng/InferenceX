import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent
IX = RECIPE.parents[1] / "inferencex-e2e"
sys.path.insert(0, str(RECIPE))
os.environ["MODEL_DIR"] = "/models/Ergo"

import pd_quality  # noqa: E402
import pd_speed  # noqa: E402
from infx.bench.agentic.replay import ReplayConfig, replay_argv  # noqa: E402
from pd_client import endpoint_env, pinned_argv  # noqa: E402
from pd_layout import assign, check_release, role_reference, time_limit  # noqa: E402
from pd_render import POOL, POOL_ROUTER, hicache_pool_gb, resolve_point, resolve_pool  # noqa: E402
from pd_router import router_argv  # noqa: E402
from server import launch_spec  # noqa: E402

POINT = "a8x3c43capfive"
HOSTS = [f"nvl72a-T{i:02d}" for i in range(1, 7)]
ADDRESSES = {h: f"10.0.0.{i}" for i, h in enumerate(HOSTS, 1)}
POINTS = yaml.safe_load((RECIPE / "points.yaml").read_text())
SPECS = yaml.safe_load((HERE / "points.yaml").read_text())
JOB = "4242"
ACCEPTED, VERIFIES, PROMPTS = 24000.0, 8000.0, 80


def render(spec: dict | None = None) -> dict:
    return resolve_point(IX, POINT, SPECS[POINT] if spec is None else spec, POINTS, "0" * 40)


def changed(**parts: object) -> dict:
    spec = copy.deepcopy(SPECS[POINT])
    for key, value in parts.items():
        spec[key] = value
    return spec


def prom(engine: str, tokens: float, requests: float, verifies: float) -> str:
    labels = f'{{engine_type="{engine}",model_name="Amazon-FMR/Ergo"}}'
    return (
        f"sglang:generation_tokens_total{labels} {tokens}\n"
        f"sglang:num_requests_total{labels} {requests}\n"
        f"sglang:spec_verify_calls_total{labels} {verifies}\n"
    )


class PoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = dict(render(), key=POINT + "final")
        cls.layout = assign(cls.config, HOSTS, ADDRESSES.__getitem__)

    def test_render(self) -> None:
        cfg = self.config
        env = cfg["client_env"]
        role = cfg["official"]["roles"]["agg"]
        self.assertEqual(list(cfg["official"]["roles"]), ["agg"])
        self.assertEqual(cfg["layout"], {"agg": {"tp": 8, "workers": 3, "nodes": 2}})
        self.assertEqual(
            (cfg["physical_gpus"], cfg["nodes"], cfg["dedicated_client"]), (24, 6, False)
        )
        self.assertEqual(
            {k: env[k] for k in ("CONC", "CONC_LIST", "DISAGG", "IS_MULTINODE")},
            {"CONC": "43", "CONC_LIST": "43", "DISAGG": "false", "IS_MULTINODE": "1"},
        )
        self.assertEqual(
            (env["PREFILL_NUM_WORKERS"], env["PREFILL_TP"], env["DECODE_NUM_WORKERS"]),
            ("3", "8", "0"),
        )
        self.assertEqual(cfg["golden_acceptance_length"], "3.96")
        self.assertEqual(role["env"]["SGLANG_SIMULATE_ACC_LEN"], "3.96")
        self.assertEqual(role["env"]["SGLANG_OPT_ERGO_PE_WIDE_ALL"], "1")
        self.assertEqual(role["args"]["max-running-requests"], 5)
        self.assertEqual(role["args"]["cuda-graph-max-bs-decode"], 5)
        self.assertEqual(role["args"]["speculative-dspark-block-size"], 6)
        self.assertNotIn("disaggregation-mode", role["args"])
        self.assertNotIn("placement", cfg["official"]["benchmark"])
        pool = f"{hicache_pool_gb(cfg['official']['roles'], cfg['layout'])}GB"
        self.assertEqual(env["KV_OFFLOAD_DRAM_SIZE"], pool)
        self.assertEqual(cfg["official"]["benchmark"]["env"]["KV_OFFLOAD_DRAM_SIZE"], pool)
        self.assertEqual(env["KV_OFFLOADING"], "dram")
        template = cfg["templates"]["agg"]
        base = resolve_point(
            IX, "a8x2c43", dict(agg={"template": template}, router=POOL_ROUTER), POINTS, "0" * 40
        )
        self.assertEqual(
            base["official"]["roles"]["agg"]["args"]["max-running-requests"],
            POINTS[template]["args"]["max-running-requests"],
        )

    def test_lower_concurrency_cap_six_point(self) -> None:
        key = "a8x3c40capsix"
        cfg = resolve_point(IX, key, SPECS[key], POINTS, "0" * 40)
        self.assertEqual((cfg["client_env"]["CONC"], cfg["physical_gpus"]), ("40", 24))
        args = cfg["official"]["roles"]["agg"]["args"]
        self.assertEqual((args["max-running-requests"], args["cuda-graph-max-bs-decode"]), (6, 6))
        cap5 = json.loads(json.dumps(render()["official"]))
        cap6 = json.loads(json.dumps(cfg["official"]))
        for recipe in (cap5, cap6):
            for name in ("max-running-requests", "cuda-graph-max-bs-decode"):
                recipe["roles"]["agg"]["args"].pop(name)
        self.assertEqual(cap5, cap6)
        self.assertEqual(cfg["router_argv"], self.config["router_argv"])

    def test_fa4_prefill_point(self) -> None:
        plain = resolve_point(IX, "a8x3c40capsix", SPECS["a8x3c40capsix"], POINTS, "0" * 40)
        fa4 = resolve_point(IX, "a8x3c38capsixfa", SPECS["a8x3c38capsixfa"], POINTS, "0" * 40)
        self.assertEqual(fa4["templates"], {"agg": "tp8c24lowbsixwidefacolo"})
        recipes = [json.loads(json.dumps(c["official"])) for c in (plain, fa4)]
        self.assertEqual(recipes[1]["roles"]["agg"]["env"].pop("SGLANG_OPT_ERGO_CTX_FA4"), "8")
        self.assertEqual(recipes[0], recipes[1])
        self.assertEqual(fa4["router_argv"], plain["router_argv"])
        self.assertEqual(fa4["client_env"]["CONC"], "38")

    def test_router_argv(self) -> None:
        argv = self.config["router_argv"]
        self.assertEqual(
            argv[argv.index("--policy") :],
            [
                "--policy",
                "session_aware",
                "--session-id-header",
                "x-correlation-id",
                "--session-idle-secs",
                "14400",
            ],
        )
        full = router_argv(self.config, self.layout)
        urls = full[full.index("--worker-urls") + 1 :]
        self.assertEqual(urls, [f"http://10.0.0.{i}:30000" for i in (1, 3, 5)])

    def test_refusals(self) -> None:
        router = dict(POOL_ROUTER)
        cases = {
            "stock conversation affinity": [
                changed(router=dict(router, policy="cache_aware")),
                changed(router=dict(router, **{"session-id-header": "x-request-id"})),
                changed(router=dict(router, **{"session-idle-secs": 600})),
                changed(router=dict(router, **{"disable-pressure-guard": True})),
                changed(router={k: v for k, v in router.items() if k != "session-idle-secs"}),
                changed(router=dict(router, **{"max-running-usage": 0.9})),
            ],
            "unsupported agg serving argument": [
                changed(agg={"template": "tp8c24lowbsixwidecolo", "args": {"hicache-size": 200}}),
            ],
            "unknown agg key": [
                changed(agg={"template": "tp8c24lowbsixwidecolo", "env": {"X": "1"}}),
            ],
            "cover the running-request cap": [
                changed(
                    agg={"template": "tp8c24lowbsixwidecolo", "args": {"max-running-requests": 32}}
                ),
            ],
            "is not TP8": [changed(agg={"template": "tp4c1meg"})],
            "agg and router keys only": [changed(client={"dedicated": True})],
        }
        for message, specs in cases.items():
            for spec in specs:
                with self.subTest(message, spec=spec), self.assertRaisesRegex(ValueError, message):
                    render(spec)
        for name in ("a8x1c43", "a4x3c43", "a8x3c43cap5"):
            self.assertIsNone(POOL.fullmatch(name))
            with self.assertRaises(ValueError):
                resolve_pool(IX, name, SPECS[POINT], POINTS, "0" * 40)

    def test_role_reference_serves_unchanged(self) -> None:
        derived = role_reference(self.config, "agg")
        self.assertEqual((derived["key"], derived["physical_gpus"]), (POINT + "final-agg", 8))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, derived["key"] + ".json")
            path.write_text(json.dumps(derived))
            for rank in range(2):
                spec = launch_spec(path, "10.0.0.9", 30000, rank, "/m", "/d", "agentx")
                argv = spec["argv"]
                self.assertNotIn("--disaggregation-mode", argv)
                self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "8")
                self.assertEqual(argv[argv.index("--max-running-requests") + 1], "5")
                self.assertEqual(spec["env"]["SGLANG_SIMULATE_ACC_LEN"], "3.96")
            path.write_text(json.dumps(dict(derived, ergo_mode="native")))
            spec = launch_spec(path, "10.0.0.9", 30000, 0, "/m", "/d", "native")
            self.assertFalse(any(k.startswith("SGLANG_SIMULATE_") for k in spec["env"]))

    def test_layout(self) -> None:
        layout = self.layout
        self.assertEqual(
            [(w["name"], w["role"], w["nodes"]) for w in layout["workers"]],
            [(f"agg{i}", "agg", HOSTS[2 * i : 2 * i + 2]) for i in range(3)],
        )
        self.assertEqual({w["key"] for w in layout["workers"]}, {POINT + "final-agg"})
        self.assertEqual((layout["router"]["host"], layout["client"]), (HOSTS[0], HOSTS[5]))
        self.assertEqual((layout["physical_gpus"], layout["allocated_gpus"]), (24, 24))
        with self.assertRaises(RuntimeError):
            assign(self.config, HOSTS[:5], ADDRESSES.__getitem__)

    def test_time_limits(self) -> None:
        self.assertEqual(time_limit(dict(self.config, ergo_mode="agentx")), "02:15:00")
        self.assertEqual(time_limit(dict(self.config, ergo_mode="native")), "04:00:00")
        pd = dict(self.config, layout={"prefill": {}, "decode": {}}, ergo_mode="agentx")
        self.assertEqual(time_limit(pd), "04:00:00")

    def test_release_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            release = Path(tmp)
            (release / "reference").mkdir()
            (release / "server-source").mkdir()
            (release / "build_server.py").write_text("")
            (release / "server-source" / "manifest.json").write_text(
                json.dumps({"InferenceX": "0" * 40})
            )
            for mode, suffix in (("agentx", "final"), ("native", "quality")):
                config = dict(self.config, ergo_mode=mode, key=POINT + suffix)
                (release / "reference" / f"{config['key']}.json").write_text(json.dumps(config))
                derived = role_reference(config, "agg")
                path = release / "reference" / f"{derived['key']}.json"
                path.write_text(json.dumps(derived))
                self.assertEqual(check_release(release, config["key"]), [6, 6, mode, 1])
            derived["official"]["roles"]["agg"]["args"]["max-running-requests"] = 6
            path.write_text(json.dumps(derived))
            with self.assertRaises(RuntimeError):
                check_release(release, POINT + "quality")

    def test_client_command(self) -> None:
        cfg = self.config
        endpoints = endpoint_env(self.layout)
        self.assertEqual(
            endpoints["SRT_AGG_ENDPOINTS"], ",".join(f"10.0.0.{i}:30000" for i in (1, 3, 5))
        )
        self.assertFalse({"SRT_PREFILL_ENDPOINTS", "SRT_DECODE_ENDPOINTS"} & endpoints.keys())
        env = {
            **cfg["client_env"],
            **cfg["official"]["benchmark"]["env"],
            **endpoints,
            "TOKENIZER": os.environ["MODEL_DIR"],
        }
        argv = replay_argv(ReplayConfig.from_env(env, Path("/output")), "agentx")
        self.assertEqual(argv, pinned_argv(cfg, self.layout, "agentx", "/output/aiperf_artifacts"))
        metrics = argv[argv.index("--server-metrics") + 1 : argv.index("--output-artifact-dir")]
        self.assertEqual(metrics, [f"http://10.0.0.{i}:30000/metrics" for i in (1, 3, 5)])
        self.assertEqual(argv[argv.index("--url") + 1], "http://10.0.0.1:8000")
        self.assertEqual(argv[argv.index("--concurrency") + 1], "43")


class PoolQualityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        config = dict(render(), ergo_mode="native", key=POINT + "quality")
        run = self.root / f"{config['key']}-g1-{JOB}"
        run.mkdir()
        (run / "reference.json").write_text(json.dumps(config))
        layout = assign(config, HOSTS, ADDRESSES.__getitem__)
        (run / "layout.json").write_text(json.dumps(layout))
        for worker in layout["workers"]:
            (run / worker["name"]).mkdir()
            reference = run / worker["name"] / "reference.json"
            reference.write_text(json.dumps(role_reference(config, "agg")))
            mode = dict(
                point=worker["key"],
                mode="native",
                launch_verified=True,
                simulation={},
                config_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                block_size=6,
                slurm_job_id=JOB,
            )
            (run / worker["name"] / "server-mode.json").write_text(json.dumps(mode))
        self.run_dir = run

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def speed(
        self, name: str, engines: tuple[str, ...] = ("unified",) * 3, usage_delta: float = 0
    ) -> Path:
        """An al-gate directory whose 80 prompts spread over the three pool workers."""
        target = pd_quality.plan(self.run_dir)
        urls = target["decode_metrics"]
        out = self.root / name
        artifacts = out / "al_gate" / "aiperf_artifacts"
        artifacts.mkdir(parents=True)
        shares = (30, 30, 20)
        before = {url: prom(e, 0, 0, 0) for url, e in zip(urls, engines)}
        after = {
            url: prom(e, share * (1 + (ACCEPTED + VERIFIES) / PROMPTS), share, share * 100)
            for url, e, share in zip(urls, engines, shares)
        }
        (out / "al_gate" / "metrics_before.json").write_text(json.dumps(before))
        (out / "al_gate" / "metrics_after.json").write_text(json.dumps(after))
        export = {"request_count": {"avg": PROMPTS}, "error_request_count": {"avg": 0}}
        (artifacts / "profile_export_aiperf.json").write_text(json.dumps(export))
        usage = (ACCEPTED + PROMPTS + VERIFIES) / PROMPTS + usage_delta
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
            status="pass",
            error=None,
        )
        (out / "al_gate_speed.json").write_text(json.dumps(gate))
        return out

    def test_plan(self) -> None:
        target = pd_quality.plan(self.run_dir)
        self.assertEqual(target["point"], POINT + "quality")
        self.assertEqual(
            (target["concurrency"], target["gpqa_required"], target["tp"]), (43, True, 8)
        )
        self.assertEqual((target["draft_tokens"], target["golden_acceptance_length"]), (6, 3.96))
        self.assertEqual(target["prefill_metrics"], [])
        self.assertEqual(
            target["decode_metrics"], [f"http://10.0.0.{i}:30000/metrics" for i in (1, 3, 5)]
        )
        self.assertEqual(target["router"], "http://10.0.0.1:8000")
        self.assertEqual((target["client_host"], target["serving_gpus"]), (HOSTS[5], 24))
        self.assertEqual(
            {n: (w["role"], w["point"]) for n, w in target["workers"].items()},
            {f"agg{i}": ("agg", POINT + "quality-agg") for i in range(3)},
        )
        self.assertEqual(set(pd_quality.native(self.run_dir, target)), {"agg0", "agg1", "agg2"})
        evaluation = pd_quality.eval_env(self.run_dir, target)
        self.assertEqual(
            {k: evaluation[k] for k in ("PREFILL_TP", "PREFILL_NUM_WORKERS", "DISAGG", "TP")},
            {"PREFILL_TP": "8", "PREFILL_NUM_WORKERS": "3", "DISAGG": "false", "TP": "8"},
        )

    def test_speed_check_sums_pool_workers(self) -> None:
        target = pd_quality.plan(self.run_dir)
        result = pd_speed.check_result(self.speed("speed"), target, PROMPTS)
        self.assertEqual((result["acceptance_length"], result["ratio"]), (4.0, round(4 / 3.96, 4)))
        self.assertEqual(
            (result["prefill_requests"], result["decode_generation_tokens"]),
            (0, ACCEPTED + PROMPTS + VERIFIES),
        )

    def test_speed_check_rejects_pool_bias(self) -> None:
        target = pd_quality.plan(self.run_dir)
        for index, (message, change) in enumerate(
            (
                ("engine_type", dict(engines=("unified", "prefill", "unified"))),
                ("client usage", dict(usage_delta=-1)),
            )
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                pd_speed.check_result(self.speed(f"speed{index}", **change), target, PROMPTS)


if __name__ == "__main__":
    unittest.main()
