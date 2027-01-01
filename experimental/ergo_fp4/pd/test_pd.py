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

from infx.bench.agentic.replay import ReplayConfig, replay_argv  # noqa: E402
from pd_client import endpoint_env, pinned_argv  # noqa: E402
from pd_layout import assign, check_release, role_reference  # noqa: E402
from pd_render import resolve_pd  # noqa: E402
from pd_router import router_argv  # noqa: E402
from server import launch_spec  # noqa: E402

POINT = "p4x1d8x1c64"
HOSTS = ["nvl72a-T01", "nvl72a-T02", "nvl72a-T03"]
ADDRESSES = {h: f"10.0.0.{i}" for i, h in enumerate(HOSTS + ["nvl72a-T04"], 1)}


def render(point: str = POINT) -> dict:
    points = yaml.safe_load((RECIPE / "points.yaml").read_text())
    specs = yaml.safe_load((HERE / "points.yaml").read_text())
    config = resolve_pd(IX, point, specs[point], points, "0" * 40)
    config["key"] = point + "final"
    return config


class PdTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = render()
        cls.layout = assign(cls.config, HOSTS, ADDRESSES.__getitem__)

    def test_roles(self) -> None:
        cfg = self.config
        prefill, decode = (cfg["official"]["roles"][r] for r in ("prefill", "decode"))
        self.assertEqual(
            (cfg["physical_gpus"], cfg["nodes"], cfg["dedicated_client"]), (12, 3, False)
        )
        self.assertEqual(cfg["golden_acceptance_length"], "4.07")
        self.assertNotIn("placement", cfg["official"]["benchmark"])
        for role in (prefill, decode):
            self.assertEqual(role["env"]["SGLANG_SIMULATE_ACC_LEN"], "4.07")
            self.assertEqual(role["args"]["speculative-dspark-block-size"], 7)
            self.assertEqual(role["args"]["disaggregation-transfer-backend"], "mooncake")
        self.assertEqual(prefill["args"]["tensor-parallel-size"], 4)
        self.assertEqual(prefill["args"]["schedule-policy"], "shortest-prefill-first")
        self.assertEqual(prefill["args"]["shortest-prefill-aging-factor"], 0)
        self.assertEqual(prefill["args"]["disaggregation-bootstrap-port"], 8998)
        self.assertEqual(prefill["env"]["SGLANG_OPT_ERGO_PD_PACK"], "pack")
        self.assertEqual(decode["args"]["tensor-parallel-size"], 8)
        self.assertNotIn("enable-hierarchical-cache", decode["args"])
        self.assertIs(decode["args"]["disaggregation-decode-radix-cache-prompt-only"], True)
        self.assertGreaterEqual(int(decode["env"]["SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS"]), 32 * 8)
        env = cfg["client_env"]
        self.assertEqual(
            (env["DISAGG"], env["CONC"], env["PREFILL_TP"], env["DECODE_TP"]),
            ("true", "64", "4", "8"),
        )
        pool = f"{prefill['args']['hicache-size'] * 4}GB"
        self.assertEqual(env["KV_OFFLOAD_DRAM_SIZE"], pool)
        self.assertEqual(cfg["official"]["benchmark"]["env"]["KV_OFFLOAD_DRAM_SIZE"], pool)

    def test_equal_tp_point(self) -> None:
        cfg = render("p8x1d8x1c184")
        prefill, decode = (cfg["official"]["roles"][r] for r in ("prefill", "decode"))
        self.assertEqual((cfg["physical_gpus"], cfg["nodes"]), (16, 4))
        self.assertNotIn("SGLANG_OPT_ERGO_PD_PACK", prefill["env"])
        self.assertEqual(prefill["args"]["chunked-prefill-size"], 8192)
        self.assertEqual(decode["args"]["max-running-requests"], 128)
        self.assertEqual(decode["env"]["SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS"], str(128 * 8))
        self.assertEqual(decode["env"]["SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS"], str(128 * 7))
        layout = assign(cfg, [f"nvl72a-T0{i}" for i in range(1, 5)], lambda h: "10.0.0.1")
        self.assertEqual([len(w["nodes"]) for w in layout["workers"]], [2, 2])
        self.assertEqual(layout["client"], "nvl72a-T04")

    def test_fa4_prefill_point(self) -> None:
        base, cfg = render("p8x1d8x1c184"), render("p8x1d8x1c176")
        prefill = cfg["official"]["roles"]["prefill"]
        self.assertEqual(prefill["env"]["SGLANG_OPT_ERGO_CTX_FA4"], "8")
        self.assertEqual(prefill["env"]["SGLANG_HICACHE_SWA_HOST_RATIO"], "0.04")
        self.assertEqual(
            (prefill["args"]["hicache-size"], prefill["args"]["mem-fraction-static"]), (120, 0.95)
        )
        self.assertEqual(cfg["official"]["roles"]["decode"], base["official"]["roles"]["decode"])
        self.assertEqual(cfg["client_env"]["KV_OFFLOAD_DRAM_SIZE"], "960GB")
        policy = render("p8x1d8x1c176pol")
        changed = policy["official"]["roles"]["prefill"]["env"]
        self.assertEqual(changed.pop("SGLANG_OPT_ERGO_SWA_CHUNK_EVICTION"), "1")
        self.assertEqual(policy["official"]["roles"]["prefill"], prefill)
        self.assertNotEqual(
            policy["client_env"]["RECIPE_FINGERPRINT"], cfg["client_env"]["RECIPE_FINGERPRINT"]
        )
        points = yaml.safe_load((RECIPE / "points.yaml").read_text())
        specs = yaml.safe_load((HERE / "points.yaml").read_text())
        for key, flag, value in (
            ("p8x1d8x1c176", "SGLANG_OPT_ERGO_CTX_FA4", "4"),
            ("p8x1d8x1c176pol", "SGLANG_OPT_ERGO_SWA_CHUNK_EVICTION", "0"),
        ):
            spec = json.loads(json.dumps(specs[key]))
            spec["prefill"]["env"][flag] = value
            with self.assertRaises(ValueError):
                resolve_pd(IX, key, spec, points, "0" * 40)

    def test_role_references_serve_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for role, tp in (("prefill", 4), ("decode", 8)):
                derived = role_reference(self.config, role)
                path = Path(tmp, derived["key"] + ".json")
                path.write_text(json.dumps(derived))
                for rank in range(tp // 4):
                    spec = launch_spec(path, "10.0.0.9", 30000, rank, "/m", "/d", "agentx")
                    argv = spec["argv"]
                    self.assertEqual(argv[argv.index("--disaggregation-mode") + 1], role)
                    self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], str(tp))
                    self.assertEqual(spec["env"]["SGLANG_SIMULATE_ACC_LEN"], "4.07")
                    self.assertEqual(spec["env"]["MC_FORCE_MNNVL"], "1")
                native = dict(derived, ergo_mode="native")
                path.write_text(json.dumps(native))
                spec = launch_spec(path, "10.0.0.9", 30000, 0, "/m", "/d", "native")
                self.assertFalse(any(k.startswith("SGLANG_SIMULATE_") for k in spec["env"]))
                changed = json.loads(json.dumps(derived))
                changed["official"]["roles"]["agg"]["args"]["max-running-requests"] = 1
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    launch_spec(path, "10.0.0.9", 30000, 0, "/m", "/d", "agentx")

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
                key = config["key"]
                (release / "reference" / f"{key}.json").write_text(json.dumps(config))
                for role in ("prefill", "decode"):
                    derived = role_reference(config, role)
                    path = release / "reference" / f"{derived['key']}.json"
                    path.write_text(json.dumps(derived))
                self.assertEqual(check_release(release, key), [3, 3, mode, 1])
            derived["official"]["roles"]["agg"]["env"]["SGLANG_OPT_ERGO_PD_PACK"] = "off"
            path.write_text(json.dumps(derived))
            with self.assertRaises(RuntimeError):
                check_release(release, key)
            (release / "reference" / f"{POINT}final.json").write_text(
                json.dumps(dict(self.config, ergo_mode="native"))
            )
            with self.assertRaises(RuntimeError):
                check_release(release, POINT + "final")

    def test_layout(self) -> None:
        layout = self.layout
        self.assertEqual([w["nodes"] for w in layout["workers"]], [HOSTS[:1], HOSTS[1:]])
        self.assertEqual((layout["router"]["host"], layout["client"]), (HOSTS[0], HOSTS[2]))
        self.assertEqual(layout["physical_gpus"], 12)
        points = yaml.safe_load((RECIPE / "points.yaml").read_text())
        spec = yaml.safe_load((HERE / "points.yaml").read_text())[POINT]
        spread_cfg = resolve_pd(IX, POINT, dict(spec, client={"dedicated": True}), points, "0" * 40)
        self.assertEqual(spread_cfg["official"]["benchmark"]["placement"], {"node": "dedicated"})
        self.assertNotEqual(
            spread_cfg["client_env"]["RECIPE_FINGERPRINT"],
            self.config["client_env"]["RECIPE_FINGERPRINT"],
        )
        dedicated = dict(self.config, dedicated_client=True, nodes=4)
        spread = assign(dedicated, HOSTS + ["nvl72a-T04"], ADDRESSES.__getitem__)
        self.assertEqual(spread["client"], "nvl72a-T04")
        self.assertEqual(spread["allocated_gpus"], 16)
        with self.assertRaises(RuntimeError):
            assign(self.config, HOSTS[:2], ADDRESSES.__getitem__)

    def test_router(self) -> None:
        argv = router_argv(self.config, self.layout)
        urls = argv[argv.index("--worker-urls") + 1 :]
        self.assertEqual(urls, ["http://10.0.0.1:30000", "http://10.0.0.2:30000"])
        self.assertEqual(argv[argv.index("--port") + 1], "8000")

    def test_client_command(self) -> None:
        cfg = self.config
        env = {
            **cfg["client_env"],
            **cfg["official"]["benchmark"]["env"],
            **endpoint_env(self.layout),
            "TOKENIZER": os.environ["MODEL_DIR"],
        }
        replay = ReplayConfig.from_env(env, Path("/output"))
        argv = replay_argv(replay, "agentx")
        self.assertEqual(argv, pinned_argv(cfg, self.layout, "agentx", "/output/aiperf_artifacts"))
        metrics = argv[argv.index("--server-metrics") + 1 : argv.index("--output-artifact-dir")]
        self.assertEqual(
            metrics, ["http://10.0.0.1:30000/metrics", "http://10.0.0.2:30000/metrics"]
        )
        self.assertEqual(argv[argv.index("--url") + 1], "http://10.0.0.1:8000")


if __name__ == "__main__":
    unittest.main()
