"""Exercise every standalone recipe with the upstream AgentX generator."""

import copy
import unittest
from pathlib import Path

import yaml

from render import POINT, resolve
from server import mode_env, simulation

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"
GOLDEN = {6: "3.96", 7: "4.07", 8: "4.28"}


class RecipeTest(unittest.TestCase):
    def test_timed_native_pairs(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        fingerprints = set()
        for point, patch in points.items():
            with self.subTest(point=point):
                cfg = resolve(IX, point, patch, "0" * 40)
                tp, conc = map(int, POINT.fullmatch(point).groups())
                self.assertEqual(cfg["physical_gpus"], tp)
                self.assertEqual(cfg["official"]["roles"]["agg"]["nodes"] * 4, tp)
                cli = cfg["example_argv"]
                for option, required in [
                    ("--concurrency", str(conc)),
                    ("--benchmark-duration", "3600"),
                    ("--warmup-grace-period", "3600"),
                ]:
                    self.assertEqual(cli.count(option), 1)
                    self.assertEqual(cli[cli.index(option) + 1], required)

                fingerprint = cfg["client_env"]["RECIPE_FINGERPRINT"]
                self.assertNotIn(fingerprint, fingerprints)
                fingerprints.add(fingerprint)
                args = cfg["official"]["roles"]["agg"]["args"]
                block = args["speculative-dspark-block-size"]
                self.assertEqual(cfg["golden_acceptance_length"], GOLDEN[block])
                timed = mode_env(cfg, "agentx", "192.0.2.1")
                native = mode_env(dict(cfg, ergo_mode="native"), "native", "192.0.2.1")
                self.assertFalse(simulation(native))
                self.assertEqual(
                    native, {k: v for k, v in timed.items() if k not in simulation(timed)}
                )
                if timed.get("SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV") == "5":
                    self.assertEqual(tp, 8)
                    self.assertEqual(args["attention-backend"], "trtllm_mha")

                cap = args["max-running-requests"]
                for key, positions in [
                    ("SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS", block + 1),
                    ("SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS", block),
                ]:
                    if key in timed:
                        self.assertGreaterEqual(int(timed[key]), cap * positions)

    def test_reject_precision_or_curve_override(self) -> None:
        base = resolve(IX, "tp8c8", {"template": "tp8c1"}, "0" * 40)
        for change in ("dtype", "kv-cache-dtype", "enable-fp32-lm-head", "golden"):
            with self.subTest(change=change):
                cfg = copy.deepcopy(base)
                if change == "golden":
                    cfg["golden_acceptance_length"] = "3.96"
                else:
                    cfg["official"]["roles"]["agg"]["args"][change] = None
                with self.assertRaises(ValueError):
                    mode_env(cfg, "agentx", "192.0.2.1")


if __name__ == "__main__":
    unittest.main()
