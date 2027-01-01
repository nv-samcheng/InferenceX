import copy
import unittest

from render import SGLANG_VARIABLES, resolve_point
from review import E2E, validate_row


class ReviewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = resolve_point(E2E, "fleetc14pausepool", "0" * 40)
        env = self.cfg["client_env"]
        self.master = {
            "image": env["IMAGE"],
            "model": env["MODEL"],
            "model-prefix": env["MODEL_PREFIX"],
            "framework": env["FRAMEWORK"],
            "precision": env["PRECISION"],
            "disagg": False,
        }
        self.row = {
            "conc-list": [14],
            "spec-decoding": "draft_model",
            "kv-offloading": "dram",
            "kv-offload-backend": {"name": "mooncake"},
            "worker": {
                "num-worker": 2,
                "tp": 8,
                "ep": 8,
                "dp-attn": False,
                "gpus-per-worker": 8,
            },
        }
        self.srt = copy.deepcopy(self.cfg["official"])
        self.srt.pop("ergo_fleet")
        self.srt["frontend"]["type"] = "sglang-router"
        agg = self.srt["roles"]["agg"]
        agg["nodes"] = 4
        for key in SGLANG_VARIABLES:
            del agg["env"][key]

    def test_reject_wrong_worker_or_host_count(self) -> None:
        validate_row(self.master, self.row, self.srt, self.cfg)
        wrong = copy.deepcopy(self.row)
        wrong["worker"]["num-worker"] = 1
        with self.assertRaisesRegex(ValueError, "topology"):
            validate_row(self.master, wrong, self.srt, self.cfg)
        self.srt["roles"]["agg"]["nodes"] = 2
        with self.assertRaisesRegex(ValueError, "SRT settings"):
            validate_row(self.master, self.row, self.srt, self.cfg)

    def test_reject_baked_in_acceptance(self) -> None:
        self.srt["roles"]["agg"]["env"]["SGLANG_SIMULATE_ACC_LEN"] = "4.07"
        with self.assertRaisesRegex(ValueError, "SRT settings"):
            validate_row(self.master, self.row, self.srt, self.cfg)


if __name__ == "__main__":
    unittest.main()
