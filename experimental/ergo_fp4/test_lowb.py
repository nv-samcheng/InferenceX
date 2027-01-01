import copy
import unittest
from pathlib import Path

import yaml

from render import resolve

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"
ADDED = (
    "SGLANG_OPT_ERGO_PE_T32_DEPTH",
    "SGLANG_OPT_BQV_SCHEDULE_V2",
    "SGLANG_OPT_BQV_SEGMENT",
    "SGLANG_OPT_ERGO_TOP_P_SM103_RADIX",
)


def stack(block: int, **env: str | None) -> dict:
    points = yaml.safe_load((HERE / "points.yaml").read_text())
    patch = copy.deepcopy(points["tp8c4tsixunioncolo"])
    patch["args"]["speculative-dspark-block-size"] = block
    patch["env"].update(
        SGLANG_OPT_ERGO_PE_T32_DEPTH=str(block),
        SGLANG_OPT_BQV_SCHEDULE_V2={6: "16", 7: "9"}[block],
        SGLANG_OPT_BQV_SEGMENT="0",
        SGLANG_OPT_ERGO_TOP_P_SM103_RADIX="1",
    )
    for key, value in env.items():
        if value is None:
            del patch["env"][key]
        else:
            patch["env"][key] = value
    return patch


def render(patch: dict) -> dict:
    return resolve(IX, "tp8c4lowb", patch, "0" * 40)


class LowBatchStackTest(unittest.TestCase):
    def test_measured_stacks_render(self) -> None:
        for block, golden in ((6, "3.96"), (7, "4.07")):
            patch = stack(block)
            cfg = render(patch)
            agg = cfg["official"]["roles"]["agg"]
            with self.subTest(block=block):
                self.assertEqual(agg["args"]["speculative-dspark-block-size"], block)
                self.assertEqual({k: agg["env"][k] for k in ADDED}, {k: patch["env"][k] for k in ADDED})
                self.assertEqual(agg["env"]["SGLANG_OPT_BQV_VERIFY"], "1")
                self.assertEqual(cfg["golden_acceptance_length"], golden)

    def test_refuses_unmeasured_settings(self) -> None:
        for block, env, message in (
            (7, {"SGLANG_OPT_ERGO_PE_T32_DEPTH": "8"}, "PE T32"),
            (7, {"SGLANG_OPT_ERGO_PE_T32_DEPTH": "6"}, "PE T32"),
            (6, {"SGLANG_OPT_ERGO_PE_T16": None}, "PE T32"),
            (7, {"SGLANG_OPT_ERGO_TOP_P_SM103_PLAN": "1"}, "radix"),
            (7, {"SGLANG_OPT_DSPARK_TP_TOP_P": "1", "SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL": "1"}, "radix"),
            (7, {"SGLANG_OPT_BQV_SEGMENT": "2"}, "BQV segment"),
            (7, {"SGLANG_OPT_BQV_SCHEDULE_V2": "16"}, "BQV schedule"),
            (6, {"SGLANG_OPT_BQV_SCHEDULE_V2": "9"}, "BQV schedule"),
            (6, {"SGLANG_OPT_BQV_SCHEDULE_V2": "3"}, "BQV schedule"),
            (6, {"SGLANG_OPT_BQV_VERIFY": "0"}, "BQV schedule"),
        ):
            with self.subTest(block=block, env=env), self.assertRaisesRegex(ValueError, message):
                render(stack(block, **env))

    def test_wide_all_needs_t32(self) -> None:
        wide = "SGLANG_OPT_ERGO_PE_WIDE_ALL"
        cfg = render(stack(6, **{wide: "1"}))
        self.assertEqual(cfg["official"]["roles"]["agg"]["env"][wide], "1")
        for env in ({wide: "1", "SGLANG_OPT_ERGO_PE_T32_DEPTH": None}, {wide: "0"}):
            with self.subTest(env=env), self.assertRaisesRegex(ValueError, "wide-all"):
                render(stack(6, **env))

    def test_c8_wide_all_point(self) -> None:
        # MI4 TCO pair 3839677 (AgentX) / 3839719 (native): DS6 low-batch stack with wide-all at C8.
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c8lowbsixwcolo"
        cfg = resolve(IX, key, points[key], "0" * 40)
        self.assertEqual(
            cfg["client_env"]["RECIPE_FINGERPRINT"],
            "b4270d25eb36e1598dd50b9c395025be6229a54ea4b7f14ed5a5a0c8abda8a16",
        )
        self.assertEqual(cfg["client_env"]["CONC"], "8")
        self.assertEqual((cfg["nodes"], cfg["physical_gpus"]), (2, 8))
        self.assertFalse(cfg["dedicated_client"])
        self.assertEqual(cfg["golden_acceptance_length"], "3.96")
        agg = cfg["official"]["roles"]["agg"]
        self.assertEqual(agg["args"]["max-running-requests"], 8)
        self.assertEqual(agg["args"]["speculative-dspark-block-size"], 6)
        self.assertEqual(agg["env"]["SGLANG_OPT_ERGO_PE_WIDE_ALL"], "1")


if __name__ == "__main__":
    unittest.main()
