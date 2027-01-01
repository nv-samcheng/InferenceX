from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from compare import TARGETS, Rates, checks, compare, requirement


def fixture(
    conc: int = 4,
    itl: float = 0.001,
    ttft: float = 0.25,
    total: int = 100000,
    output: int = 500,
) -> dict:
    return {
        "model": "Amazon-FMR/Ergo",
        "framework": "sglang",
        "precision": "fp4",
        "hw": "gb300",
        "scenario_type": "agentic-coding",
        "dataset": {"loader": "semianalysis_cc_traces_weka_062126"},
        "conc": conc,
        "num_gpus": 8,
        "tp": 8,
        "ep": 8,
        "is_multinode": True,
        "disagg": False,
        "num_prefill_gpu": 8,
        "num_decode_gpu": 0,
        "num_requests_successful": 42,
        "request_metrics": {
            "latency": {
                "full_response_itl": {"p90": itl},
                "full_response_intvty": {"p90": 1},
                "ttft": {"p90": ttft},
            },
            "throughput": {
                "total": {"tokens_per_second": total * 8},
                "output": {"tokens_per_second": output * 8},
                "per_gpu": {"total_tput_tps": total, "output_tput_tps": output},
            },
        },
    }


class TestCompare(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def write(self, name: str, data: dict) -> Path:
        path = self.directory / name
        path.write_text(json.dumps(data))
        return path

    def test_rate_ties(self) -> None:
        for c in TARGETS:
            for level in (1, 2, 3):
                target = Rates(**requirement(c, level)["rates"])
                passed = checks(c, target, Decimal("0.1"), level)
                self.assertTrue(passed["p90_intvty"])
                self.assertEqual(passed["tput_per_gpu"], level > 1)
                self.assertEqual(passed["output_tput_per_gpu"], level > 1)
                for name, value in target._asdict().items():
                    below = target._replace(**{name: value - Decimal("1e-14")})
                    self.assertFalse(checks(c, below, Decimal("0.1"), level)[name])

    def test_deadline_and_coverage(self) -> None:
        def covered(level: int, target: int, **kw: float) -> bool:
            score = self.write("s", fixture(13, **kw))
            return (
                target in compare([score], targets=[target])["levels"][level]["covered"]
            )

        self.assertTrue(covered(3, 4, ttft=0.34543))
        self.assertFalse(covered(1, 1, ttft=0.56923))
        self.assertTrue(covered(1, 32, ttft=1))
        self.assertFalse(covered(2, 32, ttft=1))
        self.assertFalse(covered(1, 8, ttft=0.49922))
        scores = [self.write("fast", fixture(13)), self.write("repeat", fixture(13))]
        result = compare(scores, 50)
        self.assertEqual(result["levels"][3]["coverage"], "6/6")
        self.assertEqual(result["uncovered"], [])
        self.assertEqual(
            result["gb300"][0]["matched_mi355x_concurrency"], list(TARGETS)
        )

    def test_cross_concurrency(self) -> None:
        # One run at 21 clients clears level 2 for the MI355X row at 16 only.
        score = self.write(
            "x", fixture(21, itl=0.0031, ttft=0.45, total=19000, output=120)
        )
        result = compare([score], 30)
        run = result["gb300"][0]
        self.assertEqual(run["conc"], 21)
        self.assertEqual(run["matched_mi355x_concurrency"], [16])
        self.assertEqual(run["targets"][8]["matched_levels"], [1])
        self.assertEqual(result["levels"][2]["coverage"], "1/6")
        self.assertEqual(result["best_per_target"][16]["level"], 2)
        self.assertEqual(result["best_per_target"][1]["level"], 0)
        with self.assertRaisesRegex(ValueError, "targets"):
            compare([score], targets=[21])

    def test_best_prefers_level_then_margin(self) -> None:
        slow = self.write("slow", fixture(20, itl=0.0035, total=20000, output=130))
        thin = self.write("thin", fixture(21, itl=0.00318, total=20000, output=130))
        wide = self.write("wide", fixture(22, itl=0.003, total=20000, output=130))
        best = compare([slow, thin, wide], targets=[16])["best_per_target"][16]
        self.assertEqual((best["score_file"], best["level"]), ("wide", 2))

    def test_no_mixed_metrics(self) -> None:
        miss_total = self.write("a", fixture(total=4602))
        miss_output = self.write("b", fixture(output=31))
        miss_ttft = self.write("c", fixture(ttft=0.34544))
        no = compare([miss_total, miss_output, miss_ttft], targets=[4])
        self.assertEqual(no["levels"][1]["coverage"], "0/6")
        yes = compare([self.write("d", fixture(itl=0.00254))], targets=[4])
        self.assertEqual(yes["gb300"][0]["targets"][4]["matched_levels"], [1])
        self.assertEqual(
            yes["gb300"][0]["rates"]["p90_intvty"], Decimal("393.70078740157476")
        )
        self.assertEqual(
            yes["levels"][2]["requirements"][4]["rates"]["p90_intvty"],
            Decimal("511.811023622047188"),
        )

    def test_baseline(self) -> None:
        a = self.write("a", fixture(11))
        b = self.write("b", fixture(8, itl=0.002, ttft=0.5, total=80000, output=250))
        row = compare([a], baselines=[b], targets=[8])["gb300"][0]
        self.assertEqual(
            row["targets"][8]["vs_baseline_pct"],
            dict(
                p90_intvty=100,
                tput_per_gpu=25,
                output_tput_per_gpu=100,
                ttft_reduction=50,
            ),
        )
        with self.assertRaisesRegex(ValueError, "multiple baseline"):
            compare([a], baselines=[b, b], targets=[8])
        with self.assertRaisesRegex(ValueError, "missing baseline"):
            compare([a], baselines=[self.write("c", fixture(4))], targets=[8])
        with self.assertRaisesRegex(ValueError, "baseline concurrency"):
            compare([a], baselines=[a], targets=[8])

    def test_gpu_denominator(self) -> None:
        data = dict(fixture(), disagg=True, num_prefill_gpu=4, num_decode_gpu=4)
        score = self.write("paired", data)
        self.assertEqual(compare([score])["gb300"][0]["num_gpus"], 8)
        for key, value in (("num_decode_gpu", 8), ("num_prefill_gpu", 0)):
            with self.assertRaisesRegex(ValueError, "GPU count"):
                compare([self.write("bad", dict(data, **{key: value}))])
        with self.assertRaisesRegex(ValueError, "GPU count"):
            compare(
                [self.write("half", dict(data, num_prefill_gpu=8, num_decode_gpu=0))]
            )
        # A decode-only output denominator is rejected.
        decode_only = dict(fixture(), disagg=True, num_prefill_gpu=4, num_decode_gpu=4)
        decode_only["request_metrics"]["throughput"]["per_gpu"]["output_tput_tps"] = (
            1000
        )
        with self.assertRaisesRegex(ValueError, "output throughput"):
            compare([self.write("decode-only", decode_only)])
        with self.assertRaisesRegex(ValueError, "throughput"):
            compare(
                [
                    self.write(
                        "wrong",
                        dict(data, num_gpus=4, num_decode_gpu=2, num_prefill_gpu=2),
                    )
                ]
            )

    def test_invalid_fields(self) -> None:
        for data in (
            fixture(0),
            fixture(ttft=True),
            fixture(ttft=0),
            fixture(itl=-1),
            fixture(itl=float("nan")),
        ):
            with self.assertRaises(ValueError):
                compare([self.write("invalid", data)])
        with self.assertRaises(ValueError):
            compare([], 20)


if __name__ == "__main__":
    unittest.main()
