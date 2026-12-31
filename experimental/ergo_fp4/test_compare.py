from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from compare import TARGETS, Rates, checks, compare, requirement


def fixture(
    conc: int = 4, itl: float = 0.001, ttft: float = 0.25, total: int = 100000, output: int = 500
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
        scores = [
            self.write("fast", fixture(ttft=0.34543)),
            self.write("repeat", fixture(ttft=0.34543)),
            self.write("mi-tie", fixture(1, ttft=0.56923)),
            self.write("one-second", fixture(32, ttft=1)),
            self.write("slow", fixture(8, ttft=0.49922)),
        ]
        result = compare(scores, 50)
        self.assertEqual(result["levels"][1]["covered"], [4, 32])
        self.assertEqual(result["levels"][2]["covered"], [4])
        self.assertEqual(result["levels"][3]["coverage"], "1/6")
        self.assertEqual(result["uncovered"], [1, 8, 16, 32, 64])

    def test_no_mixed_metrics(self) -> None:
        miss_total = self.write("a", fixture(total=4602))
        miss_output = self.write("b", fixture(output=31))
        miss_ttft = self.write("c", fixture(ttft=0.34544))
        no = compare([miss_total, miss_output, miss_ttft])
        self.assertEqual(no["levels"][1]["coverage"], "0/6")
        yes = compare([self.write("d", fixture(itl=0.00254))])
        self.assertEqual(yes["gb300"][0]["matched_levels"], [1])
        self.assertEqual(yes["gb300"][0]["rates"]["p90_intvty"], Decimal("393.70078740157476"))
        self.assertEqual(
            yes["levels"][2]["requirements"][4]["rates"]["p90_intvty"],
            Decimal("511.811023622047188"),
        )

    def test_baseline(self) -> None:
        a = self.write("a", fixture(8))
        b = self.write("b", fixture(8, itl=0.002, ttft=0.5, total=80000, output=250))
        row = compare([a], baselines=[b])["gb300"][0]
        self.assertEqual(
            row["vs_baseline_pct"],
            dict(p90_intvty=100, tput_per_gpu=25, output_tput_per_gpu=100, ttft_reduction=50),
        )
        with self.assertRaisesRegex(ValueError, "multiple baseline"):
            compare([a], baselines=[b, b])
        with self.assertRaisesRegex(ValueError, "missing baseline"):
            compare([a], baselines=[self.write("c", fixture(4))])

    def test_gpu_denominator(self) -> None:
        data = dict(fixture(), disagg=True, num_prefill_gpu=4, num_decode_gpu=4)
        score = self.write("paired", data)
        self.assertEqual(compare([score])["gb300"][0]["num_gpus"], 8)
        for key, value in (("num_decode_gpu", 8), ("num_prefill_gpu", 0)):
            with self.assertRaisesRegex(ValueError, "GPU count"):
                compare([self.write("bad", dict(data, **{key: value}))])
        with self.assertRaisesRegex(ValueError, "throughput"):
            compare(
                [self.write("wrong", dict(data, num_gpus=4, num_decode_gpu=2, num_prefill_gpu=2))]
            )

    def test_invalid_fields(self) -> None:
        for data in (
            fixture(13),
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
