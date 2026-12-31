from __future__ import annotations

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from compare import TARGETS, Rates, compare, matches, thresholds


def fixture(itl: float, total: int, output: int) -> dict:
    return {
        "model": "Amazon-FMR/Ergo",
        "framework": "sglang",
        "precision": "fp4",
        "hw": "gb300",
        "scenario_type": "agentic-coding",
        "dataset": {"loader": "semianalysis_cc_traces_weka_062126"},
        "conc": 13,
        "num_gpus": 8,
        "num_requests_successful": 42,
        "request_metrics": {
            "latency": {"full_response_itl": {"p90": itl}},
            "throughput": {"per_gpu": {"total_tput_tps": total, "output_tput_tps": output}},
        },
    }


class TestCompare(unittest.TestCase):
    def test_boundaries(self):
        for _, reference in TARGETS.values():
            for uplift in (0, 20, 30):
                target = thresholds(reference, uplift)
                p90, total, output = target
                delta = Decimal("0.00000000000001")
                self.assertTrue(matches(Rates(p90, total + delta, output + delta), target))
                self.assertFalse(matches(Rates(p90 - delta, total + 1, output + 1), target))
                self.assertFalse(matches(Rates(p90 + 1, total, output + 1), target))
                self.assertFalse(matches(Rates(p90 + 1, total + 1, output), target))

    def test_single_run_only(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.json" for i in range(3)]
            paths[0].write_text(json.dumps(fixture(0.00344, 8000, 150)))
            paths[1].write_text(json.dumps(fixture(0.00345, 20000, 150)))
            paths[2].write_text(json.dumps(fixture(0.00344, 20000, 150)))
            # The dashboard reciprocal at 0.00345 is just below the exact C16 threshold.
            self.assertIn(16, compare(paths[:2], 20)["uncovered"])
            self.assertNotIn(16, compare(paths, 20)["uncovered"])
            self.assertIn(16, compare(paths, 30)["uncovered"])
            self.assertNotIn(16, compare(paths[:2])["uncovered"])
            self.assertEqual(
                compare(paths, 20)["required_rates"][16]["p90_intvty"],
                Decimal("289.85507246376816"),
            )

    def test_invalid_uplift(self):
        with self.assertRaises(ValueError):
            compare([], -1)


if __name__ == "__main__":
    unittest.main()
