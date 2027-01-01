"""Boundary and denominator checks for the offline Ergo AgentX TCO comparison."""

import json
import tempfile
import unittest
from decimal import Decimal as D
from pathlib import Path

from compare_tco import DATASET, REFERENCE, compare, matchup


def pair(i="11", total="155", out="21", ttft="1.1"):
    return matchup(
        dict(
            gb_p90_tok_s_user=D(i),
            gb_total_tok_s_gpu=D(total),
            gb_output_tok_s_gpu=D(out),
            gb_p90_ttft_s=D(ttft),
        ),
        (16, "example", "10", "100", "20", "1.2"),
    )


class TestTCO(unittest.TestCase):
    def test_subsecond_preferred(self):
        row = pair()
        self.assertFalse(row["ttft_lt_1s"])
        self.assertTrue(row["chart_win"])
        self.assertTrue(row["raw_win"])

    def test_strict_ties(self):
        for row in (pair(i="10"), pair(total="154")):
            self.assertFalse(row["chart_win"])
            self.assertTrue(row["raw_win"])
        self.assertFalse(pair(total="100")["raw_win"])
        self.assertFalse(pair(out="20")["raw_win"])
        self.assertTrue(pair(out="20")["chart_win"])
        row = pair(ttft="1.2")
        self.assertTrue(row["upper_right"])
        self.assertFalse(row["chart_win"])
        self.assertFalse(row["raw_win"])

    def test_small_deltas(self):
        row = pair(
            i="10.00000000000001", total="154.00000000000001", ttft="1.19999999999999"
        )
        self.assertTrue(row["chart_win"])
        self.assertTrue(row["raw_win"])
        self.assertEqual(row["gb_total_tok_s_gpu_must_exceed"], D("154"))
        self.assertGreater(row["tokens_per_usd_delta_pct"], 0)

    def test_score_and_gpu_count(self):
        s = dict(
            model="Amazon-FMR/Ergo",
            hw="gb300",
            framework="sglang",
            precision="fp4",
            scenario_type="agentic-coding",
            dataset={"loader": DATASET},
            num_gpus=16,
            conc=32,
            num_requests_successful=15,
            is_multinode=True,
            disagg=True,
            num_prefill_gpu=8,
            num_decode_gpu=8,
            request_metrics=dict(
                latency=dict(
                    full_response_itl={"p90": 0.00155},
                    full_response_intvty={"p90": 644.3146},
                    ttft={"p90": 0.35},
                    e2el={"p90": 2.2},
                ),
                throughput=dict(
                    per_gpu={"total_tput_tps": 8000, "output_tput_tps": 100},
                    duration_seconds=3602,
                    total={"tokens_per_second": 128000},
                    output={"tokens_per_second": 1600},
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.json"

            def read():
                path.write_text(json.dumps(s))
                return compare([path])

            result = read()
            self.assertEqual(
                result["runs"][0]["gb_p90_tok_s_user"], D("645.1612903225806")
            )
            self.assertEqual(len(result["runs"][0]["comparisons"]), len(REFERENCE))
            self.assertEqual(result["covered"]["chart_win"], [1])
            self.assertEqual(result["covered"]["raw_win"], [1, 8])
            s["num_decode_gpu"] = 4
            with self.assertRaises(ValueError):
                read()
            s["num_decode_gpu"] = 8
            s["request_metrics"]["throughput"]["per_gpu"]["output_tput_tps"] = 200
            with self.assertRaises(ValueError):
                read()
            s["request_metrics"]["throughput"]["per_gpu"]["output_tput_tps"] = 100
            for bad in (float("nan"), 0, -1, True):
                s["request_metrics"]["latency"]["ttft"]["p90"] = bad
                with self.assertRaises(ValueError):
                    read()


if __name__ == "__main__":
    unittest.main()
