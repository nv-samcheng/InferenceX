"""Synthetic diagnostic controls only. No benchmark data or scores."""

import unittest
from native_limits import summarize

LINE = b"[worker] ERGO_NATIVE_LIMITS count=1 reason=stop requested=262144 limit=131072 completion_tokens=131072\n"


class Markers(unittest.TestCase):
    def test_buckets(self):
        short = LINE.replace(b"tokens=131072", b"tokens=64")
        rows = [
            LINE,
            short,
            LINE.replace(b"stop", b"length"),
            short.replace(b"stop", b"length"),
        ]
        r = summarize(rows * 99, 396)
        self.assertTrue(r["consistent"])
        self.assertEqual(
            r["counts"],
            dict(
                stop_at_cap=99, stop_below_cap=99, length_at_cap=99, length_below_cap=99
            ),
        )

    def test_disabled(self):
        self.assertTrue(
            summarize([b"SGLANG_LOG_ERGO_NATIVE_LIMITS=1\n"], 0)["consistent"]
        )
        self.assertFalse(summarize([LINE], 0)["consistent"])

    def test_incomplete(self):
        for n in [0, 1, 395, 397, 792]:
            self.assertFalse(summarize([LINE] * n, 396)["consistent"])

    def test_invalid(self):
        for word, repl, key in [
            (b"stop", b"abort", "abort"),
            (b"stop", b"unknown", "unknown"),
            (b"stop", b"other", "unknown"),
            (b"limit=131072", b"limit=-1", "unknown"),
            (b"limit=131072", b"limit=262144", "out_of_range"),
            (b"tokens=131072", b"tokens=131073", "out_of_range"),
            (b"tokens=131072", b"tokens=-1", "unknown"),
            (b"requested=262144", b"requested=262145", "out_of_range"),
            (b"count=1", b"count=2", "malformed"),
            (b"\n", b" leftover", "malformed"),
        ]:
            r = summarize([LINE.replace(word, repl)], 1)
            self.assertFalse(r["consistent"])
            self.assertEqual(r["counts"], {key: 1})
        self.assertEqual(
            summarize([LINE.rstrip() + LINE], 2)["counts"], {"malformed": 2}
        )


if __name__ == "__main__":
    unittest.main()
