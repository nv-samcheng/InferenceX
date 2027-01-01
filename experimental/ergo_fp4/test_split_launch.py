import subprocess
import sys
import unittest
from pathlib import Path

from build_server import DG_HEADER, DG_STOCK, DG_TUNED
from server import attest, split_proof


class SplitLaunchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = {"official": {"roles": {"agg": {"env": {"ERGO_DG_GRID_COMBINE": "1"}}}}}
        self.override = {
            "module": "/build/dg/deep_gemm/__init__.py",
            "header": str(DG_HEADER),
            "original": DG_STOCK,
            "installed": DG_TUNED,
            "pythonpath": "/build/site:/build/dg",
            "cache_root": "/build/cache",
            "cache": "/build/cache/deep_gemm",
        }
        self.receipt = {
            "imports": {"sglang": "/build/site/sglang/__init__.py"},
            "grid_combine": self.override,
        }

    def test_unauthorized_or_missing_override(self) -> None:
        with self.assertRaises(ValueError):
            split_proof({"imports": self.receipt["imports"]}, self.cfg)
        self.cfg["official"]["roles"]["agg"]["env"].clear()
        with self.assertRaises(ValueError):
            split_proof(self.receipt, self.cfg)
        self.assertEqual(split_proof({}, self.cfg), {})

    def test_mismatched_receipt(self) -> None:
        for key in self.override:
            with self.subTest(key=key), self.assertRaises(ValueError):
                split_proof(
                    dict(self.receipt, grid_combine={**self.override, key: "bad"}), self.cfg
                )

    @unittest.skipUnless(Path("/proc/self/environ").exists(), "requires procfs")
    def test_launch(self) -> None:
        expected = split_proof(self.receipt, self.cfg)
        self.assertEqual(expected["ERGO_DG_GRID_COMBINE"], "1")
        cmd = [sys.executable, "-IB", "-c", "import sys\nprint(1, flush=True)\nsys.stdin.read()"]
        spec = {
            "build": {"site": "/build/site"},
            "grid_environment": expected,
            "argv": cmd,
            "env": {},
            "mode": "agentx",
            "physical_gpus": 8,
            "config_sha256": "0" * 64,
        }

        def check(overrides: dict[str, str]) -> dict:
            with subprocess.Popen(
                cmd,
                env={**expected, **overrides},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            ) as child:
                assert child.stdout is not None
                self.assertEqual(child.stdout.readline(), b"1\n")
                return attest(spec, child.pid)

        launched = check({})
        self.assertEqual(launched["grid_environment"], expected)
        for bad in (
            {"PYTHONPATH": "/build/site:/dg"},
            {"DG_JIT_CACHE_DIR": "/stale"},
            {"SGLANG_DG_CACHE_DIR": "/stale"},
            {"SGLANG_CACHE_DIR": "/stale"},
            {"ERGO_DG_GRID_COMBINE": "0"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(bad)


if __name__ == "__main__":
    unittest.main()
