import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from build_server import DG_HEADER, DG_STOCK, DG_TUNED, checked_copy, prepare_grid_combine, split_enabled


class SplitHintsTest(unittest.TestCase):
    def test_dependency_copy(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "module.py"
            target = Path(folder) / "installed.py"
            source.write_bytes(b"module")
            self.assertEqual(checked_copy(str(source), str(target)), str(target))
            self.assertEqual(target.read_bytes(), source.read_bytes())
            target.write_bytes(b"changed")
            with patch("build_server.shutil.copy2", return_value=str(target)):
                with self.assertRaisesRegex(RuntimeError, "dependency copy mismatch"):
                    checked_copy(str(source), str(target))

    def test_safe_path_verifier(self) -> None:
        # A sibling import works on the server and fails on the isolated native client.
        script = '''
import json
import runpy
import sys
from pathlib import Path

module = runpy.run_path(sys.argv[1])
cfg = {"official": {"roles": {"agg": {"env": {"ERGO_DG_GRID_COMBINE": "1"}}}}}
root = Path(sys.argv[2])
proof = dict(
    header=sys.argv[3],
    original=sys.argv[4],
    installed=sys.argv[5],
    module=str(root / "dg/deep_gemm/__init__.py"),
    cache=str(root / "cache/deep_gemm"),
    pythonpath=f"{root}/site:{root}/dg",
    cache_root=str(root / "cache"),
)
receipt = dict(imports={"sglang": str(root / "site/sglang/__init__.py")}, grid_combine=proof)
env = module["split_proof"](receipt, cfg)
proof["installed"] = "0" * 64
try:
    module["split_proof"](receipt, cfg)
except ValueError:
    print(json.dumps(env))
else:
    raise RuntimeError("wrong installed header accepted")
'''
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-c",
                    script,
                    str(Path(__file__).resolve().with_name("server.py")),
                    folder,
                    str(DG_HEADER),
                    DG_STOCK,
                    DG_TUNED,
                ],
                text=True,
            )
            self.assertEqual(json.loads(result)["ERGO_DG_GRID_COMBINE"], "1")

    def test_opt_in(self) -> None:
        self.assertFalse(split_enabled(None))
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            env = {
                "SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M": "19",
                "SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK": "3840",
            }

            def enabled() -> bool:
                config.write_text(json.dumps({"official": {"roles": {"agg": {"env": env}}}}))
                return split_enabled(config)

            self.assertFalse(enabled())
            env["ERGO_DG_GRID_COMBINE"] = "1"
            self.assertTrue(enabled())
            env["SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M"] = "3"
            with self.assertRaises(ValueError):
                enabled()
            env["ERGO_DG_GRID_COMBINE"] = "0"
            self.assertFalse(enabled())
            env["ERGO_DG_GRID_COMBINE"] = "yes"
            with self.assertRaises(ValueError):
                enabled()

    def test_unknown_header_aborts_before_copy(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "image"
            out = Path(folder) / "out"
            header = src / DG_HEADER
            header.parent.mkdir(parents=True)
            header.write_bytes(b"unexpected image")
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                prepare_grid_combine(out, src)
            self.assertEqual(header.read_bytes(), b"unexpected image")
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
