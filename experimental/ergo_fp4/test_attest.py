"""Linux host tests. Only observe the controlled child launched by the test."""

import hashlib
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from build_server import verified_archive
from server import STRICT_RUNTIME, attest, launch_env


class AttestTest(unittest.TestCase):
    def test_preflight_matches_extracted_build_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            runtime = directory / "engine"
            runtime.mkdir()
            build = runtime / "build.json"
            build.write_text('{"version":1}')
            archive = directory / "server.tar"
            with tarfile.open(archive, "w") as tar:
                tar.add(build, "build.json")
            sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            (directory / "server.sha256").write_text(f"{sha}  server.tar\n")
            self.assertEqual(verified_archive(directory, runtime), sha)
            build.write_text('{"version":2}')
            with self.assertRaisesRegex(ValueError, "runtime differs"):
                verified_archive(directory, runtime)
            archive.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verified_archive(directory, runtime)

    def observe(self, mode, count, expected, override, *, build=None):
        argv = [sys.executable, "-IBc", "import sys; sys.stdin.buffer.read(1)"]
        parent = {
            "CUDA_VISIBLE_DEVICES": "2,3,0,1",
            "SGLANG_SIMULATE_ACC_LEN": "99",
            "SGLANG_LOG_ERGO_NATIVE_LIMITS": "0",
            "SGLANG_MAX_NEW_TOKENS_LIMIT": "99",
            "TEST_UNRELATED": "dummy",
        }
        spec = {
            "mode": mode,
            "env": expected,
            "physical_gpus": count,
            "argv": argv,
            "config_sha256": "mock",
        }
        if build is not None:
            spec["build"] = build
            parent.update(build, PATH=build["VIRTUAL_ENV"] + "/bin")
        env = launch_env(spec, parent)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], parent["CUDA_VISIBLE_DEVICES"])
        for k, v in override.items():
            if v is None:
                env.pop(k)
            else:
                env[k] = v
        with subprocess.Popen(argv, stdin=subprocess.PIPE, env=env) as proc:
            try:
                receipt = attest(spec, proc.pid)
            finally:
                proc.communicate(input=b"x", timeout=10)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn("dummy", str(receipt))
        return receipt

    def test_child_runtime_policy(self):
        stock = {"VIRTUAL_ENV": str(Path(sys.executable).parents[1])}
        optimized = {**stock, STRICT_RUNTIME: "1"}
        for build, wrong in ((stock, "1"), (optimized, None), (optimized, "0")):
            with self.subTest(build=build, wrong=wrong):
                with self.assertRaisesRegex(ValueError, "child import path"):
                    self.observe("native", 4, {}, {STRICT_RUNTIME: wrong}, build=build)
        receipt = self.observe("agentx", 4, {}, {}, build=optimized)
        self.assertEqual(receipt["build"], optimized)
        with self.assertRaisesRegex(ValueError, "recipe cannot override"):
            launch_env({"env": {STRICT_RUNTIME: "0"}}, optimized)

    def test_native_limits(self):
        flag = "SGLANG_LOG_ERGO_NATIVE_LIMITS"
        cap = "SGLANG_MAX_NEW_TOKENS_LIMIT"
        both = {flag: "1", cap: "131072"}
        for count in (4, 8):
            for values in (both, {cap: "131072"}, {}):
                receipt = self.observe("native", count, values, {})
                expected = {flag: values.get(flag), cap: values.get(cap)}
                self.assertEqual(receipt["native_limits"], expected)
                self.assertEqual(receipt["simulation"], {})
            for values, changes in [
                (both, {flag: None}),
                (both, {cap: None}),
                (both, {flag: "0"}),
                (both, {cap: "262144"}),
                ({}, {flag: ""}),
                ({}, {cap: "1"}),
            ]:
                with self.assertRaisesRegex(ValueError, "native limit controls mismatch"):
                    self.observe("native", count, values, changes)
            sim = {"SGLANG_SIMULATE_ACC_LEN": "4.07"}
            receipt = self.observe("agentx", count, {**sim, **both}, {})
            self.assertEqual(receipt["simulation"], sim)
            self.assertNotIn("native_limits", receipt)

    def test_no_child_cache_or_import_overrides(self):
        for key in ("DG_JIT_CACHE_DIR", "TRITON_CACHE_DIR", "PYTHONPATH"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "child override"):
                self.observe("native", 4, {}, {key: "/tmp"})

    def test_draft_controls(self):
        for key in ("SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE", "SGLANG_DSPARK_USE_GREEDY_DRAFT"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "draft override"):
                    launch_env({"env": {}}, {key: "1"})
                with self.assertRaisesRegex(ValueError, "child override"):
                    self.observe("native", 4, {}, {key: "1"})
