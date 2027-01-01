"""Linux host tests. Only observe the controlled child launched by the test."""

import subprocess
import sys
import unittest

from server import EXCLUDED_POLICIES, attest, launch_env


class AttestTest(unittest.TestCase):
    def test_excluded_policies(self):
        for key in EXCLUDED_POLICIES:
            with self.subTest(key=key):
                self.assertEqual(launch_env({"env": {}}, {key: "1"}), {})
                with self.assertRaisesRegex(ValueError, "unsupported scheduling"):
                    launch_env({"env": {key: "1"}}, {})

    def observe(self, mode, count, expected, override):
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
