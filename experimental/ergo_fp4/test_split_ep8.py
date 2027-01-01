"""Check the replicated E320 opt-in and private cache receipts on a CPU host."""

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from build_server import DG_HEADER, DG_STOCK, DG_EP8_TUNED, split_enabled, split_ep8_header
from render import check_extensions, resolve
from server import split_proof

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"


class SplitTest(unittest.TestCase):
    def test_opt_in(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        a, b = (
            resolve(IX, k, points[k], "0" * 40)
            for k in ("tp8c9vcontrolpre", "tp8c9xsplitpre")
        )
        self.assertEqual(a["example_argv"], b["example_argv"])
        role_a = a["official"]["roles"]["agg"]
        role_b = b["official"]["roles"]["agg"]
        self.assertEqual(role_a["args"], role_b["args"])
        self.assertTrue(role_a["env"].items() <= role_b["env"].items())
        self.assertEqual(role_b["env"]["ERGO_DG_SPLIT_HINTS"], "1")
        with tempfile.TemporaryDirectory() as root:
            cfg = Path(root) / "reference.json"
            cfg.write_text(json.dumps(a))
            self.assertFalse(split_enabled(cfg))
            cfg.write_text(json.dumps(b))
            self.assertTrue(split_enabled(cfg))
            role_b["env"]["ERGO_DG_GRID_COMBINE"] = "1"
            cfg.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                split_enabled(cfg)
            del role_b["env"]["ERGO_DG_GRID_COMBINE"]
            for key in (
                "SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M",
                "SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK",
                "SGLANG_OPT_ERGO_EP8_REPLICAS",
                "SGLANG_OPT_ERGO_EP8_REPLICAS_XOR",
            ):
                value = role_b["env"].pop(key)
                cfg.write_text(json.dumps(b))
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    split_enabled(cfg)
                role_b["env"][key] = value
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            split_ep8_header(b"unrecognized")

    def test_reject_partial_dispatch(self) -> None:
        key = "tp8c9xsplitpre"
        patch = yaml.safe_load((HERE / "points.yaml").read_text())[key]
        role = resolve(IX, key, patch, "0" * 40)["official"]["roles"]["agg"]
        self.assertEqual(role["args"]["max-running-requests"], 9)
        with self.assertRaisesRegex(ValueError, "sequence-parallel verify"):
            modified = dict(role, env=dict(role["env"], SGLANG_OPT_ERGO_VERIFY_SEQ_PARALLEL_MIN_ROWS="1"))
            check_extensions(8, modified, patch["env"])
        for name in (
            "SGLANG_OPT_ERGO_EP8_REPLICAS_STEP_VOTES",
            "SGLANG_OPT_ERGO_EP_REPLICAS_MIN_ROWS",
            "SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS",
            "SGLANG_OPT_ERGO_EP8_REPLICAS_XOR",
            "SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE",
            "SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR",
            "SGLANG_OPT_ERGO_PE8_COALESCED",
        ):
            invalid = dict(patch["env"])
            del invalid[name]
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve(IX, key, dict(patch, env=invalid), "0" * 40)

    def test_receipt(self) -> None:
        env = {"ERGO_DG_SPLIT_HINTS": "1"}
        cfg = {"official": {"roles": {"agg": {"env": env}}}}
        proof = dict(
            header=str(DG_HEADER),
            original=DG_STOCK,
            installed=DG_EP8_TUNED,
            module="/build/dg/deep_gemm/__init__.py",
            cache="/build/cache/deep_gemm",
            pythonpath="/build/site:/build/dg",
            cache_root="/build/cache",
        )
        receipt = {
            "imports": {"sglang": "/build/site/sglang/__init__.py"},
            "split_hints": proof,
        }
        self.assertEqual(split_proof(receipt, cfg)["PYTHONPATH"], proof["pythonpath"])
        with self.assertRaisesRegex(ValueError, "build mismatch"):
            split_proof(dict(receipt, split_hints=dict(proof, installed=DG_STOCK)), cfg)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            split_proof(dict(receipt, grid_combine=proof), cfg)
        env["ERGO_DG_GRID_COMBINE"] = "1"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            split_proof(receipt, cfg)
        env.clear()
        with self.assertRaisesRegex(ValueError, "unexpected"):
            split_proof(receipt, cfg)
        self.assertEqual(split_proof({}, cfg), {})
