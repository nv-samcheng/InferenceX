"""Checks that deployable recipes keep the arithmetic of their official template."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

import exact
import fleet_render
import render

IX = exact.HERE.parents[1] / "inferencex-e2e"
REV = "0" * 40
GATE = {"SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE": "1", "SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR": "1"}
COLUMNS = {"SGLANG_OPT_DSPARK_COMMIT_PROJ_TP_COLUMNS": "1"}
GRAPHS = {
    "disable-attn-tp-gather": True,
    "disable-prefill-cuda-graph": False,
    "cuda-graph-backend-prefill": "breakable",
    "cuda-graph-max-bs-prefill": 2047,
}
BASES = {t: {"template": t} for t in ("tp8c1", "tp8c14", "tp8c36")}


def single(template="tp8c14", args=None, env=None):
    patch = {"template": template, "args": args or {}, "env": env or {}}
    config = render.resolve(IX, template[:3] + "c20test", patch, REV)
    exact.check_point(config, {"agg": render.stock_role(IX, template)})
    return config


def fleet(roles):
    patch = {"roles": roles, "router": {"kind": "sgl-router"}}
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "points.yaml").write_text(yaml.safe_dump(BASES))
        with mock.patch.object(fleet_render, "HERE", Path(tmp)):
            config = fleet_render.resolve(IX, "fleetc40test", patch, REV)
    exact.check_point(config, {r: render.stock_role(IX, s["base"]) for r, s in roles.items()})
    return config


class ExactTest(unittest.TestCase):
    def test_catalog(self):
        points = yaml.safe_load((exact.HERE / "points.yaml").read_text())
        fleets = yaml.safe_load((exact.HERE / "fleet.yaml").read_text()) or {}
        for point in [*points, *fleets]:
            with self.subTest(point=point):
                render.resolve_point(IX, point, REV)

    def test_templates(self):
        for template in exact.table()["families"]:
            single(template)
        with self.assertRaisesRegex(ValueError, "not admitted"):
            single("tp4c1")

    def test_free_settings(self):
        args = {
            **GRAPHS,
            "max-running-requests": 20,
            "cuda-graph-max-bs-decode": 20,
            "prefill-decode-interval": 8,
            "prefill-decode-interval-min-bs": 3,
            "schedule-policy": "shortest-prefill-first",
            "chunked-prefill-size": 8192,
            "speculative-dspark-block-size": 6,
        }
        env = {
            "SGLANG_HICACHE_SWA_HOST_RATIO": "0.3",
            "SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS": "200",
        }
        single(args=args, env=env)

    def test_refused(self):
        for args, env in [
            ({**GRAPHS, "cuda-graph-max-bs-prefill": 2048}, {}),
            ({**GRAPHS, "cuda-graph-backend-prefill": "full"}, {}),
            ({"disable-prefill-cuda-graph": False}, {}),
            ({"chunked-prefill-size": 2048}, {}),
            ({"schedule-policy": "random"}, {}),
            ({}, {"SGLANG_OPT_BQV_VERIFY": "0"}),
            ({}, {"SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV": "5"}),
            ({}, {"SGLANG_ERGO_SP_REPLICATED_SHARED": "1"}),
            ({}, {"SGLANG_OPT_ERGO_TOP_P_SM103_PLAN": "1"}),
            ({}, {"SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS": None}),
            ({}, {**GATE, **render.EP8_REPLICAS}),
            ({}, dict(render.PE8)),
        ]:
            with self.subTest(args=args, env=env), self.assertRaises(ValueError):
                single(args=args, env=env)
        with self.assertRaisesRegex(ValueError, "no evidence"):
            single("tp8c1", env={"SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS": "64"})

    def test_shared_environment_and_depth(self):
        config = single()
        templates = {"agg": render.stock_role(IX, "tp8c14")}
        changed = copy.deepcopy(config)
        changed["official"].setdefault("environment", {})["SGLANG_X"] = "1"
        with self.assertRaisesRegex(ValueError, "shared environment"):
            exact.check_point(changed, templates)
        del config["official"]["roles"]["agg"]["args"]["speculative-dspark-block-size"]
        with self.assertRaisesRegex(ValueError, "speculative-dspark-block-size"):
            exact.check_point(config, templates)

    def test_exact_options(self):
        single(args=GRAPHS, env={**GATE, **COLUMNS, "SGLANG_OPT_ERGO_UP_RELU2_TP8_M16": "1"})
        single("tp8c36", env={"SGLANG_OPT_DSPARK_PACKED_Q_MIN_BATCH": "8"})
        single("tp8c1", env=COLUMNS)
        for template, args, env, message in [
            ("tp8c1", {}, GATE, "not admitted on"),
            ("tp8c14", {}, {"SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE": "2"}, "admitted range"),
            ("tp8c24", {}, COLUMNS, "112 verify rows"),
            (
                "tp8c14",
                {
                    "speculative-dspark-block-size": 8,
                    "max-running-requests": 4,
                    "cuda-graph-max-bs-decode": 4,
                },
                COLUMNS,
                "DSpark depth",
            ),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                single(template, args, env)

    def test_rules(self):
        rules = copy.deepcopy(exact.table())
        rules["exact"]["deepgemm"] = [
            {"values": ["a"], "families": ["tp8-flashinfer"], "evidence": "x"},
            {"values": ["b"], "requires": {"SGLANG_X": '{"a":1}'}, "evidence": "x"},
        ]
        settings = {
            "speculative-dspark-block-size": 7,
            "max-running-requests": 4,
            "SGLANG_X": '{"a": 1}',
        }
        exact.admit(rules, "agg", "tp8-megamoe", "deepgemm", "b", settings)
        with self.assertRaisesRegex(ValueError, "requires"):
            exact.admit(
                rules, "agg", "tp8-megamoe", "deepgemm", "b", {**settings, "SGLANG_X": "{}"}
            )
        with self.assertRaisesRegex(ValueError, "admitted range"):
            exact.admit(rules, "agg", "tp8-megamoe", "deepgemm", "c", settings)

    def test_fleet(self):
        decode = {
            "base": "tp8c14",
            "workers": 2,
            "args": {
                "enable-hierarchical-cache": None,
                "hicache-io-backend": None,
                "hicache-mem-layout": None,
                "hicache-size": None,
                "hicache-write-policy": None,
                "disaggregation-decode-enable-radix-cache": True,
            },
            "env": {"SGLANG_HICACHE_SWA_HOST_RATIO": None, **GATE},
        }
        prefill = {
            "base": "tp8c36",
            "workers": 1,
            "args": {**GRAPHS, "disable-decode-cuda-graph": True},
        }
        fleet({"prefill": prefill, "decode": decode})
        fleet({"agg": {"base": "tp8c14", "workers": 2, "args": GRAPHS}})
        linker = {
            **{k: v for k, v in decode["args"].items() if v is None},
            "enable-unified-cache-external-linker": True,
            "unified-cache-external-linker-backend": "mooncake",
            "unified-cache-external-linker-config": {
                "load_mode": "prefetch",
                "prefetch_policy": "wait_complete",
                "linker_load_threads": 8,
            },
        }
        fleet({"agg": {"base": "tp8c14", "workers": 2, "args": linker}})
        for change in ({"load_mode": "layer_wise"}, {"other": 1}, {"linker_load_threads": "x"}):
            config = {**linker["unified-cache-external-linker-config"], **change}
            args = {**linker, "unified-cache-external-linker-config": config}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "admitted range"):
                fleet({"agg": {"base": "tp8c14", "workers": 2, "args": args}})
        wide = {"tensor-parallel-size": 16, "expert-parallel-size": 16, "attn-dp-size": 2}
        for roles, message in [
            (
                {"prefill": prefill, "decode": {**decode, "base": "tp8c1", "env": {}}},
                "one template family",
            ),
            ({"prefill": prefill, "decode": {**decode, "args": wide, "env": {}}}, "no evidence"),
            (
                {
                    "agg": {
                        "base": "tp8c14",
                        "workers": 2,
                        "args": {"disable-decode-cuda-graph": True},
                    }
                },
                "no evidence",
            ),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                fleet(roles)


if __name__ == "__main__":
    unittest.main()
