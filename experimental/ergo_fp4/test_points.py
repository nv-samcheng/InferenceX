"""Exercise every standalone recipe with the upstream AgentX generator."""

import copy
import unittest
from pathlib import Path

import yaml

from render import POINT, check_extensions, resolve
from server import mode_env, simulation

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"
GOLDEN = {6: "3.96", 7: "4.07", 8: "4.28"}


class RecipeTest(unittest.TestCase):
    def test_extensions_preserve_traffic(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        for control, treatment in [
            ("tp8c4fastshort", "tp8c4pe"),
            ("tp8c8fastshort", "tp8c8pe"),
            ("tp8c32stackplainshort", "tp8c32peershort"),
        ]:
            a, b = [resolve(IX, name, points[name], "0" * 40) for name in (control, treatment)]
            self.assertEqual(a["example_argv"], b["example_argv"])
            self.assertEqual(a["golden_acceptance_length"], b["golden_acceptance_length"])
            self.assertEqual(a["official"]["roles"]["agg"]["args"], b["official"]["roles"]["agg"]["args"])
            self.assertNotEqual(a["client_env"]["RECIPE_FINGERPRINT"], b["client_env"]["RECIPE_FINGERPRINT"])

    def test_one_client_persistent_experts(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        expected = copy.deepcopy(points["tp8c4pepre"])
        expected["args"]["max-running-requests"] = 3
        expected["args"]["cuda-graph-max-bs-decode"] = 3
        self.assertEqual(points["tp8c1pepre"], expected)
        cfg = resolve(IX, "tp8c1pepre", expected, "0" * 40)
        self.assertEqual(cfg["client_env"]["CONC"], "1")
        self.assertEqual(cfg["physical_gpus"], 8)
        self.assertEqual(cfg["golden_acceptance_length"], "4.07")

    def test_sp_graph(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        flag = "SGLANG_OPT_ERGO_SP_PREFILL_GRAPH"
        for control, treatment in [
            ("tp8c16pgivshortpre", "tp8c16pgivspgpre"),
            ("tp8c64wideswarshortpre", "tp8c64spgpre"),
            ("tp8c64spfswarivshortpre", "tp8c64spgivpre"),
        ]:
            a, b = [resolve(IX, name, points[name], "0" * 40) for name in (control, treatment)]
            self.assertEqual(a["example_argv"], b["example_argv"])
            patch = copy.deepcopy(points[treatment])
            self.assertEqual(patch["env"].pop(flag), "1")
            self.assertEqual(len(patch["args"].pop("cuda-graph-bs-prefill")), 55)
            patch["args"]["cuda-graph-max-bs-prefill"] = 2047
            self.assertEqual(patch, points[control])
        name = "tp8c64spgpre"
        for key, value in [
            ("disable-attn-tp-gather", False),
            ("disable-prefill-cuda-graph", True),
            ("cuda-graph-max-bs-prefill", 2047),
            ("cuda-graph-bs-prefill", [2048, 6144]),
            ("cuda-graph-bs-prefill", [2047, 2048, 2048, 6144]),
            ("cuda-graph-bs-prefill", [2048, 2047, 6144]),
            ("cuda-graph-bs-prefill", [2047, 2048, "4096", 6144]),
        ]:
            patch = copy.deepcopy(points[name])
            patch["args"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                resolve(IX, name, patch, "0" * 40)
        patch = copy.deepcopy(points[name])
        del patch["env"][flag]
        with self.assertRaises(ValueError):
            resolve(IX, name, patch, "0" * 40)

    def test_replicated_shared_expert_graph(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        expected = copy.deepcopy(points["tp8c64spgpre"])
        expected["env"]["SGLANG_ERGO_SP_REPLICATED_SHARED"] = "1"
        self.assertEqual(points["tp8c64spgrep"], expected)
        cfg = resolve(IX, "tp8c64spgrep", expected, "0" * 40)
        self.assertEqual(cfg["client_env"]["CONC"], "64")
        self.assertEqual(cfg["physical_gpus"], 8)
        self.assertTrue(cfg["dedicated_client"])
        self.assertEqual(cfg["golden_acceptance_length"], "4.07")

    def test_graph_peer_and_cache_controls(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        for control, treatment in [
            ("tp8c64spfswarivshortpre", "tp8c64highivpre"),
            ("tp8c64spgivpre", "tp8c64spghighiv"),
        ]:
            option = copy.deepcopy(points[treatment])
            ratio = "SGLANG_HICACHE_SWA_HOST_RATIO"
            self.assertEqual(option["env"][ratio], "0.56")
            option["env"][ratio] = "0.16"
            self.assertEqual(option, points[control])
        name = "tp8c32peerspg"
        option = copy.deepcopy(points[name])
        bounds = option["args"]["cuda-graph-bs-prefill"]
        self.assertEqual(len(bounds), 56)
        bounds.remove(4095)
        with self.assertRaisesRegex(ValueError, "peer exchange"):
            resolve(IX, name, option, "0" * 40)
        self.assertEqual(bounds, points["tp8c64spgpre"]["args"]["cuda-graph-bs-prefill"])
        del option["args"]["cuda-graph-bs-prefill"]
        option["args"]["cuda-graph-max-bs-prefill"] = 2047
        self.assertEqual(option["env"].pop("SGLANG_OPT_ERGO_SP_PREFILL_GRAPH"), "1")
        self.assertEqual(option, points["tp8c32peerswarshort"])

    def test_sp_fp32_moe_blend(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        flag = "SGLANG_OPT_ERGO_SP_FP32_MOE_BLEND"
        name = "tp8c64spgrepcolo"
        patch = copy.deepcopy(points[name])
        control = resolve(IX, name, patch, "0" * 40)
        patch["env"][flag] = "1"
        trial = resolve(IX, name, patch, "0" * 40)
        self.assertEqual(trial["example_argv"], control["example_argv"])
        self.assertEqual(trial["golden_acceptance_length"], control["golden_acceptance_length"])
        self.assertNotEqual(
            trial["client_env"]["RECIPE_FINGERPRINT"], control["client_env"]["RECIPE_FINGERPRINT"]
        )
        timed = mode_env(trial, "agentx", "192.0.2.1")
        native = mode_env(dict(trial, ergo_mode="native"), "native", "192.0.2.1")
        self.assertEqual(timed[flag], "1")
        self.assertEqual(native[flag], "1")
        self.assertNotIn("SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS", timed)
        expected = copy.deepcopy(control["official"])
        expected["roles"]["agg"]["env"][flag] = "1"
        self.assertEqual(trial["official"], expected)

        patch["env"][flag] = "0"
        with self.assertRaisesRegex(ValueError, "unexpected feature setting"):
            resolve(IX, name, patch, "0" * 40)
        sharded = copy.deepcopy(points["tp8c64spgpre"])
        sharded["env"][flag] = "1"
        with self.assertRaisesRegex(ValueError, "replicated shared expert"):
            resolve(IX, "tp8c64spgpre", sharded, "0" * 40)

    def test_incompatible_settings(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        for point, env in [
            ("tp8c4pe", {"SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS": "1"}),
            ("tp8c64packed", {"SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT": "0"}),
            ("tp8c8pe", {"SGLANG_OPT_ERGO_PE_RAW_TAIL": "0"}),
            ("tp8c32peershort", {"SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS": "1"}),
            ("tp8c32peershort", {"SGLANG_ERGO_SP_REPLICATED_SHARED": "0"}),
        ]:
            with self.subTest(point=point, env=env):
                patch = copy.deepcopy(points[point])
                patch["env"].update(env)
                with self.assertRaises(ValueError):
                    resolve(IX, point, patch, "0" * 40)

    def test_sp_prefill_bm128_rows(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c76fccolo"
        flag = "SGLANG_OPT_ERGO_SP_PREFILL_BM128_ROWS"
        patch = copy.deepcopy(points[key])
        control = resolve(IX, key, patch, "0" * 40)
        for rows in ("112,128,160,192,224", "112,128,144,160,176,192,208,224"):
            patch["env"][flag] = rows
            trial = resolve(IX, key, patch, "0" * 40)
            expected = copy.deepcopy(control["official"])
            expected["roles"]["agg"]["env"][flag] = rows
            self.assertEqual(trial["official"], expected)
            self.assertEqual(trial["example_argv"], control["example_argv"])
            self.assertEqual(trial["golden_acceptance_length"], "4.07")
            self.assertNotEqual(
                trial["client_env"]["RECIPE_FINGERPRINT"], control["client_env"]["RECIPE_FINGERPRINT"]
            )
            for mode in ("agentx", "native"):
                self.assertEqual(mode_env(dict(trial, ergo_mode=mode), mode, "192.0.2.1")[flag], rows)

        for invalid in ("", "96", "240", "128,128", "160,128", "144", "128,144", None):
            with self.subTest(rows=invalid), self.assertRaisesRegex(ValueError, "SP BM128"):
                patch["env"][flag] = invalid
                resolve(IX, key, patch, "0" * 40)
        for name in ("tp8c64spgrepcolo", "tp8c32peershort"):
            bad = copy.deepcopy(points[name])
            bad["env"][flag] = "112,128"
            with self.subTest(point=name), self.assertRaisesRegex(ValueError, "SP BM128"):
                resolve(IX, name, bad, "0" * 40)

    def test_sp_threshold_keeps_replicated_rows_below_boundary(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c64spgrepcolo"
        name = "SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS"
        control = resolve(IX, key, points[key], "0" * 40)
        for minimum in (513, 1025, 2048):
            with self.subTest(minimum=minimum):
                option = copy.deepcopy(points[key])
                option["env"][name] = str(minimum)
                trial = resolve(IX, key, option, "0" * 40)
                self.assertEqual(trial["example_argv"], control["example_argv"])
                env = trial["official"]["roles"]["agg"]["env"]
                self.assertEqual(env.pop(name), str(minimum))
                self.assertEqual(trial["official"], control["official"])
                option["args"]["cuda-graph-bs-prefill"].remove(minimum - 1)
                with self.assertRaises(ValueError):
                    resolve(IX, key, option, "0" * 40)
        for point, minimum in ((key, "512"), (key, "0"), ("tp8c4pe", "513")):
            option = copy.deepcopy(points[point])
            option["env"][name] = minimum
            with self.assertRaises(ValueError):
                resolve(IX, point, option, "0" * 40)

    def test_peer_exchange_threshold(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c32peerspg"
        name = "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS"
        control = resolve(IX, key, points[key], "0" * 40)
        option = copy.deepcopy(points[key])
        option["env"][name] = "2048"
        trial = resolve(IX, key, option, "0" * 40)
        self.assertEqual(trial["example_argv"], control["example_argv"])
        self.assertEqual(trial["golden_acceptance_length"], control["golden_acceptance_length"])
        self.assertNotEqual(
            trial["client_env"]["RECIPE_FINGERPRINT"], control["client_env"]["RECIPE_FINGERPRINT"]
        )
        expected = copy.deepcopy(control["official"])
        self.assertEqual(expected["roles"]["agg"]["env"][name], "4096")
        expected["roles"]["agg"]["env"][name] = "2048"
        self.assertEqual(trial["official"], expected)
        self.assertEqual(mode_env(trial, "agentx", "192.0.2.1")[name], "2048")
        native = mode_env(dict(trial, ergo_mode="native"), "native", "192.0.2.1")
        self.assertEqual(native[name], "2048")
        option["args"]["cuda-graph-bs-prefill"].remove(2047)
        with self.assertRaises(ValueError):
            resolve(IX, key, option, "0" * 40)
        for point, value in (
            (key, "513"),
            (key, "2049"),
            (key, "0"),
            (key, None),
            (key, 2048),
            ("tp8c32peershort", "2048"),
        ):
            invalid = copy.deepcopy(points[point])
            invalid["env"][name] = value
            with self.assertRaises(ValueError):
                resolve(IX, point, invalid, "0" * 40)

    def test_colocated_client(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        dedicated = resolve(IX, "tp8c64spgrep", points["tp8c64spgrep"], "0" * 40)
        patch = dict(copy.deepcopy(points["tp8c64spgrep"]), client="colocated")
        colocated = resolve(IX, "tp8c64spgrep", patch, "0" * 40)
        self.assertTrue(dedicated["dedicated_client"])
        self.assertFalse(colocated["dedicated_client"])
        self.assertEqual(colocated["nodes"], dedicated["nodes"] - 1)
        self.assertEqual(colocated["physical_gpus"], dedicated["physical_gpus"])
        self.assertNotIn("placement", colocated["official"]["benchmark"])
        self.assertEqual(
            colocated["official"]["roles"]["agg"], dedicated["official"]["roles"]["agg"]
        )
        self.assertEqual(colocated["example_argv"], dedicated["example_argv"])
        self.assertNotEqual(
            colocated["client_env"]["RECIPE_FINGERPRINT"],
            dedicated["client_env"]["RECIPE_FINGERPRINT"],
        )
        with self.assertRaises(ValueError):
            resolve(IX, "tp8c64spgrep", dict(patch, client="dedicated"), "0" * 40)
        self.assertEqual(points["tp8c64spgrepcolo"], patch)
        twin = resolve(IX, "tp8c64spgrepcolo", points["tp8c64spgrepcolo"], "0" * 40)
        self.assertEqual(twin["official"], colocated["official"])
        self.assertFalse(twin["dedicated_client"])

    def test_sp513_stacks(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        for old, new, flags in (
            ("tp8c72fqcolo", "tp8c72fsqcolo", {}),
            (
                "tp8c76ekcolo",
                "tp8c76fbcolo",
                {
                    "SGLANG_OPT_ERGO_BCG_QK_MIN_TOKENS": "1",
                    "SGLANG_OPT_BQV_SCHEDULE_V2": "3",
                    "SGLANG_OPT_ERGO_DRAFT_OWNER_ROWS": "1",
                },
            ),
        ):
            expected = copy.deepcopy(points[old])
            expected["env"].update(flags, SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS="513")
            self.assertEqual(points[new], expected)
            a, b = [resolve(IX, k, points[k], "0" * 40) for k in (old, new)]
            self.assertEqual(a["example_argv"], b["example_argv"])
            self.assertEqual(b["golden_acceptance_length"], "4.07")
            self.assertFalse(b["dedicated_client"])
            self.assertEqual((b["nodes"], b["physical_gpus"]), (2, 8))
            self.assertNotIn("placement", b["official"]["benchmark"])

        key = "tp8c76fbcolo"
        for flag, value in (
            ("SGLANG_OPT_BQV_VERIFY", "0"),
            ("SGLANG_OPT_BQV_SCHEDULE_V2", "4"),
            ("SGLANG_OPT_ERGO_DRAFT_OWNER_ROWS", "2"),
            ("SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL", None),
        ):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                bad = copy.deepcopy(points[key])
                if value is None:
                    del bad["env"][flag]
                else:
                    bad["env"][flag] = value
                resolve(IX, key, bad, "0" * 40)

    def test_compe_points(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        for key, conc in (("tp8c72ekcolo", 72), ("tp8c76ekcolo", 76), ("tp8c72fqcolo", 72)):
            cfg = resolve(IX, key, points[key], "0" * 40)
            args = cfg["official"]["roles"]["agg"]["args"]
            self.assertEqual(cfg["client_env"]["CONC"], str(conc))
            self.assertEqual(args["max-running-requests"], conc)
            self.assertEqual(args["cuda-graph-bs-decode"][-1], conc)
            self.assertFalse(cfg["dedicated_client"])
            self.assertEqual((cfg["nodes"], cfg["physical_gpus"]), (2, 8))

        def no_tp_top_p(p):
            del p["env"]["SGLANG_OPT_DSPARK_TP_TOP_P"]

        def mid_off(p):
            p["env"]["SGLANG_OPT_ERGO_UP_RELU2_TP8_MID"] = "0"

        def grid_at_c96(p):
            p["args"].update({"max-running-requests": 96, "cuda-graph-max-bs-decode": 96})
            p["args"]["cuda-graph-bs-decode"].append(96)

        def unordered_decode(p):
            p["args"]["cuda-graph-bs-decode"].reverse()

        def decode_past_limit(p):
            p["args"]["cuda-graph-bs-decode"].append(80)

        for change in (no_tp_top_p, mid_off, grid_at_c96, unordered_decode, decode_past_limit):
            bad = copy.deepcopy(points["tp8c72ekcolo"])
            change(bad)
            with self.assertRaises(ValueError, msg=change.__name__):
                resolve(IX, "tp8c72ekcolo", bad, "0" * 40)

    def test_fa4_context_point(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        expected = copy.deepcopy(points["tp8c76fbcolo"])
        expected["env"]["SGLANG_OPT_ERGO_CTX_FA4"] = "8"
        self.assertEqual(points["tp8c76fccolo"], expected)
        a, b = [resolve(IX, k, points[k], "0" * 40) for k in ("tp8c76fbcolo", "tp8c76fccolo")]
        self.assertEqual(a["example_argv"], b["example_argv"])
        self.assertNotEqual(
            a["client_env"]["RECIPE_FINGERPRINT"], b["client_env"]["RECIPE_FINGERPRINT"]
        )
        bad = copy.deepcopy(expected)
        bad["env"]["SGLANG_OPT_ERGO_CTX_FA4"] = "16"
        with self.assertRaises(ValueError):
            resolve(IX, "tp8c76fccolo", bad, "0" * 40)

    def test_low_concurrency_pe_points(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        for key, conc, ds in (("tp8c1ficoalcolo", 1, 7), ("tp8c4tsixunioncolo", 4, 6)):
            cfg = resolve(IX, key, points[key], "0" * 40)
            role = cfg["official"]["roles"]["agg"]
            self.assertEqual(cfg["client_env"]["CONC"], str(conc))
            self.assertEqual(role["args"]["speculative-dspark-block-size"], ds)
            self.assertEqual(role["env"]["SGLANG_OPT_ERGO_PERSISTENT_EXPERTS"], "1")
            self.assertFalse(cfg["dedicated_client"])
        for key, flag in (
            ("tp8c1ficoalcolo", "SGLANG_OPT_ERGO_PE8_COALESCED"),
            ("tp8c4tsixunioncolo", "SGLANG_OPT_ERGO_PE_T16"),
        ):
            bad = copy.deepcopy(points[key])
            bad["env"][flag] = "2"
            with self.assertRaises(ValueError):
                resolve(IX, key, bad, "0" * 40)
        off = copy.deepcopy(points["tp8c4tsixunioncolo"])
        off["env"]["SGLANG_OPT_ERGO_PERSISTENT_EXPERTS"] = "0"
        with self.assertRaises(ValueError):
            resolve(IX, "tp8c4tsixunioncolo", off, "0" * 40)

    def test_sp_verify(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c78fmcolo"
        base = points[key]
        threshold = "SGLANG_OPT_ERGO_VERIFY_SEQ_PARALLEL_MIN_ROWS"
        attn = "SGLANG_OPT_ERGO_VERIFY_RS_NORM"
        moe = "SGLANG_OPT_ERGO_VERIFY_MOE_RS_NORM"
        gather = "SGLANG_OPT_ERGO_VERIFY_RS_GATHER"
        control = resolve(IX, key, base, "0" * 40)
        option = copy.deepcopy(base)
        flags = {threshold: "136", attn: "1", moe: "1", gather: "1"}
        option["env"].update(flags)
        cfg = resolve(IX, key, option, "0" * 40)
        expected = copy.deepcopy(control["official"])
        expected["roles"]["agg"]["env"].update(flags)
        self.assertEqual(cfg["official"], expected)
        self.assertEqual(cfg["example_argv"], control["example_argv"])
        self.assertEqual(cfg["golden_acceptance_length"], "4.07")
        for mode in ("native", "agentx"):
            env = mode_env(dict(cfg, ergo_mode=mode), mode, "192.0.2.1")
            self.assertEqual({k: env[k] for k in flags}, flags)
        for group, k, v in (
            ("env", "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM", "0"),
            ("env", "SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL", "0"),
            ("env", "SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS", "0"),
            ("args", "enable-shared-experts-attn-tp", False),
            ("args", "enable-dp-attention", True),
            ("args", "speculative-dspark-block-size", 6),
            ("args", "dtype", "float16"),
        ):
            role = copy.deepcopy(cfg["official"]["roles"]["agg"])
            role[group][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_extensions(8, role, option["env"])
        for overrides in (
            {threshold: "128"}, {threshold: 136}, {threshold: None},
            {attn: "0"}, {moe: True}, {gather: "2"},
        ):
            bad = copy.deepcopy(option)
            bad["env"].update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve(IX, key, bad, "0" * 40)
        missing = copy.deepcopy(option)
        del missing["env"][threshold]
        with self.assertRaisesRegex(ValueError, "SP verify"):
            resolve(IX, key, missing, "0" * 40)
        orphan = copy.deepcopy(base)
        orphan["env"].update({threshold: "136", gather: "1"})
        with self.assertRaisesRegex(ValueError, "SP verify gather"):
            resolve(IX, key, orphan, "0" * 40)
        gap = copy.deepcopy(option)
        gap["args"]["cuda-graph-bs-decode"].remove(16)
        with self.assertRaisesRegex(ValueError, "SP verify"):
            resolve(IX, key, gap, "0" * 40)

    def test_f6_c78_point(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        cfg = resolve(IX, "tp8c78fmcolo", points["tp8c78fmcolo"], "0" * 40)
        role = cfg["official"]["roles"]["agg"]
        self.assertEqual(cfg["client_env"]["CONC"], "78")
        self.assertEqual(role["args"]["max-running-requests"], 78)
        self.assertEqual(role["args"]["cuda-graph-bs-decode"][-1], 78)
        for name, value in (
            ("SGLANG_OPT_ERGO_CTX_FA4", "8"),
            ("SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS", "2048"),
            ("SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS", "513"),
        ):
            self.assertEqual(role["env"][name], value)
        self.assertEqual((cfg["nodes"], cfg["physical_gpus"]), (2, 8))
        self.assertFalse(cfg["dedicated_client"])

    def test_mi8_c9_ep8_points(self) -> None:
        # codex-06 C9 W3600 pair: 3830942 (EP8 XOR replicas, MI8 L1) and control 3830896.
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        expected = {
            "tp8c9xsplitpre": "cfe4ad24",
            "tp8c9vcontrolpre": "3c4de528",
        }
        for key, prefix in expected.items():
            cfg = resolve(IX, key, points[key], "0" * 40)
            self.assertTrue(cfg["client_env"]["RECIPE_FINGERPRINT"].startswith(prefix), key)
            self.assertEqual(cfg["client_env"]["CONC"], "9")
            self.assertEqual((cfg["nodes"], cfg["physical_gpus"]), (2, 8))
            self.assertFalse(cfg["dedicated_client"])
        env = resolve(IX, "tp8c9xsplitpre", points["tp8c9xsplitpre"], "0" * 40)["official"]["roles"]["agg"]["env"]
        for name, value in (
            ("SGLANG_OPT_ERGO_EP8_REPLICAS", "8"),
            ("SGLANG_OPT_ERGO_EP8_REPLICAS_XOR", "1"),
            ("SGLANG_OPT_ERGO_EP8_REPLICAS_STEP_VOTES", "2"),
            ("SGLANG_OPT_ERGO_PE8_COALESCED", "1"),
            ("SGLANG_OPT_ERGO_PE8_STABLE", "1"),
        ):
            self.assertEqual(env[name], value)

    def test_f8_c78_point(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c78fgcolo"
        cfg = resolve(IX, key, points[key], "0" * 40)
        # Match the staged C78 AgentX and native pair, including decode widths.
        self.assertEqual(
            cfg["client_env"]["RECIPE_FINGERPRINT"],
            "f7fe82aaebfd7b3136ac0881a8214b2c58235fb2eeb84468a2aa35ca38257751",
        )
        self.assertEqual((cfg["nodes"], cfg["physical_gpus"]), (2, 8))
        self.assertFalse(cfg["dedicated_client"])
        self.assertEqual(cfg["golden_acceptance_length"], "4.07")
        self.assertEqual(cfg["client_env"]["CONC"], "78")
        role = cfg["official"]["roles"]["agg"]
        self.assertEqual(
            role["args"]["cuda-graph-bs-decode"],
            list(range(1, 41)) + list(range(42, 65, 2)) + [68, 72, 76, 78],
        )
        for mode in ("agentx", "native"):
            env = mode_env(dict(cfg, ergo_mode=mode), mode, "192.0.2.1")
            for name, value in (
                ("SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM", "1"),
                ("SGLANG_OPT_ERGO_SP_PREFILL_BM128_ROWS", "112,128,160,192,224"),
                ("SGLANG_OPT_ERGO_VERIFY_SEQ_PARALLEL_MIN_ROWS", "136"),
                ("SGLANG_OPT_ERGO_VERIFY_RS_NORM", "1"),
                ("SGLANG_OPT_ERGO_VERIFY_MOE_RS_NORM", "1"),
                ("SGLANG_OPT_ERGO_VERIFY_RS_GATHER", "1"),
            ):
                self.assertEqual(env[name], value)

    def test_f8_c80_paced_point(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c80fgpcolo"
        cfg = resolve(IX, key, points[key], "0" * 40)
        # Match the staged C80 paced AgentX and native pair (claude-23 g24/g25).
        self.assertEqual(
            cfg["client_env"]["RECIPE_FINGERPRINT"],
            "226afe7f9189df44afffca3740b284e2e8d4cc4c0f1e5465c7d84a261fa56976",
        )
        self.assertEqual((cfg["nodes"], cfg["physical_gpus"]), (2, 8))
        self.assertFalse(cfg["dedicated_client"])
        self.assertEqual(cfg["client_env"]["CONC"], "80")
        args = cfg["official"]["roles"]["agg"]["args"]
        self.assertEqual(args["schedule-policy"], "shortest-prefill-first")
        self.assertEqual(args["prefill-decode-interval"], 12)
        self.assertEqual(args["shortest-prefill-aging-factor"], 0.02)
        self.assertEqual(args["max-running-requests"], 80)
        self.assertEqual(
            args["cuda-graph-bs-decode"],
            list(range(1, 41)) + list(range(42, 65, 2)) + [68, 72, 76, 78, 80],
        )
        for mode in ("agentx", "native"):
            env = mode_env(dict(cfg, ergo_mode=mode), mode, "192.0.2.1")
            self.assertEqual(env["SGLANG_HICACHE_SWA_HOST_RATIO"], "0.24")
            self.assertEqual(env["SGLANG_OPT_ERGO_VERIFY_RS_GATHER"], "1")
        # The aging factor needs shortest-prefill-first and a bounded positive value.
        for change in (
            {"schedule-policy": "fcfs"},
            {"shortest-prefill-aging-factor": 0},
            {"shortest-prefill-aging-factor": 1.5},
            {"shortest-prefill-aging-factor": True},
            {"shortest-prefill-aging-factor": "0.02"},
        ):
            bad = copy.deepcopy(points[key])
            bad["args"].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "aging"):
                resolve(IX, key, bad, "0" * 40)

    def test_key_sets_client_concurrency(self) -> None:
        template = resolve(IX, "tp8c1pepre", {"template": "tp8c14"}, "0" * 40)
        cfg = resolve(IX, "tp8c12", {"template": "tp8c14"}, "0" * 40)
        self.assertEqual(cfg["client_env"]["CONC"], "12")
        self.assertEqual(cfg["client_env"]["CONC_LIST"], "12")
        cli = cfg["example_argv"]
        self.assertEqual(cli[cli.index("--concurrency") + 1], "12")
        self.assertEqual(cfg["official"], template["official"])
        self.assertNotEqual(
            cfg["client_env"]["RECIPE_FINGERPRINT"], template["client_env"]["RECIPE_FINGERPRINT"]
        )
        for key in ("tp8c0", "tp8c012", "tp6c12"):
            with self.assertRaises(ValueError):
                resolve(IX, key, {"template": "tp8c14"}, "0" * 40)

    def test_timed_native_pairs(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        fingerprints = set()
        for point, patch in points.items():
            with self.subTest(point=point):
                cfg = resolve(IX, point, patch, "0" * 40)
                tp, conc = map(int, POINT.fullmatch(point).groups())
                self.assertEqual(cfg["physical_gpus"], tp)
                self.assertEqual(cfg["official"]["roles"]["agg"]["nodes"] * 4, tp)
                cli = cfg["example_argv"]
                for option, required in [
                    ("--concurrency", str(conc)),
                    ("--benchmark-duration", "3600"),
                    ("--warmup-grace-period", "3600"),
                ]:
                    self.assertEqual(cli.count(option), 1)
                    self.assertEqual(cli[cli.index(option) + 1], required)

                # A code-only control can run the same recipe on the stock and optimized pins.
                identity = (point.endswith("baseline"), cfg["client_env"]["RECIPE_FINGERPRINT"])
                self.assertNotIn(identity, fingerprints)
                fingerprints.add(identity)
                args = cfg["official"]["roles"]["agg"]["args"]
                block = args["speculative-dspark-block-size"]
                self.assertEqual(cfg["golden_acceptance_length"], GOLDEN[block])
                timed = mode_env(cfg, "agentx", "192.0.2.1")
                native = mode_env(dict(cfg, ergo_mode="native"), "native", "192.0.2.1")
                self.assertFalse(simulation(native))
                self.assertEqual(
                    native, {k: v for k, v in timed.items() if k not in simulation(timed)}
                )
                if point.endswith("pre"):
                    self.assertEqual(timed["SGLANG_OPT_ERGO_PREBUILD_TOP_P_CLUSTER"], "1")
                    self.assertEqual(
                        timed.get("SGLANG_OPT_ERGO_PREBUILD_AIR_TOP_P_SPLIT"),
                        "1" if conc == 64 else None,
                    )
                    self.assertEqual(
                        timed.get("SGLANG_LOG_ERGO_NATIVE_LIMITS"),
                        "1" if conc >= 16 else None,
                    )
                # A graph spanning the sequence-parallel threshold can select a
                # different residual-add kernel from the unmodified prefill path.
                self.assertNotIn("SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS", timed)
                if not args["disable-prefill-cuda-graph"]:
                    self.assertEqual(args["cuda-graph-backend-prefill"], "breakable")
                    threshold = int(
                        timed.get("SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS", "2048")
                    )
                    if timed.get("SGLANG_OPT_ERGO_SP_PREFILL_GRAPH") == "1":
                        self.assertTrue(args["disable-attn-tp-gather"])
                        self.assertIn(threshold - 1, args["cuda-graph-bs-prefill"])
                        self.assertEqual(args["cuda-graph-max-bs-prefill"], 6144)
                    else:
                        self.assertNotIn("cuda-graph-bs-prefill", args)
                        self.assertLess(args["cuda-graph-max-bs-prefill"], threshold)
                if timed.get("SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV") == "5":
                    self.assertEqual(tp, 8)
                    self.assertEqual(args["attention-backend"], "trtllm_mha")

                cap = args["max-running-requests"]
                for key, positions in [
                    ("SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS", block + 1),
                    ("SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS", block),
                ]:
                    if key in timed:
                        self.assertGreaterEqual(int(timed[key]), cap * positions)

    def test_reject_stale_fingerprint(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        point = "tp8c8fastshort"
        base = resolve(IX, point, points[point], "0" * 40)
        for mode in ("agentx", "native"):
            for field in ("environment", "argument", "client", "missing"):
                cfg = copy.deepcopy(base)
                cfg["ergo_mode"] = mode
                role = cfg["official"]["roles"]["agg"]
                if field == "environment":
                    role["env"]["SGLANG_OPT_BQV_VERIFY"] = "0"
                elif field == "argument":
                    role["args"]["prefill-decode-interval"] += 1
                elif field == "client":
                    cfg["client_env"]["DURATION"] = "120"
                else:
                    del cfg["client_env"]["RECIPE_FINGERPRINT"]
                with self.assertRaisesRegex(ValueError, "recipe fingerprint"):
                    mode_env(cfg, mode, "192.0.2.1")

    def test_reject_precision_or_curve_override(self) -> None:
        base = resolve(IX, "tp8c8", {"template": "tp8c1"}, "0" * 40)
        for change in ("dtype", "kv-cache-dtype", "enable-fp32-lm-head", "golden"):
            with self.subTest(change=change):
                cfg = copy.deepcopy(base)
                if change == "golden":
                    cfg["golden_acceptance_length"] = "3.96"
                else:
                    cfg["official"]["roles"]["agg"]["args"][change] = None
                with self.assertRaises(ValueError):
                    mode_env(cfg, "agentx", "192.0.2.1")


if __name__ == "__main__":
    unittest.main()
