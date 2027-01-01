"""Exercise every standalone recipe with the upstream AgentX generator."""

import copy
import unittest
from pathlib import Path

import yaml

from render import GRID, POINT, resolve, superseded
from server import mode_env, simulation

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"
GOLDEN = {1: "1.85", 2: "2.52", 3: "3.06", 4: "3.44", 5: "3.73", 6: "3.96", 7: "4.07", 8: "4.28"}


class RecipeTest(unittest.TestCase):
    def test_full_offered_load(self) -> None:
        options = yaml.safe_load((HERE / "points.yaml").read_text())
        base, alt = "tp8c48serve", "tp8c64serve"
        self.assertEqual(options[base], options[alt])
        control = resolve(IX, base, copy.deepcopy(options[base]), "0" * 40)
        full = resolve(IX, alt, copy.deepcopy(options[alt]), "0" * 40)
        self.assertEqual(full["client_env"]["CONC"], "64")
        self.assertEqual(full["client_env"]["DURATION"], "3600")
        self.assertEqual(full["official"], control["official"])

    def test_early_offered_load(self) -> None:
        settings = yaml.safe_load((HERE / "points.yaml").read_text())
        for load in (2, 4, 6):
            self.assertEqual(settings[f"tp8c{load}early"], settings["tp8c8early"])

    def test_context_comparison(self) -> None:
        settings = yaml.safe_load((HERE / "points.yaml").read_text())
        base, alt = "tp8c8early", "tp8c8causal"
        control = resolve(IX, base, copy.deepcopy(settings[base]), "0" * 40)
        changed = resolve(IX, alt, copy.deepcopy(settings[alt]), "0" * 40)
        worker = changed["official"]["roles"]["agg"]
        self.assertEqual(worker["env"].pop("SGLANG_OPT_ERGO_CTX_FA4"), "8")
        self.assertEqual(control["official"], changed["official"])
        for key in ("CONC", "DURATION"):
            self.assertEqual(control["client_env"][key], changed["client_env"][key])

    def test_ready_offered_load(self) -> None:
        options = yaml.safe_load((HERE / "points.yaml").read_text())
        base = "tp8c48ready"
        control = resolve(IX, base, copy.deepcopy(options[base]), "0" * 40)
        for load in (16, 32):
            point = f"tp8c{load}ready"
            with self.subTest(point=point):
                cfg = resolve(IX, point, copy.deepcopy(options[point]), "0" * 40)
                self.assertEqual(cfg["client_env"]["CONC"], str(load))
                self.assertEqual(cfg["client_env"]["DURATION"], "3600")
                for key in ("official", "nodes", "physical_gpus", "dedicated_client", "golden_acceptance_length"):
                    self.assertEqual(cfg[key], control[key], key)

    def test_expert_mismatch(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        replica = "tp8c16pgivshortprexor"
        for changes, message in [
            ({"SGLANG_OPT_ERGO_PE_T16": "1"}, "T16 requires"),
            ({"SGLANG_OPT_ERGO_EP8_REPLICAS": "4"}, "eight slots"),
            ({"SGLANG_OPT_ERGO_EP8_REPLICAS_STEP_VOTES": "0"}, "step voting"),
            ({"SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE": "0"}, "fused token-major"),
            ({"SGLANG_OPT_ERGO_PE8_MEGA": "1"}, "cannot use persistent experts"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                option = copy.deepcopy(points[replica])
                option["env"].update(changes)
                resolve(IX, replica, option, "0" * 40)

    def test_replica_prefill_vote_threshold(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        key = "tp8c16pgivshortprexor"
        for rows in (2047, 4095, 4096, 6144):
            with self.subTest(rows=rows):
                option = copy.deepcopy(points[key])
                option["args"]["cuda-graph-max-bs-prefill"] = rows
                if rows < 4096:
                    resolve(IX, key, option, "0" * 40)
                else:
                    with self.assertRaisesRegex(ValueError, "voting"):
                        resolve(IX, key, option, "0" * 40)
        option = copy.deepcopy(points[key])
        option["args"] = points["tp8c16pgivspgpre"]["args"]
        option["env"]["SGLANG_OPT_ERGO_SP_PREFILL_GRAPH"] = "1"
        with self.assertRaisesRegex(ValueError, "voting"):
            resolve(IX, key, option, "0" * 40)

    def test_tall_expert_dispatch_and_curve(self) -> None:
        options = yaml.safe_load((HERE / "points.yaml").read_text())
        for base, variant in [
            ("tp8c4pehost", "tp8c4pehosttallseven"),
            ("tp8c4pehostsix", "tp8c4pehosttallsix"),
        ]:
            with self.subTest(point=variant):
                control = resolve(IX, base, options[base], "0" * 40)
                changed = resolve(IX, variant, options[variant], "0" * 40)
                block = changed["official"]["roles"]["agg"]["args"]["speculative-dspark-block-size"]
                self.assertEqual(changed["golden_acceptance_length"], GOLDEN[block])
                for mode in ("native", "agentx"):
                    a = mode_env(dict(control, ergo_mode=mode), mode, "192.0.2.1")
                    b = mode_env(dict(changed, ergo_mode=mode), mode, "192.0.2.1")
                    self.assertEqual(b.pop("SGLANG_OPT_ERGO_PE_T16"), "1")
                    self.assertEqual(a, b)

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

    def test_incompatible_settings(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        for point, env in [
            ("tp8c4pe", {"SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS": "1"}),
            ("tp8c8pe", {"SGLANG_OPT_ERGO_PE_RAW_TAIL": "0"}),
            ("tp8c32peershort", {"SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS": "1"}),
            ("tp8c32peershort", {"SGLANG_ERGO_SP_REPLICATED_SHARED": "0"}),
        ]:
            with self.subTest(point=point, env=env):
                patch = copy.deepcopy(points[point])
                patch["env"].update(env)
                with self.assertRaises(ValueError):
                    resolve(IX, point, patch, "0" * 40)

    def test_out_of_grid_traffic(self) -> None:
        grid = resolve(IX, "tp8c16", {"template": "tp8c14"}, "0" * 40)
        for conc in (2, 12, 21, 96):
            cfg = resolve(IX, f"tp8c{conc}", {"template": "tp8c14"}, "0" * 40)
            cli = cfg["example_argv"]
            self.assertEqual(cli[cli.index("--concurrency") + 1], str(conc))
            self.assertEqual(cfg["official"], grid["official"])
            self.assertEqual(cfg["physical_gpus"], 8)
            self.assertNotEqual(
                cfg["client_env"]["RECIPE_FINGERPRINT"], grid["client_env"]["RECIPE_FINGERPRINT"]
            )
            mode_env(cfg, "agentx", "192.0.2.1")
        for name in ("tp8c0", "tp8c012", "tp6c12", "tp8c12x1", "tp8c12baseline"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve(IX, name, {"template": "tp8c14"}, "0" * 40)

    def test_client_placement(self) -> None:
        moved = resolve(IX, "tp8c40", {"template": "tp8c24", "client": "dedicated"}, "0" * 40)
        self.assertEqual((moved["dedicated_client"], moved["nodes"]), (True, 3))
        self.assertEqual(moved["physical_gpus"], 8)
        back = resolve(IX, "tp8c20", {"template": "tp8c36", "client": "colocated"}, "0" * 40)
        self.assertEqual((back["dedicated_client"], back["nodes"]), (False, 2))
        with self.assertRaises(ValueError):
            resolve(IX, "tp8c20", {"template": "tp8c36", "client": "elsewhere"}, "0" * 40)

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
                if point.endswith("pre") and conc in GRID:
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
                lifted = superseded(cfg["official"]["roles"]["agg"])
                if not args["disable-prefill-cuda-graph"] and "prefill-graphs" not in lifted:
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
                    if key in timed and "features" not in lifted:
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
