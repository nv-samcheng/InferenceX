"""Checks for reviewed overrides, DeepGEMM variants and qualification."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import build_server
import qualify
import render
import yaml
from server import deepgemm_proof, mode_env
from test_compare import fixture

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"
REV = "0" * 40


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Scratch(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class VariantTest(Scratch):
    def setUp(self) -> None:
        super().setUp()
        self.source = self.dir / "image"
        self.header = build_server.MEGA_HEADER
        base = self.source / self.header
        base.parent.mkdir(parents=True)
        base.write_bytes(b"image")
        (self.source / "abi.so").write_bytes(b"abi")
        self.output = self.dir / "out"
        wheel = self.output / "site/sgl_nvidia_mega/ergo/deepgemm/worker.cuh"
        wheel.parent.mkdir(parents=True)
        wheel.write_bytes(b"worker")
        pins = {"original": sha(b"image"), "installed": sha(b"worker")}
        self.variant = {"name": "worker", "files": {self.header: pins}}

    def test_worker_package(self) -> None:
        receipt = build_server.install_deepgemm(self.output, self.variant, self.source)
        target = self.output / "dg/deep_gemm"
        self.assertEqual((target / self.header).read_bytes(), b"worker")
        self.assertEqual((target / "abi.so").read_bytes(), b"abi")
        self.assertEqual((self.source / self.header).read_bytes(), b"image")
        build = {
            "imports": {"sglang": "/w/b/site/sglang/__init__.py"},
            "deepgemm": receipt,
        }
        env = deepgemm_proof(build, self.variant)
        self.assertEqual(env["PYTHONPATH"], "/w/b/site:/w/b/dg")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            deepgemm_proof(build, None)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            deepgemm_proof({"imports": build["imports"]}, self.variant)

    def test_invalid_source(self) -> None:
        for side in ("original", "installed"):
            bad = copy.deepcopy(self.variant)
            bad["files"][self.header][side] = "0" * 64
            with self.assertRaisesRegex(ValueError, "header"):
                build_server.install_deepgemm(self.output, bad, self.source)
        for changes in ({"name": "../worker"}, {"files": {}}, {"diff": ""}):
            with self.assertRaises(ValueError):
                build_server.install_deepgemm(self.output, {**self.variant, **changes}, self.source)

    def test_selection_changes_fingerprint(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        base = points["tp8c16pgivshortprexor"]
        plain = render.resolve(IX, "tp8c18x", base, REV)
        tuned = render.resolve(
            IX, "tp8c18x", {**base, "deepgemm": "split-hints-e320"}, REV
        )
        self.assertNotEqual(
            plain["client_env"]["RECIPE_FINGERPRINT"],
            tuned["client_env"]["RECIPE_FINGERPRINT"],
        )
        mode_env(tuned, "agentx", "192.0.2.1")
        path = self.dir / "ref.json"
        path.write_text(json.dumps(tuned))
        self.assertEqual(
            build_server.selected_variant(path, "agg")["name"], "split-hints-e320"
        )
        with self.assertRaises(ValueError):
            render.resolve(
                IX,
                "tp8c18x",
                {**points["tp8c16pgivshortpre"], "deepgemm": "split-hints-e320"},
                REV,
            )


class ReviewedTest(Scratch):
    def table(self, text: str):
        (self.dir / "reviewed.yaml").write_text(text)
        return mock.patch.object(render, "HERE", self.dir)

    def test_admitted_values(self) -> None:
        patch = {"template": "tp8c14", "args": {"max-prefill-tokens": 8192}}
        with self.table("args: {max-prefill-tokens: [8192]}\nenv: {SGLANG_X: any}\n"):
            cfg = render.resolve(IX, "tp8c9x", {**patch, "env": {"SGLANG_X": "3"}}, REV)
            self.assertEqual(cfg["official"]["roles"]["agg"]["env"]["SGLANG_X"], "3")
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                render.resolve(
                    IX, "tp8c9x", {**patch, "args": {"max-prefill-tokens": 1}}, REV
                )
        with (
            self.table("args: {}\nenv: {}\n"),
            self.assertRaisesRegex(ValueError, "unsupported"),
        ):
            render.resolve(IX, "tp8c9x", patch, REV)

    def test_locked(self) -> None:
        for text in (
            "args: {kv-cache-dtype: any}",
            "args: {speculative-draft-window-size: any}",
            "env: {SGLANG_SIMULATE_ACC_LEN: any}",
            "env: {SGLANG_RAGGED_VERIFY_MODE: any}",
        ):
            with (
                self.subTest(text=text),
                self.table(text),
                self.assertRaisesRegex(ValueError, "locked"),
            ):
                render.reviewed()

    def test_superseded_rule(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        patch = copy.deepcopy(points["tp8c16pgivshortprexor"])
        patch["env"]["SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS"] = "32"
        table = 'env: {SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS: ["32"], SGLANG_X: ["1"]}\n'
        with self.table(table), self.assertRaisesRegex(ValueError, "eight slots"):
            render.resolve(IX, "tp8c18x", patch, REV)
        with self.table(table + 'superseded: {replicas: {SGLANG_X: ["1"]}}\n'):
            with self.assertRaisesRegex(ValueError, "eight slots"):
                render.resolve(IX, "tp8c18x", patch, REV)
            patch["env"]["SGLANG_X"] = "1"
            render.resolve(IX, "tp8c18x", patch, REV)
        for bad in ("{other: {}}", '{replicas: {SGLANG_Y: ["1"]}}'):
            with self.table(f"superseded: {bad}\n"), self.assertRaises(ValueError):
                render.reviewed()

    def test_moved_prefill_thresholds(self) -> None:
        points = yaml.safe_load((HERE / "points.yaml").read_text())
        patch = copy.deepcopy(points["tp8c32peerspg"])
        sp = "SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS"
        peer = "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS"
        patch["env"].update({sp: "385", peer: "1025"})
        table = f'env: {{{sp}: ["385"], {peer}: ["4096", "1025", "1001"]}}\n'
        with self.table(table):
            render.resolve(IX, "tp8c40x", patch, REV)
            patch["env"][peer] = "1001"
            with self.assertRaisesRegex(ValueError, "peer exchange"):
                render.resolve(IX, "tp8c40x", patch, REV)
            patch["env"][peer] = "1025"
            patch["args"]["cuda-graph-bs-prefill"].remove(384)
            with self.assertRaisesRegex(ValueError, "SP threshold"):
                render.resolve(IX, "tp8c40x", patch, REV)

    def test_combinations(self) -> None:
        args = {
            "tensor-parallel-size": 8,
            "expert-parallel-size": 8,
            "disable-attn-tp-gather": True,
        }
        tpx = {"SGLANG_OPT_ERGO_TP_EXPERTS": "1", "SGLANG_OPT_ERGO_TP_EXPERTS_MAX_ROWS": "128"}
        spv = "SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS"
        render.check_combinations({"args": args, "env": {**tpx, spv: "129"}})
        for env in (
            {**tpx, spv: "128"},
            {"SGLANG_OPT_ERGO_OWNER_TAIL": "1", "SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP": "1"},
            {"SGLANG_OPT_ERGO_FUSED_VERIFY": "1", "SGLANG_OPT_ERGO_EP8_REPLICAS": "8"},
        ):
            with self.subTest(env=env), self.assertRaises(ValueError):
                render.check_combinations({"args": args, "env": env})
        wide = {"tensor-parallel-size": 16, "expert-parallel-size": 16, "attn-dp-size": 2}
        render.check_combinations({"args": wide, "env": {}}, "wide-ep-group")
        wide["attn-dp-size"] = 4
        with self.assertRaisesRegex(ValueError, "wide-ep-group"):
            render.check_combinations({"args": wide, "env": {}}, "wide-ep-group")

    def test_committed_table(self) -> None:
        render.reviewed()


def log(
    seconds: float = 3600, cancelled: int = 3, sent: int = 4803, grace: bool = True
) -> str:
    start = 10**18
    stop = start + int(seconds * 1e9)
    return (
        "Phase profiling (profiling) started | phase_index=0 | target: 3600.0s duration\n"
        "Timeout of 3599.99s elapsed for event 'profiling phase sending'\n"
        f"Phase profiling (profiling) sending complete | sent={sent:,}, completed=1\n"
        f"PhaseRecordsStats(phase=CreditPhase.PROFILING, start_ns={start}, sent_end_ns={stop}, "
        f"requests_end_ns={stop + 30 * 10**9}, final_requests_completed=4800, "
        f"final_requests_cancelled={cancelled}, final_request_errors=0, timeout_triggered=True, "
        f"grace_period_timeout_triggered={grace}, was_cancelled=False)\n"
    )


def counters(requests: int, tokens: int, steps: int, engine: str = "unified") -> str:
    return "".join(
        f'sglang:{name}_total{{engine_type="{engine}"}} {value}\n'
        for name, value in (
            ("num_requests", requests),
            ("generation_tokens", tokens),
            ("spec_verify_calls", steps),
        )
    )


class QualifyTest(Scratch):
    def test_window(self) -> None:
        self.assertEqual(qualify.phase(log())["cancelled"], 3)
        for bad in (
            log(seconds=1800),
            log(sent=4900),
            log(grace=False),
            log().replace("3600.0s", "900.0s"),
        ):
            with self.assertRaises(ValueError):
                qualify.phase(bad)

    def test_load(self) -> None:
        text = (
            "TrajectorySource: built 20 trajectories from 393 traces\n"
            "Session-tree slots for phase profiling: peak_open=20 (target concurrency 20);"
        )
        qualify.load_check(text, 20)
        with self.assertRaises(ValueError):
            qualify.load_check(text.replace("peak_open=20", "peak_open=19"), 20)

    def test_acceptance(self) -> None:
        self.assertEqual(qualify.golden(7), 4.07)
        (self.dir / "metrics.before.prom").write_text(counters(0, 0, 0))
        (self.dir / "metrics.after.prom").write_text(counters(10, 410, 100))
        self.assertEqual(qualify.realized_acceptance(self.dir), 4.0)
        before = {"p": counters(0, 0, 0, "prefill"), "d": counters(0, 0, 0, "decode")}
        after = {
            "p": counters(10, 10, 0, "prefill"),
            "d": counters(10, 310, 100, "decode"),
        }
        (self.dir / "metrics.before.json").write_text(json.dumps(before))
        (self.dir / "metrics.after.json").write_text(json.dumps(after))
        self.assertEqual(qualify.realized_acceptance(self.dir), 3.0)

    def test_markers(self) -> None:
        (self.dir / "reviewed.yaml").write_text("expect: {SGLANG_X: engaged}\n")
        (self.dir / "server.log").write_text("nothing\n")
        cfg = {"official": {"roles": {"agg": {"env": {"SGLANG_X": "1"}}}}}
        with mock.patch.object(qualify, "HERE", self.dir):
            self.assertEqual(qualify.missing_markers(self.dir, cfg, {}), ["agg: engaged"])
            (self.dir / "server.log").write_text("now engaged\n")
            self.assertEqual(qualify.missing_markers(self.dir, cfg, {}), [])
            role = {"env": {"SGLANG_X": "1"}, "args": {"attn-dp-size": 2}}
            cfg = {"official": {"roles": {"decode": role}, "ergo_fleet": {}}}
            worker = {"name": "decode0", "role": "decode", "first": 2, "nodes": list("abcd")}
            (self.dir / "server-rank4.log").write_text("nothing\n")
            layout = {"workers": [worker]}
            self.assertEqual(
                qualify.missing_markers(self.dir, cfg, layout), ["decode0/dp1: engaged"]
            )

    def test_reproduction(self) -> None:
        def trial(job: str, output: int) -> dict:
            path = self.dir / f"{job}.json"
            path.write_text(json.dumps(fixture(conc=20, output=output)))
            return dict(
                job=job,
                point="tp8c20x",
                score=str(path),
                commits={},
                recipe_fingerprint="f",
                native={"job": job + "n"},
            )

        # MI16 output is 90.06: 140 clears level 3 and 120 clears level 2.
        result = qualify.reproduced(trial("1", 140), trial("2", 120), [16], [])
        self.assertEqual(result["levels"], {16: [1, 2]})
        with self.assertRaises(ValueError):
            qualify.reproduced(trial("1", 140), trial("1", 140), [16], [])
        with self.assertRaises(ValueError):
            qualify.reproduced(
                trial("1", 140),
                {**trial("2", 140), "recipe_fingerprint": "g"},
                [16],
                [],
            )


if __name__ == "__main__":
    unittest.main()
