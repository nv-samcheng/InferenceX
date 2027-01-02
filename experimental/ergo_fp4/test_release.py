import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import build_server
import offload
import qualify
import render
import score_release
import yaml
from server import deepgemm_proof
from test_compare import fixture

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"
REV = "0" * 40


class Scratch(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class PackageTest(Scratch):
    def test_image_dependency_paths_are_data_only(self) -> None:
        dep = self.dir / "image-dependencies.pth"
        dep.write_text("/image/dependencies\n")
        build_server.check_dependencies(self.dir, ["/image/dependencies"])
        with self.assertRaisesRegex(RuntimeError, "paths changed"):
            build_server.check_dependencies(self.dir, ["/other"])
        (self.dir / "other.pth").write_text("import unexpected\n")
        with self.assertRaisesRegex(RuntimeError, "Unexpected dependency"):
            build_server.check_dependencies(self.dir, ["/image/dependencies"])

    def test_native_package_name_and_header_integrity(self) -> None:
        wheel = self.dir / "sgl_deep_gemm-1.0-cp312-cp312-linux_aarch64.whl"
        header = "deep_gemm/include/kernel.cuh"
        with ZipFile(wheel, "w") as z:
            z.writestr(header, b"native kernel")
            z.writestr("sgl_deep_gemm-1.0.dist-info/METADATA", b"")
        site = self.dir / "site"
        with ZipFile(wheel) as z:
            z.extractall(site)
        installed = build_server.check_install(site, [wheel], self.dir, False)
        self.assertEqual(installed["deep_gemm"]["files"], 1)
        (site / header).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "package contents"):
            build_server.check_install(site, [wheel], self.dir, False)

    def test_native_dispatch_must_match_receipt(self) -> None:
        env = {"SGLANG_OPT_ERGO_MEGA_MOE_DP": "broadcast", "SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M": "19"}
        policy = render.deepgemm_policy("wide-exact-v2", env)
        build = {"mega_check": {"policies": {"wide-exact-v2": "0" * 64, "tp8-tuned": "1" * 64}}}
        tune = {"SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE": "1"}
        self.assertEqual(deepgemm_proof(build, None, tune)["name"], "tp8-tuned")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            deepgemm_proof(build, policy, env)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            deepgemm_proof(build, policy, {**env, **tune})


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
                render.resolve(IX, "tp8c9x", {**patch, "args": {"max-prefill-tokens": 1}}, REV)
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
            "env: {SGLANG_ENABLE_ERGO_STRICT_RUNTIME: any}",
        ):
            with (
                self.subTest(text=text),
                self.table(text),
                self.assertRaisesRegex(ValueError, "locked"),
            ):
                render.reviewed()

    def test_superseded_rule(self) -> None:
        points = yaml.safe_load((HERE / "test_fixtures.yaml").read_text())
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
        points = yaml.safe_load((HERE / "test_fixtures.yaml").read_text())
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
        render.check_combinations({"args": wide, "env": {}}, "wide-exact-v2")
        wide["attn-dp-size"] = 4
        with self.assertRaisesRegex(ValueError, "attention groups"):
            render.check_combinations({"args": wide, "env": {}}, "wide-exact-v2")

    def test_added_combinations(self) -> None:
        args = {
            "tensor-parallel-size": 8,
            "expert-parallel-size": 8,
            "disable-attn-tp-gather": True,
            "enable-shared-experts-attn-tp": True,
            "moe-a2a-backend": "megamoe",
            "speculative-dspark-block-size": 7,
        }
        wide = {**args, "tensor-parallel-size": 16, "expert-parallel-size": 16, "attn-dp-size": 2}
        draft = {"SGLANG_OPT_ERGO_DRAFT": "1", "SGLANG_OPT_DFLASH_AR_NORM_FUSION": "1"}
        fused = {
            "SGLANG_OPT_ERGO_SP_FUSED_MIN_TOKENS": "64",
            "SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL": "1",
            "SGLANG_ERGO_SP_REPLICATED_SHARED": "1",
            "SGLANG_ERGO_FUSE_QK_NORM": "1",
            "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS": "4096",
        }
        split = {
            "SGLANG_OPT_ERGO_SPLIT_EXPERTS": "1",
            "SGLANG_OPT_ERGO_MEGA_MOE_DP": "broadcast",
            "SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS": "64",
        }
        for a, env in ((args, draft), (wide, draft), (args, fused), (wide, split)):
            render.check_combinations({"args": a, "env": env})
        for a, env in (
            ({**wide, "attn-dp-size": 4}, draft),
            ({**args, "speculative-dspark-block-size": 6}, draft),
            (args, {**fused, "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS": "0"}),
            ({**args, "disaggregation-mode": "decode"}, fused),
            (args, split),
            (wide, {**split, "SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS": "0"}),
            (args, {"SGLANG_OPT_ERGO_SPARSE_W2_REPLACE": "all"}),
            (wide, {**split, "SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS": "256"}),
            (
                {**wide, "speculative-dspark-block-size": 8},
                {"SGLANG_OPT_ERGO_WIDE_TP_EXPERTS": "1"},
            ),
            (
                {**args, "enable-unified-cache-external-linker": True},
                {"SGLANG_OPT_KV_RETAIN_KEEP_BACK": "4096"},
            ),
            (args, {"SGLANG_OPT_ERGO_DECODE_PAUSE": "dual"}),
            (args, {"SGLANG_OPT_TAIL_BUDGET_GATE": "k=6"}),
        ):
            with self.subTest(env=env), self.assertRaises(ValueError):
                render.check_combinations({"args": a, "env": env})

    def test_committed_table(self) -> None:
        render.reviewed()


def log(seconds: float = 3600, cancelled: int = 3, sent: int = 4803, grace: bool = True) -> str:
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
    def test_decode_retraction(self) -> None:
        log = self.dir / "server.log"
        role = {"args": {"tensor-parallel-size": 16, "attn-dp-size": 2}, "env": {}}
        lines = [
            f"[DP1 TP{i} EP{i} PID123] Allocating {pool} hierarchical KV host pool: {n} tokens\n"
            for i in range(8, 12)
            for pool, n in (("full", 1161856), ("swa", 2240), ("draft", 1161856))
        ]
        log.write_text("".join(lines))
        size, local, balance = offload.host_pools(log, 2, role, 7788363776)
        self.assertEqual((size, local, balance), (31153455104, 31.153455104, 0.0))
        with self.assertRaisesRegex(ValueError, "retraction"):
            offload.host_pools(log, 2, role, 7788363775)
        log.write_text("".join(lines[:-1]))
        with self.assertRaisesRegex(ValueError, "KV pools"):
            offload.host_pools(log, 2, role, 7788363776)

    def test_drain_accounting(self) -> None:
        stop = 10**18 + 177
        stats = dict(
            send_ns=[stop - 3600 * 10**9, stop],
            end_ns=stop + 50 * 10**9,
            timer_drift_ns=0,
            grace_period_timeout=False,
            sent=1,
            completed=1,
            cancelled=0,
            errors=0,
        )
        record = dict(
            request_start_ns=stop - 10**9, request_end_ns=stop + 45 * 10**9, was_cancelled=False
        )
        phase = dict(
            kind="profiling",
            duration=3600,
            grace_period=480.0,
            warmup_requests_per_lane=10,
            agentic_warmup_grace_period=3600,
        )
        export = dict(
            aiperf_version="1.0.15",
            input_config=dict(scenario="agentx", phases=[phase]),
            metadata=dict(submission_valid=True),
            run_info=dict(random_seed=42),
            request_count=dict(avg=1),
            was_cancelled=False,
            error_summary=[],
        )

        def check() -> None:
            qualify.check_fleet_replay(
                "Phase warmup (warmup) complete | completed=10, cancelled=0, errors=0",
                stats,
                [{"metadata": record}],
                dict(records_warmup_dropped=10, records_error_dropped=0),
                export,
            )

        check()
        with (
            mock.patch.dict(export, aiperf_version="1.0.14"),
            self.assertRaisesRegex(ValueError, "AgentX profile"),
        ):
            check()
        with mock.patch.dict(stats, grace_period_timeout=True, end_ns=stop + 481 * 10**9):
            with mock.patch.dict(record, request_end_ns=stop + 480 * 10**9):
                check()
            with (
                mock.patch.dict(record, request_end_ns=stop + 480 * 10**9 + 1),
                self.assertRaisesRegex(ValueError, "out-of-window"),
            ):
                check()
        with (
            mock.patch.dict(record, was_failed=True),
            self.assertRaisesRegex(ValueError, "cancelled, skipped"),
        ):
            check()
        with (
            mock.patch.dict(stats, sent=2, cancelled=1),
            self.assertRaisesRegex(ValueError, "cancelled requests"),
        ):
            check()
        with mock.patch.dict(phase, grace_period=30), self.assertRaisesRegex(ValueError, "grace"):
            check()
        with (
            mock.patch.dict(stats, end_ns=stop + 40 * 10**9),
            self.assertRaisesRegex(ValueError, "out-of-window"),
        ):
            check()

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
        stuck = (
            "Phase profiling timed out, cancelling all credits. Stats: "
            "sent=4803, completed=4799, cancelled=0, in_flight=4\n"
            "Timeout waiting 10.0s for cancelled credits to return. Forcing phase completion.\n"
        )
        stats = qualify.phase(stuck + log(cancelled=1))
        self.assertEqual((stats["cancelled"], stats["unreturned_cancellations"]), (3, 2))
        for bad in (
            stuck + log(cancelled=1, grace=False),
            stuck + log(cancelled=1, sent=4804),
            stuck.replace("in_flight=4", "in_flight=3") + log(cancelled=1),
            stuck.splitlines(True)[0] + log(cancelled=1),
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

    def test_standard_verifier_and_reference_only_curve(self) -> None:
        cfg = render.resolve(IX, "tp8c9x", {"template": "tp8c14"}, REV)
        cfg["official"]["ergo_fleet"] = {"workers": {"agg": 1}}
        reference = self.dir / "reference.json"
        reference.write_text(json.dumps(cfg))
        self.assertEqual(qualify.golden(cfg, 7), 4.03)
        self.assertEqual(score_release.golden(self.dir, 7), 4.03)
        with self.assertRaisesRegex(ValueError, "AgentX version"):
            score_release.timed_curve("1.0.14", reference=False)

        cfg["golden_acceptance_length"] = "4.07"
        reference.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "golden mismatch"):
            score_release.golden(self.dir, 7)
        prior = score_release.timed_curve("1.0.14", reference=True)
        self.assertEqual(score_release.golden(self.dir, 7, prior), 4.07)

        cfg["official"]["roles"]["agg"]["args"]["speculative-use-block-verification"] = True
        with self.assertRaisesRegex(ValueError, "standard DSpark"):
            qualify.golden(cfg, 7)

    def test_acceptance(self) -> None:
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
            (self.dir / "reviewed.yaml").write_text(
                "expect_every_rank: {SGLANG_X: 'on .*mode=1'}\n"
            )
            cfg = {"official": {"roles": {"agg": {"env": {"SGLANG_X": "1"}}}}}
            layout = {"servers": ["a", "b"]}
            lines = [f"[t TP{r} EP{r}] on x mode=1\n" for r in range(8)]
            (self.dir / "server.log").write_text("".join(lines[:4]))
            (self.dir / "server-rank1.log").write_text("".join(lines[4:7] * 2))
            self.assertEqual(
                qualify.missing_markers(self.dir, cfg, layout),
                ["agg host 1: on .*mode=1 on 3 of 4 ranks"],
            )
            (self.dir / "server-rank1.log").write_text("".join(lines[4:]))
            self.assertEqual(qualify.missing_markers(self.dir, cfg, layout), [])
            self.assertEqual(qualify.fallbacks(self.dir), [])
            (self.dir / "reviewed.yaml").write_text("fallbacks: ['-> serial', 'off$']\n")
            (self.dir / "server-rank1.log").write_text("[t TP4] 64 rows -> serial\n")
            self.assertEqual(qualify.fallbacks(self.dir), ["server-rank1.log: 64 rows -> serial"])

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
