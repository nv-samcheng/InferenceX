"""Checks for fleet recipes, launch evidence and native validation."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import client
import fleet_render
import fleet_server
import qualify
import render
import server
import yaml

from infx.bench import speedbench
from infx.bench.agentic.venv import Runtime
from infx.bench.eval import meta
from infx.golden_al_distribution import load_curve
from quality import compare_runs, quality, validate_speed

HERE = Path(__file__).resolve().parent
IX = HERE.parents[1] / "inferencex-e2e"
REV = "0" * 40
DEPTH = {"speculative-dspark-block-size": 7}
STANDARD = load_curve("ergo-mxfp8__dspark__ergo-dspark__probabilistic-default")
PD = {
    "roles": {
        "prefill": {
            "base": "tp8c32peerspg",
            "workers": 1,
            "args": {**DEPTH, "disable-decode-cuda-graph": True},
        },
        "decode": {
            "base": "tp8c8pepre",
            "workers": 2,
            "args": {
                **DEPTH,
                "max-running-requests": 12,
                "cuda-graph-max-bs-decode": 12,
                "disable-prefill-cuda-graph": True,
                "disaggregation-decode-extra-slots": 8,
            },
        },
    },
    "router": {"kind": "sgl-router"},
}
AGG = {
    "roles": {
        "agg": {
            "base": "tp8c4pehostpre",
            "workers": 3,
            "args": {**DEPTH, "hicache-size": 40},
            "env": {"MOONCAKE_MASTER": "{KV_MASTER}"},
        }
    },
    "router": {"kind": "sgl-router"},
    "kvstore": {"gib_per_rank": 60},
}
MIXED = copy.deepcopy(AGG)
MIXED["roles"]["agg"]["args"]["max-running-requests"] = 1
MIXED["roles"]["agg"]["variant"] = {
    "workers": 1,
    "args": {"max-running-requests": 4},
    "env": {"SGLANG_HICACHE_SWA_HOST_RATIO": "0.2"},
}


def resolve(patch, point="fleetc20test"):
    with mock.patch.object(fleet_render, "CATALOG", "test_fixtures.yaml"):
        return fleet_render.resolve(IX, point, copy.deepcopy(patch), REV)


def counters(role, requests, tokens=0, steps=0):
    kind = "unified" if role == "agg" else role
    return "".join(
        f'sglang:{name}_total{{engine_type="{kind}"}} {value}\n'
        for name, value in (
            ("num_requests", requests),
            ("generation_tokens", tokens),
            ("spec_verify_calls", steps),
        )
    )


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


class Scratch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class RenderTest(unittest.TestCase):
    def test_stock_router_only(self):
        for patch in (PD, AGG, MIXED):
            cfg = resolve(patch)
            for router in (
                {"kind": "pool"},
                {"kind": "sgl-router", "params": {"cap": 1}},
                {"kind": "sgl-router", "buckets": {}},
                {"kind": "sgl-router", "args": ["--worker-urls=http://example.org"]},
                {"kind": "sgl-router", "args": ["--port", "1234"]},
                {"kind": "sgl-router", "args": ["--policy", "custom"]},
            ):
                with self.subTest(router=router):
                    with self.assertRaises(ValueError):
                        resolve({**patch, "router": router})
                    cfg["official"]["ergo_fleet"]["router"] = router
                    with self.assertRaises(ValueError):
                        fleet_server.router_argv(cfg, {})

    def test_committed(self):
        for point, patch in (yaml.safe_load((HERE / "fleet.yaml").read_text()) or {}).items():
            with self.subTest(point=point):
                cfg = fleet_render.resolve(IX, point, patch, REV)
                server.check_fingerprint(cfg)
                hosts = [f"h{i}" for i in range(cfg["nodes"])]
                ips = [f"192.0.2.{i+1}" for i in range(len(hosts))]
                layout = fleet_server.place(cfg, hosts, ips)
                argv = fleet_server.router_argv(cfg, layout)
                self.assertEqual(argv[0], fleet_server.SGL_ROUTER)
                endpoints = [f"http://{w['head_ip']}:{w['port']}" for w in layout["workers"]]
                extra = fleet_server.SESSION_ARGS if point == "fleetc380twinwidepdb" else []
                self.assertEqual(argv[argv.index("--worker-urls") + 1:], endpoints + extra)

    def test_disaggregated(self):
        cfg = resolve(PD)
        env = cfg["client_env"]
        self.assertEqual((cfg["physical_gpus"], cfg["nodes"]), (24, 7))
        self.assertEqual(cfg["layout_label"], "1x prefill TP8 EP8 + 2x decode TP8 EP8")
        self.assertEqual(
            (env["DISAGG"], env["DECODE_NUM_WORKERS"], env["CONC"]), ("true", "2", "20")
        )
        self.assertIn("http://WDECODE1:30000/metrics", cfg["example_argv"])
        for name, role in cfg["official"]["roles"].items():
            self.assertEqual(role["args"]["disaggregation-mode"], name)
            self.assertEqual(
                float(role["env"]["SGLANG_SIMULATE_ACC_LEN"]), STANDARD.acceptance("thinking_on", 7)
            )

    def test_aggregate(self):
        cfg = resolve(AGG)
        env = cfg["client_env"]
        self.assertEqual((cfg["physical_gpus"], env["PREFILL_NUM_WORKERS"]), (24, "3"))
        self.assertEqual(env["DECODE_NUM_WORKERS"], "0")
        self.assertEqual(env["KV_OFFLOAD_DRAM_SIZE"], "2506GB")
        other = copy.deepcopy(AGG)
        other["router"]["args"] = fleet_server.SESSION_ARGS
        self.assertNotEqual(
            env["RECIPE_FINGERPRINT"],
            resolve(other)["client_env"]["RECIPE_FINGERPRINT"],
        )

    def test_store_only_units(self):
        pool = copy.deepcopy(AGG)
        pool["roles"]["agg"]["args"].update(
            {"enable-hierarchical-cache": False, "hicache-size": None}
        )
        cfg = resolve(pool)
        self.assertEqual(cfg["client_env"]["KV_OFFLOAD_DRAM_SIZE"], "1440GiB")
        self.assertEqual(cfg["official"]["benchmark"]["env"]["KV_OFFLOAD_DRAM_SIZE"], "1440GiB")

    def test_variant(self):
        cfg = resolve(MIXED)
        self.assertEqual(cfg["physical_gpus"], 24)
        self.assertEqual(cfg["layout_label"], "2x agg TP8 EP8 + 1x agg variant TP8 EP8")
        hosts = [f"h{i}" for i in range(cfg["nodes"])]
        layout = fleet_server.place(cfg, hosts, [f"10.0.0.{i + 1}" for i in range(cfg["nodes"])])
        # Worker-local limits must never become router placement hints.
        self.assertEqual(
            fleet_server.router_argv(cfg, layout),
            fleet_server.router_argv(resolve(AGG), layout),
        )
        specs = [
            fleet_server.launch(cfg, "s", layout, r, "/m", "/d", "agentx") for r in (0, 2, 4, 5)
        ]
        self.assertEqual(
            [fleet_server.flag(s["argv"], "max-running-requests") for s in specs],
            ["1", "1", "4", "4"],
        )
        self.assertEqual(specs[2]["env"]["SGLANG_HICACHE_SWA_HOST_RATIO"], "0.2")
        self.assertEqual(server.simulation(specs[0]["env"]), server.simulation(specs[2]["env"]))
        for change in (
            {"workers": 3},
            {"args": {"speculative-dspark-block-size": 6}},
            {"args": {"kv-cache-dtype": "auto"}},
            {"args": {}, "env": {}},
        ):
            patch = copy.deepcopy(MIXED)
            patch["roles"]["agg"]["variant"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve(patch)

    def test_attention_groups(self):
        patch = copy.deepcopy(PD)
        wide = {"tensor-parallel-size": 16, "expert-parallel-size": 16, "attn-dp-size": 2}
        patch["roles"]["decode"] = {"base": "tp8c64spgrep", "workers": 1, "args": {**DEPTH, **wide}}
        cfg = resolve(patch)
        self.assertEqual(cfg["physical_gpus"], 24)
        self.assertEqual(cfg["client_env"]["DECODE_DP_ATTN"], "true")
        self.assertIn("decode TP16 DP2 EP16", cfg["layout_label"])
        cfg = render.for_mode(cfg, "native")
        with tempfile.TemporaryDirectory() as tmp:
            target = quality.plan(put(Path(tmp) / "r.json", cfg))
        self.assertEqual((target["tp"], target["fleet"]["decode"]["tp"]), (8, 16))
        patch["roles"]["decode"]["args"]["attn-dp-size"] = 1
        with self.assertRaisesRegex(ValueError, "attention tensor"):
            resolve(patch)

    def test_store_per_role(self):
        patch = copy.deepcopy(PD)
        patch["kvstore"] = {"gib_per_rank": {"decode": 100}, "clients": ["prefill"], "segments": 2}
        cfg = resolve(patch)
        hosts = [f"h{i}" for i in range(cfg["nodes"])]
        layout = fleet_server.place(cfg, hosts, [f"10.0.0.{i + 1}" for i in range(cfg["nodes"])])
        self.assertEqual(list(fleet_server.store_argv(cfg, layout, 0)), ["master"])
        self.assertEqual(
            [p[3] for p in fleet_server.store_argv(cfg, layout, 2)["providers"]], ["200.0"] * 2
        )
        env = [
            fleet_server.launch(cfg, "s", layout, r, "/m", "/d", "agentx")["env"] for r in (0, 2)
        ]
        self.assertEqual(["MOONCAKE_LOCAL_HOSTNAME" in e for e in env], [True, False])

    def test_borrowed_memory(self):
        key = "SGLANG_OPT_HICACHE_FABRIC_"
        patch = copy.deepcopy(PD)
        patch["roles"]["prefill"]["workers"] = 2
        patch["roles"]["prefill"]["env"] = {key + "LENDERS": "{DECODE_HOSTS}", key + "GB": "100"}
        patch["roles"]["decode"]["env"] = {key + "LEND_GB": "400"}
        with mock.patch.object(fleet_render, "admit"):
            cfg = resolve(patch)
            hosts = [f"h{i}" for i in range(cfg["nodes"])]
            ips = [f"10.0.0.{i + 1}" for i in range(cfg["nodes"])]
            layout = fleet_server.place(cfg, hosts, ips)
            env = fleet_server.launch(cfg, "s", layout, 2, "/m", "/d", "agentx")["env"]
            self.assertEqual(env[key + "LENDERS"], "10.0.0.7,10.0.0.8")
            role = cfg["official"]["roles"]["prefill"]
            self.assertGreater(fleet_render.host_pool_gb(role), role["args"]["hicache-size"])
            patch["roles"]["decode"]["env"][key + "LEND_GB"] = "300"
            with self.assertRaisesRegex(ValueError, "borrows"):
                resolve(patch)
            patch["roles"]["prefill"]["env"][key + "LENDERS"] = "10.9.9.9"
            with self.assertRaisesRegex(ValueError, "DECODE_HOSTS"):
                resolve(patch)

    def test_reject_custom_router(self):
        patch = copy.deepcopy(PD)
        patch["router"] = {"kind": "custom", "module": "pd_admission"}
        with self.assertRaisesRegex(ValueError, "unknown router"):
            resolve(patch)

    def test_refused(self):
        def change(path, value):
            patch = copy.deepcopy(PD)
            node = patch
            for key in path[:-1]:
                node = node.setdefault(key, {})
            node[path[-1]] = value
            return patch

        decode = ("roles", "decode")
        for patch in (
            change((*decode, "args", "speculative-dspark-block-size"), 6),
            change((*decode, "args", "kv-cache-dtype"), "auto"),
            change((*decode, "args", "disaggregation-mode"), "null"),
            change((*decode, "env", "SGLANG_SIMULATE_ACC_LEN"), "8"),
            change((*decode, "env", "MC_QUANT"), "1"),
            change((*decode, "workers"), 9),
            change((*decode, "base"), "tp8c16pgivshortprexor"),
            change(("router",), {"kind": "pool"}),
            change(("router", "args"), ["--port", "1"]),
            change(("roles", "agg"), AGG["roles"]["agg"]),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve(patch)
        with self.assertRaises(ValueError):
            resolve(PD, "fleetc16baseline")


class DeployTest(Scratch):
    def deploy(self, patch, mode, job, port_base=None):
        cfg = render.for_mode(resolve(patch), mode)
        if port_base is not None:
            cfg["port_base"] = port_base
        cfg["key"] += "final" if mode == "agentx" else "quality"
        run = self.dir / mode
        sha = fleet_server.digest(put(run / "reference.json", cfg))
        hosts = [f"h{job}-{i}" for i in range(cfg["nodes"])]
        ips = [f"10.{job}.0.{i + 1}" for i in range(cfg["nodes"])]
        (run / "nodes.txt").write_text("\n".join(hosts) + "\n")
        layout = {"hosts": hosts, **fleet_server.place(cfg, hosts, ips)}
        put(run / "layout.json", layout)
        venv = "/w/engine/venv"
        site = f"{venv}/lib/python3.12/site-packages"
        build = dict(
            venv=venv,
            runtime_env={"SGLANG_ENABLE_ERGO_STRICT_RUNTIME": "1"},
            draft_options={"fp8_nextn_moe": False, "greedy_draft": False},
            source={
                "baseline": False,
                "InferenceX": REV,
                "sglang": {"commit": "1" * 40},
                "sgl-nvidia-mega": {"commit": "2" * 40},
            },
            imports={
                m: f"{site}/{m.replace('.', '/')}/__init__.py"
                for m in (
                    "sglang",
                    "sgl_nvidia_mega",
                    "deep_gemm",
                    "sglang.srt.models.ergo",
                    "sglang.srt.layers.moe.ergo_mega_moe",
                )
            },
            package_files={
                p: {"files": 1, "sha256": "3" * 64}
                for p in ("sglang", "sgl_nvidia_mega", "deep_gemm")
            },
            **dict.fromkeys(
                (
                    "image_sglang",
                    "python",
                    "wheels",
                    "rust_from_image",
                    "build_script_sha256",
                ),
                "x",
            ),
        )
        for rank in range(cfg["physical_gpus"] // 4):
            put(run / f"build-{rank}.json", build)
            spec = fleet_server.launch(cfg, sha, layout, rank, "/m", "/d", mode)
            self.assertEqual(fleet_server.role_of(run / "reference.json", rank), spec["role"])
            proof = server.build_proof(run, rank, REV)
            store = fleet_server.store_argv(cfg, layout, rank)
            ident = dict(hostname=hosts[rank], slurm_job_id=job, build=proof)
            put(
                run / f"server-rank{rank}.json",
                {
                    **spec,
                    **ident,
                    "script_sha256": "s",
                    "inherited_keys": [],
                    "infrastructure": proof,
                    **({"store": store} if store else {}),
                },
            )
            put(
                run / f"server-rank{rank}.started.json",
                {
                    **ident,
                    "pid": 9,
                    "global_rank": rank,
                    "mode": mode,
                    "argv_verified": True,
                    "config_sha256": sha,
                    "simulation": server.simulation(spec["env"]),
                    "native_limits": server.native_limits(spec["env"]),
                },
            )
            if spec["rank"] == 0:
                fields = dict(
                    served_model_name=server.MODEL,
                    speculative_algorithm="DSPARK",
                    model_path="/m",
                    speculative_draft_model_path="/d",
                    speculative_draft_model_revision=server.DRAFT_REVISION,
                    speculative_dspark_block_size=7,
                    tp_size=8,
                    ep_size=8,
                    dtype="bfloat16",
                    enable_fp32_lm_head=True,
                    kv_cache_dtype="fp8_e4m3",
                    disaggregation_mode=spec["role"],
                )
                put(
                    run / "workers" / spec["worker"] / "server_info.before.json",
                    {"fields": fields},
                )
        argv = fleet_server.router_argv(cfg, layout)
        put(
            run / "router.json",
            dict(
                argv=argv,
                version=fleet_server.SGL_ROUTER_VERSION,
                sha256={"sgl-router": fleet_server.SGL_ROUTER_SHA256},
                resolved_path=fleet_server.SGL_ROUTER,
                process=dict(
                    executable=fleet_server.SGL_ROUTER,
                    argv=argv,
                    proxy_keys=[],
                    sha256=fleet_server.SGL_ROUTER_SHA256,
                ),
                pid=8,
                hostname=hosts[0],
                slurm_job_id=job,
            ),
        )
        put(run / "server-mode.json", fleet_server.verify(run, mode))
        return cfg, run, layout

    def test_router_inventory(self):
        for patch in (PD, AGG, MIXED):
            _, run, layout = self.deploy(patch, "agentx", "1")
            workers = [
                dict(
                    url=f"http://{w['head_ip']}:{w['port']}",
                    mode="plain" if w["role"] == "agg" else w["role"],
                    runtime=dict(registered=True, healthy=True),
                )
                for w in reversed(layout["workers"])
            ]
            raw = json.dumps(workers).encode()
            with mock.patch.object(server, "get", side_effect=[raw, b"metrics"]):
                self.assertTrue(fleet_server.capture_router(run, layout, "before"))
            self.assertEqual((run / "router-workers.before.json").read_bytes(), raw)
            self.assertEqual((run / "router-metrics.before.prom").read_bytes(), b"metrics")
            self.assertFalse(fleet_server.router_inventory(layout, workers[:-1]))
            for change in ({"mode": "unknown"}, {"url": "http://elsewhere"}, {"runtime": None}):
                altered = [*workers[1:], {**workers[0], **change}]
                self.assertFalse(fleet_server.router_inventory(layout, altered))

    def test_router_process(self):
        # A stand-in child exercises procfs without starting a network server.
        child = "import sys; print('ready', flush=True); sys.stdin.read()"
        args = [sys.executable, "-B", "-c", child]
        env = {"HTTPS_PROXY": "hidden", "RUST_LOG": "info"}
        with subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                self.assertEqual(proc.stdout.readline(), b"ready\n")
                receipt = fleet_server.router_process(proc.pid)
                self.assertEqual(receipt["argv"], args)
                self.assertEqual(receipt["sha256"], fleet_server.digest(Path(sys.executable)))
                self.assertEqual(receipt["proxy_keys"], ["https_proxy"])
                self.assertNotIn("hidden", json.dumps(receipt))
            finally:
                proc.stdin.close()

    def test_wrong_router_process(self):
        _, run, _ = self.deploy(MIXED, "native", "2")
        path = run / "router.json"
        good = json.loads(path.read_text())
        for change in (
            {"argv": good["argv"][:-1]},
            {"sha256": "0" * 64},
            {"executable": "/other"},
            {"proxy_keys": ["http_proxy"]},
        ):
            with self.subTest(change=change):
                receipt = copy.deepcopy(good)
                receipt["process"].update(change)
                put(path, receipt)
                with self.assertRaisesRegex(ValueError, "wrong sgl-router"):
                    fleet_server.verify(run, "native")

    def test_private_endpoints(self):
        for patch in (PD, AGG, MIXED):
            cfg, timed, a = self.deploy(patch, "agentx", "1", 20100)
            _, native, b = self.deploy(patch, "native", "2", 20100)
            self.assertEqual(a["router_port"], 20100)
            self.assertTrue(set(a["ports"].values()).isdisjoint(b["ports"].values()))
            self.assertEqual(
                compare_runs.fleet_identity(timed, cfg, "1"),
                compare_runs.fleet_identity(native, cfg, "2"),
            )
            path = native / "server-rank0.json"
            rank = json.loads(path.read_text())
            rank["argv"][rank["argv"].index("--port") + 1] = str(a["ports"]["worker"])
            put(path, rank)
            with self.assertRaisesRegex(ValueError, "mismatch in argv"):
                fleet_server.verify(native, "native")
            with self.assertRaisesRegex(ValueError, "wrong --port"):
                compare_runs.fleet_identity(native, cfg, "2")
            with self.assertRaisesRegex(ValueError, "port range"):
                fleet_server.service_ports({**cfg, "port_base": 65530})

    def test_pairing(self):
        for patch in (PD, AGG, MIXED):
            cfg, timed, _ = self.deploy(patch, "agentx", "1")
            _, native, _ = self.deploy(patch, "native", "2")
            a = compare_runs.fleet_identity(timed, cfg, "1")
            self.assertEqual(a, compare_runs.fleet_identity(native, cfg, "2"))
            with self.assertRaises(ValueError):
                fleet_server.verify(timed, "native")
            path = native / "server-rank3.json"
            spec = json.loads(path.read_text())
            spec["env"]["MC_TCP_BIND_ADDRESS"] = "10.9.9.9"
            put(path, spec)
            self.assertNotEqual(a, compare_runs.fleet_identity(native, cfg, "2"))
            with self.assertRaisesRegex(ValueError, "env"):
                fleet_server.verify(native, "native")

    def test_client(self):
        for patch in (PD, AGG, MIXED):
            cfg, run, layout = self.deploy(patch, "agentx", "1")
            _, env, argv = client.plan_for(
                cfg["key"],
                cfg,
                {"ENABLE_AGENTX_POWER": "1", "MODEL_DIR": "/m"},
                run / "client",
                "h1-0",
                "8000",
                Runtime(self.dir / "ax"),
                layout,
            )
            self.assertIn("http://h1-0:8000", " ".join(argv))
            with self.assertRaisesRegex(RuntimeError, "fleet layout"):
                client.plan_for(
                    cfg["key"], cfg, {}, run / "client", "h1-1", "8000",
                    Runtime(self.dir / "ax"), layout,
                )
            self.assertEqual(qualify.option(argv, "--benchmark-duration"), "3600")
            self.assertEqual(qualify.option(argv, "--benchmark-grace-period"), "480")
            for w in layout["workers"]:
                self.assertIn(f"http://{w['head_ip']}:30000/metrics", argv)
            self.assertEqual(env["INFERENCEX_WORKER_MEMORY_MIB"], str(6 * 920000))

    def snapshots(self, layout, total):
        urls = {f"http://{w['head_ip']}:30000/metrics": w["role"] for w in layout["workers"]}
        gen = [u for u, r in urls.items() if r != "prefill"]
        before = {u: counters(r, 0) for u, r in urls.items()}
        after = {}
        for u, r in urls.items():
            if r == "prefill":
                after[u] = counters(r, total, total)
            else:
                n = total // len(gen) + (gen.index(u) < total % len(gen))
                after[u] = counters(r, n, n + 4000, 1000)
        return urls, before, after

    def test_traffic(self):
        _, run, layout = self.deploy(PD, "agentx", "1")
        _, before, after = self.snapshots(layout, 80)
        put(run / "metrics.before.json", before)
        put(run / "metrics.after.json", after)
        self.assertEqual(
            qualify.fleet_traffic(run, layout),
            {"prefill0": 80, "decode0": 40, "decode1": 40},
        )
        self.assertAlmostEqual(qualify.realized_acceptance(run), 4.0)

    def test_failed_gate_stops_before_eval(self):
        _, run, _ = self.deploy(PD, "native", "2")
        target = quality.plan(run / "reference.json")
        out = run / "quality"
        out.mkdir()
        manifest = out / "QA_SHA256SUMS"
        manifest.write_text("input\n")
        prepared = dict(
            target,
            job_id="2",
            agentx_version=quality.AGENTX_VERSION,
            input_sha256={"qa_manifest": quality.sha(manifest)},
        )
        put(out / "prepared.json", prepared)
        env = {
            "SLURM_JOB_ID": "2",
            "MAIN": "/m",
            "BASE_URL": quality.fleet_router(run),
            "SPEED_DATASET": "/d",
        }
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                quality.subprocess, "run", side_effect=[None, mock.Mock(returncode=124)]
            ),
        ):
            quality.launch(run, target)
        stages = quality.read(out / "stages.json")
        self.assertEqual(list(stages), ["speed"])
        self.assertEqual(stages["speed"]["argv"][-1], STANDARD.name)
        verdict = quality.audit(run)
        self.assertEqual(verdict["status"], "fail")
        self.assertEqual(verdict["errors"], ["speed exit 124", "eval not started"])

    def test_native(self):
        for patch in (PD, AGG, MIXED):
            cfg, run, layout = self.deploy(patch, "native", "2")
            target = quality.plan(run / "reference.json")
            self.assertEqual(
                (target["tp"], target["physical_gpus"], target["gpqa_required"]),
                (8, 24, True),
            )
            out = run / "quality"
            put(
                out / "prepared.json",
                dict(target, job_id="2", agentx_version=quality.AGENTX_VERSION),
            )
            urls, before, after = self.snapshots(layout, 80)
            speed, ev = out / "speed", out / "eval"
            put(speed / "al_gate/metrics_before.json", before)
            put(speed / "al_gate/metrics_after.json", after)
            put(
                speed / "al_gate/aiperf_artifacts/profile_export_aiperf.json",
                {"request_count": {"avg": 80}},
            )
            n = sum(r != "prefill" for r in urls.values())
            put(
                speed / "al_gate_speed.json",
                dict(
                    framework="sglang",
                    curve=target["curve"],
                    thinking_mode="thinking_on",
                    draft_tokens=7,
                    golden_acceptance_length=STANDARD.acceptance("thinking_on", 7),
                    accepted_tokens=3000 * n,
                    verifications=1000 * n,
                    acceptance_length=4.0,
                    ratio=0.9926,
                    status="pass",
                    error=None,
                ),
            )
            checked = validate_speed.check_result(speed, target["curve"], 7, ",".join(urls), 80)
            put(
                speed / "validation.json",
                {
                    **checked,
                    "status": "pass",
                    "agentx_version": quality.AGENTX_VERSION,
                    "curve_sha256": quality.sha(quality.GOLDEN_DIR / f"{STANDARD.name}.yaml"),
                    "concurrency": speedbench.REPLAY_CONCURRENCY,
                    "prompts_sha256": speedbench.PROMPTS_SHA256,
                },
            )
            put(
                ev / "meta_env.json",
                meta.build(
                    {**cfg["client_env"], "IS_MULTINODE": "true"},
                    conc=20,
                    suite="gsm8k",
                ),
            )
            put(
                ev / "eval_summary.json",
                dict(
                    concurrency=20,
                    lm_eval_ref=quality.REF,
                    passed=True,
                    validation_rc=0,
                ),
            )
            put(ev / "gpqa_report.json", dict(status="ok", score=0.99))
            put(
                ev / "results_x.json",
                {
                    "results": {
                        "gsm8k": {
                            "exact_match,strict-match": 0.99,
                            "exact_match,flexible-extract": 0.99,
                        },
                        "gpqa_diamond": {"exact_match,strict-match": 0.99},
                    },
                    "n-samples": {
                        "gsm8k": {"effective": 1319},
                        "gpqa_diamond": {"effective": 396},
                    },
                },
            )
            for f, k in (
                ("hf_home.tar.sha256", "data_manifest"),
                ("runtime.tar.sha256", "eval_manifest"),
            ):
                (ev / f).write_text(k)
            prepared = json.loads((out / "prepared.json").read_text())
            inputs = out / "QA_SHA256SUMS"
            inputs.write_text(
                f"{quality.sha(ev / 'runtime.tar.sha256')}  ./eval-r1/runtime.tar.sha256\n"
            )
            prepared["input_sha256"] = {
                "data_manifest": quality.sha(ev / "hf_home.tar.sha256"),
                "eval_manifest": quality.sha(ev / "runtime.tar.sha256"),
                "qa_manifest": quality.sha(inputs),
            }
            put(out / "prepared.json", prepared)
            router = "http://h2-0:8000"
            put(
                out / "stages.json",
                {
                    "speed": dict(
                        start_ns=1,
                        end_ns=2,
                        returncode=0,
                        argv=["", "", "", "", router, "", "", "7", ",".join(urls), STANDARD.name],
                    ),
                    "eval": dict(start_ns=3, end_ns=4, returncode=0, argv=["", "", router]),
                },
            )
            put(out / "eval_before.json", before)
            put(out / "eval_after.json", after)
            verdict = quality.audit(run)
            self.assertEqual((verdict["status"], verdict["errors"]), ("pass", []))
            self.assertEqual(sum(verdict["eval_requests_per_worker"]), 80)
            validated = quality.read(speed / "validation.json")
            put(speed / "validation.json", {**validated, "curve_sha256": "0" * 64})
            self.assertIn(
                "wrong SPEED-Bench client or acceptance curve", quality.audit(run)["errors"][0]
            )
            put(speed / "validation.json", validated)
            last = list(urls)[-1]
            put(out / "eval_after.json", {**after, last: before[last]})
            self.assertIn("missed a worker", quality.audit(run)["errors"][0])
            inputs.write_text("different inputs\n")
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                quality.audit(run)
            with self.assertRaisesRegex(ValueError, "reset"):
                quality.served(after, before, urls)
            with self.assertRaisesRegex(ValueError, "scrape"):
                quality.served(before, {last: after[last]}, urls)


if __name__ == "__main__":
    unittest.main()
