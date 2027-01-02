import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fleet_native_limits import audit


def marker(reason: str, tokens: int) -> str:
    return (
        f"ERGO_NATIVE_LIMITS count=1 reason={reason} requested=262144 "
        f"limit=131072 completion_tokens={tokens}\n"
    )


def admissions(requests: range, first: int, dp: str = "") -> str:
    return "".join(
        f"[scheduler{dp} TP{lane} EP{lane} PID10] Capping max_new_tokens of request private-{i} "
        "to SGLANG_MAX_NEW_TOKENS_LIMIT=131072 (requested: 262144).\n"
        for i in requests
        for lane in range(first, first + 4)
    )


class FleetLimits(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        (self.run_dir / "quality/eval").mkdir(parents=True)

    def save(self, name: str, obj: dict) -> str:
        raw = json.dumps(obj).encode()
        (self.run_dir / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def receipts(self, pd: bool, logging: bool = True) -> None:
        fleet = (
            {"prefill": {"workers": 2, "tp": 8}, "decode": {"workers": 1, "tp": 16}}
            if pd
            else {"agg": {"workers": 2, "tp": 8}}
        )
        spec = dict(mode="native", slurm_job_id="101", config_sha256="config")
        config = {"SGLANG_MAX_NEW_TOKENS_LIMIT": "131072"}
        if logging:
            config["SGLANG_LOG_ERGO_NATIVE_LIMITS"] = "1"
        controls = {"SGLANG_LOG_ERGO_NATIVE_LIMITS": None, **config}
        workers, servers = [], []
        for role, shape in fleet.items():
            for idx in range(shape["workers"]):
                name = f"{role}{idx}"
                nodes = [f"{name}-{i}" for i in range(shape["tp"] // 4)]
                workers.append(dict(name=name, idx=idx, role=role, nodes=nodes, first=len(servers)))
                for rank, host in enumerate(nodes):
                    prefix = f"server-rank{len(servers)}"
                    identity = dict(**spec, hostname=host, global_rank=len(servers))
                    servers.append(host)
                    self.save(
                        prefix + ".json",
                        dict(**identity, role=role, worker=name, rank=rank, env=config),
                    )
                    self.save(
                        prefix + ".started.json",
                        dict(**identity, argv_verified=True, simulation={}, native_limits=controls),
                    )
        files = {
            "layout.json": dict(workers=workers, servers=servers),
            "server-mode.json": dict(
                **spec,
                simulation={},
                launch_verified=True,
                servers=len(servers),
                workers=len(workers),
            ),
            "quality/eval/gpqa_report.json": dict(
                status="ok", n_eff=396, gen_kwargs=dict(max_tokens=262144)
            ),
        }
        self.save(
            "quality/quality.json",
            dict(
                mode="native",
                job_id="101",
                config_sha256="config",
                gpqa_required=True,
                fleet=fleet,
                gpqa_diamond=dict(n=396),
                server_max_new_tokens_limit="131072",
                files_sha256={k: self.save(k, v) for k, v in files.items()},
            ),
        )

    def log(self, rank: int | None, text: str) -> None:
        name = "server.log" if rank is None else f"server-rank{rank}.log"
        (self.run_dir / name).write_text(text)

    def test_disaggregated_handoffs_are_not_final_answers(self) -> None:
        self.receipts(pd=True)
        self.log(0, marker("length", 1) * 300)
        self.log(1, "")
        self.log(2, marker("length", 1) * 96)
        self.log(3, "")
        self.log(
            None,
            admissions(range(210), 0, " DP0")
            + marker("stop", 50) * 394
            + marker("stop", 131072)
            + marker("length", 131072),
        )
        self.log(5, admissions(range(210), 4, " DP0"))
        self.log(6, admissions(range(210, 396), 8, " DP1"))
        self.log(7, admissions(range(210, 396), 12, " DP1"))
        result = audit(self.run_dir)
        self.assertTrue(result["diagnostic_consistent"])
        self.assertEqual(result["prefill_markers"]["observed"], 396)
        self.assertEqual(
            result["answer_counts"], dict(stop_below_cap=394, stop_at_cap=1, length_at_cap=1)
        )
        self.assertNotIn("private-", json.dumps(result))
        self.log(2, marker("length", 2) * 96)
        with self.assertRaisesRegex(ValueError, "one-token"):
            audit(self.run_dir)

    def test_worker_mismatch_despite_correct_total(self) -> None:
        self.receipts(pd=False)
        self.log(None, admissions(range(250), 0) + marker("stop", 10) * 249)
        self.log(1, admissions(range(250), 4))
        self.log(2, admissions(range(250, 396), 0) + marker("stop", 20) * 147)
        self.log(3, admissions(range(250, 396), 4))
        result = audit(self.run_dir)
        self.assertFalse(result["diagnostic_consistent"])
        self.assertEqual(result["answer_counts"], {"stop_below_cap": 396})
        self.assertEqual(result["answer_markers"]["agg0"]["expected"], 250)
        self.log(3, admissions(range(251, 396), 4))
        with self.assertRaisesRegex(ValueError, "TP admissions"):
            audit(self.run_dir)

    def test_admission_only_is_not_finish_evidence(self) -> None:
        self.receipts(pd=False, logging=False)
        self.log(None, admissions(range(100), 0))
        self.log(1, admissions(range(100), 4))
        self.log(2, admissions(range(100, 396), 0))
        self.log(3, admissions(range(100, 396), 4))
        result = audit(self.run_dir)
        self.assertFalse(result["logging_enabled"])
        self.assertFalse(result["diagnostic_consistent"])
        self.assertEqual(result["answer_counts"], {})
        self.save("layout.json", {})
        with self.assertRaisesRegex(ValueError, "receipt"):
            audit(self.run_dir)


if __name__ == "__main__":
    unittest.main()
