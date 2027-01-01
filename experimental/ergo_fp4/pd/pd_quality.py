from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
# A release copies the recipe's quality/ next to this file; the source tree keeps it one level up.
QUALITY = HERE / "quality" if (HERE / "quality").is_dir() else HERE.parent / "quality"
sys.path[:0] = [str(HERE), str(QUALITY)]

import pd_speed  # noqa: E402
import quality  # noqa: E402
from infx.bench import speedbench  # noqa: E402
from quality import read, require, save, sha  # noqa: E402

Json = dict[str, Any]
SHARED = (
    "curve",
    "draft_tokens",
    "golden_acceptance_length",
    "thinking_mode",
    "concurrency",
    "gpqa_required",
    "infx_revision",
    "lm_eval_revision",
)
EVAL_KEYS = {
    "DISAGG",
    "FRAMEWORK",
    "IS_AGENTIC",
    "PRECISION",
    "SPEC_DECODING",
    "MODEL_PREFIX",
    "RUNNER_TYPE",
    "RECIPE_FINGERPRINT",
    "THINKING_MODE",
}
GPU_PACKAGE = re.compile(r"^(torch|nvidia|cuda|cupy|jax|tensorflow|triton|pynvml)", re.IGNORECASE)
PLACEMENTS = ("placement-stage.json", "placement-run.json")


def plan(run: Path) -> Json:
    cfg = read(run / "reference.json")
    layout = read(run / "layout.json")
    env = cfg["client_env"]
    require(cfg["ergo_mode"] == "native", "quality requires a native release")
    workers: dict[str, Json] = {}
    for worker in layout["workers"]:
        target = quality.plan(run / worker["name"] / "reference.json")
        require(
            target["point"] == f"{cfg['key']}-{worker['role']}" and target["tp"] == worker["tp"],
            f"{worker['name']} reference does not match the layout",
        )
        workers[worker["name"]] = {"role": worker["role"], **target}
    roles = {worker["role"] for worker in layout["workers"]}
    require(roles == {"prefill", "decode"}, "prefill and decode workers required")
    gates = {json.dumps({k: t[k] for k in SHARED}, sort_keys=True) for t in workers.values()}
    require(len(gates) == 1, "roles disagree on the acceptance gate or eval settings")
    gate = json.loads(gates.pop())
    require(gate["concurrency"] == int(env["CONC"]), "role and point concurrency differ")
    prefill = [w for w in layout["workers"] if w["role"] == "prefill"]
    decode = [w for w in layout["workers"] if w["role"] == "decode"]
    tp = prefill[0]["tp"]
    # infx/bench/eval/meta.py records a disaggregated eval's tp/ep from PREFILL_TP/PREFILL_EP.
    require(
        env["DISAGG"] == "true" and int(env["PREFILL_TP"]) == int(env["PREFILL_EP"]) == tp,
        "disaggregated eval topology",
    )

    def metrics(worker: Json) -> str:
        return f"http://{worker['ips'][0]}:{worker['port']}/metrics"

    return dict(
        **gate,
        point=cfg["key"],
        tp=tp,
        recipe_fingerprint=env["RECIPE_FINGERPRINT"],
        config_sha256=sha(run / "reference.json"),
        workers={
            name: {k: t[k] for k in ("role", "point", "config_sha256", "tp")}
            for name, t in workers.items()
        },
        router=f"http://{layout['router']['ip']}:{layout['router']['port']}",
        prefill_metrics=[metrics(w) for w in prefill],
        decode_metrics=[metrics(w) for w in decode],
        serving_gpus=layout["physical_gpus"],
        client_host=layout["client"],
    )


def native(run: Path, target: Json) -> dict[str, Json]:
    infos = {
        name: quality.native(run / name, {**worker, "draft_tokens": target["draft_tokens"]})
        for name, worker in target["workers"].items()
    }
    require(
        len({str(info["slurm_job_id"]) for info in infos.values()}) == 1,
        "workers ran in different jobs",
    )
    return infos


def speed_env(target: Json, out: Path) -> dict[str, str]:
    runtime = Path(os.environ["VIRTUAL_ENV"]).parent
    return {
        "PATH": f"{runtime}/venv/bin:/usr/bin:/bin",
        "HOME": str(out),
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "PYTHONPATH": str(quality.IX),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HOME": str(out / "hf"),
        "AIPERF_RUNTIME_DIR": str(runtime),
        "AIPERF_DATASET_MMAP_CACHE_DIR": str(out / "mmap"),
        "AIPERF_SERVER_URL": target["router"],
        "AIPERF_SERVER_METRICS_URLS": ",".join(
            target["prefill_metrics"] + target["decode_metrics"]
        ),
        "AL_GATE": "true",
        "AL_GATE_TIMEOUT_S": "1800",
        "AL_GATE_DRAFT_TOKENS": str(target["draft_tokens"]),
        "AL_GATE_DATASET": os.environ["SPEED_DATASET"],
        "AL_GATE_OUTPUT_DIR": str(out),
        "RESULT_FILENAME": "speed",
        "THINKING_MODE": target["thinking_mode"],
        "MODEL": os.environ["MAIN"],
        "SERVED_MODEL_NAME": quality.MODEL,
        "FRAMEWORK": "sglang",
        "CUDA_VISIBLE_DEVICES": "",
    }


def eval_env(run: Path, target: Json) -> dict[str, str]:
    child = os.environ.copy()
    for key, value in read(run / "reference.json")["client_env"].items():
        if key.startswith(("PREFILL_", "DECODE_")) or key in EVAL_KEYS:
            child[key] = value
    child.update(TP=str(target["tp"]), IS_MULTINODE="true", CUDA_VISIBLE_DEVICES="")
    return child


def cuda_mask(env: Mapping[str, str]) -> str:
    value = env.get("CUDA_VISIBLE_DEVICES")
    return "<unset>" if value is None else value


def placement(action: str, run: Path, target: Json) -> Json:
    status = Path("/proc/self/status").read_text().splitlines()
    [cpus] = [
        line.split(":", 1)[1].strip() for line in status if line.startswith("Cpus_allowed_list:")
    ]
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = Path(sys.prefix) / "lib" / version / "site-packages"
    return dict(
        action=action,
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        job_id=os.environ["SLURM_JOB_ID"],
        host=socket.gethostname().split(".")[0],
        planned_host=target["client_host"],
        pid=os.getpid(),
        cgroup=Path("/proc/self/cgroup").read_text().strip(),
        cuda_visible_devices=cuda_mask(os.environ),
        child_cuda_visible_devices={
            "speed": cuda_mask(speed_env(target, run / "quality" / "speed")),
            "eval": cuda_mask(eval_env(run, target)),
        },
        cpus_allowed=cpus,
        client_gpu_packages=sorted(p.name for p in site.iterdir() if GPU_PACKAGE.match(p.name)),
    )


def placement_errors(receipts: Mapping[str, Json], job: str) -> list[str]:
    errors = [f"missing {name}" for name in PLACEMENTS if name not in receipts]
    for name, receipt in sorted(receipts.items()):
        masks = {"self": receipt["cuda_visible_devices"], **receipt["child_cuda_visible_devices"]}
        if any(mask != "" for mask in masks.values()):
            errors.append(f"{name}: client CUDA_VISIBLE_DEVICES not empty {masks}")
        if receipt["host"] != receipt["planned_host"]:
            errors.append(f"{name}: client ran on {receipt['host']}, not {receipt['planned_host']}")
        if receipt["job_id"] != job:
            errors.append(f"{name}: client job {receipt['job_id']} differs from {job}")
    return errors


def preflight(run: Path, target: Json) -> Json:
    prepared = quality.preflight(run, target)
    prepared["input_sha256"].update(
        pd_quality=sha(Path(__file__).resolve()), pd_speed=sha(HERE / "pd_speed.py")
    )
    return prepared


def launch(run: Path, target: Json) -> None:
    out = run / "quality"
    infos = native(run, target)
    require(
        all(str(info["slurm_job_id"]) == os.environ["SLURM_JOB_ID"] for info in infos.values()),
        "wrong server job",
    )
    for name in target["workers"]:
        subprocess.run(
            [
                sys.executable,
                str(QUALITY.parent / "server.py"),
                "verify",
                "--run-dir",
                str(run / name),
                "--mode",
                "native",
            ],
            check=True,
        )
    speed = out / "speed"
    speed.mkdir()
    save(speed / "target.json", target)
    jobs = {
        "speed": (
            [sys.executable, str(HERE / "pd_speed.py"), str(speed / "target.json")],
            speed_env(target, speed),
            speed,
        ),
        "eval": (
            [
                "bash",
                str(QUALITY / "run_eval.sh"),
                target["router"],
                str(target["concurrency"]),
                str(quality.IX),
                str(out / "eval"),
                os.environ["MAIN"],
            ],
            eval_env(run, target),
            None,
        ),
    }
    stages: Json = {}
    for key, (argv, env, cwd) in jobs.items():
        print(f"{key} started", flush=True)
        start = time.time_ns()
        rc = subprocess.run(argv, env=env, cwd=cwd, check=False).returncode
        stages[key] = dict(start_ns=start, end_ns=time.time_ns(), returncode=rc, argv=argv)
        save(out / "stages.json", stages)
        print(f"{key} returned {rc}", flush=True)


def speed_check(out: Path, target: Json) -> Json:
    result = pd_speed.check_result(out, target, 80)
    validation = read(out / "validation.json")
    require(
        validation["status"] == "pass"
        and validation["concurrency"] == speedbench.REPLAY_CONCURRENCY
        and validation["prompts_sha256"] == speedbench.PROMPTS_SHA256
        and all(validation[k] == v for k, v in result.items()),
        "failed SPEED-Bench validation",
    )
    return result


def audit(run: Path) -> Json:
    out = run / "quality"
    target = plan(run)
    infos = native(run, target)
    prepared = read(out / "prepared.json")
    require(all(prepared[k] == v for k, v in target.items()), "preflight parameters differ")
    errors = []
    for output_file, key in (
        ("hf_home.tar.sha256", "data_manifest"),
        ("runtime.tar.sha256", "eval_manifest"),
    ):
        manifest = out / "eval" / output_file
        if not manifest.is_file() or sha(manifest) != prepared["input_sha256"][key]:
            errors.append("missing or different " + key)
    require(
        all(str(info["slurm_job_id"]) == prepared["job_id"] for info in infos.values()),
        "wrong preflight job",
    )
    stages = read(out / "stages.json")
    require(stages["speed"]["end_ns"] <= stages["eval"]["start_ns"], "overlapping gates")
    verdict = dict(**prepared, status="fail", mode="native")
    for key in ("speed", "eval"):
        if stages[key]["returncode"] != 0:
            errors.append(f"{key} exit {stages[key]['returncode']}")
        try:
            if key == "speed":
                verdict["speed"] = speed_check(out / "speed", target)
            else:
                verdict.update(quality.eval_check(out / "eval", target))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(f"{key}: {exc}")
    placements = {name: read(out / name) for name in PLACEMENTS if (out / name).is_file()}
    errors += placement_errors(placements, prepared["job_id"])
    verdict["placement"] = placements
    verdict["errors"] = errors
    if not errors:
        verdict["status"] = "pass"
    evidence = [run / "reference.json", run / "layout.json"]
    for name in target["workers"]:
        evidence += [run / name / "reference.json", run / name / "server-mode.json"]
    verdict["files_sha256"] = {
        str(p.relative_to(run)): sha(p)
        for p in sorted([*evidence, *out.rglob("*.json"), *out.rglob("*.jsonl")])
        if p != out / "quality.json"
    }
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "run", "audit", "plan"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    out = run / "quality"
    target = plan(run)
    if args.action == "plan":
        print(json.dumps(target))
        return 0
    if args.action in ("stage", "run"):
        require(
            socket.gethostname().split(".")[0] == target["client_host"]
            and os.environ["CUDA_VISIBLE_DEVICES"] == "",
            "client placement",
        )
    if args.action == "stage":
        prepared = preflight(run, target)
        subprocess.run(
            [str(Path(sys.executable).with_name("aiperf")), "profile", "--help"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        save(out / "prepared.json", prepared)
        save(out / PLACEMENTS[0], placement("stage", run, target))
        return 0
    if args.action == "run":
        require(preflight(run, target) == read(out / "prepared.json"), "preflight inputs changed")
        require(
            not any(
                (out / key).exists()
                for key in ("speed", "eval", "stages.json", "quality.json", PLACEMENTS[1])
            ),
            "refusing to reuse a quality result directory",
        )
        save(out / PLACEMENTS[1], placement("run", run, target))
        launch(run, target)
    verdict = audit(run)
    if args.action == "run":
        save(out / "quality.json", verdict)
    else:
        require(
            verdict == read(out / "quality.json"), "quality.json differs from recomputed verdict"
        )
    print(json.dumps(verdict, indent=2))
    return int(verdict["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
