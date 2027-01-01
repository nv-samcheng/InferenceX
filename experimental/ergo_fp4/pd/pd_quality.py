from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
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
    pooled = roles == {"agg"}
    require(pooled or roles == {"prefill", "decode"}, "prefill and decode workers, or a pool")
    gates = {json.dumps({k: t[k] for k in SHARED}, sort_keys=True) for t in workers.values()}
    require(len(gates) == 1, "roles disagree on the acceptance gate or eval settings")
    gate = json.loads(gates.pop())
    require(gate["concurrency"] == int(env["CONC"]), "role and point concurrency differ")
    prefill = [w for w in layout["workers"] if w["role"] == "prefill"]
    # Pool workers generate and verify drafts like decode workers.
    decode = [w for w in layout["workers"] if w["role"] in ("decode", "agg")]
    tp = layout["workers"][0]["tp"]
    # infx/bench/eval/meta.py records a multi-host eval's tp/ep from PREFILL_TP/PREFILL_EP.
    require(
        env["DISAGG"] == ("false" if pooled else "true")
        and int(env["PREFILL_TP"]) == int(env["PREFILL_EP"]) == tp,
        "multi-host eval topology",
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
    for phase in ("stage", "run"):
        try:
            quality.check_placement(run, phase, prepared["job_id"])
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"placement-{phase}: {exc}")
    verdict["placement"] = {name: read(out / name) for name in PLACEMENTS if (out / name).is_file()}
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
    if args.action == "stage":
        quality.record_placement(run, "stage")
        prepared = preflight(run, target)
        subprocess.run(
            [str(Path(sys.executable).with_name("aiperf")), "profile", "--help"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        save(out / "prepared.json", prepared)
        return 0
    if args.action == "run":
        require(
            not any(
                (out / key).exists()
                for key in ("speed", "eval", "stages.json", "quality.json", PLACEMENTS[1])
            ),
            "refusing to reuse a quality result directory",
        )
        quality.record_placement(run, "run")
        quality.check_placement(run, "stage", os.environ["SLURM_JOB_ID"])
        require(preflight(run, target) == read(out / "prepared.json"), "preflight inputs changed")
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
