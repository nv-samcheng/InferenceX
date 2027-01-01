from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from infx.bench import proc, speedbench
from infx.bench.al_gate import MAX_RATIO, MIN_RATIO
from infx.bench.eval.lm_eval import GPQA_MIN_CONC, REF
from infx.evals import validate_scores
from infx.results.agentic import spec_decode
from infx.srt_slurm import al_gate

HERE = Path(__file__).resolve().parent
IX = proc.REPO_ROOT
MODEL = "Amazon-FMR/Ergo"
Json = dict[str, Any]


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def sha(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def save(path: Path, data: Json) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path: Path) -> Json:
    return json.loads(path.read_text())


def plan(reference: Path) -> Json:
    cfg = read(reference)
    env = cfg["client_env"]
    role = cfg["official"]["roles"]["agg"]
    args = role["args"]
    require(cfg["ergo_mode"] == "native", "quality requires a native release")
    require(env["MODEL"] == args["served-model-name"] == MODEL, "wrong served model")
    require(env["FRAMEWORK"] == "sglang" and env["MODEL_PREFIX"] == "ergo", "wrong engine/model")
    require(env["IS_AGENTIC"] == "1" and env["PRECISION"] == "fp4", "wrong benchmark")
    require(env["THINKING_MODE"] == "thinking_on", "wrong thinking mode")
    require(env["SPEC_ALGORITHM"] == "dspark", "wrong draft algorithm")
    gate = al_gate.plan(cfg["official"], env["FRAMEWORK"], env)
    require(gate is not None and "draft_tokens" in gate, "no matching golden DSpark curve")
    require(
        float(cfg["golden_acceptance_length"]) == gate["golden_acceptance_length"],
        "AgentX and native acceptance plans disagree",
    )
    tp = args["tensor-parallel-size"]
    require(
        tp == args["expert-parallel-size"] == cfg["physical_gpus"] == 4 * role["nodes"],
        "inconsistent parallelism",
    )
    conc = int(env["CONC"])
    require(conc > 0 and env["CONC"] == env["CONC_LIST"], "single eval concurrency required")
    return dict(
        **gate,
        point=cfg["key"],
        concurrency=conc,
        tp=tp,
        gpqa_required=conc >= GPQA_MIN_CONC,
        thinking_mode=env["THINKING_MODE"],
        infx_revision=cfg["infx_revision"],
        recipe_fingerprint=env["RECIPE_FINGERPRINT"],
        config_sha256=sha(reference),
        lm_eval_revision=REF,
        server_max_new_tokens_limit=role["env"].get("SGLANG_MAX_NEW_TOKENS_LIMIT"),
    )


def native(run: Path, target: Json) -> Json:
    info = read(run / "server-mode.json")
    require(
        info["mode"] == "native" and info["launch_verified"] is True and info["simulation"] == {},
        "missing native launch proof",
    )
    require(
        info["point"] == target["point"] and info["config_sha256"] == target["config_sha256"],
        "native launch does not match release",
    )
    require(info["block_size"] == target["draft_tokens"], "wrong running draft length")
    return info


def speed_check(out: Path, target: Json) -> Json:
    result = read(out / "al_gate_speed.json")
    for key in ("curve", "draft_tokens", "thinking_mode", "golden_acceptance_length"):
        require(result[key] == target[key], "wrong gate " + key)
    raw = out / "al_gate"
    counters = spec_decode.increase(
        read(raw / "metrics_before.json"), read(raw / "metrics_after.json")
    )
    counts = spec_decode.READERS["sglang"](counters)
    require(counts is not None and counts[1] > 0, "no engine verification counters")
    accepted, verified = counts
    require(
        (result["accepted_tokens"], result["verifications"]) == counts,
        "engine counters disagree with gate",
    )
    length = 1 + accepted / verified
    ratio = round(length / target["golden_acceptance_length"], 4)
    require(
        result["ratio"] == ratio and result["acceptance_length"] == round(length, 4),
        "reported acceptance differs from counters",
    )
    require(
        result["framework"] == "sglang"
        and result["status"] == "pass"
        and MIN_RATIO <= ratio <= MAX_RATIO,
        "SPEED-Bench did not pass",
    )
    validation = read(out / "validation.json")
    require(
        validation["status"] == "pass"
        and validation["request_count"] == 80
        and validation["error_count"] == 0
        and validation["concurrency"] == speedbench.REPLAY_CONCURRENCY
        and validation["prompts_sha256"] == speedbench.PROMPTS_SHA256,
        "failed SPEED-Bench validation",
    )
    return {**result, "unrounded_acceptance_length": length}


def eval_check(out: Path, target: Json) -> Json:
    [file] = out.glob("results*.json")
    raw = read(file)
    summary = read(out / "eval_summary.json")
    meta = read(out / "meta_env.json")
    report = read(out / "gpqa_report.json")
    require(
        meta["conc"] == target["concurrency"] == summary["concurrency"], "wrong eval concurrency"
    )
    require(
        meta["framework"] == "sglang"
        and meta["infmax_model_prefix"] == "ergo"
        and meta["precision"] == "fp4"
        and meta["eval_suite"] == "gsm8k",
        "wrong eval metadata",
    )
    require(meta["tp"] == meta["ep"] == target["tp"], "wrong eval topology")
    require(
        meta["recipe_fingerprint"] == target["recipe_fingerprint"]
        and meta["model"] == MODEL
        and summary["lm_eval_ref"] == REF,
        "wrong eval model, recipe or harness revision",
    )
    require(summary["passed"] is True and summary["validation_rc"] == 0, "official eval failed")
    lengths = {"gsm8k": 1319}
    if target["gpqa_required"]:
        lengths["gpqa_diamond"] = 396
        require(report["status"] == "ok", "applicable GPQA Diamond skipped or failed")
    else:
        require(
            report["status"] == "skipped" and report["reason"] == f"concurrency < {GPQA_MIN_CONC}",
            "unexpected GPQA skip reason",
        )
    require(set(raw["results"]) == set(lengths), "missing or unexpected task")
    floors = validate_scores.load_config(str(IX / "infx/evals/thresholds.yaml"))
    answer: Json = {}
    for name, n in lengths.items():
        require(raw["n-samples"][name]["effective"] == n, f"incomplete {name} sample set")
        floor, _ = validate_scores.resolve_threshold(floors, "ergo", name, 0.85)
        metrics = raw["results"][name]
        for metric in ["strict-match", "flexible-extract"] if name == "gsm8k" else ["strict-match"]:
            score = metrics["exact_match," + metric]
            require(type(score) in (int, float) and floor <= score <= 1, f"{name} {metric} failed")
        answer[name] = dict(
            status="pass", score=metrics["exact_match,strict-match"], n=n, floor=floor
        )
    answer["gsm8k"]["flexible"] = raw["results"]["gsm8k"]["exact_match,flexible-extract"]
    if target["gpqa_required"]:
        require(report["score"] == answer["gpqa_diamond"]["score"], "GPQA report mismatch")
    else:
        answer["gpqa_diamond"] = dict(status="skipped", score=None, reason=report["reason"])
    return answer


def check_placement(run: Path, phase: str, job: str) -> None:
    placement = read(run / "quality" / f"placement-{phase}.json")
    layout = run / "layout.json"
    require(placement["phase"] == phase and placement["job_id"] == job, "wrong client step")
    require(placement["layout_sha256"] == sha(layout), "client layout changed")
    require(
        placement["host"] == placement["client"] == read(layout)["client"],
        "wrong native client host",
    )
    require(placement["cuda_visible_devices"] == "", "native client requires an empty CUDA mask")
    cpus = placement["cpus_allowed"]
    require(
        cpus and all(type(cpu) is int and cpu >= 0 for cpu in cpus) and sorted(set(cpus)) == cpus,
        "invalid native client affinity",
    )


def record_placement(run: Path, phase: str) -> None:
    layout = run / "layout.json"
    job = os.environ["SLURM_JOB_ID"]
    placement = dict(
        phase=phase,
        job_id=job,
        host=socket.gethostname().split(".")[0],
        client=read(layout)["client"],
        layout_sha256=sha(layout),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cpus_allowed=sorted(os.sched_getaffinity(0)),
    )
    save(run / "quality" / f"placement-{phase}.json", placement)
    check_placement(run, phase, job)


def preflight(run: Path, target: Json) -> Json:
    dataset = Path(os.environ["SPEED_DATASET"])
    prompts = speedbench.load(dataset)
    require(
        len(prompts) == 80 and speedbench.digest(prompts) == speedbench.PROMPTS_SHA256,
        "invalid SPEED-Bench dataset",
    )
    require(
        platform.machine() == "aarch64" and sys.version_info[:2] == (3, 11),
        "expected ARM64 CPython 3.11",
    )
    require(
        Path(os.environ["VIRTUAL_ENV"]) / "bin/python" == Path(sys.executable),
        "wrong isolated runtime",
    )
    require(os.environ["POINT"] == target["point"], "wrong reference file")
    version = importlib.metadata.version("agentx-harness")
    require(version == "1.0.14", "wrong AgentX version")
    sources = {
        "speedbench": dataset,
        "tokenizer": Path(os.environ["MAIN"]) / "tokenizer.json",
        "ax_manifest": run / "quality/client.sha256",
        "ix": Path(os.environ["RELEASE"]) / "infx-client.tar.gz",
        "eval_manifest": Path(os.environ["EVAL_RUNTIME_DIR"]) / "runtime.tar.sha256",
        "data_manifest": Path(os.environ["EVAL_DATA_DIR"]) / "hf_home.tar.sha256",
    }
    return dict(
        **target,
        job_id=os.environ["SLURM_JOB_ID"],
        agentx_version=version,
        input_sha256={key: sha(path) for key, path in sources.items()},
    )


def launch(run: Path, target: Json) -> None:
    out = run / "quality"
    info = native(run, target)
    require(str(info["slurm_job_id"]) == os.environ["SLURM_JOB_ID"], "wrong server job")
    subprocess.run(
        [
            sys.executable,
            str(HERE.parent / "server.py"),
            "verify",
            "--run-dir",
            str(run),
            "--mode",
            "native",
        ],
        check=True,
    )
    env = read(run / "reference.json")["client_env"]
    child = os.environ.copy()
    for key, value in env.items():
        if key.startswith(("PREFILL_", "DECODE_")) or key in {
            "FRAMEWORK",
            "IS_AGENTIC",
            "PRECISION",
            "SPEC_DECODING",
            "MODEL_PREFIX",
            "RUNNER_TYPE",
            "RECIPE_FINGERPRINT",
            "THINKING_MODE",
        }:
            child[key] = value
    child.update(TP=str(target["tp"]), IS_MULTINODE="true")
    endpoint, model = child["BASE_URL"], child["MAIN"]
    jobs = {
        "speed": [
            "bash",
            str(HERE / "speed.sh"),
            str(IX),
            model,
            endpoint,
            child["SPEED_DATASET"],
            str(out / "speed"),
            str(target["draft_tokens"]),
        ],
        "eval": [
            "bash",
            str(HERE / "run_eval.sh"),
            endpoint,
            str(target["concurrency"]),
            str(IX),
            str(out / "eval"),
            model,
        ],
    }
    stages: Json = {}
    require(
        not any((out / key).exists() for key in (*jobs, "stages.json", "quality.json")),
        "refusing to reuse a quality result directory",
    )
    for key, argv in jobs.items():
        print(f"{key} started", flush=True)
        start = time.time_ns()
        rc = subprocess.run(argv, env=child, check=False).returncode
        stages[key] = dict(start_ns=start, end_ns=time.time_ns(), returncode=rc, argv=argv)
        save(out / "stages.json", stages)
        print(f"{key} returned {rc}", flush=True)


def audit(run: Path) -> Json:
    out = run / "quality"
    target = plan(run / "reference.json")
    info = native(run, target)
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
    require(str(info["slurm_job_id"]) == prepared["job_id"], "wrong preflight job")
    for phase in ("stage", "run"):
        check_placement(run, phase, prepared["job_id"])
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
                verdict.update(eval_check(out / "eval", target))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(f"{key}: {exc}")
    verdict["errors"] = errors
    if not errors:
        verdict["status"] = "pass"
    verdict["files_sha256"] = {
        str(p.relative_to(run)): sha(p)
        for p in sorted(
            [
                run / "server-mode.json",
                run / "reference.json",
                *out.rglob("*.json"),
                *out.rglob("*.jsonl"),
            ]
        )
        if p.name != "quality.json"
    }
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "run", "audit", "plan"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    out = run / "quality"
    target = plan(run / "reference.json")
    if args.action == "plan":
        print(json.dumps(target))
        return 0
    if args.action in ("stage", "run"):
        record_placement(run, args.action)
    if args.action == "stage":
        prepared = preflight(run, target)
        subprocess.run(
            [str(Path(sys.executable).with_name("aiperf")), "profile", "--help"],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        save(out / "prepared.json", prepared)
        return 0
    if args.action == "run":
        check_placement(run, "stage", os.environ["SLURM_JOB_ID"])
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
