from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from infx.bench import proc, speedbench
from infx.bench.al_gate import MAX_RATIO, MIN_RATIO
from infx.bench.eval.lm_eval import GPQA_MIN_CONC, REF
from infx.evals import validate_scores
from infx.golden_al_distribution import GOLDEN_DIR
from infx.results.agentic import spec_decode
from infx.srt_slurm import al_gate

HERE = Path(__file__).resolve().parent
IX = proc.REPO_ROOT
MODEL = "Amazon-FMR/Ergo"
AGENTX_VERSION = "1.0.15"
Json = dict[str, Any]
COUNTERS = {"num_requests", "generation_tokens", "spec_verify_calls"}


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


def fleet_shape(cfg: Json) -> Json:
    env, roles = cfg["client_env"], cfg["official"]["roles"]
    counts = cfg["official"]["ergo_fleet"]["workers"]
    require(
        set(counts) == set(roles) and set(roles) in ({"agg"}, {"prefill", "decode"}),
        "fleet roles",
    )
    shape: Json = {}
    gpus = 0
    depths = set()
    for name, count in counts.items():
        args = roles[name]["args"]
        tp, ep = args["tensor-parallel-size"], args["expert-parallel-size"]
        prefix = "PREFILL" if name == "agg" else name.upper()
        require(
            tp == 4 * roles[name]["nodes"]
            and env[f"{prefix}_NUM_WORKERS"] == str(count)
            and env[f"{prefix}_GPUS_PER_WORKER"] == env[f"{prefix}_TP"] == str(tp)
            and env[f"{prefix}_EP"] == str(ep),
            f"wrong {name} worker shape",
        )
        require(args["served-model-name"] == MODEL, f"wrong {name} model")
        depths.add(args["speculative-dspark-block-size"])
        shape[name] = dict(tp=tp, ep=ep, workers=count)
        gpus += tp * count
    require(len(depths) == 1, "mixed DSpark depths")
    require(gpus == cfg["physical_gpus"], "fleet serving GPU count")
    require(
        env["DISAGG"] == ("true" if "decode" in shape else "false"),
        "fleet disaggregation flag",
    )
    require(
        "decode" in shape or env["DECODE_NUM_WORKERS"] == "0",
        "unexpected decode workers",
    )
    return shape


def fleet_workers(run: Path, shape: Json) -> dict[str, str]:
    """Metrics URL of every worker, mapped to its role."""
    workers = read(run / "layout.json")["workers"]
    found = {name: sum(w["role"] == name for w in workers) for name in shape}
    require(
        found == {n: s["workers"] for n, s in shape.items()}
        and sum(found.values()) == len(workers),
        "fleet layout mismatch",
    )
    urls = {f"http://{w['head_ip']}:{w['port']}/metrics": w["role"] for w in workers}
    require(len(urls) == len(workers), "duplicate worker endpoint")
    return urls


def fleet_router(run: Path) -> str:
    layout = read(run / "layout.json")
    return f"http://{layout['hosts'][0]}:{layout['router_port']}"


def served(before: Json, after: Json, workers: dict[str, str]) -> dict[str, float]:
    """Requests completed by each generating worker between two scrapes."""
    require(set(before) == set(after) == set(workers), "missing or extra worker scrape")
    result = {}
    for url, role in workers.items():
        start, end = spec_decode.parse(before[url]), spec_decode.parse(after[url])
        for family in start.keys() | end.keys():
            if family.removeprefix("sglang:").removeprefix("sglang_") not in COUNTERS:
                continue
            a, b = start.get(family, {}), end.get(family, {})
            require(
                a.keys() <= b.keys() and all(b[k] >= a.get(k, 0) for k in b),
                "counter reset",
            )
        delta = spec_decode.increase({url: before[url]}, {url: after[url]})
        series = delta.get("sglang:num_requests", []) + delta.get("sglang_num_requests", [])
        kinds = {labels.get("engine_type") for labels, _ in series}
        require(
            not kinds & {"prefill", "decode"} if role == "agg" else kinds <= {role},
            "worker role on metrics",
        )
        if role != "prefill":
            result[url] = sum(value for _, value in series)
    return result


def scrape(workers: dict[str, str]) -> Json:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    snapshot = {}
    for url in workers:
        with opener.open(url, timeout=60) as response:
            snapshot[url] = response.read().decode("utf-8", "replace")
    return snapshot


def plan(reference: Path) -> Json:
    cfg = read(reference)
    env = cfg["client_env"]
    roles = cfg["official"]["roles"]
    role = roles["decode" if "decode" in roles else "agg"]
    args = role["args"]
    require(cfg["ergo_mode"] == "native", "quality requires a native release")
    require(env["EVAL_ONLY"] == "true", "native release requires EVAL_ONLY")
    require(env["MODEL"] == args["served-model-name"] == MODEL, "wrong served model")
    require(
        env["FRAMEWORK"] == "sglang" and env["MODEL_PREFIX"] == "ergo",
        "wrong engine/model",
    )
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
    extra: Json = {}
    if "ergo_fleet" in cfg["official"]:
        shape = fleet_shape(cfg)
        # Multi-node eval metadata reports the prefill role's parallelism.
        first = shape.get("prefill") or shape["agg"]
        tp = first["tp"]
        extra = dict(fleet=shape, ep=first["ep"], physical_gpus=cfg["physical_gpus"])
    else:
        require(
            tp == args["expert-parallel-size"] == cfg["physical_gpus"] == 4 * role["nodes"],
            "inconsistent parallelism",
        )
    conc = int(env["CONC"])
    require(conc > 0 and env["CONC"] == env["CONC_LIST"], "single eval concurrency required")
    return dict(
        **gate,
        **extra,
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
    before, after = read(raw / "metrics_before.json"), read(raw / "metrics_after.json")
    if "fleet" in target:
        done = served(before, after, fleet_workers(out.parents[1], target["fleet"]))
        require(sum(done.values()) == 80, "fleet completion count")
    counters = spec_decode.increase(before, after)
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
        validation["agentx_version"] == AGENTX_VERSION
        and validation["curve"] == target["curve"]
        and validation["curve_sha256"] == sha(GOLDEN_DIR / f"{target['curve']}.yaml"),
        "wrong SPEED-Bench client or acceptance curve",
    )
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
        meta["conc"] == target["concurrency"] == summary["concurrency"],
        "wrong eval concurrency",
    )
    require(
        meta["framework"] == "sglang"
        and meta["infmax_model_prefix"] == "ergo"
        and meta["precision"] == "fp4"
        and meta["eval_suite"] == "gsm8k",
        "wrong eval metadata",
    )
    require(
        meta["tp"] == target["tp"] and meta["ep"] == target.get("ep", target["tp"]),
        "wrong eval topology",
    )
    for name, spec in target.get("fleet", {}).items():
        side = "prefill" if name == "agg" else name
        require(
            meta[f"{side}_tp"] == spec["tp"]
            and meta[f"{side}_ep"] == spec["ep"]
            and meta[f"{side}_num_workers"] == spec["workers"],
            f"wrong {name} evaluation topology",
        )
    require(
        meta["recipe_fingerprint"] == target["recipe_fingerprint"]
        and meta["model"] == MODEL
        and summary["lm_eval_ref"] == REF,
        "wrong eval model, recipe or harness revision",
    )
    require(
        summary["passed"] is True and summary["validation_rc"] == 0,
        "official eval failed",
    )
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
            require(
                type(score) in (int, float) and floor <= score <= 1,
                f"{name} {metric} failed",
            )
        answer[name] = dict(
            status="pass", score=metrics["exact_match,strict-match"], n=n, floor=floor
        )
    answer["gsm8k"]["flexible"] = raw["results"]["gsm8k"]["exact_match,flexible-extract"]
    if target["gpqa_required"]:
        require(report["score"] == answer["gpqa_diamond"]["score"], "GPQA report mismatch")
    else:
        answer["gpqa_diamond"] = dict(status="skipped", score=None, reason=report["reason"])
    return answer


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
    require(version == AGENTX_VERSION, "wrong AgentX version")
    sources = {
        "speedbench": dataset,
        "tokenizer": Path(os.environ["MAIN"]) / "tokenizer.json",
        "ax_manifest": run / "quality/client.sha256",
        "qa_manifest": run / "quality/QA_SHA256SUMS",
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
            "EVAL_ONLY",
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
    workers = fleet_workers(run, target["fleet"]) if "fleet" in target else {}
    require(
        not workers or endpoint == fleet_router(run),
        "native requests must use the router",
    )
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
            ",".join(workers) if workers else f"{endpoint}/metrics",
            target["curve"],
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
        if workers and key == "eval":
            save(out / "eval_before.json", scrape(workers))
        start = time.time_ns()
        rc = subprocess.run(argv, env=child, check=False).returncode
        if workers and key == "eval":
            time.sleep(5)
            save(out / "eval_after.json", scrape(workers))
        stages[key] = dict(start_ns=start, end_ns=time.time_ns(), returncode=rc, argv=argv)
        save(out / "stages.json", stages)
        print(f"{key} returned {rc}", flush=True)
        if key == "speed":
            if rc:
                return
            try:
                speed_check(out / "speed", target)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                print(f"SPEED-Bench validation failed: {exc}", flush=True)
                return


def audit(run: Path) -> Json:
    out = run / "quality"
    target = plan(run / "reference.json")
    info = native(run, target)
    prepared = read(out / "prepared.json")
    require(
        prepared["agentx_version"] == AGENTX_VERSION
        and all(prepared[k] == v for k, v in target.items()),
        "preflight parameters differ",
    )
    require(
        sha(out / "QA_SHA256SUMS") == prepared["input_sha256"]["qa_manifest"],
        "Native input manifest differs from preflight",
    )
    require(str(info["slurm_job_id"]) == prepared["job_id"], "wrong preflight job")
    stages = read(out / "stages.json")
    speed_args = stages["speed"]["argv"]
    require(
        speed_args[7:8] == [str(target["draft_tokens"])] and speed_args[9:] == [target["curve"]],
        "wrong SPEED-Bench depth or curve argument",
    )
    errors = []
    if "eval" in stages:
        require(stages["speed"]["end_ns"] <= stages["eval"]["start_ns"], "overlapping gates")
        for output_file, key in (
            ("hf_home.tar.sha256", "data_manifest"),
            ("runtime.tar.sha256", "eval_manifest"),
        ):
            manifest = out / "eval" / output_file
            if not manifest.is_file() or sha(manifest) != prepared["input_sha256"][key]:
                errors.append("missing or different " + key)
    verdict = dict(**prepared, status="fail", mode="native")
    for key in ("speed", "eval"):
        if key not in stages:
            errors.append(f"{key} not started")
            continue
        if stages[key]["returncode"] != 0:
            errors.append(f"{key} exit {stages[key]['returncode']}")
            continue
        try:
            if key == "speed":
                verdict["speed"] = speed_check(out / "speed", target)
            else:
                verdict.update(eval_check(out / "eval", target))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(f"{key}: {exc}")
    if "fleet" in target and "eval" in stages:
        try:
            workers = fleet_workers(run, target["fleet"])
            require(
                stages["speed"]["argv"][4] == stages["eval"]["argv"][2] == fleet_router(run),
                "router mismatch",
            )
            require(
                stages["speed"]["argv"][8] == ",".join(workers),
                "worker scrapes mismatch",
            )
            done = served(read(out / "eval_before.json"), read(out / "eval_after.json"), workers)
            verdict["eval_requests_per_worker"] = [done[url] for url in workers if url in done]
            require(all(done.values()), "evaluation traffic missed a worker")
        except (ValueError, KeyError, IndexError, OSError) as exc:
            errors.append(f"fleet: {exc}")
    verdict["errors"] = errors
    if not errors:
        verdict["status"] = "pass"
    verdict["files_sha256"] = {
        str(p.relative_to(run)): sha(p)
        for p in sorted(
            [
                run / "server-mode.json",
                run / "reference.json",
                *([run / "layout.json"] if "fleet" in target else []),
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
        require(
            preflight(run, target) == read(out / "prepared.json"),
            "preflight inputs changed",
        )
        launch(run, target)
    verdict = audit(run)
    if args.action == "run":
        save(out / "quality.json", verdict)
    else:
        require(
            verdict == read(out / "quality.json"),
            "quality.json differs from recomputed verdict",
        )
    print(json.dumps(verdict, indent=2))
    return int(verdict["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
