from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from infx.bench import env
from infx.bench.eval import lm_eval, meta, stage
from infx.bench.eval.context import EvalContext


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_install() -> None:
    pin = "b315ef3b05176acc9732bb7fdec116abe1ecc476"
    archive = "a491d61ca6741cdd792d538c72065bdd0f4e0729a15c17f5c451d7363c0b94ae"
    origin = distribution("lm-eval").read_text("direct_url.json")
    if not origin or lm_eval.REF != pin:
        raise ValueError("lm-eval source pin unavailable or incompatible")
    actual = urlsplit(json.loads(origin)["url"]).fragment
    require(actual == f"sha256={archive}", "lm-eval archive SHA-256 mismatch")


def task_summary(data: dict[str, Any], task: str, n: int) -> dict[str, Any]:
    require(data["n-samples"][task]["effective"] == n, f"{task} incomplete")
    labels = {"strict-match": "strict"}
    if task == "gsm8k":
        labels["flexible-extract"] = "flexible"
    rows: dict[str, dict[int, int]] = {k: {} for k in labels}
    docs: dict[int, str] = {}
    [samples] = Path.cwd().glob(f"samples_{task}_*.jsonl")
    with samples.open() as stream:
        for line in stream:
            row = json.loads(line)
            idx = row["doc_id"]
            scores = rows[row["filter"]]
            require(type(idx) is int and idx not in scores, f"{task} duplicate doc_id")
            require(row["exact_match"] in (0, 1), f"{task} invalid exact_match")
            require(docs.setdefault(idx, row["doc_hash"]) == row["doc_hash"], "doc mismatch")
            scores[idx] = int(row["exact_match"])
    result: dict[str, Any] = {"n": n}
    for label, field in labels.items():
        require(set(rows[label]) == set(range(n)), f"{task} incomplete {label}")
        count = sum(rows[label].values())
        score = data["results"][task][f"exact_match,{label}"]
        require(math.isclose(score, count / n, rel_tol=0, abs_tol=1e-12), "score mismatch")
        result[field] = score
        result[field + "_correct"] = count
    digest = hashlib.sha256("".join(docs[i] for i in range(n)).encode())
    result["doc_sha256"] = digest.hexdigest()
    return result


def validate(conc: int, context: int) -> int:
    command = [
        sys.executable,
        "-P",
        "-m",
        "infx.evals.validate_scores",
        "--expected-concs",
        str(conc),
    ]
    with Path("validate.log").open("w") as output:
        rc = subprocess.call(command, stdout=output, stderr=subprocess.STDOUT)
    print(Path("validate.log").read_text())
    [source] = Path.cwd().glob("results*.json")
    data = json.loads(source.read_text())
    report = json.loads(Path(lm_eval.GPQA_REPORT).read_text())
    tasks = {"gsm8k": task_summary(data, "gsm8k", 1319)}
    if conc >= lm_eval.GPQA_MIN_CONC:
        gpqa = task_summary(data, lm_eval.GPQA_TASK, 396)
        tasks[lm_eval.GPQA_TASK] = gpqa
        settings = lm_eval.gpqa_sampling("ergo")
        if not settings:
            raise ValueError("missing GPQA sampling settings")
        settings["max_tokens"] = lm_eval.max_output_tokens(context, lm_eval.GPQA_MAX_OUTPUT_TOKENS)
        require(
            report["status"] == "ok" and report["gen_kwargs"] == settings, "invalid GPQA report"
        )
        require(report["n_eff"] == 396 and report["score"] == gpqa["strict"], "GPQA score mismatch")
    else:
        reason = f"concurrency < {lm_eval.GPQA_MIN_CONC}"
        require(report["status"] == "skipped" and report["reason"] == reason, "invalid GPQA skip")
    require(set(tasks) == set(data["results"]), "unexpected task set")
    summary = {
        "passed": rc == 0,
        "validation_rc": rc,
        "lm_eval_ref": lm_eval.REF,
        "concurrency": conc,
        "context_length": context,
        "gsm8k_max_tokens": lm_eval.max_output_tokens(context),
        "gpqa_status": report["status"],
        "tasks": tasks,
    }
    Path("eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return rc


def main(endpoint: str, concurrency: str) -> int:
    check_install()
    url = urlsplit(endpoint)
    require(
        url.scheme in ("http", "https") and bool(url.hostname) and not url.path,
        "invalid server root",
    )
    conc = env.parse_positive_int("concurrency", concurrency)
    environ = dict(os.environ)
    for key in ("EVAL_TASKS_DIR", "EVAL_LIMIT", "EVAL_SUITE", "EVAL_MAX_MODEL_LEN"):
        require(not environ.get(key), f"{key} overrides are unsupported")
    context = lm_eval.context_length(environ)
    require(context == 1048576, "unexpected Ergo context")
    with tempfile.TemporaryDirectory() as scratch:
        ctx = EvalContext(endpoint, environ["MODEL"], conc, context, Path(scratch), None, environ)
        outcome = lm_eval.run(ctx)
        stage.copy(ctx.results_dir, Path.cwd())
    meta.write(Path("meta_env.json"), meta.build(environ, conc=conc, suite=outcome.suite))
    if outcome.returncode:
        return outcome.returncode
    return validate(conc, context)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
