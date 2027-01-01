from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from infx.bench import al_gate, speedbench
from infx.bench.agentic.venv import Runtime
from infx.golden_al_distribution import GOLDEN_DIR, curve_name, load_curve
from infx.results.agentic.spec_decode import READERS, increase


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_result(
    root: Path, curve: str, block: int, endpoint: str, prompt_count: int
) -> dict[str, Any]:
    gate = json.loads((root / "al_gate_speed.json").read_text())
    raw = root / "al_gate"
    artifacts = raw / "aiperf_artifacts"
    export = json.loads((artifacts / "profile_export_aiperf.json").read_text())
    count = export["request_count"]["avg"]
    errors = export.get("error_request_count", {}).get("avg", 0)
    require(count == prompt_count and errors == 0, f"requests={count}, errors={errors}")

    before = json.loads((raw / "metrics_before.json").read_text())
    after = json.loads((raw / "metrics_after.json").read_text())
    endpoints = endpoint.split(",")
    require(
        all(endpoints)
        and len(set(endpoints)) == len(endpoints)
        and set(before) == set(after) == set(endpoints),
        "Unexpected metrics endpoints",
    )
    delta = increase(before, after)
    counts = READERS["sglang"](delta)
    require(counts is not None, "Missing speculative acceptance counters")
    accepted, verifies = counts
    require(0 <= accepted <= block * verifies and verifies > 0, "Invalid acceptance counters")
    requests = sum(
        value
        for name in ("sglang:num_requests", "sglang_num_requests")
        for labels, value in delta.get(name, [])
        if labels.get("engine_type") != "prefill"
    )
    require(requests == count, f"Expected {count} server requests, found {requests}")

    golden = load_curve(curve).acceptance("thinking_on", block)
    actual = 1 + accepted / verifies
    ratio = round(actual / golden, 4)
    expected = {
        "framework": "sglang",
        "curve": curve,
        "thinking_mode": "thinking_on",
        "draft_tokens": block,
        "golden_acceptance_length": golden,
        "accepted_tokens": accepted,
        "verifications": verifies,
        "acceptance_length": round(actual, 4),
        "ratio": ratio,
        "status": "pass",
        "error": None,
    }
    for key, value in expected.items():
        require(gate[key] == value, f"Expected {key}={value}, found {gate[key]}")
    require(al_gate.MIN_RATIO <= ratio <= al_gate.MAX_RATIO, "Acceptance outside golden range")
    return {**expected, "request_count": count, "error_count": errors, "raw_al": actual}


def run(root: Path, evidence: dict[str, Any]) -> None:
    env = os.environ
    runtime = Runtime.for_job(env)
    # The upstream bootstrap replaces the venv if the interpreter path differs.
    require(runtime.active() and runtime.aiperf.is_file(), "Stage the AgentX venv first")
    url = urlsplit(env["AIPERF_SERVER_URL"])
    require(
        url.scheme == "http" and bool(url.hostname) and not url.path, "Expected http://HOST:PORT"
    )
    dataset = Path(env["AL_GATE_DATASET"])
    prompts = speedbench.load(dataset)
    digest = speedbench.digest(prompts)
    require(len(prompts) == 80 and digest == speedbench.PROMPTS_SHA256, "Wrong SPEED-Bench prompts")
    block = int(env["AL_GATE_DRAFT_TOKENS"])
    spec = {"method": "dspark", "model": "Amazon-FMR/Ergo-dspark", "num_speculative_tokens": block}
    curve = curve_name("ergo", spec)
    env["AL_GATE_CURVE"] = curve
    evidence.update(
        curve=curve,
        draft_tokens=block,
        golden_acceptance_length=load_curve(curve).acceptance(env["THINKING_MODE"], block),
        dataset_sha256=sha256(dataset),
        prompts_sha256=digest,
        curve_sha256=sha256(GOLDEN_DIR / f"{curve}.yaml"),
        tokenizer_sha256=sha256(Path(env["MODEL"]) / "tokenizer.json"),
        agentx_version=version("agentx-harness"),
        concurrency=speedbench.REPLAY_CONCURRENCY,
        max_tokens=al_gate.MAX_TOKENS,
    )
    argv = [
        "timeout",
        "--kill-after=60",
        env["AL_GATE_TIMEOUT_S"],
        sys.executable,
        "-m",
        "infx.bench",
        "al-gate",
    ]
    evidence["exit_code"] = subprocess.run(argv, check=False).returncode
    require(evidence["exit_code"] == 0, f"al-gate exited {evidence['exit_code']}")
    evidence.update(
        check_result(root, curve, block, env["AIPERF_SERVER_METRICS_URLS"], len(prompts))
    )


def main() -> None:
    root = Path(os.environ["AL_GATE_OUTPUT_DIR"])
    for name in ("validation.json", "al_gate_speed.json", "al_gate"):
        require(not (root / name).exists(), f"Output already exists at {root / name}")
    evidence: dict[str, Any] = {"status": "error"}
    try:
        run(root, evidence)
    except Exception as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        result = json.dumps(evidence, indent=2, allow_nan=False)
        (root / "validation.json").write_text(result + "\n")
        print(result, flush=True)


if __name__ == "__main__":
    main()
