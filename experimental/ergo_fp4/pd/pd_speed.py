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
from infx.results.agentic.spec_decode import READERS, increase, parse

Json = dict[str, Any]
FAMILIES = ("generation_tokens", "num_requests", "spec_verify_calls")
RETRACTED = "num_retracted_requests"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def family(name: str) -> str | None:
    for prefix in ("sglang:", "sglang_"):
        if name.startswith(prefix):
            base = name.removeprefix(prefix)
            return base if base in (*FAMILIES, RETRACTED) else None
    return None


def per_endpoint(before: dict[str, str], after: dict[str, str]) -> dict[str, dict[str, Json]]:
    """Per endpoint and counter family: summed increase, engine_type labels, and whether any
    series went backwards (an engine restart inside the gate)."""
    result: dict[str, dict[str, Json]] = {}
    for url, text in after.items():
        start = parse(before[url])
        families: dict[str, Json] = {}
        for name, series in parse(text).items():
            base = family(name)
            if base is None:
                continue
            slot = families.setdefault(
                base, {"delta": 0.0, "engine_types": set(), "decreased": False}
            )
            for labels, value in series.items():
                old = start.get(name, {}).get(labels, 0.0)
                slot["decreased"] |= value < old
                slot["delta"] += value - old if value >= old else value
                slot["engine_types"].add(dict(labels).get("engine_type"))
        result[url] = families
    return result


def client_usage(export: Path) -> tuple[int, int, int]:
    """Profiling rows, summed usage_completion_tokens and distinct conversations."""
    rows = [json.loads(line) for line in export.read_text().splitlines() if line.strip()]
    profiled = [r for r in rows if r["metadata"].get("benchmark_phase", "profiling") == "profiling"]
    usage = sum(int(r["metrics"]["usage_completion_tokens"]["value"]) for r in profiled)
    conversations = len({r["metadata"].get("conversation_id") for r in profiled})
    return len(profiled), usage, conversations


def check_result(root: Path, target: Json, prompt_count: int) -> Json:
    gate = json.loads((root / "al_gate_speed.json").read_text())
    raw = root / "al_gate"
    artifacts = raw / "aiperf_artifacts"
    export = json.loads((artifacts / "profile_export_aiperf.json").read_text())
    count = export["request_count"]["avg"]
    errors = export.get("error_request_count", {}).get("avg", 0)
    require(count == prompt_count and errors == 0, f"requests={count}, errors={errors}")
    rows, usage, conversations = client_usage(artifacts / "profile_export.jsonl")
    require(
        rows == conversations == prompt_count,
        f"client rows {rows}, distinct conversations {conversations}",
    )

    before = json.loads((raw / "metrics_before.json").read_text())
    after = json.loads((raw / "metrics_after.json").read_text())
    prefill, decode = list(target["prefill_metrics"]), list(target["decode_metrics"])
    require(
        set(before) == set(after) == set(prefill) | set(decode),
        "metrics endpoints differ from the layout",
    )
    endpoints = per_endpoint(before, after)
    totals = dict.fromkeys((*FAMILIES, RETRACTED), 0.0)
    prefill_requests = 0.0
    for url in prefill + decode:
        families = endpoints[url]
        # A labelled Prometheus counter has no sample before its first increment, and a
        # prefill engine never verifies drafts.
        needed = FAMILIES[:2] if url in prefill else FAMILIES
        for name in needed:
            require(name in families, f"{url} exports no {name}")
        for name, slot in families.items():
            require(not slot["decreased"], f"{url} {name} decreased")
        types = (
            families["generation_tokens"]["engine_types"] | families["num_requests"]["engine_types"]
        )
        if url in prefill:
            # The official reader drops prefill series by this label only.
            require(types == {"prefill"}, f"prefill endpoint {url} engine_type {types}")
            require(
                families.get("spec_verify_calls", {"delta": 0.0})["delta"] == 0,
                f"prefill endpoint {url} verified drafts",
            )
            prefill_requests += families["num_requests"]["delta"]
        else:
            require(
                "prefill" not in types and None not in types,
                f"decode endpoint {url} engine_type {types}",
            )
            for name in totals:
                totals[name] += families.get(name, {"delta": 0.0})["delta"]
    require(totals["num_requests"] == count, f"decode requests {totals['num_requests']} != {count}")
    # A pool has no prefill-only workers: each aggregate worker prefills and decodes.
    if prefill:
        require(prefill_requests == count, f"prefill requests {prefill_requests} != {count}")
    # SGLang PD decode commits the prefill-sampled first token into output_ids, so decode
    # generation, like aggregate generation, counts every completion token the client received.
    require(
        totals["generation_tokens"] == usage,
        f"decode generation tokens {totals['generation_tokens']} != client usage {usage}",
    )
    # A retracted PD request can resume with stale DSpark draft state.
    require(totals[RETRACTED] == 0, f"decode retractions during the gate: {totals[RETRACTED]}")

    counts = READERS["sglang"](increase(before, after))
    require(counts is not None, "Missing speculative acceptance counters")
    accepted, verifies = counts
    block = int(target["draft_tokens"])
    require(0 <= accepted <= block * verifies and verifies > 0, "Invalid acceptance counters")
    require(verifies == totals["spec_verify_calls"], "official reader and decode sum disagree")
    golden = load_curve(target["curve"]).acceptance("thinking_on", block)
    require(golden == target["golden_acceptance_length"], "golden acceptance differs from plan")
    actual = 1 + accepted / verifies
    ratio = round(actual / golden, 4)
    expected = {
        "framework": "sglang",
        "curve": target["curve"],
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
    return {
        **expected,
        "request_count": count,
        "error_count": errors,
        "raw_al": actual,
        "client_usage_tokens": usage,
        "decode_generation_tokens": totals["generation_tokens"],
        "prefill_requests": prefill_requests,
        "decode_retractions": totals[RETRACTED],
    }


def run(root: Path, target: Json, evidence: Json) -> None:
    env = os.environ
    runtime = Runtime.for_job(env)
    require(runtime.active() and runtime.aiperf.is_file(), "Stage the AgentX venv first")
    url = urlsplit(env["AIPERF_SERVER_URL"])
    require(
        url.scheme == "http" and bool(url.hostname) and not url.path, "Expected http://HOST:PORT"
    )
    require(
        env["AIPERF_SERVER_METRICS_URLS"].split(",")
        == target["prefill_metrics"] + target["decode_metrics"],
        "scraped endpoints differ from the layout",
    )
    dataset = Path(env["AL_GATE_DATASET"])
    prompts = speedbench.load(dataset)
    digest = speedbench.digest(prompts)
    require(len(prompts) == 80 and digest == speedbench.PROMPTS_SHA256, "Wrong SPEED-Bench prompts")
    block = int(env["AL_GATE_DRAFT_TOKENS"])
    spec = {"method": "dspark", "model": "Amazon-FMR/Ergo-dspark", "num_speculative_tokens": block}
    curve = curve_name("ergo", spec)
    require(curve == target["curve"] and block == target["draft_tokens"], "gate differs from plan")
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
        endpoints={"prefill": target["prefill_metrics"], "decode": target["decode_metrics"]},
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
    evidence.update(check_result(root, target, len(prompts)))


def main() -> None:
    root = Path(os.environ["AL_GATE_OUTPUT_DIR"])
    target = json.loads(Path(sys.argv[1]).read_text())
    for name in ("validation.json", "al_gate_speed.json", "al_gate"):
        require(not (root / name).exists(), f"Output already exists at {root / name}")
    evidence: Json = {"status": "error"}
    try:
        run(root, target, evidence)
    except Exception as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        result = json.dumps(evidence, indent=2, allow_nan=False)
        (root / "validation.json").write_text(result + "\n")
        print(result, flush=True)


if __name__ == "__main__":
    main()
