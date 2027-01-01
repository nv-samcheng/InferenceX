from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

MODEL = "Amazon-FMR/Ergo"
WORDS = (
    "alpha beta gamma delta epsilon zeta theta kappa lambda sigma omega river mountain forest "
    "ocean desert valley canyon matrix vector tensor kernel thread block warp memory cache "
    "latency bandwidth"
).split()


def filler(words: int, seed: int) -> str:
    rng = random.Random(seed)
    return "\n".join(
        f"[{seed}:{i}] " + " ".join(rng.choice(WORDS) for _ in range(12)) + "."
        for i in range(words // 12)
    )


def chat(base: str, extra: dict[str, Any], messages: list[dict[str, str]], limit: int) -> dict:
    body = dict(
        extra,
        model=MODEL,
        messages=messages,
        max_tokens=limit,
        stream=True,
        stream_options={"include_usage": True},
    )
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.monotonic()
    first = None
    pieces: list[str] = []
    usage: dict[str, Any] = {}
    finish = None
    with opener.open(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                text = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if text and first is None:
                    first = time.monotonic()
                pieces.append(text)
                finish = choice.get("finish_reason") or finish
    text = "".join(pieces)
    return dict(
        seconds=round(time.monotonic() - start, 3),
        ttft=None if first is None else round(first - start, 3),
        chars=len(text),
        finish_reason=finish,
        usage=usage,
        reply=text,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    run = parser.parse_args().run_dir
    reference = json.loads((run / "reference.json").read_text())
    layout = json.loads((run / "layout.json").read_text())
    extra = json.loads(reference["client_env"]["AIPERF_EXTRA_INPUTS"])
    base = f"http://{layout['router']['ip']}:{layout['router']['port']}"
    results: dict[str, dict[str, Any]] = {}

    def record(name: str, result: dict[str, Any]) -> str:
        reply: str = result.pop("reply")
        results[name] = result
        print(name, json.dumps(result, sort_keys=True), flush=True)
        return reply

    record("short", chat(base, extra, [{"role": "user", "content": "What is 17 * 23?"}], 256))
    turns = [
        (filler(36000, 1) + "\n\nSummarize the themes above in three sentences.", 512),
        (filler(1200, 2) + "\n\nList five words that appear most often.", 512),
        (filler(600, 3) + "\n\nWrite a short poem about GPUs.", 768),
    ]
    messages: list[dict[str, str]] = []
    for index, (prompt, limit) in enumerate(turns, 1):
        messages.append({"role": "user", "content": prompt})
        reply = record(f"turn{index}", chat(base, extra, messages, limit))
        messages.append({"role": "assistant", "content": reply[-2000:]})
    prompts = {f"burst{i}": filler(12000, 100 + i) + "\n\nExplain briefly." for i in range(8)}
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        futures = {
            pool.submit(chat, base, extra, [{"role": "user", "content": p}], 768): name
            for name, p in prompts.items()
        }
        for future in concurrent.futures.as_completed(futures):
            record(futures[future], future.result())
    passed = all(
        r["chars"] > 0 and r["finish_reason"] in ("stop", "length") and r["usage"]
        for r in results.values()
    )
    (run / "smoke.json").write_text(
        json.dumps(dict(passed=passed, requests=results), indent=2, sort_keys=True) + "\n"
    )
    if not passed:
        raise SystemExit("prefill-to-decode smoke check failed")
    # Counter baselines after this check, so client-phase deltas exclude it.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for worker in layout["workers"]:
        url = f"http://{worker['ips'][0]}:{worker['port']}/metrics"
        with opener.open(url, timeout=30) as response:
            (run / worker["name"] / "metrics.preclient.prom").write_bytes(response.read())


if __name__ == "__main__":
    main()
