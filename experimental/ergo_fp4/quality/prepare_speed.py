from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import pyarrow.parquet as parquet

from infx.bench import speedbench

ROOT = "https://huggingface.co/datasets/"
SPEED = f"nvidia/SPEED-Bench/resolve/{speedbench.SPEED_BENCH_REVISION}/qualitative/"
CONTESTS = "deepmind/code_contests/resolve/802411c3010cb00d1b05bad57ca77365a3c699d6/data/"
LIVE = "livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/"
PLACEHOLDER = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\n\n"
SHARDS = {
    "test.jsonl": "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f",
    "test4.jsonl": "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da",
    "test6.jsonl": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
}


def rows(path: str, expected: str, columns: list[str]) -> list[dict[str, Any]]:
    with urlopen(ROOT + path, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return parquet.read_table(io.BytesIO(data), columns=columns).to_pylist()


def live_questions(ids: set[str]) -> dict[str, dict[str, str]]:
    result = {}
    for file, expected in SHARDS.items():
        check = hashlib.sha256()
        with urlopen(ROOT + LIVE + file, timeout=120) as response:
            for line in response:
                check.update(line)
                record = json.loads(line)
                key = record["question_id"]
                if key in ids and key not in result:
                    result[key] = {
                        "question": record["question_content"],
                        "starter_code": record["starter_code"],
                    }
        if check.hexdigest() != expected:
            raise ValueError(f"Digest mismatch for {file}")
    if result.keys() != ids:
        raise ValueError("Unresolved LiveCodeBench prompts")
    return result


def prepare() -> bytes:
    source = rows(
        SPEED + "test-00000-of-00001.parquet",
        "4f76bc45bdffb38712a5c26d7a7c9a9a791484b392a7b64a6ffb9abe48e02e26",
        ["category", "question_id", "source", "src_id", "turns"],
    )
    coding = [row for row in source if row["category"] == "coding"]
    contests = rows(
        CONTESTS + "test-00000-of-00001-9c49eeff30aacaa8.parquet",
        "aa426cbdb202bf8703b658bcb31fd1878ca7cfd33ca07d3b703dc94ca6a2b651",
        ["name", "description"],
    )
    questions = {row["name"]: {"question": row["description"]} for row in contests}
    live = live_questions({r["src_id"] for r in coding if "livecodebench/" in r["source"]})
    prompts = []
    for row in coding:
        prompt = row["turns"][0]
        if prompt.startswith(PLACEHOLDER):
            answers = live if "livecodebench/" in row["source"] else questions
            prompt = prompt.removeprefix(PLACEHOLDER).format(**answers[row["src_id"]])
        prompts.append({"question_id": row["question_id"], "prompt": prompt})
    digest = speedbench.digest([row["prompt"] for row in prompts])
    if len(prompts) != 80 or digest != speedbench.PROMPTS_SHA256:
        raise ValueError(f"Unexpected SPEED-Bench prompt digest {digest}")
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts).encode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    output = args.output_dir / speedbench.PROMPTS_FILE
    content = prepare()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(content)
    print(f"{hashlib.sha256(content).hexdigest()}  {output}")


if __name__ == "__main__":
    main()
