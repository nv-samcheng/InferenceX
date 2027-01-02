from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from check_weka import REPO, REV, SHA


def prepare(root: Path) -> None:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(x.name != "hf" for x in root.iterdir()):
        raise ValueError("use a fresh output directory or a prefetched hf snapshot")
    hf = root / "hf"
    if (hf / "datasets").exists():
        raise ValueError("prepare from raw traces in a fresh dataset cache")
    os.environ["HF_HOME"] = str(hf)
    for name in (
        "HF_DATASETS_CACHE",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
    ):
        os.environ.pop(name, None)
    from datasets.packaged_modules.json.json import Json
    from huggingface_hub import hf_hub_download

    source = Path(hf_hub_download(REPO, "traces.jsonl", revision=REV, repo_type="dataset"))
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("trace checksum mismatch")

    # Use the verified local file so the stock JSON reader never needs a remote glob.
    builder = Json(
        dataset_name=REPO.split("/")[1],
        config_name="default",
        hash=REV,
        data_files={"train": str(source)},
    )
    cache = hf / "datasets" / REPO.replace("/", "___") / "default" / "0.0.0" / REV
    builder.download_and_prepare(output_dir=str(cache))
    # AgentX looks up the unversioned loader in this isolated offline cache.
    hub = hf / "hub" / ("datasets--" + REPO.replace("/", "--"))
    refs = hub / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(REV)
    with (root / "weka.json").open("x") as out:
        subprocess.run(
            [sys.executable, "-I", "-B", Path(__file__).with_name("check_weka.py")],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
            stdout=out,
            check=True,
        )
    names = []
    for kind, path in (("processed", hf / "datasets"), ("resolved", hub)):
        name = f"weka-{kind}.tar"
        subprocess.run(
            ["tar", "--exclude=*.lock", "-cf", root / name, path.relative_to(hf)],
            cwd=hf,
            check=True,
        )
        names.append(name)
    with (root / "weka.sha256").open("x") as out:
        subprocess.run(["sha256sum", *names], cwd=root, stdout=out, check=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="New inputs directory")
    prepare(parser.parse_args().output.resolve())
