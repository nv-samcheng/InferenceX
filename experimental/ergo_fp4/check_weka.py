"""Validate the offline, uncapped AgentX cache in the point's CPython 3.11 venv."""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

REPO = "semianalysisai/cc-traces-weka-062126"
LOADER = "semianalysis_cc_traces_weka_062126"
REV = "23f152f6f0f9399a85901b89a6458def0ef16729"
SHA = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"
N_SESSIONS = 393
ID_ORDER = "97861a7fc1c39408814ab7d3fa652e1735ac989373de00d885f3f3525b17bcec"

ARROW_SHA256 = (
    "97da0d89137e75c9a90043cb02a69ce06de0e477e18b28e76f15f7ca74a9487b",
    "2fd7c2bbdb50712ada9b40a7c90e8f78f3e4a7ae5211cfb44cfb0b53d3d99e09",
    "4899e882ba93d81bc47968024224687f9036c8029edf4416637a05bf9e73c761",
    "73526443fc9b4b5a4d958f9728025ae63d4083fca9cb71066f58b1be201d8b11",
)


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise RuntimeError(detail)


def check() -> dict[str, object]:
    require(sys.version_info[:2] == (3, 11), "Need Python 3.11")
    require(os.environ.get("HF_HUB_OFFLINE") == "1", "Require HF_HUB_OFFLINE=1")
    home = Path(os.environ["HF_HOME"]).resolve(strict=True)
    require(home.is_dir(), "HF_HOME is missing")
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    versions = {p: version(p) for p in ("agentx-harness", "huggingface-hub", "datasets", "pyarrow")}
    require(versions["agentx-harness"] == "1.0.15", "Unexpected AgentX version")
    require(versions["pyarrow"] == "26.0.1", "Unexpected PyArrow version")
    hub = home / "hub" / ("datasets--" + REPO.replace("/", "--"))
    snapshots = sorted(d.name for d in (hub / "snapshots").iterdir() if d.is_dir())
    require(snapshots == [REV], "Need exactly one expected snapshot for InferenceX")
    require((hub / "refs/main").read_text().strip() == REV, "Main revision mismatch")
    trace = Path(hf_hub_download(REPO, "traces.jsonl", repo_type="dataset", revision="main"))
    require(trace.parent.resolve() == hub / "snapshots" / REV, "Wrong trace cache")
    with trace.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(digest == SHA, "Trace SHA256 mismatch")
    ds = load_dataset(REPO, split="train")
    require(len(ds) == N_SESSIONS, "Incomplete train split")
    files = [Path(row["filename"]).resolve(strict=True) for row in ds.cache_files]
    require(
        len(files) == 4
        and all(p.is_relative_to(home / "datasets") and p.parent.name == REV for p in files),
        "Unexpected Arrow cache",
    )
    arrow = {}
    for p in files:
        with p.open("rb") as f:
            arrow[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
    require(tuple(arrow.values()) == ARROW_SHA256, "Unexpected processed trace contents")
    require({"id", "requests"}.issubset(ds.column_names), "Unexpected columns")
    ids = list(ds.select_columns(["id"])["id"])
    require(all(ids) and len(set(ids)) == N_SESSIONS, "Missing or duplicate trace IDs")
    order = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    require(order == ID_ORDER, "unexpected session order")
    return {
        "status": "PASS",
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "versions": versions,
        "hf_home": str(home),
        "offline": True,
        "hf_dataset_name": REPO,
        "loader": LOADER,
        "revision": REV,
        "sha256": digest,
        "bytes": trace.stat().st_size,
        "sessions": len(ds),
        "id_order_sha256": order,
        "columns": ds.column_names,
        "fingerprint": ds._fingerprint,
        "arrow_sha256": arrow,
        "arrow": {p.name: p.stat().st_size for p in files},
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
