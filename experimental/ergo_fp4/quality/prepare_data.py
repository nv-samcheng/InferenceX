from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import runpy
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
GPQA_REV = "83022cefff930aea54f654c0b282e74b9eeda5c6"
GPQA_GITHUB = "56686c06f5e19865c153de0fdb11be3890014df7"
RAW = {
    "train.parquet": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    "test.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "gpqa_diamond.csv": "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
}
TASKS = {
    "utils.py": "fb733674d9ff90e817d9340002fb48251a62c47d3d4d4e80b0e11e3a325461fe",
    "gpqa_diamond.yaml": "450b481e10b582e4c4f619d219ab6a30ad263622e3990213728b5be08a3e1341",
    "gsm8k.yaml": "69f1167a2f7cddeb1f8691bceaa7a72af33e2d01e82de49378d80140dbde80b2",
}


def check(blob: bytes, expected: str, name: str) -> bytes:
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"{name} SHA-256 mismatch")
    return blob


def download(url: str, expected: str) -> bytes:
    # Call sites use only the fixed HTTPS endpoints and revisions below.
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
        return check(response.read(), expected, url)


def fetch(raw: Path) -> None:
    """Use the authors' release of the same CSV as the Hugging Face Diamond split."""
    gsm = f"https://huggingface.co/datasets/openai/gsm8k/resolve/{GSM_REV}/main"
    author = f"https://raw.githubusercontent.com/idavidrein/gpqa/{GPQA_GITHUB}"
    instructions = download(
        f"{author}/README.md",
        "0be2cf410fecf82fb811f02e2314ecc5a19decc1515014498e59bae4680d4d81",
    )
    archive = download(
        f"{author}/dataset.zip",
        "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc",
    )
    # Follow the public Dataset Download instructions from the pinned README.
    published = re.search(rb"this password: `([^`]+)`", instructions)
    if not published:
        raise ValueError("GPQA archive instructions missing")
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        diamond = zipped.read("dataset/gpqa_diamond.csv", pwd=published[1])
    payloads = {"gpqa_diamond.csv": check(diamond, RAW["gpqa_diamond.csv"], "Diamond")}
    for split in ("train", "test"):
        name = f"{split}.parquet"
        payloads[name] = download(f"{gsm}/{split}-00000-of-00001.parquet", RAW[name])
    raw.mkdir(parents=True)
    for name, data in payloads.items():
        (raw / name).write_bytes(data)


def materialize(home: Path, raw: Path) -> None:
    """Build the canonical offline names directly from the verified raw bytes."""
    from datasets.packaged_modules.csv.csv import Csv
    from datasets.packaged_modules.parquet.parquet import Parquet

    for repo, config, rev, cls, files in (
        (
            "openai/gsm8k",
            "main",
            GSM_REV,
            Parquet,
            {"train": "train.parquet", "test": "test.parquet"},
        ),
        ("Idavidrein/gpqa", "gpqa_diamond", GPQA_REV, Csv, {"train": "gpqa_diamond.csv"}),
    ):
        path = home / "datasets" / repo.replace("/", "___") / config / "0.0.0" / rev
        builder = cls(
            dataset_name=repo.split("/")[1],
            config_name=config,
            hash=rev,
            data_files={split: str(raw / name) for split, name in files.items()},
        )
        builder.download_and_prepare(output_dir=str(path))


def verify(helpers: Path) -> dict[str, str]:
    """Check order, every task field and the exact seeded InferenceX permutations."""
    from datasets import load_dataset

    gsm = load_dataset("openai/gsm8k", "main")
    gpqa = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]
    processed = runpy.run_path(str(helpers))["process_docs"](gpqa)
    views = (
        (gsm["train"], 7473, "fced0849c018610984e1493088b43d38ac54c27c1cf387658e947cc40c54248b"),
        (gsm["test"], 1319, "524c11ab4ee19ae27e71a10fff523a583dbba0a714e6be0ff2518668c0071daa"),
        (
            gpqa.select_columns(
                [
                    "Question",
                    "Correct Answer",
                    "Incorrect Answer 1",
                    "Incorrect Answer 2",
                    "Incorrect Answer 3",
                ]
            ),
            198,
            "aa6121a472f6b154f67b2b7da3b1b84a5cc391799b3ce4c758b462416a1fd4d0",
        ),
        (
            processed.select_columns(["Question", "A", "B", "C", "D", "answer", "repeat_id"]),
            396,
            "940ed37937f116b2db3e4493abbca2cf450203eba54dd387eef8fddcde2ececc",
        ),
    )
    for rows, count, expected in views:
        if len(rows) != count:
            raise ValueError(f"Expected {count} evaluation documents, found {len(rows)}")
        payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        check(payload.encode(), expected, f"ordered {count} documents")

    def document_digest(rows: Iterable[object]) -> str:
        # lm-eval b315ef3b uses UTF-8 JSON with two-space indentation for doc_hash.
        digest = hashlib.sha256()
        for row in rows:
            encoded = json.dumps(row, indent=2, ensure_ascii=False).encode()
            digest.update(hashlib.sha256(encoded).hexdigest().encode())
        return digest.hexdigest()

    return {"gsm8k": document_digest(gsm["test"]), "gpqa_diamond": document_digest(processed)}


def package(home: Path, output: Path) -> str:
    files = sorted(
        p
        for p in (home / "datasets").rglob("*")
        if p.suffix == ".arrow" or p.name == "dataset_info.json"
    )
    if len(files) != 5:
        raise ValueError(
            f"Expected exactly three Arrow files and two descriptors, found {len(files)} files"
        )
    archive = output / "hf_home.tar"
    with tarfile.open(archive, "x", format=tarfile.GNU_FORMAT) as tar:
        for path in files:
            info = tarfile.TarInfo(path.relative_to(home).as_posix())
            info.mode = 0o600
            info.size = path.stat().st_size
            with path.open("rb") as f:
                tar.addfile(info, f)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (output / "hf_home.tar.sha256").write_text(f"{digest}  hf_home.tar\n")
    return digest


def build(raw: Path, ix: Path, output: Path) -> None:
    tasks = ix / "infx/evals"
    for directory, pins in ((raw, RAW), (tasks, TASKS)):
        for name, expected in pins.items():
            check((directory / name).read_bytes(), expected, name)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        os.environ.update(HF_HOME=tmp, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        for name in ("HF_DATASETS_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            os.environ.pop(name, None)
        import datasets
        import pyarrow as pa

        if datasets.__version__ != "5.2.0":
            raise ValueError("Use datasets==5.2.0 for the offline HF cache")
        materialize(home, raw.resolve())
        docs = verify(tasks / "utils.py")
        receipt = {
            "source_sha256": RAW,
            "tasks_sha256": TASKS,
            "doc_sha256": docs,
            "datasets": datasets.__version__,
            "pyarrow": pa.__version__,
            "archive_sha256": package(home, output),
        }
        print(json.dumps(receipt, indent=2))


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="Prepare the offline Amazon Ergo QA cache.")
    modes = parser.add_subparsers(dest="command", required=True)
    modes.add_parser("fetch").add_argument("raw", type=Path)
    make = modes.add_parser("build")
    for arg in ("raw", "ix", "output"):
        make.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.raw)
    else:
        build(args.raw, args.ix, args.output)


if __name__ == "__main__":
    main()
