import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SRT = "inferencex-e2e/utils/srt-slurm"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def clean_head(repo: Path, name: str) -> str:
    revision = git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    if git(repo, "status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError(f"Use a clean checkout for {name}")
    return revision


def load_pins(*, baseline: bool) -> dict[str, str]:
    filename = "baseline_pins.json" if baseline else "server_pins.json"
    return json.loads(Path(__file__).with_name(filename).read_text())


def srt_revision(root: Path) -> str:
    expected = git(root, "rev-parse", f"HEAD:{SRT}")
    if not (root / SRT / ".git").exists() or clean_head(root / SRT, "srt-slurm") != expected:
        raise ValueError("Initialize the pinned srt-slurm submodule")
    return expected


def pack(
    repo: Path, name: str, output: Path, paths: list[str], pins: dict[str, str]
) -> dict[str, str]:
    revision = clean_head(repo, name)
    if revision != pins[name]:
        raise ValueError(f"Expected {name} {pins[name]}, found {revision}")
    archive = output / f"{name}.tar.gz"
    git(
        repo,
        "archive",
        "--format=tar.gz",
        f"--output={archive}",
        revision,
        "--",
        *paths,
    )
    return {
        "commit": revision,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sglang", type=Path)
    parser.add_argument("mega", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline", action="store_true", help="Require unmodified upstream revisions"
    )
    args = parser.parse_args()
    pins = load_pins(baseline=args.baseline)
    output = args.output.resolve()
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    mega_paths = ["sgl_nvidia_mega", "LICENSE", "README.md", "pyproject.toml"]
    if not args.baseline:
        mega_paths.extend(["ergo_deepgemm", "test_ergo_install.py", "NOTICE"])
    manifest = {
        "InferenceX": clean_head(root, "InferenceX"),
        "srt-slurm": srt_revision(root),
        "baseline": args.baseline,
        "sglang": pack(
            args.sglang,
            "sglang",
            output,
            [
                "python",
                "LICENSE",
                "README.md",
                ":(exclude)python/sglang/multimodal_gen/.claude",
            ],
            pins,
        ),
        "sgl-nvidia-mega": pack(args.mega, "sgl-nvidia-mega", output, mega_paths, pins),
    }
    if not args.baseline:
        headers = output / "headers.tar.gz"
        subprocess.run(
            [sys.executable, "-IB", args.mega / "ergo_deepgemm/fetch_headers.py", headers],
            check=True,
        )
        with headers.open("rb") as stream:
            manifest["headers_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
