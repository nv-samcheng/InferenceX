import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def clean_head(repo: Path, name: str) -> str:
    revision = git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    if git(repo, "status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError(f"Use a clean checkout for {name}")
    return revision


def pack(repo: Path, name: str, output: Path, paths: list[str]) -> dict[str, str]:
    revision = clean_head(repo, name)
    pins = json.loads(Path(__file__).with_name("server_pins.json").read_text())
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
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parent
    manifest = {
        "InferenceX": clean_head(root, "InferenceX"),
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
        ),
        "sgl-nvidia-mega": pack(
            args.mega,
            "sgl-nvidia-mega",
            output,
            ["sgl_nvidia_mega", "LICENSE", "README.md", "pyproject.toml"],
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
