import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_and_unpack(source: Path, output: Path) -> dict:
    manifest = json.loads((source / "manifest.json").read_text())
    for name in ("sglang", "sgl-nvidia-mega"):
        archive = source / f"{name}.tar.gz"
        metadata = manifest[name]
        if digest(archive) != metadata["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        if not re.fullmatch("[0-9a-f]{40}", metadata["commit"]):
            raise ValueError(f"Invalid Git revision for {name}")
        with tarfile.open(archive) as tar:
            if tar.pax_headers.get("comment") != metadata["commit"]:
                raise ValueError(f"Git archive does not match {name} pin")
            tar.extractall(output / name, filter="data")
    return manifest


def wheel_build(output: Path) -> dict[str, str]:
    wheel_dir = output / "wheels"
    pip = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check"]
    offline = ["--no-index", "--no-deps", "--no-cache-dir"]
    subprocess.run(
        [
            *pip,
            "wheel",
            *offline,
            "--no-build-isolation",
            "--wheel-dir",
            wheel_dir,
            output / "sglang/python",
            output / "sgl-nvidia-mega",
        ],
        env={
            **os.environ,
            "SGLANG_BUILD_RUST_EXTS": "none",
            "SOURCE_DATE_EPOCH": "1609459200",
        },
        check=True,
    )
    wheels = sorted(wheel_dir.glob("*.whl"))
    if len(wheels) != 2:
        raise RuntimeError("Expected one runtime wheel and one kernel wheel")
    subprocess.run(
        [
            *pip,
            "install",
            *offline,
            "--no-compile",
            "--target",
            output / "site",
            *wheels,
        ],
        check=True,
    )
    return {path.name: digest(path) for path in wheels}


def check_install(output: Path) -> dict[str, dict[str, int | str]]:
    site = output / "site"
    result = {}
    for path in sorted((output / "wheels").glob("*.whl")):
        package = path.name.split("-", 1)[0]
        members = {}
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.is_dir() or not entry.filename.startswith(package + "/"):
                    continue
                name = entry.filename
                installed = (site / name).resolve(strict=True)
                installed.relative_to(site / package)
                expected = hashlib.sha256(archive.read(entry)).hexdigest()
                if name in members or digest(installed) != expected:
                    raise ValueError(f"Invalid installed file {name}")
                members[name] = expected
        files = {p.relative_to(site).as_posix() for p in (site / package).rglob("*") if p.is_file()}
        if not members or files != members.keys():
            raise ValueError(f"Unexpected package contents for {package}")
        payload = json.dumps(members, sort_keys=True, separators=(",", ":")).encode()
        result[package] = {
            "files": len(members),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    if set(result) != {"sglang", "sgl_nvidia_mega"}:
        raise ValueError("Missing server package")
    return result


def supply_extensions(site: Path) -> dict[str, str]:
    # Unchanged Rust extensions are ABI dependencies supplied by the pinned ARM64 image.
    original = Path("/sgl-workspace/sglang/python")
    paths = sorted((original / "sglang/srt/rust_extensions").glob("*.so"))
    paths.extend((original / "sglang/srt/mem_cache/rust_tree_core").glob("*.so"))
    if len(paths) != 4:
        raise RuntimeError(f"Unexpected Rust extension set in image: {paths}")
    result = {}
    for path in paths:
        rel = path.relative_to(original)
        shutil.copy2(path, site / rel)
        result[str(rel)] = digest(site / rel)
    return result


MEGA_HEADER = "include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh"


def install_deepgemm(output: Path, variant: dict, source: Path = Path("/dg/deep_gemm")) -> dict:
    """Assemble a worker-local package with a complete header from the verified Mega wheel."""
    name = variant["name"]
    if set(variant) != {"name", "files"} or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name):
        raise ValueError("Invalid DeepGEMM variant")
    if set(variant["files"]) != {MEGA_HEADER}:
        raise ValueError("Unexpected DeepGEMM source paths")
    pins = variant["files"][MEGA_HEADER]
    header = output / "site/sgl_nvidia_mega/ergo/deepgemm" / f"{name}.cuh"
    if digest(source / MEGA_HEADER) != pins["original"]:
        raise ValueError("Unexpected image DeepGEMM header")
    if digest(header) != pins["installed"]:
        raise ValueError("Unexpected Mega wheel header")
    target = output / "dg/deep_gemm"

    def copy_file(src: str, dst: str) -> str:
        selected = header if Path(src) == source / MEGA_HEADER else src
        return shutil.copy2(selected, dst)

    shutil.copytree(source, target, copy_function=copy_file)
    if digest(target / MEGA_HEADER) != pins["installed"]:
        raise ValueError("DeepGEMM package verification failed")
    return variant


def selected_variant(config: Path | None, role: str) -> dict | None:
    if config is None:
        return None
    return json.loads(config.read_bytes())["official"].get("ergo_deepgemm", {}).get(role)


def main() -> None:
    # Wheel ZIP entries include permissions of generated files.
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, help="Rendered reference of this deployment")
    parser.add_argument("--role", default="agg")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    manifest = verify_and_unpack(args.source, output)
    site = output / "site"
    wheels = wheel_build(output)
    package_files = check_install(output)
    rust = supply_extensions(site)
    # /dg contains the image's Ergo-specific DeepGEMM build.
    updates = {
        "PYTHONPATH": f"{site}:/dg",
        "SGLANG_BUILD_COMMIT": manifest["sglang"]["commit"],
        "SGL_NVIDIA_MEGA_COMMIT": manifest["sgl-nvidia-mega"]["commit"],
        "SGLANG_CACHE_DIR": str(output / "cache"),
    }
    variant = selected_variant(args.config, args.role)
    deepgemm = None
    if variant is not None:
        if "SGLANG_DG_CACHE_DIR" in os.environ:
            raise ValueError("Unexpected DeepGEMM cache override")
        deepgemm = install_deepgemm(output, variant)
        updates.update(
            PYTHONPATH=f"{site}:{output / 'dg'}",
            DG_JIT_CACHE_DIR=str(output / "cache" / "deep_gemm"),
        )
        module = subprocess.check_output(
            [sys.executable, "-B", "-c", "import torch\nimport deep_gemm\nprint(deep_gemm.__file__)"],
            env={**os.environ, **updates},
            text=True,
        ).splitlines()[-1]
        if Path(module).resolve(strict=True).parent != output / "dg" / "deep_gemm":
            raise RuntimeError("DeepGEMM resolved outside the private build")
    check = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-c",
            """
import json
import sglang
import sgl_nvidia_mega
import sglang.srt.models.ergo as ergo
import sglang.srt.layers.moe.ergo_mega_moe as moe
print(json.dumps({m.__name__: m.__file__ for m in (sglang, sgl_nvidia_mega, ergo, moe)}))
""",
        ],
        env={**os.environ, **updates},
        text=True,
    )
    imports = json.loads(check.splitlines()[-1])
    for path in imports.values():
        Path(path).resolve(strict=True).relative_to(site)
    receipt = {
        "source": manifest,
        "image_sglang": os.environ["SGLANG_BUILD_COMMIT"],
        "python": sys.version,
        "wheels": wheels,
        "package_files": package_files,
        "rust_from_image": rust,
        "imports": imports,
        "build_script_sha256": digest(Path(__file__)),
    }
    if deepgemm is not None:
        receipt["deepgemm"] = deepgemm
    (output / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (output / "env.sh").write_text(
        "".join(f"export {key}={shlex.quote(value)}\n" for key, value in updates.items())
    )


if __name__ == "__main__":
    main()
