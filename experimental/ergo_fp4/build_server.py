import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import venv
from pathlib import Path
from zipfile import ZipFile

IMAGE_COMMIT = "fab05601aa8e5a107d82ec5c15e7ff637225475c"
PRIMS_SHA256 = "2cb5d77b24d7b541623f6b181e691b8a7aea2575cf6cba2c20490173357b5d81"
KONLY_SOURCE = "sglang/kernels/jit/csrc/attention/trtllm_konly.cu"
RUST = {
    "sglang/srt/rust_extensions/_bench.cpython-312-aarch64-linux-gnu.so": "9293d30c00b04f0d28c86e484c44b9c4fb8b79f6b7c8015e850c78c80a2df98c",
    "sglang/srt/rust_extensions/_multimodal.cpython-312-aarch64-linux-gnu.so": "0f42c71d29a86107f54597afd10fb2f291d7db8e1c76d89b7524302881124098",
    "sglang/srt/rust_extensions/_server.cpython-312-aarch64-linux-gnu.so": "7d66b100534bb79e2792d8cb8a6039472f84cc4f10ce2770b373c688db8220ea",
    "sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-aarch64-linux-gnu.so": "94292d64b4e56b6121960073e635c29c6a38effe90617de95210607e464ab850",
}
POLICIES = {
    "stock": "c4da0235ef0ccb52b68a1560cb0ddc2a6ed9b30510a8f99d614740c0bf85863e",
    "tp8-tuned": "c4ea982af9ea1ba18d04c474513edecbfde9aed8f008040b7f2c39735ece69dd",
    "wide-exact-v2": "533a298ab508047896d07849ee9c9f38158ee1e25762edf9d106464f206f76a6",
}
PACKAGES = {"sglang": "sglang", "sgl_nvidia_mega": "sgl_nvidia_mega", "sgl_deep_gemm": "deep_gemm"}
STRICT_RUNTIME = "SGLANG_ENABLE_ERGO_STRICT_RUNTIME"
GENERAL_PLUGINS = {
    "nvidia_megakernel": "sgl_nvidia_mega.plugin:register",
    "msa": "sglang_msa_mono:register_specs",
}


def runtime_env(baseline: bool) -> dict[str, str]:
    expected = {} if baseline else {STRICT_RUNTIME: "1"}
    if os.environ.get(STRICT_RUNTIME) != expected.get(STRICT_RUNTIME):
        raise RuntimeError(f"Unexpected {STRICT_RUNTIME} for this server build")
    return expected


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_and_unpack(source: Path, output: Path) -> dict:
    manifest = json.loads((source / "manifest.json").read_text())
    if not manifest["baseline"] and digest(source / "headers.tar.gz") != manifest["headers_sha256"]:
        raise ValueError("DeepGEMM header archive checksum mismatch")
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


def wheel_build(
    source: Path, work: Path, wheel_dir: Path, rust: Path, baseline: bool
) -> list[Path]:
    pip = [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    offline = ["--no-index", "--no-deps", "--no-cache-dir"]
    mega = work / "sgl-nvidia-mega"
    projects = [work / "sglang/python", mega]
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1609459200", "SGLANG_BUILD_RUST_EXTS": "none"}
    if not baseline:
        projects.append(mega / "ergo_deepgemm")
        env.update(
            DG_BUILD_HEADERS=str(source / "headers.tar.gz"),
            SGLANG_BUILD_RUST_EXTS="prebuilt",
            SGLANG_PREBUILT_RUST_ROOT=str(rust),
        )
    subprocess.run(
        [*pip, "wheel", *offline, "--no-build-isolation", "--wheel-dir", wheel_dir, *projects],
        env=env,
        check=True,
    )
    wheels = sorted(wheel_dir.glob("*.whl"))
    expected = set(PACKAGES) - ({"sgl_deep_gemm"} if baseline else set())
    if len(wheels) != len(expected) or {p.name.split("-")[0] for p in wheels} != expected:
        raise RuntimeError(f"Unexpected server wheels: {wheels}")
    runtime = work / "venv"
    venv.EnvBuilder(symlinks=True, with_pip=False).create(runtime)
    subprocess.run(
        [*pip, "--python", runtime / "bin/python3", "install", *offline, "--no-compile", *wheels],
        check=True,
    )
    return wheels


def package_files(site: Path, package: str) -> dict[str, str]:
    root = site / package
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in {package}")
        if path.is_file():
            files[path.relative_to(site).as_posix()] = digest(path)
    return files


def receipt(members: dict[str, str]) -> dict[str, int | str]:
    payload = json.dumps(members, sort_keys=True, separators=(",", ":")).encode()
    return {"files": len(members), "sha256": hashlib.sha256(payload).hexdigest()}


def check_install(site: Path, wheels: list[Path], rust: Path, baseline: bool) -> dict:
    result = {}
    for path in wheels:
        package = PACKAGES[path.name.split("-", 1)[0]]
        members: dict[str, str] = {}
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.is_dir() or not entry.filename.startswith(package + "/"):
                    continue
                name = entry.filename
                if name in members:
                    raise ValueError(f"Invalid installed file {name}")
                members[name] = hashlib.sha256(archive.read(entry)).hexdigest()
        if not members or package_files(site, package) != members:
            raise ValueError(f"Unexpected package contents for {package}")
        if package == "sglang":
            # Only the unmodified upstream control lacks the prebuilt-ABI wheel mode.
            if baseline:
                for name in RUST:
                    shutil.copy2(rust.parent / name, site / name)
                    members[name] = digest(site / name)
            if any(members.get(name) != sha for name, sha in RUST.items()):
                raise ValueError("Rust ABI dependencies do not match the pinned image")
        result[package] = receipt(members)
    return result


def check_dependencies(site: Path, paths: list[str]) -> None:
    link = site / "image-dependencies.pth"
    if set(site.glob("*.pth")) != {link} or link.is_symlink():
        raise RuntimeError("Unexpected dependency path file")
    if not paths or any(not Path(p).is_absolute() or len(p.splitlines()) != 1 for p in paths):
        raise RuntimeError("Expected absolute dependency paths")
    if link.read_bytes() != "".join(f"{p}\n" for p in paths).encode():
        raise RuntimeError("Image dependency paths changed")
    if any((site / name).exists() for name in ("sitecustomize.py", "usercustomize.py")):
        raise RuntimeError("Unexpected Python startup customization")


def build(source: Path, work: Path, output: Path, rust: Path) -> None:
    for path in (work, output):
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise FileExistsError(f"Use an empty directory: {path}")
    if (
        os.environ["SGLANG_BUILD_COMMIT"] != IMAGE_COMMIT
        or sys.version_info[:2] != (3, 12)
        or platform.machine() != "aarch64"
    ):
        raise ValueError("Unexpected base image")
    manifest = verify_and_unpack(source, work)
    baseline = manifest["baseline"]
    runtime = runtime_env(baseline)
    konly = None if baseline else digest(work / "sglang/python" / KONLY_SOURCE)
    wheels = wheel_build(source, work, output / "wheels", rust, baseline)
    site = work / "venv/lib/python3.12/site-packages"
    installed = check_install(site, wheels, rust, baseline)
    if not baseline and digest(site / KONLY_SOURCE) != konly:
        raise ValueError("Installed K-only JIT source differs from the SGLang archive")
    # A nested venv cannot inherit another venv via --system-site-packages. Add
    # dependency paths only, without processing the image's editable .pth hooks.
    image_site = Path(sysconfig.get_path("purelib"))
    deps = [image_site / "nvidia_cutlass_dsl/dsl_packages", image_site]
    if baseline:
        deps.insert(0, Path("/dg"))
    if not all(p.is_dir() and p.is_absolute() for p in deps):
        raise ValueError(f"Missing image dependencies: {deps}")
    (site / "image-dependencies.pth").write_text("".join(f"{p}\n" for p in deps))
    check_dependencies(site, list(map(str, deps)))
    metadata = {
        "source": manifest,
        "runtime_env": runtime,
        "image_sglang": IMAGE_COMMIT,
        "image_dependencies": list(map(str, deps)),
        "python": sys.version,
        "wheels": {p.name: digest(p) for p in wheels},
        "package_files": installed,
        "konly_sha256": konly,
        "rust_from_image": RUST,
        "build_script_sha256": digest(Path(__file__)),
    }
    (output / "build.json").write_text(json.dumps(metadata, indent=2) + "\n")
    archive = output / "server.tar"
    with tarfile.open(archive, "x") as tar:
        tar.add(work / "venv", "venv")
        tar.add(output / "build.json", "build.json")
        if not baseline:
            tar.add(work / "sgl-nvidia-mega/test_ergo_install.py", "test_ergo_install.py")
    (output / "server.sha256").write_text(f"{digest(archive)}  server.tar\n")


def verified_archive(directory: Path, runtime: Path) -> str:
    archive = directory / "server.tar"
    sha256 = digest(archive)
    if (directory / "server.sha256").read_text() != f"{sha256}  server.tar\n":
        raise ValueError("Server archive checksum mismatch")
    with tarfile.open(archive) as tar:
        build = tar.extractfile("build.json")
        if build is None or build.read() != (runtime / "build.json").read_bytes():
            raise ValueError("Preflight runtime differs from the server archive")
    return sha256


def verify(runtime: Path, report: Path, *, cpu_only: bool) -> None:
    data = json.loads((runtime / "build.json").read_text())
    if (
        data["build_script_sha256"] != digest(Path(__file__))
        or data["runtime_env"] != runtime_env(data["source"]["baseline"])
        or os.environ["SGLANG_BUILD_COMMIT"] != data["image_sglang"]
        or data["image_sglang"] != IMAGE_COMMIT
        or sys.version != data["python"]
        or Path(sys.prefix) != runtime / "venv"
    ):
        raise RuntimeError("Builder, image or Python environment changed")
    site = Path(sysconfig.get_path("purelib"))
    site.relative_to(runtime / "venv")
    check_dependencies(site, data["image_dependencies"])
    if any("__editable__" in entry for entry in sys.path):
        raise RuntimeError("Editable package finder in serving environment")
    for name, expected in data["package_files"].items():
        if receipt(package_files(site, name)) != expected:
            raise RuntimeError(f"Installed {name} differs from build")
    data["versions"] = {}
    for wheel in data["wheels"]:
        dist, version = wheel.split("-")[:2]
        package = importlib.metadata.distribution(dist)
        if package.version != version or package.locate_file("").resolve() != site.resolve():
            raise RuntimeError(f"Stale distribution: {dist}")
        data["versions"][dist] = package.version
    if not data["source"]["baseline"]:
        data["plugins"] = check_plugins(site)
        result = subprocess.check_output(
            [sys.executable, "-IB", runtime / "test_ergo_install.py"], text=True
        )
        data["mega_check"] = json.loads(result.splitlines()[-1])
        if data["mega_check"]["policies"] != POLICIES:
            raise RuntimeError("Wrong native DeepGEMM policy digests")
        if data["mega_check"]["prims_ts"] != PRIMS_SHA256:
            raise RuntimeError("Wrong Prims-TS kernel digest")
    data["venv"] = sys.prefix
    if cpu_only:
        data["machine"] = platform.machine()
        data["server_sha256"] = verified_archive(report.parent, runtime)
        if not data["source"]["baseline"]:
            help_text = subprocess.check_output(
                [sys.executable, "-IB", "-m", "sglang.launch_server", "--help"], timeout=180
            )
            if b"--model-path" not in help_text:
                raise RuntimeError("SGLang server CLI did not reach argument parsing")
            data["launch_help_sha256"] = hashlib.sha256(help_text).hexdigest()
        # FlashInfer needs the driver. Check resolution here, actual imports on each GPU host.
        data["package_origins"] = {}
        for name in data["package_files"]:
            spec = importlib.util.find_spec(name)
            if not spec or not spec.origin:
                raise RuntimeError(f"Missing installed package: {name}")
            path = Path(spec.origin).resolve(strict=True)
            path.relative_to(site / name)
            data["package_origins"][name] = str(path)
    else:
        check_imports(data, site)
    with report.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def check_plugins(site: Path) -> dict:
    environ = importlib.import_module("sglang.srt.environ")
    envs = environ.envs
    if (
        envs.SGLANG_ENABLE_ERGO_STRICT_RUNTIME.get() is not True
        or environ.ERGO_STRICT_RUNTIME is not True
    ):
        raise RuntimeError("SGLang was not imported in strict runtime mode")
    if envs.SGLANG_PLUGINS.is_set() or envs.SGLANG_PLATFORM.is_set():
        raise RuntimeError("Unexpected SGLang plugin selector")
    if importlib.metadata.entry_points(group="sglang.srt.platforms"):
        raise RuntimeError("Unexpected external SGLang platform plugin")
    plugins = importlib.import_module("sglang.srt.plugins")
    Path(plugins.__file__).resolve(strict=True).relative_to(site / "sglang")
    entries = importlib.metadata.entry_points(group="sglang.srt.plugins")
    available = {ep.name: ep.value for ep in entries}
    if len(entries) != len(GENERAL_PLUGINS) or available != GENERAL_PLUGINS:
        raise RuntimeError(f"Unexpected SGLang general plugin entry points: {entries}")

    # launch_server invokes the loader before argument parsing; imports alone miss this path.
    plugins.load_plugins()
    result = {
        "available": available,
        "imported": sorted(ep.module for ep in entries if ep.module in sys.modules),
        "registered": len(plugins.HookRegistry._hooks),
        "patched": len(plugins.HookRegistry._patched),
    }
    if result["imported"] or result["registered"] or result["patched"]:
        raise RuntimeError(f"Unexpected general plugin activity in strict mode: {result}")
    return result


def check_imports(data: dict, site: Path) -> None:
    modules = (
        *data["package_files"],
        "sglang.srt.models.ergo",
        "sglang.srt.layers.moe.ergo_mega_moe",
    )
    data["imports"] = {}
    for name in modules:
        path = Path(importlib.import_module(name).__file__).resolve(strict=True)
        path.relative_to(site / name.partition(".")[0])
        data["imports"][name] = str(path)
    envs = importlib.import_module("sglang.srt.environ").envs
    data["draft_options"] = {
        "fp8_nextn_moe": envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE.get(),
        "greedy_draft": envs.SGLANG_DSPARK_USE_GREEDY_DRAFT.get(),
    }
    if any(value is not False for value in data["draft_options"].values()):
        raise RuntimeError("Unexpected draft precision or sampling configuration")
    if not data["source"]["baseline"]:
        planner = importlib.import_module("sglang.srt.layers.attention.trtllm_mha_prims_ts_early")
        prims = planner.packaged_decode()
        path = Path(prims.__file__).resolve(strict=True)
        path.relative_to(site / "sgl_nvidia_mega")
        if prims.kernel_digest() != data["mega_check"]["prims_ts"]:
            raise RuntimeError("SGLang loaded a different Prims-TS implementation")
        data["imports"][prims.__name__] = str(path)


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    package = commands.add_parser("build")
    package.add_argument("source", type=Path)
    package.add_argument("work", type=Path)
    package.add_argument("output", type=Path)
    package.add_argument("--rust-root", required=True, type=Path)
    check = commands.add_parser("verify")
    check.add_argument("runtime", type=Path)
    check.add_argument("report", type=Path)
    check.add_argument("--cpu-only", action="store_true", help="Build preflight, not launch proof")
    args = parser.parse_args()
    if args.action == "build":
        build(args.source.resolve(), args.work.resolve(), args.output.resolve(), args.rust_root)
    else:
        verify(args.runtime.resolve(), args.report, cpu_only=args.cpu_only)


if __name__ == "__main__":
    main()
