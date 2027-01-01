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


# Image dependency sgl-deep-gemm 0.2.9 with the Ergo JIT patches.
DG_HEADER = Path("include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")
DG_STOCK = "c4da0235ef0ccb52b68a1560cb0ddc2a6ed9b30510a8f99d614740c0bf85863e"
DG_TUNED = "c4080d7444129a73eeac1107185ac2ec0bcd46d80a1a383c164cf48df3687a8d"
DG_EP8_TUNED = "910ff484de8db08a79d86ee9c7bfb095dde655919004127fb0dbe5b01dbddf53"


def split_header(original: bytes) -> bytes:
    """Target the C64 TP8 E256 broadcast specialization at 17 to 64 rows per rank."""
    if hashlib.sha256(original).hexdigest() != DG_STOCK:
        raise ValueError("DeepGEMM source mismatch")
    code = original.decode()
    start = code.index("    constexpr uint32_t kNumDispatchRegisters =")
    end = code.index("    DG_STATIC_ASSERT(kNumDispatchRegisters", start)
    # Physical image target SM103 can use the family SM100 instruction set.
    guard = """    // Private C64 policy. The eight-chunk path uses the original grid barrier.
    constexpr bool kErgoTP8 =
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
        kSmallMFlags == 3u and kUseReLU2 and kUseSimtPull and kBroadcastY and
        kMmaKind == MmaKind::MXFP8FP4 and kPerExpertPostNormWeight and
        not kUseFp8Combine and not kUseXScales and kNumSMs == 150 and kNumTopk == 8 and
        kNumExperts == 256 and kNumSharedExperts == 0 and kHidden == 8192 and
        kIntermediateHidden == 4096 and kNumMaxTokensPerRank == 3840 and kNumRanks == 8 and
        kNumDispatchThreads == 128 and kNumNonEpilogueThreads == 128 and
        kNumEpilogueThreads == 256 and BLOCK_M == 64 and
        BLOCK_N == 128 and BLOCK_K == 128;
#else
        false;
#endif
    using ErgoHint = cute::TMA::CacheHintSm100;
    constexpr uint64_t kErgoInputScale = static_cast<uint64_t>(
        kErgoTP8 and BLOCK_M == 64 ? ErgoHint::EVICT_LAST : ErgoHint::EVICT_NORMAL);
"""
    budgets = code[start:end]
    for group, nregs in (("Dispatch", 112), ("Epilogue", 176)):
        key = f"kNum{group}Registers = "
        budgets = budgets.replace(key, key + f"kErgoTP8 ? {nregs} :\n        ")
    reset = f"#line {code[:end].count(chr(10)) + 1}\n"
    code = code[:start] + budgets + reset + code[end:]
    sync = "    constexpr bool kSmallMLastArriver = (kSmallMFlags & 2u) != 0;"
    pos = code.index(sync)
    assert code.count(sync) == 1
    reset = f"#line {code[:pos].count(chr(10)) + 1}\n"
    # Preserve the mailbox path. The shape guard and the server-side build
    # switch restrict this change to an explicitly selected larger-row recipe.
    code = code[:pos] + guard + reset + sync[:-1] + " and not kErgoTP8;" + code[pos+len(sync):]
    call = "tma::copy<SF_BLOCK_M, 1, 0>"
    pos = code.rindex(call + "(")
    code = code[:pos] + code[pos:].replace(call, call[:-1] + ", uint32_t, false, kErgoInputScale>", 1)
    result = code.encode()
    if hashlib.sha256(result).hexdigest() != DG_TUNED:
        raise ValueError("Unexpected DeepGEMM output")
    return result


def split_ep8_header(original: bytes) -> bytes:
    """Select registers and TMA hints by tile height for the replicated TP8 E320 BM16 mailbox."""
    if hashlib.sha256(original).hexdigest() != DG_STOCK:
        raise ValueError("DeepGEMM source mismatch")
    code = original.decode()
    start = code.index("    constexpr uint32_t kNumDispatchRegisters =")
    end = code.index("    DG_STATIC_ASSERT(kNumDispatchRegisters", start)
    # Physical image target SM103 can use the family SM100 instruction set.
    guard = """    constexpr bool kErgoTP8 =
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
        kSmallMFlags == 19u and kUseReLU2 and kUseSimtPull and kBroadcastY and
        kMmaKind == MmaKind::MXFP8FP4 and kPerExpertPostNormWeight and
        not kUseFp8Combine and not kUseXScales and kNumSMs == 150 and kNumTopk == 8 and
        kNumExperts == 320 and kNumSharedExperts == 0 and kHidden == 8192 and
        kIntermediateHidden == 4096 and kNumMaxTokensPerRank == 3840 and kNumRanks == 8 and
        kNumDispatchThreads == 128 and kNumNonEpilogueThreads == 128 and
        kNumEpilogueThreads == 256 and BLOCK_M == 16 and
        BLOCK_N == 128 and BLOCK_K == 128;
#else
        false;
#endif
    using ErgoHint = cute::TMA::CacheHintSm100;
    constexpr uint64_t kErgoWeight = static_cast<uint64_t>(
        kErgoTP8 ? ErgoHint::EVICT_FIRST : ErgoHint::EVICT_NORMAL);
"""
    budgets = code[start:end]
    for group, nregs in (("Dispatch", 112), ("Epilogue", 176)):
        key = f"kNum{group}Registers = "
        budgets = budgets.replace(key, key + f"kErgoTP8 ? {nregs} :\n        ")
    reset = f"#line {code[:end].count(chr(10)) + 1}\n"
    code = code[:start] + guard + budgets + reset + code[end:]
    # Earlier calls can handle shared, dense or non-SIMT paths. Only the final
    # copies target the routed matrix and the weight scale factors.
    for call, args in (
        ("tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4>", "kErgoWeight"),
        ("tma::copy<BLOCK_N, 1, 0>", "uint32_t, false, kErgoWeight"),
    ):
        pos = code.rindex(call + "(")
        code = code[:pos] + code[pos:].replace(call, call[:-1] + ", " + args + ">", 1)
    result = code.encode()
    if hashlib.sha256(result).hexdigest() != DG_EP8_TUNED:
        raise ValueError("Unexpected DeepGEMM output")
    return result


def checked_copy(source: str, target: str) -> str:
    """Check each copied dependency against its member in the pinned image."""
    expected = digest(Path(source))
    path = shutil.copy2(source, target)
    if digest(Path(path)) != expected:
        raise RuntimeError("DeepGEMM dependency copy mismatch")
    return path


def prepare_grid_combine(
    output: Path, source: Path = Path("/dg/deep_gemm"), *, ep8: bool = False
) -> dict[str, str]:
    """Use a private image copy for this invocation. No cached code is shared."""
    transform = split_ep8_header if ep8 else split_header
    tuned = DG_EP8_TUNED if ep8 else DG_TUNED
    code = transform((source / DG_HEADER).read_bytes())
    target = output / "dg" / "deep_gemm"
    shutil.copytree(source, target, copy_function=checked_copy)
    (target / DG_HEADER).write_bytes(code)
    if digest(source / DG_HEADER) != DG_STOCK or digest(target / DG_HEADER) != tuned:
        raise RuntimeError("DeepGEMM header verification failed")
    return dict(header=str(DG_HEADER), original=DG_STOCK, installed=tuned)


def split_mode(config: Path | None) -> str | None:
    if config is None:
        return None
    env = json.loads(config.read_bytes())["official"]["roles"]["agg"]["env"]
    grid = env.get("ERGO_DG_GRID_COMBINE", "0")
    ep8 = env.get("ERGO_DG_SPLIT_HINTS", "0")
    if grid not in ("0", "1") or ep8 not in ("0", "1"):
        raise ValueError("DeepGEMM flags must be 0 or 1")
    if grid == ep8:
        if grid == "1":
            raise ValueError("Conflicting DeepGEMM flags")
        return None
    if ep8 == "1" and (
        env.get("SGLANG_OPT_ERGO_EP8_REPLICAS") != "8"
        or env.get("SGLANG_OPT_ERGO_EP8_REPLICAS_XOR") != "1"
    ):
        raise ValueError("Incompatible EP8 replica settings")
    if (
        env.get("SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M") != "19"
        or env.get("SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK") != "3840"
    ):
        raise ValueError("Incompatible Ergo MegaMoE settings")
    return "split_hints" if ep8 == "1" else "grid_combine"


def split_enabled(config: Path | None) -> bool:
    return split_mode(config) is not None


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


def main() -> None:
    # Wheel ZIP entries include permissions of generated files.
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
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
    stream = split_mode(args.config)
    if stream:
        if "SGLANG_DG_CACHE_DIR" in os.environ:
            raise ValueError("Unexpected DeepGEMM cache override")
        header = prepare_grid_combine(output, ep8=stream == "split_hints")
        cache = str(output / "cache" / "deep_gemm")
        updates.update(
            PYTHONPATH=f"{site}:{output / 'dg'}",
            DG_JIT_CACHE_DIR=cache,
        )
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
    if stream:
        imported = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-c",
                "import torch\nimport deep_gemm as dg\nprint(dg.__file__)",
            ],
            env={**os.environ, **updates},
            text=True,
        ).splitlines()[-1]
        if Path(imported).resolve(strict=True).parent != output / "dg" / "deep_gemm":
            raise RuntimeError("DeepGEMM resolved outside private build")
        receipt[stream] = dict(
            header,
            module=imported,
            cache=cache,
            pythonpath=updates["PYTHONPATH"],
            cache_root=updates["SGLANG_CACHE_DIR"],
        )
    (output / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (output / "env.sh").write_text(
        "".join(f"export {key}={shlex.quote(value)}\n" for key, value in updates.items())
    )


if __name__ == "__main__":
    main()
