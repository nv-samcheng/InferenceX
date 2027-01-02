from __future__ import annotations

import argparse
import hashlib
import os
import platform
import subprocess
import zipfile
from pathlib import Path

UV_URL = (
    "https://files.pythonhosted.org/packages/c0/6d/"
    "7b67b9def9b7f3fa40141c2fba461f33e88d3c55f0be90e55c77386b201d/"
    "uv-0.14.0-py3-none-manylinux_2_28_aarch64.whl"
)
UV_HASH = "48006965143d897c13ea391911db5611305bddbfb87cd3703ee5ffe72515a471"
PYTHON = "3.11.18"


def build(output: Path, requirements: Path) -> None:
    if platform.machine() != "aarch64" or platform.system() != "Linux":
        raise RuntimeError("Build on an ARM64 Linux host.")
    output.mkdir(mode=0o700, parents=True)
    variables = {
        "HOME": "home",
        "TMPDIR": "tmp",
        "UV_CACHE_DIR": "uv-cache",
        "UV_PYTHON_INSTALL_DIR": "python",
        "UV_PYTHON_BIN_DIR": "pythonbin",
    }
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "UV_HTTP_TIMEOUT": "120",
        "UV_HTTP_RETRIES": "3",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name, dirname in variables.items():
        (output / dirname).mkdir()
        env[name] = str(output / dirname)

    def run(*argv: str, capture: bool = False) -> bytes:
        proc = subprocess.run(
            argv, cwd=output, env=env, check=True, stdout=subprocess.PIPE if capture else None
        )
        return proc.stdout or b""

    run("curl", "-fSsL", "--retry", "3", UV_URL, "-o", "uv.whl")
    wheel = output / "uv.whl"
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != UV_HASH:
        raise RuntimeError("unexpected uv wheel digest")
    with zipfile.ZipFile(wheel) as z:
        (binary,) = [f for f in z.namelist() if f.endswith("/scripts/uv")]
        uv = output / "uv"
        uv.write_bytes(z.read(binary))
        uv.chmod(0o700)
    run("./uv", "--version")
    run("./uv", "python", "install", "--no-config", PYTHON)
    run(
        "./uv",
        "venv",
        "--no-config",
        "--relocatable",
        "--managed-python",
        "--python",
        PYTHON,
        "venv",
    )
    frozen = Path(__file__).with_name("requirements-client.txt").resolve()
    run(
        "./uv",
        "pip",
        "install",
        "--no-config",
        "--index-url",
        "https://pypi.org/simple",
        "--link-mode=copy",
        "--python",
        "venv/bin/python",
        "-r",
        str(requirements),
        "-r",
        str(frozen),
    )
    run("./uv", "pip", "check", "--python", "venv/bin/python")
    installed = run("./uv", "pip", "freeze", "--python", "venv/bin/python", capture=True)
    (output / "installed.txt").write_bytes(installed)
    if installed != frozen.read_bytes():
        raise RuntimeError("client packages differ from requirements-client.txt")
    run("venv/bin/agentx", "profile", "--help", capture=True)
    run("venv/bin/aiperf", "profile", "--help", capture=True)
    run(
        "tar",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=.cache",
        "--exclude=.lock",
        "--exclude=venv/bin/python",
        "--exclude=.temp",
        "-cf",
        "runtime.tar",
        "venv",
        f"python/cpython-{PYTHON}-linux-aarch64-gnu",
        "installed.txt",
    )
    manifest = run("sha256sum", "runtime.tar", "installed.txt", capture=True)
    (output / "runtime.sha256").write_bytes(manifest)
    print(manifest.decode(), end="")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="New client directory")
    parser.add_argument("requirements", type=Path, help="Ergo constraints: requirements-agentx.txt")
    args = parser.parse_args()
    build(args.output.absolute(), args.requirements.resolve(strict=True))
