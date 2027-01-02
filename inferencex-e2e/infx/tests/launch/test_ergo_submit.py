import hashlib
import json
import sys
from pathlib import Path

import pytest

from infx.launch.__main__ import main


def arm_files(revision, runtime, *, stock):
    builder = "print('build')\n"
    source = {"InferenceX": revision, "baseline": stock}
    packages = {"sglang": "sglang", "sgl_nvidia_mega": "sgl_nvidia_mega"}
    if not stock:
        packages["sgl_deep_gemm"] = "deep_gemm"
    build = {
        "source": source,
        "runtime_env": runtime,
        "build_script_sha256": hashlib.sha256(builder.encode()).hexdigest(),
        "wheels": {f"{dist}-1.0-py3-none-any.whl": "1" * 64 for dist in packages},
        "package_files": {p: {"files": 1, "sha256": "2" * 64} for p in packages.values()},
    }
    cpu = {
        **build,
        "machine": "aarch64",
        "server_sha256": "3" * 64,
        "venv": "/work/venv",
        "versions": dict.fromkeys(packages, "1.0"),
        "package_origins": {
            p: f"/work/venv/lib/python3.12/site-packages/{p}/__init__.py" for p in packages.values()
        },
    }
    if not stock:
        cpu["launch_help_sha256"] = "4" * 64
        cpu["mega_check"] = {
            "native": "/work/venv/lib/python3.12/site-packages/deep_gemm/_C.so",
            "native_sha256": "5" * 64,
            "policies": dict.fromkeys(["stock", "tp8-tuned", "wide-exact-v2"], "6" * 64),
            "prims_ts": "7" * 64,
        }
        cpu["plugins"] = {
            "available": {
                "nvidia_megakernel": "sgl_nvidia_mega.plugin:register",
                "msa": "sglang_msa_mono:register_specs",
            },
            "imported": [],
            "registered": 0,
            "patched": 0,
        }
    return {
        "build_server.py": builder,
        "server-source/manifest.json": json.dumps(source),
        "build.json": json.dumps(build),
        "server.sha256": f"{cpu['server_sha256']}  server.tar\n",
        "preflight.json": json.dumps(cpu),
    }


def sealed(
    root: Path,
    *,
    lease="owner:",
    dedicated=True,
    nodes=3,
    mode="native",
    minimum=3000,
    stock=False,
    preflight=True,
    changes=None,
) -> list[str]:
    key = "tp8c8baselinequality" if stock else "fleetc8examplequality"
    release = root / "scripts/g2" / key
    (release / "reference").mkdir(parents=True)
    (release / "server-source").mkdir()
    revision = "a" * 40
    runtime = {} if stock else {"SGLANG_ENABLE_ERGO_STRICT_RUNTIME": "1"}
    config = {
        "key": key,
        "infx_revision": revision,
        "physical_gpus": 8,
        "nodes": nodes,
        "dedicated_client": dedicated,
        "ergo_mode": mode,
        "ergo_build": 1,
    }
    files = {
        "site.sh": f"export R={root}\nexport LEASE_PREFIX={lease}\n"
        "export JOB_PREFIX=trial\nexport EXPECTED_ACCOUNT=example\n",
        "batch.sh": "exit 0\n",
        "stage.sh": "exit 0\n",
        "check_env.sh": "exit 0\n",
        "launch-plan.json": json.dumps(
            {"mode": mode, "minimum_seconds_after_ready": minimum, "runtime_env": runtime}
        ),
        f"reference/{key}.json": json.dumps(config),
        **arm_files(revision, runtime, stock=stock),
    }
    if not preflight:
        del files["preflight.json"]
    if changes:
        files["preflight.json"] = json.dumps(json.loads(files["preflight.json"]) | changes)
    manifest = release / "SHA256SUMS"
    with manifest.open("w") as sums:
        for name, data in files.items():
            (release / name).write_text(data)
            sums.write(f"{hashlib.sha256(data.encode()).hexdigest()}  {name}\n")
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return ["submit-ergo", str(release), "--pin", pin, "--time-limit", "02:00:00", "--qos", "short"]


def test_leased_request_reserves_the_dedicated_client_and_preserves_manager_failure(
    tmp_path, capfd
):
    argv = sealed(tmp_path)
    assert main([*argv, "--plan"]) == 0
    plan = json.loads(capfd.readouterr().out)
    record = "import json,sys; print(json.dumps(sys.argv[1:])); sys.exit(3)"
    assert main([*argv, "--lease", sys.executable, "-c", record]) == 3
    args = json.loads(capfd.readouterr().out)
    assert args[:5] == [
        "--job-name",
        "trial-fleetc8examplequality-g2",
        "--partition",
        "batch",
        "--submit-argv-json",
    ]
    submission = json.loads(args[5])
    assert submission == plan["submit_argv"]
    assert {"--nodes=3", "--segment=3", "--gres=gpu:4", "--exclusive"} <= set(submission)
    assert not any(a.startswith("--job-name") for a in submission)
    assert (
        submission[-1] == f"--wrap=exec bash {argv[1]}/batch.sh fleetc8examplequality g2 {argv[3]}"
    )


def test_unleased_colocated_submission_uses_only_serving_nodes(tmp_path, monkeypatch, capfd):
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    sbatch.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    argv = sealed(tmp_path, lease="none", dedicated=False, nodes=2, stock=True)
    assert main([*argv, "--exclude", "host07", "--submit"]) == 0
    assert {
        "--nodes=2",
        "--segment=2",
        "--exclude=host07",
        "--job-name=trial-tp8c8baselinequality-g2",
    } <= set(capfd.readouterr().out.splitlines())


@pytest.mark.parametrize("direct", [True, False])
def test_offline_plan_cannot_reserve_gpus(tmp_path, monkeypatch, capsys, direct):
    monkeypatch.setenv("PATH", str(tmp_path))
    argv = sealed(tmp_path, lease="none" if direct else "owner:", preflight=False)
    assert main([*argv, "--plan"]) == 0
    assert "submission is disabled" in capsys.readouterr().err
    action = ["--submit"] if direct else ["--lease", "must-not-call"]
    assert main([*argv, *action]) == 1
    assert "preflight.json" in capsys.readouterr().err
    (Path(argv[1]) / "preflight.json").write_text("{}")
    assert main([*argv, *action]) == 1
    assert "unsealed" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"server_sha256": "9" * 64}, "server archive"),
        ({"runtime_env": {}}, "build.json"),
        ({"package_origins": {}}, "package inventory"),
        ({"mega_check": None}, "DeepGEMM"),
        ({"plugins": {}}, "strict plugin"),
        ({"launch_help_sha256": None}, "cold server CLI"),
    ],
)
def test_sealed_receipt_must_match_deployment(tmp_path, capsys, changes, error):
    argv = sealed(tmp_path, changes=changes)
    assert main([*argv, "--lease", "must-not-call"]) == 1
    assert error in capsys.readouterr().err


def test_insufficient_wall_time_rejected_before_leasing(tmp_path, capsys):
    argv = sealed(tmp_path, minimum=7100)
    assert main([*argv, "--lease", "must-not-call"]) == 1
    assert "startup" in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["modified", "client", "mode", "lease"])
def test_rejects_inconsistent_or_unleased_request_before_submission(
    tmp_path, monkeypatch, capsys, fault
):
    monkeypatch.setenv("PATH", str(tmp_path))
    argv = sealed(
        tmp_path,
        nodes=2 if fault == "client" else 3,
        mode="agentx" if fault == "mode" else "native",
    )
    if fault == "modified":
        (Path(argv[1]) / "batch.sh").write_text("exit 9\n")
    assert main([*argv, "--submit" if fault == "lease" else "--plan"]) == 1
    detail = {"modified": "checksum", "client": "placement", "mode": "mode", "lease": "unleased"}
    assert detail[fault] in capsys.readouterr().err
