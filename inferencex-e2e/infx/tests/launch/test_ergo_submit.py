import hashlib
import json
import sys
from pathlib import Path

import pytest

from infx.launch.__main__ import main


def sealed(
    root: Path, *, lease="owner:", dedicated=True, nodes=3, mode="native", minimum=3000
) -> list[str]:
    key = "fleetc8examplequality"
    release = root / "scripts/g2" / key
    (release / "reference").mkdir(parents=True)
    config = {
        "key": key,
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
        "launch-plan.json": json.dumps({"mode": mode, "minimum_seconds_after_ready": minimum}),
        f"reference/{key}.json": json.dumps(config),
    }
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
    assert {"--nodes=3", "--segment=3", "--gres=gpu:4"} <= set(submission)
    assert not any(a.startswith("--job-name") for a in submission)
    assert (
        submission[-1] == f"--wrap=exec bash {argv[1]}/batch.sh fleetc8examplequality g2 {argv[3]}"
    )


def test_unleased_colocated_submission_uses_only_serving_nodes(tmp_path, monkeypatch, capfd):
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    sbatch.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    argv = sealed(tmp_path, lease="none", dedicated=False, nodes=2)
    assert main([*argv, "--exclude", "host07", "--submit"]) == 0
    assert {
        "--nodes=2",
        "--segment=2",
        "--exclude=host07",
        "--job-name=trial-fleetc8examplequality-g2",
    } <= set(capfd.readouterr().out.splitlines())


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
