from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

MODEL = "Amazon-FMR/Ergo"


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def publish(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    tmp.write_text(json.dumps({"utc": utc(), **data}, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def router_argv(reference: dict[str, Any], layout: dict[str, Any]) -> list[str]:
    """Prefill workers first. The router reads each worker's role from /server_info."""
    urls = [f"http://{w['ips'][0]}:{w['port']}" for w in layout["workers"]]
    return [*reference["router_argv"], "--worker-urls", *urls]


def serves_model(url: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=5) as response:
            models = json.loads(response.read()).get("data", [])
    except (OSError, ValueError, AttributeError):
        return False
    return any(isinstance(m, dict) and m.get("id") == MODEL for m in models)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    run = parser.parse_args().run_dir
    reference = json.loads((run / "reference.json").read_text())
    layout = json.loads((run / "layout.json").read_text())
    workers = [run / w["name"] for w in layout["workers"]]
    signals: list[int] = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda n, f: signals.append(n))

    def stopping() -> bool:
        return bool(signals) or any(
            (d / "server.stop").exists() or not (d / "server.ready").is_file() for d in workers
        )

    if stopping():
        raise RuntimeError("workers are not ready")
    argv = router_argv(reference, layout)
    publish(run / "router.json", dict(argv=argv, pid=os.getpid()))
    with (run / "router.log").open("xb") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    result: dict[str, Any] = dict(router_pid=proc.pid, ready_utc=None)
    url = f"http://127.0.0.1:{layout['router']['port']}/v1/models"
    try:
        while not stopping():
            if proc.poll() is not None:
                raise RuntimeError(f"router exited rc={proc.returncode}")
            if result["ready_utc"] is None and serves_model(url):
                result["ready_utc"] = utc()
                publish(run / "router.ready", result)
            time.sleep(2)
    finally:
        for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
            if proc.poll() is not None:
                break
            os.killpg(proc.pid, sig)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass
        result.update(returncode=proc.wait(timeout=5), signals=signals)
        publish(run / "router.exit.json", result)


if __name__ == "__main__":
    main()
