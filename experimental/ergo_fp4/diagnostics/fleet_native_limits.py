import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from native_limits import MARK, summarize

Json = dict[str, Any]
LOG = "SGLANG_LOG_ERGO_NATIVE_LIMITS"
LIMIT = "SGLANG_MAX_NEW_TOKENS_LIMIT"
ADMISSION = re.compile(
    rb"(?: DP(\d+))? TP(\d+) EP(\d+) PID\d+\] Capping max_new_tokens of request (\S+) "
    rb"to SGLANG_MAX_NEW_TOKENS_LIMIT=131072 \(requested: 262144\)\."
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def inventory(run: Path) -> tuple[Json, Json]:
    quality = json.loads((run / "quality/quality.json").read_bytes())

    def verified(name: str) -> Json:
        raw = (run / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == quality["files_sha256"][name], "receipt changed")
        return json.loads(raw)

    mode = verified("server-mode.json")
    layout = verified("layout.json")
    gpqa = verified("quality/eval/gpqa_report.json")
    require(
        mode["mode"] == quality["mode"] == "native"
        and mode["slurm_job_id"] == quality["job_id"]
        and mode["config_sha256"] == quality["config_sha256"]
        and mode["servers"] == len(layout["servers"])
        and mode["launch_verified"] is True
        and mode["simulation"] == {}
        and quality["gpqa_required"] is True
        and gpqa["status"] == "ok"
        and gpqa["n_eff"] == quality["gpqa_diamond"]["n"] == 396
        and gpqa["gen_kwargs"]["max_tokens"] == 262144
        and quality["server_max_new_tokens_limit"] == "131072",
        "expected a complete Native Ergo GPQA run",
    )
    fleet = quality["fleet"]
    require(set(fleet) in ({"agg"}, {"prefill", "decode"}), "unsupported fleet")
    workers = {f"{role}{i}" for role, spec in fleet.items() for i in range(spec["workers"])}
    require(
        workers == {w["name"] for w in layout["workers"]}
        and len(workers) == mode["workers"] == len(layout["workers"]),
        "worker inventory mismatch",
    )
    return quality, layout


def check_rank(run: Path, quality: Json, worker: Json, local: int) -> str | None:
    rank = worker["first"] + local
    prefix = f"server-rank{rank}"
    spec = json.loads((run / f"{prefix}.json").read_bytes())
    started = json.loads((run / f"{prefix}.started.json").read_bytes())
    flag = spec["env"].get(LOG)
    require(
        spec["worker"] == worker["name"]
        and spec["role"] == worker["role"]
        and spec["rank"] == local
        and spec["global_rank"] == started["global_rank"] == rank
        and spec["hostname"] == started["hostname"] == worker["nodes"][local]
        and spec["slurm_job_id"] == started["slurm_job_id"] == quality["job_id"]
        and spec["config_sha256"] == started["config_sha256"] == quality["config_sha256"]
        and spec["mode"] == started["mode"] == "native"
        and started["simulation"] == {}
        and started["argv_verified"] is True
        and spec["env"][LIMIT] == "131072"
        and started["native_limits"] == {LOG: flag, LIMIT: "131072"},
        "Native rank evidence mismatch",
    )
    return flag


def audit(run: Path) -> Json:
    quality, layout = inventory(run)
    fleet = quality["fleet"]
    logs: dict[str, str] = {}
    controls = set()
    lanes = defaultdict(list)
    heads: dict[str, list[bytes]] = {}
    handoffs: list[bytes] = []
    for worker in layout["workers"]:
        name, role = worker["name"], worker["role"]
        width = len(worker["nodes"])
        require(
            name == f"{role}{worker['idx']}"
            and worker["first"] == len(logs)
            and width in (2, 4)
            and 4 * width == fleet[role]["tp"],
            "unsupported worker shape",
        )
        for local in range(width):
            controls.add(check_rank(run, quality, worker, local))
            is_lead = not local and name in ("agg0", "decode0")
            log = "server.log" if is_lead else f"server-rank{worker['first'] + local}.log"
            data = (run / log).read_bytes()
            logs[log] = hashlib.sha256(data).hexdigest()
            hits = ADMISSION.findall(data)
            require(len(hits) == data.count(b"Capping max_new_tokens"), "unexpected admission")
            for dp, tp, ep, rid in hits:
                lane = int(tp)
                require(
                    role != "prefill"
                    and tp == ep
                    and lane // 4 == local
                    and dp == (str(lane // 8).encode() if width == 4 else b""),
                    "misplaced admission",
                )
                lanes[rid].append((name, lane // 8, lane % 8))
            markers = [line for line in data.splitlines(keepends=True) if MARK.search(line)]
            if local:
                require(not markers, "marker outside worker head")
            elif role == "prefill":
                require(
                    all(m.rstrip().endswith(b" completion_tokens=1") for m in markers),
                    "expected one-token prefill handoffs",
                )
                handoffs.extend(markers)
            else:
                heads[name] = markers

    require(
        len(logs) == len(layout["servers"])
        and set(logs) == {path.name for path in run.glob("server*.log")},
        "server log inventory mismatch",
    )
    require(len(controls) == 1 and controls <= {None, "0", "1"}, "inconsistent logging controls")
    require(len(lanes) == 396, "incomplete GPQA admissions")
    admissions: Counter[str] = Counter()
    for group in lanes.values():
        name, dp, _ = group[0]
        # An EP16 decoder has two attention groups. Only one TP8 group admits each request.
        require(sorted(group) == [(name, dp, i) for i in range(8)], "inconsistent TP admissions")
        admissions[name] += 1

    answers = {name: summarize(lines, admissions[name]) for name, lines in heads.items()}
    prefill = summarize(handoffs, 396 if "prefill" in fleet else 0)
    counts: Counter[str] = Counter()
    for report in answers.values():
        counts.update(report["counts"])
    ok = (
        controls == {"1"}
        and prefill["consistent"]
        and all(a["consistent"] for a in answers.values())
    )
    return {
        "job_id": quality["job_id"],
        "diagnostic_consistent": ok,
        "logging_enabled": controls == {"1"},
        "answer_counts": dict(counts),
        "answer_markers": answers,
        "prefill_markers": prefill,
        "logs_sha256": logs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check optional Native GPQA markers across a fleet."
    )
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.run)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"invalid fleet evidence: {exc}")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["diagnostic_consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
