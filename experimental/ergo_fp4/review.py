from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml

from infx.srt_slurm.synthetic_acceptance import SGLANG_VARIABLES
from infx.srt_slurm.variants import deep_merge
from prepare_release import ROOT, git, prepare
from render import GRID, check, resolve_point
from server import check_fingerprint

E2E = ROOT / "inferencex-e2e"
MATRIX = E2E / "configs/ergo-fp4-runtime-review.yaml"
RECIPES = E2E / "benchmarks/multi_node/srt-slurm-recipes"
TARGETS = {
    "fleetc14pausepool": 1,
    "fleetc17slackpool": 4,
    "fleetc42midtail": 8,
    "tp8c25gatepause": 16,
    "fleetc190widepd": 32,
    "fleetc196pd": 64,
}
Json = dict[str, Any]


def validate_row(master: Json, row: Json, recipe: Json, cfg: Json) -> None:
    """Require the SRT view and standalone deployment to describe the same workers."""
    check_fingerprint(cfg)
    env = cfg["client_env"]
    for key in ("model", "model-prefix", "precision", "framework", "image"):
        check(master[key] == env[key.upper().replace("-", "_")], f"mismatched {key}")
    check(master["disagg"] == (env["DISAGG"] == "true"), "disaggregation mismatch")
    check(row["conc-list"] == [int(env["CONC"])], "client concurrency mismatch")
    check(row["spec-decoding"] == env["SPEC_DECODING"], "draft model mismatch")
    check(row["kv-offloading"] == env["KV_OFFLOADING"], "offloading mismatch")
    check(
        row["kv-offload-backend"]["name"] == env["KV_OFFLOAD_BACKEND"],
        "KV backend mismatch",
    )
    expected = copy.deepcopy(cfg["official"])
    # The standalone fleet supplies its own frontend. SRT requires a router for multiple workers.
    if "ergo_fleet" in expected:
        expected["frontend"]["type"] = "sglang-router"
    counts = expected.pop("ergo_fleet", {}).get("workers", {"agg": 1})
    expected.pop("ergo_deepgemm", None)
    gpus = 0
    for role, server in expected["roles"].items():
        # SRT counts all hosts per role. Fleet placement counts hosts per worker.
        server["nodes"] *= counts[role]
        for key in SGLANG_VARIABLES:
            del server["env"][key]
        worker = row["worker" if role == "agg" else role]
        args = server["args"]
        tp = args["tensor-parallel-size"]
        check(
            worker["num-worker"] == counts[role]
            and worker["tp"] == worker["gpus-per-worker"] == tp
            and worker["ep"] == args["expert-parallel-size"]
            and worker["dp-attn"] == (args.get("attn-dp-size", 1) > 1),
            f"{role} topology mismatch",
        )
        gpus += tp * counts[role]
    check(gpus == cfg["physical_gpus"], "serving GPU mismatch")
    check(recipe == expected, "SRT settings differ from the standalone deployment")


def review(revision: str) -> dict[str, Json]:
    configs = {}
    for master in yaml.safe_load(MATRIX.read_text()).values():
        directory = RECIPES / master["srt-recipe-dir"]
        for group in master["scenarios"]["agentic-coding"]:
            for row in group["search-space"]:
                filename, selector = row["srt-recipe"].split(":")
                point = selector.removeprefix("override_")
                check(
                    point in TARGETS and point not in configs,
                    f"unexpected point {point}",
                )
                data = yaml.safe_load((directory / filename).read_text())
                recipe = deep_merge(data["base"], data[selector])
                cfg = resolve_point(E2E, point, revision)
                validate_row(master, row, recipe, cfg)
                configs[point] = cfg
    check({TARGETS[p] for p in configs} == GRID, "incomplete MI355X target coverage")
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect or package the six Amazon Ergo profiles."
    )
    parser.add_argument(
        "output", type=Path, help="New directory outside the repository"
    )
    parser.add_argument(
        "--prepare",
        nargs=3,
        type=Path,
        metavar=("SERVER_BUNDLE", "CLIENT_SHA256", "WEKA_SHA256"),
        help="Package the timed and native deployments for each selected point",
    )
    parser.add_argument(
        "--target", choices=sorted(GRID), type=int, help="MI355X reference concurrency"
    )
    args = parser.parse_args()
    dest = args.output.resolve()
    check(not dest.is_relative_to(ROOT), "write outside the checkout")
    configs = review(git("rev-parse", "HEAD"))
    dest.mkdir(parents=True)
    for point, cfg in configs.items():
        target = TARGETS[point]
        if args.target is not None and args.target != target:
            continue
        if args.prepare:
            for mode in ("agentx", "native"):
                prepare(point, mode, *args.prepare, dest)
        else:
            (dest / f"{point}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(
            f"MI{target} {point} C{cfg['client_env']['CONC']} {cfg['physical_gpus']} GPUs "
            f"{cfg['nodes']} hosts AL {cfg['golden_acceptance_length']}"
        )


if __name__ == "__main__":
    main()
