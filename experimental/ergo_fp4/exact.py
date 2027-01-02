"""Refuse deployable recipes that could change the arithmetic of their official template.

Each official template is the numerical reference of the recipes built on it. exact.yaml
lists the settings a recipe may change freely and the runtime options shown to produce
bitwise-identical results. Any other difference from the template is refused.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
Json = dict[str, Any]
RULE_KEYS = {
    "values",
    "pattern",
    "keys",
    "must",
    "families",
    "roles",
    "depths",
    "dp",
    "max_rows",
    "max_chunk",
    "max_xsp",
    "requires",
    "with",
    "without",
    "evidence",
}
PREFILL_GRAPH_LIMIT = 2048


def table() -> Json:
    rules = yaml.safe_load((HERE / "exact.yaml").read_text())
    for key, entry in rules["exact"].items():
        for rule in entry if isinstance(entry, list) else [entry]:
            if not set(rule) <= RULE_KEYS or not rule.get("evidence"):
                raise ValueError(f"exact.yaml: invalid rule for {key}")
    return rules


def differences(template: Json, role: Json) -> dict[str, Any]:
    """Settings of a resolved role that differ from its template. None marks a removal."""
    out = {}
    for section in ("args", "env"):
        before, after = template[section], role[section]
        for key in sorted(before.keys() | after.keys()):
            if not key.startswith("SGLANG_SIMULATE_") and before.get(key) != after.get(key):
                out[key] = after.get(key)
    return out


def canonical(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("{"):
        try:
            return json.dumps(json.loads(value), sort_keys=True, separators=(",", ":"))
        except ValueError:
            pass
    return value


def same(value: Any, allowed: Any) -> bool:
    allowed = allowed if isinstance(allowed, list) else [allowed]
    value = canonical(value)
    return any(value == canonical(a) and type(value) is type(a) for a in allowed)


def refusal(rule: Json, name: str, family: str, value: Any, settings: Json) -> str | None:
    values = rule.get("values", "any")
    if (values == "any" and value is None) or (values != "any" and not same(value, values)):
        return "value is outside the admitted range"
    if "pattern" in rule and not re.fullmatch(rule["pattern"], str(value)):
        return "value is outside the admitted range"
    if "keys" in rule:
        try:
            options = json.loads(value) if isinstance(value, str) else value
        except ValueError:
            options = None
        if not isinstance(options, dict):
            return "expected a JSON object"
        for key in rule.get("must", []):
            if key not in options:
                return f"{key} is missing"
        for key, option in options.items():
            allowed = rule["keys"].get(key)
            if allowed is None or not (
                re.fullmatch(allowed, str(option))
                if isinstance(allowed, str)
                else same(option, allowed)
            ):
                return f"{key}={option} is outside the admitted range"
    if family not in rule.get("families", [family]):
        return f"not admitted on {family}"
    if name not in rule.get("roles", [name]):
        return f"not admitted on {name}"
    depth = settings["speculative-dspark-block-size"]
    if depth not in rule.get("depths", [depth]):
        return f"not admitted at DSpark depth {depth}"
    groups = settings.get("attn-dp-size", 1)
    if groups not in rule.get("dp", [groups]):
        return f"not admitted with {groups} attention groups"
    if settings["max-running-requests"] // groups * (depth + 1) > rule.get(
        "max_rows", float("inf")
    ):
        return f"admitted up to {rule['max_rows']} verify rows"
    if "max_chunk" in rule and name != "decode":
        if not 0 < settings.get("chunked-prefill-size", 0) <= rule["max_chunk"]:
            return f"admitted for prefill chunks up to {rule['max_chunk']} tokens"
    if "max_xsp" in rule:
        # Largest row count that row-sharded verify serves.
        grid = settings.get("cuda-graph-bs-decode") or []
        top = max(
            settings.get("cuda-graph-max-bs-decode", 0),
            settings["max-running-requests"],
            *(grid if isinstance(grid, list) else [grid]),
        )
        served = int(settings.get("SGLANG_OPT_ERGO_XSP_MAX_TOKENS") or 0)
        served = min(served or max(top * (depth + 1), 128), 512)
        if served > rule["max_xsp"]:
            return f"admitted for row-sharded verify up to {rule['max_xsp']} rows"
    for other in rule.get("with", []):
        if settings.get(other) in (None, False, "0", ""):
            return f"requires {other}"
    for other in rule.get("without", []):
        if settings.get(other) not in (None, False, "0", ""):
            return f"excludes {other}"
    for other, want in rule.get("requires", {}).items():
        if not same(settings.get(other), want):
            return f"requires {other}={want}"
    return None


def admit(rules: Json, name: str, family: str, key: str, value: Any, settings: Json) -> None:
    entry = rules["exact"].get(key)
    if entry is None:
        raise ValueError(f"{name}: {key}={value} has no evidence of bitwise identity")
    reasons = [
        refusal(rule, name, family, value, settings)
        for rule in (entry if isinstance(entry, list) else [entry])
    ]
    if all(reasons):
        raise ValueError(f"{name}: {key}={value}: {'; '.join(reasons)}")


def check_role(
    rules: Json, name: str, family: str, template: Json, role: Json, policy: str | None = None
) -> None:
    free = rules["free"]
    pattern = re.compile(free["pattern"])
    settings = {**role["args"], **role["env"]}
    changed = differences(template, role)
    if policy is not None:
        changed["deepgemm"] = settings["deepgemm"] = policy
    for key, value in changed.items():
        if (
            key in free["settings"]
            or key in free["role_settings"].get(name, [])
            or pattern.fullmatch(key)
        ):
            continue
        if key in free["choices"] and (
            same(value, free["choices"][key])
            or (value is None and key != "speculative-dspark-block-size")
        ):
            continue
        if key in free["minimum"] and type(value) is int and value >= free["minimum"][key]:
            continue
        if key in free["maximum"] and type(value) is int and 0 < value <= free["maximum"][key]:
            continue
        if (
            key in free["capacity"]
            and (key in template["env"] or template["env"].get(free.get("capacity_switch")) == "1")
            and str(value).isdigit()
            and int(value)
        ):
            continue
        admit(rules, name, family, key, value, settings)
    args = role["args"]
    if name != "decode" and not args.get("disable-prefill-cuda-graph"):
        if args.get("cuda-graph-backend-prefill") != "breakable":
            raise ValueError(f"{name}: prefill graphs need the breakable backend")
        buckets = args.get("cuda-graph-bs-prefill") or []
        limit = max([args.get("cuda-graph-max-bs-prefill", 0), *buckets])
        if not 0 < limit < PREFILL_GRAPH_LIMIT:
            # From 2048 tokens a stock graph would replace the sequence-parallel path.
            admit(rules, name, family, "prefill-graphs-over-2047", limit, settings)


def check_point(config: Json, templates: dict[str, tuple[str, Json]]) -> None:
    """`templates` maps each role to its template name and unmodified configuration."""
    rules = table()
    official = config["official"]
    policies = official.get("ergo_deepgemm") or {}
    seen = set()
    for name, role in official["roles"].items():
        template, stock = templates[name]
        family = rules["families"].get(template)
        if family is None:
            raise ValueError(f"{name}: template {template} is not admitted")
        seen.add(family)
        shared = official.get("environment") or {}
        if shared != (stock.get("environment") or {}):
            raise ValueError(f"{name}: the shared environment differs from template {template}")
        policy = policies.get(name, {}).get("name")
        check_role(rules, name, family, stock["roles"]["agg"], role, policy)
        variant = (official.get("ergo_fleet") or {}).get("variant")
        if variant:
            check_role(rules, name, family, stock["roles"]["agg"], variant, policy)
    if len(seen) > 1:
        raise ValueError("all roles must use one template family")
