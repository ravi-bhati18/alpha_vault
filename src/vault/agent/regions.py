"""Region playbooks: research rules that hold for one region, read from knowledge/regions/<REGION>.yaml.

The first one is ASI / Delay 1 (the community workshop guide "Getting Started with ASI/D1 Power Pool"). A
playbook changes five things for its region, and nothing anywhere else:

1. settings   the guide's baseline (decay, truncation, daily position-change control) and the order in which
              the neutralizations I ticked are preferred;
2. shape      every new candidate ranks within the country, fits the Power Pool limits and never compares a raw
              currency level across countries; one that does not is not simulated;
3. data       the datasets the guide verified come first (and are in scope whatever categories I ticked), sparse
              ones are left out, fields need pan-region coverage;
4. the bar    the gates are read from the simulation's own checks (Robust Universe, Japan, investability); an
              alpha that only misses the relaxed checks (IS Sharpe below the regular limit, fitness) counts;
5. repairs    an alpha with an edge that fails one gate gets the guide's single-change fixes for THAT gate, one
              change per simulation, and the best surviving version of a field goes on.

Plus two sources of candidates: the guide's own compact templates on verified fields, and my own compact
alphas from other regions run unchanged here first (the guide's "Path A").
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from vault.analysis.expr import parse
from vault.config import PROJECT_ROOT

if TYPE_CHECKING:
    from vault.agent.engine import Engine, Target

logger = logging.getLogger(__name__)

GROUP_FIELDS = {"country", "exchange", "market", "currency", "industry", "subindustry", "sector"}
# Under one of these a value is compared with the stock's own history, so its unit and currency drop out.
OWN_HISTORY = {"ts_rank", "ts_zscore", "ts_scale", "ts_quantile", "ts_corr", "ts_ir", "ts_arg_max", "ts_arg_min",
               "ts_count_nans", "ts_skewness", "ts_kurtosis", "ts_entropy", "days_from_last_change"}
SAME_CURRENCY_GROUPS = {"country", "exchange", "market", "currency"}
FIXABLE = ("japan", "robust", "investability", "turnover")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@lru_cache(maxsize=16)
def _read(path: str) -> dict[str, Any] | None:
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or None
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("region playbook %s not readable: %s", path, exc)
        return None


def load(region: str, delay: int, root: Path = PROJECT_ROOT) -> dict[str, Any] | None:
    path = root / "knowledge" / "regions" / f"{str(region).upper()}.yaml"
    profile = _read(str(path)) if path.exists() else None
    scope = (profile or {}).get("applies_to") or {}
    if not profile or str(scope.get("region", region)).upper() != str(region).upper() or int(scope.get("delay", delay)) != int(delay):
        return None
    return profile


# -- reading an expression ------------------------------------------------------------------------------

def calls(expression: str) -> list[dict[str, Any]]:
    """Every call in the expression: name, where it starts and ends, and its arguments (text and position)."""
    out = []
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression):
        depth, start, args, arg_start = 0, m.end(), [], m.end()
        for i in range(m.end(), len(expression)):
            ch = expression[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    args.append((arg_start, i))
                    out.append({"name": m.group(1), "start": m.start(), "open": start, "end": i + 1,
                                "args": [(a, b, expression[a:b].strip()) for a, b in args]})
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                args.append((arg_start, i))
                arg_start = i + 1
    return out


def outer(expression: str) -> dict[str, Any] | None:
    """The call that is the whole expression (a leading minus is allowed), or None."""
    text = expression.strip()
    body = text[1:].lstrip() if text.startswith("-") else text
    offset = len(expression) - len(expression.lstrip()) + (len(text) - len(body))
    for call in calls(expression):
        if call["start"] == offset and call["end"] == len(expression.rstrip()):
            return call
    return None


def country_rank(expression: str, group: str = "country") -> str:
    """rank(x) -> group_rank(x, country) and zscore(x) -> group_zscore(x, country), for calls with one argument."""
    for _ in range(60):
        hit = next((c for c in reversed(calls(expression)) if c["name"] in ("rank", "zscore") and len(c["args"]) == 1
                    and (c["start"] == 0 or not re.match(r"[\w.]", expression[c["start"] - 1]))), None)
        if hit is None:
            break
        expression = (expression[:hit["start"]] + f"group_{hit['name']}({hit['args'][0][2]}, {group})" + expression[hit["end"]:])
    return expression


def currency_safe(expression: str, data_fields: set[str]) -> bool:
    """No data field is used as a raw level across countries: each stands in a ratio with another field, or
    under an own-history operator, or under a group operator by country / exchange / market / currency."""
    if ";" in expression:
        return True          # a script with named steps: not judged here
    found = calls(expression)
    for field in data_fields:
        for m in re.finditer(rf"(?<![\w.]){re.escape(field)}(?![\w(])", expression):
            around = [c for c in found if c["open"] <= m.start() < c["end"]]
            safe = False
            for call in around:
                if call["name"] in OWN_HISTORY or call["name"] == "divide":
                    safe = True
                elif call["name"].startswith("group_") and len(call["args"]) >= 2 and \
                        set(_NAME.findall(" ".join(a[2] for a in call["args"][1:]))) & SAME_CURRENCY_GROUPS:
                    safe = True
                else:
                    piece = next((a[2] for a in call["args"] if a[0] <= m.start() < a[1]), "")
                    safe = safe or "/" in _strip_calls(piece, field)
            if not around and "/" in expression:
                safe = True
            if not safe:
                return False
    return True


def _strip_calls(text: str, keep: str) -> str:
    """The argument with nested calls that do not hold `keep` blanked, so a '/' inside another call does not count."""
    for call in sorted(calls(text), key=lambda c: -(c["end"] - c["start"])):
        inner = text[call["start"]:call["end"]]
        if keep not in inner:
            text = text[:call["start"]] + "X" * len(inner) + text[call["end"]:]
    return text


def pp_counts(expression: str, rules: dict[str, Any]) -> dict[str, Any]:
    """Operators and data fields as Power Pool counts them (config/rules.yaml: power_pool)."""
    pp = rules.get("power_pool") or {}
    parsed = parse(expression)
    free = set(pp.get("operators_not_counted") or [])
    groups = set(pp.get("grouping_fields") or []) | GROUP_FIELDS
    ops = sum(n for op, n in parsed.operators.items() if op not in free)
    fields = len({f for f in parsed.fields if f not in groups})
    limits = (pp.get("max_operators"), pp.get("max_fields"))
    ok = ops <= limits[0] and fields <= limits[1] if all(isinstance(v, int) for v in limits) else None
    return {"operators": ops, "fields": fields, "ok": ok}


def data_fields(expression: str) -> set[str]:
    return {f for f in parse(expression).fields if f not in GROUP_FIELDS and f != "returns"}


# -- reading a result -----------------------------------------------------------------------------------

def gate_facts(profile: dict[str, Any], alpha: dict[str, Any], rules: dict[str, Any], expression: str) -> dict[str, Any]:
    """Where the alpha stands on the region's gates, from its own checks (limit and value are the platform's)."""
    is_ = alpha.get("is") or {}
    checks = {c.get("name"): c for c in (is_.get("checks") or []) if isinstance(c, dict)}
    gates = profile.get("gates") or {}
    fails = {n for n, c in checks.items() if c.get("result") == "FAIL"}
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    kept = []
    for name in gates.get("robust") or []:
        c = checks.get(name) or {}
        if number(c.get("value")) and number(c.get("limit")) and c["limit"] > 0:
            kept.append(c["value"] / c["limit"] * float(c.get("ratio") or 0.9))      # share of the headline value kept
    japan = (checks.get(gates.get("japan")) or {}).get("value")
    japan_need = (checks.get(gates.get("japan")) or {}).get("limit")
    relaxed = set(profile.get("relaxed_checks") or [])
    blocking = sorted(fails - relaxed)
    failed = [g for g in FIXABLE if (set(gates.get(g) or []) if isinstance(gates.get(g), list) else {gates.get(g)}) & fails]
    counts = pp_counts(expression, rules)
    sharpe, turnover = is_.get("sharpe"), is_.get("turnover")
    minimum = (rules.get("power_pool") or {}).get("min_sharpe")
    limit = float((profile.get("targets") or {}).get("turnover_max", 1.0))
    power_pool = bool(number(sharpe) and number(minimum) and sharpe >= minimum and counts["ok"] and not blocking)
    return {"robust_kept": round(min(kept), 3) if kept else None, "robust_need": 0.9 if kept else None,
            "japan": japan if number(japan) else None, "japan_need": japan_need if number(japan_need) else None,
            "blocking": blocking, "failed_gates": failed,
            "operators": counts["operators"], "fields": counts["fields"], "compact": counts["ok"],
            "power_pool": power_pool, "hybrid": power_pool and not fails,
            "turnover_high": bool(number(turnover) and turnover > limit)}


def can_repair(facts: dict[str, Any], sharpe: Any, minimum: Any) -> bool:
    """An edge is there (Sharpe at the Power Pool minimum) and everything that blocks is a gate with a known fix."""
    if not isinstance(sharpe, (int, float)) or not isinstance(minimum, (int, float)) or sharpe < minimum or facts["power_pool"]:
        return False
    return bool(facts["failed_gates"]) or facts["turnover_high"]


# -- repairs: one change each ---------------------------------------------------------------------------

# Measured on 3 Dec 2026: 886 fix simulations in one day (half of the day) on 54 fields, 133 of them on ONE
# field; 24 passed every check. Four of the guide's fixes never cleared the gate they were tried on (truncation
# 0.05: 0 of 106; truncation 0.03: 0 of 48; convex weights: 3 % of 170; country -> market: 3 % of 91), and no fix
# cleared the Japan gate more often than 4 %. So fixes have a budget per field, and a fix is judged by what it
# did here before it is used again. All of these are my preferences, not BRAIN rules.
REPAIR_BUDGET = {
    "per_field": 6,                # fix simulations per data field and target, ever
    "share_per_day": 0.08,         # of my daily cap, for all fixes together
    "min_tries": 20,               # a fix tried this often on a gate ...
    "min_fix_rate": 0.05,          # ... that cleared it less often than this is not used for that gate again,
    "gain_quantile": 0.75,         # unless the alpha's gap is within what the fix usually adds (this quantile)
    "window_days": 45,             # the record looks this far back, so it follows the platform
    "priority": 68.0,              # below research (80), above the explorer's guaranteed share (65)
}
GATE_VALUE = {"japan": ("japan", "japan_need"), "robust": ("robust_kept", "robust_need")}


def repair_budget(profile: dict[str, Any] | None) -> dict[str, Any]:
    return {**REPAIR_BUDGET, **((profile or {}).get("repair_budget") or {})}


def recipe_key(label: str | None) -> str:
    """The change without the value it started from: `truncation 0.08 -> 0.05` and `0.06 -> 0.05` are one fix."""
    text = re.sub(r"^fix: ", "", label or "").strip()
    text = re.sub(r"^(truncation|decay) \S+ -> ", r"\1 -> ", text)
    text = re.sub(r"^neutralization \S+ -> ", "neutralization -> ", text)
    return re.sub(r"^outer group \S+ -> ", "outer group -> ", text)


def gate_gap(facts: dict[str, Any], gate: str) -> float | None:
    """How far the gate's value is below what it needs (None when the checks did not say)."""
    value, need = (facts.get(k) for k in GATE_VALUE.get(gate, (None, None)))
    if isinstance(value, (int, float)) and isinstance(need, (int, float)):
        return float(need) - float(value)
    return None


def repair_record(conn: sqlite3.Connection, region: str, delay: int, since: str) -> dict[tuple[str, str], dict[str, Any]]:
    """What every fix did to every gate its alpha had failed: (gate, fix) -> tries, times cleared, gains of the value."""
    record: dict[tuple[str, str], dict[str, Any]] = {}
    for label, child, parent in conn.execute(
            "SELECT k.idea_id, k.region_json, p.region_json FROM agent_candidates k JOIN agent_candidates p ON p.cand_id = k.parent_id "
            "WHERE k.stage = 'fix' AND k.status = 'done' AND k.region = ? AND k.delay = ? AND k.finished_at >= ? "
            "AND k.region_json IS NOT NULL AND p.region_json IS NOT NULL", (region, delay, since)):
        try:
            after, before = json.loads(child), json.loads(parent)
        except ValueError:
            continue
        key = recipe_key(label)
        gates = list(before.get("failed_gates") or [])
        if before.get("turnover_high") and "turnover" not in gates:
            gates.append("turnover")
        for gate in gates:
            entry = record.setdefault((gate, key), {"tries": 0, "fixed": 0, "gains": []})
            entry["tries"] += 1
            still = gate in (after.get("failed_gates") or []) or (gate == "turnover" and bool(after.get("turnover_high")))
            entry["fixed"] += not still
            name = GATE_VALUE.get(gate, (None,))[0]
            if name and isinstance(after.get(name), (int, float)) and isinstance(before.get(name), (int, float)):
                entry["gains"].append(after[name] - before[name])
    return record


def recipe_rate(entry: dict[str, Any] | None, gap: float | None, budget: dict[str, Any]) -> float | None:
    """How often this fix is expected to clear the gate. None = it was tried often enough here and does not."""
    if entry is None:
        return 0.25                                       # never tried: as good as the best fixes measured so far
    if entry["tries"] < int(budget["min_tries"]):
        return (entry["fixed"] + 1.0) / (entry["tries"] + 4.0)
    rate = entry["fixed"] / entry["tries"]
    if rate >= float(budget["min_fix_rate"]):
        return rate
    gains = sorted(entry["gains"])
    if gap is not None and gains:                         # rarely enough, but this alpha misses by less than it usually adds
        usual = gains[min(len(gains) - 1, int(len(gains) * float(budget["gain_quantile"])))]
        if 0 < gap <= usual:
            return float(budget["min_fix_rate"])
    return None


def repairs(profile: dict[str, Any], expression: str, settings: dict[str, Any], facts: dict[str, Any],
            allowed: list[str], rules: dict[str, Any],
            record: dict[tuple[str, str], dict[str, Any]] | None = None) -> list[tuple[str, dict[str, Any], str]]:
    """(expression, settings, what changed) for the gates that failed, at most `repairs_per_alpha`; each differs
    from the alpha in exactly one thing and stays within the Power Pool limits.

    Without a record: the guide's order. With one (`repair_record`): the fixes that cleared the gate most often
    here come first, a fix that was tried often and does not clear a gate is not used for it, and an alpha with a
    failed gate that no fix is known to clear gets no fixes at all (it could not pass whatever the others do)."""
    plan = profile.get("repairs") or {}
    neut = profile.get("neutralization") or {}
    current = str(settings.get("neutralization") or "").upper()
    usable = lambda names: [n for n in names if (not allowed or n in allowed) and n != current]  # noqa: E731
    top = outer(expression)

    def change(name: str) -> list[tuple[str, dict[str, Any], str]]:
        if name == "country_rank":
            new = country_rank(expression)
            return [(new, settings, "rank within the country instead of across Asia")] if new != expression else []
        if name == "outer_country":
            if top and (top["name"] in ("rank", "zscore") or
                        (top["name"].startswith("group_") and "country" in top["args"][-1][2])):
                return []
            return [(f"group_rank({expression}, country)", settings, "outer group_rank by country")]
        if name in ("group_market", "group_industry"):
            group = name.split("_")[1]
            if top and top["name"].startswith("group_") and len(top["args"]) >= 2 and top["args"][-1][2] in GROUP_FIELDS \
                    and top["args"][-1][2] != group:
                a, b, _ = top["args"][-1]
                return [(expression[:a] + f" {group}" + expression[b:], settings, f"outer group {top['args'][-1][2]} -> {group}")]
            return []
        if name == "neutralization_start":
            return [(expression, {**settings, "neutralization": n}, f"neutralization {current} -> {n}")
                    for n in usable(neut.get("start") or [])[:1]]
        if name == "neutralization_off_statistical":
            pool = (neut.get("start") or []) + (neut.get("robust_trap") or []) if current in (neut.get("watch") or []) else \
                (neut.get("robust_trap") or []) if current in (neut.get("start") or []) else []
            return [(expression, {**settings, "neutralization": n}, f"neutralization {current} -> {n}") for n in usable(pool)[:1]]
        if name == "winsorize_5":
            new = re.sub(r"(winsorize\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*std\s*=\s*)([0-4](?:\.\d+)?)", r"\g<1>5", expression)
            return [(new, settings, "winsorize relaxed to std=5")] if new != expression else []
        if name == "inner_country_zscore":
            hit = re.search(r"ts_backfill\((?:[^()]|\([^()]*\))*\)", expression) if "group_zscore(ts_backfill" not in expression else None
            if hit is None:
                return []
            return [(expression[:hit.start()] + f"group_zscore({hit.group(0)}, country)" + expression[hit.end():], settings,
                     "inner group_zscore by country before the time-series step")]
        if name == "convex":
            return [] if "signed_power" in expression else [(f"signed_power({expression}, 1.5)", settings, "convex weights: signed_power 1.5")]
        if name.startswith("truncation_"):
            value = float(name.split("_")[1])
            return [(expression, {**settings, "truncation": value}, f"truncation {settings.get('truncation')} -> {value}")] \
                if float(settings.get("truncation") or 1) > value else []
        if name == "liquidity_tilt":
            return [] if "adv20" in expression else [(f"({expression}) * (0.5 + group_rank(adv20, country))", settings,
                                                      "liquidity tilt: weight toward traded names")]
        if name == "decay_moderate":
            low, high = profile.get("decay_range") or [4, 10]
            decay = int(settings.get("decay") or 0)
            return [(expression, {**settings, "decay": low + 2}, f"decay {decay} -> {low + 2}")] if decay > high else []
        if name == "decay_up":
            low, high = profile.get("decay_range") or [4, 10]
            decay = int(settings.get("decay") or 0)
            return [(expression, {**settings, "decay": min(high, decay + 4)}, f"decay {decay} -> {min(high, decay + 4)}")] if decay < high else []
        if name == "max_trade_on":
            return [(expression, {**settings, "maxTrade": "ON"}, "daily position-change control ON")] \
                if str(settings.get("maxTrade")).upper() != "ON" else []
        return []

    wanted = list(facts["failed_gates"]) + (["turnover"] if facts["turnover_high"] and "turnover" not in facts["failed_gates"] else [])
    queues = [[c for name in plan.get(gate, []) for c in change(name)] for gate in wanted]
    if record is not None:
        budget = repair_budget(profile)
        everything = [c for names in plan.values() for name in names for c in change(name)]
        for i, gate in enumerate(wanted):
            gap = gate_gap(facts, gate)
            own = {c[2] for c in queues[i]}
            rated = [(recipe_rate(record.get((gate, recipe_key(c[2]))), gap, budget), c) for c in queues[i]]
            for c in everything:      # a fix from another gate's list that is known to clear this one (liquidity tilt on Japan)
                entry = record.get((gate, recipe_key(c[2])))
                if c[2] not in own and entry and entry["tries"] >= int(budget["min_tries"]):
                    own.add(c[2])
                    rated.append((recipe_rate(entry, gap, budget), c))
            rated = [(rate, c) for rate, c in rated if rate is not None]
            if not rated:
                return []             # nothing known clears this gate: fixing the others cannot make the alpha pass
            queues[i] = [c for _, c in sorted(rated, key=lambda x: -x[0])]      # stable: the guide's order among equals
    out: list[tuple[str, dict[str, Any], str]] = []
    seen = {(expression, json.dumps(settings, sort_keys=True))}
    limit = int(profile.get("repairs_per_alpha", 4))
    while any(queues) and len(out) < limit:            # gates take turns, so every failed gate gets a fix
        for queue in queues:
            while queue:
                expr, new_settings, label = queue.pop(0)
                key = (expr, json.dumps(new_settings, sort_keys=True))
                counts = pp_counts(expr, rules)
                if key in seen or counts["ok"] is False:
                    continue
                seen.add(key)
                out.append((expr, new_settings, label))
                break
            if len(out) >= limit:
                break
    return out


# -- settings and data ----------------------------------------------------------------------------------

def preferred_neutralization(profile: dict[str, Any], available: set[str], used: Counter | None = None) -> str | None:
    """The first group of the guide's order that I allow (start, then diversity, then the robust-trap ones);
    inside a group the one used least."""
    neut = profile.get("neutralization") or {}
    for key in ("start", "diversity", "robust_trap"):
        options = [n for n in neut.get(key) or [] if n in available]
        if options:
            return min(options, key=lambda n: (used or Counter())[n])
    rest = sorted(available - set(neut.get("watch") or []))
    return rest[0] if rest else (sorted(available)[0] if available else None)


def dataset_weight(profile: dict[str, Any] | None, dataset_id: str | None, category: str | None) -> float:
    """0 = not used in this region; above 1 = one of the datasets the guide verified."""
    if not profile:
        return 1.0
    data = profile.get("datasets") or {}
    if dataset_id in (data.get("avoid") or []):
        return 0.0
    if dataset_id in (data.get("first") or []):
        return float(data.get("first_weight", 3.0))
    if category in (data.get("weak_categories") or []):
        return float(data.get("weak_weight", 0.4))
    return 1.0


def gate_record(conn: sqlite3.Connection, region: str, delay: int, universe: str, minimum: float, since: str) -> dict[str, list[int]]:
    """Per dataset: alphas with an edge in this target, and how many of them passed every gate of the region.

    Measured on 4 Dec 2026 (931 ASI alphas with Sharpe >= 1): whether the Japan gate passes is a matter of the
    data, not of the wrapper around it. imbalance5 passed it 33 times of 33, model26 0 of 94, model39 0 of 51,
    and no single-change fix cleared it more often than 4 %."""
    record: dict[str, list[int]] = {}
    for dataset_id, facts in conn.execute(
            "SELECT dataset_id, region_json FROM agent_candidates WHERE region = ? AND delay = ? AND universe = ? AND status = 'done' "
            "AND sharpe >= ? AND region_json IS NOT NULL AND dataset_id IS NOT NULL AND stage NOT IN ('robust', 'universe') "
            "AND finished_at >= ?", (region, delay, universe, float(minimum), since)):
        try:
            failed = json.loads(facts).get("failed_gates")
        except ValueError:
            continue
        entry = record.setdefault(dataset_id, [0, 0])
        entry[0] += 1
        entry[1] += not failed
    return record


def gate_factor(record: dict[str, list[int]], dataset_id: str | None, profile: dict[str, Any] | None) -> float:
    """How much more or less often a dataset is drawn, from how its alphas with an edge did on the region's gates
    compared with all datasets (1.0 until it has enough of them). My preference, not a BRAIN rule."""
    knobs = {"min_alphas": 15, "low": 0.3, "high": 2.5, **((profile or {}).get("gate_weight") or {})}
    entry = record.get(dataset_id or "")
    total = sum(e[0] for e in record.values())
    if not entry or entry[0] < int(knobs["min_alphas"]) or not total:
        return 1.0
    base = (sum(e[1] for e in record.values()) + 1.0) / (total + 2.0)
    rate = (entry[1] + 1.0) / (entry[0] + 2.0)
    return round(min(max(rate / base, float(knobs["low"])), float(knobs["high"])), 3)


def gate_tags(rules: list[dict[str, Any]] | None, region: str, sharpe: Any, facts: dict[str, Any] | None) -> list[str]:
    """The tag of the first rule of `properties.gate_tags` this alpha meets: Sharpe above the rule's minimum, and
    every gate the rule names was read from the simulation's own checks and did not fail."""
    if not facts or not isinstance(sharpe, (int, float)) or isinstance(sharpe, bool):
        return []
    read = {"robust": facts.get("robust_kept"), "japan": facts.get("japan")}
    for rule in rules or []:
        if not isinstance(rule, dict) or not rule.get("tag") or str(rule.get("region", "")).upper() != str(region).upper():
            continue
        if sharpe <= float(rule.get("min_sharpe", 1.0)):
            continue
        gates = [str(g) for g in rule.get("gates") or []]
        if gates and all(g not in (facts.get("failed_gates") or []) and (g not in read or read[g] is not None) for g in gates):
            return [str(rule["tag"])]
    return []


def always_in_scope(profile: dict[str, Any] | None, dataset_id: str | None) -> bool:
    return bool(profile) and dataset_id in ((profile.get("datasets") or {}).get("first") or [])


# -- the guide's templates on verified fields -------------------------------------------------------------

def _atom(field_id: str, field_type: str | None) -> str:
    return f"vec_avg({field_id})" if field_type == "VECTOR" else field_id


def fill_guide(engine: "Engine", target: "Target", profile: dict[str, Any], want: int) -> int:
    """Queue the guide's compact templates: first on the field ids the guide verified, then on the least-used
    fields of its datasets with enough coverage."""
    from vault.agent.research import exclusion_reason

    co = target.combo
    conn: sqlite3.Connection = engine.conn
    rows = conn.execute(
        "SELECT field_id, type, dataset_id, coverage, description FROM datafields WHERE region = ? AND delay = ? AND universe = ? "
        "AND type IN ('MATRIX', 'VECTOR') AND COALESCE(coverage, 0) >= ?" + engine.under_sql(co),
        (co.region, co.delay, co.universe, float(profile.get("min_field_coverage", 0.65)))).fetchall()
    fields = {r["field_id"]: r for r in rows}
    by_dataset: dict[str, list[sqlite3.Row]] = {}
    for r in rows:
        by_dataset.setdefault(r["dataset_id"], []).append(r)
    used = Counter(dict(conn.execute(
        "SELECT pattern, COUNT(*) FROM agent_candidates WHERE region = ? AND pattern LIKE 'guide|%' GROUP BY 1", (co.region,)).fetchall()))
    tried = Counter(dict(conn.execute(
        "SELECT field_id, COUNT(*) FROM agent_candidates WHERE region = ? AND delay = ? AND universe = ? AND field_id IS NOT NULL "
        "GROUP BY 1", (co.region, co.delay, co.universe)).fetchall()))
    neut_used = Counter(dict(conn.execute(
        "SELECT json_extract(settings_json, '$.neutralization'), COUNT(*) FROM agent_candidates WHERE region = ? AND pattern LIKE 'guide|%' "
        "GROUP BY 1", (co.region,)).fetchall()))
    preferred = float(profile.get("preferred_field_coverage", 0.7))
    templates = [t for t in profile.get("templates") or [] if not set(parse(t["expr"].replace("{a}", "close").replace("{b}", "volume")).operators) - engine.known_ops]
    added = 0
    for _ in range(want * 6):
        if added >= want or not templates:
            break
        template = min(templates, key=lambda t: (used[f"guide|{t['id']}"], engine.rng.random()))

        def usable(row: sqlite3.Row) -> bool:
            return not (template.get("matrix_only") and row["type"] != "MATRIX") and not exclusion_reason(row["field_id"], row["description"])

        if "{b}" in template["expr"]:
            pairs = [(a, b) for a, b in template.get("pairs") or [] if a in fields and b in fields]
            for dataset in template.get("numerators") or []:
                pairs += [(r["field_id"], d) for r in by_dataset.get(dataset, []) for d in template.get("denominators") or []
                          if d in fields and r["field_id"] != d and r["type"] == "MATRIX" and (r["coverage"] or 0) >= preferred and usable(r)]
            if not pairs:
                templates.remove(template)
                continue
            a, b = min(pairs, key=lambda p: (tried[p[0]], pairs.index(p)))
            values, main = {"a": _atom(a, fields[a]["type"]), "b": _atom(b, fields[b]["type"])}, fields[a]
        else:
            named = [fields[f] for f in template.get("fields") or [] if f in fields and usable(fields[f])]
            pool = [r for d in template.get("datasets") or [] for r in by_dataset.get(d, []) if (r["coverage"] or 0) >= preferred and usable(r)]
            options = named + [r for r in pool if r not in named]
            if not options:
                templates.remove(template)
                continue
            main = min(options, key=lambda r: (tried[r["field_id"]], options.index(r)))
            values = {"a": _atom(main["field_id"], main["type"])}
        expression = template["expr"].replace("{a}", values["a"]).replace("{b}", values.get("b", ""))
        settings = dict(target.settings)
        choice = preferred_neutralization(profile, set(target.neutralizations), neut_used)
        if choice:
            settings["neutralization"] = choice
        tried[main["field_id"]] += 1
        used[f"guide|{template['id']}"] += 1
        if engine.enqueue(expression, settings, stage="nugget", idea_id=None, target=target, field_id=main["field_id"],
                          dataset_id=main["dataset_id"], priority=60.0, pattern=f"guide|{template['id']}",
                          why=f"{template.get('idea', template['id'])} (ASI guide template {template['id']})"):
            added += 1
            neut_used[settings.get("neutralization")] += 1
    return added


# -- Path A: my own compact alphas from other regions, unchanged ------------------------------------------

def port(engine: "Engine", target: "Target", profile: dict[str, Any]) -> int:
    spec = profile.get("port") or {}
    regions = [str(r).upper() for r in spec.get("from") or []]
    co = target.combo
    conn: sqlite3.Connection = engine.conn
    today = conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE stage = 'port' AND region = ? AND substr(created_at, 1, 10) = ?",
                         (co.region, engine.now_iso()[:10])).fetchone()[0]
    room = min(int(spec.get("per_day", 30)) - today, 10)
    if room <= 0 or not regions:
        return 0
    available = {r[0]: r for r in conn.execute(
        "SELECT field_id, dataset_id, coverage FROM datafields WHERE region = ? AND delay = ? AND universe = ?",
        (co.region, co.delay, co.universe))}
    here = {" ".join((r[0] or "").split()) for r in conn.execute(
        "SELECT regular_code FROM alphas WHERE type = 'REGULAR' AND region = ? AND regular_code IS NOT NULL", (co.region,))}
    minimum = float(profile.get("min_field_coverage", 0.65))
    marks = ", ".join("?" for _ in regions)
    order = " ".join(f"WHEN '{r}' THEN {i}" for i, r in enumerate(regions))
    added = 0
    for row in conn.execute(
            f"SELECT alpha_id, region, regular_code FROM alphas WHERE type = 'REGULAR' AND date_submitted IS NOT NULL "
            f"AND region IN ({marks}) AND regular_code IS NOT NULL AND is_sharpe > 0 AND COALESCE(operator_count, 0) <= 12 "
            f"ORDER BY CASE region {order} END, is_sharpe * COALESCE(is_fitness, 0) DESC LIMIT 1500", regions).fetchall():
        if added >= room:
            break
        expression = " ".join(row["regular_code"].split())
        if expression in here or pp_counts(expression, engine.rules)["ok"] is not True:
            continue
        needed = data_fields(expression)
        if not needed or any(f not in available or (available[f]["coverage"] or 0) < minimum for f in needed):
            continue          # a field is missing in this region or too sparse across it: no direct transfer
        first = sorted(needed, key=expression.index)[0]
        settings = dict(target.settings)
        choice = preferred_neutralization(profile, set(target.neutralizations))
        if choice:
            settings["neutralization"] = choice
        if engine.enqueue(expression, settings, stage="port", idea_id=f"port of {row['alpha_id']} ({row['region']})", target=target,
                          field_id=first, dataset_id=available[first]["dataset_id"], priority=70.0, pattern=f"port|{row['region']}",
                          why=f"my submitted {row['region']} alpha {row['alpha_id']}, unchanged, as the first {co.region} baseline"):
            added += 1
    return added


def revisit(engine: "Engine", target: "Target", profile: dict[str, Any]) -> int:
    """Alphas simulated here BEFORE the playbook that have an edge and failed only gates it can fix: a few a
    day get the single-change fixes, those with the fewest failed gates first."""
    co = target.combo
    conn: sqlite3.Connection = engine.conn
    per_day = int((profile.get("revisit") or {}).get("per_day", 0))
    done = conn.execute(
        "SELECT COUNT(DISTINCT parent_id) FROM agent_candidates WHERE stage = 'fix' AND region = ? AND substr(created_at, 1, 10) = ? "
        "AND parent_id IN (SELECT cand_id FROM agent_candidates WHERE region_json IS NULL)", (co.region, engine.now_iso()[:10])).fetchone()[0]
    room = min(per_day - done, 5)
    minimum = (engine.rules.get("power_pool") or {}).get("min_sharpe")
    if room <= 0 or not isinstance(minimum, (int, float)):
        return 0
    rows = conn.execute(
        "SELECT * FROM agent_candidates c WHERE region = ? AND delay = ? AND universe = ? AND status = 'done' AND region_json IS NULL "
        "AND sharpe >= ? AND alpha_id IS NOT NULL AND stage NOT IN ('robust', 'fix', 'universe') AND COALESCE(verdict, '') NOT IN "
        "('ready', 'passing', 'robust_test', 'checking', 'unverified', 'overfit', 'fragile', 'unstable', 'vetoed', 'correlated') "
        "AND NOT EXISTS (SELECT 1 FROM agent_candidates k WHERE k.parent_id = c.cand_id AND k.stage = 'fix') "
        "ORDER BY sharpe DESC LIMIT 400", (co.region, co.delay, co.universe, float(minimum))).fetchall()
    scored = []
    for row in rows:
        checks = [json.loads(r[0]) for r in conn.execute("SELECT raw_json FROM alpha_checks WHERE alpha_id = ?", (row["alpha_id"],))]
        facts = gate_facts(profile, {"is": {"sharpe": row["sharpe"], "turnover": row["turnover"], "checks": checks}},
                           engine.rules, row["expression"])
        if checks and can_repair(facts, row["sharpe"], minimum) and not set(facts["blocking"]) - _gate_names(profile):
            scored.append((len(facts["failed_gates"]), -(row["sharpe"] or 0), row, facts))
    queued = parents = 0
    for _, _, row, facts in sorted(scored, key=lambda x: x[:2]):
        if parents >= room:
            break
        conn.execute("UPDATE agent_candidates SET region_json = ? WHERE cand_id = ?", (json.dumps(facts), row["cand_id"]))
        added = engine.repair(row, profile, facts, row["sharpe"])
        queued += added
        parents += bool(added)
    return queued


def _gate_names(profile: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for value in (profile.get("gates") or {}).values():
        names |= set(value) if isinstance(value, list) else {value}
    return names


def prompt_lines(profile: dict[str, Any] | None) -> list[str]:
    return [str(line) for line in (profile or {}).get("prompt") or []]
