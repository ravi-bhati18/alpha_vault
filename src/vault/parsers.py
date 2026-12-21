"""Pure functions: raw API JSON -> table rows. No I/O, so raw files can be re-parsed at any time."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterator

STAT_FIELDS = {
    "pnl": "pnl", "bookSize": "book_size", "longCount": "long_count", "shortCount": "short_count",
    "turnover": "turnover", "returns": "returns", "drawdown": "drawdown", "margin": "margin",
    "sharpe": "sharpe", "fitness": "fitness", "startDate": "start_date",
}
STAT_PERIODS = {"is": "IS", "train": "TRAIN", "test": "TEST"}


def dumps(value: Any) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def to_utc(value: Any) -> str | None:
    """'2026-11-03T00:17:28-05:00' -> '2026-11-03T05:17:28+00:00'. Dates without time pass through."""
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return value
    if parsed.tzinfo is None:
        return value
    return parsed.astimezone(timezone.utc).isoformat()


def _bool(value: Any) -> int | None:
    return None if value is None else int(bool(value))


def _code(block: Any, key: str = "code") -> Any:
    return block.get(key) if isinstance(block, dict) else None


# -- settings options ----------------------------------------------------------------------

def settings_option_rows(body: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Flatten OPTIONS /simulations. Choices may be a list, or nested by instrumentType / region."""
    children = body["actions"]["POST"]["settings"]["children"]
    for option, spec in children.items():
        kind = spec.get("type", "")
        base = {
            "option": option,
            "kind": kind,
            "min_value": _text(spec.get("minValue")),
            "max_value": _text(spec.get("maxValue")),
            "default_value": _text(spec.get("default")),
        }
        if kind != "choice":
            yield {**base, "instrument_type": "", "region": "", "value": "", "label": spec.get("label"),
                   "raw_json": dumps(spec)}
            continue
        for scope, choice in _walk_choices(spec.get("choices"), {"instrument_type": "", "region": ""}):
            yield {**base, **scope, "value": _text(choice.get("value")), "label": choice.get("label"),
                   "raw_json": dumps(choice)}


def _walk_choices(node: Any, scope: dict[str, str]) -> Iterator[tuple[dict[str, str], dict[str, Any]]]:
    if isinstance(node, list):
        for choice in node:
            if isinstance(choice, dict):
                yield scope, choice
    elif isinstance(node, dict):
        for level, column in (("instrumentType", "instrument_type"), ("region", "region")):
            if level in node:
                for key, child in node[level].items():
                    yield from _walk_choices(child, {**scope, column: key})


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


# -- operators -----------------------------------------------------------------------------

def operator_row(op: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": op["name"],
        "category": op.get("category"),
        "scope_json": dumps(op.get("scope")),
        "definition": op.get("definition"),
        "description": op.get("description"),
        "documentation": op.get("documentation"),
        "level": op.get("level"),
        "raw_json": dumps(op),
    }


# -- datasets / data fields ----------------------------------------------------------------
# Scope columns come from the request (the combo being synced), not the item, so the primary
# key always matches what was asked for.

def _id_name(value: Any) -> tuple[Any, Any]:
    if isinstance(value, dict):
        return value.get("id"), value.get("name")
    return value, None


def dataset_row(d: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
    category_id, category_name = _id_name(d.get("category"))
    subcategory_id, subcategory_name = _id_name(d.get("subcategory"))
    return {
        "dataset_id": d["id"],
        **scope,
        "name": d.get("name"),
        "description": d.get("description"),
        "category_id": category_id,
        "category_name": category_name,
        "subcategory_id": subcategory_id,
        "subcategory_name": subcategory_name,
        "coverage": d.get("coverage"),
        "date_coverage": d.get("dateCoverage"),
        "value_score": d.get("valueScore"),
        "user_count": d.get("userCount"),
        "alpha_count": d.get("alphaCount"),
        "field_count": d.get("fieldCount"),
        "pyramid_multiplier": d.get("pyramidMultiplier"),
        "date_updated": d.get("dateUpdated"),
        "themes_json": dumps(d.get("themes")),
        "research_papers_json": dumps(d.get("researchPapers")),
        "raw_json": dumps(d),
    }


def datafield_row(f: dict[str, Any], scope: dict[str, Any], raw_ref: str | None = None) -> dict[str, Any]:
    dataset_id, dataset_name = _id_name(f.get("dataset"))
    category_id, _ = _id_name(f.get("category"))
    subcategory_id, _ = _id_name(f.get("subcategory"))
    return {
        "field_id": f["id"],
        **scope,
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "type": f.get("type"),
        "description": f.get("description"),
        "category_id": category_id,
        "subcategory_id": subcategory_id,
        "coverage": f.get("coverage"),
        "date_coverage": f.get("dateCoverage"),
        "user_count": f.get("userCount"),
        "alpha_count": f.get("alphaCount"),
        "pyramid_multiplier": f.get("pyramidMultiplier"),
        "date_created": f.get("dateCreated"),
        "themes_json": dumps(f.get("themes")),
        "underutilized": None if f.get("underutilized") is None else int(bool(f.get("underutilized"))),
        "raw_ref": raw_ref,
    }


# -- diversity -----------------------------------------------------------------------------

ALL_DELAYS = -1  # diversity subtotal rows have delay = null; stored as -1, category '' = all


def diversity_rows(body: dict[str, Any], snapshot_date: str) -> Iterator[dict[str, Any]]:
    for item in body.get("alphas") or []:
        category = item.get("dataCategory") or {}
        diversity = item.get("dataDiversity") or {}
        yield {
            "snapshot_date": snapshot_date,
            "region": item.get("region") or "",
            "delay": ALL_DELAYS if item.get("delay") is None else item["delay"],
            "data_category_id": category.get("id") or "",
            "data_category_name": category.get("name"),
            "alpha_count": item.get("alphaCount"),
            "diversity_check": diversity.get("check"),
            "diversity_limit": diversity.get("limit"),
            "raw_json": dumps(item),
        }


# -- alphas --------------------------------------------------------------------------------

def alpha_row(a: dict[str, Any], raw_ref: str | None = None) -> dict[str, Any]:
    s = a.get("settings") or {}
    is_ = a.get("is") or {}
    test = a.get("test") or {}
    os_ = a.get("os") or {}
    regular = a.get("regular")
    return {
        "alpha_id": a["id"],
        "type": a.get("type"),
        "status": a.get("status"),
        "stage": a.get("stage"),
        "grade": a.get("grade"),
        "origin": a.get("origin"),
        "author": a.get("author"),
        "name": a.get("name"),
        "category": _text(a.get("category")) if not isinstance(a.get("category"), dict) else dumps(a["category"]),
        "color": a.get("color"),
        "favorite": _bool(a.get("favorite")),
        "hidden": _bool(a.get("hidden")),
        "tags_json": dumps(a.get("tags")),
        "classifications_json": dumps(a.get("classifications")),
        "date_created": to_utc(a.get("dateCreated")),
        "date_modified": to_utc(a.get("dateModified")),
        "date_submitted": to_utc(a.get("dateSubmitted")),
        "instrument_type": s.get("instrumentType"),
        "region": s.get("region"),
        "universe": s.get("universe"),
        "delay": s.get("delay"),
        "decay": s.get("decay"),
        "neutralization": s.get("neutralization"),
        "truncation": s.get("truncation"),
        "pasteurization": s.get("pasteurization"),
        "unit_handling": s.get("unitHandling"),
        "nan_handling": s.get("nanHandling"),
        "max_trade": s.get("maxTrade"),
        "max_position": s.get("maxPosition"),
        "language": s.get("language"),
        "visualization": _bool(s.get("visualization")),
        "test_period": s.get("testPeriod"),
        "start_date": s.get("startDate"),
        "end_date": s.get("endDate"),
        "simulation_mode": s.get("simulationMode"),
        "selection_handling": s.get("selectionHandling"),
        "selection_limit": s.get("selectionLimit"),
        "regular_code": _code(regular) if isinstance(regular, dict) else regular,
        "combo_code": _code(a.get("combo")),
        "selection_code": _code(a.get("selection")),
        "description": _first_description(a),
        "operator_count": _code(regular, "operatorCount"),
        "is_sharpe": is_.get("sharpe"),
        "is_fitness": is_.get("fitness"),
        "is_turnover": is_.get("turnover"),
        "is_returns": is_.get("returns"),
        "is_drawdown": is_.get("drawdown"),
        "is_margin": is_.get("margin"),
        "is_pnl": is_.get("pnl"),
        "is_book_size": is_.get("bookSize"),
        "is_long_count": is_.get("longCount"),
        "is_short_count": is_.get("shortCount"),
        "is_self_correlation": is_.get("selfCorrelation"),
        "is_prod_correlation": is_.get("prodCorrelation"),
        "test_sharpe": test.get("sharpe"),
        "test_fitness": test.get("fitness"),
        "os_start_date": os_.get("startDate"),
        "os_is_sharpe_ratio": os_.get("osISSharpeRatio"),
        "os_pre_close_sharpe_ratio": os_.get("preCloseSharpeRatio"),
        "parent_id": a.get("parent"),
        "children_json": dumps(a.get("children")),
        "osmosis_points": a.get("osmosisPoints") if type(a.get("osmosisPoints")) is int else None,
        "raw_ref": raw_ref,
    }


def _first_description(a: dict[str, Any]) -> Any:
    for key in ("regular", "combo", "selection"):
        block = a.get(key)
        if isinstance(block, dict) and block.get("description"):
            return block["description"]
    return None


def alpha_stat_rows(a: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """IS / TRAIN / TEST blocks, plus any nested sub-blocks that carry stats (e.g. glbAmer)."""
    for key, period in STAT_PERIODS.items():
        block = a.get(key)
        if not isinstance(block, dict):
            continue
        yield _stat_row(a["id"], period, "all", block)
        for subset, sub in block.items():
            if isinstance(sub, dict) and any(k in sub for k in ("sharpe", "pnl")):
                yield _stat_row(a["id"], period, subset, sub)


def _stat_row(alpha_id: str, period: str, subset: str, block: dict[str, Any]) -> dict[str, Any]:
    row = {"alpha_id": alpha_id, "period": period, "subset": subset}
    row.update({column: block.get(field) for field, column in STAT_FIELDS.items()})
    return row


def alpha_check_rows(a: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for key, phase in (("is", "IS"), ("os", "OS")):
        block = a.get(key)
        checks = block.get("checks") if isinstance(block, dict) else None
        seen: set[str] = set()
        for i, check in enumerate(checks or []):
            if not isinstance(check, dict):
                continue
            name = str(check.get("name") or f"UNNAMED_{i}")
            if name in seen:
                name = f"{name}_{i}"
            seen.add(name)
            yield {
                "alpha_id": a["id"],
                "phase": phase,
                "name": name,
                "result": check.get("result"),
                "limit_value": _number(check.get("limit")),
                "value": _number(check.get("value")),
                "raw_json": dumps(check),
            }


def _number(value: Any) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
