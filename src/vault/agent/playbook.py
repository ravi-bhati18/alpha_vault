"""The research playbook and the offline planner / reviewer.

`knowledge/playbook.yaml` holds documented return mechanisms, each tied to a kind of data and to
the transformation that fits it. The LLM researcher gets them as background. When no LLM can be
reached, `offline_plan` and `offline_review` keep the agent working with the same recipes and
plain rules, so running out of LLM quota never stops research. Offline results go through exactly
the same overfitting guard as LLM results.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any

import yaml

from vault.config import PROJECT_ROOT

# First match wins. Text is "field_id | description", lower-cased.
KIND_RULES: tuple[tuple[str, re.Pattern], ...] = tuple((kind, re.compile(pattern)) for kind, pattern in (
    ("estimate_revision", r"revis|upgrade|downgrade|estimate change|change in (the )?(estimate|recommendation|consensus)|raised|lowered"),
    ("surprise", r"surprise|\bsue\b|unexpected|actual (minus|less|vs)|beat|\bmiss"),
    ("short_interest", r"short interest|shorted|short volume|utili[sz]ation|borrow|lendable|on loan|days to cover"),
    ("option_implied", r"implied vol|\biv\b|iv_|_iv|skew|put|call\b|option|open interest"),
    ("sentiment", r"sentiment|tone|bullish|bearish|polarity|optimis|pessimis"),
    ("news_event", r"news|headline|article|mention|buzz|attention|number of (stories|events|posts)|event count"),
    ("holdings", r"holding|ownership|institution|insider|13f|shares held|buyback|stake"),
    ("analyst_estimate", r"estimate|forecast|consensus|target price|recommendation|guidance|analyst"),
    ("fundamental_flow", r"growth|change in|year over year|yoy|cash flow|accrual|capex|capital expenditure|issuance"),
    ("valuation", r"yield|to price|price to|book to|to book|earnings to|multiple|\bev\b"),
    ("risk_factor", r"\bbeta\b|volatility|risk|factor exposure|residual|loading"),
    ("liquidity", r"volume|turnover|spread|liquidity|\badv\b|number of trades"),
    ("model_score", r"score|rank|rating|quantile|percentile|prediction|signal|model|probability"),
))
CATEGORY_DEFAULT = {"analyst": "analyst_estimate", "fundamental": "fundamental_level", "model": "model_score",
                    "news": "news_event", "sentiment": "sentiment", "socialmedia": "sentiment", "option": "option_implied",
                    "shortinterest": "short_interest", "institutions": "holdings", "insiders": "holdings",
                    "risk": "risk_factor", "pv": "price", "macro": "macro", "earnings": "surprise"}


def load_playbook(root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    path = root / "knowledge" / "playbook.yaml"
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [r for r in data.get("recipes") or [] if isinstance(r, dict) and r.get("id") and r.get("templates")]


def guess_kind(field_id: str, description: str | None, category: str | None) -> str:
    text = f"{field_id} | {description or ''}".lower()
    for kind, pattern in KIND_RULES:
        if pattern.search(text):
            return kind
    return CATEGORY_DEFAULT.get(category or "", "other")


def recipes_for(playbook: list[dict[str, Any]], kinds: list[str]) -> list[dict[str, Any]]:
    return [r for r in playbook if set(r.get("kinds") or []) & set(kinds)]


def prompt_lines(playbook: list[dict[str, Any]], kinds: list[str], limit: int = 6) -> list[str]:
    return [f"- {r['title']} ({', '.join(r['kinds'])}): {r['mechanism']} Typical form: {r['templates'][0]}"
            for r in recipes_for(playbook, kinds)[:limit]]


def atom(field: dict[str, Any], atoms: dict[str, str]) -> str:
    template = atoms.get(field["type"]) or ("ts_backfill(vec_avg({f}), 120)" if field["type"] == "VECTOR" else "ts_backfill({f}, 120)")
    return template.replace("{f}", field["field_id"])


def offline_plan(fields: list[dict[str, Any]], category: str | None, playbook: list[dict[str, Any]],
                 atoms: dict[str, str], group: str, n_hyp: int, n_expr: int, used_titles: set[str]) -> dict[str, Any]:
    """A plan in the same shape the LLM returns, built from recipes that match each field's kind."""
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for f in sorted(fields, key=lambda f: (f.get("mine", False), -(f.get("coverage") or 0))):
        by_kind.setdefault(guess_kind(f["field_id"], f.get("description"), category), []).append(f)
    hypotheses: list[dict[str, Any]] = []
    depth = 0
    while len(hypotheses) < n_hyp and depth < 3:           # round-robin over kinds, at most 3 fields per kind
        added = False
        for kind, members in by_kind.items():
            if depth >= len(members) or len(hypotheses) >= n_hyp:
                continue
            f = members[depth]
            for recipe in recipes_for(playbook, [kind])[:1]:
                title = f"{recipe['title']}: {f['field_id']}"
                if title in used_titles:
                    continue
                x = atom(f, atoms)
                negative = all(str(t).lstrip().startswith("-") for t in recipe["templates"])
                hypotheses.append({
                    "title": title, "mechanism": recipe["mechanism"],
                    "fields": [{"field_id": f["field_id"], "kind": kind, "measures": (f.get("description") or "")[:110]}],
                    "expected_sign": "negative" if negative else "positive",
                    "expected_turnover": recipe.get("turnover", "medium"), "refute_if": recipe.get("refute_if", ""),
                    "expressions": [{"expr": str(t).replace("{x}", x).replace("{g}", group), "why": recipe["id"],
                                     "neutralization": "", "decay": -1} for t in recipe["templates"][:n_expr]]})
                added = True
        if not added and depth >= max((len(m) for m in by_kind.values()), default=0):
            break
        depth += 1
    kinds = sorted(by_kind)
    return {"dataset_view": {"mechanism": "Offline plan from the playbook (no LLM reachable): recipes matched to "
                                          f"field kinds {', '.join(kinds) or 'none'}.",
                             "horizon": "", "prior": 3, "worth_researching": bool(hypotheses)},
            "hypotheses": hypotheses}


def _fix(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Follow-ups aimed at the check that failed, never a sign flip."""
    expr, fails, out = row["expression"], row.get("fails") or "", []
    if "HIGH_TURNOVER" in fails or (row.get("turnover") or 0) > 0.4:
        out.append({"expr": f"ts_decay_linear({expr}, 10)", "why": "lower turnover", "neutralization": "", "decay": -1})
    if "CONCENTRATED_WEIGHT" in fails:
        out.append({"expr": f"rank({expr})", "why": "spread the weight", "neutralization": "", "decay": -1})
    if "LOW_SUB_UNIVERSE_SHARPE" in fails:
        out.append({"expr": f"group_neutralize({expr}, bucket(rank(cap), range='0,1,0.25'))", "why": "neutralise size",
                    "neutralization": "", "decay": -1})
    if not out and "LOW_FITNESS" in fails:
        out.append({"expr": expr, "why": "smoother positions", "neutralization": "", "decay": 6})
    return out[:2]


def offline_review(hypotheses: list[dict[str, Any]], may_follow: bool) -> dict[str, Any]:
    """Rule-based judgement in the reviewer's reply shape. `hypotheses`: [{hyp_id, rows: [...]}] where
    each row has expression, sharpe, score, turnover, fails."""
    judged = []
    for hyp in hypotheses:
        rows = [r for r in hyp["rows"] if r.get("sharpe") is not None]
        if not rows:
            judged.append({"hyp_id": hyp["hyp_id"], "status": "refuted", "note": "no simulation finished", "follow_ups": []})
            continue
        positive = sum(r["sharpe"] > 0 for r in rows)
        strong = sum((r.get("score") or 0) >= 0.5 for r in rows)
        best = max(rows, key=lambda r: r.get("score") or -9)
        top = best.get("score") or 0.0
        middle = statistics.median(r["sharpe"] for r in rows)
        if top >= 0.7 and strong >= 2 and positive >= 0.6 * len(rows):
            status = "confirmed" if top >= 1.0 else "mixed"
        elif top >= 0.7:
            status = "suspect"
        else:
            status = "refuted"
        note = (f"rule-based: {positive}/{len(rows)} implementations positive, {strong} with score >= 0.5, "
                f"best score {top:.2f}, median sharpe {middle:.2f}")
        judged.append({"hyp_id": hyp["hyp_id"], "status": status, "note": note,
                       "follow_ups": _fix(best) if (may_follow and status == "mixed") else []})
    return {"hypotheses": judged, "lessons": [], "lesson_votes": [], "dataset_status": "continue",
            "summary": "Reviewed by rules (no LLM reachable)."}
