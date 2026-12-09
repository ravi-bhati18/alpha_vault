"""Optional researcher: Claude reads what the agent has learned and writes new idea templates.

One API call per run. The reply is validated exactly like hand-written ideas (syntax, operators
you actually have, placeholders), and only valid, new templates are saved to ideas/claude_*.yaml.
The agent works without this; it only widens the search over time.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from vault.agent.ideas import GROUPS_TOKEN, Idea, idea_errors, load_ideas
from vault.agent.settings import get_path
from vault.config import PROJECT_ROOT

SYSTEM = """You design alpha idea templates for a WorldQuant BRAIN research agent.

The agent fills your templates with real data fields and simulates them, so write templates, not
finished alphas. Rules:
- Use only operators from the operator list you are given, with the argument order shown there.
- Placeholders: {x} = a data field already wrapped for missing values; {f} = the raw field id;
  {y} = another field of the same dataset; {expr} = an existing alpha to improve (refine ideas only);
  any other {name} must be listed in params with its candidate values. The value "$groups" means
  the group fields of the region (industry, subindustry, sector, market, country).
- kind "probe" is a cheap first look at a new field, "expand" is tried only on fields that already
  showed signal, "refine" wraps a promising alpha and must contain {expr}.
- Every idea needs an economic hypothesis in one sentence: why should this predict returns?
- Aim for ideas unlike the existing ones and unlike each other. The goal is alphas with low
  correlation to the user's submitted alphas, so prefer structures and data categories the track
  record shows are under-used, and keep expressions simple (few operators).
- For refine ideas, set fixes to the platform checks the idea is meant to repair."""

SCHEMA = {
    "type": "object",
    "properties": {
        "ideas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "short snake_case name"},
                    "kind": {"type": "string", "enum": ["probe", "expand", "refine"]},
                    "template": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "params": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"name": {"type": "string"},
                                           "values": {"type": "array", "items": {"type": "string"}}},
                            "required": ["name", "values"],
                            "additionalProperties": False,
                        },
                    },
                    "categories": {"type": "array", "items": {"type": "string"},
                                   "description": "dataset categories this applies to; empty = all"},
                    "field_types": {"type": "array", "items": {"type": "string", "enum": ["MATRIX", "VECTOR"]}},
                    "fixes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "kind", "template", "hypothesis", "params", "categories", "field_types", "fixes"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ideas"],
    "additionalProperties": False,
}


class ResearcherError(RuntimeError):
    pass


def build_context(conn: sqlite3.Connection, ideas: list[Idea], n: int) -> str:
    q = lambda sql, *a: conn.execute(sql, a).fetchall()  # noqa: E731
    lines = [f"Write {n} new idea templates.", "", "## Operators available (name: definition)"]
    lines += [f"- {r[0]}: {((r[1] or '').splitlines() or [''])[0][:110]}" for r in q("SELECT name, definition FROM operators ORDER BY category, name")]

    lines += ["", "## Existing ideas and their track record (simulations / with signal / passing or better)"]
    stats = {r[0]: r[1:] for r in q(
        "SELECT idea_id, COUNT(*), SUM(verdict IN ('signal','promising','passing','correlated','checking','check_failed','unverified','ready')), "
        "SUM(verdict IN ('passing','correlated','checking','check_failed','unverified','ready')) FROM agent_candidates "
        "WHERE status = 'done' GROUP BY 1")}
    for idea in ideas:
        s = stats.get(idea.id, (0, 0, 0))
        lines.append(f"- [{idea.kind}] {idea.id}: {idea.template}   ({s[0]} / {s[1] or 0} / {s[2] or 0})")

    lines += ["", "## Dataset categories in scope (category: datasets, fields)"]
    lines += [f"- {r[0]}: {r[1]} datasets, {r[2]} fields" for r in q(
        "SELECT d.category_id, COUNT(DISTINCT d.dataset_id), SUM(d.field_count) FROM datasets d "
        "JOIN (SELECT DISTINCT region, delay, universe FROM agent_arms) t USING (region, delay, universe) "
        "GROUP BY 1 ORDER BY 3 DESC")]

    lines += ["", "## Datasets where the agent found most signal (dataset, region: simulations, with signal)"]
    lines += [f"- {r[0]} ({r[1]}): {r[2]}, {r[3]}  {str(r[4] or '')[:90]}" for r in q(
        "SELECT a.dataset_id, a.region, a.pulls, a.wins, d.name FROM agent_arms a LEFT JOIN datasets d "
        "ON d.dataset_id = a.dataset_id AND d.region = a.region AND d.delay = a.delay AND d.universe = a.universe "
        "WHERE a.pulls >= 8 ORDER BY 1.0 * a.wins / a.pulls DESC, a.pulls DESC LIMIT 15")]

    lines += ["", "## Datasets not explored yet (name: description)"]
    lines += [f"- {r[0]} [{r[1]}]: {str(r[2] or '')[:160]}" for r in q(
        "SELECT d.name, d.category_id, d.description FROM agent_arms a JOIN datasets d ON d.dataset_id = a.dataset_id "
        "AND d.region = a.region AND d.delay = a.delay AND d.universe = a.universe "
        "WHERE a.pulls = 0 ORDER BY d.value_score DESC, RANDOM() LIMIT 15")]

    lines += ["", "## Best results so far (score = min(sharpe/limit, fitness/limit); failed checks)"]
    lines += [f"- {r[0]:.2f} | sharpe {r[1]} fitness {r[2]} turnover {r[3]} | fails: {r[4] or '-'} | {r[5][:170]}" for r in q(
        "SELECT score, sharpe, fitness, turnover, fails, expression FROM agent_candidates WHERE status = 'done' "
        "AND score IS NOT NULL ORDER BY score DESC LIMIT 15")]

    lines += ["", "## Checks that most often stop a promising alpha"]
    fails: dict[str, int] = {}
    for (text,) in q("SELECT fails FROM agent_candidates WHERE verdict = 'promising' AND fails != ''"):
        for name in text.split(","):
            fails[name] = fails.get(name, 0) + 1
    lines += [f"- {name}: {count}" for name, count in sorted(fails.items(), key=lambda kv: -kv[1])[:8]]
    return "\n".join(lines)


def _value(text: str) -> Any:
    if text == GROUPS_TOKEN:
        return text
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def to_ideas(raw: list[dict[str, Any]], known_operators: set[str], existing: list[Idea], source: str) -> tuple[list[Idea], list[str]]:
    seen_templates = {"".join(i.template.split()) for i in existing}
    seen_ids = {i.id for i in existing}
    accepted, rejected = [], []
    for item in raw:
        params: dict[str, Any] = {}
        for p in item.get("params") or []:
            values = [_value(v) for v in p.get("values") or []]
            params[p["name"]] = GROUPS_TOKEN if values == [GROUPS_TOKEN] else values
        fields = {}
        if item.get("categories"):
            fields["categories"] = list(item["categories"])
        if item.get("field_types"):
            fields["types"] = list(item["field_types"])
        idea_id = "c_" + "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(item.get("id", "idea")).lower())
        while idea_id in seen_ids:
            idea_id += "_2"
        idea = Idea(idea_id, str(item.get("kind")), str(item.get("template", "")), params=params, fields=fields,
                    fixes=list(item.get("fixes") or []), hypothesis=str(item.get("hypothesis", "")), source=source)
        errors = idea_errors(idea, known_operators)
        key = "".join(idea.template.split())
        if key in seen_templates:
            errors.append("same template as an existing idea")
        if errors:
            rejected.append(f"{idea.template}: {'; '.join(errors)}")
            continue
        seen_templates.add(key)
        seen_ids.add(idea_id)
        accepted.append(idea)
    return accepted, rejected


def ask_claude(context: str, model: str, effort: str) -> list[dict[str, Any]]:
    try:
        import anthropic
    except ImportError:
        raise ResearcherError("The `anthropic` package is not installed. Run: pip install anthropic") from None

    client = anthropic.Anthropic()
    request = dict(
        model=model, max_tokens=16000, system=SYSTEM,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": context}],
    )
    try:
        try:
            # Server-side fallback: if a safety classifier declines, the same request is re-run
            # on a fallback model inside this one call.
            response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request)
        except anthropic.BadRequestError:
            response = client.messages.create(**request)
    except anthropic.AuthenticationError:
        raise ResearcherError("No valid Claude API credentials. Set ANTHROPIC_API_KEY (or run `ant auth login`).") from None
    except anthropic.RateLimitError:
        raise ResearcherError("Claude API rate limit reached; try again in a minute.") from None
    except anthropic.APIStatusError as exc:
        raise ResearcherError(f"Claude API error {exc.status_code}: {exc.message}") from None
    except anthropic.APIConnectionError:
        raise ResearcherError("Could not reach the Claude API (network).") from None

    if response.stop_reason == "refusal":
        raise ResearcherError("Claude declined this request.")
    if response.stop_reason == "max_tokens":
        raise ResearcherError("Claude's reply was cut off; lower llm.ideas_per_call.")
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        return list(json.loads(text).get("ideas") or [])
    except (ValueError, AttributeError):
        raise ResearcherError("Claude's reply was not valid JSON.") from None


def ask_providers(config: dict[str, Any]):
    """The same question put to the provider list of the research lane (`research.providers`): free keys work."""
    def ask(context: str, _model: str, _effort: str) -> list[dict[str, Any]]:
        from vault.agent.llm import LLMError, build_chain
        chain = build_chain(get_path(config, "research", {}) or {})
        if not chain.providers:
            raise ResearcherError("No AI provider is set up. Add a key on the Settings tab (AI providers).")
        try:
            reply = chain.ask_json(SYSTEM, context, SCHEMA, "plan")
        except LLMError as exc:
            raise ResearcherError(f"No AI provider answered: {str(exc)[:300]}") from None
        return [i for i in ((reply.data or {}).get("ideas") or []) if isinstance(i, dict)]
    return ask


def ideate(conn: sqlite3.Connection, config: dict[str, Any], n: int | None = None,
           directory: Path | None = None, ask=None) -> dict[str, Any]:
    """Generate, validate and save new ideas. Returns a summary for the CLI / dashboard.
    `llm.provider`: claude = one call to the Claude API (needs ANTHROPIC_API_KEY); providers = the research
    lane's provider list."""
    via = str(get_path(config, "llm.provider", "claude"))
    if ask is None:
        ask = ask_providers(config) if via == "providers" else ask_claude
    directory = directory or PROJECT_ROOT / "ideas"
    known = {r[0] for r in conn.execute("SELECT name FROM operators")}
    existing, _ = load_ideas(known, directory)
    n = n or int(get_path(config, "llm.ideas_per_call", 8))
    raw = ask(build_context(conn, existing, n), str(get_path(config, "llm.model", "claude-opus-5-5")),
              str(get_path(config, "llm.effort", "medium")))
    source = f"{'llm' if via == 'providers' else 'claude'}_{datetime.now():%Y%m%d_%H%M%S}"
    accepted, rejected = to_ideas(raw, known, existing, source)
    path = None
    if accepted:
        path = directory / f"{source}.yaml"
        doc = {"ideas": [{"id": i.id, "kind": i.kind, "hypothesis": i.hypothesis, "template": i.template,
                          **({"params": i.params} if i.params else {}), **({"fields": i.fields} if i.fields else {}),
                          **({"fixes": i.fixes} if i.fixes else {})} for i in accepted]}
        path.write_text(f"# Written by {'an AI provider' if via == 'providers' else 'the Claude researcher'}; "
                        "validated against your operators.\n"
                        + yaml.safe_dump(doc, sort_keys=False, width=110, allow_unicode=True), encoding="utf-8")
    return {"requested": n, "received": len(raw), "accepted": [i.id for i in accepted], "rejected": rejected,
            "file": str(path) if path else None}
