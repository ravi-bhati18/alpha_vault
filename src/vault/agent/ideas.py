"""Idea library: YAML templates the agent turns into concrete expressions.

Ideas are data, so the library is updated by dropping a file into ideas/ (by hand, or written
by the optional Claude researcher). Each idea is validated against the operators you actually
have before it is ever simulated.
"""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml

from vault.analysis.expr import parse
from vault.config import PROJECT_ROOT

KINDS = ("probe", "expand", "refine")
BUILTIN_PLACEHOLDERS = {"x", "y", "f", "expr"}
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
GROUPS_TOKEN = "$groups"


@dataclass
class Idea:
    id: str
    kind: str
    template: str
    params: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, list[Any]] = field(default_factory=dict)
    fields: dict[str, list[str]] = field(default_factory=dict)
    fixes: list[str] = field(default_factory=list)
    hypothesis: str = ""
    weight: float = 1.0
    source: str = "core"

    @property
    def needs_pair(self) -> bool:
        return "{y}" in self.template

    def matches_field(self, field_type: str | None, category: str | None, dataset_id: str | None) -> bool:
        f = self.fields
        if f.get("types") and field_type not in f["types"]:
            return False
        if f.get("categories") and category not in f["categories"]:
            return False
        if f.get("datasets") and dataset_id not in f["datasets"]:
            return False
        return True

    def param_sets(self, groups: list[str]) -> Iterator[dict[str, Any]]:
        """Every combination of the idea's params ({} when it has none)."""
        names = list(self.params)
        values = []
        for name in names:
            v = self.params[name]
            values.append(list(groups) if v == GROUPS_TOKEN else list(v) if isinstance(v, list) else [v])
        for combo in itertools.product(*values):
            yield dict(zip(names, combo))

    def setting_sets(self) -> Iterator[dict[str, Any]]:
        """Each setting override on its own ({} when the idea changes no setting)."""
        if not self.settings:
            yield {}
            return
        for key, values in self.settings.items():
            for value in values:
                yield {key: value}

    def render(self, **subs: Any) -> str:
        out = self.template
        for key, value in subs.items():
            out = out.replace("{" + key + "}", str(value))
        return out


def idea_errors(idea: Idea, known_operators: set[str]) -> list[str]:
    errors = []
    if idea.kind not in KINDS:
        errors.append(f"kind must be one of {KINDS}")
    names = set(PLACEHOLDER.findall(idea.template))
    unknown = names - BUILTIN_PLACEHOLDERS - set(idea.params)
    if unknown:
        errors.append(f"placeholders without values: {sorted(unknown)}")
    if idea.kind == "refine" and "expr" not in names:
        errors.append("a refine idea must contain {expr}")
    if idea.kind != "refine" and not names & {"x", "f"}:
        errors.append("a probe/expand idea must contain {x} or {f}")
    # Parse with harmless stand-ins to check syntax and operator names.
    sample = idea.render(x="close", y="open", f="close", expr="close",
                         **{k: (v[0] if isinstance(v, list) and v else "industry" if v == GROUPS_TOKEN else v)
                            for k, v in idea.params.items()})
    parsed = parse(sample)
    errors += parsed.errors
    missing = sorted(set(parsed.operators) - known_operators)
    if missing and known_operators:
        errors.append(f"operators you do not have: {missing}")
    return errors


def _from_dict(d: dict[str, Any], source: str) -> Idea:
    return Idea(
        id=str(d["id"]), kind=str(d.get("kind", "expand")), template=str(d["template"]),
        params=dict(d.get("params") or {}), settings={k: list(v) for k, v in (d.get("settings") or {}).items()},
        fields={k: list(v) for k, v in (d.get("fields") or {}).items()}, fixes=list(d.get("fixes") or []),
        hypothesis=str(d.get("hypothesis") or ""), weight=float(d.get("weight", 1.0)), source=source,
    )


def load_ideas(known_operators: set[str], directory: Path | None = None) -> tuple[list[Idea], list[str]]:
    """Load every ideas/*.yaml. Returns (valid ideas, problems found)."""
    directory = directory or PROJECT_ROOT / "ideas"
    ideas: dict[str, Idea] = {}
    problems: list[str] = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            problems.append(f"{path.name}: {exc}")
            continue
        for raw in data.get("ideas") or []:
            try:
                idea = _from_dict(raw, path.stem)
            except (KeyError, TypeError, ValueError) as exc:
                problems.append(f"{path.name}: bad idea entry ({exc})")
                continue
            errors = idea_errors(idea, known_operators)
            if errors:
                problems.append(f"{path.name}:{idea.id}: {'; '.join(errors)}")
            elif idea.id in ideas:
                problems.append(f"{path.name}:{idea.id}: duplicate id, ignored")
            else:
                ideas[idea.id] = idea
    return list(ideas.values()), problems


def save_ideas_to_db(conn: sqlite3.Connection, ideas: list[Idea], now: str) -> None:
    for idea in ideas:
        spec = {"params": idea.params, "settings": idea.settings, "fields": idea.fields, "fixes": idea.fixes,
                "weight": idea.weight}
        conn.execute(
            """INSERT INTO agent_ideas(idea_id, source, kind, hypothesis, template, spec_json, enabled, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 1, ?)
               ON CONFLICT(idea_id) DO UPDATE SET source=excluded.source, kind=excluded.kind,
                   hypothesis=excluded.hypothesis, template=excluded.template, spec_json=excluded.spec_json""",
            (idea.id, idea.source, idea.kind, idea.hypothesis, idea.template, json.dumps(spec), now),
        )
