"""Nugget lane: curated templates x data nuggets, sampled for diversity.

An alpha is TEMPLATE(NUGGET(cleaned fields)). The library is knowledge/templates.yaml (curated from my
notes of the community AIRS threads and my own tests) plus knowledge/templates_posts.yaml (every usable
expression of the 111 posts, rewritten by `vault templates import`).

Where the data comes from is drawn least-used first (dataset, data category, field, neutralization, decay):
that is what keeps the alphas different from each other and from my book. WHICH template and nugget form is
used is steered by results: each has a hit rate (share of its simulations with a signal), new ones start at
the lane's average, and the weight is hit rate over the lane's average, damped by how often it was used.
A template that only fails on BRAIN is switched off. Results are judged like every other alpha: per field
one finalist, then the overfitting guard.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from vault.config import PROJECT_ROOT

if TYPE_CHECKING:
    from vault.agent.engine import Engine, Target

logger = logging.getLogger(__name__)

# Counterpart words in field names: a field with one and a field with the other, otherwise identical,
# are two sides of one thing (data_nuggets.md, method step 3).
OPPOSITES = [("call", "put"), ("buy", "sell"), ("ask", "bid"), ("up", "down"), ("pos", "neg"), ("positive", "negative"),
             ("bull", "bear"), ("bullish", "bearish"), ("created", "removed"), ("mean", "median"), ("high", "low"),
             ("long", "short"), ("open", "close"), ("in", "out"), ("inflow", "outflow"), ("growth", "value"),
             ("actual", "estimate"), ("est", "act"), ("max", "min"), ("first", "last"), ("upgrade", "downgrade"),
             ("increase", "decrease"), ("gain", "loss"), ("asset", "liability"), ("assets", "liabilities")]
_OPP = {a: b for a, b in OPPOSITES} | {b: a for a, b in OPPOSITES}
_SLOT = re.compile(r"\{([A-Za-z0-9_]+)\}")
_CALL = re.compile(r"([a-z_][a-z0-9_]*)\s*\(")


@lru_cache(maxsize=4)
def _read(path: str) -> dict[str, Any]:
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("template library not readable: %s", exc)
        return {}


def load_library(known_ops: set[str], path: Path | None = None) -> dict[str, Any]:
    """The library with entries whose operators I do not have removed."""
    path = path or PROJECT_ROOT / "knowledge" / "templates.yaml"
    raw = _read(str(path))
    posts = _read(str(path.with_name("templates_posts.yaml"))) if path.with_name("templates_posts.yaml").exists() else {}
    def usable(items: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
        out = []
        for item in items or []:
            missing = set(_CALL.findall(item.get("expr", ""))) - known_ops
            if not item.get("id") or not item.get("expr") or missing:
                if missing:
                    logger.info("%s %s skipped: operators not available: %s", kind, item.get("id"), ", ".join(sorted(missing)))
                continue
            out.append(item)
        return out
    clean = raw.get("clean") or {}
    imported = {kind: [{**t, "imported": True} for t in usable(posts.get(kind), kind)] for kind in ("templates", "blends")}
    return {"nuggets": usable(raw.get("nuggets"), "nugget"),
            "templates": usable(raw.get("templates"), "template") + imported["templates"],
            "blends": usable(raw.get("blends"), "blend") + imported["blends"],
            "windows": [int(w) for w in clean.get("backfill_windows") or [60, 120]],
            "vector_ops": [op for op in clean.get("vector_ops") or ["vec_avg"] if op in known_ops] or ["vec_avg"]}


def counterpart(field_id: str, others: set[str]) -> str | None:
    """Another field of the dataset whose name differs only by a counterpart word (call / put, up / down ...)."""
    tokens = re.split(r"(_|\d+)", field_id)
    for i, tok in enumerate(tokens):
        swap = _OPP.get(tok.lower())
        if swap:
            candidate = "".join(tokens[:i] + [swap] + tokens[i + 1:])
            if candidate in others:
                return candidate
    return None


def fill(expr: str, values: dict[str, Any]) -> str:
    return _SLOT.sub(lambda m: str(values.get(m.group(1), m.group(0))), expr)


class NuggetLane:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.lib = load_library(engine.known_ops)

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"lanes.{key}", default)

    def ready(self) -> bool:
        return bool(self.c("nugget", True) and self.lib["nuggets"] and self.lib["templates"])

    # -- how often each choice was used: the less, the more likely next ------------------------------

    def usage(self) -> dict[str, Counter]:
        use: dict[str, Counter] = defaultdict(Counter)
        hit_score = float(self.c("nugget_hit_score", 0.45))
        for pattern, dataset_id, neut, decay, status, score in self.conn.execute(
                "SELECT pattern, dataset_id, json_extract(settings_json, '$.neutralization'), "
                "json_extract(settings_json, '$.decay'), status, score FROM agent_candidates WHERE lane = 'nugget'"):
            parts = (pattern or "").split("|")
            if len(parts) >= 2:
                use["nugget"][parts[0]] += 1
                use["template"][parts[1]] += 1
                for kind, key in (("nugget", parts[0]), ("template", parts[1])):
                    if status == "done" and score is not None:
                        use[f"{kind}_done"][key] += 1
                        use[f"{kind}_hit"][key] += abs(score) >= hit_score
                    elif status == "failed":
                        use[f"{kind}_fail"][key] += 1
            use["dataset"][dataset_id] += 1
            use["neutralization"][neut] += 1
            use["decay"][decay] += 1
        # every lane counts for categories and neutralization: the nugget lane fills what the others leave empty
        for category, n in self.conn.execute(
                "SELECT d.category_id, COUNT(*) FROM agent_candidates c JOIN (SELECT DISTINCT dataset_id, category_id FROM datasets) d "
                "ON d.dataset_id = c.dataset_id WHERE c.sim_day >= date('now', '-14 day') GROUP BY 1"):
            use["category"][category] += n
        for neut, n in self.conn.execute(
                "SELECT json_extract(settings_json, '$.neutralization'), COUNT(*) FROM agent_candidates "
                "WHERE sim_day >= date('now', '-14 day') GROUP BY 1"):
            use["all_neutralization"][neut] += n
        return use

    def pick(self, items: list[Any], counts: Counter, key=lambda x: x, power: float = 1.0, quality=None,
             kind: str = "") -> Any:
        """Draw one item, weight quality / (1 + times used) ^ power: unused choices come first; with a
        `quality` function, choices that gave results come more often."""
        taste = self.e.variety.taste if kind else (lambda _k, _n: 1.0)       # this installation's own preference
        weights = [(quality(key(i)) if quality else 1.0) * taste(kind, key(i)) / (1.0 + counts[key(i)]) ** power for i in items]
        if not any(w > 0 for w in weights):
            weights = [1.0] * len(items)
        return self.e.rng.choices(items, weights=weights, k=1)[0]

    def quality(self, kind: str, use: dict[str, Counter]):
        """Hit rate of a template or nugget form relative to the lane's average (a new one counts as average).
        `nugget_steer` is the exponent: 0 = results are ignored, 1 = proportional. Only failures = switched off."""
        done, hit, fail = use[f"{kind}_done"], use[f"{kind}_hit"], use[f"{kind}_fail"]
        steer = float(self.c("nugget_steer", 1.0))
        base = (sum(hit.values()) + 1.0) / (sum(done.values()) + 10.0)

        def value(key: str) -> float:
            if fail[key] >= int(self.c("nugget_max_failures", 3)) and not done[key]:
                return 0.0
            return (((hit[key] + 1.0) / (done[key] + 1.0 / base)) / base) ** steer
        return value

    # -- building ----------------------------------------------------------------------------------

    def clean(self, field: dict[str, Any], raw: bool = False) -> str:
        atom = field["field_id"]
        if field["type"] == "VECTOR":
            atom = f"{self.e.rng.choice(self.lib['vector_ops'])}({atom})"
        if raw:
            return atom
        slow = getattr(self, "_slow", None)          # a region playbook: one window for data that changes quarterly
        if slow and field.get("category") in slow[0]:
            return f"ts_backfill({atom}, {slow[1]})"
        return f"ts_backfill({atom}, {self.e.rng.choice(self.lib['windows'])})"

    def nugget(self, fields: list[dict[str, Any]], use: dict[str, Counter]) -> tuple[str, dict[str, Any], list[dict[str, Any]]] | None:
        """(expression, nugget form, fields used) from the fields of one dataset."""
        by_id = {f["field_id"]: f for f in fields}
        tried = use["field"]
        first = self.pick(fields, tried, key=lambda f: f["field_id"])
        partner_id = counterpart(first["field_id"], set(by_id))
        forms = [n for n in self.lib["nuggets"] if n.get("fields", 1) == 1
                 or (len(fields) >= 2 and (n.get("pair") != "opposite" or partner_id))]
        if not forms:
            return None
        form = self.pick(forms, use["nugget"], key=lambda n: n["id"], power=0.5, quality=self.quality("nugget", use),
                         kind="nugget")
        if form.get("fields", 1) == 1:
            return fill(form["expr"], {"a": self.clean(first, bool(form.get("raw")))}), form, [first]
        if partner_id and form.get("pair") in ("opposite", "related", "any"):
            second = by_id[partner_id]
        else:
            others = [f for f in fields if f["field_id"] != first["field_id"]]
            second = self.pick(others, tried, key=lambda f: f["field_id"])
        return fill(form["expr"], {"a": self.clean(first), "b": self.clean(second)}), form, [first, second]

    def fill_target(self, target: "Target", want: int, usable: list[dict[str, Any]]) -> int:
        if not self.ready() or want <= 0 or not usable:
            return 0
        rng = self.e.rng
        profile = self.e.playbook(target.combo.region, target.combo.delay)
        self._slow = (set(profile.get("slow_categories") or []), int(profile["slow_window"])) if profile and profile.get("slow_window") else None
        use = self.usage()
        use["field"] = Counter(dict(self.conn.execute(
            "SELECT field_id, COUNT(*) FROM agent_candidates WHERE region = ? AND delay = ? AND universe = ? AND field_id IS NOT NULL "
            "GROUP BY 1", (target.combo.region, target.combo.delay, target.combo.universe)).fetchall()))
        by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in usable:
            by_dataset[f["dataset_id"]].append(f)
        datasets = list(by_dataset)
        category_of = {d: by_dataset[d][0]["category"] for d in datasets}
        boost = {d: float(by_dataset[d][0].get("weight", 1.0)) for d in datasets}      # a region playbook's verified datasets
        groups = list(target.groups) or ["industry"]
        neutralizations = sorted(target.neutralizations) or [target.settings.get("neutralization")]
        decays = [int(d) for d in (self.c("nugget_decays", [0, 2, 4, 8]) or [0])]
        blend_share = float(self.c("nugget_blend_share", 0.25))
        taste = self.e.variety.taste
        added, tries = 0, 0
        while added < want and tries < want * 8:
            tries += 1
            # dataset: least used first, and from the least used data category
            dataset = rng.choices(datasets, weights=[
                boost[d] * taste("dataset", d) * taste("category", category_of[d])
                / ((1.0 + use["dataset"][d]) * (1.0 + use["category"][category_of[d]]) ** 0.5) for d in datasets], k=1)[0]
            built = self.nugget(by_dataset[dataset], use)
            if built is None:
                continue
            n_expr, form, used_fields = built
            values: dict[str, Any] = {"N": f"({n_expr})" if form["id"] != "level" else n_expr, "g": rng.choice(groups)}
            blend = None
            if self.lib["blends"] and rng.random() < blend_share:
                foreign = [d for d in datasets if category_of[d] != category_of[dataset]]
                if foreign:
                    other = rng.choices(foreign, weights=[1.0 / (1.0 + use["dataset"][d]) for d in foreign], k=1)[0]
                    second = self.nugget(by_dataset[other], use)
                    if second is not None:
                        blend = self.pick(self.lib["blends"], use["template"], key=lambda t: t["id"], power=0.5,
                                          quality=self.quality("template", use))
                        values["M"] = f"({second[0]})" if second[1]["id"] != "level" else second[0]
                        used_fields = used_fields + second[2]
            if blend is None:
                families = Counter()
                for t in self.lib["templates"]:
                    families[t.get("family", t["id"])] += use["template"][t["id"]]
                template = self.pick(self.lib["templates"], Counter({t["id"]: families[t.get("family", t["id"])] + use["template"][t["id"]]
                                                                     for t in self.lib["templates"]}), key=lambda t: t["id"],
                                     power=0.5, quality=self.quality("template", use), kind="template")
            else:
                template = blend
            for slot in ("d", "d2"):
                if template.get(slot):
                    values[slot] = rng.choice(template[slot])
            expression = fill(template["expr"], values)
            settings = dict(target.settings)
            settings["neutralization"] = self.pick(neutralizations, use["all_neutralization"])
            settings["decay"] = self.pick(decays, use["decay"])
            why = (f"{form.get('idea', form['id'])} ({', '.join(f['field_id'] for f in used_fields)}), "
                   f"in the template {template['id']}" + (" blended with a second data category" if blend else ""))
            pattern = f"{form['id']}|{template['id']}"
            if self.e.enqueue(expression, settings, stage="nugget", idea_id=None, target=target,
                              field_id=used_fields[0]["field_id"], dataset_id=dataset, priority=45.0, pattern=pattern, why=why):
                added += 1
                use["nugget"][form["id"]] += 1
                use["template"][template["id"]] += 1
                use["dataset"][dataset] += 1
                use["category"][category_of[dataset]] += 1
                use["all_neutralization"][settings["neutralization"]] += 1
                use["decay"][settings["decay"]] += 1
                for f in used_fields:
                    use["field"][f["field_id"]] += 1
        return added


def library_markdown(conn: sqlite3.Connection, hit_score: float = 0.45) -> str:
    """Everything the nugget lane can use, with what each has done so far: docs/templates.md."""
    known = {r[0] for r in conn.execute("SELECT name FROM operators")}
    lib = load_library(known)
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])      # simulated, with a signal, at my bar, failed
    for pattern, status, score, fails in conn.execute(
            "SELECT pattern, status, score, COALESCE(fails, '') FROM agent_candidates WHERE lane = 'nugget'"):
        for key in (pattern or "").split("|")[:2]:
            row = stats[key]
            if status == "done" and score is not None:
                row[0] += 1
                row[1] += abs(score) >= hit_score
                row[2] += score >= 1 and not fails
            elif status == "failed":
                row[3] += 1

    def table(items: list[dict[str, Any]], extra: str) -> list[str]:
        out = [f"| Id | {extra} | Expression | Source | Sims | Signal | At bar | Failed |", "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for t in items:
            n = stats[t["id"]]
            windows = "; ".join(f"{k} = {', '.join(map(str, t[k]))}" for k in ("d", "d2") if t.get(k))
            out.append(f"| {t['id']} | {t.get('family') or t.get('idea') or ''} | `{t['expr']}`{' (' + windows + ')' if windows else ''} | "
                       f"{str(t.get('source') or '').replace('|', '/')} | {n[0]} | {n[1]} | {n[2]} | {n[3]} |")
        return out

    curated = [t for t in lib["templates"] if not t.get("imported")]
    posts = [t for t in lib["templates"] if t.get("imported")]
    blends = [t for t in lib["blends"] if not t.get("imported")]
    post_blends = [t for t in lib["blends"] if t.get("imported")]
    lines = ["# Templates in the pipeline", "",
             "Written by `vault templates list`. An alpha of the nugget lane = TEMPLATE( NUGGET( cleaned fields ) ).",
             "`{N}` `{M}` = data inputs (a nugget form filled with fields I have), `{g}` = a group, `{d}` `{d2}` = windows, "
             "`{a}` `{b}` = cleaned fields.", "",
             f"Sims / Signal / At bar / Failed = this lane's own simulations so far (signal: |score| >= {hit_score}; "
             "at bar: score >= 1 with no failed check). Author results in the sources are claims.", "",
             f"**Totals:** {len(lib['nuggets'])} nugget forms, {len(curated)} curated templates, {len(blends)} curated blends, "
             f"{len(posts)} templates and {len(post_blends)} blends imported from the posts.", "",
             f"## Nugget forms ({len(lib['nuggets'])}): how fields become one input", ""]
    lines += table(lib["nuggets"], "Idea")
    for title, items in ((f"Curated templates ({len(curated)})", curated), (f"Curated blends of two data categories ({len(blends)})", blends),
                         (f"Templates imported from the posts ({len(posts)})", posts),
                         (f"Two-input blends imported from the posts ({len(post_blends)})", post_blends)):
        lines += ["", f"## {title}", ""] + table(items, "Family")
    return "\n".join(lines) + "\n"
