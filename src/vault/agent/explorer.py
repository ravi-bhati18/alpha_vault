"""Explorer lane: cover the data-field universe with cheap first looks, family by family.

Measured on 3 Dec 2026: the vault lists 467,692 (region, delay, field) combinations; after 17,639 agent
simulations 2,849 of them had been touched (0.6 %). The other lanes cannot change that: research is paced by
LLM calls, and the style / nugget lanes run dry under a narrow focus (on 1-2 Dec they queued 2-3 candidates
per fill while slots and quota were free).

The explorer is the lane that never runs dry, and it spends as little as possible per field:

- Coverage ledger (`field_coverage`): what was ever tried on each field, read from the fields of every
  candidate's expression, not only from its "main" field.
- Families. Fields of one dataset that differ only in numbers or a period suffix (fy1 / fy2, 1m / 3m, _2)
  are one family. BRAIN's own advice (Learn page "Understanding simulation limits"): test one field of a
  group of similar fields first and expand only after a signal. So: one first look per family; a second
  member when the first was dull; more members only when one of them showed a signal; and never a second
  member while the first is still being simulated.
- The first look is one expression from the research playbook that fits the kind of data (a revision, a
  score, a fundamental ...), the least-used form first, so the shapes stay spread out.
- Where to look next: a Thompson draw per dataset (signals / fields tried, times the dataset's prior), one
  dataset per data category in turn, the least-explored category first.
- A signal (|score| at or above `explorer.hit_score`) earns the other forms on the same field, the opposite
  sign of a strongly negative result, and the rest of the family. The research lane is told about it and
  the style lane tries my own patterns on that field first.
- Free simulations: fields with Alphas = 0 cost nothing (announcement of 2026-11-17). A free first look uses
  only the field itself plus group fields, because a price field in the expression would make it count.
- Scouting: a field that has alphas in my universe often has none in a sibling universe of the same region.
  A free first look there says most of what a counted one here would; a signal there is then confirmed here.
  Scouting starts only after the platform's own count has shown that free simulations are not counted.

The thresholds are search preferences, not BRAIN rules. Every result goes through the same overfitting guard.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

from vault.agent import playbook as pb
from vault.agent import regions
from vault.agent.platform_rules import SUPPORT_FIELDS
from vault.agent.research import exclusion_reason
from vault.agent.style import HELPER_FIELDS
from vault.analysis.expr import parse
from vault.jobs.scope import ScopeError, combos
from vault.storage.db import Transaction

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine, Target

logger = logging.getLogger(__name__)

# Forms that need no price field (a free first look may not use one). Per kind of data where the playbook's
# own forms divide by price or size; the plain ones are the fallback for every kind.
PURE_TEMPLATES = {
    "fundamental_flow": ("group_rank(ts_delta({x}, 252) / abs(ts_delay({x}, 252)), {g})", "ts_zscore({x}, 252)",
                         "group_rank(ts_rank({x}, 504), {g})"),
    "fundamental_level": ("group_rank(ts_delta({x}, 252) / abs(ts_delay({x}, 252)), {g})", "ts_zscore({x}, 252)",
                          "group_rank(ts_rank({x}, 504), {g})"),
    "valuation": ("group_rank({x}, {g})", "ts_zscore({x}, 252)", "group_rank(ts_rank({x}, 252), {g})"),
}
PLAIN_TEMPLATES = ("group_rank({x}, {g})", "rank(ts_delta({x}, 63))", "ts_zscore({x}, 126)",
                   "group_rank(ts_zscore({x}, 252), {g})")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SUFFIX = re.compile(r"[a-z]{0,3}#[a-z]{0,3}")
_SHORT_NUMBER = re.compile(r"(?<!\d)\d{1,2}(?!\d)")
NOT_DATA = HELPER_FIELDS | SUPPORT_FIELDS
# Refusals that are about the form of the expression, not about the field: another form may pass.
FORM_REFUSALS = ("already simulated", "memory", "diversity: wrapper", "playbook: raw currency",
                 "playbook: over the Power Pool", "analyst: static", "analyst: learned: operator",
                 "analyst: learned: attribute", "signature", "too many operators")


def family_of(field_id: str) -> str:
    """`analyst_revision_fy1_1m` and `..._fy2_3m` -> one family; `anl39_agrosmgn` and `anl39_agrosmgn2` too;
    `opt4_iv30` and `opt4_iv60` too, but not `opt4_pc30` (a two-part name keeps its second part).
    A number of three or more digits is an item code, not a period (`fnd28_value_01001a`, `_01051a`: net
    sales and cost of goods sold), so it stays in the name and those fields are families of their own."""
    stem = _SHORT_NUMBER.sub("#", field_id.lower())
    tokens = stem.split("_")
    while len(tokens) > 2 and _SUFFIX.fullmatch(tokens[-1]):
        tokens.pop()
    tokens[-1] = tokens[-1].rstrip("#") or tokens[-1]
    return "_".join(tokens)


def data_fields(names: Any) -> list[str]:
    """Names in an expression that are data fields to cover (not price helpers, not groups)."""
    return sorted(n for n in set(names) if n not in NOT_DATA)


class Field:
    """One data field of a target, as the explorer needs it (kept small: a target can have 100,000)."""
    __slots__ = ("field_id", "type", "dataset_id", "category", "family", "coverage", "users", "kind", "known", "good")

    def __init__(self, field_id: str, type_: str, dataset_id: str, category: str, coverage: float, users: int,
                 kind: str, known: bool, good: bool):
        self.field_id, self.type, self.dataset_id, self.category = field_id, type_, dataset_id, category
        self.family, self.coverage, self.users, self.kind = family_of(field_id), coverage, users, kind
        self.known, self.good = known, good


class Coverage:
    """The ledger. Kept in memory, written through to `field_coverage` for the dashboard."""

    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        # (region, delay, field) -> [queued, done, failed, hits, free_done, best_score, first_at, last_at]
        self.rows: dict[tuple[str, int, str], list[Any]] = {}

    def hit_score(self) -> float:
        return float(self.e.c("explorer.hit_score", self.e.c("search.expand_min_score", 0.45)))

    def rebuild(self) -> int:
        """Read every candidate once. Expressions parsed here are remembered in `agent_candidates.fields`."""
        hit = self.hit_score()
        rows: dict[tuple[str, int, str], list[Any]] = {}
        parsed: list[tuple[str, int]] = []
        for r in self.conn.execute(
                "SELECT cand_id, region, delay, expression, fields, status, score, free, created_at, finished_at "
                "FROM agent_candidates WHERE status != 'cancelled'").fetchall():
            if r["fields"] is None:
                names = data_fields(parse(r["expression"]).fields)
                parsed.append((",".join(names), r["cand_id"]))
            else:
                names = [n for n in r["fields"].split(",") if n]
            for name in names:
                row = rows.setdefault((r["region"], r["delay"], name), [0, 0, 0, 0, 0, None, r["created_at"], None])
                row[0] += 1
                self._count(row, r["status"], r["score"], bool(r["free"]), hit)
                stamp = r["finished_at"] or r["created_at"]
                row[7] = max(row[7] or stamp, stamp) if stamp else row[7]
        self.rows = rows
        with Transaction(self.conn):
            self.conn.executemany("UPDATE agent_candidates SET fields = ? WHERE cand_id = ?", parsed)
            self.conn.execute("DELETE FROM field_coverage")
            self.conn.executemany(
                "INSERT INTO field_coverage(region, delay, field_id, family, queued, done, failed, hits, free_done, "
                "best_score, first_at, last_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(k[0], k[1], k[2], family_of(k[2]), *v) for k, v in rows.items()])
            self.conn.execute(
                "UPDATE field_coverage SET dataset_id = (SELECT f.dataset_id FROM datafields f WHERE f.field_id = "
                "field_coverage.field_id AND f.region = field_coverage.region AND f.delay = field_coverage.delay LIMIT 1)")
        return len(rows)

    @staticmethod
    def _count(row: list[Any], status: str, score: float | None, free: bool, hit: float) -> None:
        if status == "done":
            row[1] += 1
            row[4] += int(free)
            if score is not None:
                row[3] += int(abs(score) >= hit)
                if row[5] is None or abs(score) > abs(row[5]):
                    row[5] = score
        elif status == "failed":
            row[2] += 1

    def _write(self, key: tuple[str, int, str], dataset_id: str | None = None) -> None:
        v = self.rows[key]
        self.conn.execute(
            "INSERT INTO field_coverage(region, delay, field_id, dataset_id, family, queued, done, failed, hits, free_done, "
            "best_score, first_at, last_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(region, delay, field_id) DO UPDATE SET queued = excluded.queued, done = excluded.done, "
            "failed = excluded.failed, hits = excluded.hits, free_done = excluded.free_done, best_score = excluded.best_score, "
            "last_at = excluded.last_at, dataset_id = COALESCE(field_coverage.dataset_id, excluded.dataset_id)",
            (*key, dataset_id, family_of(key[2]), *v))

    def note_queued(self, region: str, delay: int, names: list[str], field_id: str | None, dataset_id: str | None) -> None:
        now = self.e.now_iso()
        for name in names:
            key = (region, delay, name)
            row = self.rows.setdefault(key, [0, 0, 0, 0, 0, None, now, None])
            row[0] += 1
            row[7] = now
            self._write(key, dataset_id if name == field_id else None)

    def note_result(self, region: str, delay: int, names: list[str], ok: bool, score: float | None, free: bool) -> None:
        now, hit = self.e.now_iso(), self.hit_score()
        for name in names:
            key = (region, delay, name)
            row = self.rows.setdefault(key, [1, 0, 0, 0, 0, None, now, None])
            self._count(row, "done" if ok else "failed", score, free, hit)
            row[7] = now
            self._write(key)

    def touched(self, region: str, delay: int, name: str) -> int:
        row = self.rows.get((region, delay, name))
        return row[0] if row else 0

    def hits(self, region: str, delay: int, name: str) -> int:
        row = self.rows.get((region, delay, name))
        return row[3] if row else 0


class Explorer:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.ledger = Coverage(engine)
        self.playbook: list[dict[str, Any]] = []
        self.usage: Counter = Counter()                 # template -> first looks that used it
        self._pools: dict[str, tuple[float, list[Field], dict[str, tuple[str, float, bool]]]] = {}
        self._skip: set[tuple[str, int, str, bool, str]] = set()   # (region, delay, universe, free only, field) refused
        self._known: dict[tuple[str, int], dict[str, bool]] = {}
        self.counts: Counter = Counter()                # what this run queued, by kind
        self.dry: dict[str, str] = {}                   # target -> why nothing could be queued

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"explorer.{key}", default)

    def enabled(self) -> bool:
        return bool(self.c("enabled", False)) and self.e.regular

    def setup(self) -> None:
        n = self.ledger.rebuild()
        self.playbook = pb.load_playbook()
        self.usage = Counter(dict(self.conn.execute(
            "SELECT pattern, COUNT(*) FROM agent_candidates WHERE stage = 'explore' AND pattern IS NOT NULL GROUP BY 1").fetchall()))
        if self.enabled():
            self.e.event("info", f"explorer: the coverage ledger has {n:,} data fields the agent has tried so far")

    def reset(self) -> None:
        """The research focus changed: the lists of usable fields are read again."""
        self._pools.clear()
        self._known.clear()
        self.dry.clear()

    # -- where it may look ---------------------------------------------------------------------------

    def scout_universes(self, target: "Target") -> list[str]:
        """Sibling universes of a target where free first looks may run (my testing universes first)."""
        mode = self.c("scout", True)
        wanted = self.c("scout_universes", "auto")
        if not mode or wanted in (None, False, "off", "none") or wanted == []:
            return []
        if mode != "always" and not self.e.quota.verified():
            return []          # first proof, in my own universe, that free simulations are not counted
        co = target.combo
        try:
            valid = sorted(c.universe for c in combos(self.conn, [co.region]) if c.delay == co.delay and c.universe != co.universe)
        except ScopeError:
            return []
        if isinstance(wanted, list):
            return [str(u) for u in wanted if str(u) in valid]
        return list(dict.fromkeys([*[u for u in target.tests if u in valid], *valid]))[:int(self.c("scout_max", 3))]

    def scout_keys(self) -> set[str]:
        return {f"{t.combo.region}|{t.combo.delay}|{u}" for t in self.e.targets for u in self.scout_universes(t)}

    def _targets(self, free_only: bool) -> list[tuple["Target", bool]]:
        out: list[tuple["Target", bool]] = [(t, False) for t in self.e.targets]
        if free_only:
            for t in self.e.targets:
                for universe in self.scout_universes(t):
                    scout = self.e.test_target(t.combo.region, t.combo.delay, universe)
                    if scout is not None:
                        out.append((scout, True))
        return out

    def known_fields(self, region: str, delay: int) -> dict[str, bool]:
        """Fields I simulated often enough by hand that a first look tells nothing new -> did one reach my bar."""
        key = (region, delay)
        if key not in self._known:
            n = int(self.c("known_after", 3))
            self._known[key] = {r[0]: bool(r[1]) for r in self.conn.execute(
                "SELECT field_id, good FROM field_records WHERE region = ? AND delay = ? AND n_all >= ?", (region, delay, n))}
        return self._known[key]

    def pool(self, target: "Target") -> tuple[list[Field], dict[str, tuple[str, float, bool]]]:
        """Every field of a target a first look could use, and per dataset (category, prior, always in scope)."""
        cached = self._pools.get(target.key)
        if cached and self.e.clock() - cached[0] < float(self.c("pool_minutes", 180)) * 60:
            return cached[1], cached[2]
        co = target.combo
        exclude = set(self.e.c("scope.exclude_categories", []) or [])
        skip = set(self.e.c("scope.exclude_datasets", []) or [])
        mine = {r[0] for r in self.conn.execute(
            "SELECT DISTINCT af.field_id FROM alpha_datafields af JOIN alphas a USING (alpha_id) WHERE af.region = ? "
            "AND af.part = 'regular' AND a.date_submitted IS NOT NULL", (co.region,))} \
            if self.e.c("scope.skip_fields_i_used", True) else set()
        min_cov = float(self.c("min_field_coverage", self.e.c("scope.min_field_coverage", 0.5)))
        profile = self.e.playbook(co.region, co.delay)
        if profile:
            min_cov = max(min_cov, float(profile.get("min_field_coverage", min_cov)))
        known = self.known_fields(co.region, co.delay)
        fields: list[Field] = []
        datasets: dict[str, tuple[str, float, bool]] = {}
        for r in self.conn.execute(
                "SELECT f.field_id, f.type, f.dataset_id, f.description, f.coverage, f.user_count, "
                "d.category_id, d.value_score, d.pyramid_multiplier FROM datafields f JOIN datasets d ON d.dataset_id = "
                "f.dataset_id AND d.region = f.region AND d.delay = f.delay AND d.universe = f.universe "
                "WHERE f.region = ? AND f.delay = ? AND f.universe = ? AND f.type IN ('MATRIX', 'VECTOR') "
                "AND COALESCE(f.coverage, 0) >= ?" + self.e.under_sql(co, "f."),
                (co.region, co.delay, co.universe, min_cov)).fetchall():
            field_id, dataset_id, category = r["field_id"], r["dataset_id"], r["category_id"]
            if field_id in NOT_DATA or field_id in mine or dataset_id in skip or category in exclude:
                continue
            if regions.dataset_weight(profile, dataset_id, category) == 0 or exclusion_reason(field_id, r["description"]):
                continue
            fields.append(Field(field_id, r["type"], dataset_id, category or "other", r["coverage"] or 0.0,
                                r["user_count"] or 0, pb.guess_kind(field_id, r["description"], category),
                                field_id in known, bool(known.get(field_id))))
            if dataset_id not in datasets:
                datasets[dataset_id] = (category or "other",
                                        (r["pyramid_multiplier"] or 1.0) * (0.75 + 0.05 * (r["value_score"] or 3.0)),
                                        bool(regions.always_in_scope(profile, dataset_id)))
        self._pools[target.key] = (self.e.clock(), fields, datasets)
        return fields, datasets

    # -- filling the queue ---------------------------------------------------------------------------

    def fill(self, want: int, free_only: bool = False, boost: bool = False) -> int:
        """Queue up to `want` first looks. `free_only`: only simulations the platform does not count.
        `boost`: the explorer's guaranteed share of the day (runs before the style lane)."""
        if want <= 0 or not self.enabled():
            return 0
        if free_only and not self.e.platform.free_enabled():
            return 0
        added = 0
        with Transaction(self.conn):
            for target, scout in self._targets(free_only):
                if added >= want:
                    break
                co = target.combo
                key = (co.region, co.delay, co.universe)
                room = want - added
                if free_only:
                    room = min(room, self.e.quota.free_allowance(key) - self.e.queued_free(key))
                if room <= 0:
                    continue
                got, exhausted = self._fill_target(target, room, free_only, scout, boost=boost)
                if got < room and exhausted and self.c("never_dry", True):     # every family had its tries: go deeper
                    got += self._fill_target(target, room - got, free_only, scout, deep=True, boost=boost)[0]
                added += got
                label = f"{target.key}{' (free)' if free_only else ''}"
                if got:
                    self.dry.pop(label, None)
                elif label not in self.dry:
                    self.dry[label] = "no field left to look at" + (" for free" if free_only else "")
            if added:
                self.counts["free" if free_only else "counted"] += added
        return added

    def _fill_target(self, target: "Target", want: int, free_only: bool, scout: bool, deep: bool = False,
                     boost: bool = False) -> tuple[int, bool]:
        """(first looks queued, nothing left to queue). `deep`: also families that had their tries."""
        co = target.combo
        region, delay = co.region, co.delay
        key = (region, delay, co.universe)
        free = self.e.platform.free_fields(region, delay, co.universe) if self.e.platform.free_enabled() else set()
        # Fields the platform does not count belong to the free lane (today or, past today's cap, tomorrow).
        leave_free = bool(free) and not free_only and not self.e.quota.suspended(key)
        include = set(self.e.c("scope.include_categories", []) or [])
        focus = str(self.c("free_scope" if free_only else "paid_scope", "all" if free_only else "focus")) == "focus"
        tries, expand = int(self.c("family_tries", 2)), int(self.c("family_expand", 4))
        keep_rate = float(self.c("family_keep_rate", 0.34))
        ledger = self.ledger
        variety = self.e.variety
        fields, info = self.pool(target)
        notes = self.e.team.notes(region, delay)       # what the scout said: (rating 0..1, form); unrated = 0.5
        rating = lambda m: notes[m.field_id][0] if m.field_id in notes else 0.5  # noqa: E731
        follow = float(self.e.team.c("scout.follow", 0.3)) if notes else 0.0     # share of the looks that go where it pointed
        busy = {r[0] for r in self.conn.execute(
            "SELECT DISTINCT field_id FROM agent_candidates WHERE status IN ('queued', 'running') AND region = ? "
            "AND delay = ? AND field_id IS NOT NULL", (region, delay))}
        families: dict[tuple[str, str], list[Field]] = defaultdict(list)
        for f in fields:
            if focus and include and f.category not in include and not info[f.dataset_id][2]:
                continue
            families[(f.dataset_id, f.family)].append(f)
        datasets: dict[str, dict[str, Any]] = {}
        for (dataset_id, _), members in families.items():
            ds = datasets.get(dataset_id)
            if ds is None:
                ds = datasets[dataset_id] = {"id": dataset_id, "category": info[dataset_id][0], "prior": info[dataset_id][1],
                                             "tried": 0, "hit": 0, "families": 0, "open": 0, "queue": []}
            # The state of a family is read from all its members; what may be queued here only from those this
            # kind of slot can run (free slot: fields without alphas; counted slot: the others).
            fresh, n_tried, hits, waiting, free_open = [], 0, 0, False, False
            for m in members:
                if m.known or ledger.touched(region, delay, m.field_id):
                    n_tried += 1
                    hits += int(m.good or ledger.hits(region, delay, m.field_id) > 0)
                    waiting = waiting or m.field_id in busy
                    continue
                is_free = m.field_id in free
                free_open = free_open or is_free
                if (is_free if free_only else not (leave_free and is_free)) \
                        and (region, delay, co.universe, free_only, m.field_id) not in self._skip \
                        and (deep or rating(m) > 0):          # "not a signal" (an id, a date, a flag) waits for the deep pass
                    fresh.append(m)
            ds["families"] += 1
            ds["open"] += int(not n_tried)
            ds["tried"] += n_tried
            ds["hit"] += hits
            if not fresh or (waiting and not deep):
                continue             # the result of the member being simulated decides whether the family earns another
            if leave_free and free_open and not n_tried:
                continue             # its first look costs nothing through the member that has no alphas yet
            budget = expand if hits else tries
            if hits and n_tried >= budget and hits / n_tried >= keep_rate:
                budget = n_tried + 1         # a family that keeps paying is followed to its end
            if not deep and n_tried >= budget:
                continue
            level = 2 if hits else 1 if not n_tried else 3 if n_tried >= tries else 1.5
            if variety.on:       # another installation starts a family at another member
                best = min(fresh, key=lambda m: (-rating(m), variety.place("field", m.field_id), m.field_id))
            else:
                best = min(fresh, key=lambda m: (-rating(m), -m.coverage, -m.users, m.field_id))
            # A family whose earlier member is still being simulated comes last (only `deep` lets it in at all).
            line = variety.place("family", f"{dataset_id}|{best.family}") if variety.on else -best.coverage
            ds["queue"].append((int(waiting), 0 if level == 2 else level, -rating(best), line, best.field_id, level, best))
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ds in datasets.values():
            if not ds["queue"]:
                continue
            ds["queue"].sort(key=lambda item: item[:5])
            # Fields the scout rated worth a look (2 or 3 of 3), best first; none while an earlier member is simulated.
            ds["marked"] = sorted((item for item in ds["queue"] if follow and not item[0] and -item[2] >= 0.6),
                                  key=lambda item: item[2:5])
            ds["theta"] = (self.e.rng.betavariate(1 + ds["hit"], 1 + max(ds["tried"] - ds["hit"], 0)) * ds["prior"]
                           * variety.taste("dataset", ds["id"]) * variety.taste("category", ds["category"]))
            by_category[ds["category"]].append(ds)
        if not by_category:
            return 0, True
        # The category whose families were looked at least goes first; inside it a Thompson draw per dataset.
        seen: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for ds in datasets.values():
            seen[ds["category"]][0] += ds["families"] - ds["open"]
            seen[ds["category"]][1] += ds["families"]
        order = sorted(by_category, key=lambda cat: (seen[cat][0] / max(seen[cat][1], 1), self.e.rng.random()))
        cap = max(1, int(self.c("per_dataset_per_fill", 4)))
        taken: Counter = Counter()
        capped: set[str] = set()
        added = 0
        moved = True
        while added < want and moved:
            moved = False
            for cat in order:
                if added >= want:
                    break
                ready = [d for d in by_category[cat] if d["queue"] and taken[d["id"]] < cap and d["id"] not in capped]
                if not ready:
                    continue
                item = None
                if follow and self.e.rng.random() < follow:
                    # The scout's share: in this category, the field it rated highest. The category turn, the cap per
                    # dataset and every gate of a first look stay as they are.
                    pointed = [d for d in ready if d["marked"]]
                    if pointed:
                        ds = min(pointed, key=lambda d: (d["marked"][0][2], -d["theta"]))
                        item = ds["marked"].pop(0)
                        ds["queue"].remove(item)
                if item is None:
                    ds = max(ready, key=lambda d: d["theta"])
                    item = ds["queue"].pop(0)
                    if item in ds["marked"]:
                        ds["marked"].remove(item)
                *_, level, f = item
                taken[ds["id"]] += 1
                moved = True
                if self._first_look(f, target, level, free_only, scout, boost):
                    added += 1
                elif str(self.e.last_refusal or "").startswith("diversity: dataset"):
                    capped.add(ds["id"])                     # the dataset had its share of today
                else:
                    self._skip.add((region, delay, co.universe, free_only, f.field_id))
        return added, not any(d["queue"] for d in datasets.values())

    def templates(self, kind: str, free_only: bool) -> list[tuple[str, str]]:
        """(recipe id, template) for a kind of data. Free looks cannot use price fields (they have alphas)."""
        found = [(r["id"], str(t)) for r in pb.recipes_for(self.playbook, [kind]) for t in r["templates"]]
        if free_only:
            found = [(rid, t) for rid, t in found if not set(_NAME.findall(t)) & HELPER_FIELDS]
            have = {t for _, t in found}
            found += [("pure", t) for t in PURE_TEMPLATES.get(kind, ()) if t not in have]
        return found or [("plain", t) for t in PLAIN_TEMPLATES]

    def expression(self, template: str, field_id: str, field_type: str, target: "Target") -> str:
        atoms = self.e.c("atoms", {}) or {}
        atom = atoms.get(field_type) or ("ts_backfill(vec_avg({f}), 120)" if field_type == "VECTOR" else "ts_backfill({f}, 120)")
        group = "industry" if "industry" in target.groups else (target.groups[0] if target.groups else "market")
        body = template.replace("{x}", atom.replace("{f}", field_id))
        text = body.replace("{g}", group)
        profile = self.e.playbook(target.combo.region, target.combo.delay)
        if profile and profile.get("currency_safe") and "{g}" in template:
            # A region with several currencies: a raw level is not compared across countries. Where the form
            # would do that inside an industry, it ranks inside the country instead (the playbook's own shape).
            shaped = regions.country_rank(text) if profile.get("country_rank") else text
            if not regions.currency_safe(shaped, regions.data_fields(shaped)):
                same = next((g for g in target.groups if g in regions.SAME_CURRENCY_GROUPS), None)
                if same:
                    text = body.replace("{g}", same)
        return text

    def _first_look(self, f: Field, target: "Target", level: float, free_only: bool, scout: bool, boost: bool) -> bool:
        co = target.combo
        # The form used least so far comes first, so the shapes stay spread out over the fields.
        taste = self.e.variety.taste         # 1.0 when variety is off: then the least used form comes first, as before
        options = sorted(self.templates(f.kind, free_only),
                         key=lambda o: ((1 + self.usage[o[1]]) / taste("form", o[1]), self.e.rng.random()))
        options = self.e.team.arrange(options, f, target, free_only)      # the scout's pick, similar fields, forms on trial
        settings, theme = self.e.platform.apply_theme(dict(target.settings), f.dataset_id, co.region, co.delay,
                                                      co.universe, sorted(target.neutralizations))
        why = ("first look at a data field the agent has never simulated"
               + (", in a sibling universe where it has no alphas yet" if scout else "")
               + (" (another member of its name family showed a signal)" if level == 2 else ""))
        priority = (float(self.c("boost_priority", 65)) if boost else 55.0 if level == 2 else 30.0) + self.e.rng.random()
        for recipe_id, template in options[:3]:
            if self.e.enqueue(self.expression(template, f.field_id, f.type, target), settings, stage="explore",
                              idea_id=f"explore:{recipe_id}", target=target, field_id=f.field_id, dataset_id=f.dataset_id,
                              round_=1, priority=priority, pattern=template, why=why, theme=theme, must_be_free=free_only):
                self.usage[template] += 1
                self.counts["family" if level == 2 else "deep" if level == 3 else "first"] += 1
                return True
            # Refused because of the form (simulated before, dull with another window, a shape the region's
            # playbook or the error analyst does not let through): the next form. Any other refusal is about
            # the field or its dataset, and another form would not change it.
            if not str(self.e.last_refusal or "").startswith(FORM_REFUSALS):
                return False
        return False

    # -- results -------------------------------------------------------------------------------------

    def follow_up(self, row: sqlite3.Row, score: float | None) -> int:
        """A first look came back with a signal: its opposite sign, its other forms, and my own universe."""
        if row["stage"] != "explore" or score is None or abs(score) < self.ledger.hit_score():
            return 0
        target = self.e._target_for(row) or self.e.test_target(row["region"], row["delay"], row["universe"])
        if target is None:
            return 0
        settings = json.loads(row["settings_json"])
        idea = row["idea_id"] or ""
        expression = row["expression"]
        was_free = bool(row["free"])
        base = dict(target=target, field_id=row["field_id"], dataset_id=row["dataset_id"], parent_id=row["cand_id"],
                    round_=int(row["round"] or 1) + 1)
        queued = 0
        signed = expression
        if score < 0 and idea != "explore:flip":
            signed = f"-({expression})"
            if self.c("follow_negative", True):
                ok = self.e.enqueue(signed, settings, stage="explore", idea_id="explore:flip", priority=75 + self.e.rng.random(),
                                    pattern=row["pattern"], why="the first look was strongly negative: the opposite sign",
                                    must_be_free=was_free, **base)
                queued += ok
                self.counts["flip"] += ok
        first_look = not idea.startswith(("explore:flip", "explore:variant", "explore:confirm"))
        if first_look and row["field_id"]:
            info = self.conn.execute(
                "SELECT f.type, f.description, d.category_id FROM datafields f LEFT JOIN datasets d ON d.dataset_id = "
                "f.dataset_id AND d.region = f.region AND d.delay = f.delay AND d.universe = f.universe WHERE f.field_id = ? "
                "AND f.region = ? AND f.delay = ? AND f.universe = ?",
                (row["field_id"], row["region"], row["delay"], row["universe"])).fetchone()
            if info is not None:
                kind = pb.guess_kind(row["field_id"], info[1], info[2])
                others = [(rid, t) for rid, t in self.templates(kind, was_free) if t != row["pattern"]]
                others.sort(key=lambda o: (self.usage[o[1]], self.e.rng.random()))
                n = 0
                for recipe_id, template in others:
                    if n >= int(self.c("variants_on_hit", 2)):
                        break
                    ok = self.e.enqueue(self.expression(template, row["field_id"], info[0], target), settings, stage="explore",
                                        idea_id=f"explore:variant:{recipe_id}", priority=58 + self.e.rng.random(),
                                        pattern=template, why="another form on a field whose first look showed a signal",
                                        must_be_free=was_free, **base)
                    if ok:
                        self.usage[template] += 1
                    n += ok
                queued += n
                self.counts["variant"] += n
        primary = next((t for t in self.e.targets if (t.combo.region, t.combo.delay) == (row["region"], row["delay"])
                        and t.combo.universe != row["universe"]), None)
        if primary is not None and self.e._target_for(row) is None and idea != "explore:confirm" \
                and self.c("confirm_scout_hits", True):
            ok = self.e.enqueue(signed, {**settings, "universe": primary.combo.universe}, stage="explore",
                                idea_id="explore:confirm", target=primary, field_id=row["field_id"],
                                dataset_id=row["dataset_id"], parent_id=row["cand_id"], round_=int(row["round"] or 1) + 1,
                                priority=70 + self.e.rng.random(), pattern=row["pattern"],
                                why=f"a free first look in {row['universe']} showed a signal: the same alpha in my universe")
            queued += ok
            self.counts["confirm"] += ok
        if queued:
            self.e.event("info", f"explorer: {row['field_id']} ({row['region']} {row['universe']}) scored {score:+.2f} on a "
                                 f"first look; {queued} follow-up simulation(s) queued")
        return queued

    def leads(self, region: str, delay: int, dataset_id: str | None = None, limit: int = 8) -> list[sqlite3.Row]:
        """Signals the explorer found, strongest first and one per field (its best form): handed to the
        research lane as starting points."""
        where, args = "", [region, delay, self.ledger.hit_score()]
        if dataset_id is not None:
            where, args = "AND dataset_id = ? ", [*args, dataset_id]
        rows = self.conn.execute(
            "SELECT field_id, dataset_id, expression, score, sharpe, turnover, universe FROM agent_candidates "
            "WHERE lane = 'explore' AND status = 'done' AND region = ? AND delay = ? AND ABS(COALESCE(score, 0)) >= ? "
            f"{where}ORDER BY ABS(score) DESC LIMIT ?", (*args, limit * 8)).fetchall()
        best: dict[str, sqlite3.Row] = {}
        for r in rows:
            best.setdefault(r["field_id"], r)
        return list(best.values())[:limit]

    def lead_datasets(self, region: str, delay: int) -> dict[str, float]:
        """dataset -> strongest |score| of an explorer signal on it."""
        return {r[0]: r[1] for r in self.conn.execute(
            "SELECT dataset_id, MAX(ABS(score)) FROM agent_candidates WHERE lane = 'explore' AND status = 'done' "
            "AND region = ? AND delay = ? AND dataset_id IS NOT NULL AND ABS(COALESCE(score, 0)) >= ? GROUP BY 1",
            (region, delay, self.ledger.hit_score()))}

    # -- for the dashboard ---------------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        today = self.e.today()
        row = self.conn.execute(
            "SELECT COUNT(*), SUM(status = 'queued'), SUM(status = 'done'), SUM(free), "
            "SUM(status = 'done' AND ABS(COALESCE(score, 0)) >= ?), SUM(status = 'failed') FROM agent_candidates "
            "WHERE lane = 'explore' AND (sim_day = ? OR (status = 'queued' AND sim_day IS NULL))",
            (self.ledger.hit_score(), today)).fetchone()
        return {"enabled": self.enabled(), "fields_tried": len(self.ledger.rows), "today": row[0] or 0,
                "queued": row[1] or 0, "done": row[2] or 0, "free": row[3] or 0, "signals": row[4] or 0,
                "failed": row[5] or 0, "this_run": dict(self.counts), "dry": dict(self.dry),
                "scouts": sorted(self.scout_keys())}


def coverage_report(conn: sqlite3.Connection, targets: list[tuple[str, int, str]], min_coverage: float = 0.5,
                    free_since: str | None = None) -> list[dict[str, Any]]:
    """Per target and data category: usable fields, families, how many were tried and how many showed a signal.
    Read-only; used by the dashboard and `vault agent coverage`."""
    out = []
    for region, delay, universe in targets:
        rows = conn.execute(
            "SELECT d.category_id, f.dataset_id, f.field_id, f.alpha_count, c.queued, c.hits, "
            "COALESCE(f.stats_synced_at, CASE WHEN f.stats_from IS NULL THEN f.first_seen_at END) "
            "FROM datafields f JOIN datasets d ON d.dataset_id = f.dataset_id AND d.region = f.region AND d.delay = f.delay "
            "AND d.universe = f.universe LEFT JOIN field_coverage c ON c.region = f.region AND c.delay = f.delay "
            "AND c.field_id = f.field_id WHERE f.region = ? AND f.delay = ? AND f.universe = ? "
            "AND f.type IN ('MATRIX', 'VECTOR') AND COALESCE(f.coverage, 0) >= ?", (region, delay, universe, min_coverage)).fetchall()
        cats: dict[str, dict[str, Any]] = {}
        for category, dataset_id, field_id, alphas, queued, hits, stats_at in rows:
            c = cats.setdefault(category or "other", {
                "category": category or "other", "fields": 0, "tried": 0, "signals": 0, "unused_on_platform": 0,
                "free_now": 0, "datasets": set(), "datasets_tried": set(), "families": set(), "families_tried": set()})
            fam = (dataset_id, family_of(field_id))
            c["fields"] += 1
            c["unused_on_platform"] += int(alphas == 0)
            c["free_now"] += int(alphas == 0 and free_since is not None and stats_at is not None and stats_at >= free_since)
            c["datasets"].add(dataset_id)
            c["families"].add(fam)
            if queued:
                c["tried"] += 1
                c["signals"] += int(bool(hits))
                c["datasets_tried"].add(dataset_id)
                c["families_tried"].add(fam)
        table = [{**{k: v for k, v in c.items() if not isinstance(v, set)},
                  **{k: len(v) for k, v in c.items() if isinstance(v, set)}}
                 for c in sorted(cats.values(), key=lambda c: -c["fields"])]
        keys = ("fields", "tried", "signals", "unused_on_platform", "free_now", "datasets", "datasets_tried",
                "families", "families_tried")
        total = {k: sum(c[k] for c in table) for k in keys}
        out.append({"region": region, "delay": delay, "universe": universe, "total": total, "categories": table,
                    "share": round(total["families_tried"] / total["families"], 4) if total["families"] else 0.0,
                    "families_left": max(total["families"] - total["families_tried"], 0)})
    return out
