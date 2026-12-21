"""Lanes: how the daily simulation budget is filled.

| Lane      | Source                                                                  | Priority |
| --------- | ----------------------------------------------------------------------- | -------- |
| robust    | parameter neighbours of a finalist (the overfitting guard)              | highest  |
| research  | the LLM's hypotheses and its targeted follow-ups                        | high     |
| expand    | a confirmed hypothesis re-tested on sibling fields of the same kind     | medium   |
| style     | your own best patterns applied to fields new to your book, best first   | fills up |

The research lane is limited by LLM calls, so on its own it cannot use a 5,000 quota. The style
lane fills what is left, but a share of the day (`lanes.research_share`, pro rata to the hours
left) stays reserved for research while research can run. The scoring model orders the style lane
and skips candidates it rates very unlikely.

Style and expand results do not go through the LLM reviewer. Per field, once all its simulations
are in, the best one by TRAIN Sharpe is the only finalist and meets the overfitting guard; the
others become siblings.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
from collections import Counter
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from vault.agent import regions
from vault.agent.playbook import guess_kind
from vault.agent.research import exclusion_reason
from vault.agent.style import HELPER_FIELDS, Style, StyleModel, family, fill
from vault.analysis.expr import parse
from vault.storage.db import Transaction

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine, Target

logger = logging.getLogger(__name__)

# Lanes whose alphas are judged per field (one finalist per field); "flip" = a sign-turned strongly negative result.
LANED_STAGES = ("style", "expand", "nugget", "fix", "port", "explore", "flip")
LANED_SQL = "(" + ", ".join(f"'{s}'" for s in LANED_STAGES) + ")"
FINAL = ("passing", "robust_test", "checking", "ready", "unverified", "correlated", "check_failed", "overfit", "fragile",
         "unstable")


class Lanes:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn = engine.conn
        self._fields: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._last_fill = -1e9
        self._txn: Transaction | None = None          # the open transaction of fill(), for breathe()
        self._plain: Style | None = None
        from vault.agent.nuggets import NuggetLane
        self.nuggets = NuggetLane(engine)

    @property
    def style(self) -> Style:
        """The learned style, or field lookups without a model (the expand lane works without one)."""
        if self.e.style is not None:
            return self.e.style
        if self._plain is None:
            self._plain = Style(self.conn, StyleModel())
        return self._plain

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(f"lanes.{key}", default)

    # -- budget ------------------------------------------------------------------------------

    def day_left_fraction(self) -> float:
        local = self.e.now() + timedelta(hours=float(self.e.c("quota.day_utc_offset_hours", -5)))
        return max(0.0, 1.0 - (local.hour * 3600 + local.minute * 60 + local.second) / 86400.0)

    def research_reserve(self) -> int:
        """Simulations kept free for the research lane for the rest of the day."""
        r = self.e.researcher
        if r is None or not (getattr(r, "_llm_ok", False) or self.e.c("research.offline_fallback", True)):
            return 0
        quota = int(self.e.c("quota.simulations_per_day", 5000))
        return int(float(self.c("research_share", 0.35)) * quota * self.day_left_fraction())

    def plan(self) -> dict[str, Any]:
        """Today's lanes: target and actual, for the dashboard."""
        quota = int(self.e.c("quota.simulations_per_day", 5000))
        rows = {r[0] or "template": r[1:] for r in self.conn.execute(
            "SELECT lane, COUNT(*), SUM(status = 'queued'), SUM(status = 'done'), AVG(predicted), "
            "AVG(CASE WHEN status = 'done' THEN (score >= ?) END) FROM agent_candidates WHERE sim_day = ? OR "
            "(status = 'queued' AND sim_day IS NULL) GROUP BY lane",
            (float(self.e.c("style.good_score", 1.0)), self.e.today())).fetchall()}
        return {"quota": quota, "research_share": float(self.c("research_share", 0.35)),
                "day_left": round(self.day_left_fraction(), 3), "reserve": self.research_reserve(),
                "lanes": {lane: {"simulated_or_queued": v[0], "queued": v[1] or 0, "done": v[2] or 0,
                                 "predicted": v[3], "actual": v[4]} for lane, v in rows.items()}}

    # -- style lane --------------------------------------------------------------------------

    def fill(self) -> int:
        """Queue nugget and style candidates when the queue runs low and budget is left."""
        style_ready = bool(self.c("style", True) and self.e.style is not None and self.e.style.model.ready)
        if not style_ready and not self.nuggets.ready():
            return 0
        if self.e.clock() - self._last_fill < 20:
            return 0
        # The explorer's first looks are a filler below everything else: they do not hold these lanes back.
        queued = self.conn.execute("SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued' "
                                   "AND COALESCE(lane, '') != 'explore'").fetchone()[0]
        low_water = int(self.e.c("simulation.batch_size", 10)) * max(self.e.pool.limit, 1) * 3
        if queued >= low_water:
            return 0
        room = self.e.quota_left() - queued - self.research_reserve()
        free_only = False
        if room <= 0 and self.e.quota_left() <= queued:
            # Daily limit used: keep going with simulations the platform does not count (Alphas = 0 fields).
            queued_free = self.conn.execute(
                "SELECT COUNT(*) FROM agent_candidates WHERE status = 'queued' AND free = 1 "
                "AND COALESCE(lane, '') != 'explore'").fetchone()[0]
            room, free_only = self.e.free_left() - queued_free, True
        if self.e.max_sims is not None:
            room = min(room, self.e.max_sims - self.e.submitted - queued)
        if room <= 0:
            return 0
        self._last_fill = self.e.clock()
        want = min(room, int(self.c("style_batch", 60)))
        added = 0
        targets = list(self.e.targets)
        self.e.rng.shuffle(targets)
        # Nugget lane first: curated templates x data nuggets, drawn least-used-first (not for free-only fills).
        nugget_want = 0 if free_only or not self.nuggets.ready() else (
            want if not style_ready else int(round(want * float(self.c("nugget_share", 0.4)))))
        nuggets = guided = ported = revisited = 0
        # Filling scores thousands of pattern x field pairs. The candidates are independent rows, so the write lock
        # is let go between them (breathe): a Save on the dashboard must not wait for the whole fill.
        txn = self._txn = Transaction(self.conn)
        try:
            with txn:
                for target in targets:      # a region with a playbook: its own templates and my alphas from other regions first
                    profile = self.e.playbook(target.combo.region, target.combo.delay)
                    if profile and not free_only:
                        share = max(1, want // max(len(targets), 1))
                        ported += regions.port(self.e, target, profile)
                        txn.breathe()
                        revisited += regions.revisit(self.e, target, profile)
                        txn.breathe()
                        guided += regions.fill_guide(self.e, target, profile, int(round(share * float(self.e.c("playbooks.guide_share", 0.5)))))
                        txn.breathe()
                nugget_want = max(0, nugget_want - guided - ported)
                for target in targets:
                    if nugget_want > 0:
                        fields = self._usable_fields(target)
                        txn.breathe()
                        nuggets += self.nuggets.fill_target(target, max(1, nugget_want // max(len(targets), 1)), fields)
                        txn.breathe()
                if style_ready:
                    for target in targets:
                        added += self._fill_target(target, max(1, (want - nuggets) // max(len(targets), 1)), free_only)
                        txn.breathe()
        finally:
            self._txn = None
        if guided or ported or revisited:
            self.e.event("info", f"region playbook: queued {guided} of the guide's templates on verified fields, {ported} of my "
                                 f"compact alphas from other regions as unchanged baselines, {revisited} fixes for earlier near-misses")
        if nuggets:
            self.e.event("info", f"nugget lane: queued {nuggets} template x nugget combinations, least-used choices first")
        if added:
            self.e.event("info", f"style lane: queued {added} of your patterns on fields new to your book"
                                 + (" (free: fields with 0 alphas on the platform)" if free_only else ""))
        return added + nuggets + guided + ported + revisited

    def heavy_patterns(self, region: str) -> set[str]:
        """Patterns that ran out of platform resources even when simulated alone in this region."""
        return {r[0] for r in self.conn.execute(
            "SELECT DISTINCT pattern FROM agent_candidates WHERE region = ? AND pattern IS NOT NULL AND status = 'failed' "
            "AND batch_cap = 1 AND (error LIKE '%too much resource%' OR error LIKE '%timed out%')", (region,))}

    def _usable_fields(self, target: "Target") -> list[dict[str, Any]]:
        """Fields of a target the style lane may use, scored; cached for an hour."""
        key = target.key
        cached = self._fields.get(key)
        if cached and self.e.clock() - cached[0] < 3600:
            return cached[1]
        co = target.combo
        include = set(self.e.c("scope.include_categories", []) or [])
        exclude = set(self.e.c("scope.exclude_categories", []) or [])
        skip = set(self.e.c("scope.exclude_datasets", []) or []) | {r[0] for r in self.conn.execute(
            "SELECT dataset_id FROM dataset_cards WHERE skip = 1")}
        mine = {r[0] for r in self.conn.execute(
            "SELECT DISTINCT af.field_id FROM alpha_datafields af JOIN alphas a USING (alpha_id) WHERE af.region = ? "
            "AND af.part = 'regular' AND a.date_submitted IS NOT NULL", (co.region,))}
        min_cov = float(self.e.c("scope.min_field_coverage", 0.5))
        profile = self.e.playbook(co.region, co.delay)
        if profile:
            min_cov = max(min_cov, float(profile.get("min_field_coverage", min_cov)))
        out = []
        for field_id, ftype, dataset_id, description, coverage, alphas, category in self.conn.execute(
                "SELECT f.field_id, f.type, f.dataset_id, f.description, f.coverage, f.alpha_count, d.category_id "
                "FROM datafields f JOIN datasets d ON d.dataset_id = f.dataset_id AND d.region = f.region AND "
                "d.delay = f.delay AND d.universe = f.universe WHERE f.region = ? AND f.delay = ? AND f.universe = ? "
                "AND f.type IN ('MATRIX', 'VECTOR') AND COALESCE(f.coverage, 0) >= ?" + self.e.under_sql(co, "f."),
                (co.region, co.delay, co.universe, min_cov)):
            weight = self.e.dataset_weight(profile, co, dataset_id, category)
            first = regions.always_in_scope(profile, dataset_id)
            if field_id in HELPER_FIELDS or (dataset_id in skip and not first) or category in exclude or weight == 0 or (
                    include and category not in include and not first):
                continue
            if self.e.c("scope.skip_fields_i_used", True) and field_id in mine:
                continue
            if exclusion_reason(field_id, description):
                continue
            kept = self.e.retention.category_score(category) if category else None
            score, reason = self.style.field_score(field_id, co.region, co.delay, dataset_id, coverage, alphas,
                                                     field_id in mine, kept)
            if self.e.explorer.ledger.hits(co.region, co.delay, field_id):
                # a first look at this field showed a signal: my own patterns go there first
                score, reason = score * float(self.e.c("explorer.signal_boost", 1.5)), f"{reason}; explorer signal"
            # another installation prefers other data (variety.py); 1.0 when variety is off
            taste = self.e.variety.taste("category", category) * self.e.variety.taste("dataset", dataset_id)
            out.append({"field_id": field_id, "type": ftype, "dataset_id": dataset_id, "category": category,
                        "kind": guess_kind(field_id, description, category), "score": score * weight * taste, "reason": reason,
                        "weight": weight})
        out.sort(key=lambda f: -f["score"])
        self._fields[key] = (self.e.clock(), out)
        return out

    def _fill_target(self, target: "Target", want: int, free_only: bool = False) -> int:
        if str(self.c("style_plan", "all")) == "progressive":
            return self._fill_progressive(target, want, free_only)
        co = target.combo
        free = self.e.platform.free_fields(co.region, co.delay, co.universe) if self.e.platform.free_enabled() else set()
        heavy = self.heavy_patterns(co.region)
        per_field = int(self.c("style_patterns_per_field", 3))
        max_tries = int(self.c("style_max_tries_per_field", 6))
        min_p = float(self.c("style_min_predicted", 0.03))
        quota = max(int(self.e.c("quota.simulations_per_day", 5000)), 1)
        cap_dataset = float(self.e.c("research.max_share_per_dataset", 0.12)) * quota
        tried = dict(self.conn.execute(
            "SELECT field_id, COUNT(*) FROM agent_candidates WHERE lane IN ('style', 'expand', 'nugget') AND region = ? AND delay = ? "
            "AND universe = ? GROUP BY 1", (co.region, co.delay, co.universe)).fetchall())
        by_dataset = dict(self.conn.execute(
            "SELECT dataset_id, COUNT(*) FROM agent_candidates WHERE (sim_day = ? OR status = 'queued') AND region = ? "
            "GROUP BY 1", (self.e.today(), co.region)).fetchall())
        patterns = self.e.style.patterns(1, int(self.e.c("style.min_pattern_alphas", 5)), int(self.c("style_patterns", 300)),
                                         int(self.c("style_max_operators", 16)))
        if not patterns:
            return 0
        added, fields_used, per_dataset = 0, 0, {}
        for f in self._usable_fields(target):
            if self._txn is not None:
                self._txn.breathe()          # between two fields: everything queued so far may stay
            if added >= want or fields_used >= int(self.c("style_fields_per_fill", 40)):
                break
            if tried.get(f["field_id"], 0) >= max_tries:
                continue
            is_free = f["field_id"] in free
            if free_only and not is_free:
                continue
            if by_dataset.get(f["dataset_id"], 0) + per_dataset.get(f["dataset_id"], 0) >= cap_dataset:
                continue
            if per_dataset.get(f["dataset_id"], 0) >= int(self.c("style_per_dataset_per_fill", 9)):
                continue
            atom = f["field_id"]
            options = []
            for p in patterns:
                if p["template"] in heavy or json.loads(p["slot_types"] or '["MATRIX"]')[0] != f["type"]:
                    continue
                expression = fill(p["template"], [atom])
                settings = dict(target.settings)
                used = (json.loads(p["settings_json"] or "{}")).get(co.region) or {}
                if used.get("neutralization") in target.neutralizations:
                    settings["neutralization"] = used["neutralization"]
                if isinstance(used.get("decay"), int):
                    settings["decay"] = used["decay"]
                prob, _ = self.e.style.predict(expression, settings)
                if prob is not None and prob >= min_p:
                    options.append((prob, p["template"], expression, settings))
            options.sort(key=lambda o: -o[0])
            families, chosen = set(), 0
            for prob, template, expression, settings in options:
                if chosen >= min(per_field, max_tries - tried.get(f["field_id"], 0)):
                    break
                if family(template) in families:
                    continue          # two windows of one pattern are one idea, not two
                settings, theme = self.e.platform.apply_theme(settings, f["dataset_id"], co.region, co.delay,
                                                              co.universe, sorted(target.neutralizations))
                bonus = float(self.c("free_bonus", 5.0)) if is_free else 0.0
                if self.e.enqueue(expression, settings, stage="style", idea_id=None, target=target,
                                  field_id=f["field_id"], dataset_id=f["dataset_id"], priority=40 + 40 * prob + bonus,
                                  pattern=template, predicted=prob, theme=theme):
                    families.add(family(template))
                    chosen += 1
            if chosen:
                fields_used += 1
                added += chosen
                per_dataset[f["dataset_id"]] = per_dataset.get(f["dataset_id"], 0) + chosen
        return added

    def _fill_progressive(self, target: "Target", want: int, free_only: bool = False) -> int:
        """One simulation per field, and a field earns the next one with its result (`lanes.style_plan: progressive`).

        A new field gets ONE pattern, drawn by chance among the patterns the model rates for it. Only when a result
        on the field reached `style_step_score` does it get another pattern, of another family, one at a time, up to
        `style_max_per_field`. A field that stayed dull for `style_dull_tries` tries is left alone. New fields are
        drawn by weight, not taken from the top of the list, and spread over datasets and data categories, so a
        day's work is a portfolio of different data instead of every pattern on the same few fields."""
        co = target.combo
        v = self.e.variety
        free = self.e.platform.free_fields(co.region, co.delay, co.universe) if self.e.platform.free_enabled() else set()
        heavy = self.heavy_patterns(co.region)
        max_per_field = max(1, int(self.c("style_max_per_field", 5)))
        dull_tries = max(1, int(self.c("style_dull_tries", 1)))
        step_score = float(self.c("style_step_score", 0.3))
        min_p = float(self.c("style_min_predicted", 0.03))
        quota = max(int(self.e.c("quota.simulations_per_day", 5000)), 1)
        cap_dataset = float(self.e.c("research.max_share_per_dataset", 0.12)) * quota
        per_dataset_cap = max(1, int(self.c("style_spread_per_dataset", 2)))
        patterns = self.e.style.patterns(1, int(self.e.c("style.min_pattern_alphas", 5)), int(self.c("style_patterns", 300)),
                                         int(self.c("style_max_operators", 16)))
        if not patterns:
            return 0
        # what each field has had so far: tries, tries still waiting for a result, best |score|, families used
        history: dict[str, dict[str, Any]] = {}
        family_use: Counter = Counter()
        for field_id, pattern, status, score in self.conn.execute(
                "SELECT field_id, pattern, status, score FROM agent_candidates WHERE lane IN ('style', 'expand', 'nugget') "
                "AND region = ? AND delay = ? AND universe = ? AND field_id IS NOT NULL", (co.region, co.delay, co.universe)):
            h = history.setdefault(field_id, {"n": 0, "open": 0, "best": 0.0, "families": set()})
            h["n"] += 1
            h["open"] += status in ("queued", "running")
            if status == "done" and score is not None:
                h["best"] = max(h["best"], abs(float(score)))
            if pattern:
                h["families"].add(family(pattern))
                family_use[family(pattern)] += 1
        by_dataset = dict(self.conn.execute(
            "SELECT dataset_id, COUNT(*) FROM agent_candidates WHERE (sim_day = ? OR status = 'queued') AND region = ? "
            "GROUP BY 1", (self.e.today(), co.region)).fetchall())
        follow, fresh = [], []
        for f in self._usable_fields(target):
            if free_only and f["field_id"] not in free:
                continue
            h = history.get(f["field_id"])
            if h is None:
                fresh.append(f)
            elif h["open"] or h["n"] >= max_per_field:
                continue                    # its result decides the next step / it had its share
            elif h["best"] >= step_score:
                follow.append(f)            # it showed something: one more pattern
            elif h["n"] < dull_tries:
                fresh.append(f)             # one form may simply not have fitted this kind of data
        # Fields with a signal first, strongest first, but they take at most half of a fill: new data keeps coming.
        follow.sort(key=lambda f: -history[f["field_id"]]["best"])
        order = follow[: max(1, want // 2)] if follow else []
        order += v.sample(fresh, [max(f["score"], 1e-6) for f in fresh], int(self.c("style_fields_per_fill", 40)) * 3)
        added, per_dataset, per_category = 0, Counter(), Counter()
        category_cap = max(2, want // 3)
        for f in order:
            if self._txn is not None:
                self._txn.breathe()
            if added >= want:
                break
            dataset_id, category = f["dataset_id"], f["category"]
            if by_dataset.get(dataset_id, 0) + per_dataset[dataset_id] >= cap_dataset or per_dataset[dataset_id] >= per_dataset_cap \
                    or per_category[category] >= category_cap:
                continue
            used = history.get(f["field_id"], {}).get("families", set())
            is_free = f["field_id"] in free
            options, weights = [], []
            for p in patterns:
                if p["template"] in heavy or json.loads(p["slot_types"] or '["MATRIX"]')[0] != f["type"]:
                    continue
                fam = family(p["template"])
                if fam in used:
                    continue                # two windows of one pattern are one idea, not two
                expression = fill(p["template"], [f["field_id"]])
                settings = dict(target.settings)
                mine = (json.loads(p["settings_json"] or "{}")).get(co.region) or {}
                if mine.get("neutralization") in target.neutralizations:
                    settings["neutralization"] = mine["neutralization"]
                if isinstance(mine.get("decay"), int):
                    settings["decay"] = mine["decay"]
                prob, _ = self.e.style.predict(expression, settings)
                if prob is not None and prob >= min_p:
                    options.append((prob, p["template"], expression, settings))
                    # the model's rating, less for a family this target has used a lot, times this installation's taste
                    weights.append(prob / math.sqrt(1.0 + family_use[fam]) * v.taste("form", fam))
            for prob, template, expression, settings in v.sample(options, weights, 3):
                settings, theme = self.e.platform.apply_theme(settings, dataset_id, co.region, co.delay, co.universe,
                                                              sorted(target.neutralizations))
                bonus = float(self.c("free_bonus", 5.0)) if is_free else 0.0
                step = history.get(f["field_id"], {}).get("n", 0) + 1
                if self.e.enqueue(expression, settings, stage="style", idea_id=None, target=target, field_id=f["field_id"],
                                  dataset_id=dataset_id, priority=40 + 40 * prob + bonus + (10 if step > 1 else 0),
                                  pattern=template, predicted=prob, theme=theme,
                                  why=f"step {step} of at most {max_per_field} on this field"
                                      + (": an earlier pattern showed a signal here" if step > 1 else ": a first pattern, drawn by chance")):
                    added += 1
                    per_dataset[dataset_id] += 1
                    per_category[category] += 1
                    family_use[family(template)] += 1
                    break                   # one simulation per field and fill: the result decides the next
        return added

    # -- expand lane -------------------------------------------------------------------------

    def expand(self, hyp_id: int) -> int:
        """A confirmed hypothesis: its best implementation on sibling fields of the same kind."""
        n_max = int(self.c("expand_per_hypothesis", 25))
        if n_max <= 0:
            return 0
        best = self.conn.execute(
            "SELECT * FROM agent_candidates WHERE hyp_id = ? AND status = 'done' AND sharpe > 0 AND lane = 'research' "
            "ORDER BY COALESCE(train_sharpe, sharpe) DESC LIMIT 1", (hyp_id,)).fetchone()
        if best is None:
            return 0
        target = self.e._target_for(best)
        if target is None:
            return 0
        co = target.combo
        own = [n for n in parse(best["expression"]).fields if n not in HELPER_FIELDS and n not in target.groups]
        infos = {n: self.style.field_info(n, co.region, co.delay, co.universe) for n in own}
        in_dataset = [n for n, i in infos.items() if i and i[1] == best["dataset_id"] and i[0] in ("MATRIX", "VECTOR")]
        if len(in_dataset) != 1:
            return 0               # only single-field ideas can be moved to a sibling field unambiguously
        old = in_dataset[0]
        old_type, _, old_kind, _ = infos[old]
        siblings = [f for f in self._usable_fields(target)
                    if f["dataset_id"] == best["dataset_id"] and f["type"] == old_type and f["kind"] == old_kind
                    and f["field_id"] != old]
        settings = json.loads(best["settings_json"])
        added = 0
        for f in siblings:
            if added >= n_max:
                break
            expression = re.sub(rf"(?<![\w.]){re.escape(old)}(?![\w(])", f["field_id"], best["expression"])
            prob = self.style.predict(expression, settings)[0]
            added += self.e.enqueue(expression, settings, stage="expand", idea_id=None, target=target, field_id=f["field_id"],
                                    dataset_id=best["dataset_id"], parent_id=best["cand_id"], hyp_id=hyp_id,
                                    priority=60 + 20 * (prob or 0.0), predicted=prob)
        if added:
            self.e.event("info", f"hypothesis {hyp_id} confirmed: re-testing it on {added} sibling fields ({old_kind})")
        return added

    # -- finalists for style and expand -----------------------------------------------------------

    def finalize(self) -> int:
        """Per field: when all its style / expand simulations are in, one finalist meets the guard."""
        promoted = 0
        support_min = float(self.e.c("guard.support_min_score", 0.5))
        groups = self.conn.execute(
            "SELECT DISTINCT field_id, region, delay, universe FROM agent_candidates WHERE verdict = 'candidate' "
            f"AND lane IN {LANED_SQL}").fetchall()
        for field_id, region, delay, universe in groups:
            scope = (field_id, region, delay, universe)
            pending = self.conn.execute(
                "SELECT COUNT(*) FROM agent_candidates WHERE field_id = ? AND region = ? AND delay = ? AND universe = ? "
                f"AND lane IN {LANED_SQL} AND status IN ('queued', 'running')", scope).fetchone()[0]
            if pending:
                continue
            with Transaction(self.conn):
                taken = self.conn.execute(
                    f"SELECT 1 FROM agent_candidates WHERE field_id = ? AND region = ? AND delay = ? AND universe = ? "
                    f"AND verdict IN ({', '.join('?' for _ in FINAL)}) LIMIT 1", (*scope, *FINAL)).fetchone()
                rows = self.conn.execute(
                    "SELECT * FROM agent_candidates WHERE field_id = ? AND region = ? AND delay = ? AND universe = ? "
                    f"AND verdict = 'candidate' AND lane IN {LANED_SQL}", scope).fetchall()
                rows = self.e.quality.order(rows)       # best Sharpe first; among near-equals the higher margin
                if taken:
                    for r in rows:
                        self.conn.execute("UPDATE agent_candidates SET verdict = 'sibling' WHERE cand_id = ?", (r["cand_id"],))
                    continue
                best, rest = rows[0], rows[1:]
                for r in rest:
                    self.conn.execute("UPDATE agent_candidates SET verdict = 'sibling' WHERE cand_id = ?", (r["cand_id"],))
                support = self.conn.execute(
                    "SELECT COUNT(*) FROM agent_candidates WHERE field_id = ? AND region = ? AND delay = ? AND universe = ? "
                    "AND status = 'done' AND sharpe > 0 AND score >= ? AND COALESCE(lane, '') NOT IN ('robust', 'universe')",
                    (*scope, support_min)).fetchone()[0]
                if best["lane"] == "expand":
                    support += 1      # the hypothesis it came from was confirmed on another field
                promoted += self.e.promote(best, support)
        return promoted
