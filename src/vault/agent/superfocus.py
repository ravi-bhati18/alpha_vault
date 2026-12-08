"""SuperAlpha focus: once a signal is found, narrow research on it until its correlation comes down.

What BRAIN measures (verified 2026-11-18 on a lab SuperAlpha): self-correlation of a SuperAlpha is its
correlation with your *submitted SuperAlphas of the same region*, and `GET /alphas/<id>/correlations/self`
names them with their values. Production correlation is not checked (owner decision 2026-11-18).

So the correlation comes from component alphas the new SuperAlpha shares with SuperAlphas you already
submitted (and from similar weighting). Each focus round:
1. Measure: correlations/self of the current best (which SuperAlphas, how much), via the agent's single
   correlation queue (one alpha at a time).
2. Diagnose: list the current best's components (Run Selection, with their properties: neutralization,
   decay, turnover, operator count, long count, self / prod correlation, own or not) and the components of
   the top correlated submitted SuperAlphas (their own selection expressions, run again).
3. Generate variants of the current best:
   - selection variants that add the property filter dropping the most *shared* components while keeping
     at least min_count of them (found locally from the component properties, so no simulation is wasted);
   - the same SuperAlpha with a neutralization the correlated SuperAlphas do not use;
   - the same selection with a combo that down-weights crowded components (self_corr based).
4. Simulate, measure, and keep the variant with the lowest correlation that keeps at least `min_keep` of
   the seed's sharpe. Repeat until the target (e.g. 0.25) or `max_rounds`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
from typing import TYPE_CHECKING, Any

import requests

from vault.client.brain import ApiError, RetryExhaustedError
from vault.client.throttle import parse_retry_after
from vault.jobs.sync import store_alphas
from vault.storage.db import Transaction

if TYPE_CHECKING:
    from vault.agent.superalpha import SuperLab

logger = logging.getLogger(__name__)

NUMERIC = (("turnover", "turnover"), ("operator_count", "ops"), ("prod_correlation", "prodc"),
           ("self_correlation", "selfc"), ("long_count", "long"), ("decay", "decay"))


def component(rec: dict[str, Any], me: str | None) -> dict[str, Any]:
    """The properties of one selected alpha that a selection expression can filter on."""
    s, i = rec.get("settings") or {}, rec.get("is") or {}
    return {"id": str(rec.get("id")), "own": bool(me) and rec.get("author") == me,
            "neut": s.get("neutralization"), "decay": s.get("decay"), "ops": (rec.get("regular") or {}).get("operatorCount"),
            "turnover": i.get("turnover"), "long": i.get("longCount"), "sharpe": i.get("sharpe"),
            "selfc": i.get("selfCorrelation"), "prodc": i.get("prodCorrelation")}


def _q(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))]


def _fmt(v: float, key: str) -> str:
    return str(int(round(v))) if key in ("ops", "long", "decay") else f"{v:.3f}".rstrip("0").rstrip(".")


def clauses(comps: list[dict[str, Any]], shared: dict[str, float], min_keep: int, top: int = 4,
            pairs: int = 2) -> list[tuple[str, int, float, float]]:
    """Property filters that drop the components shared with correlated SuperAlphas.
    Returns (clause, kept, shared share before, after), best first."""
    n = len(comps)
    if not n:
        return []
    def share(group):
        return sum(shared.get(c["id"], 0.0) for c in group) / len(group) if group else 1.0
    base = share(comps)
    cands: list[tuple[str, Any]] = []
    for prop, key in NUMERIC:
        vals = [c[key] for c in comps if isinstance(c.get(key), (int, float))]
        if len(vals) < 5:
            continue
        for q in (0.25, 0.5, 0.75):
            t = _q(vals, q)
            cands.append((f"{prop} < {_fmt(t, key)}", lambda c, k=key, t=t: isinstance(c.get(k), (int, float)) and c[k] < t))
            cands.append((f"{prop} > {_fmt(t, key)}", lambda c, k=key, t=t: isinstance(c.get(k), (int, float)) and c[k] > t))
    for neut in sorted({c["neut"] for c in comps if c.get("neut")}):
        cands.append((f'neutralization == "{neut}"', lambda c, x=neut: c.get("neut") == x))
        cands.append((f'not(neutralization == "{neut}")', lambda c, x=neut: c.get("neut") != x))
    owns = {c["own"] for c in comps}
    if len(owns) == 2:
        cands.append(("own", lambda c: c["own"]))
        cands.append(("not(own)", lambda c: not c["own"]))
    scored = []
    for text, pred in cands:
        kept = [c for c in comps if pred(c)]
        if len(kept) < min_keep or len(kept) == n:
            continue
        after = share(kept)
        if after >= base - 0.02:
            continue
        scored.append(((base - after) * math.sqrt(len(kept) / n), text, pred, len(kept), after))
    scored.sort(key=lambda x: -x[0])
    out, used_props = [], set()
    for _, text, pred, k, after in scored:
        prop = text.split(" ")[0].replace("not(", "")
        if prop in used_props:
            continue
        used_props.add(prop)
        out.append((text, k, base, after))
        if len(out) >= top:
            break
    best = [s for s in scored[:6]]
    made = 0
    for i in range(len(best)):
        for j in range(i + 1, len(best)):
            if made >= pairs:
                break
            a, b = best[i], best[j]
            if a[1].split(" ")[0] == b[1].split(" ")[0]:
                continue
            kept = [c for c in comps if a[2](c) and b[2](c)]
            if len(kept) >= min_keep and share(kept) < min(a[4], b[4]) - 0.02:
                out.append((f"{a[1]} && {b[1]}", len(kept), base, share(kept)))
                made += 1
    return out


def similarity(comp: dict[str, Any], profile: list[dict[str, Any]]) -> float:
    """How much a component looks like the components of a correlated SuperAlpha (0..1): how common its
    neutralization is there, and the share of their turnover / operator count / long count / decay values
    close to its own. A proxy for signal similarity when the two share no alphas."""
    if not profile:
        return 0.0
    parts = []
    if comp.get("neut"):
        parts.append(sum(1 for p in profile if p.get("neut") == comp["neut"]) / len(profile))
    for key, band in (("turnover", 0.25), ("ops", 0.3), ("long", 0.2), ("decay", None)):
        v = comp.get(key)
        vals = [p[key] for p in profile if isinstance(p.get(key), (int, float))]
        if not isinstance(v, (int, float)) or not vals:
            continue
        near = [x for x in vals if (abs(x - v) <= 1 if band is None else abs(x - v) <= band * max(abs(v), 1e-9))]
        parts.append(len(near) / len(vals))
    return sum(parts) / len(parts) if parts else 0.0


def combine(parent: str, clause: str, handling: str) -> str:
    if handling == "NON_NAN":
        return f"if_else({clause}, {parent}, nan)"
    return f"({parent}) * ({clause})"


class Focus:
    def __init__(self, lab: "SuperLab"):
        self.lab = lab
        self.e = lab.e
        self.conn: sqlite3.Connection = lab.conn
        self.client = lab.client
        self._corr: dict[int, dict[str, Any]] = {}
        self._next_fetch = 0.0
        self._me: str | None = None

    def c(self, key: str, default: Any = None) -> Any:
        return self.lab.c(f"focus.{key}", default)

    def metric(self, self_corr: float | None, prod_corr: float | None) -> float | None:
        which = str(self.c("metric", "self"))
        vals = {"self": [self_corr], "prod": [prod_corr], "max": [self_corr, prod_corr]}.get(which, [self_corr])
        vals = [v for v in vals if isinstance(v, (int, float))]
        return max(vals) if vals else None

    def active(self) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM super_focus WHERE status = 'running' ORDER BY focus_id LIMIT 1").fetchone()

    def me(self) -> str | None:
        if self._me is None:
            row = self.conn.execute("SELECT author FROM alphas WHERE author IS NOT NULL GROUP BY author "
                                    "ORDER BY COUNT(*) DESC LIMIT 1").fetchone()
            self._me = row[0] if row else ""
        return self._me or None

    def _save(self, focus_id: int, **fields: Any) -> None:
        fields["updated_at"] = self.e.now_iso()
        sets = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE super_focus SET {sets} WHERE focus_id = ?", (*fields.values(), focus_id))

    # -- starting --------------------------------------------------------------------------------

    def take_requests(self) -> None:
        raw = self.e.get_state("super_focus_requests")
        if not raw or raw == "[]":
            return
        self.e.set_state("super_focus_requests", "[]")
        for req in json.loads(raw):
            try:
                self.start(cand_id=req.get("cand_id"), alpha_id=req.get("alpha_id"), target=req.get("target"))
            except (ApiError, ValueError) as exc:
                self.e.event("warning", f"super focus: could not start on {req}: {str(exc)[:200]}")

    def start(self, cand_id: int | None = None, alpha_id: str | None = None, target: float | None = None) -> int:
        if cand_id is None:
            if not alpha_id:
                raise ValueError("give a lab candidate or a SuperAlpha id")
            cand_id = self.import_alpha(str(alpha_id).strip())
        row = self.conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (cand_id,)).fetchone()
        if row is None or not row["alpha_id"]:
            raise ValueError(f"candidate {cand_id} has no simulated alpha")
        now = self.e.now_iso()
        with Transaction(self.conn):
            cur = self.conn.execute(
                "INSERT INTO super_focus(seed_cand, parent_cand, target_corr, min_keep, max_rounds, state_json, created_at, "
                "updated_at) VALUES (?, ?, ?, ?, ?, '{}', ?, ?)",
                (cand_id, cand_id, float(target if target is not None else self.c("target_corr", 0.25)),
                 float(self.c("min_keep", 0.6)), int(self.c("max_rounds", 6)), now, now))
            if row["corr_status"] != "done":
                self.conn.execute("UPDATE super_candidates SET corr_status = 'pending' WHERE cand_id = ?", (cand_id,))
            self.e.event("info", f"super focus {cur.lastrowid}: narrowing {row['alpha_id']} towards correlation "
                                 f"{target if target is not None else self.c('target_corr', 0.25)}")
        return cur.lastrowid

    def import_alpha(self, alpha_id: str) -> int:
        """A SuperAlpha simulated outside the lab becomes a lab candidate, so it can be a focus seed."""
        a = self.conn.execute("SELECT * FROM alphas WHERE alpha_id = ?", (alpha_id,)).fetchone()
        if a is None or a["selection_code"] is None:
            body = self.client.request("GET", f"/alphas/{alpha_id}").json()
            with Transaction(self.conn):
                store_alphas(self.conn, [body], "agent", self.e.now_iso())
            a = self.conn.execute("SELECT * FROM alphas WHERE alpha_id = ?", (alpha_id,)).fetchone()
        if a is None or a["type"] != "SUPER":
            raise ValueError(f"{alpha_id} is not a SuperAlpha")
        existing = self.conn.execute("SELECT cand_id FROM super_candidates WHERE alpha_id = ?", (alpha_id,)).fetchone()
        if existing:
            return existing[0]
        from vault.agent.superalpha import expr_key
        now = self.e.now_iso()
        settings = self.lab._settings(a["region"], a["delay"], a["universe"], a["neutralization"], a["decay"],
                                      a["truncation"], a["pasteurization"], a["nan_handling"], a["max_trade"], a["test_period"])
        settings.update(selectionHandling=a["selection_handling"] or "POSITIVE", selectionLimit=int(a["selection_limit"] or 999))
        with Transaction(self.conn):
            self.conn.execute(
                "INSERT OR IGNORE INTO super_selections(region, delay, handling, expression, expr_key, source, status, sims, "
                "rationale, created_at) VALUES (?, ?, ?, ?, ?, 'focus', 'passed', 1, ?, ?)",
                (a["region"], a["delay"], settings["selectionHandling"], a["selection_code"].strip(),
                 expr_key(a["selection_code"]), f"Selection of {alpha_id}.", now))
            sel_id = self.conn.execute("SELECT sel_id FROM super_selections WHERE region = ? AND delay = ? AND handling = ? "
                                       "AND expr_key = ?", (a["region"], a["delay"], settings["selectionHandling"],
                                                            expr_key(a["selection_code"]))).fetchone()[0]
            combo = (a["combo_code"] or "1").replace("\r\n", "\n").strip()
            self.conn.execute("INSERT OR IGNORE INTO super_combos(expression, expr_key, source, rationale, created_at) "
                              "VALUES (?, ?, 'history', ?, ?)", (combo, expr_key(combo), f"Combo of {alpha_id}.", now))
            combo_id = self.conn.execute("SELECT combo_id FROM super_combos WHERE expr_key = ?", (expr_key(combo),)).fetchone()[0]
            cur = self.conn.execute(
                "INSERT INTO super_candidates(sel_id, combo_id, region, delay, universe, settings_json, sig, stage, status, "
                "alpha_id, sharpe, fitness, turnover, score, final_score, verdict, finished_at, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'imported', 'done', ?, ?, ?, ?, NULL, NULL, 'imported', ?, ?)",
                (sel_id, combo_id, a["region"], a["delay"], a["universe"], json.dumps(settings),
                 hashlib.sha1(f"import:{alpha_id}".encode()).hexdigest(), alpha_id, a["is_sharpe"], a["is_fitness"],
                 a["is_turnover"], now, now))
        return cur.lastrowid

    # -- correlation measurement (non-blocking, one request per loop) ---------------------------

    # -- the focus loop --------------------------------------------------------------------------

    def step(self) -> bool:
        self.take_requests()          # correlations are measured by the agent's CorrChecker, one at a time
        f = self.active()
        if f is None:
            return False
        try:      # a focus nobody touched for days (for example waiting for a Check corr) no longer blocks anything
            from datetime import datetime
            idle_days = (self.e.now() - datetime.fromisoformat(f["updated_at"])).total_seconds() / 86400
        except (TypeError, ValueError):
            idle_days = 0.0
        if idle_days > float(self.c("stale_days", 3)):
            self.stop(f["focus_id"])
            with Transaction(self.conn):
                self._save(f["focus_id"], note=(f["note"] or "") + f" Stopped: no progress for {idle_days:.0f} days.")
                self.e.event("info", f"super focus {f['focus_id']} stopped after {idle_days:.0f} days without progress")
            return True
        if f["phase"] == "measure":
            return self._measure(f)
        if f["phase"] == "diagnose":
            return self._diagnose(f)
        return self._wait(f)

    def _measure(self, f: sqlite3.Row) -> bool:
        p = self.conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (f["parent_cand"],)).fetchone()
        if p["corr_status"] not in ("done", "failed"):
            self.lab.state = (f"focus {f['focus_id']}: press Check corr on {p['alpha_id']} (correlations are only "
                              f"measured when you ask)")
            return False
        corr = self.metric(p["self_corr"], p["prod_corr"])
        with Transaction(self.conn):
            if corr is not None and corr <= f["target_corr"]:
                self._save(f["focus_id"], status="done", note=f"{p['alpha_id']} is at correlation {corr:.3f} (target "
                                                               f"{f['target_corr']})")
                self.e.event("info", f"super focus {f['focus_id']}: {p['alpha_id']} reached correlation {corr:.3f}")
                return True
            top = [t for t in json.loads(p["corr_top_json"] or "[]") if isinstance(t[1], (int, float))]
            top = [t for t in top if t[1] > f["target_corr"]][: int(self.c("correlated_supers", 3))]
            sel = self.conn.execute("SELECT * FROM super_selections WHERE sel_id = ?", (p["sel_id"],)).fetchone()
            fetch = [{"kind": "parent", "expression": sel["expression"], "region": sel["region"], "delay": sel["delay"],
                      "handling": sel["handling"], "limit": int(json.loads(p["settings_json"]).get("selectionLimit", 999)),
                      "offset": 0}]
            corr_of = {}
            for alpha_id, value in top:
                a = self.conn.execute("SELECT selection_code, region, delay, selection_handling, selection_limit, neutralization "
                                      "FROM alphas WHERE alpha_id = ?", (alpha_id,)).fetchone()
                if a and a[0]:
                    corr_of[alpha_id] = {"corr": value, "neut": a[5]}
                    fetch.append({"kind": "corr", "alpha_id": alpha_id, "expression": a[0], "region": a[1], "delay": a[2],
                                  "handling": a[3] or "POSITIVE", "limit": int(a[4] or 999), "offset": 0})
            state = {"fetch": fetch, "comps": [], "corr": corr_of, "ids": {}, "parent_corr": corr}
            self._save(f["focus_id"], phase="diagnose", state_json=json.dumps(state))
        return True

    def _diagnose(self, f: sqlite3.Row) -> bool:
        state = json.loads(f["state_json"] or "{}")
        if state.get("fetch") and self.e.clock() >= self._next_fetch:
            task = state["fetch"][0]
            params = {"settings.instrumentType": "EQUITY", "settings.region": task["region"],
                      "settings.delay": task["delay"], "selection": task["expression"], "limit": 100,
                      "offset": task["offset"], "selectionLimit": task["limit"], "selectionHandling": task["handling"]}
            self.lab.state = f"focus {f['focus_id']}: listing components ({task['kind']} {task.get('alpha_id', '')})"
            try:
                body = self.client.request("GET", "/simulations/super-selection", params=params).json()
            except RetryExhaustedError:
                self._next_fetch = self.e.clock() + 60
                return False
            except ApiError as exc:
                body = {"results": [], "count": 0}
                logger.warning("focus component listing failed: %s", exc)
            recs = [r for r in (body.get("results") or []) if isinstance(r, dict) and r.get("id")]
            if task["kind"] == "parent":
                state["comps"] += [component(r, self.me()) for r in recs]
            else:
                state["ids"].setdefault(task["alpha_id"], []).extend(str(r["id"]) for r in recs)
                state.setdefault("profiles", {}).setdefault(task["alpha_id"], []).extend(
                    {k: v for k, v in component(r, self.me()).items() if k in ("neut", "turnover", "ops", "long", "decay")}
                    for r in recs)
            task["offset"] += 100
            if not recs or task["offset"] >= min(int(body.get("count") or 0), int(self.c("max_components", 1000))):
                state["fetch"].pop(0)
            with Transaction(self.conn):
                self._save(f["focus_id"], state_json=json.dumps(state))
            return True
        if state.get("fetch"):
            return False
        with Transaction(self.conn):
            made = self._generate(f, state)
            self._save(f["focus_id"], phase="waiting", round=f["round"] + 1, state_json=json.dumps(state),
                       note=state.get("summary"))
        if not made:
            with Transaction(self.conn):
                self._save(f["focus_id"], status="done", note=(state.get("summary") or "") + " No new variant left to try.")
        return True

    def _generate(self, f: sqlite3.Row, state: dict[str, Any]) -> int:
        lab = self.lab
        p = self.conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (f["parent_cand"],)).fetchone()
        sel = self.conn.execute("SELECT * FROM super_selections WHERE sel_id = ?", (p["sel_id"],)).fetchone()
        comps = state["comps"]
        shared: dict[str, float] = {}
        for alpha_id, ids in state["ids"].items():
            weight = float(state["corr"].get(alpha_id, {}).get("corr") or 0)
            for i in set(ids):
                shared[i] = max(shared.get(i, 0.0), weight)
        n_shared = sum(1 for c in comps if c["id"] in shared)
        mode = "shared components"
        if comps and n_shared < float(self.c("min_shared_share", 0.05)) * len(comps):
            # Few or no alphas in common: the correlation comes from similar signals. Weight each component
            # by its resemblance to the correlated SuperAlphas' components instead.
            mode = "similar components"
            profiles = state.get("profiles") or {}
            shared = {c["id"]: max((float(state["corr"][a]["corr"]) * similarity(c, prof)
                                    for a, prof in profiles.items() if a in state["corr"]), default=0.0) for c in comps}
        state["summary"] = (f"round {f['round'] + 1}: {p['alpha_id']} correlation {state.get('parent_corr')}; "
                            f"{n_shared} of {len(comps)} components are also in the correlated SuperAlphas "
                            f"({', '.join('%s %.2f' % (k, v['corr']) for k, v in state['corr'].items())}); "
                            f"variants drop {mode}")
        rnd = f["round"] + 1
        made = 0
        min_keep = max(int(lab.c("min_count", 20)), 10)
        for clause, kept, before, after in clauses(comps, shared, min_keep, int(self.c("selection_variants", 4)),
                                                   int(self.c("pair_variants", 2))):
            expression = combine(sel["expression"], clause, sel["handling"])
            what = "overlap" if mode == "shared components" else "similarity"
            note = (f"keeps {kept}/{len(comps)} components with {clause}; {what} with the correlated SuperAlphas "
                    f"{before:.2f} -> {after:.2f}")
            new_id = lab.add_selection(sel["region"], sel["delay"], expression, source="focus", handling=sel["handling"],
                                       rationale=f"Focus round {rnd}: {note}. " + (sel["rationale"] or ""), priority=1000)
            if new_id:
                self.conn.execute("UPDATE super_selections SET focus_id = ? WHERE sel_id = ?", (f["focus_id"], new_id))
                made += 1
        settings = json.loads(p["settings_json"])
        used = {v.get("neut") for v in state["corr"].values()} | {settings.get("neutralization")}
        options = [r[0] for r in self.conn.execute(
            "SELECT value FROM settings_options WHERE option = 'neutralization' AND region = ?", (sel["region"],))]
        liked = [pr["neutralization"] for pr in lab._profiles.get((sel["region"], sel["delay"]), [])]
        alt = [n for n in liked + options if n not in used]
        for neut in list(dict.fromkeys(alt))[: int(self.c("settings_variants", 2))]:
            made += self._variant(f, sel, p["combo_id"], {**settings, "neutralization": neut}, rnd,
                                  f"neutralization {neut} instead of {settings.get('neutralization')} "
                                  f"(not used by the correlated SuperAlphas)")
        diverse = [r[0] for r in self.conn.execute(
            "SELECT combo_id FROM super_combos WHERE enabled = 1 AND combo_id != ? AND expression LIKE '%self_corr%'",
            (p["combo_id"],))]
        for combo_id in diverse[: int(self.c("combo_variants", 1))]:
            made += self._variant(f, sel, combo_id, settings, rnd, "combo that down-weights crowded components")
        return made

    def _variant(self, f: sqlite3.Row, sel: sqlite3.Row, combo_id: int, settings: dict[str, Any], rnd: int,
                 note: str) -> int:
        return int(self.lab.enqueue(sel, combo_id, settings, "focus", 1000.0,
                                    focus=(f["focus_id"], rnd, f"Focus round {rnd}: {note}")))

    def on_selection_passed(self, sel: sqlite3.Row) -> None:
        """A focus selection variant was counted in range: simulate it like its parent."""
        f = self.conn.execute("SELECT * FROM super_focus WHERE focus_id = ?", (sel["focus_id"],)).fetchone()
        if f is None or f["status"] != "running":
            return
        p = self.conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (f["parent_cand"],)).fetchone()
        note = (sel["rationale"] or "").split(". ")[0]
        self.lab.enqueue(sel, p["combo_id"], json.loads(p["settings_json"]), "focus", 1000.0,
                         focus=(f["focus_id"], f["round"], note))

    def _wait(self, f: sqlite3.Row) -> bool:
        rnd = f["round"]
        open_sels = self.conn.execute(
            "SELECT COUNT(*) FROM super_selections WHERE focus_id = ? AND (status = 'new' OR (status = 'passed' AND sims = 0))",
            (f["focus_id"],)).fetchone()[0]
        open_cands = self.conn.execute(
            "SELECT COUNT(*) FROM super_candidates WHERE focus_id = ? AND focus_round = ? AND (status IN ('queued', 'running') "
            "OR (status = 'done' AND corr_status NOT IN ('done', 'failed')))", (f["focus_id"], rnd)).fetchone()[0]
        if open_sels or open_cands:
            self.lab.state = (f"focus {f['focus_id']} round {rnd}: {open_cands} variants still simulating or waiting for "
                              f"your Check corr (button: Check this round)")
            return False
        seed = self.conn.execute("SELECT sharpe FROM super_candidates WHERE cand_id = ?", (f["seed_cand"],)).fetchone()[0] or 0
        parent = self.conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (f["parent_cand"],)).fetchone()
        best, best_corr = None, self.metric(parent["self_corr"], parent["prod_corr"])
        prod_max = (self.e.rules or {}).get("prod_correlation_max")
        prod_max = float(prod_max) if isinstance(prod_max, (int, float)) else 1.0
        for r in self.conn.execute("SELECT * FROM super_candidates WHERE focus_id = ? AND focus_round = ? AND status = 'done'",
                                   (f["focus_id"], rnd)):
            corr = self.metric(r["self_corr"], r["prod_corr"])
            bad = [x for x in (r["fails"] or "").split(",") if x and x not in ("SELF_CORRELATION", "PROD_CORRELATION")]
            if corr is None or bad or (r["sharpe"] or 0) < f["min_keep"] * seed:
                continue
            if isinstance(r["prod_corr"], (int, float)) and r["prod_corr"] >= prod_max:
                continue
            if best_corr is None or corr < best_corr - 0.005:
                best, best_corr = r, corr
        with Transaction(self.conn):
            if best is not None:
                self.e.event("info", f"super focus {f['focus_id']} round {rnd}: {best['alpha_id']} correlation "
                                     f"{best_corr:.3f}, sharpe {best['sharpe']} ({best['change_note'] or ''})"[:400])
            parent_id = best["cand_id"] if best is not None else f["parent_cand"]
            if best_corr is not None and best_corr <= f["target_corr"]:
                self._save(f["focus_id"], status="done", parent_cand=parent_id,
                           note=f"target reached: correlation {best_corr:.3f} in round {rnd}")
            elif rnd >= f["max_rounds"]:
                self._save(f["focus_id"], status="done", parent_cand=parent_id,
                           note=f"best after {rnd} rounds: correlation {best_corr}")
            else:
                self._save(f["focus_id"], phase="measure", parent_cand=parent_id)
        return True

    def stop(self, focus_id: int) -> None:
        with Transaction(self.conn):
            self._save(focus_id, status="stopped")
            self.conn.execute("UPDATE super_candidates SET status = 'cancelled' WHERE focus_id = ? AND status = 'queued'",
                              (focus_id,))
