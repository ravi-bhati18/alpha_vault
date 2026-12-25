"""What the platform itself says, turned into checks the agent can use before simulating.

Sources (synced into the vault, never guessed):
- operator signatures from GET /operators (`definition`), for an argument-count check that
  catches "Invalid number of inputs" and "Required attribute ... must have a value" before a
  simulation is spent;
- the 2026-11-17 announcement "unlimited simulations for unused data fields": a simulation is not
  counted in the daily 5,000 when it uses only fields with Alphas = 0 (plus the PV1 support fields
  it lists); the list is locked through 6 Dec;
- active themes from GET /data-sets (`themes`), with requirements from `config/agent.yaml`
  (`themes.rules`, copied from the theme announcements);
- pyramid multipliers and your alpha count per pyramid (GET /users/self/activities/pyramid-*);
- Power Pool limits from `config/rules.yaml` (`power_pool`, copied from the Learn page).
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

from vault.analysis.expr import tokenize

if TYPE_CHECKING:  # pragma: no cover
    from vault.agent.engine import Engine
    from vault.jobs.scope import Combo

# From the 2026-11-17 announcement: these may be combined with Alphas = 0 fields for free.
SUPPORT_FIELDS = frozenset({"currency", "country", "exchange", "sector", "industry", "subindustry",
                            "market", "split", "adjfactor"})
GROUP_PARAMS = {"group", "g", "g1", "g2"}
ARITH = {"*", "/", "+", "-"}


# -- operator signatures ---------------------------------------------------------------------

@dataclass(frozen=True)
class Signature:
    params: tuple[str, ...]      # every parameter name, in order
    required: tuple[str, ...]    # parameters without a default
    variadic: bool
    positional_max: int = 99     # required ones plus those whose "default" is a placeholder (lookback = d);
                                 # a real default (std=4) can only be given by keyword


def parse_signature(name: str, definition: str | None) -> Signature | None:
    """`winsorize(x, std=4)` -> params (x, std), required (x). None when the text is not a call."""
    if not definition:
        return None
    m = re.search(rf"\b{re.escape(name)}\s*\(", definition)
    if not m:
        return None
    depth, i, start = 1, m.end(), m.end()
    while i < len(definition) and depth:
        depth += {"(": 1, ")": -1}.get(definition[i], 0)
        i += 1
    if depth:
        return None
    inner = definition[start:i - 1]
    parts, buf, level, quote = [], [], 0, None
    for ch in inner:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch == "(":
            level += 1
        elif ch == ")":
            level -= 1
        if ch == "," and level == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    params, required, variadic, positional = [], [], False, 0
    for part in parts:
        if not part:
            continue
        if part.strip(". ") == "" or ".." in part:
            variadic = True
            continue
        pname = part.split("=")[0].strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_ ]*", pname):
            return None          # something we cannot read (odd quoting): do not check this operator
        pname = pname.replace(" ", "")
        params.append(pname)
        if "=" not in part:
            required.append(pname)
            positional = len(params)
        elif re.fullmatch(r"[A-Za-z]", part.split("=", 1)[1].strip()):
            positional = len(params)
    return Signature(tuple(params), tuple(required), variadic, positional)


@dataclass
class Call:
    op: str
    positional: list[str]        # text of each positional argument
    keywords: list[str]


def calls(code: str) -> list[Call]:
    """Every operator call with its positional argument texts and keyword names."""
    tokens = tokenize(code)
    out: list[Call] = []
    stack: list[list] = []        # [call, index where the current argument starts, paren depth inside it]

    def close_arg(frame: list, end: int) -> None:
        call, begin = frame[0], frame[1]
        arg = [t for _, t in tokens[begin:end]]
        if not arg:
            return
        if len(arg) >= 2 and arg[1] == "=" and re.fullmatch(r"[A-Za-z_]\w*", arg[0]):
            call.keywords.append(arg[0])
        else:
            call.positional.append(" ".join(arg))

    i = 0
    while i < len(tokens):
        kind, text = tokens[i]
        if kind == "ident" and i + 1 < len(tokens) and tokens[i + 1][1] == "(":
            call = Call(text, [], [])
            out.append(call)
            stack.append([call, i + 2, 0])
            i += 2
            continue
        if stack:
            frame = stack[-1]
            if text == "(":
                frame[2] += 1
            elif text == ")" and frame[2]:
                frame[2] -= 1
            elif text == "," and frame[2] == 0:
                close_arg(frame, i)
                frame[1] = i + 1
            elif text == ")":
                close_arg(frame, i)
                stack.pop()
        i += 1
    return out


REQUIRED_ATTRIBUTE = re.compile(r'Required attribute "([A-Za-z_][A-Za-z0-9_]*)" must have a value')


class SignatureBook:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.sigs: dict[str, Signature] = {}
        self.texts: dict[str, str] = {}
        for name, definition in conn.execute("SELECT name, definition FROM operators"):
            sig = parse_signature(name, definition)
            if sig is not None:
                self.sigs[name] = sig
                self.texts[name] = definition or ""
        # Inputs the platform asked for by name although the operator's definition shows a default for them
        # (seen 23 Dec 2026: jump_decay(x, d) -> 'Required attribute "sensitivity" must have a value', 89 times).
        # Learned from the platform's own answer, kept in the vault, checked before anything is queued again.
        self.learned: set[tuple[str, str]] = set()
        try:
            row = conn.execute("SELECT value FROM agent_state WHERE key = 'learned_required'").fetchone()
            self.learned = {(str(o), str(a)) for o, a in json.loads(row[0])} if row and row[0] else set()
        except (sqlite3.Error, ValueError, TypeError, AttributeError):
            self.learned = set()

    def learn_required(self, message: str | None, code: str) -> list[tuple[str, str]]:
        """From a simulation the platform refused with 'Required attribute "x" must have a value': which operator
        of the expression has an input of that name that was not given. Remembered, so it is not simulated again."""
        m = REQUIRED_ATTRIBUTE.search(message or "")
        if not m:
            return []
        attr, found = m.group(1), []
        for call in calls(code):
            sig = self.sigs.get(call.op)
            if sig is None or attr not in sig.params or attr in call.keywords:
                continue
            if sig.params.index(attr) < len(call.positional):       # it was given by position
                continue
            if (call.op, attr) not in self.learned:
                found.append((call.op, attr))
        if found:
            self.learned |= set(found)
            try:
                self.conn.execute("INSERT INTO agent_state(key, value, updated_at) VALUES ('learned_required', ?, datetime('now')) "
                                  "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                                  (json.dumps(sorted(self.learned)),))
            except (sqlite3.Error, TypeError):
                pass
        return found

    def error(self, code: str, groups: set[str] | frozenset[str] = SUPPORT_FIELDS) -> str | None:
        """First argument problem the platform would reject, or None."""
        tokens = [t for _, t in tokenize(code)]
        for i, tok in enumerate(tokens):
            if tok in groups and (i and tokens[i - 1] in ARITH or i + 1 < len(tokens) and tokens[i + 1] in ARITH):
                return f"arithmetic on the group field '{tok}' (groups cannot be multiplied or added)"
        for call in calls(code):
            sig = self.sigs.get(call.op)
            if sig is None:
                continue
            # a name the operator's definition does not contain at all (e.g. ts_decay_exp_window(x, d, decay=0.85):
            # its input is called factor). Only when the word is nowhere in the definition, which may list
            # alternatives in ways the reader above does not split.
            text = self.texts.get(call.op, "")
            for k in call.keywords:
                if k not in sig.params and not sig.variadic and not re.search(rf"\b{re.escape(k)}\b", text):
                    named = [p for p in sig.params if p not in sig.required]
                    return (f"{call.op} has no input named '{k}'"
                            + (f" (its named inputs: {', '.join(named)})" if named else " (it takes no named input)"))
            for op, attr in self.learned:
                if op == call.op and attr not in call.keywords and sig.params.index(attr) >= len(call.positional):
                    return f"{call.op} needs '{attr}' given by name (e.g. {attr}=...): the platform refuses it without"
            given = len(call.positional) + len([k for k in call.keywords if k in sig.required])
            if given < len(sig.required) and not sig.variadic:
                return (f"{call.op} needs {len(sig.required)} inputs ({', '.join(sig.required)}), "
                        f"got {len(call.positional)}")
            if not sig.variadic and len(call.positional) > min(len(sig.params), sig.positional_max):
                extra = sig.params[sig.positional_max:]
                hint = f"; give {', '.join(extra)} by name (e.g. {extra[0]}=...)" if extra else ""
                return (f"{call.op} takes {min(len(sig.params), sig.positional_max)} inputs by position, "
                        f"got {len(call.positional)}{hint}")
            if call.op.startswith("group_") and not sig.variadic:
                for pname, arg in zip(sig.params, call.positional):
                    bare = arg.strip()
                    if pname.lower() not in GROUP_PARAMS and bare in groups:
                        return f"{call.op}: '{bare}' is a group but goes to input '{pname}'"
        return None


# -- platform context ------------------------------------------------------------------------

class Platform:
    """Free fields, themes, pyramids and Power Pool checks, cached per process."""

    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn = engine.conn
        self.signatures = SignatureBook(self.conn)
        self._free: dict[tuple, tuple[float, set[str]]] = {}
        self._themes: tuple[float, dict[tuple, list[dict[str, Any]]]] | None = None
        self._pyramids: tuple[float, dict[tuple, tuple[float | None, int | None]]] | None = None

    def c(self, key: str, default: Any) -> Any:
        return self.e.c(key, default)

    # free simulations ---------------------------------------------------------------------

    def free_enabled(self) -> bool:
        return bool(self.c("quota.free_unused_fields", True))

    # When a field row's own statistics (Alphas, users, coverage) were downloaded for its universe.
    # `last_synced_at` cannot say that: it also moves when the row is only touched by a copy from another
    # universe. Rows from before `stats_synced_at` existed count from the day they were first downloaded,
    # and only when they were downloaded for their own universe.
    STATS_AT = "COALESCE(stats_synced_at, CASE WHEN stats_from IS NULL THEN first_seen_at END)"

    def free_since(self) -> str:
        """Statistics downloaded on or after this date may be trusted for "Alphas = 0".

        The announcement of 2026-11-17 locked the list through 6 Dec ("may change with the next Theme").
        While it is locked, any download since the list was made counts. Afterwards the list can change at
        any time, so only a download after the lock and no older than `quota.free_max_age_days` counts."""
        since = str(self.c("quota.free_list_since", "2026-11-17"))
        locked = str(self.c("quota.free_list_locked_until", "") or "")
        if locked and self.e.today() <= locked:
            return since
        recent = (self.e.now() - timedelta(days=float(self.c("quota.free_max_age_days", 7)))).date().isoformat()
        after_lock = ""
        if locked:
            try:
                after_lock = (date.fromisoformat(locked) + timedelta(days=1)).isoformat()
            except ValueError:
                after_lock = ""
        return max(since, recent, after_lock)

    def free_fields(self, region: str, delay: int, universe: str) -> set[str]:
        key = (region, delay, universe)
        cached = self._free.get(key)
        if cached and self.e.clock() - cached[0] < float(self.c("quota.free_cache_minutes", 10)) * 60:
            return cached[1]
        fields = {r[0] for r in self.conn.execute(
            "SELECT field_id FROM datafields WHERE region = ? AND delay = ? AND universe = ? "
            "AND (underutilized = 1 OR (underutilized IS NULL AND alpha_count = 0)) "
            f"AND {self.STATS_AT} >= ?", (region, delay, universe, self.free_since()))}
        self._free[key] = (self.e.clock(), fields)
        return fields

    def free_list_info(self, region: str, delay: int, universe: str) -> dict[str, Any]:
        """How current the "Alphas = 0" numbers of a universe are: fields, how many have statistics new enough
        to trust, how many of those are free, and the newest download."""
        since = self.free_since()
        row = self.conn.execute(
            f"SELECT COUNT(*), SUM({self.STATS_AT} >= ?), "
            f"SUM((underutilized = 1 OR (underutilized IS NULL AND alpha_count = 0)) AND {self.STATS_AT} >= ?), "
            f"SUM(alpha_count = 0), MAX({self.STATS_AT}) FROM datafields WHERE region = ? AND delay = ? AND universe = ?",
            (since, since, region, delay, universe)).fetchone()
        fields, fresh = int(row[0] or 0), int(row[1] or 0)
        return {"fields": fields, "fresh": fresh, "fresh_share": round(fresh / fields, 3) if fields else 0.0,
                "free": int(row[2] or 0), "unused_listed": int(row[3] or 0), "newest": row[4], "trusted_since": since}

    def is_free(self, fields: set[str], region: str, delay: int, universe: str) -> bool:
        """Only under-utilised fields (plus the PV1 support fields): the platform does not count it (its announcement
        of 2026-12-09). The flag is BRAIN's own; a row not downloaded since the flag exists goes by Alphas = 0."""
        if not self.free_enabled():
            return False
        data = {f for f in fields if f not in SUPPORT_FIELDS}
        return bool(data) and data <= self.free_fields(region, delay, universe)

    # themes ---------------------------------------------------------------------------------

    def _theme_index(self) -> dict[tuple, list[dict[str, Any]]]:
        if self._themes and self.e.clock() - self._themes[0] < 3600:
            return self._themes[1]
        index: dict[tuple, list[dict[str, Any]]] = {}
        for dataset_id, region, delay, universe, raw in self.conn.execute(
                "SELECT dataset_id, region, delay, universe, themes_json FROM datasets "
                "WHERE themes_json IS NOT NULL AND themes_json != '[]'"):
            try:
                themes = json.loads(raw) or []
            except ValueError:
                continue
            index[(dataset_id, region, delay, universe)] = [t for t in themes if isinstance(t, dict)]
        self._themes = (self.e.clock(), index)
        return index

    def themes(self, dataset_id: str | None, region: str, delay: int, universe: str) -> list[dict[str, Any]]:
        """Active themes of a dataset with the matching rule from config (if any)."""
        if not dataset_id:
            return []
        out = []
        for theme in self._theme_index().get((dataset_id, region, delay, universe), []):
            out.append({**theme, "rule": self.theme_rule(str(theme.get("name") or ""))})
        return out

    def theme_rule(self, name: str) -> dict[str, Any] | None:
        today = self.e.today()
        for rule in self.c("themes.rules", []) or []:
            match = str(rule.get("match") or "")
            if match and match.lower() in name.lower():
                until = str(rule.get("until") or "")
                if until and today > until:
                    return None
                return rule
        return None

    def apply_theme(self, settings: dict[str, Any], dataset_id: str | None, region: str, delay: int,
                    universe: str, allowed: list[str] | tuple[str, ...]) -> tuple[dict[str, Any], str | None]:
        """Settings changed to meet an active theme's requirement (share of candidates per config)."""
        if not self.c("themes.apply", True):
            return settings, None
        for theme in self.themes(dataset_id, region, delay, universe):
            rule = theme.get("rule")
            if not rule:
                continue
            neuts = [n for n in (rule.get("neutralizations") or []) if n in allowed]
            if not neuts:
                continue
            if self.e.rng.random() >= float(rule.get("share", self.c("themes.share", 0.7))):
                return settings, None
            out = dict(settings)
            if out.get("neutralization") not in neuts:
                out["neutralization"] = neuts[self.e.rng.randrange(len(neuts))]
            return out, str(theme.get("name"))
        return settings, None

    def dataset_theme_multiplier(self, dataset_id: str, region: str, delay: int, universe: str) -> float:
        best = 1.0
        for theme in self.themes(dataset_id, region, delay, universe):
            try:
                best = max(best, float(theme.get("multiplier") or 1.0))
            except (TypeError, ValueError):
                continue
        return best

    # pyramids -------------------------------------------------------------------------------

    def pyramid(self, region: str, delay: int, category: str | None) -> tuple[float | None, int | None]:
        if self._pyramids is None or self.e.clock() - self._pyramids[0] > 3600:
            rows = self.conn.execute(
                "SELECT region, delay, category_id, multiplier, alpha_count FROM pyramids "
                "WHERE snapshot_date = (SELECT MAX(snapshot_date) FROM pyramids)").fetchall()
            self._pyramids = (self.e.clock(), {(r[0], r[1], r[2]): (r[3], r[4]) for r in rows})
        return self._pyramids[1].get((region, delay, category), (None, None))

    # power pool -----------------------------------------------------------------------------

    def power_pool(self, operators: dict[str, int], fields: set[str]) -> dict[str, Any]:
        rules = self.e.rules.get("power_pool") or {}
        max_ops = rules.get("max_operators")
        max_fields = rules.get("max_fields")
        skip_ops = set(rules.get("operators_not_counted") or [])
        groups = set(rules.get("grouping_fields") or [])
        n_ops = sum(n for op, n in operators.items() if op not in skip_ops)
        n_fields = len({f for f in fields if f not in groups})
        ok = None
        if isinstance(max_ops, int) and isinstance(max_fields, int):
            ok = n_ops <= max_ops and n_fields <= max_fields
        return {"operators": n_ops, "fields": n_fields, "simple_enough": ok}

    # prompt digest ----------------------------------------------------------------------------

    def digest(self, dataset_id: str, region: str, delay: int, universe: str, category: str | None) -> list[str]:
        from vault.agent import regions

        lines = regions.prompt_lines(self.e.playbook(region, delay))        # the region's playbook comes first
        for theme in self.themes(dataset_id, region, delay, universe):
            rule = theme.get("rule") or {}
            need = f"; requirement: {rule.get('requirement')}" if rule.get("requirement") else ""
            lines.append(f"Active theme on this dataset: {theme.get('name')} (x{theme.get('multiplier')}){need}")
        mult, mine = self.pyramid(region, delay, category)
        if mult is not None:
            lines.append(f"Pyramid {region}/D{delay}/{category}: multiplier x{mult}, your submitted alphas in it: {mine}")
        rules = self.e.rules.get("power_pool") or {}
        if isinstance(rules.get("max_operators"), int):
            lines.append(f"Prefer simple alphas: at most {rules['max_operators']} operators "
                         f"({', '.join(rules.get('operators_not_counted') or [])} not counted) and at most "
                         f"{rules.get('max_fields')} data fields besides grouping fields (Power Pool eligible).")
        if self.free_enabled():
            free = self.free_fields(region, delay, universe)
            if free:
                lines.append("Fields marked free=yes have Alphas = 0 on the platform: an alpha using only such fields "
                             "(plus currency, country, exchange, sector, industry, subindustry, market) does not "
                             "count toward the daily simulation limit.")
        return lines


def clock_now() -> float:  # pragma: no cover - convenience for scripts
    return time.monotonic()
