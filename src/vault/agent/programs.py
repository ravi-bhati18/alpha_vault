"""Themes and competitions that run on the platform now, and what the agent does about them.

Two things on BRAIN run for a few weeks and then end: a theme ("D1 Underutilized Fields Power Pool Jan'27",
announced in a message with its dates, its requirements and its recommended datasets) and a competition
(GET /competitions gives its name and dates; an announcement says what it is about, "CHN Delay 1 and Delay 0
Alphas"). Both are already in the vault: `platform_messages` and the `competitions` snapshot.

This module reads them and gives the agent a time-boxed addition to its research focus:

- a program that names regions adds those markets to the agent's targets while it runs;
- a program that asks for under-utilised fields makes the agent use only those in its markets;
- its recommended datasets are researched first, and the model that writes hypotheses is told about it.

When the end date has passed the program is gone, and with it everything it added: the focus is what I set.
Nothing here is invented: every requirement is a phrase of the announcement, shown with its source on the
Research tab, where each program can be switched off. A program whose dates cannot be read has no effect,
because it could not end by itself. The agent still never submits: a program changes what it researches.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

from vault.agent.directions import REGION_WORDS

MONTHS = {m: n for n, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
_MONTH = re.compile(r"\b(" + "|".join(MONTHS) + r")[a-z]*", re.IGNORECASE)
_YEAR2 = re.compile(r"['’`]\s?(\d{2})(?!\d)")
_YEAR4 = re.compile(r"\b(20\d{2})\b")
_DELAY = re.compile(r"\bdelay[\s-]*([01])\b|(?<![A-Za-z0-9])D([01])(?![A-Za-z0-9])", re.IGNORECASE)
_DATASETS = re.compile(r"Recommended datasets for this theme(?:\s*\(([A-Z]{2,4})\))?\s*:\s*([^\n]+)", re.IGNORECASE)
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
LOOK_BACK_DAYS = 120            # announcements older than this are not read: every theme so far ran four weeks


@dataclass
class Program:
    key: str
    kind: str                                   # theme | competition
    title: str
    start: str | None = None                    # ISO dates, both ends included
    end: str | None = None
    regions: list[str] = field(default_factory=list)          # [] = any region
    delays: list[int] = field(default_factory=list)           # [] = not said
    universes: dict[str, str] = field(default_factory=dict)   # region -> the universe it names
    underutilized: bool = False
    datasets: dict[str, list[str]] = field(default_factory=dict)   # region ("" = every region of it) -> dataset ids
    multiplier: str | None = None               # the announcement's line, as written
    requirements: str | None = None             # the announcement's own words
    source: str = ""
    status: str | None = None                   # a competition: my status in it, as the platform gives it

    def state(self, today: str) -> str:
        if not self.start or not self.end:
            return "dates not read"
        return "ended" if today > self.end else "upcoming" if today < self.start else "running"

    def has_scope(self) -> bool:
        return bool(self.regions or self.underutilized or self.datasets)


# -- reading ---------------------------------------------------------------------------------------


def _clean(text: Any) -> str:
    return re.sub(r"[ \t\r]+", " ", re.sub(r"<[^>]+>", " ", str(text or ""))).strip()


def _day(part: str, near: date) -> date | None:
    """One end of "21st December'26 - 17th January'27" or "December 7`th - January 3`rd": the year is taken from
    the text, else the one that puts the day nearest to the announcement."""
    month = _MONTH.search(part)
    if not month:
        return None
    year = None
    found = _YEAR2.search(part)
    if found:
        year, part = 2000 + int(found.group(1)), part[:found.start()] + " " + part[found.end():]
    else:
        found = _YEAR4.search(part)
        if found:
            year, part = int(found.group(1)), part[:found.start()] + " " + part[found.end():]
    number = re.search(r"(?<!\d)(\d{1,2})(?!\d)", part)
    if not number:
        return None
    options = []
    for y in ([year] if year else [near.year - 1, near.year, near.year + 1]):
        try:
            options.append(date(y, MONTHS[month.group(1).lower()], int(number.group(1))))
        except ValueError:
            continue
    return min(options, key=lambda d: abs((d - near).days)) if options else None


def duration(text: str, created: date) -> tuple[str | None, str | None]:
    """The two dates of a "Duration:" line. (None, None) when they cannot be read for certain."""
    line = re.search(r"Duration\s*:\s*([^\n(]+)", text, re.IGNORECASE)
    if not line:
        return None, None
    parts = re.split(r"\s+[-–—]\s+|\s+to\s+", line.group(1).strip(), maxsplit=1)
    if len(parts) != 2:
        return None, None
    start = _day(parts[0], created)
    end = _day(parts[1], start or created) if start else None
    if not start or not end:
        return None, None
    if end < start:                               # "December 7 - January 3": the end is in the next year
        try:
            end = end.replace(year=end.year + 1)
        except ValueError:
            return None, None
    if (end - start).days > 200 or abs((start - created).days) > 60:
        return None, None
    return start.isoformat(), end.isoformat()


def _scope(text: str, markets: dict[str, dict[str, Any]]) -> tuple[list[str], list[int], dict[str, str]]:
    """Regions, delays and universes a text names. Region codes only as written in capitals (EUR, CHN)."""
    regions = [r for _, r in sorted((m.start(), code) for code in markets
                                    for m in [re.search(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])", text)] if m)]
    for word, code in REGION_WORDS.items():
        if code in markets and code not in regions and re.search(rf"\b{word}\b", text, re.IGNORECASE):
            regions.append(code)
    if re.search(r"\bany region\b|\ball regions\b", text, re.IGNORECASE):
        regions = []
    delays = sorted({int(a or b) for a, b in _DELAY.findall(text)}, reverse=True)
    universes = {}
    for region in regions:
        for name in sorted(markets[region]["universes"], key=len, reverse=True):
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", text, re.IGNORECASE):
                universes[region] = name
                break
    return regions, delays, universes


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def read_theme(title: str, text: str, created: str, markets: dict[str, dict[str, Any]]) -> Program | None:
    """A theme from its announcement. None when the message does not announce one."""
    title, text = _clean(title), re.sub(r"<[^>]+>", " ", str(text or "")).replace("\r", "")
    if not re.search(r"\btheme\b", title, re.IGNORECASE) or not re.search(r"Duration\s*:", text, re.IGNORECASE):
        return None
    try:
        day = date.fromisoformat(created[:10])
    except ValueError:
        return None
    name = re.sub(r"^[^A-Za-z0-9\"“]*(launching\s+)?(a\s+)?(new\s+)?", "", title, flags=re.IGNORECASE)
    name = re.sub(r"\s+for\s+consultants\s*$", "", name, flags=re.IGNORECASE).strip(" \"“”'")
    name = re.sub(r"\s+theme$", "", name, flags=re.IGNORECASE).strip(" \"“”'") or name
    start, end = duration(text, day)
    block = re.search(r"Requirements\s*:(.*?)(?=Recommended datasets|Alphas that match|Learn more|$)", text, re.IGNORECASE | re.DOTALL)
    wanted = " ".join((block.group(1) if block else "").split())[:500]
    regions, delays, universes = _scope(wanted, markets)
    if not regions and not re.search(r"\bany region\b", wanted, re.IGNORECASE):
        regions, _, universes = _scope(name, markets)          # "EUR/D1 TOP800 Theme": the name says it
    if not delays:
        delays = _scope(name, markets)[1]
    datasets: dict[str, list[str]] = {}
    for region, line in _DATASETS.findall(text):
        ids = []
        for token in line.split(","):
            token = token.strip()
            found = _ID.match(token)
            if not found:
                break
            ids.append(found.group(0))
            if found.end() != len(token):          # "model140 Learn more: ...": the list ended inside this piece
                break
        listed = datasets.setdefault(region.upper() if region else "", [])
        listed += [i for i in ids if i not in listed]
    line = re.search(r"Multiplier\s*:\s*([^\n]+)", text, re.IGNORECASE)
    return Program(key=f"theme:{created[:10]}:{_slug(name)}", kind="theme", title=name, start=start, end=end, regions=regions,
                   delays=delays, universes=universes, underutilized="underutili" in wanted.lower(), datasets=datasets,
                   multiplier=" ".join(line.group(1).split())[:240] if line else None, requirements=wanted or None,
                   source=f"announcement of {created[:10]}")


def read_competition(item: dict[str, Any], messages: list[dict[str, Any]], markets: dict[str, dict[str, Any]]) -> Program | None:
    """A competition from GET /competitions, with what an announcement says it is about."""
    comp_id, name = str(item.get("id") or ""), _clean(item.get("name"))
    start, end = str(item.get("startDate") or "")[:10], str(item.get("endDate") or "")[:10]
    if not comp_id or not name or len(start) != 10 or len(end) != 10:
        return None
    spaced = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", comp_id)        # CAC2026 is written "CAC 2026" in announcements
    said, source = "", "the competitions list"
    try:
        earliest = (date.fromisoformat(start) - timedelta(days=30)).isoformat()      # announced up to a month before
    except ValueError:
        return None
    for m in messages:
        day = str(m.get("date_created") or "")[:10]
        if not earliest <= day <= end:
            continue
        body = f"{_clean(m.get('title'))}. {_clean(m.get('text'))}"
        if any(n and n.lower() in body.lower() for n in (name, comp_id, spaced)):
            said, source = body[:1500], f"the competitions list and the announcement of {day}"
            break
    regions, delays, universes = _scope(f"{name}. {said}", markets)
    return Program(key=f"competition:{comp_id}", kind="competition", title=name, start=start, end=end, regions=regions,
                   delays=delays, universes=universes, underutilized=False, requirements=said[:500] or None, source=source,
                   status=str(item.get("status") or "") or None)


def markets_of(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    """Regions of this account with their universes and delays (OPTIONS /simulations). Region ALL is not one."""
    out: dict[str, dict[str, Any]] = {}
    try:
        rows = conn.execute("SELECT option, region, value FROM settings_options WHERE option IN ('region', 'universe', 'delay') "
                            "AND instrument_type = 'EQUITY'").fetchall()
    except sqlite3.OperationalError:
        return out
    for option, _, value in rows:
        if option == "region" and value != "ALL":
            out[value] = {"universes": [], "delays": []}
    for option, region, value in rows:
        if region in out and option == "universe":
            out[region]["universes"].append(value)
        elif region in out and option == "delay" and str(value).lstrip("-").isdigit():
            out[region]["delays"].append(int(value))
    return out


def collect(conn: sqlite3.Connection, today: str) -> list[Program]:
    """Every theme and competition that runs now or starts later, newest first."""
    markets = markets_of(conn)
    since = (date.fromisoformat(today) - timedelta(days=LOOK_BACK_DAYS)).isoformat()
    try:
        messages = [dict(r) for r in conn.execute(
            "SELECT title, text, date_created FROM platform_messages WHERE type = 'ANNOUNCEMENT' AND date_created >= ? "
            "ORDER BY date_created DESC", (since,)).fetchall()]
    except sqlite3.OperationalError:
        messages = []
    found: dict[str, Program] = {}
    for m in messages:
        program = read_theme(m["title"], m["text"], str(m["date_created"] or ""), markets)
        if program is not None:
            found.setdefault(program.key, program)
    try:
        row = conn.execute("SELECT raw_json FROM platform_snapshots WHERE kind = 'competitions' ORDER BY snapshot_date DESC "
                           "LIMIT 1").fetchone()
        body = json.loads(row[0]) if row else {}
    except (sqlite3.OperationalError, ValueError):
        body = {}
    items = body.get("results") if isinstance(body, dict) else body
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            program = read_competition(item, messages, markets)
            if program is not None:
                found.setdefault(program.key, program)
    return sorted((p for p in found.values() if p.state(today) != "ended"),
                  key=lambda p: (p.state(today) != "running", p.end or "9999", p.key))


# -- what the agent does about them -------------------------------------------------------------------


def followed(program: Program, cfg_get: Any) -> bool:
    """Do I follow this one? `programs.follow: auto` follows every program that can be followed, unless I switched it
    off; `ask` follows only the ones I switched on."""
    if not cfg_get("programs.enabled", True):
        return False
    if program.key in (cfg_get("programs.off", []) or []):
        return False
    if program.key in (cfg_get("programs.on", []) or []):
        return True
    return str(cfg_get("programs.follow", "ask")) == "auto"


@dataclass
class Overlay:
    """What the followed programs that run today add to the focus."""
    targets: list[tuple[str, int, str]] = field(default_factory=list)
    under: list[tuple[str | None, int | None]] = field(default_factory=list)      # (region or any, delay or any)
    datasets: dict[str, set[str]] = field(default_factory=dict)                   # region -> recommended datasets
    programs: list[Program] = field(default_factory=list)
    notes: dict[str, list[str]] = field(default_factory=dict)                     # program -> what could not be done

    def under_only(self, region: str, delay: int) -> bool:
        return any(r in (None, region) and d in (None, delay) for r, d in self.under)

    def recommended(self, region: str, dataset_id: str) -> bool:
        return dataset_id in self.datasets.get(region, ()) or dataset_id in self.datasets.get("", ())

    def signature(self) -> str:
        return json.dumps([sorted(self.targets), sorted(self.under, key=str), sorted(p.key for p in self.programs)], default=str)


def overlay(conn: sqlite3.Connection, programs: list[Program], cfg_get: Any, today: str,
            focus: list[tuple[str, int, str]]) -> Overlay:
    """`focus` = the markets I set myself: a program that names a region I already research uses my universe."""
    out = Overlay()
    markets = markets_of(conn)
    for p in programs:
        if p.state(today) != "running" or not p.has_scope() or not followed(p, cfg_get):
            continue
        out.programs.append(p)
        notes = out.notes.setdefault(p.key, [])
        delays = p.delays or [1]
        for region in p.regions:
            for delay in delays:
                if region not in markets or delay not in markets[region]["delays"]:
                    notes.append(f"{region} delay {delay} is not available to this account")
                    continue
                universe = p.universes.get(region) or next((u for r, d, u in focus if (r, d) == (region, delay)), None) \
                    or next((u for r, _, u in focus if r == region), None)
                have = [r[0] for r in conn.execute(
                    "SELECT universe FROM datafields WHERE region = ? AND delay = ? GROUP BY 1 ORDER BY COUNT(*) DESC",
                    (region, delay))]
                if universe is None:
                    universe = have[0] if have else None
                if universe is None or universe not in have:
                    notes.append(f"no data fields of {region} delay {delay}{' ' + universe if universe else ''} are in the "
                                 "vault: sync them and the agent works there too")
                    continue
                if (region, delay, universe) not in out.targets:
                    out.targets.append((region, delay, universe))
        if p.underutilized:
            for region in p.regions or [None]:
                for delay in p.delays or [None]:
                    out.under.append((region, delay))
        for region, ids in p.datasets.items():
            for name in ([region] if region else (p.regions or [""])):
                out.datasets.setdefault(name, set()).update(ids)
    return out


def describe(p: Program) -> str:
    """One line for a prompt or the page: where and what, in the announcement's terms."""
    where = ", ".join(f"{r}{' ' + p.universes[r] if r in p.universes else ''}" for r in p.regions) or "any region"
    delay = " and ".join(f"delay {d}" for d in p.delays) or "any delay"
    return f"{where}, {delay}" + (", only under-utilised fields" if p.underutilized else "")


def prompt_lines(over: Overlay, region: str, delay: int) -> list[str]:
    """What the model that writes hypotheses or programs is told, for work in one market."""
    lines = []
    for p in over.programs:
        if (p.regions and region not in p.regions) or (p.delays and delay not in p.delays):
            continue
        ids = sorted(set(p.datasets.get(region, [])) | set(p.datasets.get("", [])))
        lines += ["", f"RUNNING ON THE PLATFORM UNTIL {p.end} ({p.source}): {p.kind} \"{p.title}\" for {describe(p)}."
                      + (f" Its requirements as announced: {p.requirements}" if p.requirements and p.kind == "theme" else "")
                      + (f" Datasets it recommends here: {', '.join(ids)}." if ids else "")
                      + (" Prefer work that fits it." if not p.underutilized else
                         " Here the agent uses only under-utilised fields (and the grouping fields): other fields are refused.")]
    return lines


def view(conn: sqlite3.Connection, cfg_get: Any, today: str, focus: list[tuple[str, int, str]]) -> list[dict[str, Any]]:
    """Every program for the Research tab: what was read, whether I follow it, and what that does."""
    programs = collect(conn, today)
    over = overlay(conn, programs, cfg_get, today, focus)
    active = {p.key for p in over.programs}
    out = []
    for p in programs:
        state = p.state(today)
        does = []
        if p.key in active:
            mine = [f"{r} delay {d} {u}" for r, d, u in over.targets
                    if (r in p.regions) and (not p.delays or d in p.delays) and (r, d, u) not in focus]
            if mine:
                does.append("works also in " + ", ".join(mine))
            if p.underutilized:
                does.append("uses only under-utilised fields in " + describe(p).split(", only")[0])
            if p.datasets:
                does.append("researches its recommended datasets first")
            does += over.notes.get(p.key, [])
        try:
            left = (date.fromisoformat(p.end) - date.fromisoformat(today)).days if p.end else None
        except ValueError:
            left = None
        out.append({**asdict(p), "state": state, "days_left": left, "scope": describe(p), "can_follow": p.has_scope() and state != "dates not read",
                    "followed": followed(p, cfg_get) and p.has_scope() and state != "dates not read", "active": p.key in active,
                    "does": does})
    return out


__all__ = ["Program", "Overlay", "collect", "overlay", "followed", "view", "prompt_lines", "read_theme", "read_competition",
           "duration", "markets_of", "describe"]
