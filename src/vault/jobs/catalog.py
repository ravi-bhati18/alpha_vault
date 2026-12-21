"""Phase 3: datasets and data fields for every instrument / region / delay / universe combo.

Data fields come a whole market (instrument / region / delay / universe) at a time: `GET /data-fields`
with `Accept: application/json;version=3.0`, the four scope parameters and no `limit` answers with every
field of the market in one response (verified 2026-12-09: 2,744 of 2,744 fields of JPN/D0/TOP1600 in
4.7 s). That is `datafields.bulk: true`: one request per market instead of one per 50 fields. Every answer
is checked against the dataset list; a market the server does not hand over whole (region ALL is said to
be one) and a dataset whose number of fields differs are downloaded the old way.

The old way: fields are paged per dataset with `dataset.id=`, because a plain combo query refuses offsets
of 10,000 and more (USA/D1/TOP3000 alone has ~91k fields). The server allows 30 data-field requests a
minute and 50 fields a page, so the only way to be faster there is to ask for less:

- a dataset is downloaded for ONE universe of its region / delay; the other universes have the same
  field list and are filled from that download (their own coverage and counts are kept);
- a dataset is downloaded again only when its field count or update date changed (`--full` = all).

A full refresh is about 11,400 requests instead of 35,600; a normal sync only the changed datasets.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from vault import parsers
from vault.client.brain import ApiError, RetryExhaustedError
from vault.jobs.base import Job, Run, now_iso, save_cursor
from vault.jobs.scope import Combo, combos
from vault.jobs.sync import _stamp
from vault.storage.db import Transaction, upsert

logger = logging.getLogger(__name__)

DATAFIELD_PAGE = 50          # server maximum (limit=100 -> "pagination limit too high")
OFFSET_LIMIT = 10_000        # offsets at or above this are refused
FIELD_TYPES = ("MATRIX", "VECTOR", "GROUP")
DEFAULT_SECONDS_PER_REQUEST = 2.0  # data-fields: the server allows 30 requests a minute
BULK_ACCEPT = {"Accept": "application/json;version=3.0"}   # the API version that hands a market over whole
BULK_TIMEOUT = 180.0         # seconds without a byte; a large market is ~40 MB and takes the server a while
BULK_CHUNK = 2000            # rows per transaction, so another process (the agent) is never locked out for long


class _Scoped(Job):
    """A run limited with --only keeps its own resume cursor, so the full sync's cursor is untouched."""

    def __init__(self, ctx):
        super().__init__(ctx)
        if ctx.only:
            self.name = f"{type(self).name}:{ctx.only.upper()}"


def _regions(job: Job) -> list[str] | None:
    regions = job.ctx.settings.datafields.get("regions")
    return list(regions) if regions else None


class DatasetsJob(_Scoped):
    name = "datasets"
    KEY = ("dataset_id", "instrument_type", "region", "delay", "universe")

    def plan(self) -> str:
        if self.ctx.conn is None:
            return "no database yet; run `vault sync settings` first"
        n = len(combos(self.ctx.conn, _regions(self), self.ctx.only))
        return f"{n} combos -> about {n} requests (one page each), roughly {math.ceil(n * 2 / 60)} min"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        all_combos = combos(self.conn, _regions(self), self.ctx.only)
        start = int(cursor["next"]) if cursor else 0
        for i in range(start, len(all_combos)):
            combo = all_combos[i]
            items = self._fetch_combo(run, combo)
            now = now_iso()
            with Transaction(self.conn):
                for item in items:
                    if isinstance(item, dict) and item.get("id"):
                        upsert(self.conn, "datasets", _stamp(parsers.dataset_row(item, combo.columns()), now), self.KEY)
                        run.rows_upserted += 1
                save_cursor(self.conn, self.name, {"next": i + 1})
            self.ctx.echo(f"  datasets {i + 1}/{len(all_combos)} {combo}: {len(items)}")
            self.fetched(run, len(items))

    def _fetch_combo(self, run: Run, combo: Combo) -> list[dict[str, Any]]:
        try:
            resp = self.ctx.client.get("/data-sets", combo.params())
        except RetryExhaustedError:
            raise
        except ApiError as exc:
            run.notes.append(f"{combo}: {exc}")
            logger.warning("datasets %s skipped: %s", combo, exc)
            return []
        body = resp.json()
        self.archive_page(run, body, resp)
        items = list(body.get("results") or [])
        count = int(body.get("count") or len(items))
        # Seen so far: one response holds everything. Page anyway if the server ever says otherwise.
        while len(items) < count:
            try:
                resp = self.ctx.client.get("/data-sets", {**combo.params(), "limit": DATAFIELD_PAGE, "offset": len(items)})
            except RetryExhaustedError:
                raise
            except ApiError as exc:
                run.notes.append(f"{combo}: datasets paging stopped at {len(items)}/{count}: {exc}")
                break
            body = resp.json()
            self.archive_page(run, body, resp)
            more = list(body.get("results") or [])
            if not more:
                break
            items += more
        return items


# Never differ between universes: taken from whichever universe was downloaded.
STATIC_COLUMNS = ("dataset_id", "dataset_name", "type", "description", "category_id", "subcategory_id", "date_created")
# Can differ per universe: a row filled from another universe keeps its own, a new one is marked `stats_from`.
STAT_COLUMNS = ("coverage", "date_coverage", "user_count", "alpha_count", "pyramid_multiplier", "themes_json", "underutilized")
FIELD_KEY = ("field_id", "instrument_type", "region", "delay", "universe")


def needs_sync(alias: str = "") -> str:
    a = f"{alias}." if alias else ""
    return (f"({a}fields_synced_count IS NULL OR {a}fields_synced_count != {a}field_count "
            f"OR {a}fields_synced_updated IS NOT {a}date_updated)")


@dataclass(frozen=True, order=True)
class FieldTask:
    region: str
    delay: int
    instrument_type: str
    dataset_id: str
    universe: str    # the universe that is downloaded
    field_type: str  # '' = all types; set only when one dataset exceeds the offset limit
    field_count: int = 0
    copies: tuple[str, ...] = ()   # universes with the same field list, filled from this download

    @property
    def combo(self) -> Combo:
        return Combo(self.instrument_type, self.region, self.delay, self.universe)

    def key(self) -> list[Any]:
        return [self.region, self.delay, self.instrument_type, self.dataset_id, self.universe, self.field_type]

    def params(self, offset: int) -> dict[str, Any]:
        p = {**self.combo.params(), "dataset.id": self.dataset_id, "limit": DATAFIELD_PAGE, "offset": offset}
        if self.field_type:
            p["type"] = self.field_type
        return p


def _width(universe: str) -> int:
    digits = re.findall(r"\d+", universe)
    return int(digits[-1]) if digits else 0


def preferred_universes(conn: sqlite3.Connection) -> dict[tuple[str, int], str]:
    """The universe the agent researches in each region / delay: that one gets the real download."""
    try:
        from vault.agent.settings import get_path, load_agent_config
        targets = get_path(load_agent_config(conn), "scope.targets", []) or []
        return {(str(t["region"]), int(t.get("delay", 1))): str(t["universe"])
                for t in targets if isinstance(t, dict) and t.get("region") and t.get("universe")}
    except Exception:   # no agent tables yet (a fresh vault): the widest universe is used
        return {}


def research_first(conn: sqlite3.Connection) -> dict[tuple[str, int], int]:
    """(region, delay) -> place in line for the data-field download: the agent's own targets, then where my
    alphas are (most first), then USA delay 1. The agent can start on those while the rest is still coming."""
    order = list(preferred_universes(conn))
    try:
        order += [(str(r[0]), int(r[1])) for r in conn.execute(
            "SELECT region, delay, COUNT(*) FROM alphas WHERE region IS NOT NULL AND delay IS NOT NULL "
            "GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 8")]
    except sqlite3.Error:
        pass
    order.append(("USA", 1))
    place: dict[tuple[str, int], int] = {}
    for key in order:
        place.setdefault(key, len(place))
    return place


def task_order(place: dict[tuple[str, int], int] | None):
    """Sort key for field tasks: by name (place None), or my research targets first."""
    if place is None:
        return lambda t: (0, t)
    return lambda t: (place.get((t.region, t.delay), len(place)), t)


def field_tasks(conn: sqlite3.Connection, regions: list[str] | None = None, only: str | None = None,
                full: bool = False, place: dict[tuple[str, int], int] | None = None) -> list[FieldTask]:
    """One task per dataset whose fields must be downloaded (every dataset with `full`)."""
    allowed = set(combos(conn, regions, only))
    prefer = preferred_universes(conn)
    classes: dict[tuple, list[str]] = {}
    for r in conn.execute("SELECT instrument_type, region, delay, universe, dataset_id, field_count, date_updated "
                          f"FROM datasets WHERE field_count > 0 {'' if full else 'AND ' + needs_sync()}"):
        if Combo(r["instrument_type"], r["region"], r["delay"], r["universe"]) in allowed:
            classes.setdefault((r["region"], r["delay"], r["instrument_type"], r["dataset_id"], r["field_count"],
                                r["date_updated"]), []).append(r["universe"])
    tasks = []
    for (region, delay, instrument, dataset_id, count, _), universes in classes.items():
        want = prefer.get((region, delay))
        ref = want if want in universes else min(universes, key=lambda u: (-_width(u), u))
        copies = tuple(sorted(u for u in universes if u != ref))
        types = FIELD_TYPES if count > OFFSET_LIMIT - DATAFIELD_PAGE else ("",)   # type filter: unverified
        tasks += [FieldTask(region, delay, instrument, dataset_id, ref, t, count, copies) for t in types]
    return sorted(tasks, key=task_order(place))


def bulk_markets(conn: sqlite3.Connection, regions: list[str] | None = None, only: str | None = None,
                 full: bool = False, place: dict[tuple[str, int], int] | None = None) -> list[tuple[Combo, int, int]]:
    """(market, datasets, fields) for every market with a dataset whose fields must be downloaded (every
    market with `full`): my research targets first when `place` is given, and the universe I research first."""
    allowed = set(combos(conn, regions, only))
    prefer = preferred_universes(conn)
    found = []
    for r in conn.execute("SELECT instrument_type, region, delay, universe, COUNT(*) AS n, SUM(field_count) AS fields "
                          f"FROM datasets WHERE field_count > 0 {'' if full else 'AND ' + needs_sync()} GROUP BY 1, 2, 3, 4"):
        combo = Combo(r["instrument_type"], r["region"], r["delay"], r["universe"])
        if combo in allowed:
            found.append((combo, int(r["n"]), int(r["fields"] or 0)))

    def order(item: tuple[Combo, int, int]):
        c = item[0]
        return (place.get((c.region, c.delay), len(place)) if place is not None else 0, c.region, c.delay,
                prefer.get((c.region, c.delay)) != c.universe, c)
    return sorted(found, key=order)


def bulk_seconds(fields: int, markets: int) -> float:
    """A guess before anything is measured: a few seconds a market plus the download (~0.5 KB a field)."""
    return markets * 4.0 + fields / 2000.0


def seconds_per_request(conn: sqlite3.Connection, jobs: tuple[str, ...] = ("datafields",),
                        default: float = DEFAULT_SECONDS_PER_REQUEST) -> float:
    """Measured from past runs of `jobs` when there are any, else a conservative default."""
    marks = ", ".join("?" for _ in jobs)
    row = conn.execute(
        "SELECT SUM(requests), SUM((julianday(finished_at) - julianday(started_at)) * 86400) "
        f"FROM extraction_runs WHERE job IN ({marks}) AND requests > 20 AND finished_at IS NOT NULL",
        jobs,
    ).fetchone()
    if row and row[0] and row[1]:
        return max(1.0, row[1] / row[0])
    return default


def describe_plan(conn: sqlite3.Connection, regions: list[str] | None, start_index: int = 0,
                  only: str | None = None, full: bool = False, bulk: bool = False) -> dict[str, Any]:
    if bulk:
        markets = bulk_markets(conn, regions, only, full)
        fields = sum(m[2] for m in markets)
        return {"tasks": sum(m[1] for m in markets), "fields": fields, "rows": fields, "requests": len(markets),
                "combos": len(markets), "bulk": True, "eta_hours": bulk_seconds(fields, len(markets)) / 3600,
                "seconds_per_request": bulk_seconds(fields, len(markets)) / max(1, len(markets))}
    tasks = field_tasks(conn, regions, only, full)[start_index:]
    pages = sum(max(1, math.ceil(t.field_count / DATAFIELD_PAGE)) for t in tasks)
    groups = list({tuple(t.key()[:5]): t for t in tasks}.values())
    return {"tasks": len(tasks), "fields": sum(t.field_count for t in groups),
            "rows": sum(t.field_count * (1 + len(t.copies)) for t in groups), "requests": pages,
            "combos": len({(t.region, t.delay, u) for t in tasks for u in (t.universe, *t.copies)}),
            "seconds_per_request": DEFAULT_SECONDS_PER_REQUEST, "eta_hours": pages * DEFAULT_SECONDS_PER_REQUEST / 3600}


def _duration(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 5400 else f"{max(1, round(seconds / 60))} min"


class DatafieldsJob(_Scoped):
    name = "datafields"
    KEY = FIELD_KEY

    def plan(self) -> str:
        if self.ctx.conn is None:
            return "no database yet; run `vault sync settings` and `vault sync datasets` first"
        if not self.ctx.conn.execute("SELECT 1 FROM datasets LIMIT 1").fetchone():
            return "datasets table is empty; run `vault sync datasets` first"
        p = describe_plan(self.ctx.conn, _regions(self), only=self.ctx.only, full=self.ctx.full, bulk=self._bulk_on())
        if not p["tasks"]:
            return "nothing to download: no dataset changed since its fields were synced (`--full` downloads all)"
        if p.get("bulk"):
            return (f"{p['requests']} markets with {p['tasks']:,} {'datasets' if self.ctx.full else 'changed datasets'}, "
                    f"{p['fields']:,} fields -> one request per market, about {_duration(p['eta_hours'] * 3600)} "
                    "(a market the server does not hand over whole is paged per dataset; no network used for this estimate)")
        return (f"{p['tasks']:,} {'datasets' if self.ctx.full else 'changed datasets'}, {p['fields']:,} fields "
                f"({p['rows']:,} rows over {p['combos']} combos) -> {p['requests']:,} requests at "
                f"~{p['seconds_per_request']:.1f} s each = about {_duration(p['requests'] * p['seconds_per_request'])} "
                "(resumable; no network used for this estimate)")

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        if not self.conn.execute("SELECT 1 FROM datasets LIMIT 1").fetchone():
            raise RuntimeError("datasets table is empty; run `vault sync datasets` first")
        full = bool(self.ctx.full or (cursor or {}).get("full"))   # an interrupted full pass stays a full pass
        # `datafields.order: targets` (config/settings.yaml): the regions I research are downloaded first.
        targets_first = str((getattr(self.ctx.settings, "datafields", None) or {}).get("order", "name")) == "targets"
        place = research_first(self.conn) if targets_first else None
        if self._bulk_on():
            # every market in one request each; what is left after it (a market the server refused, a dataset
            # whose number of fields differs) is listed below as "still to download" and paged the old way
            self._bulk(run, cursor, full, place)
            cursor = cursor if isinstance((cursor or {}).get("task"), list) else None
            full = False
        if not full:
            local = self._fill_from_siblings()
            if local:
                self.ctx.echo(f"datafields: {local:,} rows filled from a universe that is already synced (no requests)")
        tasks = field_tasks(self.conn, _regions(self), self.ctx.only, full, place)
        if not tasks:
            self.ctx.echo("datafields: nothing to download, no dataset changed since its fields were synced")
            return
        if place:
            self.ctx.echo("datafields: my research targets first (" + ", ".join(
                f"{r} D{d}" for (r, d), _ in sorted(place.items(), key=lambda kv: kv[1])[:4]) + "), then the other regions")
        index, offset = self._resume(tasks, cursor, full, task_order(place))
        pages = [max(1, math.ceil(t.field_count / DATAFIELD_PAGE)) for t in tasks]
        left = sum(pages[index:])
        self.ctx.echo(f"datafields: {len(tasks) - index:,} datasets to download, {left:,} requests, "
                      f"about {_duration(left * DEFAULT_SECONDS_PER_REQUEST)}")
        started, first_page = datetime.now(), run.page

        while index < len(tasks):
            task = tasks[index]
            items, count = self._page(run, task, offset)
            offset += len(items or [])
            finished = not items or offset >= count or offset >= OFFSET_LIMIT
            if finished:
                index, offset = index + 1, 0
            left = sum(pages[index:])
            rate = max(1.0, (datetime.now() - started).total_seconds() / max(run.page - first_page, 1))
            progress = {"done": index, "total": len(tasks), "requests_left": left, "seconds_left": round(left * rate)}
            next_cursor = ({"task": tasks[index].key(), "offset": offset, "full": full, "progress": progress}
                           if index < len(tasks) else None)
            now = now_iso()
            with Transaction(self.conn):
                for row in items or []:
                    # stats_synced_at: this row's own Alphas / users / coverage were downloaded now (the agent
                    # trusts "Alphas = 0" only from that; last_synced_at also moves on a copy from another universe)
                    upsert(self.conn, "datafields", {**_stamp(row, now), "stats_from": None, "stats_synced_at": now}, self.KEY)
                    for universe in task.copies:
                        _upsert_copy(self.conn, row, universe, task.universe, now)
                    run.rows_upserted += 1 + len(task.copies)
                if finished and (index == len(tasks) or tasks[index].key()[:5] != task.key()[:5]):
                    _mark_synced(self.conn, task, now)
                save_cursor(self.conn, self.name, next_cursor)
            if finished and (index % 25 == 0 or index == len(tasks)):
                self.ctx.echo(f"  datafields {index}/{len(tasks)} datasets, {run.rows_fetched + len(items or []):,} fields, "
                              + (f"about {_duration(left * rate)} left" if left else "done"))
            self.fetched(run, len(items or []))

    def _bulk_on(self) -> bool:
        return bool((getattr(self.ctx.settings, "datafields", None) or {}).get("bulk", False))

    def _bulk(self, run: Run, cursor: dict[str, Any] | None, full: bool, place: dict[tuple[str, int], int] | None) -> None:
        """Every market that needs it in one request each. A full pass remembers the markets it has had, so a
        restart goes on with the next one."""
        had = {tuple(k) for k in ((cursor or {}).get("bulk_done") or []) if isinstance(k, list)} if full else set()
        markets = [m for m in bulk_markets(self.conn, _regions(self), self.ctx.only, full, place) if tuple(m[0].key()) not in had]
        if not markets:
            return
        fields_left = sum(m[2] for m in markets)
        self.ctx.echo(f"datafields: {len(markets)} markets, {fields_left:,} fields, one request per market, "
                      f"about {_duration(bulk_seconds(fields_left, len(markets)))}")
        started, got, whole = datetime.now(), 0, 0
        for index, (combo, _, expected) in enumerate(markets, 1):
            rows = self._bulk_market(run, combo)
            now = now_iso()
            if rows is None and full:       # a full pass pages this market again, whatever was synced before
                with Transaction(self.conn):
                    self.conn.execute("UPDATE datasets SET fields_synced_count = NULL WHERE instrument_type = ? AND region = ? "
                                      "AND delay = ? AND universe = ? AND field_count > 0", combo.key())
            for start in range(0, len(rows or []), BULK_CHUNK):
                with Transaction(self.conn):
                    for row in rows[start:start + BULK_CHUNK]:
                        upsert(self.conn, "datafields", {**_stamp(row, now), "stats_from": None, "stats_synced_at": now}, self.KEY)
            differ = self._mark_market(combo, rows, now) if rows is not None else 0
            had.add(tuple(combo.key()))
            fields_left -= expected
            got += len(rows or [])
            whole += rows is not None
            elapsed = (datetime.now() - started).total_seconds()
            left = len(markets) - index
            seconds = (elapsed / got * fields_left + 4.0 * left) if got else bulk_seconds(fields_left, left)
            with Transaction(self.conn):
                save_cursor(self.conn, self.name, {"full": full, "bulk_done": sorted(list(k) for k in had) if full else [],
                                                   "progress": {"done": index, "total": len(markets), "unit": "markets",
                                                                "requests_left": left, "seconds_left": round(seconds)}})
            run.rows_upserted += len(rows or [])
            self.ctx.echo(f"  datafields {index}/{len(markets)} {combo}: "
                          + ("not handed over whole, its datasets are paged" if rows is None else f"{len(rows):,} fields"
                             + (f" ({differ} datasets differ from the dataset list and are paged)" if differ else ""))
                          + (f", about {_duration(seconds)} left" if left else ""))
            self.fetched(run, len(rows or []))
        self.ctx.echo(f"datafields: {whole} of {len(markets)} markets came whole, {got:,} fields in {len(markets)} requests")

    def _bulk_market(self, run: Run, combo: Combo) -> list[dict[str, Any]] | None:
        """The fields of one market from one request, or None when the answer is not the whole market."""
        try:
            resp = self.ctx.client.get("/data-fields", combo.params(), headers=BULK_ACCEPT, timeout=BULK_TIMEOUT)
            body = resp.json()
        except (ApiError, ValueError) as exc:
            run.notes.append(f"{combo} in one request: {exc}")
            logger.warning("datafields %s in one request failed, paging instead: %s", combo, exc)
            return None
        results = body if isinstance(body, list) else (body.get("results") if isinstance(body, dict) else None)
        count = body.get("count") if isinstance(body, dict) else None
        if not isinstance(results, list) or not results or (isinstance(count, int) and count != len(results)):
            size = len(results) if isinstance(results, list) else "no"
            run.notes.append(f"{combo} in one request: {size} rows, count {count}")
            logger.warning("datafields %s in one request gave %s rows (count %s), paging instead", combo, size, count)
            return None
        raw_rel = self.archive_page(run, body, resp)
        return [parsers.datafield_row(f, combo.columns(), f"{raw_rel}#{i}")
                for i, f in enumerate(results) if isinstance(f, dict) and f.get("id")]

    def _mark_market(self, combo: Combo, rows: list[dict[str, Any]], now: str) -> int:
        """Datasets whose fields all came are in sync; one whose number differs from the dataset list stays
        "to download" and is paged. Returns how many differ."""
        got = Counter(r["dataset_id"] for r in rows)
        listed = self.conn.execute("SELECT dataset_id, field_count FROM datasets WHERE instrument_type = ? AND region = ? "
                                   "AND delay = ? AND universe = ? AND field_count > 0", combo.key()).fetchall()
        same = [r["dataset_id"] for r in listed if got.get(r["dataset_id"]) == r["field_count"]]
        with Transaction(self.conn):
            for start in range(0, len(same), 400):
                part = same[start:start + 400]
                self.conn.execute(
                    "UPDATE datasets SET fields_synced_count = field_count, fields_synced_updated = date_updated, fields_synced_at = ? "
                    f"WHERE instrument_type = ? AND region = ? AND delay = ? AND universe = ? AND dataset_id IN ({', '.join('?' for _ in part)})",
                    (now, *combo.key(), *part))
        return len(listed) - len(same)

    @staticmethod
    def _resume(tasks: list[FieldTask], cursor: dict[str, Any] | None, full: bool, order: Any = None) -> tuple[int, int]:
        """Where to continue. A normal run lists only what is still missing, so it starts at the top;
        a full pass lists everything and skips to the saved place."""
        saved = (cursor or {}).get("task")
        if not isinstance(saved, list) or len(saved) != 6:
            return 0, 0
        keys = [t.key() for t in tasks]
        if saved not in keys:
            if not full:
                return 0, 0
            if order is None:
                return bisect_left(keys, saved), 0
            try:        # the saved dataset is gone: continue at the first task that comes after its place in line
                mark = order(FieldTask(*saved))
            except (TypeError, ValueError):
                return 0, 0
            return sum(1 for t in tasks if order(t) < mark), 0
        index = keys.index(saved)
        if full or all(k[:5] == saved[:5] for k in keys[:index]):
            return index, int(cursor.get("offset", 0))
        return 0, 0

    def _fill_from_siblings(self) -> int:
        """A universe whose dataset was never synced, next to a universe that is in sync with the same field
        count and update date (a universe new to my account): filled from the local rows, no request."""
        rows = self.conn.execute(
            f"""SELECT p.instrument_type, p.region, p.delay, p.universe, p.dataset_id, MIN(s.universe) AS source
                FROM datasets p JOIN datasets s ON s.dataset_id = p.dataset_id AND s.instrument_type = p.instrument_type
                     AND s.region = p.region AND s.delay = p.delay AND s.universe != p.universe
                     AND s.field_count = p.field_count AND s.date_updated IS p.date_updated AND NOT {needs_sync('s')}
                WHERE p.field_count > 0 AND {needs_sync('p')}
                GROUP BY 1, 2, 3, 4, 5""").fetchall()
        allowed = set(combos(self.conn, _regions(self), self.ctx.only))
        static, stats = ", ".join(STATIC_COLUMNS), ", ".join(STAT_COLUMNS)
        filled = 0
        for r in rows:
            if Combo(r["instrument_type"], r["region"], r["delay"], r["universe"]) not in allowed:
                continue
            now = now_iso()
            where = (r["dataset_id"], r["instrument_type"], r["region"], r["delay"])
            with Transaction(self.conn):
                filled += self.conn.execute(
                    f"""INSERT INTO datafields (field_id, instrument_type, region, delay, universe, {static}, {stats},
                                                raw_ref, stats_from, first_seen_at, last_synced_at)
                        SELECT field_id, instrument_type, region, delay, ?, {static}, {stats}, raw_ref,
                               COALESCE(stats_from, universe), ?, ?
                        FROM datafields WHERE dataset_id = ? AND instrument_type = ? AND region = ? AND delay = ? AND universe = ?
                        ON CONFLICT ({', '.join(FIELD_KEY)}) DO UPDATE SET
                            {', '.join(f'{c} = excluded.{c}' for c in STATIC_COLUMNS)}, last_synced_at = excluded.last_synced_at""",
                    (r["universe"], now, now, *where, r["source"])).rowcount
                self.conn.execute(
                    "UPDATE datasets SET fields_synced_count = field_count, fields_synced_updated = date_updated, "
                    "fields_synced_at = ? WHERE dataset_id = ? AND instrument_type = ? AND region = ? AND delay = ? AND universe = ?",
                    (now, *where, r["universe"]))
        return filled

    WHOLE_TRIES = 2      # datasets of one market that may fail to come whole before the market is only paged

    def _whole_dataset(self, run: Run, task: FieldTask) -> list[dict[str, Any]] | None:
        """A dataset of a market that did not come whole (region ALL answers a whole-market request with nothing),
        asked for in one request instead of 50 fields at a time: the server allows 30 requests a minute, so the
        number of requests is the time. None when the answer is not the whole dataset; after WHOLE_TRIES such
        answers in a market its other datasets are not asked this way."""
        misses = self.__dict__.setdefault("_whole_misses", Counter())
        market = tuple(task.combo.key())
        if not self._bulk_on() or task.field_type or task.field_count <= DATAFIELD_PAGE or misses[market] >= self.WHOLE_TRIES:
            return None
        try:
            resp = self.ctx.client.get("/data-fields", {**task.combo.params(), "dataset.id": task.dataset_id},
                                       headers=BULK_ACCEPT, timeout=BULK_TIMEOUT)
            body = resp.json()
        except RetryExhaustedError:
            raise
        except (ApiError, ValueError) as exc:
            misses[market] += 1
            logger.info("datafields %s %s in one request failed, paging it: %s", task.combo, task.dataset_id, exc)
            return None
        results = body if isinstance(body, list) else (body.get("results") if isinstance(body, dict) else None)
        count = body.get("count") if isinstance(body, dict) else None
        if (not isinstance(results, list) or len(results) <= DATAFIELD_PAGE
                or len(results) != (count if isinstance(count, int) else task.field_count)):
            misses[market] += 1
            logger.info("datafields %s %s in one request gave %s rows (count %s), paging it", task.combo, task.dataset_id,
                        len(results) if isinstance(results, list) else "no", count)
            return None
        raw_rel = self.archive_page(run, body, resp)
        return [parsers.datafield_row(f, task.combo.columns(), f"{raw_rel}#{i}")
                for i, f in enumerate(results) if isinstance(f, dict) and f.get("id")]

    def _page(self, run: Run, task: FieldTask, offset: int) -> tuple[list[dict[str, Any]] | None, int]:
        if offset == 0:
            whole = self._whole_dataset(run, task)
            if whole is not None:
                return whole, len(whole)
        try:
            resp = self.ctx.client.get("/data-fields", task.params(offset))
        except RetryExhaustedError:
            raise
        except ApiError as exc:
            run.notes.append(f"{task.combo} {task.dataset_id} offset {offset}: {exc}")
            logger.warning("datafields %s %s offset %d skipped: %s", task.combo, task.dataset_id, offset, exc)
            return None, 0
        body = resp.json()
        raw_rel = self.archive_page(run, body, resp)
        results = list(body.get("results") or [])
        rows = [parsers.datafield_row(f, task.combo.columns(), f"{raw_rel}#{i}")
                for i, f in enumerate(results) if isinstance(f, dict) and f.get("id")]
        return rows, int(body.get("count") or 0)


def _upsert_copy(conn: sqlite3.Connection, row: dict[str, Any], universe: str, source: str, now: str) -> None:
    """The same field in another universe. A new row takes the downloaded values and says whose statistics
    they are; an existing row only gets the columns that never differ and keeps its own statistics."""
    copy = {**row, "universe": universe, "stats_from": source, "first_seen_at": now, "last_synced_at": now}
    cols = list(copy)
    conn.execute(
        f"INSERT INTO datafields ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)}) "
        f"ON CONFLICT ({', '.join(FIELD_KEY)}) DO UPDATE SET "
        + ", ".join(f"{c} = excluded.{c}" for c in STATIC_COLUMNS) + ", last_synced_at = excluded.last_synced_at",
        [copy[c] for c in cols])


def _mark_synced(conn: sqlite3.Connection, task: FieldTask, now: str) -> None:
    universes = (task.universe, *task.copies)
    conn.execute(
        "UPDATE datasets SET fields_synced_count = field_count, fields_synced_updated = date_updated, fields_synced_at = ? "
        f"WHERE dataset_id = ? AND instrument_type = ? AND region = ? AND delay = ? AND universe IN ({', '.join('?' for _ in universes)})",
        (now, task.dataset_id, task.instrument_type, task.region, task.delay, *universes))
