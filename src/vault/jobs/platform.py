"""Platform knowledge, read-only: Learn pages, notifications, pyramids, consultant stats.

Endpoints verified on 2026-11-18 with the live session (GET only):
- GET /tutorials?limit=&offset=          -> {count, next, results: [{id, title, category, pages: [{id, title, lastModified}]}]}
- GET /tutorial-pages/<page id>          -> {id, title, category, lastModified, content: [{type, value}]}  (value = HTML)
- GET /users/self/messages?limit=&offset= -> {count, next, results: [{id, type, title, description, dateCreated, read}]}
- GET /users/<id>/activities/pyramid-multipliers -> {pyramids: [{category: {id, name}, region, delay, multiplier}]}
- GET /users/<id>/activities/pyramid-alphas      -> {pyramids: [{category, region, delay, alphaCount}]}
- GET /users/<id>/consultant, /users/<id>/competitions, /users/<id>/activities/simulations|submissions
"""

from __future__ import annotations

import json
import logging
import re
from html import unescape
from html.parser import HTMLParser
from typing import Any, Iterator

from vault.client.brain import ApiError, RetryExhaustedError
from vault.jobs.base import Job, Run, now_iso
from vault.storage.db import Transaction, upsert
from vault.storage.raw import utc_now

logger = logging.getLogger(__name__)

PAGE = 50
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol", "pre", "blockquote"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("style", "script"):
            self._skip += 1
        elif tag in _BLOCK:
            self.parts.append("\n")
        if tag == "li":
            self.parts.append("- ")
        if tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("style", "script"):
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_text(value: Any) -> str:
    """HTML (or plain text) to readable plain text: no tags, styles or scripts, tidy whitespace."""
    if value is None:
        return ""
    raw = str(value)
    if "<" not in raw:
        return unescape(raw).strip()
    parser = _Text()
    try:
        parser.feed(raw)
        parser.close()
    except Exception:  # malformed HTML: fall back to a crude strip
        return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", raw))).strip()
    text = "".join(parser.parts).replace("\r", "")
    lines = [re.sub(r"[ \t ]+", " ", line).strip() for line in text.split("\n")]
    out: list[str] = []
    blank = False
    for line in lines:
        if not line:
            if not blank and out:
                out.append("")
            blank = True
            continue
        out.append(line)
        blank = False
    return "\n".join(out).strip()


def page_text(body: dict[str, Any]) -> str:
    parts = []
    for block in body.get("content") or []:
        if isinstance(block, dict):
            value = block.get("value")
            if isinstance(value, (str, int, float)):
                parts.append(html_text(value))
            elif isinstance(value, dict) and block.get("type") == "HEADING" and value.get("content"):
                parts.append(html_text(str(value["content"])))
            elif isinstance(value, dict) and isinstance(value.get("data"), list):     # TABLE: one line per row
                rows = [" | ".join(html_text(str(c)) for c in row if c not in (None, ""))
                        for row in value["data"] if isinstance(row, list)]
                parts.append("\n".join(r for r in rows if r))
        elif isinstance(block, str):
            parts.append(html_text(block))
    return "\n\n".join(p for p in parts if p)


def _stamp(row: dict[str, Any], now: str) -> dict[str, Any]:
    return {**row, "first_seen_at": now, "last_synced_at": now}


def _paged(job: Job, run: Run, path: str, stop=None) -> Iterator[dict[str, Any]]:
    offset = 0
    while True:
        resp = job.ctx.client.get(path, {"limit": PAGE, "offset": offset})
        body = resp.json()
        job.archive_page(run, body, resp)
        items = list(body.get("results") or [])
        job.fetched(run, len(items))
        for item in items:
            yield item
        offset += len(items)
        if not items or offset >= int(body.get("count") or 0) or not body.get("next"):
            return
        if stop and stop(items):
            return


def reparse_docs(conn) -> int:
    """Recompute platform_docs.text from the stored raw page JSON where the parser now gives other text."""
    changed = []
    for page_id, raw, text in conn.execute("SELECT page_id, raw_json, text FROM platform_docs WHERE raw_json IS NOT NULL"):
        try:
            new = page_text(json.loads(raw))
        except ValueError:
            continue
        if new and new != text:
            changed.append((new, page_id))
    if changed:
        with Transaction(conn):
            conn.executemany("UPDATE platform_docs SET text = ? WHERE page_id = ?", changed)
    return len(changed)


class DocsJob(Job):
    """Learn section pages. Only pages whose lastModified changed are fetched again."""
    name = "docs"

    def plan(self) -> str:
        return "1-2 requests for the page list, then 1 request per new or changed Learn page (~81 on the first run)"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        reparsed = reparse_docs(self.conn)      # the text parser changed: rebuild text from stored pages, no request
        if reparsed:
            self.ctx.echo(f"docs: re-parsed {reparsed} stored pages")
        known = {r[0]: r[1] for r in self.conn.execute("SELECT page_id, last_modified FROM platform_docs")}
        pages = []
        for tutorial in _paged(self, run, "/tutorials"):
            for page in tutorial.get("pages") or []:
                if page.get("id"):
                    pages.append((tutorial, page))
        todo = [(t, p) for t, p in pages if known.get(p["id"]) != p.get("lastModified")]
        self.ctx.echo(f"docs: {len(pages)} Learn pages, {len(todo)} new or changed")
        for i, (tutorial, page) in enumerate(todo, 1):
            try:
                resp = self.ctx.client.get(f"/tutorial-pages/{page['id']}")
            except RetryExhaustedError:
                raise
            except ApiError as exc:
                run.notes.append(f"{page['id']}: {exc}")
                logger.warning("docs page %s skipped: %s", page["id"], exc)
                continue
            body = resp.json()
            self.archive_page(run, body, resp)
            row = {"page_id": page["id"], "tutorial_id": tutorial.get("id"), "category": tutorial.get("category"),
                   "section": tutorial.get("title"), "title": body.get("title") or page.get("title"),
                   "last_modified": page.get("lastModified"), "text": page_text(body),
                   "raw_json": json.dumps(body, ensure_ascii=False)}
            with Transaction(self.conn):
                upsert(self.conn, "platform_docs", _stamp(row, now_iso()), ("page_id",))
            run.rows_upserted += 1
            self.fetched(run, 1)
            if i % 20 == 0:
                self.ctx.echo(f"  docs {i}/{len(todo)}")


IMAGE_PAGES = ("SuperAlpha",)     # Learn categories whose images are downloaded (`docimages`)


def doc_images(conn, categories: tuple[str, ...] = IMAGE_PAGES) -> list[tuple[str, str, str]]:
    """(page_id, image title, api path) for every image block on Learn pages of these categories."""
    out = []
    marks = ", ".join("?" for _ in categories)
    rows = conn.execute(f"SELECT page_id, raw_json FROM platform_docs WHERE category IN ({marks}) "
                        "OR page_id LIKE '%superalpha%'", categories).fetchall()
    for page_id, raw in rows:
        for block in (json.loads(raw or "{}").get("content") or []):
            value = block.get("value") if isinstance(block, dict) else None
            if block.get("type") == "IMAGE" and isinstance(value, dict) and value.get("url"):
                path = re.sub(r"^https?://[^/]+", "", str(value["url"]))
                out.append((page_id, str(value.get("title") or ""), path))
    return out


class DocImagesJob(Job):
    """Images of the SuperAlpha Learn pages (diagrams, settings screenshots) saved under data/docs_images/."""
    name = "docimages"

    def plan(self) -> str:
        return "1 request per image not downloaded yet (~22 for the SuperAlpha pages)"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        out_dir = self.ctx.settings.data_dir / "docs_images"
        out_dir.mkdir(parents=True, exist_ok=True)
        for page_id, title, path in doc_images(self.conn):
            target = out_dir / f"{page_id}__{re.sub(r'[^A-Za-z0-9_.-]+', '_', path.rsplit('/', 1)[-1])}"
            if target.exists():
                continue
            try:
                resp = self.ctx.client.get(path)
            except ApiError as exc:
                run.notes.append(f"{path}: {exc}")
                continue
            target.write_bytes(resp.content)
            run.rows_upserted += 1
            self.fetched(run, 1)
        self.ctx.echo(f"docimages: images in {out_dir}")


class MessagesJob(Job):
    """Notifications and announcements, newest first; stops at the first page already stored."""
    name = "messages"

    def plan(self) -> str:
        return "1 request per 50 messages; later runs stop at the first page already stored"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        known = {r[0] for r in self.conn.execute("SELECT message_id FROM platform_messages")}
        stop = (lambda items: all(m.get("id") in known for m in items)) if known else None
        now = now_iso()
        for m in _paged(self, run, f"/users/{self._user()}/messages", stop):
            if not m.get("id"):
                continue
            row = {"message_id": m["id"], "type": m.get("type"), "title": html_text(m.get("title")),
                   "text": html_text(m.get("description")), "date_created": m.get("dateCreated"),
                   "is_read": int(bool(m.get("read"))), "raw_json": json.dumps(m, ensure_ascii=False)}
            with Transaction(self.conn):
                upsert(self.conn, "platform_messages", _stamp(row, now), ("message_id",))
            run.rows_upserted += 1

    def _user(self) -> str:
        self.ctx.client.auth.ensure()
        return self.ctx.client.auth.state.user_id or "self"


class PlatformJob(MessagesJob):
    """Pyramids (multiplier + your alpha count), consultant leaderboard, daily counts, competitions."""
    name = "platform"

    def plan(self) -> str:
        return "6 requests: pyramid multipliers and alpha counts, consultant, simulations, submissions, competitions"

    def execute(self, run: Run, cursor: dict[str, Any] | None) -> None:
        user = self._user()
        day, now = utc_now().date().isoformat(), now_iso()
        bodies: dict[str, Any] = {}
        for kind, path in (("multipliers", f"/users/{user}/activities/pyramid-multipliers"),
                           ("pyramid_alphas", f"/users/{user}/activities/pyramid-alphas"),
                           ("consultant", f"/users/{user}/consultant"),
                           ("simulations", f"/users/{user}/activities/simulations"),
                           ("submissions", f"/users/{user}/activities/submissions"),
                           ("competitions", f"/users/{user}/competitions")):
            try:
                resp = self.ctx.client.get(path)
            except RetryExhaustedError:
                raise
            except ApiError as exc:
                run.notes.append(f"{kind}: {exc}")
                logger.warning("platform %s skipped: %s", kind, exc)
                continue
            bodies[kind] = resp.json()
            self.archive_page(run, bodies[kind], resp)
            self.fetched(run, 1)
        rows = pyramid_rows(bodies.get("multipliers") or {}, bodies.get("pyramid_alphas") or {}, day)
        with Transaction(self.conn):
            for row in rows:
                upsert(self.conn, "pyramids", _stamp(row, now), ("snapshot_date", "region", "delay", "category_id"))
            for kind in ("consultant", "simulations", "submissions", "competitions"):
                if kind in bodies:
                    upsert(self.conn, "platform_snapshots",
                           _stamp({"kind": kind, "snapshot_date": day,
                                   "raw_json": json.dumps(bodies[kind], ensure_ascii=False)}, now),
                           ("kind", "snapshot_date"))
        run.rows_upserted += len(rows)


def pyramid_rows(multipliers: dict[str, Any], counts: dict[str, Any], day: str) -> list[dict[str, Any]]:
    def key(p: dict[str, Any]) -> tuple:
        cat = p.get("category") or {}
        return (p.get("region"), int(p.get("delay") or 0), cat.get("id"))

    merged: dict[tuple, dict[str, Any]] = {}
    for p in multipliers.get("pyramids") or []:
        k = key(p)
        if None in k:
            continue
        merged[k] = {"snapshot_date": day, "region": k[0], "delay": k[1], "category_id": k[2],
                     "category_name": (p.get("category") or {}).get("name"), "multiplier": p.get("multiplier"),
                     "alpha_count": None}
    for p in counts.get("pyramids") or []:
        k = key(p)
        if None in k:
            continue
        row = merged.setdefault(k, {"snapshot_date": day, "region": k[0], "delay": k[1], "category_id": k[2],
                                    "category_name": (p.get("category") or {}).get("name"), "multiplier": None})
        row["alpha_count"] = p.get("alphaCount")
    return list(merged.values())
