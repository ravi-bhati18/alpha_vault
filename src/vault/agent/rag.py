"""Retrieval for the AI team: which data fields are like this one, what was read in papers.

No extra dependency: SQLite's own full-text index (FTS5, BM25 ranking). The index lives in its own file
(`data/rag.db`) next to the vault's database. It is derived data: delete the file and it is built again
from the vault. It is built in a background thread, so the agent never waits for it; until it is ready
every question simply has no answer.

Two uses:
- `recommend`: for a data field nobody has simulated, the first-look forms that found the most on the
  fields whose descriptions read most like it. The result comes from the agent's own simulations.
- `papers`: abstracts fetched from free literature APIs (vault.agent.tools), shown to the template smith.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]{2,}")
STOP = {"the", "and", "for", "of", "with", "from", "that", "this", "are", "was", "its", "per", "data", "value", "values",
        "field", "total", "number", "based", "which", "have", "has", "not", "all", "any", "over", "into", "than", "last",
        "company", "companies", "stock", "stocks", "daily", "period", "current", "using", "used", "each", "their"}
SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS fields USING fts5(field_id UNINDEXED, dataset_id UNINDEXED, category UNINDEXED, text);
CREATE VIRTUAL TABLE IF NOT EXISTS fields_vocab USING fts5vocab(fields, row);
CREATE VIRTUAL TABLE IF NOT EXISTS papers USING fts5(key UNINDEXED, source UNINDEXED, published UNINDEXED, title, summary);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


def words(text: str, limit: int = 12) -> list[str]:
    """The informative words of a text, in order, each once."""
    seen: list[str] = []
    for token in _TOKEN.findall(text.replace("_", " ")):
        word = token.lower()
        if word not in STOP and word not in seen:
            seen.append(word)
    return seen[:limit]


def match_query(text: str, limit: int = 12) -> str:
    """An FTS5 query: the informative words of a text, any of them."""
    return " OR ".join(f'"{w}"' for w in words(text, limit))


def database_file(conn: sqlite3.Connection) -> Path | None:
    for _, name, path in conn.execute("PRAGMA database_list"):
        if name == "main" and path:
            return Path(path)
    return None


class Rag:
    def __init__(self, conn: sqlite3.Connection, path: Path | None = None):
        self.conn = conn
        self.source = database_file(conn)
        self.path = path or (self.source.parent / "rag.db" if self.source else None)
        self._db: sqlite3.Connection | None = None
        self._ready = False
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        self.fields = 0
        self._cache: dict[tuple[str, int, str], list[tuple[str, float, int]]] = {}
        self._df: dict[str, int] = {}                                      # word -> fields that contain it
        self._found: dict[str, list[tuple[str, str, str]]] = {}            # query -> its answer
        self._looks: dict[tuple[str, int], tuple[float, dict[str, list[tuple[str, float]]]]] = {}

    # -- building ------------------------------------------------------------------------------------

    def start(self) -> None:
        """Build (or refresh) the index in the background."""
        if self.path is None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._safe_build, name="rag-build", daemon=True)
        self._thread.start()

    def _safe_build(self) -> None:
        try:
            self.build()
        except Exception as exc:        # retrieval is an extra: the agent runs without it
            self.error = f"{type(exc).__name__}: {exc}"[:200]
            logger.exception("retrieval index could not be built")

    def build(self, force: bool = False) -> int:
        """Index every data field once (its id, its description). Returns the number of fields indexed."""
        if self.path is None or self.source is None:
            return 0
        src = sqlite3.connect(f"file:{self.source.as_posix()}?mode=ro", uri=True, timeout=60)
        out = sqlite3.connect(self.path, timeout=60)
        try:
            out.execute("PRAGMA journal_mode=WAL")
            out.executescript(SCHEMA)
            stamp = str(src.execute("SELECT COUNT(*) FROM datafields").fetchone()[0])
            have = out.execute("SELECT value FROM meta WHERE key = 'datafields'").fetchone()
            if force or have is None or have[0] != stamp:
                rows = src.execute("SELECT field_id, MAX(dataset_id), MAX(category_id), MAX(description) FROM datafields "
                                   "GROUP BY field_id").fetchall()
                with out:
                    out.execute("DELETE FROM fields")
                    out.executemany("INSERT INTO fields(field_id, dataset_id, category, text) VALUES (?, ?, ?, ?)",
                                    ((f, d, c, f"{f.replace('_', ' ')} {text or ''}") for f, d, c, text in rows))
                    out.execute("INSERT INTO meta(key, value) VALUES ('datafields', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                                (stamp,))
            self.fields = out.execute("SELECT COUNT(*) FROM fields").fetchone()[0]
        finally:
            src.close()
            out.close()
        self._ready = True
        return self.fields

    def ready(self) -> bool:
        return self._ready and self.path is not None

    def _open(self) -> sqlite3.Connection | None:
        if not self.ready():
            return None
        if self._db is None:
            self._db = sqlite3.connect(self.path, timeout=30)
        return self._db

    # -- questions -----------------------------------------------------------------------------------

    def telling(self, text: str, keep: int = 6) -> list[str]:
        """The few words of a text that say the most: the rarest among the indexed fields. A word nearly every
        field has ("price", "estimate") makes the search slow and says little; a word only one field has finds
        nothing but that field, so it comes last."""
        db = self._open()
        if db is None:
            return []
        cap = max(50, self.fields // 25)
        scored: list[tuple[bool, int, str]] = []
        for word in words(text, 16):
            if word not in self._df:
                try:
                    row = db.execute("SELECT doc FROM fields_vocab WHERE term = ?", (word,)).fetchone()
                except sqlite3.Error:
                    return words(text, keep)             # an index from before the vocabulary table: plain words
                if len(self._df) > 50000:
                    self._df.clear()
                self._df[word] = int(row[0]) if row else 0
            count = self._df[word]
            if 1 <= count <= cap:
                scored.append((count == 1, count, word))
        return [word for _, _, word in sorted(scored)[:keep]]

    def search(self, text: str, top: int = 20) -> list[tuple[str, str, str]]:
        """(field id, dataset id, category) of the fields whose id and description read most like the text."""
        db = self._open()
        query = " OR ".join(f'"{w}"' for w in self.telling(text))
        if db is None or not query:
            return []
        key = f"{top}|{query}"
        if key not in self._found:
            try:
                rows = db.execute("SELECT field_id, dataset_id, category FROM fields WHERE fields MATCH ? ORDER BY bm25(fields) LIMIT ?",
                                  (query, top)).fetchall()
            except sqlite3.Error:
                return []
            if len(self._found) > 4000:
                self._found.clear()
            self._found[key] = rows
        return self._found[key]

    def looks(self, region: str, delay: int) -> dict[str, list[tuple[str, float]]]:
        """field id -> (form, size of the result) of its finished first looks. Read again every five minutes."""
        key = (region, delay)
        hit = self._looks.get(key)
        if hit is None or time.monotonic() - hit[0] > 300:
            found: dict[str, list[tuple[str, float]]] = {}
            for field_id, pattern, size in self.conn.execute(
                    "SELECT field_id, pattern, ABS(score) FROM agent_candidates WHERE lane = 'explore' AND status = 'done' "
                    "AND pattern IS NOT NULL AND score IS NOT NULL AND field_id IS NOT NULL AND region = ? AND delay = ?", key):
                found.setdefault(field_id, []).append((pattern, float(size)))
            self._looks[key] = hit = (time.monotonic(), found)
            self._cache = {k: v for k, v in self._cache.items() if k[:2] != key}
        return hit[1]

    def recommend(self, field_id: str, description: str | None, region: str, delay: int, top: int = 3,
                  min_tries: int = 2) -> list[tuple[str, float, int]]:
        """First-look forms that found the most on similar fields: (form, mean size of the result, simulations)."""
        key = (region, delay, field_id)
        record = self.looks(region, delay)
        if key in self._cache:
            return self._cache[key]
        found: list[tuple[str, float, int]] = []
        if record:
            sizes: dict[str, list[float]] = {}
            for other, _, _ in self.search(f"{field_id} {description or ''}", 40):
                if other != field_id:
                    for pattern, size in record.get(other, ()):
                        sizes.setdefault(pattern, []).append(size)
            found = sorted(((p, sum(v) / len(v), len(v)) for p, v in sizes.items() if len(v) >= min_tries),
                           key=lambda r: (-r[1], r[0]))[:top]
        if len(self._cache) > 5000:
            self._cache.clear()
        self._cache[key] = found
        return found

    def add_papers(self, items: list[dict[str, Any]]) -> int:
        """Store abstracts (key, source, published, title, summary). Known keys are skipped."""
        db = self._open()
        if db is None:
            return 0
        added = 0
        with db:
            for item in items:
                key = str(item.get("key") or "")[:200]
                if not key or not item.get("summary") or db.execute("SELECT 1 FROM papers WHERE key = ?", (key,)).fetchone():
                    continue
                db.execute("INSERT INTO papers(key, source, published, title, summary) VALUES (?, ?, ?, ?, ?)",
                           (key, str(item.get("source") or ""), str(item.get("published") or "")[:10],
                            str(item.get("title") or "")[:300], str(item.get("summary") or "")[:2500]))
                added += 1
        return added

    def papers(self, text: str, top: int = 3) -> list[dict[str, str]]:
        db, query = self._open(), match_query(text, 16)
        if db is None or not query:
            return []
        try:
            rows = db.execute("SELECT title, summary, published, source FROM papers WHERE papers MATCH ? ORDER BY bm25(papers) LIMIT ?",
                              (query, top)).fetchall()
        except sqlite3.Error:
            return []
        return [{"title": r[0], "summary": r[1], "published": r[2], "source": r[3]} for r in rows]

    def summary(self) -> dict[str, Any]:
        papers = 0
        try:
            db = self._open()
            if db is not None:
                papers = db.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        except sqlite3.Error:
            papers = 0
        return {"ready": self.ready(), "fields": self.fields, "papers": papers, "error": self.error}


def run_soon(work: Callable[[], Any]) -> None:      # kept tiny so tests can replace it
    threading.Thread(target=work, daemon=True).start()
