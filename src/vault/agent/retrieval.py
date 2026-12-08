"""Retrieval for the research prompt ("RAG" without a vector store).

Your data is mostly tables, so most context is looked up exactly: past alphas on the same dataset,
field records, patterns by kind of data. Free text (lessons, your own notes in `notes/`) is ranked
with BM25 keyword scoring. No embedding model and no extra dependency.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Iterable

from vault.config import PROJECT_ROOT

_WORD = re.compile(r"[a-z][a-z0-9]+")
STOP = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have", "its", "into", "than",
        "per", "not", "but", "can", "all", "any", "each", "use", "used", "using", "data", "field", "fields", "value",
        "values", "dataset", "stock", "stocks", "company", "companies"}


def words(text: str) -> list[str]:
    return [w for w in _WORD.findall((text or "").lower().replace("_", " ")) if w not in STOP and len(w) > 2]


class BM25:
    def __init__(self, docs: Iterable[str], k1: float = 1.4, b: float = 0.75):
        self.docs = list(docs)
        self.tokens = [words(d) for d in self.docs]
        self.k1, self.b = k1, b
        self.avg = sum(len(t) for t in self.tokens) / max(len(self.tokens), 1)
        df = Counter(w for t in self.tokens for w in set(t))
        n = len(self.tokens)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.tokens]

    def search(self, query: str, top: int = 5, min_score: float = 0.5) -> list[tuple[float, int]]:
        q = set(words(query))
        scored = []
        for i, tf in enumerate(self.tf):
            length = len(self.tokens[i]) or 1
            s = sum(self.idf.get(w, 0.0) * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * length / self.avg))
                    for w in q if w in tf)
            if s >= min_score:
                scored.append((s, i))
        return sorted(scored, reverse=True)[:top]


def doc_chunks(text: str, size: int = 700) -> list[str]:
    """Paragraph-sized passages of a Learn page: blank-line blocks merged up to ~size characters."""
    out, buf = [], ""
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        if not block or block in ("✨", "Summary"):
            continue
        if buf and len(buf) + len(block) > size:
            out.append(buf)
            buf = ""
        buf = f"{buf} {block}".strip()
        while len(buf) > size * 1.6:
            out.append(buf[:size])
            buf = buf[size:]
    if buf:
        out.append(buf)
    return out


def note_passages(root: Path = PROJECT_ROOT) -> list[tuple[str, str]]:
    """(file, paragraph) from your own notes folder (markdown or text)."""
    folder = root / "notes"
    out = []
    if not folder.is_dir():
        return out
    for path in sorted(list(folder.rglob("*.md")) + list(folder.rglob("*.txt"))):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for para in re.split(r"\n\s*\n", text):
            para = " ".join(para.split())
            if len(para) >= 40:
                out.append((path.name, para[:700]))
    return out


class Retriever:
    def __init__(self, conn: sqlite3.Connection, root: Path = PROJECT_ROOT):
        self.conn = conn
        self.root = root
        self._notes: tuple[float, list[tuple[str, str]], BM25] | None = None
        self._docs: tuple[tuple, list[tuple[str, str]], BM25] | None = None

    def notes(self, query: str, top: int = 3) -> list[str]:
        folder = self.root / "notes"
        stamp = max((p.stat().st_mtime for p in folder.rglob("*") if p.is_file()), default=0.0) if folder.is_dir() else 0.0
        if self._notes is None or self._notes[0] != stamp:
            passages = note_passages(self.root)
            self._notes = (stamp, passages, BM25(p for _, p in passages))
        _, passages, index = self._notes
        return [f"- ({passages[i][0]}) {passages[i][1]}" for _, i in index.search(query, top)]

    def docs(self, query: str, top: int = 3) -> list[str]:
        """Most relevant passages of the BRAIN Learn pages (`vault sync docs`)."""
        if top <= 0:
            return []
        try:
            stamp = self.conn.execute("SELECT COUNT(*), MAX(last_synced_at) FROM platform_docs").fetchone()
        except Exception:
            return []
        if not stamp or not stamp[0]:
            return []
        if self._docs is None or self._docs[0] != tuple(stamp):
            passages = []
            for page_id, title, text in self.conn.execute("SELECT page_id, title, text FROM platform_docs"):
                for chunk in doc_chunks(text or ""):
                    passages.append((title or page_id, chunk))
            self._docs = (tuple(stamp), passages, BM25(p for _, p in passages))
        _, passages, index = self._docs
        return [f"- ({passages[i][0]}) {passages[i][1]}" for _, i in index.search(query, top)]

    def lessons(self, query: str, exclude_ids: set[int], top: int = 4) -> list[str]:
        rows = self.conn.execute("SELECT lesson_id, text, confidence, category, support, contra FROM lessons WHERE retired = 0").fetchall()
        rows = [r for r in rows if r[0] not in exclude_ids]
        if not rows:
            return []
        index = BM25(r[1] for r in rows)
        return [f"- (related, from {rows[i][3] or 'another category'}, confidence {rows[i][2] or 0:.1f}, supported "
                f"{rows[i][4]}x, contradicted {rows[i][5]}x) {rows[i][1]}" for _, i in index.search(query, top, 1.0)]

    def closest_alphas(self, dataset_id: str, region: str, best: int = 5, worst: int = 3) -> list[str]:
        """Your own alphas on this dataset in this region: the best and the clearest failures."""
        base = ("SELECT a.regular_code, a.is_sharpe, a.is_fitness, a.is_turnover, a.date_submitted IS NOT NULL FROM alphas a "
                "WHERE a.type = 'REGULAR' AND a.region = ? AND LENGTH(a.regular_code) < 260 AND a.regular_code NOT LIKE '%;%' "
                "AND a.alpha_id IN (SELECT alpha_id FROM alpha_datafields WHERE dataset_id = ? AND part = 'regular') ")
        out = []
        for label, order, n in (("best", "a.is_sharpe DESC", best), ("weakest", "ABS(a.is_sharpe) ASC", worst)):
            for code, sharpe, fitness, turnover, submitted in self.conn.execute(base + f"ORDER BY {order} LIMIT ?",
                                                                                (region, dataset_id, n)):
                out.append(f"  {label}{' (submitted)' if submitted else ''}: sharpe {sharpe}, fitness {fitness}, "
                           f"turnover {turnover}: {' '.join(code.split())}")
        return out
