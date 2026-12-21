"""My research directions: a line I type on the Research tab ("low turnover alphas on fundamentals, held for
weeks"). While a direction is active it is part of every research plan, every review and every code-mode
session. With several active directions the sessions take turns, so each result belongs to one direction."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

MAX_CHARS = 1200
STATUSES = ("active", "paused", "done")
# Words that mean one region. Only unmistakable ones: "global" and "us" are ordinary words too.
REGION_WORDS = {"europe": "EUR", "european": "EUR", "china": "CHN", "chinese": "CHN", "asia": "ASI", "asian": "ASI",
                "japan": "JPN", "japanese": "JPN", "korea": "KOR", "korean": "KOR", "taiwan": "TWN", "india": "IND",
                "indian": "IND", "hong kong": "HKG", "america": "USA", "american": "USA"}


def market_in(conn: sqlite3.Connection, text: str) -> dict[str, Any] | None:
    """The market a direction names ("in the EUR region in top 800 universe, delay 1"): its region, and the universe
    and delay when they are named too. Only values this account has (OPTIONS /simulations); None when no region
    is named, so a direction without one stays the agent's choice."""
    text = " ".join(str(text or "").split())
    try:
        rows = conn.execute("SELECT option, region, value FROM settings_options WHERE option IN ('region', 'universe', 'delay') "
                            "AND instrument_type = 'EQUITY'").fetchall()
    except sqlite3.OperationalError:
        return None
    regions = {r[2] for r in rows if r[0] == "region"} - {"ALL"}
    found: list[tuple[int, str]] = []
    for code in regions:
        m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])", text, re.IGNORECASE if len(code) > 2 else 0)
        if m and (m.group(0).isupper() or re.search(rf"{re.escape(m.group(0))}\s+region|region\s+{re.escape(m.group(0))}",
                                                    text, re.IGNORECASE)):
            found.append((m.start(), code))          # "EUR", or "eur region": never the word inside a sentence
    for word, code in REGION_WORDS.items():
        m = re.search(rf"\b{word}\b", text, re.IGNORECASE)
        if m and code in regions:
            found.append((m.start(), code))
    if re.search(r"(?<![A-Za-z0-9_.])(US|U\.S\.)(?![A-Za-z0-9_])", text) and "USA" in regions:
        found.append((re.search(r"(?<![A-Za-z0-9_.])(US|U\.S\.)(?![A-Za-z0-9_])", text).start(), "USA"))
    if not found:
        return None
    region = min(found)[1]
    universe = None
    for name in sorted({r[2] for r in rows if r[0] == "universe" and r[1] == region}, key=len, reverse=True):
        loose = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", r"[\\s_-]*", re.escape(name))
        if re.search(rf"(?<![A-Za-z0-9]){loose}(?![A-Za-z0-9])", text, re.IGNORECASE):
            universe = name
            break
    delays = {int(r[2]) for r in rows if r[0] == "delay" and r[1] == region and str(r[2]).lstrip("-").isdigit()}
    m = re.search(r"\bdelay[\s-]*([01])\b|\bd([01])\b", text, re.IGNORECASE)
    delay = int(m.group(1) or m.group(2)) if m else None
    if delay not in delays:
        delay = None
    return {"region": region, "delay": delay, "universe": universe}


def add(conn: sqlite3.Connection, text: str, now: str) -> int | None:
    text = " ".join(str(text or "").split())[:MAX_CHARS]
    if len(text) < 8:
        return None
    return conn.execute("INSERT INTO research_directions(text, status, created_at, updated_at) VALUES (?, 'active', ?, ?)",
                        (text, now, now)).lastrowid


def set_status(conn: sqlite3.Connection, direction_id: int, status: str, now: str) -> bool:
    if status == "delete":
        return conn.execute("DELETE FROM research_directions WHERE direction_id = ?", (direction_id,)).rowcount > 0
    if status not in STATUSES:
        return False
    return conn.execute("UPDATE research_directions SET status = ?, updated_at = ? WHERE direction_id = ?",
                        (status, now, direction_id)).rowcount > 0


def pick(conn: sqlite3.Connection) -> sqlite3.Row | None:
    """The active direction whose turn it is: the one with the fewest sessions so far."""
    try:
        return conn.execute(
            """SELECT d.direction_id, d.text,
                      (SELECT COUNT(*) FROM research_sessions s WHERE s.direction_id = d.direction_id)
                      + (SELECT COUNT(*) FROM code_sessions c WHERE c.direction_id = d.direction_id) AS sessions
               FROM research_directions d WHERE d.status = 'active' ORDER BY sessions, d.direction_id LIMIT 1""").fetchone()
    except sqlite3.OperationalError:          # a database from before these tables
        return None


def text_of(conn: sqlite3.Connection, direction_id: int | None) -> str | None:
    if direction_id is None:
        return None
    row = conn.execute("SELECT text FROM research_directions WHERE direction_id = ?", (direction_id,)).fetchone()
    return row[0] if row else None


def plan_lines(text: str | None) -> list[str]:
    if not text:
        return []
    return ["", "THE USER'S RESEARCH DIRECTION (typed by the user for this work; it comes before your own preferences and "
                "before the research angles below. Every hypothesis and every expression must serve it: choose the "
                "fields, the horizon, the operators, the decay and the neutralization for it, and say in each hypothesis "
                "how it serves the direction. Where this dataset fits the direction poorly, write the closest "
                "hypotheses that still serve it)",
            f"  {text}"]


def review_lines(text: str | None) -> list[str]:
    if not text:
        return []
    return ["", "THE USER'S RESEARCH DIRECTION for this session (follow-up expressions must serve it; say in each note "
                f"whether the result does): {text}"]


def view(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Every direction with what was done under it."""
    out = []
    for d in conn.execute("SELECT * FROM research_directions ORDER BY status != 'active', direction_id DESC LIMIT 30").fetchall():
        row = conn.execute(
            """SELECT COUNT(*) AS simulated, COALESCE(SUM(c.verdict IN ('passing', 'checking', 'ready', 'unverified', 'robust_test')), 0)
                      AS finalists, ROUND(MAX(c.sharpe), 2) AS best_sharpe, ROUND(AVG(c.turnover), 3) AS avg_turnover
               FROM agent_candidates c WHERE c.status = 'done' AND (
                    c.hyp_id IN (SELECT h.hyp_id FROM hypotheses h JOIN research_sessions s USING (session_id) WHERE s.direction_id = ?)
                    OR c.code_session IN (SELECT session_id FROM code_sessions WHERE direction_id = ?))""",
            (d["direction_id"], d["direction_id"])).fetchone()
        sessions = conn.execute("SELECT (SELECT COUNT(*) FROM research_sessions WHERE direction_id = ?) + "
                                "(SELECT COUNT(*) FROM code_sessions WHERE direction_id = ?)",
                                (d["direction_id"], d["direction_id"])).fetchone()[0]
        out.append({**dict(d), "sessions": sessions, **dict(row)})
    return out
