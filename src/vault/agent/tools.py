"""Free research tools the AI team may read (plain `requests`; this is not the BRAIN client).

Only literature metadata is fetched, with a generic search phrase (for example "earnings surprise drift").
Nothing about my account, my alphas or my data fields is ever part of a request. What comes back is text
written by strangers: it is stored as reference material and shown to an LLM as such, never followed.

- arXiv API: no key. Their terms ask for at most one request every 3 seconds.
- OpenAlex: no key needed for a first page of results.
(Both checked on 4 Dec 2026.)
"""

from __future__ import annotations

import json
import re
import time
from typing import Any
from xml.etree import ElementTree

import requests

AGENT = "alpha-vault-reader/1.0"
ATOM = "{http://www.w3.org/2005/Atom}"
_SPACE = re.compile(r"\s+")
_last_arxiv = 0.0


class ToolError(RuntimeError):
    pass


def _clean(text: Any) -> str:
    return _SPACE.sub(" ", str(text or "")).strip()


MAX_BYTES = 3_000_000


def _get(url: str, params: dict[str, Any], session: Any, timeout: float) -> bytes:
    """The body of a GET, read in pieces: at most MAX_BYTES and at most three times `timeout` in all (the
    `timeout` of `requests` only limits one wait for the next piece, not the whole answer)."""
    host, started, body = url.split("/")[2], time.monotonic(), b""
    try:
        resp = (session or requests).get(url, params=params, headers={"User-Agent": AGENT}, timeout=timeout, stream=True)
        try:
            if resp.status_code != 200:
                raise ToolError(f"{host}: HTTP {resp.status_code}")
            for piece in resp.iter_content(65536):
                body += piece
                if len(body) > MAX_BYTES:
                    raise ToolError(f"{host}: answer too large")
                if time.monotonic() - started > timeout * 3:
                    raise ToolError(f"{host}: answer too slow")
        finally:
            resp.close()
    except requests.RequestException as exc:
        raise ToolError(f"{host}: not reachable ({type(exc).__name__})") from None
    return body


def arxiv(query: str, limit: int = 8, session: Any = None, timeout: float = 30, wait: Any = time.sleep) -> list[dict[str, str]]:
    """Newest arXiv abstracts for a phrase, quantitative-finance categories only."""
    global _last_arxiv
    pause = 3.2 - (time.monotonic() - _last_arxiv)
    if pause > 0:
        wait(pause)
    _last_arxiv = time.monotonic()
    words = " AND ".join(f"all:{w}" for w in re.findall(r"[A-Za-z]{3,}", query)[:6])
    resp = _get("https://export.arxiv.org/api/query",
                {"search_query": f"cat:q-fin.* AND {words}" if words else "cat:q-fin.*", "sortBy": "submittedDate",
                 "sortOrder": "descending", "max_results": max(1, min(limit, 25))}, session, timeout)
    text = resp.decode("utf-8", "replace")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:          # a feed has neither: refuse rather than expand entities
        raise ToolError("export.arxiv.org: unexpected document")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        raise ToolError("export.arxiv.org: not a feed") from None
    out = []
    for entry in root.iter(f"{ATOM}entry"):
        key = _clean(entry.findtext(f"{ATOM}id"))
        summary = _clean(entry.findtext(f"{ATOM}summary"))
        if key and summary:
            out.append({"key": key, "source": "arxiv", "published": _clean(entry.findtext(f"{ATOM}published"))[:10],
                        "title": _clean(entry.findtext(f"{ATOM}title")), "summary": summary})
    return out


def openalex(query: str, limit: int = 8, session: Any = None, timeout: float = 30) -> list[dict[str, str]]:
    """Works matching a phrase from OpenAlex (abstracts come as a word -> positions index)."""
    resp = _get("https://api.openalex.org/works",
                {"search": query, "per-page": max(1, min(limit, 25)), "select": "id,title,publication_date,abstract_inverted_index"},
                session, timeout)
    try:
        data = json.loads(resp.decode("utf-8", "replace"))
    except ValueError:
        raise ToolError("api.openalex.org: not JSON") from None
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        raise ToolError("api.openalex.org: unexpected answer")
    out = []
    for item in results:
        index = item.get("abstract_inverted_index") if isinstance(item, dict) else None
        if not isinstance(index, dict) or not item.get("id"):
            continue
        words: list[tuple[int, str]] = [(pos, word) for word, places in index.items() if isinstance(places, list)
                                        for pos in places if isinstance(pos, int)]
        summary = _clean(" ".join(word for _, word in sorted(words)[:400]))
        if summary:
            out.append({"key": str(item["id"]), "source": "openalex", "published": str(item.get("publication_date") or "")[:10],
                        "title": _clean(item.get("title")), "summary": summary})
    return out


SOURCES = {"arxiv": arxiv, "openalex": openalex}


def read(topic: str, sources: list[str], limit: int = 8, session: Any = None) -> tuple[list[dict[str, str]], list[str]]:
    """(abstracts, problems) for a topic from every source that answers."""
    found: list[dict[str, str]] = []
    problems: list[str] = []
    for name in sources:
        fetch = SOURCES.get(str(name))
        if fetch is None:
            continue
        try:
            found += fetch(topic, limit, session)
        except ToolError as exc:
            problems.append(str(exc))
        except Exception as exc:               # an answer in a shape nobody expected: the other sources still count
            problems.append(f"{name}: {type(exc).__name__}")
    return found, problems
