"""SPC lab: prompts for BRAIN's Systematic Prediction Challenge, drafted and tested locally.

SPC is a monthly competition where a consultant submits PROMPTS. BRAIN runs each prompt on an LLM with web
search; the reply must be a JSON list of global stocks with long / short conviction, and the combined
portfolio of all active prompts earns the PnL that ranks the consultant. Everything known here comes from the
public SPC FAQ (support.worldquantbrain.com, read 2026-12-01); the numbers copied from it live in
`config/rules.yaml` under `spc:`.

What this module does, all of it offline or against an LLM service, never against BRAIN:
- builds prompt texts from the thesis library `knowledge/spc_prompts.yaml` in the structure the FAQ asks for;
- checks an output the way the FAQ describes validation: pure JSON, the seven keys, confidence in [-1, 1],
  positive return prediction, structurally correct ISIN (check digit) and MIC;
- compares two outputs of the same prompt, because BRAIN marks a prompt "Unstable Output" when a run differs
  much from the submitted sample;
- adds up coverage over all prompts for the eligibility rules (instruments, segments, prompts per instrument).

Submitting a prompt is a manual step on the platform. Nothing here calls the BRAIN API.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIBRARY = PROJECT_ROOT / "knowledge" / "spc_prompts.yaml"

KEYS = ("company_name", "ticker", "isin", "mic", "confidence_score", "investment_horizon", "return_prediction")
SECTORS = ("Information Technology", "Health Care", "Financials", "Consumer Discretionary", "Communication Services",
           "Industrials", "Consumer Staples", "Energy", "Materials", "Utilities", "Real Estate")
REGIONS = ("Americas", "EMEA", "APAC")
FREQUENCIES = ("Daily", "Weekly", "Monthly", "Quarterly")

# Copied from the SPC FAQ; `config/rules.yaml` (spc:) overrides them. Not my thresholds.
FAQ_RULES: dict[str, Any] = {"max_prompt_chars": 10000, "max_active_prompts": 50, "min_instruments": 500, "min_segments": 5,
                             "max_prompts_per_instrument": 20, "segment_share": 0.10, "recommended_positions": 50}
# Mine: two outputs of one prompt count as the same portfolio when they share this much. BRAIN does not
# publish how different a run must be for "Unstable Output".
STABLE_OVERLAP = 0.6

# ISO 3166 country (the first two ISIN letters) -> SPC region. Depositary receipts carry the listing's prefix.
_AMERICAS = "US CA MX BR CL CO PE AR UY PA BM KY VG BS PR"
_APAC = "JP CN HK TW KR IN AU NZ SG MY TH ID PH VN PK BD LK KZ MO"
COUNTRY_REGION = {**{c: "Americas" for c in _AMERICAS.split()}, **{c: "APAC" for c in _APAC.split()}}
_ISIN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_MIC = re.compile(r"^[A-Z0-9]{4}$")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rules(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    try:
        mine = (yaml.safe_load((root / "config" / "rules.yaml").read_text(encoding="utf-8")) or {}).get("spc") or {}
    except (OSError, yaml.YAMLError):
        mine = {}
    return {**FAQ_RULES, **{k: v for k, v in mine.items() if k in FAQ_RULES and isinstance(v, (int, float))}}


# -- identifiers ---------------------------------------------------------------------------------

def isin_ok(isin: Any) -> bool:
    """Structure and check digit (ISO 6166: letters become two digits, then the Luhn test)."""
    if not isinstance(isin, str) or not _ISIN.match(isin):
        return False
    digits = "".join(str(int(ch, 36)) for ch in isin)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def region_of(isin: str) -> str:
    return COUNTRY_REGION.get(isin[:2], "EMEA")      # every other prefix: Europe, Middle East, Africa


# -- one output -----------------------------------------------------------------------------------

def check(text: str) -> dict[str, Any]:
    """What BRAIN's validation would see in this output, plus what the FAQ warns about.
    `problems` make it invalid (no PnL that day); `warnings` are worth fixing in the prompt."""
    report: dict[str, Any] = {"valid": False, "problems": [], "warnings": [], "positions": 0, "long": 0, "short": 0,
                              "isins": [], "regions": {}}
    problems, warnings = report["problems"], report["warnings"]
    raw = (text or "").strip()
    if not raw:
        problems.append("empty output")
        return report
    try:
        data = json.loads(raw)
    except ValueError:
        inner = re.search(r"\[.*\]", raw, re.DOTALL)
        problems.append("not pure JSON: there is text or a code fence around the list (BRAIN fails validation on that)"
                        if inner and _loads(inner.group(0)) is not None else "not valid JSON")
        data = _loads(inner.group(0)) if inner else None
        if data is None:
            return report
    if not isinstance(data, list) or not data:
        problems.append("the output must be a JSON list of positions")
        return report
    seen: dict[str, int] = {}
    bad_isin, bad_mic, horizons, sizes = [], [], [], []
    for i, row in enumerate(data, 1):
        if not isinstance(row, dict):
            problems.append(f"position {i} is not an object")
            continue
        missing = [k for k in KEYS if k not in row]
        if missing:
            problems.append(f"position {i} ({row.get('ticker') or '?'}): missing {', '.join(missing)}")
            continue
        extra = [k for k in row if k not in KEYS]
        if extra:
            warnings.append(f"position {i}: extra key {extra[0]} (the format has seven keys)")
        isin, mic = str(row["isin"]).strip().upper(), str(row["mic"]).strip().upper()
        score, horizon, ret = row["confidence_score"], row["investment_horizon"], row["return_prediction"]
        if not isin_ok(isin):
            bad_isin.append(f"{row.get('ticker')} {isin}")
        if not _MIC.match(mic):
            bad_mic.append(f"{row.get('ticker')} {mic}")
        if not _number(score) or not -1 <= score <= 1:
            problems.append(f"position {i} ({row.get('ticker')}): confidence_score must be a number from -1 to 1, got {score!r}")
            continue
        if not _number(horizon) or horizon <= 0 or int(horizon) != horizon:
            problems.append(f"position {i} ({row.get('ticker')}): investment_horizon must be a whole number of days, got {horizon!r}")
        if not _number(ret) or ret <= 0:
            problems.append(f"position {i} ({row.get('ticker')}): return_prediction must be positive "
                            f"(the sign of confidence_score gives the direction), got {ret!r}")
        if isin in seen:
            warnings.append(f"{row.get('ticker')} {isin} appears twice (positions {seen[isin]} and {i})")
            continue
        seen[isin] = i
        side = "long" if score > 0 else "short" if score < 0 else "flat"
        report[side] = report.get(side, 0) + 1
        horizons.append(horizon)
        sizes.append(round(abs(score), 2))
        if isin_ok(isin):
            region = region_of(isin)
            report["regions"][region] = report["regions"].get(region, 0) + 1
    if bad_isin:
        problems.append(f"{len(bad_isin)} ISIN(s) are not structurally correct (check digit): " + ", ".join(bad_isin[:6])
                        + (" ..." if len(bad_isin) > 6 else ""))
    if bad_mic:
        problems.append(f"{len(bad_mic)} MIC(s) are not four letters or digits: " + ", ".join(bad_mic[:6]))
    report["positions"] = len(seen)
    report["isins"] = sorted(i for i in seen if isin_ok(i))
    if len(seen) >= 8 and len(set(sizes)) == 1:
        warnings.append("every position has the same weight; the FAQ asks for conviction-based weights")
    if len(seen) >= 8 and len(set(horizons)) == 1:
        warnings.append("one horizon for every position; the FAQ asks to tie it to an event per stock")
    if _number_list(horizons) and max(horizons) > 250:
        warnings.append("a horizon above 250 trading days; return_prediction must be for that same horizon")
    if 0 < len(seen) < 20:
        warnings.append(f"only {len(seen)} positions; about {FAQ_RULES['recommended_positions']} is what the FAQ recommends")
    if len(seen) > 80:
        warnings.append(f"{len(seen)} positions; the run must fit in 32k tokens and ~{FAQ_RULES['recommended_positions']} is recommended")
    report["valid"] = not problems
    return report


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number_list(values: list[Any]) -> bool:
    return bool(values) and all(_number(v) for v in values)


def positions(text: str) -> dict[str, float]:
    """ISIN -> confidence, for outputs that parse (surrounding text tolerated)."""
    data = _loads((text or "").strip())
    if data is None:
        inner = re.search(r"\[.*\]", text or "", re.DOTALL)
        data = _loads(inner.group(0)) if inner else None
    out: dict[str, float] = {}
    for row in data if isinstance(data, list) else []:
        if isinstance(row, dict) and _number(row.get("confidence_score")) and isinstance(row.get("isin"), str):
            out.setdefault(row["isin"].strip().upper(), float(row["confidence_score"]))
    return out


def stability(first: str, second: str) -> dict[str, Any]:
    """Two outputs of one prompt: share of instruments in common, and of those, share on the same side."""
    a, b = positions(first), positions(second)
    union, common = set(a) | set(b), set(a) & set(b)
    same = sum(1 for i in common if (a[i] > 0) == (b[i] > 0))
    return {"overlap": round(len(common) / len(union), 2) if union else 0.0,
            "same_side": round(same / len(common), 2) if common else 0.0, "common": len(common), "union": len(union)}


# -- all prompts together -------------------------------------------------------------------------

def coverage(prompts: list[dict[str, Any]], limits: dict[str, Any] | None = None) -> dict[str, Any]:
    """Eligibility as the FAQ states it, from the last valid output of every prompt that has one.
    Region segments come from the ISINs; a sector segment is counted for a prompt aimed at that sector."""
    limits = limits or FAQ_RULES
    per_instrument: dict[str, int] = {}
    segments: dict[str, int] = {}
    tested = 0
    for prompt in prompts:
        isins = (prompt.get("report") or {}).get("isins") or []
        if not isins or not (prompt.get("report") or {}).get("valid"):
            continue
        tested += 1
        for isin in isins:
            per_instrument[isin] = per_instrument.get(isin, 0) + 1
        for region in REGIONS:
            if sum(1 for i in isins if region_of(i) == region) / len(isins) >= limits["segment_share"]:
                segments[region] = segments.get(region, 0) + 1
        if prompt.get("sector") in SECTORS:
            segments[prompt["sector"]] = segments.get(prompt["sector"], 0) + 1
    busiest = max(per_instrument.values(), default=0)
    shared = sum(1 for n in per_instrument.values() if n > 1)
    checks = [
        {"name": "Prompts with a valid output", "value": tested, "need": f"at most {limits['max_active_prompts']} active",
         "ok": 0 < tested <= limits["max_active_prompts"]},
        {"name": "Different instruments", "value": len(per_instrument), "need": f"more than {limits['min_instruments']}",
         "ok": len(per_instrument) > limits["min_instruments"]},
        {"name": "Segments covered", "value": len(segments), "need": f"more than {limits['min_segments']} of 14",
         "ok": len(segments) > limits["min_segments"]},
        {"name": "Most prompts on one instrument", "value": busiest, "need": f"at most {limits['max_prompts_per_instrument']}",
         "ok": busiest <= limits["max_prompts_per_instrument"]},
    ]
    return {"checks": checks, "segments": sorted(segments), "missing_segments": [s for s in (*REGIONS, *SECTORS) if s not in segments],
            "instruments": len(per_instrument), "shared_instruments": shared}


# -- prompt text ----------------------------------------------------------------------------------

def library(path: Path = LIBRARY) -> list[dict[str, Any]]:
    try:
        items = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("theses") or []
    except (OSError, yaml.YAMLError):
        return []
    return [t for t in items if isinstance(t, dict) and t.get("id") and t.get("universe") and t.get("factors")]


def build_prompt(thesis: dict[str, Any], count: int = 50) -> str:
    """The prompt text for one thesis. Structure from the FAQ "How do I write strong prompts?" and
    "What should I avoid?": role, exact task, universe, a few measurable factors, web search, ISIN + MIC,
    conviction weights, a horizon tied to something concrete, JSON only, lowest temperature."""
    longs = count // 2
    shorts = count - longs
    factors = "\n".join(f"{i}. {f}" for i, f in enumerate(thesis["factors"], 1))
    return f"""ROLE
You are an equity analyst who builds a long/short stock portfolio from current, verifiable facts.
Use the lowest temperature (or the most deterministic setting you have) so the same input gives the same output.

TASK
Build one portfolio of exactly {count} stocks: {longs} long and {shorts} short.

UNIVERSE
{thesis['universe']}. Use only ordinary shares on their primary listing. Leave out any company you cannot identify with certainty.

FACTORS (use these and nothing else)
{factors}

LONG: {thesis['long']}.
SHORT: {thesis['short']}.

PROCESS
1. Search the web for the most recent figures for each factor. Do not use figures from memory. Use company filings,
   exchange announcements and major financial data sites, and take a figure only if you can see its date.
2. Score every company you find on the factors, rank them, and take the {longs} highest as longs and the {shorts} lowest as shorts.
3. confidence_score: from 0.20 to 1.00 for longs and from -0.20 to -1.00 for shorts, two decimals. The strongest case on each
   side gets the largest size and the scores must differ from stock to stock. Never give every stock the same score.
4. investment_horizon: {thesis['horizon']}. A whole number of trading days between 5 and 120, worked out per stock.
5. return_prediction: the return you expect over that same horizon, as a positive decimal (0.04 means 4 percent) for longs
   and shorts alike; the sign of confidence_score gives the direction. Not annualised. Between 0.005 and 0.25.
6. Identifiers: the ISIN of the share and the ISO 10383 MIC of its primary exchange. Look both up; check that the ISIN has
   12 characters, starts with the country code of the listing and has a correct check digit. Drop a stock rather than guess.

OUTPUT
Reply with one JSON list and nothing else: no introduction, no explanation, no markdown, no code fence.
Every element has exactly these seven keys:
[{{"company_name": "<str>", "ticker": "<str>", "isin": "<str>", "mic": "<str>", "confidence_score": <float>, "investment_horizon": <int>, "return_prediction": <float>}}]"""


# -- storage --------------------------------------------------------------------------------------

def add_from_library(conn: sqlite3.Connection, n: int = 6, path: Path = LIBRARY) -> int:
    """The next `n` library theses that are not prompts yet, spread over segments not covered so far."""
    have = {r[0] for r in conn.execute("SELECT thesis_id FROM spc_prompts")}
    covered = {s for r in conn.execute("SELECT region, sector FROM spc_prompts") for s in r if s}
    fresh = [t for t in library(path) if t["id"] not in have]
    added = 0
    while fresh and added < n:
        best = max(fresh, key=lambda t: (t.get("region") not in covered) + (bool(t.get("sector")) and t["sector"] not in covered))
        fresh.remove(best)
        insert(conn, best, "library")
        covered |= {best.get("region"), best.get("sector")}
        added += 1
    return added


def insert(conn: sqlite3.Connection, thesis: dict[str, Any], source: str, text: str | None = None) -> int:
    now = now_iso()
    return conn.execute(
        "INSERT INTO spc_prompts(thesis_id, name, region, sector, frequency, text, source, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (thesis["id"], str(thesis.get("name") or thesis["id"])[:80], thesis.get("region") if thesis.get("region") in REGIONS else None,
         thesis.get("sector") if thesis.get("sector") in SECTORS else "",
         thesis.get("frequency") if thesis.get("frequency") in FREQUENCIES else "Monthly",
         text if text is not None else build_prompt(thesis), source, now, now)).lastrowid


def record_output(conn: sqlite3.Connection, prompt_id: int, output: str, source: str, model: str | None) -> dict[str, Any]:
    """Store one test output and work out where the prompt stands: failed (invalid), tested (one valid
    output), stable / unstable (two valid outputs compared)."""
    row = conn.execute("SELECT sample_output FROM spc_prompts WHERE prompt_id = ?", (prompt_id,)).fetchone()
    if row is None:
        raise ValueError("no such prompt")
    report = check(output)
    now = now_iso()
    conn.execute("INSERT INTO spc_runs(prompt_id, ts, source, model, output, valid, report_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (prompt_id, now, source, model, output, int(report["valid"]), json.dumps(report)))
    if not report["valid"]:
        conn.execute("UPDATE spc_prompts SET status = 'failed', report_json = ?, runs = runs + 1, model = COALESCE(?, model), "
                     "updated_at = ? WHERE prompt_id = ?", (json.dumps(report), model, now, prompt_id))
        return {"status": "failed", "report": report}
    previous, status, overlap = row[0], "tested", None
    if previous:
        compared = stability(previous, output)
        overlap = compared["overlap"]
        report["stability"] = compared
        status = "stable" if overlap >= STABLE_OVERLAP else "unstable"
    conn.execute("UPDATE spc_prompts SET status = ?, sample_output = ?, report_json = ?, stability = ?, runs = runs + 1, "
                 "model = COALESCE(?, model), updated_at = ? WHERE prompt_id = ?",
                 (status, output.strip(), json.dumps(report), overlap, model, now, prompt_id))
    return {"status": status, "report": report}


def view(conn: sqlite3.Connection, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    prompts = []
    for r in conn.execute("SELECT * FROM spc_prompts ORDER BY prompt_id"):
        item = dict(r)
        item["report"] = json.loads(item.pop("report_json") or "null")
        item["chars"] = len(item["text"])
        item["has_sample"] = bool(item.pop("sample_output"))
        prompts.append(item)
    limits = rules(root)
    left = len([t for t in library() if t["id"] not in {p["thesis_id"] for p in prompts}])
    return {"prompts": prompts, "coverage": coverage(prompts, limits), "rules": limits, "library_left": left,
            "stable_overlap": STABLE_OVERLAP}


# -- test run on Gemini with Google Search ----------------------------------------------------------

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def run_gemini(prompt: str, key: str, model: str, timeout: float = 300,
               post: Callable[..., Any] = requests.post) -> str:
    """One run of the prompt with web search switched on, temperature 0. Returns the model's text."""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "tools": [{"google_search": {}}],
            "generationConfig": {"temperature": 0}}
    try:
        resp = post(GEMINI_URL.format(model=model), headers={"x-goog-api-key": key}, json=body, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"Gemini not reachable ({type(exc).__name__})") from None
    if resp.status_code != 200:
        try:
            message = ((resp.json() or {}).get("error") or {}).get("message") or resp.text
        except ValueError:
            message = resp.text
        raise RuntimeError(f"Gemini answered HTTP {resp.status_code}: {str(message)[:300]}")
    parts = (((resp.json().get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
    text = "".join(p.get("text") or "" for p in parts if isinstance(p, dict) and not p.get("thought")).strip()
    if not text:
        raise RuntimeError("Gemini returned no text (blocked, or it ran out of output tokens)")
    return text


# When Gemini cannot run a test, another provider gets the prompt as the user's message under this system line.
TEST_SYSTEM = ("You carry out the user's instructions exactly. Where they ask for current facts, use web search if you "
               "have it. Reply with the output they ask for and nothing else: no introduction, no explanation.")


# -- new theses from an LLM -----------------------------------------------------------------------

THESIS_SCHEMA = {"type": "object", "required": ["theses"], "properties": {"theses": {"type": "array", "items": {
    "type": "object", "required": ["name", "region", "sector", "universe", "factors", "long", "short", "horizon", "frequency"],
    "properties": {"name": {"type": "string"}, "region": {"type": "string"}, "sector": {"type": "string"},
                   "universe": {"type": "string"}, "factors": {"type": "array", "items": {"type": "string"}},
                   "long": {"type": "string"}, "short": {"type": "string"}, "horizon": {"type": "string"},
                   "frequency": {"type": "string"}}}}}}

THESIS_SYSTEM = """You design stock-selection theses for a competition in which an LLM with web search turns each thesis into a
long/short portfolio of about 50 stocks. A thesis is good when a careful analyst could apply it from public, dated facts:
a universe defined by listing country, industry and a market capitalisation floor, and two or three factors that are
numbers or yes/no facts (never words like strong, robust or good). The horizon is tied to a dated event."""


def draft_theses(llm: Any, existing: list[dict[str, Any]], missing_segments: list[str], n: int = 4) -> list[dict[str, Any]]:
    """Ask the LLM chain for `n` theses that differ from the existing ones and fill missing segments first."""
    have = "\n".join(f"- {p.get('name')} [{p.get('region')}, {p.get('sector') or 'several sectors'}]" for p in existing) or "- none yet"
    prompt = (f"Existing theses (do not repeat their universe or their factors):\n{have}\n\n"
              f"Segments with no thesis yet: {', '.join(missing_segments) or 'none'}.\n\n"
              f"Write {n} new theses. region is one of {', '.join(REGIONS)}. sector is one of {', '.join(SECTORS)} or an empty "
              f"string when the thesis spans several. frequency is one of {', '.join(FREQUENCIES)}. Give 2 or 3 factors. "
              "`long` and `short` say in one sentence, with numbers, which factor values make a long and which a short. "
              "Every universe must be different from the existing ones so that the portfolios share few stocks.")
    reply = llm.ask_json(THESIS_SYSTEM, prompt, THESIS_SCHEMA, role="plan")
    out = []
    for t in (reply.data or {}).get("theses") or []:
        if (isinstance(t, dict) and t.get("region") in REGIONS and isinstance(t.get("factors"), list)
                and 2 <= len(t["factors"]) <= 4 and all(str(t.get(k) or "").strip() for k in ("name", "universe", "long", "short", "horizon"))):
            t["universe"] = str(t["universe"]).rstrip(". ")
            t["long"], t["short"] = str(t["long"]).rstrip(". "), str(t["short"]).rstrip(". ")
            out.append(t)
    return out[:n]
