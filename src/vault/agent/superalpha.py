"""SuperAlpha lab: find selection and combo expressions that give high sharpe / fitness and low correlation.

How a SuperAlpha works (BRAIN Learn pages "Selection Expression", "Combo Expression", "Helpful Tips"):
- The *selection expression* is evaluated for each of your submitted (ACTIVE) alphas of the region and
  delay (and, from Expert level, for other consultants' alphas unless `own` is used). Its value ranks
  the alphas; Selection Handling (Positive / Non-Zero / Non-NaN) drops values, Selection Limit keeps the
  top n, and the 8,000-operator cap may cut more.
- The *combo expression* gives each selected alpha a weight each day (generate_stats, combo_a, ...).
- "Run Selection" (GET /simulations/super-selection, read-only) returns how many alphas a selection picks
  and which, in seconds, without simulating.

The lab loop:
1. Selections come from your own best SuperAlphas (history), a grammar of property filters, mutations
   of the best ones, and an LLM that reads the Learn pages, your history and the lab's results.
2. Each selection is counted with limit 999. Only selections whose count lands in
   [min_count, max_count] go on; one that picks nearly the same alphas as an earlier one is skipped.
3. Passed selections are simulated with a few combos and the settings profiles of your best SuperAlphas
   in that region. At most `max_concurrent` (3) at once, and `region_limits` (GLB: 1).
4. Good results are refined: the selection is narrowed (thresholds tightened, a filter added) and more
   combos are tried on it. The best ones get the platform check (self / prod correlation).
5. Every simulated SuperAlpha is tagged and given selection / combo descriptions (no extra LLM call).
Nothing is ever submitted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import requests

from vault.agent.llm import LLMChain, LLMError, LLMReply
from vault.agent.simulator import SimResult, SimulationPool
from vault.client.brain import ApiError, RetryExhaustedError
from vault.client.throttle import parse_retry_after
from vault.jobs.sync import store_alphas
from vault.storage.db import Transaction

if TYPE_CHECKING:
    from vault.agent.engine import Engine

logger = logging.getLogger(__name__)

# Alpha properties a selection expression may use (Learn page "Selection Expression").
SELECTION_PROPERTIES = {
    "category", "color", "dataset", "datasets", "decay", "favorite", "long_count", "name", "neutralization",
    "operator_count", "short_count", "tags", "truncation", "turnover", "universe", "datafields",
    "dataset_count", "self_correlation", "prod_correlation", "os_start_date", "datacategories",
    "datacategory_count", "datafield_count", "classifications", "competitions", "own",
    "author_yield_rate", "author_quarter_yield_rate", "author_tenure", "author_activity",
    "author_distinct_count_regions", "author_distinct_count_datasetcategory", "author_distinct_count_dataset",
    "author_distinct_count_datafield", "author_distinct_count_operator",
    "author_distinct_quarter_count_datasetcategory", "author_distinct_quarter_count_dataset",
    "author_distinct_quarter_count_datafield", "author_distinct_quarter_count_operator",
    "author_prod_correlation", "author_self_correlation", "author_sharpe", "author_turnover", "author_fitness",
    "author_returns_to_drawdown", "nan", "true", "false", "own_university", "own_country", "universe_size",
}
# Operators marked for Selection in the Learn page "SuperAlpha Operators".
SELECTION_OPERATORS = {
    "abs", "add", "and", "arc_cos", "arc_sin", "arc_tan", "ceiling", "clamp", "divide", "equal", "exp", "floor",
    "frac", "greater", "if_else", "inverse", "is_finite", "is_nan", "is_not_finite", "is_not_nan", "less", "log",
    "max", "min", "multiply", "nan_mask", "nan_out", "negate", "not", "or", "power", "purify", "reverse", "round",
    "s_log_1p", "sigmoid", "sign", "signed_power", "sqrt", "subtract", "tanh", "to_nan", "universe_size", "in",
}
GENERATE_STATS = ("drawdown", "hold_pnl", "hold_shares", "hold_value", "long_count", "long_value", "pnl", "returns",
                  "short_count", "short_value", "trade_pnl", "trade_shares", "trade_value", "turnover")
CATEGORIES = ("analyst", "broker", "earnings", "fundamental", "imbalance", "insiders", "institutions", "macro", "model",
              "news", "option", "other", "pv", "risk", "sentiment", "shortinterest", "socialmedia")

# Combos everyone starts from: the Learn pages' own examples, nothing more. Everything else comes from the combos of
# your own SuperAlphas (`_history_combos`), from the LLM, and from an optional private file of your own
# (knowledge/super_combos.yaml, same shape: combos: [{expression, rationale}]).
BUILTIN_COMBOS: list[tuple[str, str]] = [
    ("1",
     "Equal weight: every selected alpha gets the same weight each day (the platform's benchmark line)."),
    ("combo_a(alpha, nlength = 250, mode = 'algo1')",
     "combo_a algo1 over 250 days: the platform's adaptive weighting, which favours alphas that are different."),
    ("combo_a(alpha, nlength = 250, mode = 'algo2')",
     "combo_a algo2 over 250 days: adaptive weighting, second variant."),
    ("stats = generate_stats(alpha);\nts_ir(stats.returns, 250)",
     "Weights each alpha by its information ratio over the last 250 days, so steadier alphas weigh more."),
    ("stats = generate_stats(alpha);\ninnerCorr = self_corr(stats.returns, 500);\nic = if_else(innerCorr == 1.0, nan, innerCorr);\n"
     "maxCorr = reduce_max(ic);\n1 - maxCorr",
     "Down-weights each alpha by its highest correlation with the other selected alphas over 2 years, for diversity."),
]
EXTRA_COMBOS_FILE = "knowledge/super_combos.yaml"


def extra_combos(root: Any = None) -> list[tuple[str, str]]:
    """Combos from the optional private file; an unreadable file counts as no file."""
    import yaml
    from vault.config import PROJECT_ROOT
    path = (root or PROJECT_ROOT) / EXTRA_COMBOS_FILE
    try:
        items = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("combos") or []
    except (OSError, yaml.YAMLError, AttributeError):
        return []
    return [(str(i["expression"]), str(i.get("rationale") or "")) for i in items if isinstance(i, dict) and i.get("expression")]


# Property filters for the selection grammar: (template, values). {v} is the threshold.
FILTERS: list[tuple[str, list[Any]]] = [
    ("operator_count < {v}", [4, 5, 6, 8, 10]),
    ("prod_correlation < {v}", [0.2, 0.3, 0.35, 0.4, 0.5]),
    ("self_correlation < {v}", [0.2, 0.25, 0.3, 0.4, 0.5]),
    ("turnover < {v}", [0.1, 0.15, 0.2, 0.25, 0.3]),
    ("datafield_count < {v}", [2, 3, 4]),
    ("datacategory_count < {v}", [2, 3]),
    ("dataset_count == {v}", [1]),
    ('in(classifications, "{v}")', ["POWER_POOL", "ATOM"]),
    ('in(datacategories, "{v}")', list(CATEGORIES)),
    ("decay <= {v}", [0, 2, 5]),
    ("decay >= {v}", [4, 8]),
    ("long_count > {v}", [300, 600, 1000]),
    ("short_count > {v}", [300, 600, 1000]),
    ("turnover > {v}", [0.05, 0.1, 0.2]),
    ("truncation <= {v}", [0.05, 0.08]),
    ('not(in(datacategories, "{v}"))', ["pv", "fundamental", "analyst", "model"]),
]
# Families drawn as one unit: unions of categories make broad but different books.
CATEGORY_UNIONS = [("analyst", "earnings"), ("news", "sentiment", "socialmedia"), ("fundamental", "model"),
                   ("institutions", "insiders", "shortinterest"), ("option", "risk"), ("pv", "imbalance"),
                   ("broker", "analyst"), ("macro", "other")]
# Only meaningful when other consultants' alphas can be picked (pool others / all / mixed).
AUTHOR_FILTERS: list[tuple[str, list[Any]]] = [
    ("author_sharpe > {v}", [1.8, 2.2, 2.6]),
    ("author_fitness > {v}", [1.2, 1.6]),
    ("author_prod_correlation < {v}", [0.3, 0.4, 0.5]),
    ("author_self_correlation < {v}", [0.4, 0.5]),
    ("author_turnover < {v}", [0.2, 0.3]),
    ("author_distinct_count_datasetcategory > {v}", [5, 8]),
    ("author_activity > {v}", [0.3, 0.5]),
]
# Ranking factors: with limit 999 they decide which alphas survive the 8,000-operator cap.
RANKS = ["", "(1 - prod_correlation)", "(1 - self_correlation)", "(1 / operator_count)", "(1 - turnover)",
         "(2 - prod_correlation - self_correlation)", "(1 / (1 + operator_count))",
         "long_count / sqrt(universe_size(universe))", "(1 - turnover) * (1 - prod_correlation)"]
AUTHOR_RANKS = ["author_sharpe", "(1 - author_prod_correlation)", "author_fitness * (1 - prod_correlation)"]
_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")
_NOT_PROPS = frozenset({"own", "nan", "true", "false", "universe_size"})
_SOURCE_ORDER = {"history": 0, "builtin": 1, "llm": 2, "focus": 3, "mutation": 4}


def near(value: Any, template: str, rng: random.Random) -> Any:
    """A threshold close to a listed one: 0.3 becomes something between 0.24 and 0.36, 600 something between 500
    and 700. Names, equality tests and small whole numbers (a decay, a count of datasets) stay as they are."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or "==" in template or "=" in template.replace("==", ""):
        return value
    if isinstance(value, float):
        return round(value * rng.uniform(0.8, 1.2), 2)
    if value >= 100:
        return int(round(value * rng.uniform(0.8, 1.2) / 50.0)) * 50
    return value


def expr_key(expression: str) -> str:
    return "".join(str(expression).split())


def combo_family(expression: str) -> str:
    """The weighting idea of a combo: the expression with its numbers and combo_a modes blanked. Two combos of
    one family differ only in windows, weights or mode, and usually give nearly the same SuperAlpha."""
    key = re.sub(r"'algo\d'", "'algoN'", expr_key(expression))
    return re.sub(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", "N", key)


def selection_props(expression: str) -> frozenset[str]:
    """Which alpha properties a selection filters or ranks on (its family)."""
    return frozenset(w for w in re.findall(r"[a-z_]+", expression.lower()) if w in SELECTION_PROPERTIES) - _NOT_PROPS


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def functions_in(expression: str) -> set[str]:
    return {m.lower() for m in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression)}


DOC_PAGES = ("superalpha-overview", "selection-expression", "combo-expression", "superalpha-results",
             "helpful-tips", "appendix-operators", "final-superalpha-submission",
             "getting-started-non-self-superalphas", "getting-started-global-superalphas")


def learn_text(conn: sqlite3.Connection, limit: int = 45000) -> str:
    """The SuperAlpha Learn pages as stored by `vault sync docs` (tables included), without the long list of
    dataset names, plus knowledge/superalpha.md (what the pages' images show). Public text."""
    parts = []
    for page_id in DOC_PAGES:
        row = conn.execute("SELECT title, text FROM platform_docs WHERE page_id = ?", (page_id,)).fetchone()
        if not row or not row[1]:
            continue
        text = row[1]
        start, end = text.find("Dataset | Dataset name"), text.find("Available Operators")
        if 0 <= start < end:
            text = text[:start] + "(dataset id list omitted; use in(datasets, \"<id>\"))\n\n" + text[end:]
        parts.append(f"### {row[0]}\n{re.sub(chr(10) + '{3,}', chr(10) * 2, text).strip()}")
    try:
        from vault.config import PROJECT_ROOT
        notes = (PROJECT_ROOT / "knowledge" / "superalpha.md").read_text(encoding="utf-8")
        parts.append(notes.strip())
    except OSError:
        pass
    return "\n\n".join(parts)[:limit]


def selection_problem(expression: str) -> str | None:
    """A cheap local check before asking the platform: unknown operators or properties."""
    text = expression.strip()
    if not text or len(text) > 1500:
        return "empty or too long"
    if text.count("(") != text.count(")"):
        return "unbalanced parentheses"
    unknown_ops = functions_in(text) - SELECTION_OPERATORS
    if unknown_ops:
        return f"operators not allowed in a selection: {', '.join(sorted(unknown_ops))}"
    stripped = re.sub(r'"[^"]*"|\'[^\']*\'', " ", re.sub(r"#[^\n]*", " ", text))
    assigned = set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", stripped))
    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", stripped)) - functions_in(stripped) - assigned
    unknown = {n for n in names if n.lower() not in SELECTION_PROPERTIES}
    if unknown:
        return f"unknown properties: {', '.join(sorted(unknown))}"
    return None


# Names a combo may not assign to: BRAIN reserves data field and statistic names (seen live: "returns").
RESERVED_NAMES = set(GENERATE_STATS) | {"alpha", "close", "open", "high", "low", "volume", "vwap", "cap", "sector",
                                        "industry", "subindustry", "market", "country", "nan"}


STAT_NAMES = ("drawdown", "hold_pnl", "hold_shares", "hold_value", "long_count", "long_value", "pnl", "returns",
              "short_count", "short_value", "trade_pnl", "trade_shares", "trade_value", "turnover")
_STAT_USE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.(" + "|".join(STAT_NAMES) + r")\b")
_SCI_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d*)?|\.\d+)[eE]([+-]?\d+)(?![\w.])")


def _plain_number(match: re.Match) -> str:
    """1e-6 written the way the combo language reads it: 0.000001."""
    try:
        value = float(match.group(0))
    except ValueError:
        return match.group(0)
    text = f"{value:.12f}".rstrip("0").rstrip(".") if abs(value) < 1e9 else f"{value:.0f}"
    return text or "0"


def repair_combo(expression: str) -> str:
    """Harmless slips of a model, put right before the local check instead of being paid for with a simulation.
    Each one was an error BRAIN returned for a model's combo in the public edition (2026-12-09 .. 11):

    - `1e-6`: "Unexpected character 'e'": the combo language has no scientific notation;
    - `combo_a(alpha=alpha, ...)`: "Got invalid type for attribute alpha": the first argument is plain `alpha`;
    - `r = stats.returns` with no `stats = generate_stats(alpha)` before it: "unknown variable stats".
    """
    text = expression.replace("\r\n", "\n").strip()
    text = _SCI_NUMBER.sub(_plain_number, text)
    text = re.sub(r"combo_a\(\s*alpha\s*=\s*alpha\b", "combo_a(alpha", text)
    assigned = set(re.findall(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", re.sub(r"\s+", " ", text)))
    if "stats" not in assigned and re.search(r"\bstats\b", text):
        text = "stats = generate_stats(alpha);\n" + text
    return text


def combo_problem(expression: str) -> str | None:
    """A local check before a combo is simulated. Every rule here comes from an error BRAIN returned for a
    combo this lab tried (2026-11-18 .. 27 and 2026-12-09 .. 11), so the same mistake is not paid for with a
    simulation again."""
    text = expression.strip()
    if not text or len(text) > 2000:
        return "empty or too long"
    if text.count("(") != text.count(")"):
        return "unbalanced parentheses"
    flat = re.sub(r"\s+", " ", re.sub(r"#[^\n]*", " ", text))
    if re.search(r"combo_a\(\s*[^(),]+,\s*(\d|['\"])", flat):
        return "combo_a takes named arguments: combo_a(alpha, nlength = 250, mode = 'algo1')"
    assigned = set(re.findall(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", flat))
    reserved = sorted(assigned & RESERVED_NAMES)
    if reserved:
        return f"reserved variable name: {', '.join(reserved)} (use another name, e.g. r = stats.returns)"
    if re.search(r"self_corr\(\s*alpha\b", flat):
        return "self_corr needs a per-alpha statistic, e.g. self_corr(stats.returns, 250), not the alphas themselves"
    if "signed_power(" in flat:
        return "signed_power works on instrument data, not on per-alpha statistics"
    if _SCI_NUMBER.search(flat):
        return "no scientific notation: write 0.000001, not 1e-6"
    if re.search(r"combo_a\(\s*alpha\s*=", flat):
        return "combo_a's first argument is plain alpha: combo_a(alpha, nlength = 250, mode = 'algo1')"
    holders = set(re.findall(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*generate_stats\(\s*alpha\s*\)", flat))
    loose = sorted({name for name, _stat in _STAT_USE.findall(flat)} - holders)
    if loose:
        return (f"{', '.join(loose)} is not the result of generate_stats: write stats = generate_stats(alpha); "
                "first and read stats.returns, stats.turnover, ... from it")
    if re.search(r"\breduce_[a-z]+\(", flat) and "self_corr(" not in flat:
        return ("reduce_* gives one number per day, which cannot be mixed with per-alpha weights (BRAIN: incorrect "
                "dimension \"dates\"); reduce only what self_corr(...) returns, and do not normalise the weights")
    return None


def scale_thresholds(expression: str, factor: float) -> str:
    """Scale every threshold after < / <= by `factor` and after > / >= by 1/factor: factor < 1 narrows
    (fewer alphas pass), factor > 1 widens. Equalities, strings and dates are left alone."""
    def repl(m: re.Match) -> str:
        op, raw = m.group(1), m.group(2)
        value = float(raw)
        new = value * factor if op.startswith("<") else value / factor
        if "." not in raw and abs(value) >= 3:
            text = str(max(1, int(round(new))))
            if text == raw:
                text = str(int(raw) + (-1 if (op.startswith("<")) == (factor < 1) else 1))
        else:
            text = f"{new:.3f}".rstrip("0").rstrip(".")
        return f"{op} {text}"
    return re.sub(r"(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)(?![\w.\"'-])", repl, expression)


POOLS = {
    "own": "only my own alphas (`own`)",
    "others": "only other consultants' alphas (`not(own)`; non-self SuperAlphas have a quarterly submission quota)",
    "all": "my alphas and the wider pool together (no pool filter)",
    "mixed": "the lab tries all three: own, not(own) and no filter",
}


def pool_of(expression: str) -> str:
    """Which alpha pool a selection draws from: own | others | scoped (own_university / own_country) | all."""
    text = re.sub(r"\s+", "", re.sub(r"#[^\n]*", "", expression))
    if re.search(r"not\(own\)", text) or re.search(r"!own\b", text):
        return "others"
    if re.search(r"(?<![\w])own(?![\w])", text):
        return "own"
    if re.search(r"own_(university|country)", text):
        return "scoped"
    return "all"


def apply_pool(expression: str, handling: str, pool: str) -> tuple[str, str | None]:
    """Make a selection use the chosen pool: add `own` / `not(own)` when it has no pool term; refuse it when
    it asks for another pool. 'mixed' leaves every selection as written."""
    if pool not in ("own", "others", "all"):
        return expression, None
    current = pool_of(expression)
    if current == pool:
        return expression, None
    if current != "all":
        return expression, f"uses the {current} pool but the pool setting is '{pool}'"
    if pool == "all":
        return expression, None
    term = "own" if pool == "own" else "not(own)"
    if handling == "NON_NAN":
        return f"if_else({term}, {expression}, nan)", None
    return f"({expression}) * {term}", None


def describe_selection(expression: str, region: str, delay: int) -> str:
    """Plain words for a selection expression, used as its description when no rationale was written."""
    phrases = []
    for prop, op, value in re.findall(r"([a-z_]+)\s*(<=|>=|==|<|>)\s*\"?([\w.\-]+)\"?", expression):
        what = prop.replace("_", " ")
        word = {"<": "below", "<=": "at most", ">": "above", ">=": "at least", "==": "equal to"}[op]
        phrases.append(f"{what} {word} {value}")
    for prop, value in re.findall(r"in\(\s*([a-z_]+)\s*,\s*\"([^\"]+)\"\s*\)", expression):
        phrases.append(f"{prop.replace('_', ' ')} include {value}")
    pool = ("only my own alphas" if re.search(r"(?<!not\()\bown\b", expression) and "not(own)" not in expression
            else "only other consultants' alphas" if "not(own)" in expression else "my alphas and the wider pool")
    rank = ""
    for factor, words in (("prod_correlation", "lower production correlation"), ("self_correlation", "lower self correlation"),
                          ("operator_count", "fewer operators"), ("turnover", "lower turnover")):
        if re.search(rf"\(\s*1\s*[-/]\s*{factor}\s*\)", expression):
            rank = f", ranked to prefer {words}"
    body = "; ".join(phrases) if phrases else "the expression's filters"
    return (f"Selects {pool} in {region} D{delay} with {body}{rank}. The aim is a diverse set of simple, "
            f"low-correlation signals, so the combination is stronger and less correlated with what I already submitted.")


DESC_MIN = 100      # BRAIN's SELECTION_ / COMBO_DESCRIPTION_LENGTH checks (verified 2026-11-18: limit 100)
_COMBO_WORDS = [
    ("combo_a", "combo_a, the platform's adaptive combiner, which gives more weight to components that add something different"),
    ("generate_stats", "generate_stats to read each component's daily returns, turnover and drawdown"),
    ("ts_ir", "a rolling information ratio of each component, so steadier components weigh more"),
    ("self_corr", "the pairwise correlation between components, so crowded, similar components weigh less"),
    ("reduce_powersum", "a crowding penalty (sum of squared correlations with the others)"),
    ("reduce_max", "each component's highest correlation with the others"),
    ("drawdown", "recent drawdown, so components in a losing streak weigh less"),
    ("ts_mean", "recent average returns"),
    ("scale(", "each part scaled before the parts are blended"),
]


def describe_combo(expression: str, rationale: str | None = None) -> str:
    """A combo description of at least DESC_MIN characters (no LLM call)."""
    text = " ".join(str(expression).split())
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        body = ("Equal weight: every selected alpha gets the same weight every day. This is the platform's own "
                "benchmark and keeps the combination as diversified as the selection itself.")
    else:
        parts = [w for k, w in _COMBO_WORDS if k in text]
        body = "Weights the selected alphas each day using " + ("; ".join(parts) if parts else "the expression's statistics") + "."
    rat = (rationale or "").strip()
    if rat and not rat.startswith("One of my own combos"):
        body = rat.rstrip(".") + ". " + body
    if len(body) < DESC_MIN:
        body += (" The aim is a steadier combined PnL than equal weighting, with risk spread across many different "
                 "signals.")
    return body[:1000]


def score_of(sharpe: float | None, fitness: float | None, s_lim: float, f_lim: float) -> float | None:
    if not isinstance(sharpe, (int, float)):
        return None
    parts = [sharpe / s_lim if s_lim else sharpe]
    if isinstance(fitness, (int, float)):
        parts.append(fitness / f_lim if f_lim else fitness)
    return round(min(parts), 4)


SYSTEM = (
    "You design WorldQuant BRAIN SuperAlphas. A SuperAlpha has a selection expression, evaluated once per "
    "submitted alpha using alpha properties, which picks the alphas to combine, and a combo expression, "
    "evaluated per selected alpha per day, which weights them. Goal: high sharpe and fitness with LOW "
    "correlation to the consultant's existing SuperAlphas and to production. Diversity of the selected alphas "
    "matters more than anything else. Use only the properties and operators listed. Reply with JSON only."
)

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "selections": {"type": "array", "items": {
            "type": "object",
            "properties": {"expression": {"type": "string"},
                           "handling": {"type": "string", "enum": ["POSITIVE", "NON_ZERO", "NON_NAN"]},
                           "rationale": {"type": "string"}},
            "required": ["expression", "handling", "rationale"], "additionalProperties": False}},
        "combos": {"type": "array", "items": {
            "type": "object",
            "properties": {"expression": {"type": "string"}, "rationale": {"type": "string"}},
            "required": ["expression", "rationale"], "additionalProperties": False}},
        "notes": {"type": "string"},
    },
    "required": ["selections", "combos", "notes"],
    "additionalProperties": False,
}

GUIDE = """HOW SELECTION WORKS
- Evaluated per submitted alpha of the region/delay. Comparisons give 1/0; && || not() combine them.
- Selection Handling: POSITIVE keeps values > 0, NON_ZERO drops 0 and NaN, NON_NAN drops only NaN.
- Selection Limit is fixed at 999 here; the platform also cuts to 8,000 operators in total, keeping the
  highest selection weights, so multiplying the filter by a ranking factor decides who survives the cut,
  e.g. (prod_correlation < 0.4 && operator_count < 8) * (1 - prod_correlation).
- `own` = my own alphas only; `not(own)` = other consultants' alphas (pool depends on my level);
  without `own` both pools are used; `own_university` / `own_country` scope to those pools.
  Non-self SuperAlphas have a quarterly submission quota.
- Properties: category, color, datasets (in(datasets,"analyst4")), decay, favorite, long_count, short_count,
  name, neutralization (string), operator_count, tags (in(tags,"x")), truncation, turnover, universe,
  universe_size(universe), datafields (in(datafields,"returns")), dataset_count, self_correlation,
  prod_correlation, os_start_date ("YYYY-MM-DD" string), datacategories (in(datacategories,"model")),
  datacategory_count, datafield_count, classifications (in(classifications,"POWER_POOL") or "ATOM"),
  competitions, and author_* statistics for the wider pool: author_sharpe, author_fitness, author_turnover,
  author_prod_correlation, author_self_correlation, author_yield_rate, author_quarter_yield_rate,
  author_tenure, author_activity, author_returns_to_drawdown, author_distinct_count_dataset, ...
- Selection operators: abs add and ceiling clamp divide equal exp floor frac greater if_else inverse
  is_nan is_not_nan less log max min multiply negate not or power reverse round s_log_1p sigmoid sign
  signed_power sqrt subtract tanh to_nan universe_size in. NO ts_ / group_ / rank operators in selection.
- Data categories: analyst broker earnings fundamental imbalance insiders institutions macro model news
  option other pv risk sentiment shortinterest socialmedia.

HOW COMBO WORKS
- `alpha` is the selected alphas (A x D x I). Output: one weight per alpha per day.
- stats = generate_stats(alpha) gives per alpha per day: drawdown hold_pnl hold_shares hold_value
  long_count long_value pnl returns short_count short_value trade_pnl trade_shares trade_value turnover.
- combo_a(alpha, nlength = 250, mode = 'algo1' | 'algo2' | 'algo3') is the platform's adaptive combiner
  and works best when the selected alphas differ.
- self_corr(x, lookback) gives pairwise correlations; reduce_max / reduce_avg / reduce_powersum(..., constant=2)
  / reduce_ir / reduce_stddev reduce them per alpha. ts_ operators (ts_ir, ts_mean, ts_std_dev, ts_rank,
  ts_zscore, ts_sum, ts_max, ...) apply over days. A constant like 1 is the equal-weight benchmark.
- Multi-line combos use `name = ...;` statements and end with the weight expression.
- Combo rules learned from BRAIN errors: combo_a takes NAMED arguments only (never combo_a(alpha, 250, 'algo1'))
  and its first argument is plain `alpha` (never alpha=alpha); never name a variable returns, turnover, pnl,
  drawdown, alpha or any other statistic / data field name (write r = stats.returns); every statistic is read
  from a variable you set with `stats = generate_stats(alpha);` FIRST (there is no built-in `stats`);
  self_corr takes a statistic such as stats.returns, never `alpha` itself; reduce_* is applied ONLY to what
  self_corr(...) returns (reduce_sum(w) of a weight gives one number per day and fails); do NOT normalise
  the weights yourself (no w / reduce_sum(w), w / ts_sum(w), w / group_sum(w)): the platform does that;
  numbers are written out (0.000001, never 1e-6); signed_power does not work on per-alpha statistics.
"""


class SuperLab:
    def __init__(self, engine: "Engine"):
        self.e = engine
        self.conn: sqlite3.Connection = engine.conn
        self.client = engine.client
        self.rng = random.Random(engine.rng.random())
        self.pool = SimulationPool(
            engine.client, engine.conn, int(self.c("max_concurrent", 3)), float(self.c("poll_seconds", 15)),
            float(self.c("timeout_minutes", 180)), engine.clock, engine.now_iso, table="super_sims")
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="super-llm")
        from vault.agent.superfocus import Focus
        self.focus = Focus(self)
        self.task: dict[str, Any] | None = None
        self.state = "off"
        self.last_problem: str | None = None
        self._llm_blocked_until = 0.0
        self._last_plan: dict[str, float] = {}
        self._check: dict[str, Any] | None = None
        self._props_off_until = 0.0
        self._count_off_until = 0.0
        self._ready = False
        self._targets: list[tuple[str, int]] = []
        self._profiles: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._limits = (1.58, 1.0)

    # -- config and state ----------------------------------------------------------------------

    def c(self, key: str, default: Any = None) -> Any:
        return self.e.c(f"superalpha.{key}", default)

    def enabled(self) -> bool:
        return bool(self.c("enabled", True))

    def desired(self) -> str:
        return self.e.get_state("super_desired", str(self.c("start", "stop"))) or "stop"

    def sims_today(self) -> int:
        day = self.e.today()
        return self.conn.execute("SELECT COUNT(*) FROM super_candidates WHERE sim_day = ?", (day,)).fetchone()[0] + \
            int(self.e.get_state(f"super_retried:{day}", "0") or 0)

    def quota_left(self) -> int:
        left = int(self.c("max_sims_per_day", 400)) - self.sims_today()
        if self.c("count_in_quota", True):
            left = min(left, self.e.quota_left())
        return left

    def llm(self) -> LLMChain | None:
        if self.e.researcher is not None:
            return self.e.researcher.llm
        return self.e._llm

    # -- setup -----------------------------------------------------------------------------------

    def setup(self) -> None:
        now = self.e.now_iso()
        with Transaction(self.conn):
            library = BUILTIN_COMBOS + extra_combos()
            for expression, rationale in library:
                self.conn.execute("INSERT OR IGNORE INTO super_combos(expression, expr_key, source, rationale, created_at) "
                                  "VALUES (?, ?, 'builtin', ?, ?)", (expression, expr_key(expression), rationale, now))
            # A built-in combo of an earlier version that is no longer in the library is not drawn again.
            keys = [expr_key(e) for e, _ in library]
            marks = ", ".join("?" for _ in keys)
            gone = [r[0] for r in self.conn.execute(
                f"SELECT combo_id FROM super_combos WHERE source = 'builtin' AND enabled = 1 AND expr_key NOT IN ({marks})", keys)]
            for combo_id in gone:
                self.conn.execute("UPDATE super_combos SET enabled = 0 WHERE combo_id = ?", (combo_id,))
                self.conn.execute("UPDATE super_candidates SET status = 'cancelled', error = 'its combo left the library' "
                                  "WHERE combo_id = ? AND status = 'queued'", (combo_id,))
            for expression, n, mean in self._history_combos():
                self.conn.execute("INSERT OR IGNORE INTO super_combos(expression, expr_key, source, rationale, created_at) "
                                  "VALUES (?, ?, 'history', ?, ?)",
                                  (expression, expr_key(expression),
                                   f"One of my own combos ({n} SuperAlphas, mean score {mean:.2f}).", now))
        self._targets = self.resolve_targets()
        self._profiles = {t: self.settings_profiles(*t) for t in self._targets}
        dropped = self.enforce_pool()
        if dropped:
            self.e.event("info", f"super lab: pool {self.alpha_pool()}: {dropped} waiting items from another pool dropped")
        self.audit_combos()
        self.audit_families()
        self.trim_queue()
        self.enforce_neutralizations()
        self._ready = True
        recovered = self.pool.recover()
        if recovered:
            self.e.event("info", f"super lab: picked up {recovered} super simulations left running")
        stale = self.conn.execute(
            "UPDATE super_candidates SET status = 'queued', sim_day = NULL WHERE status = 'running' AND cand_id NOT IN "
            "(SELECT value FROM super_sims, json_each(super_sims.cand_ids_json))").rowcount
        if stale:
            self.e.event("warning", f"super lab: {stale} candidates were marked running without a simulation; re-queued")

    def audit_combos(self) -> int:
        """Switch off combos already in the library that the local check now rejects, or that failed on the
        platform at least twice and more often than they worked (errors recorded before the off-switch existed)."""
        off = 0
        with Transaction(self.conn):
            for combo_id, expression in self.conn.execute("SELECT combo_id, expression FROM super_combos WHERE enabled = 1").fetchall():
                problem = combo_problem(expression)
                failed, works = self.conn.execute(
                    "SELECT SUM(status = 'failed' AND error NOT LIKE 'simulation status%' AND error NOT LIKE '%resource%'), "
                    "SUM(status = 'done') FROM super_candidates WHERE combo_id = ?", (combo_id,)).fetchone()
                failed, works = failed or 0, works or 0
                if problem or (failed >= 2 and failed > works):
                    self.conn.execute("UPDATE super_combos SET enabled = 0, errors = MAX(errors, ?) WHERE combo_id = ?",
                                      (max(failed, 1), combo_id))
                    self.conn.execute("UPDATE super_candidates SET status = 'cancelled', error = 'its combo was switched off' "
                                      "WHERE combo_id = ? AND status = 'queued'", (combo_id,))
                    off += 1
            if off:
                self.e.event("info", f"super lab: {off} combos switched off (they fail the local check or failed on BRAIN)")
        return off

    def audit_families(self) -> int:
        """Per combo family (same formula, other numbers) keep the `combo_family_variants` best members; the rest
        become twins of the best one and are not drawn again. Queued simulations with a twin are cancelled."""
        keep = int(self.c("combo_family_variants", 2))
        rows = self.conn.execute(
            "SELECT k.combo_id, k.expression, k.source, AVG(c.score) AS mean FROM super_combos k LEFT JOIN super_candidates c "
            "ON c.combo_id = k.combo_id AND c.status = 'done' AND c.score IS NOT NULL "
            "WHERE k.enabled = 1 AND k.twin_of IS NULL GROUP BY k.combo_id").fetchall()
        families: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in rows:
            families[combo_family(row["expression"])].append(row)
        twins = 0
        with Transaction(self.conn):
            for members in families.values():
                members.sort(key=lambda r: (_SOURCE_ORDER.get(r["source"], 5), -(r["mean"] or 0.0), r["combo_id"]))
                for extra in members[keep:]:
                    self.conn.execute("UPDATE super_combos SET twin_of = ? WHERE combo_id = ?", (members[0]["combo_id"], extra["combo_id"]))
                    twins += 1
            dropped = self.conn.execute(
                "UPDATE super_candidates SET status = 'cancelled', error = 'a combo of the same family was tried already' "
                "WHERE status = 'queued' AND focus_id IS NULL AND combo_id IN (SELECT combo_id FROM super_combos "
                "WHERE twin_of IS NOT NULL)").rowcount
            if twins or dropped:
                self.e.event("info", f"super lab: {twins} combos are number variants of a combo already in the library and "
                                     f"are set aside; {dropped} queued simulations with them cancelled")
        return twins

    def selection_budget(self) -> int:
        return int(self.c("max_sims_per_selection", 8))

    def trim_queue(self) -> int:
        """No selection gets more than `max_sims_per_selection` simulations: cancel what is queued beyond that."""
        budget, dropped = self.selection_budget(), 0
        with Transaction(self.conn):
            for sel_id, total in self.conn.execute(
                    "SELECT sel_id, COUNT(*) FROM super_candidates WHERE status != 'cancelled' AND focus_id IS NULL "
                    "GROUP BY 1 HAVING COUNT(*) > ?", (budget,)).fetchall():
                used = self.conn.execute("SELECT COUNT(*) FROM super_candidates WHERE sel_id = ? AND focus_id IS NULL "
                                         "AND status NOT IN ('cancelled', 'queued')", (sel_id,)).fetchone()[0]
                queued = [r[0] for r in self.conn.execute(
                    "SELECT cand_id FROM super_candidates WHERE sel_id = ? AND status = 'queued' AND focus_id IS NULL "
                    "ORDER BY priority DESC, cand_id", (sel_id,))]
                for cand_id in queued[max(0, budget - used):]:
                    self.conn.execute("UPDATE super_candidates SET status = 'cancelled', error = ? WHERE cand_id = ?",
                                      (f"selection budget: at most {budget} simulations per selection", cand_id))
                    dropped += 1
            if dropped:
                self.e.event("info", f"super lab: {dropped} queued simulations cancelled (at most {budget} per selection)")
        return dropped

    # -- neutralization ----------------------------------------------------------------------------

    def allowed_neutralizations(self, region: str) -> list[str]:
        """`superalpha.neutralizations` that this region accepts; empty = the settings of my own history decide."""
        wanted = [str(n).upper() for n in (self.c("neutralizations", []) or [])]
        if not wanted:
            return []
        valid = {r[0] for r in self.conn.execute(
            "SELECT value FROM settings_options WHERE option = 'neutralization' AND region = ?", (region,))} | {
            r[0] for r in self.conn.execute("SELECT DISTINCT neutralization FROM alphas WHERE type = 'SUPER' AND region = ?", (region,))}
        return [n for n in wanted if n in valid]

    def pick_neutralization(self, region: str, settings: dict[str, Any], avoid: set[str] = frozenset()) -> dict[str, Any]:
        """The allowed neutralization used least so far in this region (so all of them get their turn)."""
        allowed = [n for n in self.allowed_neutralizations(region) if n not in avoid]
        if not allowed:
            return settings
        used = Counter(dict(self.conn.execute(
            "SELECT json_extract(settings_json, '$.neutralization'), COUNT(*) FROM super_candidates WHERE region = ? "
            "AND status != 'cancelled' GROUP BY 1", (region,)).fetchall()))
        least = min(used[n] for n in allowed)
        return {**settings, "neutralization": self.rng.choice([n for n in allowed if used[n] == least])}

    def enforce_neutralizations(self) -> int:
        dropped = 0
        with Transaction(self.conn):
            for region in {r[0] for r in self.conn.execute("SELECT DISTINCT region FROM super_candidates WHERE status = 'queued'")}:
                allowed = self.allowed_neutralizations(region)
                if not allowed:
                    continue
                marks = ", ".join("?" for _ in allowed)
                dropped += self.conn.execute(
                    f"UPDATE super_candidates SET status = 'cancelled', error = 'neutralization not selected' WHERE status = 'queued' "
                    f"AND focus_id IS NULL AND region = ? AND json_extract(settings_json, '$.neutralization') NOT IN ({marks})",
                    (region, *allowed)).rowcount
        return dropped

    def resolve_targets(self) -> list[tuple[str, int]]:
        configured = self.c("targets", "auto")
        if isinstance(configured, list) and configured:
            out = []
            for item in configured:
                if isinstance(item, dict) and item.get("region"):
                    out.append((str(item["region"]).upper(), int(item.get("delay", 1))))
                elif isinstance(item, str) and ":" in item:
                    region, delay = item.split(":", 1)
                    out.append((region.strip().upper(), int(delay)))
            return out
        # auto: where you build SuperAlphas most and have enough submitted alphas to select from
        rows = self.conn.execute(
            "SELECT s.region, s.delay, COUNT(*) AS n, (SELECT COUNT(*) FROM alphas a WHERE a.status = 'ACTIVE' "
            "AND a.type = 'REGULAR' AND a.region = s.region AND a.delay = s.delay) AS pool FROM alphas s "
            "WHERE s.type = 'SUPER' GROUP BY 1, 2 ORDER BY n DESC").fetchall()
        picked = [(r[0], int(r[1])) for r in rows if r[3] >= int(self.c("min_own_alphas", 40))]
        return picked[: int(self.c("auto_targets", 4))]

    def _history_combos(self) -> list[tuple[str, int, float]]:
        """The combos of my own SuperAlphas, best mean score first. `history_min_uses`: how many of my SuperAlphas
        must share a combo (3 = only what I used again and again; 1 = every one). `history_prefer_submitted`: the
        combos of SuperAlphas I submitted come before the ones I only simulated."""
        rows = self.conn.execute("SELECT combo_code, is_sharpe, is_fitness, date_submitted IS NOT NULL FROM alphas "
                                 "WHERE type = 'SUPER' AND combo_code IS NOT NULL AND is_sharpe IS NOT NULL").fetchall()
        groups: dict[str, list[float]] = defaultdict(list)
        text: dict[str, str] = {}
        submitted: set[str] = set()
        for code, sharpe, fitness, was_submitted in rows:
            key = expr_key(code)
            text.setdefault(key, code.replace("\r\n", "\n").strip())
            score = score_of(sharpe, fitness, *self._limits)
            if score is not None:
                groups[key].append(score)
                if was_submitted:
                    submitted.add(key)
        least = max(1, int(self.c("history_min_uses", 3)))
        first = bool(self.c("history_prefer_submitted", False))
        ranked = sorted(((k, len(v), sum(v) / len(v)) for k, v in groups.items() if len(v) >= least),
                        key=lambda x: (not (first and x[0] in submitted), -x[2]))
        return [(text[k], n, mean) for k, n, mean in ranked[: int(self.c("history_combos", 12))]]

    def settings_profiles(self, region: str, delay: int) -> list[dict[str, Any]]:
        """Settings of your best SuperAlphas in the region (grouped), best first; else your regular alphas' settings."""
        rows = self.conn.execute(
            "SELECT universe, neutralization, decay, truncation, pasteurization, nan_handling, max_trade, test_period, "
            "is_sharpe, is_fitness FROM alphas WHERE type = 'SUPER' AND region = ? AND delay = ? AND is_sharpe IS NOT NULL",
            (region, delay)).fetchall()
        groups: dict[tuple, list[float]] = defaultdict(list)
        for r in rows:
            score = score_of(r[8], r[9], *self._limits)
            if score is not None:
                groups[tuple(r[:8])].append(score)
        ranked = sorted(groups.items(), key=lambda kv: -(sum(kv[1]) / len(kv[1]) - 1.0 / math.sqrt(len(kv[1]))))
        profiles = []
        for key, scores in ranked:
            if len(scores) < 2 and len(ranked) > 3:
                continue
            universe, neut, decay, trunc, past, nan, max_trade, test_period = key
            profiles.append(self._settings(region, delay, universe, neut, decay, trunc, past, nan, max_trade, test_period))
            if len(profiles) >= int(self.c("profiles_per_target", 3)):
                break
        if not profiles:
            r = self.conn.execute(
                "SELECT universe, neutralization, COUNT(*) FROM alphas WHERE type = 'REGULAR' AND status = 'ACTIVE' "
                "AND region = ? AND delay = ? GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 1", (region, delay)).fetchone()
            if r:
                profiles.append(self._settings(region, delay, r[0], r[1], 0, 0.08, "ON", "ON", "OFF", "P2Y"))
        return profiles

    def _settings(self, region: str, delay: int, universe: Any, neut: Any, decay: Any, trunc: Any, past: Any,
                  nan: Any, max_trade: Any, test_period: Any) -> dict[str, Any]:
        return {"instrumentType": "EQUITY", "region": region, "universe": universe, "delay": int(delay),
                "decay": int(decay or 0), "neutralization": neut or "MARKET", "truncation": float(trunc or 0.08),
                "pasteurization": past or "ON", "unitHandling": "VERIFY", "nanHandling": nan or "ON",
                "maxTrade": max_trade or "OFF", "language": "FASTEXPR", "visualization": False,
                "testPeriod": test_period or "P2Y", "componentActivation": str(self.c("component_activation", "IS")),
                "selectionHandling": "POSITIVE", "selectionLimit": int(self.c("selection_limit", 999))}

    # -- main step -------------------------------------------------------------------------------

    def step(self) -> bool:
        if not self.enabled():
            self.state = "off"
            return False
        if not self._ready:
            self.setup()
        neuts = json.dumps(self.c("neutralizations", []) or [])
        if neuts != getattr(self, "_neut_sig", neuts):         # the neutralization choice changed from the dashboard
            dropped = self.enforce_neutralizations()
            self.e.event("info", "super lab: neutralizations now " + (", ".join(json.loads(neuts)) or "from my history")
                         + (f" ({dropped} queued simulations with another one cancelled)" if dropped else ""))
        self._neut_sig = neuts
        scope = json.dumps([self.c("targets", "auto"), self.alpha_pool()], sort_keys=True, default=str)
        if scope != getattr(self, "_scope_sig", scope):      # regions or pool changed from the dashboard
            self._targets = self.resolve_targets()
            self._profiles = {t: self.settings_profiles(*t) for t in self._targets}
            dropped = self.enforce_pool()
            self.e.event("info", "super lab: regions now " + ", ".join(f"{r} D{d}" for r, d in self._targets)
                         + f"; pool {self.alpha_pool()}" + (f" ({dropped} waiting items from another pool dropped)" if dropped else ""))
        self._scope_sig = scope
        worked = False
        for result in self.pool.poll():
            self.on_result(result)
            worked = True
        if self.desired() != "run":
            self.state = "stopped" if not self.pool.active else "finishing running simulations"
            return worked
        if not self._targets:
            self.state = "no target: set superalpha.targets (e.g. [EUR:1]) or submit more alphas"
            return worked
        if self.state in ("off", "stopped", "finishing running simulations") or self.state.startswith("simulating"):
            self.state = "counting selections"
        worked = self._llm_step() or worked
        worked = self.count_step() > 0 or worked
        # The focus has priority only while it has variants to simulate; while it waits for correlation
        # measurements or lists components, the lab keeps working in the chosen regions.
        focusing = self.conn.execute(
            "SELECT 1 FROM super_candidates c JOIN super_focus f USING (focus_id) WHERE f.status = 'running' "
            "AND c.status IN ('queued', 'running') LIMIT 1").fetchone() is not None
        worked = self.focus.step() or worked
        if not (focusing and self.c("focus.exclusive", True)):    # narrow research: the focus gets the slots
            worked = self.plan_step() or worked
        worked = self.fill_slots() > 0 or worked
        self.properties_step()        # correlation checks: vault.agent.corrcheck (one at a time, self only)
        if self.pool.active:
            self.state = f"simulating ({len(self.pool.active)} running)"
        elif self.quota_left() <= 0:
            self.state = "daily SuperAlpha budget used"
        return worked

    # -- selections ------------------------------------------------------------------------------

    def add_selection(self, region: str, delay: int, expression: str, *, source: str, handling: str = "POSITIVE",
                      rationale: str | None = None, parent_id: int | None = None, priority: float = 0.0) -> int | None:
        expression = expression.replace("\r\n", "\n").strip()
        handling = handling.upper() if handling and handling.upper() in ("POSITIVE", "NON_ZERO", "NON_NAN") else "POSITIVE"
        problem = selection_problem(expression)
        if source != "manual" and not problem:          # your own test selections are counted as you wrote them
            expression, problem = apply_pool(expression, handling, self.alpha_pool())
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO super_selections(region, delay, handling, expression, expr_key, source, parent_id, "
            "rationale, status, error, priority, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (region, int(delay), handling, expression, expr_key(expression), source, parent_id, (rationale or "")[:600] or None,
             "error" if problem else "new", problem, priority, self.e.now_iso()))
        return cur.lastrowid if cur.rowcount else None

    def alpha_pool(self) -> str:
        value = str(self.c("pool", "own")).lower()
        return value if value in POOLS else "own"

    def enforce_pool(self) -> int:
        """After the pool setting changed: drop waiting selections and queued SuperAlphas from another pool."""
        pool = self.alpha_pool()
        if pool == "mixed":
            return 0
        dropped = 0
        with Transaction(self.conn):
            for sel_id, expression, handling in self.conn.execute(
                    "SELECT sel_id, expression, handling FROM super_selections WHERE source != 'manual' AND "
                    "(status = 'new' OR (status = 'passed' AND sims = 0))").fetchall():
                if apply_pool(expression, handling, pool)[1] or pool_of(expression) != pool:
                    self.conn.execute("UPDATE super_selections SET status = 'error', error = ? WHERE sel_id = ?",
                                      (f"pool setting is now '{pool}'", sel_id))
                    dropped += 1
            for cand_id, expression in self.conn.execute(
                    "SELECT c.cand_id, s.expression FROM super_candidates c JOIN super_selections s USING (sel_id) "
                    "WHERE c.status = 'queued' AND s.source != 'manual'").fetchall():
                if pool_of(expression) != pool:
                    self.conn.execute("UPDATE super_candidates SET status = 'cancelled', error = ? WHERE cand_id = ?",
                                      (f"pool setting is now '{pool}'", cand_id))
                    dropped += 1
        return dropped

    def seed_history(self, region: str, delay: int) -> int:
        """Your own selection expressions behind your best SuperAlphas in this region, counted again."""
        rows = self.conn.execute(
            "SELECT selection_code, selection_handling, MAX(is_sharpe), MAX(is_fitness) FROM alphas WHERE type = 'SUPER' "
            "AND region = ? AND delay = ? AND selection_code IS NOT NULL AND is_sharpe IS NOT NULL "
            "GROUP BY selection_code ORDER BY MAX(is_sharpe * is_fitness) DESC LIMIT ?",
            (region, delay, int(self.c("history_selections", 15)))).fetchall()
        added = 0
        for code, handling, sharpe, fitness in rows:
            if self.add_selection(region, delay, code, source="history", handling=handling or "POSITIVE",
                                  rationale=f"From my own SuperAlpha (sharpe {sharpe}, fitness {fitness}).", priority=2.0):
                added += 1
        return added

    def grammar(self, region: str, delay: int, n: int) -> int:
        """Random but sensible selections: 1-3 property filters x a ranking factor x a pool choice."""
        neuts = [r[0] for r in self.conn.execute(
            "SELECT neutralization, COUNT(*) FROM alphas WHERE type = 'REGULAR' AND status = 'ACTIVE' AND region = ? "
            "AND delay = ? GROUP BY 1 ORDER BY 2 DESC LIMIT 6", (region, delay))]
        pools = [self.alpha_pool()] if self.alpha_pool() != "mixed" else ["own", "others", "all"]
        literals = self._history_literals()
        usage = self._prop_usage(region, delay)
        # `selection_variety: wide`: more filters per selection, thresholds anywhere near the listed ones instead of
        # exactly on them, and category mixes drawn freely. Two people then hardly ever build the same selection.
        wide = str(self.c("selection_variety", "normal")) == "wide"
        taste = self.e.variety.taste
        added = 0
        for _ in range(n * 4):
            if added >= n:
                break
            pool = self.rng.choice(pools)
            parts = []
            for template, values in self._least_used(FILTERS, self.rng.choice([1, 2, 2, 3, 3, 4] if wide else [1, 2, 2, 3]), usage):
                value = self.rng.choice(values)
                parts.append(template.format(v=near(value, template, self.rng) if wide else value))
            roll = self.rng.random()
            if roll < 0.2:
                if wide and self.rng.random() < 0.6:
                    cats = self.e.variety.sample(CATEGORIES, [taste("category", c) for c in CATEGORIES], self.rng.choice([2, 2, 3]))
                else:
                    cats = self.rng.choice(CATEGORY_UNIONS)
                parts.append("(" + " || ".join(f'in(datacategories, "{c}")' for c in cats) + ")")
            elif roll < 0.35 and literals:
                parts.append(self.rng.choice(literals))
            elif roll < 0.45:
                days = self.rng.choice([365, 730, 1095])
                date = (self.e.now() - __import__("datetime").timedelta(days=days)).date().isoformat()
                parts.append(f'os_start_date <= "{date}"')
            if neuts and self.rng.random() < 0.3:
                parts.append(f'neutralization == "{self.rng.choice(neuts)}"')
            if pool != "own" and self.rng.random() < 0.6:
                template, values = self.rng.choice(AUTHOR_FILTERS)
                parts.append(template.format(v=self.rng.choice(values)))
            if pool == "own":
                parts.append("own")
            elif pool == "others":
                parts.append("not(own)")
            core = " && ".join(parts)
            ranks = RANKS + (AUTHOR_RANKS if pool != "own" else [])
            rank = self.rng.choices(ranks, weights=[taste("rank", r) for r in ranks], k=1)[0]
            expression = f"({core}) * {rank}" if rank else core
            if self.add_selection(region, delay, expression, source="template", rationale=None):
                added += 1
        return added

    def _prop_usage(self, region: str, delay: int) -> Counter:
        """How often each property appears in the selections of this target that passed the count."""
        usage: Counter = Counter()
        for (expression,) in self.conn.execute(
                "SELECT expression FROM super_selections WHERE region = ? AND delay = ? AND status IN ('passed', 'duplicate')",
                (region, delay)):
            usage.update(selection_props(expression))
        return usage

    def _least_used(self, filters: list[tuple[str, list[Any]]], k: int, usage: Counter) -> list[tuple[str, list[Any]]]:
        """k filters drawn without replacement, weight 1 / (1 + times its property was used)."""
        left, out = list(filters), []
        while left and len(out) < k:
            weights = [self.e.variety.taste("filter", t) / (1 + sum(usage[p] for p in selection_props(t))) for t, _ in left]
            pick = self.rng.choices(range(len(left)), weights=weights)[0]
            out.append(left.pop(pick))
            usage.update(selection_props(out[-1][0]))
        return out

    def _history_literals(self) -> list[str]:
        """in(competitions / classifications / tags, "...") terms from your own selection expressions."""
        if getattr(self, "_literals", None) is None:
            found: set[str] = set()
            for (code,) in self.conn.execute("SELECT DISTINCT selection_code FROM alphas WHERE type = 'SUPER' "
                                             "AND selection_code IS NOT NULL"):
                for prop, value in re.findall(r'in\(\s*(competitions|classifications|tags)\s*,\s*"([^"]+)"\s*\)', code):
                    found.add(f'in({prop}, "{value}")')
            self._literals = sorted(found)
        return self._literals

    def mutate_combo(self, combo_id: int) -> list[int]:
        """Variants of a combo that improved a selection: other windows (x0.5 / x2) and the other combo_a modes.
        A family (same formula, other numbers) holds at most `combo_family_variants` members, so this cannot run on."""
        row = self.conn.execute("SELECT expression, rationale FROM super_combos WHERE combo_id = ?", (combo_id,)).fetchone()
        if row is None:
            return []
        expression, out = row[0], []
        family = combo_family(expression)
        members = sum(1 for (e,) in self.conn.execute("SELECT expression FROM super_combos WHERE enabled = 1 AND twin_of IS NULL")
                      if combo_family(e) == family)
        room = int(self.c("combo_family_variants", 2)) - members
        if room <= 0:
            return []
        variants = set()
        for m in re.finditer(r"(?<![\w.])(\d{2,3})(?![\w.])", expression):
            for factor in (0.5, 2):
                value = int(int(m.group(1)) * factor)
                if 20 <= value <= 1000:
                    variants.add(expression[:m.start()] + str(value) + expression[m.end():])
        for mode in ("algo1", "algo2", "algo3"):
            if "'algo" in expression and f"'{mode}'" not in expression:
                variants.add(re.sub(r"'algo\d'", f"'{mode}'", expression, count=1))
        for new in sorted(v for v in variants if combo_problem(v) is None)[:room]:
            cur = self.conn.execute("INSERT OR IGNORE INTO super_combos(expression, expr_key, source, rationale, created_at) "
                                    "VALUES (?, ?, 'mutation', ?, ?)",
                                    (new, expr_key(new), (row[1] or "") + " (window or mode varied)", self.e.now_iso()))
            if cur.rowcount:
                out.append(cur.lastrowid)
        return out

    def mutate(self, row: sqlite3.Row, n: int) -> int:
        """Narrow a good selection: tighten a threshold, add a filter, or change the ranking."""
        expression = row["expression"]
        added = 0
        for _ in range(n * 4):
            if added >= n:
                break
            kind = self.rng.choice(["add", "add", "rank", "tighten", "loosen"])
            new = expression
            numbers = list(_NUM.finditer(expression))
            if kind in ("tighten", "loosen") and numbers:
                m = self.rng.choice(numbers)
                value = float(m.group(1))
                before = expression[:m.start()].rstrip()
                direction = -1 if before.endswith("<") or before.endswith("<=") else 1 if before.endswith(">") or before.endswith(">=") else 0
                if direction == 0 or value == 0:
                    continue
                factor = self.rng.choice([0.8, 0.85, 0.9]) if kind == "tighten" else self.rng.choice([1.1, 1.2])
                if direction > 0:
                    factor = 1 / factor
                nv = value * factor
                text = str(int(round(nv))) if m.group(1).isdigit() and value >= 3 else f"{nv:.2f}".rstrip("0").rstrip(".")
                new = expression[:m.start()] + text + expression[m.end():]
            elif kind == "add":
                template, values = self._least_used(FILTERS, 1, self._prop_usage(row["region"], row["delay"]))[0]
                clause = template.format(v=self.rng.choice(values))
                if clause.split(" ")[0] in expression:
                    continue
                new = f"({expression}) && {clause}" if "*" not in expression else f"({clause}) * ({expression})"
            elif kind == "rank":
                rank = self.rng.choice([r for r in RANKS if r])
                if rank in expression:
                    continue
                new = f"({expression}) * {rank}"
            if new != expression and self.add_selection(row["region"], row["delay"], new, source="mutation",
                                                        handling=row["handling"], parent_id=row["sel_id"],
                                                        rationale=row["rationale"], priority=float(row["priority"])):
                added += 1
        return added

    def _depth(self, sel_id: int | None) -> int:
        depth = 0
        while sel_id is not None and depth < 10:
            row = self.conn.execute("SELECT parent_id, source FROM super_selections WHERE sel_id = ?", (sel_id,)).fetchone()
            if row is None or row[1] != "adjust":
                break
            depth, sel_id = depth + 1, row[0]
        return depth

    def adjust(self, row: sqlite3.Row, status: str, count: int) -> int:
        """Bring a selection into range: too many -> tighten thresholds / keep only own alphas; too few -> loosen."""
        if self._depth(row["sel_id"]) >= int(self.c("adjust_depth", 3)):
            return 0
        expression = row["expression"]
        variants: list[str] = []
        if status == "too_many":
            hi = int(self.c("max_count", 200))
            factor = max(0.5, min(0.9, math.sqrt(hi / max(count, 1))))
            variants.append(scale_thresholds(expression, factor))
            if self.alpha_pool() == "mixed" and not re.search(r"\bown\w*\b", expression):
                variants.append(f"({expression}) && own")
        else:
            lo = int(self.c("min_count", 20))
            factor = min(2.0, max(1.15, math.sqrt(lo / max(count, 1))))
            variants.append(scale_thresholds(expression, factor))
        added = 0
        for new in variants:
            if new and new != expression and self.add_selection(
                    row["region"], row["delay"], new, source="adjust", handling=row["handling"], parent_id=row["sel_id"],
                    rationale=row["rationale"], priority=float(row["priority"]) + 0.5):
                added += 1
        return added

    def _scope(self, alias: str) -> tuple[str, list[str]]:
        """SQL limiting selections to the chosen regions (manual tests from the dashboard always pass)."""
        keys = [f"{r}:{d}" for r, d in self._targets]
        marks = ", ".join("?" for _ in keys) or "''"
        return f"({alias}.source IN ('manual', 'focus') OR {alias}.region || ':' || {alias}.delay IN ({marks}))", keys

    def count_step(self) -> int:
        """Count new selections with GET /simulations/super-selection (limit 999) and keep those in range."""
        if self.e.clock() < self._count_off_until:
            return 0
        scope, keys = self._scope("s")
        rows = self.conn.execute(f"SELECT * FROM super_selections s WHERE status = 'new' AND {scope} "
                                 "ORDER BY priority DESC, sel_id LIMIT ?", (*keys, int(self.c("counts_per_loop", 2)))).fetchall()
        done = 0
        for row in rows:
            params = {"settings.instrumentType": "EQUITY", "settings.region": row["region"], "settings.delay": row["delay"],
                      "selection": row["expression"], "limit": 100, "offset": 0,
                      "selectionLimit": int(self.c("selection_limit", 999)), "selectionHandling": row["handling"]}
            try:
                resp = self.client.send_once("GET", "/simulations/super-selection", params=params)
            except (requests.ConnectionError, requests.Timeout):
                self._count_off_until = self.e.clock() + 30
                break
            if resp.status_code == 429 or resp.status_code >= 500:
                self._count_off_until = self.e.clock() + (parse_retry_after(resp.headers.get("Retry-After")) or 30)
                break
            now = self.e.now_iso()
            try:
                body = resp.json()
            except ValueError:
                body = {"message": resp.text[:300]}
            if resp.status_code != 200:
                with Transaction(self.conn):
                    self.conn.execute("UPDATE super_selections SET status = 'error', error = ?, counted_at = ? WHERE sel_id = ?",
                                      (str(body.get("message") or f"HTTP {resp.status_code}")[:400], now, row["sel_id"]))
                done += 1
                continue
            count = int(body.get("count") or 0)
            ids = [str(x.get("id")) for x in (body.get("results") or []) if isinstance(x, dict) and x.get("id")]
            lo, hi = int(self.c("min_count", 20)), int(self.c("max_count", 200))
            status = "too_few" if count < lo else "too_many" if count > hi else "passed"
            if status == "passed":
                offset = 100
                while len(ids) < count and offset < 1000:
                    more = self.client.request("GET", "/simulations/super-selection", params={**params, "offset": offset}).json()
                    page = [str(x.get("id")) for x in (more.get("results") or []) if isinstance(x, dict) and x.get("id")]
                    if not page:
                        break
                    ids += page
                    offset += 100
            overlap, with_id = self._overlap(row, set(ids)) if status == "passed" else (None, None)
            if status == "passed" and overlap is not None and overlap >= float(self.c("max_overlap", 0.75)) \
                    and row["source"] not in ("manual", "focus"):
                status = "duplicate"
            with Transaction(self.conn):
                self.conn.execute(
                    "UPDATE super_selections SET status = ?, count = ?, message = ?, ids_json = ?, overlap = ?, "
                    "overlap_with = ?, counted_at = ? WHERE sel_id = ?",
                    (status, count, body.get("message"), json.dumps(ids) if status in ("passed", "duplicate") else None,
                     overlap, with_id, now, row["sel_id"]))
                if status in ("too_many", "too_few") and count > 0 and self.c("adjust", True) and row["source"] != "focus":
                    self.adjust(row, status, count)
                if status == "passed" and row["source"] == "focus" and row["focus_id"]:
                    self.focus.on_selection_passed(
                        self.conn.execute("SELECT * FROM super_selections WHERE sel_id = ?", (row["sel_id"],)).fetchone())
            done += 1
        return done

    def _overlap(self, row: sqlite3.Row, ids: set[str]) -> tuple[float | None, int | None]:
        best, best_id = None, None
        if not ids:
            return None, None
        for other_id, other_json in self.conn.execute(
                "SELECT sel_id, ids_json FROM super_selections WHERE status = 'passed' AND region = ? AND delay = ? "
                "AND sel_id != ? AND ids_json IS NOT NULL", (row["region"], row["delay"], row["sel_id"])):
            other = set(json.loads(other_json))
            if not other:
                continue
            j = len(ids & other) / len(ids | other)
            if best is None or j > best:
                best, best_id = j, other_id
        return (round(best, 4) if best is not None else None), best_id

    # -- planning: which selections and candidates to make next ----------------------------------

    def plan_step(self) -> bool:
        """Keep enough selections being counted and enough candidates queued for every target."""
        worked = False
        scope, keys = self._scope("s")      # only work that can run: queued in the chosen regions
        queued = self.conn.execute(f"SELECT COUNT(*) FROM super_candidates c JOIN super_selections s USING (sel_id) "
                                   f"WHERE c.status = 'queued' AND {scope}", keys).fetchone()[0]
        low_water = int(self.c("queue_low_water", 6))
        for region, delay in self._targets:
            # 1. passed selections without a simulation yet -> candidates
            if queued < low_water:
                # Sources take turns (your tests first, then LLM, grammar, narrowed, history...), so one source
                # with a high priority cannot starve the others.
                for sel in self.next_selections(region, delay, 3):
                    queued += self.explore(sel)
                    worked = True
            pending = self.conn.execute(
                "SELECT COUNT(*) FROM super_selections WHERE region = ? AND delay = ? AND source != 'focus' AND "
                "(status = 'new' OR (status = 'passed' AND sims = 0))", (region, delay)).fetchone()[0]
            if pending >= int(self.c("selection_low_water", 8)):
                continue
            # 2. not enough selections in the pipe: history first, then the LLM, then the grammar
            with Transaction(self.conn):
                if not self.e.get_state(f"super_history:{region}:{delay}"):
                    self.seed_history(region, delay)
                    self.e.set_state(f"super_history:{region}:{delay}", self.e.now_iso())
                    worked = True
                    continue
            if self._want_llm(region, delay):
                self._ask_llm(region, delay)
                worked = True
                continue
            if self.task is not None:
                continue
            with Transaction(self.conn):
                worked = self.grammar(region, delay, int(self.c("grammar_batch", 10))) > 0 or worked
        return worked

    def next_selections(self, region: str, delay: int, k: int) -> list[sqlite3.Row]:
        """Passed selections not simulated yet, farthest first: each pick is the one whose alphas overlap least
        with every selection already simulated or picked, with a bonus for properties not used before. My own
        test selections from the dashboard always go first."""
        waiting = self.conn.execute(
            "SELECT * FROM super_selections WHERE status = 'passed' AND region = ? AND delay = ? AND sims = 0 "
            "AND source != 'focus' ORDER BY priority DESC, sel_id LIMIT 200", (region, delay)).fetchall()
        if not waiting:
            return []
        seen_ids, seen_props = [], set()
        for ids_json, expression in self.conn.execute(
                "SELECT ids_json, expression FROM super_selections WHERE region = ? AND delay = ? AND sims > 0 "
                "AND ids_json IS NOT NULL ORDER BY sel_id DESC LIMIT 300", (region, delay)):
            seen_ids.append(set(json.loads(ids_json)))
            seen_props.add(selection_props(expression))
        picked: list[sqlite3.Row] = [w for w in waiting if w["source"] == "manual"][:k]
        rest = [(w, set(json.loads(w["ids_json"] or "[]")), selection_props(w["expression"])) for w in waiting if w not in picked]
        for w in picked:
            seen_ids.append(set(json.loads(w["ids_json"] or "[]")))
        while rest and len(picked) < k:
            def novelty(item: tuple[sqlite3.Row, set[str], frozenset[str]]) -> tuple[float, float, int]:
                row, ids, props = item
                nearest = max((jaccard(ids, other) for other in seen_ids), default=0.0)
                return (1.0 - nearest + (0.15 if props not in seen_props else 0.0), float(row["priority"]), -row["sel_id"])
            best = max(rest, key=novelty)
            rest.remove(best)
            picked.append(best[0])
            seen_ids.append(best[1])
            seen_props.add(best[2])
        return picked

    def _combo_stats(self, region: str) -> dict[int, tuple[int, float]]:
        out = {}
        for combo_id, n, mean in self.conn.execute(
                "SELECT combo_id, COUNT(*), AVG(score) FROM super_candidates WHERE status = 'done' AND region = ? "
                "AND score IS NOT NULL GROUP BY 1", (region,)):
            out[combo_id] = (n, mean)
        return out

    def pick_combos(self, region: str, k: int, exclude: set[int] = frozenset(),
                    exclude_families: set[str] = frozenset()) -> list[int]:
        """Thompson-style draw over combo FAMILIES (a formula with its numbers blanked): lab results per family
        in the region, history and builtins as a prior. One combo per family, so the k combos are k different
        ways of weighting, not one formula with k windows."""
        combos = self.conn.execute("SELECT combo_id, source, expression FROM super_combos WHERE enabled = 1 "
                                   "AND twin_of IS NULL").fetchall()
        stats = self._combo_stats(region)
        prior = {"history": 1.0, "builtin": 0.7, "llm": 0.8, "mutation": 0.8}
        families: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for combo_id, source, expression in combos:
            families[combo_family(expression)].append((combo_id, source))
        median = self._region_median(region)
        draws = []
        for family, members in families.items():
            usable = [m for m in members if m[0] not in exclude]
            if family in exclude_families or not usable:
                continue
            runs = [stats[c] for c, _ in members if c in stats]
            n = sum(r[0] for r in runs)
            centre = (sum(r[0] * r[1] for r in runs) / n) if n else max(prior.get(src, 0.7) for _, src in members) * median
            untried = [m for m in usable if m[0] not in stats]
            draws.append((self.rng.gauss(centre, 1.5 / math.sqrt(n + 1)), self.rng.choice(untried or usable)[0]))
        draws.sort(reverse=True)
        return [cid for _, cid in draws[:k]]

    def _region_median(self, region: str) -> float:
        rows = [r[0] for r in self.conn.execute("SELECT score FROM super_candidates WHERE status = 'done' AND region = ? "
                                                "AND score IS NOT NULL", (region,))]
        if not rows:
            return 3.0
        rows.sort()
        return rows[len(rows) // 2]

    def enqueue(self, sel: sqlite3.Row, combo_id: int, settings: dict[str, Any], stage: str, priority: float,
                focus: tuple[int, int, str] | None = None) -> bool:
        settings = {**settings, "selectionHandling": sel["handling"], "selectionLimit": int(self.c("selection_limit", 999))}
        combo = self.conn.execute("SELECT expression, twin_of FROM super_combos WHERE combo_id = ?", (combo_id,)).fetchone()
        if combo is None:
            return False
        if focus is None:
            if combo[1] is not None:        # weighs the alphas like a combo that was tried already
                return False
            planned = self.conn.execute("SELECT COUNT(*) FROM super_candidates WHERE sel_id = ? AND status != 'cancelled' "
                                        "AND focus_id IS NULL", (sel["sel_id"],)).fetchone()[0]
            if planned >= self.selection_budget():
                return False
            if stage == "explore" or settings.get("neutralization") not in (self.allowed_neutralizations(sel["region"]) or
                                                                             [settings.get("neutralization")]):
                settings = self.pick_neutralization(sel["region"], settings)
        sig = hashlib.sha1(json.dumps([expr_key(sel["expression"]), expr_key(combo[0]), settings],
                                      sort_keys=True).encode()).hexdigest()
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO super_candidates(sel_id, combo_id, region, delay, universe, settings_json, sig, stage, "
            "priority, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sel["sel_id"], combo_id, sel["region"], sel["delay"], settings["universe"], json.dumps(settings), sig, stage,
             priority, self.e.now_iso()))
        if cur.rowcount:
            self.conn.execute("UPDATE super_selections SET sims = sims + 1 WHERE sel_id = ?", (sel["sel_id"],))
            if focus is not None:
                self.conn.execute("UPDATE super_candidates SET focus_id = ?, focus_round = ?, change_note = ? WHERE cand_id = ?",
                                  (*focus, cur.lastrowid))
        return bool(cur.rowcount)

    def explore(self, sel: sqlite3.Row) -> int:
        profiles = self._profiles.get((sel["region"], sel["delay"])) or self.settings_profiles(sel["region"], sel["delay"])
        if not profiles:
            with Transaction(self.conn):
                self.conn.execute("UPDATE super_selections SET status = 'error', error = 'no settings profile for this "
                                  "region' WHERE sel_id = ?", (sel["sel_id"],))
            return 0
        added = 0
        with Transaction(self.conn):
            for combo_id in self.pick_combos(sel["region"], int(self.c("combos_per_selection", 2))):
                profile = profiles[0] if self.rng.random() > float(self.c("explore_profile_share", 0.25)) \
                    else self.rng.choice(profiles)
                added += self.enqueue(sel, combo_id, profile, "explore", float(sel["priority"]))
            if not added:      # every pairing was simulated already
                self.conn.execute("UPDATE super_selections SET sims = sims + 1 WHERE sel_id = ?", (sel["sel_id"],))
        return added

    # -- the LLM ---------------------------------------------------------------------------------

    def _want_llm(self, region: str, delay: int) -> bool:
        if self.task is not None or self.e.clock() < self._llm_blocked_until or not self.c("use_llm", True):
            return False
        chain = self.llm()
        if chain is None or not chain.ready():
            return False
        last = self._last_plan.get(f"{region}:{delay}", -1e18)
        if self.e.clock() - last < float(self.c("llm_every_minutes", 30)) * 60:
            return False
        # The lab has its own daily allowance, so regular research using up its budget does not stop it.
        used = self.conn.execute("SELECT COUNT(*) FROM llm_calls WHERE day = ? AND ok = 1 AND purpose = 'super'",
                                 (self.e.today(),)).fetchone()[0]
        return used < int(self.c("max_llm_calls_per_day", 20))

    def _ask_llm(self, region: str, delay: int) -> None:
        chain = self.llm()
        prompt, private = self.prompt(region, delay)
        errors: list[tuple[str, str]] = []
        self._last_plan[f"{region}:{delay}"] = self.e.clock()
        future = self.executor.submit(chain.ask_json, SYSTEM, prompt, PLAN_SCHEMA, "plan", private=private,
                                      on_error=lambda name, message: errors.append((name, message)))
        self.task = {"future": future, "region": region, "delay": delay, "errors": errors}
        self.state = f"asking the LLM for {region} D{delay} selections"

    def _llm_step(self) -> bool:
        if self.task is None or not self.task["future"].done():
            return False
        task, self.task = self.task, None
        self.state = "counting selections"
        future: Future = task["future"]
        with Transaction(self.conn):
            for provider, message in task["errors"]:
                self._log_call(None, message, provider)
        try:
            reply: LLMReply = future.result()
        except LLMError as exc:
            self.last_problem = str(exc)[:300]
            self._llm_blocked_until = self.e.clock() + max(float(getattr(exc, "retry_in", 300) or 300), 60)
            return True
        self.last_problem = None
        added_s = added_c = 0
        with Transaction(self.conn):
            self._log_call(reply, None, reply.provider)
            for item in (reply.data.get("selections") or [])[: int(self.c("llm_selections", 12))]:
                if self.add_selection(task["region"], task["delay"], item.get("expression", ""), source="llm",
                                      handling=item.get("handling", "POSITIVE"), rationale=item.get("rationale"),
                                      priority=1.0):
                    added_s += 1
            for item in (reply.data.get("combos") or [])[: int(self.c("llm_combos", 4))]:
                expression = repair_combo(str(item.get("expression") or ""))
                if combo_problem(expression) is None:
                    cur = self.conn.execute(
                        "INSERT OR IGNORE INTO super_combos(expression, expr_key, source, rationale, created_at) "
                        "VALUES (?, ?, 'llm', ?, ?)", (expression, expr_key(expression),
                                                        (item.get("rationale") or "")[:600] or None, self.e.now_iso()))
                    added_c += cur.rowcount
            self.e.event("info", f"super lab: {reply.provider} proposed {added_s} new selections and {added_c} combos "
                                 f"for {task['region']} D{task['delay']}")
        return True

    def _log_call(self, reply: LLMReply | None, error: str | None, provider: str | None) -> None:
        self.conn.execute(
            "INSERT INTO llm_calls(ts, day, purpose, model, ok, duration_ms, input_tokens, output_tokens, error, provider) "
            "VALUES (?, ?, 'super', ?, ?, ?, ?, ?, ?, ?)",
            (self.e.now_iso(), self.e.today(), reply.model if reply else "", int(reply is not None),
             reply.duration_ms if reply else None, reply.input_tokens if reply else None,
             reply.output_tokens if reply else None, (error or "")[:300] or None, provider))

    def prompt(self, region: str, delay: int) -> tuple[str, str]:
        lo, hi = int(self.c("min_count", 20)), int(self.c("max_count", 200))
        own = self.conn.execute("SELECT COUNT(*) FROM alphas WHERE type = 'REGULAR' AND status = 'ACTIVE' AND region = ? "
                                "AND delay = ?", (region, delay)).fetchone()[0]
        cats = self.conn.execute(
            "SELECT neutralization, COUNT(*) FROM alphas WHERE type = 'REGULAR' AND status = 'ACTIVE' AND region = ? "
            "AND delay = ? GROUP BY 1 ORDER BY 2 DESC LIMIT 8", (region, delay)).fetchall()
        lab = self.conn.execute(
            "SELECT s.expression, s.handling, s.count, s.status, s.error, s.best_score, "
            "(SELECT MAX(c.sharpe) FROM super_candidates c WHERE c.sel_id = s.sel_id) AS sharpe, "
            "(SELECT MAX(c.fitness) FROM super_candidates c WHERE c.sel_id = s.sel_id) AS fitness, "
            "(SELECT MIN(c.self_corr) FROM super_candidates c WHERE c.sel_id = s.sel_id) AS corr "
            "FROM super_selections s WHERE s.region = ? AND s.delay = ? AND s.status != 'new' "
            "ORDER BY (s.best_score IS NULL), s.best_score DESC, s.sel_id DESC LIMIT 25", (region, delay)).fetchall()
        bad = self.conn.execute(
            "SELECT expression, status, count, error FROM super_selections WHERE region = ? AND delay = ? "
            "AND status IN ('error', 'too_few', 'too_many', 'duplicate') ORDER BY sel_id DESC LIMIT 12",
            (region, delay)).fetchall()
        combos = self.conn.execute(
            "SELECT k.expression, COUNT(c.cand_id), AVG(c.score), MAX(c.score) FROM super_combos k JOIN super_candidates c "
            "USING (combo_id) WHERE c.status = 'done' AND c.region = ? GROUP BY k.combo_id ORDER BY 3 DESC LIMIT 8",
            (region,)).fetchall()
        history = self.conn.execute(
            "SELECT selection_code, combo_code, is_sharpe, is_fitness, is_turnover, status FROM alphas WHERE type = 'SUPER' "
            "AND region = ? AND delay = ? AND is_sharpe IS NOT NULL ORDER BY is_sharpe * is_fitness DESC LIMIT 12",
            (region, delay)).fetchall()
        docs = learn_text(self.conn, int(self.c("docs_chars", 45000))) if self.c("docs_in_prompt", True) else ""
        public = [
            GUIDE,
            *(["BRAIN LEARN PAGES ON SUPERALPHAS (official text; the rules above summarise them):\n" + docs] if docs else []),
            f"TARGET: region {region}, delay {delay}. I have {own} submitted alphas there; my neutralizations: "
            + ", ".join(f"{r[0]} ({r[1]})" for r in cats) + ".",
            f"POOL (required): {POOLS[self.alpha_pool()]}. "
            + ("Every selection must contain `own`." if self.alpha_pool() == "own" else
               "Every selection must contain `not(own)`; author_* properties help pick strong, uncorrelated authors."
               if self.alpha_pool() == "others" else
               "Do not use `own` or `not(own)`." if self.alpha_pool() == "all" else
               "Spread the selections over `own`, `not(own)` and no pool filter."),
            f"Each selection is counted with selection limit 999; I keep only those that select between {lo} and {hi} "
            f"alphas, and skip one that picks nearly the same alphas as an earlier one.",
            self._variety_note(region, delay),
            f"Write {int(self.c('llm_selections', 12))} NEW selection expressions that differ from each other and from "
            f"the ones below (different property families, categories, pools, ranking factors). Narrow down the ideas "
            f"that worked best; avoid repeating failures. Each rationale (1-2 sentences, at least 60 characters) "
            f"becomes the selection's description on the platform, so state what it selects and why.",
            f"Also write {int(self.c('llm_combos', 4))} combo expressions worth testing on these selections, each with a "
            f"rationale (it becomes the combo description).",
        ]
        private = []
        if history:
            private.append("MY BEST SUPERALPHAS HERE (selection | combo | sharpe fitness turnover status):\n" + "\n".join(
                f"- {str(h[0]).strip()[:220]} | {' '.join(str(h[1]).split())[:160]} | {h[2]} {h[3]} {h[4]} {h[5]}"
                for h in history))
        if lab:
            private.append("LAB RESULTS SO FAR (selection | handling | count | status | best sharpe fitness | min self corr):\n"
                           + "\n".join(f"- {r[0][:220]} | {r[1]} | {r[2]} | {r[3]}{(' ' + r[4][:80]) if r[4] else ''} | "
                                       f"{r[6]} {r[7]} | {r[8]}" for r in lab))
        if bad:
            public.append("RECENT SELECTIONS THAT DID NOT QUALIFY (status | count | error):\n" + "\n".join(
                f"- {r[0][:200]} | {r[1]} | {r[2]} | {(r[3] or '')[:120]}" for r in bad))
        if combos:
            private.append("COMBOS IN THE LAB (combo | runs | mean score | best score; score 1 = platform limits):\n" + "\n".join(
                f"- {' '.join(str(r[0]).split())[:200]} | {r[1]} | {r[2]:.2f} | {r[3]:.2f}" for r in combos))
        return "\n\n".join(public), ("\n\n" + "\n\n".join(private)) if private else ""

    # -- simulating ------------------------------------------------------------------------------

    def _variety_note(self, region: str, delay: int) -> str:
        usage = self._prop_usage(region, delay)
        most = ", ".join(f"{p} ({n})" for p, n in usage.most_common(6)) or "none yet"
        unused = sorted(p for p in ("decay", "long_count", "short_count", "truncation", "neutralization", "datacategories",
                                    "classifications", "os_start_date", "turnover", "operator_count", "datafield_count",
                                    "dataset_count", "universe", "author_sharpe", "author_fitness") if not usage[p])
        families = Counter(combo_family(e) for (e,) in self.conn.execute(
            "SELECT k.expression FROM super_candidates c JOIN super_combos k USING (combo_id) WHERE c.region = ? AND c.status = 'done'",
            (region,)))
        return ("VARIETY IS THE GOAL. Two selections that pick mostly the same alphas, or two combos that differ only in a "
                "window, give the same SuperAlpha and are discarded. Properties used most so far here: " + most + ". "
                + (f"Not used yet: {', '.join(unused[:10])}. " if unused else "")
                + f"Build each selection around a different property family, and make at most two of them use the most-used "
                f"properties. {len(families)} combo formulas were simulated here; a new combo must be a different WEIGHTING "
                f"IDEA (momentum of returns, drawdown, turnover cost, long/short balance, holding value, entropy, crowding, "
                f"rank or sign of a statistic, a regime switch with if_else), not another window of a formula already listed.")

    def _running_by_region(self) -> Counter:
        return Counter(r[0] for r in self.conn.execute("SELECT region FROM super_candidates WHERE status = 'running'"))

    def fill_slots(self) -> int:
        started = 0
        limits = {str(k).upper(): int(v) for k, v in (self.c("region_limits", {"GLB": 1}) or {}).items()}
        while self.pool.has_slot() and self.quota_left() > 0:
            running = self._running_by_region()
            full = [r for r, n in running.items() if n >= limits.get(r, 99)]
            marks = ", ".join("?" for _ in full)
            scope, keys = self._scope("s")
            row = self.conn.execute(
                f"SELECT c.*, s.expression AS selection, k.expression AS combo FROM super_candidates c "
                f"JOIN super_selections s USING (sel_id) JOIN super_combos k USING (combo_id) WHERE c.status = 'queued' "
                f"AND {scope} {'AND c.region NOT IN (' + marks + ')' if full else ''} "
                f"ORDER BY (c.focus_id IS NOT NULL) DESC, (SELECT COUNT(*) FROM super_candidates d WHERE d.sel_id = c.sel_id "
                f"AND d.status IN ('running', 'done', 'failed')), c.priority DESC, c.cand_id LIMIT 1", (*keys, *full)).fetchone()
            if row is None:
                break
            payload = {"type": "SUPER", "settings": json.loads(row["settings_json"]), "selection": row["selection"],
                       "combo": row["combo"]}
            allowed = self.allowed_neutralizations(row["region"])
            if allowed and not row["focus_id"] and payload["settings"].get("neutralization") not in allowed:
                with Transaction(self.conn):       # last gate: a neutralization I did not select is never simulated
                    self.conn.execute("UPDATE super_candidates SET status = 'cancelled', error = 'neutralization not selected' "
                                      "WHERE cand_id = ?", (row["cand_id"],))
                continue
            with Transaction(self.conn):
                outcome = self.pool.submit([row["cand_id"]], [payload])
                now = self.e.now_iso()
                if outcome.ok:
                    self.conn.execute("UPDATE super_candidates SET status = 'running', sim_day = ?, submitted_at = ? "
                                      "WHERE cand_id = ?", (self.e.today(), now, row["cand_id"]))
                elif outcome.error:
                    self.conn.execute("UPDATE super_candidates SET status = 'failed', error = ?, finished_at = ? "
                                      "WHERE cand_id = ?", (outcome.error[:500], now, row["cand_id"]))
                    self._combo_error(row["combo_id"], outcome.error)
            if outcome.ok:
                started += 1
            elif not outcome.error:
                break
        return started

    def _combo_error(self, combo_id: int, error: str, sel_id: int | None = None) -> None:
        """Blame a failed SuperAlpha simulation on the right part. A selection error switches that selection off;
        any other error BRAIN explains counts against the combo, which is switched off once it has failed twice
        and more often than it worked. Resource errors and timeouts blame nobody."""
        low = error.lower()
        if any(w in low for w in ("try again", "timed out", "resource")):
            return
        if "[selection" in low and sel_id is not None:
            self.conn.execute("UPDATE super_selections SET status = 'error', error = ? WHERE sel_id = ?", (error[:400], sel_id))
            self.conn.execute("UPDATE super_candidates SET status = 'cancelled', error = 'its selection failed on the platform' "
                              "WHERE sel_id = ? AND status = 'queued'", (sel_id,))
            return
        explained = not low.startswith("simulation status")
        works = self.conn.execute("SELECT COUNT(*) FROM super_candidates WHERE combo_id = ? AND status = 'done'",
                                  (combo_id,)).fetchone()[0]
        if not explained and works:
            return          # a bare FAIL on a combo that works elsewhere says nothing about the combo
        self.conn.execute("UPDATE super_combos SET errors = errors + 1 WHERE combo_id = ?", (combo_id,))
        errors = self.conn.execute("SELECT errors FROM super_combos WHERE combo_id = ?", (combo_id,)).fetchone()[0]
        if errors >= 2 and errors > works:
            self.conn.execute("UPDATE super_combos SET enabled = 0 WHERE combo_id = ?", (combo_id,))
            dropped = self.conn.execute("UPDATE super_candidates SET status = 'cancelled', error = 'its combo was switched off' "
                                        "WHERE combo_id = ? AND status = 'queued'", (combo_id,)).rowcount
            self.e.event("warning", f"super lab: combo {combo_id} switched off after {errors} errors ({error[:120]}); "
                                    f"{dropped} queued simulations with it cancelled")

    def on_result(self, result: SimResult) -> None:
        row = self.conn.execute("SELECT * FROM super_candidates WHERE cand_id = ?", (result.cand_id,)).fetchone()
        if row is None:
            return
        now = self.e.now_iso()
        with Transaction(self.conn):
            if result.alpha is None:
                error = (result.error or "unknown error")
                transient = any(w in error.lower() for w in ("try again", "timed out", "resource"))
                if transient and row["retries"] < int(self.c("max_retries", 1)):
                    self.conn.execute("UPDATE super_candidates SET status = 'queued', retries = retries + 1, sim_day = NULL, "
                                      "error = ? WHERE cand_id = ?", (error[:500], row["cand_id"]))
                    key = f"super_retried:{self.e.today()}"
                    self.e.set_state(key, str(int(self.e.get_state(key, "0") or 0) + 1))
                    return
                self.conn.execute("UPDATE super_candidates SET status = 'failed', error = ?, error_detail = ?, finished_at = ? "
                                  "WHERE cand_id = ?", (error[:500], result.detail, now, row["cand_id"]))
                self._combo_error(row["combo_id"], error, row["sel_id"])
                return
            alpha = result.alpha
            store_alphas(self.conn, [alpha], "agent", now)
            same = self.conn.execute("SELECT cand_id FROM super_candidates WHERE alpha_id = ? AND cand_id != ?",
                                     (alpha.get("id"), row["cand_id"])).fetchone()
            if same and not row["focus_id"]:     # BRAIN treated it as the same simulation as an earlier candidate
                self.conn.execute("UPDATE super_candidates SET status = 'done', alpha_id = ?, verdict = 'same_as', "
                                  "error = ?, finished_at = ? WHERE cand_id = ?",
                                  (alpha.get("id"), f"same alpha as candidate {same[0]}", now, row["cand_id"]))
                return
            is_ = alpha.get("is") or {}
            checks = {c.get("name"): c for c in (is_.get("checks") or []) if isinstance(c, dict)}
            s_lim = (checks.get("LOW_SHARPE") or {}).get("limit") or self._limits[0]
            f_lim = (checks.get("LOW_FITNESS") or {}).get("limit") or self._limits[1]
            score = score_of(is_.get("sharpe"), is_.get("fitness"), s_lim, f_lim)
            fails = [n for n, c in checks.items() if c.get("result") == "FAIL"]
            warnings = [n for n, c in checks.items() if c.get("result") == "WARNING"]
            selected = (alpha.get("selection") or {}).get("count") or alpha.get("selectedCount")
            verdict = "weak" if fails or (score or 0) < float(self.c("good_score", 2.0)) else "good"
            twin = None
            if not row["focus_id"] and is_.get("sharpe") is not None and is_.get("fitness") is not None:
                twin = self.conn.execute(
                    "SELECT cand_id, combo_id FROM super_candidates WHERE sel_id = ? AND cand_id != ? AND status = 'done' "
                    "AND settings_json = ? AND verdict != 'same_as' AND ABS(sharpe - ?) <= 0.011 AND ABS(fitness - ?) <= 0.011 "
                    "AND ABS(COALESCE(turnover, 0) - ?) <= 0.0006 ORDER BY cand_id LIMIT 1",
                    (row["sel_id"], row["cand_id"], row["settings_json"], is_["sharpe"], is_["fitness"],
                     is_.get("turnover") or 0.0)).fetchone()
            if twin:
                verdict = "same_result"
            self.conn.execute(
                "UPDATE super_candidates SET status = 'done', alpha_id = ?, sharpe = ?, fitness = ?, turnover = ?, returns = ?, "
                "drawdown = ?, margin = ?, test_sharpe = ?, selected = ?, score = ?, final_score = ?, fails = ?, warnings = ?, "
                "self_corr = ?, prod_corr = ?, verdict = ?, finished_at = ?, props_status = ? WHERE cand_id = ?",
                (alpha.get("id"), is_.get("sharpe"), is_.get("fitness"), is_.get("turnover"), is_.get("returns"),
                 is_.get("drawdown"), is_.get("margin"), (alpha.get("test") or {}).get("sharpe"),
                 selected if isinstance(selected, int) else None, score, score, ",".join(fails), ",".join(warnings),
                 is_.get("selfCorrelation"), is_.get("prodCorrelation"), verdict, now,
                 "pending" if self.c("properties", True) else None, row["cand_id"]))
            sel = self.conn.execute("SELECT * FROM super_selections WHERE sel_id = ?", (row["sel_id"],)).fetchone()
            if score is not None and (sel["best_score"] is None or score > sel["best_score"]):
                self.conn.execute("UPDATE super_selections SET best_score = ?, best_cand = ? WHERE sel_id = ?",
                                  (score, row["cand_id"], row["sel_id"]))
            if twin:                 # same selection, same settings, same numbers: the combo change made no difference
                self._same_result(row, twin)
                return
            if row["focus_id"]:      # a focus variant: its correlation is measured; the focus decides what is next
                self.conn.execute("UPDATE super_candidates SET corr_status = 'pending' WHERE cand_id = ?", (row["cand_id"],))
                return
            if verdict == "good":
                self.e.event("info", f"super lab: {alpha.get('id')} {row['region']} sharpe {is_.get('sharpe')} fitness "
                                     f"{is_.get('fitness')} turnover {is_.get('turnover')} ({sel['expression'][:80]})")
                self.refine(sel, row, score or 0.0)

    def _same_result(self, row: sqlite3.Row, twin: sqlite3.Row) -> None:
        """This combo gave the same result as an earlier combo on the same selection and settings. If the two
        are of one family, or it happened before on another selection, the combo is set aside as a twin."""
        self.conn.execute("UPDATE super_candidates SET error = ?, props_status = NULL WHERE cand_id = ?",
                          (f"same result as candidate {twin['cand_id']}: this combo weighs the alphas like combo "
                           f"{twin['combo_id']}", row["cand_id"]))
        if row["combo_id"] == twin["combo_id"]:
            return
        mine, other = (self.conn.execute("SELECT expression, twin_of FROM super_combos WHERE combo_id = ?", (c,)).fetchone()
                       for c in (row["combo_id"], twin["combo_id"]))
        before = self.conn.execute("SELECT COUNT(DISTINCT sel_id) FROM super_candidates WHERE combo_id = ? AND verdict = 'same_result' "
                                   "AND sel_id != ?", (row["combo_id"], row["sel_id"])).fetchone()[0]
        if mine is None or other is None or mine[1] is not None:
            return
        if combo_family(mine[0]) == combo_family(other[0]) or before >= 1:
            root = other[1] or twin["combo_id"]
            if root == row["combo_id"]:
                return
            self.conn.execute("UPDATE super_combos SET twin_of = ? WHERE combo_id = ?", (root, row["combo_id"]))
            dropped = self.conn.execute(
                "UPDATE super_candidates SET status = 'cancelled', error = 'its combo gives the same result as another combo' "
                "WHERE combo_id = ? AND status = 'queued' AND focus_id IS NULL", (row["combo_id"],)).rowcount
            self.e.event("info", f"super lab: combo {row['combo_id']} gives the same result as combo {root} and is set aside"
                                 + (f" ({dropped} queued simulations cancelled)" if dropped else ""))

    def refine(self, sel: sqlite3.Row, cand: sqlite3.Row, score: float) -> None:
        """A good result. Only a result that IMPROVES the selection's best earns more work: narrowed selections
        and number variants of the combo. Other weighting ideas (combo families not tried on this selection) and
        other neutralizations are tried either way, within the selection's budget."""
        median = self._region_median(sel["region"])
        if score < median and score < float(self.c("refine_score", 4.0)):
            return
        improved = sel["best_score"] is None or score > sel["best_score"] * float(self.c("improve_factor", 1.02))
        lineage, node = 0, sel["parent_id"]
        while node is not None and lineage < 10:
            lineage += 1
            node = (self.conn.execute("SELECT parent_id FROM super_selections WHERE sel_id = ?", (node,)).fetchone() or [None])[0]
        if improved and lineage < int(self.c("max_mutation_depth", 2)):
            self.mutate(sel, int(self.c("mutations_per_good", 2)))
        tried = self.conn.execute("SELECT c.combo_id, k.expression, c.settings_json FROM super_candidates c JOIN super_combos k "
                                  "USING (combo_id) WHERE c.sel_id = ? AND c.status != 'cancelled'", (sel["sel_id"],)).fetchall()
        settings = json.loads(cand["settings_json"])
        priority = float(sel["priority"]) + 0.5
        for combo_id in self.pick_combos(sel["region"], int(self.c("combo_trials", 2)), exclude={t[0] for t in tried},
                                         exclude_families={combo_family(t[1]) for t in tried}):
            self.enqueue(sel, combo_id, settings, "combo", priority)
        used = {json.loads(t[2]).get("neutralization") for t in tried}
        if self.allowed_neutralizations(sel["region"]):
            other = self.pick_neutralization(sel["region"], settings, avoid=used)
            if other.get("neutralization") not in used:
                self.enqueue(sel, cand["combo_id"], other, "refine", priority)
        else:
            for profile in (self._profiles.get((sel["region"], sel["delay"])) or [])[1:]:
                if profile.get("neutralization") not in used:
                    self.enqueue(sel, cand["combo_id"], profile, "refine", priority)
        if improved and self.c("combo_mutation", True):
            for combo_id in self.mutate_combo(cand["combo_id"])[: int(self.c("combo_mutation_trials", 1))]:
                self.enqueue(sel, combo_id, settings, "combo", priority)

    # -- properties: tag and descriptions, no LLM call -------------------------------------------

    def descriptions(self, cand_id: int) -> tuple[str, str]:
        row = self.conn.execute(
            "SELECT s.expression, s.rationale, s.region, s.delay, s.source, k.expression AS combo, k.rationale AS crat "
            "FROM super_candidates c JOIN super_selections s USING (sel_id) JOIN super_combos k USING (combo_id) "
            "WHERE c.cand_id = ?", (cand_id,)).fetchone()
        sel_desc = row["rationale"] if row["rationale"] and row["source"] in ("llm", "manual", "mutation") else None
        if not sel_desc or len(sel_desc) < DESC_MIN:
            sel_desc = describe_selection(row["expression"], row["region"], row["delay"])
        return sel_desc[:1000], describe_combo(row["combo"], row["crat"])

    def properties_step(self) -> int:
        if not self.c("properties", True) or self.e.clock() < self._props_off_until:
            return 0
        rows = self.conn.execute("SELECT cand_id, alpha_id FROM super_candidates WHERE props_status = 'pending' "
                                 "AND alpha_id IS NOT NULL ORDER BY finished_at LIMIT 1").fetchall()
        tags = [str(t) for t in (self.c("tags", None) or self.e.c("properties.tags", ["alpha_vault"]) or []) if str(t).strip()]
        done = 0
        for cand_id, alpha_id in rows:
            sel_desc, combo_desc = self.descriptions(cand_id)
            body: dict[str, Any] = {"selection": {"description": sel_desc}, "combo": {"description": combo_desc}}
            if tags:
                body["tags"] = tags
            try:
                self.client.request("PATCH", f"/alphas/{alpha_id}", json=body)
            except RetryExhaustedError:
                self._props_off_until = self.e.clock() + 300
                break
            except ApiError as exc:
                self.conn.execute("UPDATE super_candidates SET props_status = 'failed' WHERE cand_id = ?", (cand_id,))
                self.e.event("warning", f"super lab: could not set properties of {alpha_id}: {str(exc)[:160]}")
                self._props_off_until = self.e.clock() + 120
                break
            self.conn.execute("UPDATE super_candidates SET props_status = 'done' WHERE cand_id = ?", (cand_id,))
            self.conn.execute("UPDATE super_candidates SET verdict = 'good', fails = '' WHERE cand_id = ? "
                              "AND verdict = 'check_failed' AND fails LIKE '%DESCRIPTION%' AND fails NOT LIKE '%CORRELATION%'",
                              (cand_id,))
            done += 1
        return done

    # -- reporting -------------------------------------------------------------------------------

    def variety(self) -> dict[str, Any]:
        """Today's simulations: how many were really different."""
        rows = self.conn.execute(
            "SELECT c.sel_id, k.expression, c.sharpe, c.fitness, c.turnover, json_extract(c.settings_json, '$.neutralization'), "
            "c.verdict FROM super_candidates c JOIN super_combos k USING (combo_id) WHERE c.sim_day = ? AND c.status = 'done'",
            (self.e.today(),)).fetchall()
        return {"simulated": len(rows), "selections": len({r[0] for r in rows}),
                "combo_families": len({combo_family(r[1]) for r in rows}),
                "results": len({(r[0], r[2], r[3], r[4], r[5]) for r in rows if r[2] is not None}),
                "same_result": sum(1 for r in rows if r[6] in ("same_result", "same_as")),
                "neutralizations": dict(Counter(r[5] for r in rows))}

    def summary(self) -> dict[str, Any]:
        return {"state": self.state, "desired": self.desired(), "active": len(self.pool.active), "pool": self.alpha_pool(),
                "sims_today": self.sims_today(), "cap": int(self.c("max_sims_per_day", 400)),
                "targets": [f"{r}:{d}" for r, d in self._targets], "problem": self.last_problem,
                "variety": self.variety(), "neutralizations": [str(n).upper() for n in (self.c("neutralizations", []) or [])],
                "focus": (lambda f: {"id": f["focus_id"], "round": f["round"], "phase": f["phase"]} if f else None)(
                    self.focus.active())}
