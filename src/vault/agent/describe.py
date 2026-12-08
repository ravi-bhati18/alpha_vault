"""Alpha descriptions in the Power Pool template, written without an LLM call.

    Idea: ...
    Rationale for data used: ...
    Rationale for operators used: ...

Everything comes from what the agent already has: the hypothesis the LLM wrote when it planned
the research (title, mechanism, what each field measures, why each expression), the field and
dataset descriptions from the catalog, your own track record for a style pattern, and a fixed
phrase per operator. The Learn page on Power Pool asks for at least 100 characters in this template.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from vault.agent.platform_rules import calls
from vault.analysis.expr import parse

MAX_LEN = 1500
MIN_LEN = 100

# What each operator does in an alpha, in plain words. {d} = window, {g} = group.
OPERATOR_PURPOSE = {
    "rank": "cross-sectional rank, so only the ordering across stocks matters and outliers cannot dominate",
    "group_rank": "ranks within each {g}, so stocks are compared with their peers instead of across sectors",
    "zscore": "cross-sectional z-score to put the values on a common scale",
    "group_zscore": "z-score within each {g} to compare peers on a common scale",
    "group_neutralize": "removes the {g} average so the alpha bets on differences within peers, not on {g}s",
    "group_mean": "the {g} average of the input, used as the peer benchmark",
    "group_scale": "scales the input within each {g}",
    "group_normalize": "normalizes the input within each {g}",
    "group_backfill": "fills missing values from the {g} so sparse data covers more stocks",
    "ts_backfill": "fills missing values with the last known value (up to {d} days) so sparse data covers more stocks",
    "ts_rank": "where today's value sits within its own {d}-day history",
    "ts_zscore": "how unusual today's value is versus its own {d}-day history",
    "ts_mean": "averages the input over {d} days to smooth noise",
    "ts_sum": "sums the input over {d} days",
    "ts_delta": "change over {d} days, so the alpha reacts to the update rather than the level",
    "ts_av_diff": "distance of today's value from its {d}-day average",
    "ts_delay": "the value {d} days ago",
    "ts_std_dev": "volatility of the input over {d} days",
    "ts_ir": "mean over volatility of the input over {d} days (a stability measure)",
    "ts_corr": "rolling {d}-day correlation between the two inputs",
    "ts_covariance": "rolling {d}-day covariance between the two inputs",
    "ts_regression": "rolling {d}-day regression of one input on the other",
    "ts_decay_linear": "linearly weighted average over {d} days to lower turnover",
    "ts_decay_exp_window": "exponentially weighted average over {d} days to lower turnover",
    "ts_quantile": "maps the {d}-day history onto a fixed distribution to tame skew and outliers",
    "quantile": "maps the cross-section onto a fixed distribution to tame skew and outliers",
    "ts_max": "highest value over {d} days",
    "ts_min": "lowest value over {d} days",
    "ts_arg_max": "days since the {d}-day high",
    "ts_arg_min": "days since the {d}-day low",
    "ts_skewness": "skewness of the input over {d} days",
    "ts_kurtosis": "kurtosis of the input over {d} days",
    "ts_entropy": "entropy of the input over {d} days",
    "ts_count_nans": "how often the data was missing over {d} days",
    "ts_scale": "scales the input to its {d}-day range",
    "ts_product": "product of the input over {d} days",
    "ts_returns": "return of the input over {d} days",
    "ts_median": "median of the input over {d} days",
    "ts_target_tvr_decay": "decays the signal toward a target turnover",
    "ts_step": "a day counter",
    "ts_vector_neut": "removes the part explained by the second input over {d} days",
    "vec_avg": "averages the vector field into one value per stock and day",
    "vec_sum": "sums the vector field into one value per stock and day",
    "vec_max": "largest element of the vector field per stock and day",
    "vec_min": "smallest element of the vector field per stock and day",
    "vec_count": "number of elements of the vector field (how much is reported)",
    "vec_stddev": "dispersion of the vector field per stock and day",
    "vec_range": "range of the vector field per stock and day",
    "vec_norm": "sum of absolute values of the vector field",
    "winsorize": "caps extreme values",
    "truncate": "caps the weight of any single stock",
    "normalize": "removes the cross-sectional mean",
    "scale": "scales weights to a fixed book size",
    "densify": "compacts sparse group ids",
    "pasteurize": "drops values outside the universe",
    "divide": "a ratio, so the field is compared on a size-adjusted basis",
    "multiply": "combines the inputs multiplicatively",
    "subtract": "difference between the inputs",
    "add": "sum of the inputs",
    "reverse": "flips the sign, because the expected relation with returns is negative",
    "abs": "magnitude only",
    "sign": "direction only",
    "log": "log transform to compress large values",
    "s_log_1p": "signed log transform to compress large values while keeping the sign",
    "signed_power": "signed power transform to change the weight of extremes",
    "power": "power transform",
    "sqrt": "square root to compress large values",
    "tanh": "squashes extremes smoothly",
    "sigmoid": "squashes extremes smoothly",
    "inverse": "inverse of the input",
    "max": "the larger of the inputs",
    "min": "the smaller of the inputs",
    "if_else": "chooses between two signals depending on a condition",
    "trade_when": "trades only when the condition holds and keeps the position otherwise, to cut turnover",
    "hump": "ignores small changes in the signal to cut turnover",
    "jump_decay": "damps sudden jumps in the input",
    "days_from_last_change": "days since the value last changed (freshness of the data)",
    "last_diff_value": "the last different value in {d} days",
    "kth_element": "the k-th value in the last {d} days",
    "bucket": "groups stocks into buckets of the input",
    "is_nan": "flags missing data",
    "regression_neut": "removes the part explained by the second input",
    "vector_neut": "removes the part explained by the second input",
    "clamp": "limits the input to a range",
    "tail": "keeps only the tails of the input",
    "left_tail": "keeps only the low tail of the input",
    "right_tail": "keeps only the high tail of the input",
}
_GROUPS = ("subindustry", "industry", "sector", "market", "country", "exchange", "currency")


def _short(text: Any, limit: int) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip().rstrip(".")
    return s if len(s) <= limit else s[: limit - 1].rsplit(" ", 1)[0] + "…"


def operator_lines(expression: str) -> list[str]:
    """One phrase per distinct operator, with its windows and group filled in."""
    order: list[str] = []
    windows: dict[str, list[str]] = {}
    group_of: dict[str, str] = {}
    for call in calls(expression):
        if call.op not in windows:
            order.append(call.op)
            windows[call.op] = []
        w = next((a.strip() for a in call.positional[1:] if re.fullmatch(r"\d+(\.\d+)?", a.strip())), None)
        if w and w not in windows[call.op]:
            windows[call.op].append(w)
        g = next((a.strip() for a in call.positional if a.strip() in _GROUPS), None)
        if g:
            group_of.setdefault(call.op, g)
    out = []
    for op in order:
        phrase = OPERATOR_PURPOSE.get(op)
        if phrase is None:
            out.append(f"{op}()")
            continue
        ws = windows[op]
        window = " and ".join(ws) if ws else "d"
        out.append(f"{op}(): " + phrase.replace("{d}", window).replace("{g}", group_of.get(op, "group")))
    if re.match(r"^\s*-", expression) and "reverse" not in windows:
        out.append("leading minus: the expected relation with returns is negative")
    return out


def _negative(expression: str, sign: int | None) -> bool:
    if sign is not None:
        return sign == -1
    return bool(re.match(r"^\s*(-|reverse\(|(?:rank|zscore|scale|ts_decay_linear)\(\s*-)", expression))


def _direction(expression: str, sign: int | None) -> str:
    return "lower" if _negative(expression, sign) else "higher"


def _generic_idea(expression: str, field_text: str, sign: int | None = None) -> str:
    ops = set(parse(expression).operators)
    compare = "within their industry" if any(o.startswith("group_") for o in ops) else "across the universe"
    history = {"ts_zscore", "ts_rank", "ts_av_diff", "ts_quantile", "ts_scale", "ts_min", "ts_max"}
    if ops & history or ({"subtract", "ts_mean"} <= ops):
        level = "low" if _negative(expression, sign) else "high"
        what = f"stocks whose {field_text} is unusually {level} relative to their own history"
    elif ops & {"ts_delta", "ts_returns"}:
        what = f"stocks with a recent {'drop' if _direction(expression, sign) == 'lower' else 'rise'} in {field_text}"
    else:
        what = f"stocks with {_direction(expression, sign)} {field_text}"
    return f"{what[0].upper()}{what[1:]} {compare} should earn higher subsequent returns"


class Describer:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def _field(self, field_id: str, region: str, delay: int, universe: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT f.field_id, f.type, f.description, f.coverage, f.dataset_id, d.name FROM datafields f "
            "LEFT JOIN datasets d ON d.dataset_id = f.dataset_id AND d.region = f.region AND d.delay = f.delay "
            "AND d.universe = f.universe WHERE f.field_id = ? AND f.region = ? AND f.delay = ? AND f.universe = ? LIMIT 1",
            (field_id, region, delay, universe)).fetchone()
        return dict(row) if row else None

    def build(self, expression: str, *, region: str, delay: int, universe: str, stage: str,
              hyp_id: int | None = None, why: str | None = None, pattern: str | None = None,
              theme: str | None = None, parent_expression: str | None = None) -> str:
        parsed = parse(expression)
        fields = [f for f in parsed.fields if f not in _GROUPS]
        infos = {f: self._field(f, region, delay, universe) for f in fields}
        infos = {f: i for f, i in infos.items() if i}
        hyp = None
        if hyp_id is not None:
            r = self.conn.execute("SELECT title, mechanism, fields_json, expected_sign FROM hypotheses WHERE hyp_id = ?",
                                  (hyp_id,)).fetchone()
            hyp = dict(r) if r else None
        measures: dict[str, str] = {}
        if hyp and hyp.get("fields_json"):
            try:
                for card in json.loads(hyp["fields_json"]) or []:
                    if card.get("field_id") and card.get("measures"):
                        measures[card["field_id"]] = card["measures"]
            except ValueError:
                pass
        main = next(iter(infos.values()), None)
        main_text = _short(measures.get(main["field_id"]) or main.get("description") or main["field_id"], 90) if main else "the data"

        # Idea
        if hyp:
            idea = _short(hyp.get("title"), 160)
            mech = _short(hyp.get("mechanism"), 420)
            idea = f"{idea}. {mech}" if mech and mech.lower() not in idea.lower() else idea
        else:
            idea = _generic_idea(expression, main_text.lower())
        if stage == "nugget" and why:
            idea = f"Tests whether {why} orders future returns across stocks"
        if stage == "expand":
            idea += ". Same idea re-tested on a sibling field of the dataset"
        if theme:
            idea += f". Built for the {theme}"

        # Data rationale
        data_parts = []
        for f, info in infos.items():
            what = measures.get(f) or info.get("description") or ""
            src = f" from {info['name']}" if info.get("name") else ""
            kind = " (vector field)" if info.get("type") == "VECTOR" else ""
            data_parts.append(f"{f}{src}{kind}: {_short(what, 160)}" if what else f"{f}{src}{kind}")
        if stage == "style" and pattern:
            stats = self.conn.execute("SELECT n, good, hit FROM style_patterns WHERE template = ?", (pattern,)).fetchone()
            if stats and stats["n"]:
                data_parts.append(f"the same transformation worked in my own research ({stats['good']} of "
                                  f"{stats['n']} alphas reached my bar), applied here to a field new to my submitted book")
        if why and hyp:
            data_parts.append(_short(why, 240))
        data = "; ".join(data_parts) or "see expression"

        # Operator rationale
        ops = "; ".join(operator_lines(expression)) or "plain field"

        text = f"Idea: {idea}.\nRationale for data used: {data}.\nRationale for operators used: {ops}."
        text = re.sub(r"\.\.+", ".", text)
        if len(text) < MIN_LEN:
            text += f"\nExpression: {expression}"
        return text[:MAX_LEN]
