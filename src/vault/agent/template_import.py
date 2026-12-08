"""Turn the expressions collected from the community posts into templates the nugget lane can fill.

Source: `notes/airs_template_catalog.md` (431 expressions from the 111 posts of the AIRS template thread).
Each expression is an author's alpha or template with its own placeholders ({x}, {base_field}, DATAFIELD,
or a concrete field id). The importer rewrites it into the library's form:

    {N}  the data input (a nugget built by the lane from fields I have)      {M}  a second, different input
    {g}  a group valid in the region                                         {d} {d2}  lookback windows

and keeps it only if it is a real template: one or two data inputs, at least two operators, every operator
one I have, and the argument counts accepted by the same signature check the agent uses before simulating.
Cleaning the author applied directly to the input (ts_backfill, a vec_* operator) is dropped, because the
lane cleans every field itself. Nothing here is simulated: an imported template earns its place in the lane
by its results, and one that keeps failing on BRAIN is switched off there.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import yaml

from vault.agent.platform_rules import SUPPORT_FIELDS, SignatureBook
from vault.analysis.expr import parse
from vault.config import PROJECT_ROOT

CATALOG = PROJECT_ROOT / "notes" / "airs_template_catalog.md"
CURATED = PROJECT_ROOT / "knowledge" / "templates.yaml"
OUTPUT = PROJECT_ROOT / "knowledge" / "templates_posts.yaml"

PRICE = {"close", "open", "high", "low", "volume", "vwap", "returns", "cap", "adv20"}     # in every region: kept as written
GROUPS = {"subindustry", "industry", "sector", "market", "country", "exchange", "currency"}
_WINDOW = re.compile(r"day|window|lookback|look_back|period|horizon|lag|len|^lb\d*$|^[bdntwrp]\d*$", re.IGNORECASE)
_GROUP = re.compile(r"group|peer|^g\d*$|^grp", re.IGNORECASE)
_CONST = re.compile(r"weight|hump|thresh|coef|factor|lambda|alpha$|^[fhkc]\d*$|std|scale|limit|power|exp", re.IGNORECASE)
# value for a constant placeholder, by the argument it is given to (else 1)
_CONST_VALUE = {"hump": "0.01", "factor": "0.5", "std": "4", "rate": "0", "lower": "0.01", "upper": "0.99"}
_PLACE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}|<([A-Za-z_][A-Za-z0-9_]*)>")
_ASSIGN = re.compile(r"(?<![=!<>])=(?!=)")
SAMPLE = {"N": "close", "M": "volume", "g": "industry", "d": "20", "d2": "5"}
WINDOWS = {"d": [20, 60, 120, 250], "d2": [5, 20, 60]}


def entries(catalog: Path = CATALOG) -> list[tuple[int, str, str]]:
    """(number, author line, expression text) for every numbered entry of the catalogue."""
    out, author = [], ""
    for line in catalog.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            author = line[4:].strip()
        match = re.match(r"^(\d+)\.\s+`(.*)`\s*$", line)
        if match:
            out.append((int(match.group(1)), author, match.group(2).strip()))
    return out


def shape(expression: str) -> str:
    return re.sub(r"(?<![\w.])\d+(?:\.\d+)?", "N", "".join(expression.split()))


def fill(expr: str, values: dict[str, Any]) -> str:
    return re.sub(r"\{([A-Za-z0-9_]+)\}", lambda m: str(values.get(m.group(1), m.group(0))), expr)


def split_top(code: str) -> list[str]:
    """A catalogue line can hold several expressions written one after another: cut where a complete
    expression is followed by the start of the next one with nothing but a space between them."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(code):
        ch = code[i]
        depth += ch == "("
        depth -= ch == ")"
        if ch == ")" and depth == 0:
            rest = code[i + 1:]
            gap = len(rest) - len(rest.lstrip(" "))
            if gap and re.match(r"-?[A-Za-z_{]", rest[gap:]) and not re.match(r"(?:and|or)\b", rest[gap:]):
                parts.append(code[start:i + 1])
                start = i + 1 + gap
        i += 1
    parts.append(code[start:])
    return [p.strip() for p in parts if p.strip()]


def _places(code: str, token: str) -> list[tuple[str | None, int, bool]]:
    """Where a name stands: (operator it is an argument of, argument number, is it the last positional one)."""
    out = []
    for m in re.finditer(rf"(?<![\w.]){re.escape(token)}(?![\w(])", code):
        depth, index, grouping, op = 0, 0, 0, None
        for i in range(m.start() - 1, -1, -1):
            ch = code[i]
            if ch == ")":
                depth += 1
            elif ch == "(":
                if depth:
                    depth -= 1
                    continue
                before = re.search(r"([A-Za-z_]\w*)\s*$", code[:i])
                if before:
                    op = before.group(1)
                    break
                grouping += 1                       # a plain bracket: keep looking outward
            elif ch == "," and depth == 0 and not grouping:
                index += 1
            elif ch == ";" and depth == 0:
                break
        last, depth = True, 0
        for j in range(m.end(), len(code)):
            ch = code[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth:
                    depth -= 1
                elif grouping:
                    grouping -= 1
                else:
                    break
            elif ch == "," and depth == 0 and not grouping:
                last = bool(re.match(r"\s*[A-Za-z_]\w*\s*=(?!=)", code[j + 1:]))     # only named arguments follow
                break
        out.append((op, index, last))
    return out


def _role(code: str, token: str, name: str) -> str:
    """field | window | group | const, from where the name stands; its spelling decides only outside any call."""
    placeholder = token.startswith("PH_")
    if name.lower() in GROUPS or (placeholder and _GROUP.search(name)):
        return "group"
    if re.search(rf"[A-Za-z_]\w*\s*=\s*{re.escape(token)}(?!\w)", code):        # given as  name=PLACEHOLDER
        return "const"
    roles = set()
    for op, index, last in _places(code, token):
        if op is None:
            roles.add("const" if placeholder and _CONST.search(name) else
                      "window" if placeholder and _WINDOW.search(name) else "field")
        elif index == 0:
            roles.add("field")
        elif op in ("power", "signed_power"):
            roles.add("const")
        elif op.startswith("group_"):
            roles.add("group" if index == 1 else "window")
        elif op.startswith(("ts_", "kth_", "days_", "last_diff")) and last:
            roles.add("window")
        else:
            roles.add("field")
    return next((r for r in ("field", "window", "group", "const") if r in roles), "field")


def convert(text: str, known_ops: set[str], book: SignatureBook) -> tuple[dict[str, Any] | None, str]:
    """(template, '') or (None, why it was left out)."""
    code = text.strip().rstrip(";").strip()
    if not code or code.count("(") != code.count(")") or code.count("(") == 0:
        return None, "not one complete expression"
    if re.search(r"[#:→]|\b(?:swap|where|e\.g|template)\b", code, re.IGNORECASE):
        return None, "text, not an expression"
    statements = [x.strip() for x in code.split(";") if x.strip()]
    if any(not re.match(r"[A-Za-z_]\w*\s*=(?!=)", x) for x in statements[:-1]) or re.match(r"[A-Za-z_]\w*\s*=(?!=)", statements[-1]):
        return None, "several statements that are not a script"
    code = "; ".join(statements)
    code = _PLACE.sub(lambda m: f"PH_{m.group(1) or m.group(2)}", code)
    parsed = parse(code)
    if parsed.errors:
        return None, "does not parse"
    missing = set(parsed.operators) - known_ops
    if missing:
        return None, f"operator not available: {', '.join(sorted(missing))}"
    fields, windows, groups, consts = [], [], [], []
    tokens = set(parsed.fields) | set(re.findall(r"PH_\w+", code))
    if any(re.search(rf"{re.escape(t)}\s*\(", code) for t in tokens if t.startswith("PH_")):
        return None, "the operator itself is a placeholder"
    for token in sorted(tokens, key=code.index):
        name = token[3:] if token.startswith("PH_") else token
        if not token.startswith("PH_") and name.lower() in PRICE:
            continue
        {"group": groups, "const": consts, "window": windows, "field": fields}[_role(code, token, name)].append(token)
    if not 1 <= len(fields) <= 2:
        return None, "no data input" if not fields else "more than two data inputs"
    swaps = {fields[0]: "{N}"} | ({fields[1]: "{M}"} if len(fields) == 2 else {})
    # the first group becomes {g}; a second one stays as written (a placeholder becomes sector)
    swaps |= {g: "{g}" if i == 0 else (g if not g.startswith("PH_") else "sector") for i, g in enumerate(groups)}
    swaps |= {w: "{d}" if i != 1 else "{d2}" for i, w in enumerate(windows)}
    for c in consts:
        argument = re.search(rf"([A-Za-z_]\w*)\s*=\s*{re.escape(c)}(?!\w)", code)
        exponent = any(op in ("power", "signed_power") for op, _, _ in _places(code, c))
        swaps[c] = _CONST_VALUE.get(argument.group(1).lower(), "1") if argument else "2" if exponent else (
            "0.01" if re.search("hump|^h$", c[3:], re.IGNORECASE) else "0.5" if re.search("factor|^f$", c[3:], re.IGNORECASE) else "1")
    expr = code
    for token in sorted(swaps, key=len, reverse=True):
        expr = re.sub(rf"(?<![\w.]){re.escape(token)}(?![\w(])", swaps[token], expr)
    for slot in ("{N}", "{M}"):                      # the lane cleans the input itself
        for _ in range(3):
            expr = re.sub(rf"vec_[a-z_]+\(\s*{re.escape(slot)}\s*\)", slot, expr)
            expr = re.sub(rf"ts_backfill\(\s*{re.escape(slot)}\s*,\s*[^(),]+\)", slot, expr)
            expr = re.sub(rf"pasteurize\(\s*{re.escape(slot)}\s*\)", slot, expr)
    expr = " ".join(expr.split())
    if "{d2}" in expr and "{d}" not in expr:           # the first window went away with the author's own cleaning
        expr = expr.replace("{d2}", "{d}")
    if "PH_" in expr or "{N}" not in expr or ("{M}" in swaps.values() and "{M}" not in expr):
        return None, "placeholder not resolved"
    sample = fill(expr, SAMPLE)
    check = parse(sample)
    ops = sum(check.operators.values())
    if check.errors or set(check.operators) - known_ops:
        return None, "does not parse after rewriting"
    if not 2 <= ops <= 9 or len(expr) > 360:
        return None, "one operator only" if ops < 2 else "too long for a template"
    problem = book.error(sample, SUPPORT_FIELDS)
    if problem:
        return None, f"signature: {problem}"
    order = list(dict.fromkeys(re.findall(r"([a-z_][a-z0-9_]*)\s*\(", expr)))
    item: dict[str, Any] = {"family": "p:" + "+".join(order[:2]), "expr": expr}
    for slot, options in WINDOWS.items():
        if "{" + slot + "}" in expr:
            item[slot] = options
    item["blend"] = "{M}" in expr
    return item, ""


def import_catalog(conn: sqlite3.Connection, catalog: Path = CATALOG, output: Path = OUTPUT, curated: Path = CURATED) -> dict[str, Any]:
    known_ops = {r[0] for r in conn.execute("SELECT name FROM operators")}
    book = SignatureBook(conn)
    seen: set[str] = set()
    try:
        own = yaml.safe_load(curated.read_text(encoding="utf-8")) or {}
        for item in (own.get("templates") or []) + (own.get("blends") or []):
            values = {**SAMPLE, **{k: str(v[0]) for k, v in item.items() if k in ("d", "d2") and v}}
            seen.add(shape(fill(item["expr"], values)))
    except (OSError, yaml.YAMLError):
        pass
    templates, blends, left_out = [], [], {}
    found = entries(catalog)
    expressions = 0
    for number, author, text in found:
        pieces = split_top(text.strip().rstrip(";").strip()) if ";" not in text.strip().rstrip(";") else [text]
        for k, piece in enumerate(pieces):
            expressions += 1
            item, why = convert(piece, known_ops, book)
            if item is None:
                left_out[why.split(":")[0]] = left_out.get(why.split(":")[0], 0) + 1
                continue
            key = shape(fill(item["expr"], SAMPLE))
            if key in seen:
                left_out["same as a template already there"] = left_out.get("same as a template already there", 0) + 1
                continue
            seen.add(key)
            blend = item.pop("blend")
            suffix = "abcdefghijklmnopqrstuvwxyz"[k % 26] if len(pieces) > 1 else ""
            entry = {"id": f"p{number}{suffix}", **item, "source": f"{author[:70]} (catalogue #{number})"}
            (blends if blend else templates).append(entry)
    header = (f"# Templates imported from the community posts by `vault templates import` (do not edit by hand).\n"
              f"# Source: notes/airs_template_catalog.md, {len(found)} entries ({expressions} expressions) from the 111 posts of the "
              f"AIRS template thread.\n"
              f"# Kept: {len(templates)} templates and {len(blends)} two-input blends. Left out: "
              + "; ".join(f"{n} {why}" for why, n in sorted(left_out.items(), key=lambda kv: -kv[1])) + ".\n"
              "# {N} / {M} = data inputs built by the nugget lane, {g} = a group, {d} / {d2} = windows.\n"
              "# Author results are claims. A template is judged by its own simulations; one that keeps failing is switched off.\n\n")
    body = yaml.safe_dump({"templates": templates, "blends": blends}, sort_keys=False, width=240, allow_unicode=True)
    output.write_text(header + body, encoding="utf-8", newline="\n")
    return {"read": len(found), "expressions": expressions, "templates": len(templates), "blends": len(blends), "left_out": left_out, "file": str(output)}
