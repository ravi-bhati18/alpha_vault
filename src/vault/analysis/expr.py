"""Fast-expression parser: which operators, data fields and parameters an alpha uses.

Token based rather than a full grammar, so a syntax quirk never loses the whole expression.
Handles what appears in real alphas: /* */ and # comments, `;`-separated statements with
local variables, ternary `? :`, comparisons, `&&` / `||`, keyword arguments (`std=3.5`,
`range="0,1,0.15"`), negative literals and dotted names (`stats.returns`).

An identifier counts as a data-field *candidate* when it is not called, not a keyword-argument
name, not a local variable and not a constant. Whether it really is a data field is decided
later by matching against the datafields table.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<num>\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)
  | (?P<str>"[^"]*"|'[^']*')
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)
  | (?P<op>&&|\|\||<=|>=|==|!=|[-+*/^<>=!?:,;()%])
  | (?P<other>.)
    """,
    re.VERBOSE,
)
COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*|#[^\n]*", re.DOTALL)
CONSTANTS = {"true", "false", "nan", "inf"}
INFIX = {"+", "-", "*", "/", "^", "%", "<", ">", "<=", ">=", "==", "!=", "&&", "||", "!", "?"}
VALUE_BEFORE = {None, "(", ",", "=", "?", ":", ";"} | INFIX  # a '-' after these starts a negative literal


@dataclass
class Parsed:
    operators: Counter = field(default_factory=Counter)   # call name -> uses
    infix: Counter = field(default_factory=Counter)       # symbol -> uses
    fields: Counter = field(default_factory=Counter)      # data-field candidate -> uses
    params: Counter = field(default_factory=Counter)      # (operator, arg, value) -> uses
    variables: set[str] = field(default_factory=set)
    statements: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class _Frame:
    op: str
    arg: int = 0
    kw: str | None = None

    def slot(self) -> str:
        return self.kw if self.kw is not None else str(self.arg)


def tokenize(code: str) -> list[tuple[str, str]]:
    code = COMMENTS.sub(" ", code)
    tokens = []
    for m in TOKEN.finditer(code):
        kind = m.lastgroup
        if kind == "ws":
            continue
        tokens.append((kind, m.group()))
    return tokens


def parse(code: str | None) -> Parsed:
    out = Parsed()
    if not code:
        return out
    tokens = tokenize(code)
    out.variables = _assigned_names(tokens)
    out.statements = 1 + sum(1 for i, (k, v) in enumerate(tokens) if v == ";" and i < len(tokens) - 1)

    stack: list[_Frame] = []
    statement_start = True
    prev: str | None = None
    pending_call: str | None = None
    i = 0
    while i < len(tokens):
        kind, value = tokens[i]
        nxt = tokens[i + 1][1] if i + 1 < len(tokens) else None
        top = stack[-1] if stack else None

        if kind == "other":
            out.errors.append(f"unexpected character {value!r}")
        elif kind == "ident":
            base = value.split(".")[0]
            if nxt == "(":
                out.operators[value] += 1
                pending_call = value
            elif nxt == "=" and stack:
                top.kw = value                       # keyword-argument name
            elif nxt == "=" and statement_start:
                pass                                 # local assignment target
            elif value.lower() in CONSTANTS:
                if top:
                    out.params[(top.op, top.slot(), value.lower())] += 1
            elif prev == "=" and top and top.kw is not None:
                out.params[(top.op, top.kw, value)] += 1  # enum keyword value, e.g. driver=gaussian
            elif base not in out.variables:
                out.fields[value] += 1
        elif kind in ("num", "str"):
            literal = value.strip("\"'") if kind == "str" else value
            if top:
                out.params[(top.op, top.slot(), literal)] += 1
        elif value == "-" and prev in VALUE_BEFORE and i + 1 < len(tokens) and tokens[i + 1][0] == "num":
            if top:
                out.params[(top.op, top.slot(), "-" + tokens[i + 1][1])] += 1
            i += 1
            value = "num"
        elif value == "(":
            if pending_call:
                stack.append(_Frame(pending_call))
            else:                                    # grouping parentheses keep the caller's slot
                stack.append(_Frame(top.op, top.arg, top.kw) if top else _Frame(""))
            pending_call = None
        elif value == ")":
            if stack:
                stack.pop()
            else:
                out.errors.append("unbalanced ')'")
        elif value == ",":
            if top:
                top.arg += 1
                top.kw = None
        elif value == ";":
            if stack:
                out.errors.append("';' inside parentheses")
                stack.clear()
        elif value in INFIX:
            out.infix[value] += 1

        statement_start = value == ";"
        prev = value if kind == "op" else kind
        i += 1

    if stack:
        out.errors.append(f"{len(stack)} unclosed '('")
    return out


def _assigned_names(tokens: list[tuple[str, str]]) -> set[str]:
    names = set()
    start = True
    depth = 0
    for i, (kind, value) in enumerate(tokens):
        if value == "(":
            depth += 1
        elif value == ")":
            depth = max(depth - 1, 0)
        if start and depth == 0 and kind == "ident" and i + 1 < len(tokens) and tokens[i + 1][1] == "=":
            names.add(value)
        start = value == ";"
    return names
