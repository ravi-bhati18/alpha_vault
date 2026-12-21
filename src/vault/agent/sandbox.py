"""The sandbox of code mode: a small interpreter for the programs a model writes (docs/codemode.md).

A program is parsed with `ast` and walked node by node. Nothing is ever handed to `exec` or `eval`, so the
program can only do what this file implements: arithmetic, strings, lists, dicts and sets, loops, functions,
and calls to the tools it was given. There is no import, no file, no network, no attribute that starts with an
underscore, and no way to reach a Python object the sandbox did not create or a tool did not return as plain
data.

Three budgets end a program that runs away: steps, seconds, and the size of what it builds. A program cannot
catch a used-up budget. Python cannot stop a built-in call that is already running, so no built-in is handed to
a program as it is: every one is a function of this file that first looks at what it was given (how many items,
how deeply nested, how much there is to compare or to print) and refuses what would take long.

The language is the part of Python a research script needs. What is left out is left out on purpose.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import operator
import statistics
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Iterator


class SandboxError(Exception):
    """An error the program may read and catch (a wrong call, a missing key, a tool that refused)."""


class Limit(Exception):
    """A budget was used up. The program cannot catch it."""


class _Signal(Exception):
    pass


class _Break(_Signal):
    pass


class _Continue(_Signal):
    pass


class _Return(_Signal):
    def __init__(self, value: Any):
        self.value = value


class Namespace:
    """`math.sqrt`, `stats.mean`: a fixed set of functions under one name."""

    def __init__(self, name: str, members: dict[str, Any]):
        self._name, self._members = name, members

    def __repr__(self) -> str:
        return f"<{self._name}: {', '.join(sorted(self._members))}>"


class Host:
    """A built-in or a tool as the program sees it: a name, and a call that goes through the sandbox's checks."""

    __slots__ = ("name", "kind", "call")

    def __init__(self, name: str, call: Callable[..., Any], kind: str = "built-in"):
        self.name, self.kind, self.call = name, kind, call

    def __repr__(self) -> str:
        return f"<{self.kind} {self.name}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)


class Method:
    """`rows.append`, `text.split`: a method of a value. It is checked when it is called."""

    __slots__ = ("box", "owner", "name")

    def __init__(self, box: "Sandbox", owner: Any, name: str):
        self.box, self.owner, self.name = box, owner, name

    def __repr__(self) -> str:
        return f"<method {self.name}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.box.method(self.owner, self.name, list(args), kwargs)


class Func:
    """A function the program defined."""

    def __init__(self, box: "Sandbox", node: ast.FunctionDef | ast.Lambda, scope: "Scope", source: str, defaults: list[Any]):
        self.box, self.node, self.scope, self.source, self.defaults = box, node, scope, source, defaults
        self.origin = box.source            # the whole text this function was read from (a program, or a kept tool)
        self.name = getattr(node, "name", "lambda")
        self.doc = ast.get_docstring(node) if isinstance(node, ast.FunctionDef) else None

    def __repr__(self) -> str:
        return f"<function {self.name}>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.box.call_func(self, list(args), kwargs)


class Scope:
    def __init__(self, parent: "Scope | None" = None, vars_: dict[str, Any] | None = None):
        self.parent, self.vars = parent, vars_ if vars_ is not None else {}

    def get(self, name: str) -> Any:
        scope: Scope | None = self
        while scope is not None:
            if name in scope.vars:
                return scope.vars[name]
            scope = scope.parent
        raise SandboxError(f"name '{name}' is not defined")


STR_METHODS = {"lower", "upper", "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "startswith", "endswith",
               "find", "rfind", "index", "count", "isdigit", "isalpha", "isalnum", "isupper", "islower", "title",
               "capitalize", "replace", "join"}
METHODS: dict[type, set[str]] = {
    str: STR_METHODS,
    list: {"append", "extend", "insert", "pop", "remove", "index", "count", "sort", "reverse", "copy", "clear"},
    tuple: {"index", "count"},
    dict: {"get", "keys", "values", "items", "setdefault", "update", "pop", "copy", "clear"},
    set: {"add", "discard", "remove", "union", "intersection", "difference", "update", "issubset", "issuperset",
          "copy", "pop", "clear"},
}
METHODS[Counter] = METHODS[dict] | {"most_common"}
METHODS[defaultdict] = METHODS[dict]
ONE_KEY = {"get", "pop", "setdefault", "add", "discard", "remove"}      # methods whose first argument is one key

BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.BitAnd: operator.and_,
       ast.BitOr: operator.or_, ast.BitXor: operator.xor}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
       ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
       ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
PLAIN = (type(None), bool, int, float, str)
SCALARS = {type(None), bool, int, float, str}
NUMBERS = {bool, int, float}
CONTAINERS = (list, tuple, dict, set)       # a Counter and a defaultdict are dicts
ERRORS = {"Exception": SandboxError, "ValueError": SandboxError, "KeyError": SandboxError, "TypeError": SandboxError,
          "IndexError": SandboxError, "ZeroDivisionError": SandboxError, "RuntimeError": SandboxError}
MAX_TEXT = 400_000          # characters of one string
MAX_ITEMS = 200_000         # items of one list, dict or set
MAX_BITS = 20_000           # size of one whole number
KEY_BITS = 60               # a whole number used as a key: above 2**61 Python gives many numbers the same hash
CELLS = 2_000_000           # what one comparison or one key may walk (every item, as often as it is reached)
SORT = 40_000_000           # the same for a sort or a search: weight times the number of comparisons
DEPTH = 40                  # nesting of lists, tuples, dicts and sets in each other
CALLS = 40                  # functions of the program calling each other


def plain(value: Any, depth: int = 0) -> Any:
    """A tool's answer as plain data: nothing of the host's own objects reaches the program."""
    if isinstance(value, PLAIN):
        return value[:MAX_TEXT] if isinstance(value, str) else value
    if depth > 8:
        return str(value)[:200]
    if isinstance(value, dict):
        return {(k if isinstance(k, PLAIN) else str(k)): plain(v, depth + 1) for k, v in list(value.items())[:MAX_ITEMS]}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v, depth + 1) for v in list(value)[:MAX_ITEMS]]
    return str(value)[:2000]


def clean(text: str) -> str:
    """Text that can be stored and sent: a lone surrogate (half of a character) becomes a question mark."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")


def kind(value: Any) -> str:
    return {Func: "function", Host: "built-in", Method: "method", Namespace: "namespace"}.get(type(value), type(value).__name__)


def harmless(node: ast.AST) -> bool:
    """A default value of a kept tool: a constant, or a list / tuple / dict of constants. Nothing that runs."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, PLAIN)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(harmless(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and harmless(k) and harmless(v) for k, v in zip(node.keys, node.values))
    return False


class Result:
    def __init__(self, output: str, value: Any, error: str | None, ops: int, ms: int, limit: bool = False, shown: str = ""):
        self.output, self.value, self.error, self.ops, self.ms, self.limit = output, value, error, ops, ms, limit
        self.shown = shown          # the last expression of the program as text (what a notebook would show)


class Sandbox:
    def __init__(self, tools: dict[str, Callable[..., Any]] | None = None, *, max_ops: int = 400_000,
                 max_seconds: float = 20.0, max_output: int = 6000, max_alloc: int = 4_000_000,
                 clock: Callable[[], float] = time.monotonic):
        self.max_ops, self.max_seconds, self.max_output, self.max_alloc, self.clock = max_ops, max_seconds, max_output, max_alloc, clock
        self.ops = self.alloc = 0
        self.deadline = 0.0
        self.dead: str | None = None        # a used-up budget stays used up until the program has ended
        self.out: list[str] = []
        self.out_size = 0
        self.depth = 0
        self.source = ""
        self.globals = Scope(None, {})
        made = {
            "len": self._len, "min": lambda *a, **k: self._extreme(min, a, k), "max": lambda *a, **k: self._extreme(max, a, k),
            "sum": self._sum, "sorted": self._sorted, "abs": lambda x: abs(self._number(x)), "round": self._round,
            "int": self._int, "float": self._float, "str": self._str, "repr": self._repr, "bool": lambda x=False: bool(x),
            "list": lambda x=(): list(self.items(x)), "tuple": lambda x=(): tuple(self.items(x)), "set": self._set,
            "dict": self._dict, "enumerate": self._enumerate, "zip": self._zip, "map": self._map, "filter": self._filter,
            "any": lambda x: any(self.items(x)), "all": lambda x: all(self.items(x)),
            "reversed": lambda x: list(self.items(x))[::-1], "range": self._range,
            "divmod": lambda a, b: divmod(self._number(a), self._number(b)), "print": self._print,
            "isinstance": self._isinstance, "Counter": self._counter, "defaultdict": self._defaultdict,
        }
        self.builtins: dict[str, Any] = {name: self._host(name, fn) for name, fn in made.items()}
        self.types = {id(self.builtins[name]): kind_ for name, kind_ in (
            ("int", int), ("float", float), ("str", str), ("bool", bool), ("list", list), ("dict", dict), ("set", set),
            ("tuple", tuple), ("Counter", Counter))}
        self.builtins.update({"True": True, "False": False, "None": None})
        numeric = {n: self._host(f"math.{n}", self._math(getattr(math, n))) for n in (
            "sqrt", "log", "log10", "log2", "exp", "floor", "ceil", "fabs", "isnan", "isfinite", "tanh", "erf", "copysign")}
        numeric.update({n: getattr(math, n) for n in ("pi", "e", "inf", "nan")})
        names = ("mean", "median", "stdev", "pstdev", "variance", "quantiles", "correlation", "linear_regression", "fmean")
        self.builtins.update({
            "math": Namespace("math", numeric),
            "stats": Namespace("stats", {n: self._host(f"stats.{n}", self._stat(n)) for n in names if hasattr(statistics, n)}),
            "json": Namespace("json", {"dumps": self._host("json.dumps", self._dumps),
                                       "loads": self._host("json.loads", self._loads)}),
        })
        self.tools: dict[str, Host] = {name: self._tool(name, fn) for name, fn in (tools or {}).items()}

    # -- what the program may call -----------------------------------------------------------------

    def _host(self, name: str, fn: Callable[..., Any]) -> Host:
        def call(*args: Any, **kwargs: Any) -> Any:
            self.tick()
            return self.charge(fn(*args, **kwargs))
        return Host(name, call)

    def _tool(self, name: str, fn: Callable[..., Any]) -> Host:
        def scalar(value: Any) -> Any:
            if isinstance(value, str) and len(value) <= 20_000:
                return clean(value)
            if value is None or isinstance(value, (bool, float)) or (isinstance(value, int) and value.bit_length() <= 64):
                return value
            raise SandboxError(f"{name}() takes text and numbers")

        def call(*args: Any, **kwargs: Any) -> Any:
            self.tick(20)
            return self.charge(plain(fn(*[scalar(a) for a in args], **{k: scalar(v) for k, v in kwargs.items()})))
        return Host(name, call, "tool")

    def reserved(self, name: str) -> bool:
        return name in self.builtins or name in self.tools

    def free(self, node: ast.AST, name: str) -> str:
        if self.reserved(name):
            raise self.fail(node, f"'{name}' is a tool or a built-in name: choose another name")
        return name

    def items(self, value: Any) -> Any:
        """What a built-in may walk: a list, tuple, set, dict or string of the program."""
        if isinstance(value, (list, tuple, set, dict, str)):
            return value
        raise SandboxError(f"a {kind(value)} cannot be looped over")

    def _number(self, value: Any) -> Any:
        if type(value) not in NUMBERS:
            raise SandboxError(f"a number is needed, not a {kind(value)}")
        return value

    def _numbers(self, value: Any) -> Any:
        """The data of a stats function: ordinary numbers (exact arithmetic on huge whole numbers takes long)."""
        if type(value) in NUMBERS:
            values = [value]
        else:
            values = list(self.items(value))
            if not set(map(type, values)) <= NUMBERS:
                raise SandboxError("stats works on lists of numbers")
        whole = [abs(v) for v in values if type(v) is int]
        if whole and max(whole).bit_length() > 128:
            raise SandboxError("stats works on ordinary numbers")
        return value if type(value) in NUMBERS else values

    def _math(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        return lambda *args: fn(*[self._number(a) for a in args])

    def _stat(self, name: str) -> Callable[..., Any]:
        fn = getattr(statistics, name, None)

        def call(*args: Any, **kwargs: Any) -> Any:
            if set(kwargs) - {"n", "method"}:
                raise SandboxError(f"stats.{name}() does not take {sorted(set(kwargs) - {'n', 'method'})}")
            if "n" in kwargs and (type(kwargs["n"]) is not int or not 1 <= kwargs["n"] <= 100):
                raise SandboxError("n is a whole number from 1 to 100")
            if "method" in kwargs and kwargs["method"] not in ("exclusive", "inclusive"):
                raise SandboxError("method is 'exclusive' or 'inclusive'")
            result = fn(*[self._numbers(a) for a in args], **kwargs)
            if name == "linear_regression":         # a named tuple would carry attributes: hand back plain numbers
                return {"slope": result.slope, "intercept": result.intercept}
            return result
        return call

    def _dumps(self, value: Any, indent: Any = None) -> str:
        if indent is not None and (type(indent) is not int or not 0 <= indent <= 4):
            raise SandboxError("indent is a whole number from 0 to 4")
        self.weigh(value, MAX_TEXT, text=True)
        return self._fits(json.dumps(value, indent=indent, default=str))

    def _loads(self, text: Any) -> Any:
        if not isinstance(text, str):
            raise SandboxError("json.loads() takes a string")
        return plain(json.loads(text))

    def _fits(self, text: str) -> str:
        if len(text) > MAX_TEXT:
            raise SandboxError("too large to turn into text: take a part of it")
        return text

    def _str(self, value: Any = "") -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, CONTAINERS):
            self.weigh(value, MAX_TEXT, text=True)
        return self._fits(str(value))

    def _repr(self, value: Any = "") -> str:
        return self._fits(repr(value)) if isinstance(value, str) else self._str(value)

    def _len(self, value: Any) -> int:
        return len(self.items(value))

    def _round(self, value: Any, digits: Any = None) -> Any:
        if digits is not None and (type(digits) is not int or not -20 <= digits <= 20):
            raise SandboxError("round() takes from -20 to 20 digits")
        return round(self._number(value), digits)

    def _int(self, value: Any = 0, base: Any = None) -> int:
        if base is None and type(value) in NUMBERS:
            return int(value)
        if not isinstance(value, str) or len(value) > 5000:
            raise SandboxError("int() takes a number or a short string")
        return int(value) if base is None else int(value, self._number(base))

    def _float(self, value: Any = 0.0) -> float:
        if type(value) in NUMBERS or (isinstance(value, str) and len(value) <= 400):
            return float(value)
        raise SandboxError("float() takes a number or a short string")

    def _sum(self, values: Any, start: Any = 0) -> Any:
        values = list(self.items(values))
        if type(start) not in NUMBERS or not set(map(type, values)) <= NUMBERS:
            raise SandboxError("sum() adds numbers: join lists with a loop or a comprehension")
        return sum(values, start)

    def _keys(self, values: list[Any], key: Any) -> list[Any]:
        if key is None:
            return values
        if not isinstance(key, (Func, Host, Method)):
            raise SandboxError("key= takes a function")
        out = []
        for value in values:
            self.tick()
            out.append(key(value))
        return out

    def _sortable(self, keys: list[Any]) -> None:
        """A sort compares every key about log2(n) times: refuse what would be compared for seconds."""
        n = len(keys)
        if n < 2:
            return
        kinds = set(map(type, keys))
        if kinds <= SCALARS:
            weight = n + (sum(len(k) for k in keys if type(k) is str) >> 6 if str in kinds else 0)
        else:
            weight = self.weigh(keys, SORT)
        if weight * n.bit_length() > SORT:
            raise SandboxError("too much to sort or compare at once: sort less, or sort by a number")

    def _sorted(self, values: Any, key: Any = None, reverse: Any = False) -> list[Any]:
        values = list(self.items(values))
        keys = self._keys(values, key)
        self._sortable(keys)
        if key is None:
            return sorted(values, reverse=bool(reverse))
        order = sorted(range(len(values)), key=keys.__getitem__, reverse=bool(reverse))
        return [values[i] for i in order]

    def _extreme(self, pick: Callable[..., Any], args: tuple, kwargs: dict[str, Any]) -> Any:
        if set(kwargs) - {"key", "default"} or not args:
            raise SandboxError("min() and max() take values, key= and default=")
        values = list(self.items(args[0])) if len(args) == 1 else list(args)
        if not values:
            if "default" in kwargs:
                return kwargs["default"]
            raise SandboxError("min() or max() of nothing")
        keys = self._keys(values, kwargs.get("key"))
        self._sortable(keys)
        return values[pick(range(len(keys)), key=keys.__getitem__)]

    def hashed(self, values: Any, pairs: bool = False) -> None:
        """Values about to become keys, many at once (`pairs`: a list of (key, value))."""
        if isinstance(values, dict):
            self.weigh(list(values))            # each key was looked at when it went in; their sum was not
        elif isinstance(values, set):
            self.weigh(values)
        elif isinstance(values, (list, tuple)):
            self.weigh([p[0] for p in values if isinstance(p, (list, tuple)) and p] if pairs else values, keys=True)

    def _set(self, values: Any = ()) -> set:
        self.hashed(self.items(values))
        return set(values)

    def _dict(self, values: Any = None, **more: Any) -> dict:
        out: dict[Any, Any] = {}
        if isinstance(values, dict):
            out.update(values)
        elif values is not None:
            pairs = list(self.items(values))
            self.hashed(pairs, pairs=True)
            out.update(dict(pairs))
        out.update(more)
        return out

    def _counter(self, values: Any = None, **more: Any) -> Counter:
        out: Counter = Counter()
        if isinstance(values, dict):
            if not set(map(type, values.values())) <= NUMBERS:
                raise SandboxError("Counter() of a dict takes numbers as values")
            out.update(values)
        elif values is not None:
            self.hashed(self.items(values))
            out.update(values)
        if not set(map(type, more.values())) <= NUMBERS:
            raise SandboxError("Counter() counts numbers")
        out.update(more)
        return out

    def _enumerate(self, values: Any, start: Any = 0) -> list[tuple[int, Any]]:
        values = list(self.items(values))
        if type(start) is not int or start.bit_length() > 62:
            raise SandboxError("enumerate() starts at a whole number")
        self.room(len(values))
        return list(enumerate(values, start))

    def _zip(self, *values: Any) -> list[tuple]:
        lists = [list(self.items(v)) for v in values]
        self.room(min(map(len, lists), default=0) * len(lists))
        return list(zip(*lists))

    def _map(self, fn: Any, *values: Any) -> list[Any]:
        if not isinstance(fn, (Func, Host, Method)) or not values:
            raise SandboxError("map() takes a function and lists")
        out = []
        for args in zip(*[list(self.items(v)) for v in values]):
            self.tick()
            out.append(fn(*args))
        return out

    def _filter(self, fn: Any, values: Any) -> list[Any]:
        if fn is not None and not isinstance(fn, (Func, Host, Method)):
            raise SandboxError("filter() takes a function or None")
        out = []
        for value in list(self.items(values)):
            self.tick()
            if (fn(value) if fn is not None else value):
                out.append(value)
        return out

    def _range(self, *args: Any) -> list[int]:
        if not all(isinstance(a, int) and not isinstance(a, bool) for a in args):
            raise SandboxError("range() takes whole numbers")
        r = range(*args)
        if len(r) > MAX_ITEMS:
            raise SandboxError(f"range of {len(r)} is too long (at most {MAX_ITEMS})")
        return list(r)

    def _print(self, *args: Any, sep: Any = " ", end: Any = "\n") -> None:
        room = self.max_output - self.out_size
        if room <= 0:
            return
        sep, end = ("" if sep is None else self._str(sep)[:200]), ("\n" if end is None else self._str(end)[:200])
        pieces, used = [], 0
        for i, arg in enumerate(args):
            if used > room:
                break
            try:
                text = self._str(arg)
            except SandboxError as exc:
                size = f" of {len(arg)} items" if isinstance(arg, CONTAINERS) else ""
                text = f"<a {kind(arg)}{size} that cannot be printed whole ({exc}): print a part of it>"
            piece = ((sep if i else "") + text)[:room - used + 1]
            pieces.append(piece)
            used += len(piece)
        text = "".join(pieces) + end
        self.out.append(text[:room] + ("\n... (output cut)\n" if len(text) > room else ""))
        self.out_size += len(text)

    def _isinstance(self, value: Any, kinds: Any) -> bool:
        kinds = tuple(self.types.get(id(k)) for k in (kinds if isinstance(kinds, tuple) else (kinds,)))
        if None in kinds:
            raise SandboxError("isinstance() knows int, float, str, bool, list, dict, set, tuple")
        return isinstance(value, kinds)

    def _defaultdict(self, factory: Any = None) -> defaultdict:
        factory = self.types.get(id(factory), factory)
        if factory is not None and factory not in (int, float, list, dict, set, str) and not isinstance(factory, Func):
            raise SandboxError("defaultdict() takes int, float, list, dict, set, str or a function of yours")
        return defaultdict(factory)

    # -- budgets -----------------------------------------------------------------------------------

    def over(self, message: str) -> Limit:
        self.dead = message
        return Limit(message)

    def tick(self, n: int = 1) -> None:
        if self.dead is not None:
            raise Limit(self.dead)
        self.ops += n
        if self.ops > self.max_ops:
            raise self.over(f"the program used its {self.max_ops:,} steps; do less in one step, or ask the database for less")
        if self.clock() > self.deadline:
            raise self.over(f"the program ran longer than {self.max_seconds:.0f} seconds")

    def room(self, n: int) -> None:
        self.alloc += n
        if self.alloc > self.max_alloc:
            raise self.over("the program built too much data in one step")

    def grow(self, owner: Any, more: int) -> None:
        if len(owner) + more > MAX_ITEMS:
            raise self.over("a value grew too large")
        self.room(more)

    def charge(self, value: Any) -> Any:
        """Big values count against what a program may build, whoever built them (a tool, a slice, a `*`)."""
        if isinstance(value, (str, list, tuple, dict, set)):
            n = len(value)
            if n > 64:
                if n > (MAX_TEXT if isinstance(value, str) else MAX_ITEMS):
                    raise self.over("a value grew too large")
                self.room(n)
        elif type(value) is int:
            bits = value.bit_length()
            if bits > 512:
                if bits > MAX_BITS:
                    raise self.over("a number grew too large")
                self.room(bits >> 6)
        elif isinstance(value, complex):
            raise SandboxError("this has no real result")
        return value

    def weigh(self, root: Any, cap: int = CELLS, text: bool = False, keys: bool = False) -> int:
        """What a native walk over a value costs: every item, counted as often as it is reached.

        Printing, comparing, sorting and hashing are done by Python itself, in one call that nothing can stop.
        A list that holds itself twice, sixty levels deep, is a few hundred objects and 2**60 items to such a
        call; a tuple nested thirty thousand deep ends the process when it is hashed. So before one of these
        calls the value is walked here, step by step. `text` counts characters, `keys` is for values about to
        be hashed.
        """
        if not isinstance(root, CONTAINERS):
            if keys and type(root) is int and root.bit_length() > KEY_BITS:
                raise SandboxError("whole numbers above 2**60 cannot be keys")
            return (len(root) + 2 if text else 1 + (len(root) >> 6)) if isinstance(root, str) else 1
        memo: dict[int, int] = {}
        open_ = {id(root)}
        stack: list[list[Any]] = [[root, self._children(root), 2]]
        seen = 0
        while stack:
            frame = stack[-1]
            weight, deeper = frame[2], None
            for child in frame[1]:
                seen += 1
                if isinstance(child, CONTAINERS):
                    known = memo.get(id(child))
                    if known is None:
                        if id(child) in open_:
                            raise SandboxError("a value that contains itself cannot be printed, compared or used as a key")
                        if len(stack) >= DEPTH:
                            raise SandboxError(f"a value nests deeper than {DEPTH} levels")
                        deeper = child
                        break
                    weight += known
                elif type(child) is str:
                    weight += len(child) + 4 if text else 1 + (len(child) >> 6)
                elif type(child) is int:
                    bits = child.bit_length()
                    if keys and bits > KEY_BITS:
                        raise SandboxError("whole numbers above 2**60 cannot be keys")
                    weight += (bits // 3 + 4 if text else 1 + (bits >> 6)) if bits > 64 else (8 if text else 1)
                else:
                    weight += 12 if text else 1
                if weight > cap:
                    break
            frame[2] = weight
            if weight > cap:
                self.tick(seen >> 5)
                raise SandboxError("too large to turn into text: take a part of it" if text
                                   else "too much to compare or to use as a key at once")
            if deeper is not None:
                open_.add(id(deeper))
                stack.append([deeper, self._children(deeper), 2])
                continue
            stack.pop()
            open_.discard(id(frame[0]))
            memo[id(frame[0])] = weight
            if stack:
                stack[-1][2] += weight
        self.tick(seen >> 5)
        return weight

    @staticmethod
    def _children(value: Any) -> Iterator[Any]:
        return itertools.chain(value, value.values()) if isinstance(value, dict) else iter(value)

    def key(self, value: Any) -> Any:
        """A value about to be hashed (a dict key, a set item)."""
        if isinstance(value, CONTAINERS) or type(value) is int:
            self.weigh(value, keys=True)
        return value

    def search(self, value: Any, among: int) -> None:
        """`x in rows`, rows.count(x): x is compared with every item."""
        if self.weigh(value) * among > SORT:
            raise SandboxError("too much to search at once: search for something smaller, or in less")

    def comparable(self, op: type, left: Any, right: Any) -> None:
        if op in (ast.Is, ast.IsNot) or left is right:      # Python compares a value with itself item by identity
            return
        if op in (ast.In, ast.NotIn):
            if isinstance(right, (dict, set)):
                if isinstance(left, CONTAINERS):
                    self.weigh(left)
            elif isinstance(right, (list, tuple)):
                self.search(left, len(right))
        elif isinstance(left, CONTAINERS) and isinstance(right, CONTAINERS):
            try:
                self.weigh(left)
            except SandboxError:
                self.weigh(right)               # the smaller side bounds the work

    # -- running -----------------------------------------------------------------------------------

    def run(self, code: str) -> Result:
        """Run one program. Names it defines stay for the next one (the same Sandbox object)."""
        began = self.clock()
        self.ops = self.alloc = self.out_size = self.depth = 0
        self.out, self.deadline, self.source, self.dead = [], began + self.max_seconds, code, None
        value, error, limit, shown = None, None, False, ""
        try:
            if len(code) > 24_000:
                raise Limit("the program is too long")
            try:
                tree = ast.parse(code, mode="exec")
            except (ValueError, MemoryError, RecursionError):
                raise SandboxError("the program cannot be read (it nests too deeply, or holds a broken character)") from None
            if sum(1 for _ in ast.walk(tree)) > 6000:
                raise Limit("the program is too long")
            for i, stmt in enumerate(tree.body):
                if i == len(tree.body) - 1 and isinstance(stmt, ast.Expr):
                    value = self.eval(stmt.value, self.globals)
                else:
                    self.exec(stmt, self.globals)
            if value is not None:
                try:
                    shown = self._repr(value)[:1500]
                except (SandboxError, ValueError):
                    shown = f"<a {kind(value)} too large to show>"
        except SyntaxError as exc:
            error = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        except Limit as exc:
            error, limit = f"Stopped: {exc}", True
        except SandboxError as exc:
            error = str(exc)
        except _Signal:
            error = "return, break or continue outside a function or loop"
        except RecursionError:
            error, limit = "Stopped: the program nests too deeply", True
        except MemoryError:
            error, limit = "Stopped: the program built too much data", True
        except Exception as exc:                    # never let a program's error reach the agent as an exception
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        ms = int((self.clock() - began) * 1000)
        return Result(clean("".join(self.out)), value, clean(error[:2000]) if error else None, self.ops, ms, limit, clean(shown))

    def fail(self, node: ast.AST, message: str) -> SandboxError:
        return SandboxError(f"line {getattr(node, 'lineno', '?')}: {message[:2000]}")

    def guarded(self, node: ast.AST, work: Callable[[], Any]) -> Any:
        """A Python error inside an operation becomes an error of the program, with its line."""
        try:
            return work()
        except (Limit, _Signal, RecursionError):
            raise
        except SandboxError as exc:
            raise (exc if str(exc).startswith("line ") else self.fail(node, str(exc))) from None
        except MemoryError:
            raise self.over("the program built too much data in one step") from None
        except Exception as exc:
            raise self.fail(node, f"{type(exc).__name__}: {str(exc)[:300]}") from None

    # -- statements --------------------------------------------------------------------------------

    def exec(self, node: ast.stmt, scope: Scope) -> None:
        self.tick()
        kind_ = type(node)
        if kind_ is ast.Expr:
            self.eval(node.value, scope)
        elif kind_ is ast.Assign:
            value = self.eval(node.value, scope)
            for target in node.targets:
                self.assign(target, value, scope)
        elif kind_ is ast.AnnAssign:
            if node.value is not None:
                self.assign(node.target, self.eval(node.value, scope), scope)
        elif kind_ is ast.AugAssign:
            if isinstance(node.target, ast.Subscript):      # d[f(x)] += 1: the item is worked out once, as in Python
                box, key = self.eval(node.target.value, scope), self.index(node.target.slice, scope)
                value = self.binop(node, type(node.op), self.item(node.target, box, key), self.eval(node.value, scope))
                self.put(node.target, box, key, value)
            else:
                load = ast.copy_location(self._as_load(node.target), node)
                value = self.binop(node, type(node.op), self.eval(load, scope), self.eval(node.value, scope))
                self.assign(node.target, value, scope)
        elif kind_ is ast.If:
            self.block(node.body if self.eval(node.test, scope) else node.orelse, scope)
        elif kind_ is ast.For:
            done = True
            for item in self.iterate(node.iter, scope):
                self.tick()
                self.assign(node.target, item, scope)
                try:
                    self.block(node.body, scope)
                except _Break:
                    done = False
                    break
                except _Continue:
                    continue
            if done:
                self.block(node.orelse, scope)
        elif kind_ is ast.While:
            done = True
            while self.eval(node.test, scope):
                self.tick()
                try:
                    self.block(node.body, scope)
                except _Break:
                    done = False
                    break
                except _Continue:
                    continue
            if done:
                self.block(node.orelse, scope)
        elif kind_ is ast.FunctionDef:
            if node.decorator_list:
                raise self.fail(node, "decorators are not part of this language")
            scope.vars[self.free(node, node.name)] = self.make_func(node, scope)
        elif kind_ is ast.Return:
            raise _Return(self.eval(node.value, scope) if node.value is not None else None)
        elif kind_ is ast.Break:
            raise _Break()
        elif kind_ is ast.Continue:
            raise _Continue()
        elif kind_ is ast.Pass:
            pass
        elif kind_ is ast.Try:
            self.try_(node, scope)
        elif kind_ is ast.Raise:
            message = "error raised by the program"
            if node.exc is not None:
                call = node.exc
                if isinstance(call, ast.Call) and call.args:
                    message = self.guarded(node, lambda: self._str(self.eval(call.args[0], scope)))
            raise self.fail(node, message)
        elif kind_ is ast.Assert:
            if not self.eval(node.test, scope):
                message = self.guarded(node, lambda: self._str(self.eval(node.msg, scope))) if node.msg else ""
                raise self.fail(node, "assertion failed" + (f": {message}" if message else ""))
        elif kind_ is ast.Delete:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    scope.vars.pop(target.id, None)
                elif isinstance(target, ast.Subscript):
                    box, key = self.eval(target.value, scope), self.index(target.slice, scope)
                    self.guarded(node, lambda: operator.delitem(self.own(target, box), self.key(key) if isinstance(box, dict) else key))
                else:
                    raise self.fail(node, "del takes a name or an item")
        elif kind_ in (ast.Import, ast.ImportFrom):
            self.import_(node, scope)
        else:
            raise self.fail(node, f"{kind_.__name__} is not part of this language "
                                  "(no class, with, global, async, match: write plain functions and loops)")

    def import_(self, node: ast.Import | ast.ImportFrom, scope: Scope) -> None:
        """`import math`, `from collections import Counter`: models write these out of habit. Nothing is loaded:
        the line gives the name to what is already here, and any other module is refused as before."""
        here = {"math": self.builtins["math"], "json": self.builtins["json"], "stats": self.builtins["stats"],
                "statistics": self.builtins["stats"],
                "collections": Namespace("collections", {n: self.builtins[n] for n in ("Counter", "defaultdict")})}
        no = "there is no import of {} here: math, stats, json, Counter and defaultdict are already there"

        def give(name: str, value: Any) -> None:
            if self.builtins.get(name) is value:
                return                       # `import math`: the name is there already
            if self.reserved(name):
                raise self.fail(node, f"'{name}' is a tool or a built-in name: choose another name")
            scope.vars[name] = value

        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in here:
                    raise self.fail(node, no.format(alias.name))
                give(alias.asname or alias.name, here[alias.name])
            return
        module = node.module or ""
        if module in ("typing", "__future__") and not node.level:
            return                           # type hints are not read here
        if module not in here or node.level:
            raise self.fail(node, no.format(module or "that"))
        members = here[module]._members
        for alias in node.names:
            if alias.name not in members:
                raise self.fail(node, f"{module} has no {alias.name} here ({', '.join(sorted(members))})")
            give(alias.asname or alias.name, members[alias.name])

    def block(self, body: list[ast.stmt], scope: Scope) -> None:
        for stmt in body:
            self.exec(stmt, scope)

    def try_(self, node: ast.Try, scope: Scope) -> None:
        try:
            try:
                self.block(node.body, scope)
            except SandboxError as exc:          # Limit is not a SandboxError: a budget cannot be caught
                for handler in node.handlers:
                    names = [handler.type] if handler.type is not None and not isinstance(handler.type, ast.Tuple) \
                        else list(getattr(handler.type, "elts", []))
                    if any(not isinstance(n, ast.Name) or n.id not in ERRORS for n in names):
                        raise self.fail(handler, "except takes Exception, ValueError, KeyError, TypeError, IndexError, "
                                                 "ZeroDivisionError or RuntimeError") from None
                    if handler.name:
                        scope.vars[self.free(handler, handler.name)] = str(exc)[:2000]
                    self.block(handler.body, scope)
                    break
                else:
                    raise
            else:
                self.block(node.orelse, scope)
        except (Limit, RecursionError, MemoryError):
            raise                                # a `finally` with a break or a return in it must not swallow these
        except BaseException:
            self.block(node.finalbody, scope)
            raise
        else:
            self.block(node.finalbody, scope)

    @staticmethod
    def _as_load(target: ast.expr) -> ast.expr:
        if isinstance(target, ast.Name):
            return ast.Name(id=target.id, ctx=ast.Load())
        if isinstance(target, ast.Subscript):
            return ast.Subscript(value=target.value, slice=target.slice, ctx=ast.Load())
        raise SandboxError("this cannot be changed in place")

    def own(self, node: ast.AST, box: Any) -> Any:
        if not isinstance(box, (list, dict)):
            raise self.fail(node, f"a {kind(box)} cannot be changed by item")
        return box

    def assign(self, target: ast.expr, value: Any, scope: Scope) -> None:
        if isinstance(target, ast.Name):
            scope.vars[self.free(target, target.id)] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            items = self.guarded(target, lambda: list(self.items(value)))
            if any(isinstance(t, ast.Starred) for t in target.elts) or len(items) != len(target.elts):
                raise self.fail(target, f"cannot unpack {len(items)} values into {len(target.elts)} names")
            for t, v in zip(target.elts, items):
                self.assign(t, v, scope)
        elif isinstance(target, ast.Subscript):
            self.put(target, self.eval(target.value, scope), self.index(target.slice, scope), value)
        else:
            raise self.fail(target, "only names and items can be assigned (no attributes)")

    def item(self, node: ast.AST, box: Any, key: Any) -> Any:
        """box[key], read."""
        if not isinstance(box, (list, tuple, dict, str)):
            raise self.fail(node, f"a {kind(box)} has no items")
        return self.charge(self.guarded(node, lambda: box[self.key(key) if isinstance(box, dict) else key]))

    def put(self, target: ast.AST, box: Any, key: Any, value: Any) -> None:
        """box[key] = value."""
        self.own(target, box)

        def store() -> None:
            if isinstance(box, dict):
                grows = self.key(key) not in box
                box[key] = value
                if grows:
                    self.grow(box, 0)
            elif isinstance(key, slice):
                part = list(self.items(value))
                self.grow(box, len(part))
                box[key] = part
            else:
                box[key] = value
        self.guarded(target, store)

    def iterate(self, node: ast.expr, scope: Scope) -> list[Any]:
        value = self.eval(node, scope)
        if isinstance(value, (list, tuple, set, dict, str)):
            return list(value)
        raise self.fail(node, f"a {kind(value)} cannot be looped over")

    # -- functions ---------------------------------------------------------------------------------

    def make_func(self, node: ast.FunctionDef | ast.Lambda, scope: Scope) -> Func:
        a = node.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
            raise self.fail(node, "functions take plain arguments here (no *args, **kwargs or keyword-only arguments)")
        for arg in a.args:
            self.free(node, arg.arg)
        defaults = [self.eval(d, scope) for d in a.defaults]
        source = ""
        if isinstance(node, ast.FunctionDef):       # only a `def` can be kept, so only a `def` needs its text
            try:
                source = ast.get_source_segment(self.source, node) or ""
            except (IndexError, ValueError):
                source = ""
        return Func(self, node, scope, source, defaults)

    def call_func(self, fn: Func, args: list[Any], kwargs: dict[str, Any]) -> Any:
        self.tick()
        names = [x.arg for x in fn.node.args.args]
        if len(args) > len(names):
            raise SandboxError(f"{fn.name}() takes {len(names)} arguments, {len(args)} were given")
        local = dict(zip(names, args))
        for key, value in kwargs.items():
            if key not in names or key in local:
                raise SandboxError(f"{fn.name}() got an unexpected or repeated argument '{key}'")
            local[key] = value
        first_default = len(names) - len(fn.defaults)
        for i, name in enumerate(names):
            if name not in local:
                if i < first_default:
                    raise SandboxError(f"{fn.name}() is missing the argument '{name}'")
                local[name] = fn.defaults[i - first_default]
        self.depth += 1
        if self.depth > CALLS:
            self.depth = 0
            raise self.over(f"functions call each other too deeply (more than {CALLS} levels)")
        scope = Scope(fn.scope, local)
        outer, self.source = self.source, fn.origin     # a `def` inside this function is text of this function's source
        try:
            if isinstance(fn.node, ast.Lambda):
                return self.eval(fn.node.body, scope)
            self.block(fn.node.body, scope)
            return None
        except _Return as ret:
            return ret.value
        except (_Break, _Continue):
            raise SandboxError("break or continue outside a loop") from None
        finally:
            self.source = outer
            self.depth = max(0, self.depth - 1)

    # -- expressions -------------------------------------------------------------------------------

    def eval(self, node: ast.expr, scope: Scope) -> Any:
        self.tick()
        kind_ = type(node)
        if kind_ is ast.Constant:
            if not isinstance(node.value, PLAIN):
                raise self.fail(node, "this kind of constant is not part of the language")
            return node.value
        if kind_ is ast.Name:
            if node.id in scope.vars:
                return scope.vars[node.id]
            try:
                return scope.get(node.id)
            except SandboxError:
                if node.id in self.tools:
                    return self.tools[node.id]
                if node.id in self.builtins:
                    return self.builtins[node.id]
                raise self.fail(node, f"name '{node.id}' is not defined") from None
        if kind_ is ast.BinOp:
            return self.binop(node, type(node.op), self.eval(node.left, scope), self.eval(node.right, scope))
        if kind_ is ast.UnaryOp:
            value = self.eval(node.operand, scope)
            op = {ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos}.get(type(node.op))
            if op is None or (op is not operator.not_ and type(value) not in NUMBERS):
                raise self.fail(node, "this operator is not part of the language" if op is None else "a number is needed")
            return self.guarded(node, lambda: op(value))
        if kind_ is ast.BoolOp:
            value: Any = None
            for part in node.values:
                value = self.eval(part, scope)
                if isinstance(node.op, ast.And) and not value:
                    return value
                if isinstance(node.op, ast.Or) and value:
                    return value
            return value
        if kind_ is ast.Compare:
            left = self.eval(node.left, scope)
            for op, right_node in zip(node.ops, node.comparators):
                right = self.eval(right_node, scope)

                def compare() -> bool:
                    self.comparable(type(op), left, right)
                    return bool(CMP[type(op)](left, right))
                if not self.guarded(node, compare):
                    return False
                left = right
            return True
        if kind_ is ast.IfExp:
            return self.eval(node.body if self.eval(node.test, scope) else node.orelse, scope)
        if kind_ is ast.Call:
            return self.call(node, scope)
        if kind_ is ast.Attribute:
            return self.attribute(node, self.eval(node.value, scope))
        if kind_ is ast.Subscript:
            return self.item(node, self.eval(node.value, scope), self.index(node.slice, scope))
        if kind_ in (ast.List, ast.Tuple, ast.Set):
            items: list[Any] = []
            for elt in node.elts:
                if isinstance(elt, ast.Starred):
                    items.extend(self.iterate(elt.value, scope))
                    if len(items) > MAX_ITEMS:
                        raise self.over("a value grew too large")
                else:
                    items.append(self.eval(elt, scope))
            if kind_ is ast.Set:
                return self.charge(self.guarded(node, lambda: (self.weigh(items, keys=True), set(items))[1]))
            return self.charge(items if kind_ is ast.List else tuple(items))
        if kind_ is ast.Dict:
            out: dict[Any, Any] = {}
            for k, v in zip(node.keys, node.values):
                if k is None:
                    spread = self.eval(v, scope)
                    if not isinstance(spread, dict):
                        raise self.fail(node, "** takes a dict")
                    self.grow(out, len(spread))
                    out.update(spread)
                else:
                    key, value = self.eval(k, scope), self.eval(v, scope)
                    self.guarded(node, lambda: operator.setitem(out, self.key(key), value))
            return self.charge(out)
        if kind_ in (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp):
            return self.comprehension(node, scope)
        if kind_ is ast.JoinedStr:
            parts, size = [], 0
            for part in node.values:
                parts.append(str(part.value) if isinstance(part, ast.Constant) else self.formatted(part, scope))
                size += len(parts[-1])
                if size > MAX_TEXT:
                    raise self.over("a value grew too large")
            return self.charge("".join(parts))
        if kind_ is ast.Lambda:
            return self.make_func(node, scope)
        raise self.fail(node, f"{kind_.__name__} is not part of this language")

    def formatted(self, node: ast.FormattedValue, scope: Scope) -> str:
        value = self.eval(node.value, scope)
        spec = ""
        if node.format_spec is not None:
            spec = "".join(str(p.value) if isinstance(p, ast.Constant) else self.guarded(node, lambda p=p: self._str(self.eval(p.value, scope)))
                           for p in node.format_spec.values)
        if len(spec) > 12 or any(len(run) > 3 for run in "".join(c if c.isdigit() else " " for c in spec).split()):
            raise self.fail(node, "format too wide")
        if node.conversion in (ord("r"), ord("a")):
            value = self.guarded(node, lambda: self._repr(value))
        elif node.conversion == ord("s") or not isinstance(value, PLAIN):
            value = self.guarded(node, lambda: self._str(value))
        return self.guarded(node, lambda: format(value, spec))

    def index(self, node: ast.expr, scope: Scope) -> Any:
        if isinstance(node, ast.Slice):
            parts = [self.eval(p, scope) if p is not None else None for p in (node.lower, node.upper, node.step)]
            if any(p is not None and type(p) is not int for p in parts):
                raise self.fail(node, "a slice takes whole numbers")
            return slice(*parts)
        return self.eval(node, scope)

    def binop(self, node: ast.AST, op: type, left: Any, right: Any) -> Any:
        fn = BIN.get(op)
        if fn is None:
            raise self.fail(node, "this operator is not part of the language")
        for value in (left, right):
            if not isinstance(value, (*PLAIN, list, tuple, dict, set)):
                raise self.fail(node, f"a {kind(value)} cannot be used with this operator")
        if op is ast.Mult:
            for seq, times in ((left, right), (right, left)):
                if isinstance(seq, (str, list, tuple)) and isinstance(times, int):
                    if len(seq) * max(times, 0) > (MAX_TEXT if isinstance(seq, str) else MAX_ITEMS):
                        raise self.over("a value grew too large")
            if isinstance(left, int) and isinstance(right, int) and left.bit_length() + right.bit_length() > MAX_BITS:
                raise self.over("a number grew too large")
        if op is ast.Add and type(left) is type(right) and isinstance(left, (str, list, tuple)):
            if len(left) + len(right) > (MAX_TEXT if isinstance(left, str) else MAX_ITEMS):
                raise self.over("a value grew too large")
        if op is ast.Pow:
            if isinstance(left, int) and isinstance(right, int) and (right > 4096 or left.bit_length() * max(right, 1) > MAX_BITS):
                raise self.over("a number grew too large")
        if op is ast.Mod and isinstance(left, str):
            raise self.fail(node, "use an f-string instead of % formatting")
        return self.charge(self.guarded(node, lambda: fn(left, right)))

    def attribute(self, node: ast.Attribute, value: Any) -> Any:
        name = node.attr
        if name.startswith("_"):
            raise self.fail(node, "names that start with an underscore cannot be reached")
        if isinstance(value, Namespace):
            if name not in value._members:
                raise self.fail(node, f"{value._name} has no '{name}' (it has: {', '.join(sorted(value._members))})")
            return value._members[name]
        allowed = METHODS.get(type(value))
        if allowed is None or name not in allowed:
            raise self.fail(node, f"a {kind(value)} has no method '{name}' here")
        return Method(self, value, name)

    def method(self, owner: Any, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        """One call of a method of a str, list, tuple, dict or set, with the checks its kind needs."""
        self.tick()
        if isinstance(owner, str):
            if name == "join":
                parts = list(self.items(args[0])) if len(args) == 1 and not kwargs else None
                if parts is None or not all(type(p) is str for p in parts):
                    raise SandboxError("join() takes one list of strings")
                if sum(map(len, parts)) + len(owner) * max(len(parts) - 1, 0) > MAX_TEXT:
                    raise self.over("a value grew too large")
                return self.charge(owner.join(parts))
            for arg in (*args, *kwargs.values()):
                if not isinstance(arg, (str, int, type(None))) and not (isinstance(arg, tuple) and all(type(a) is str for a in arg)):
                    raise SandboxError(f"{name}() takes text and whole numbers")
            if name == "replace" and len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], str):
                pieces = len(owner) + 1 if not args[0] else len(owner) // len(args[0])
                if pieces * len(args[1]) > MAX_TEXT:
                    raise self.over("a value grew too large")
            return self.charge(getattr(owner, name)(*args, **kwargs))
        if isinstance(owner, (list, tuple)):
            if name == "sort":
                if args:
                    raise SandboxError("sort() takes key= and reverse=")
                owner[:] = self._sorted(owner, **kwargs)
                return None
            if kwargs:
                raise SandboxError(f"{name}() takes no named arguments")
            if name in ("index", "count", "remove") and args:
                self.search(args[0], len(owner))
            elif name == "extend" and len(args) == 1:
                more = list(self.items(args[0]))
                self.grow(owner, len(more))
                owner.extend(more)
                return None
            elif name in ("append", "insert"):
                self.grow(owner, 1)
            elif name == "pop" and args and type(args[0]) is not int:
                raise SandboxError("pop() takes a position")
            return self.charge(getattr(owner, name)(*args))
        if args:                                    # a dict or a set: what is hashed is looked at first
            if name in ONE_KEY:
                self.key(args[0])
            else:
                for arg in args:
                    self.hashed(arg, pairs=name == "update" and not isinstance(owner, (set, Counter)))
        if name == "most_common" and not set(map(type, owner.values())) <= NUMBERS:
            raise SandboxError("most_common() needs numbers as counts")
        before = len(owner)
        result = getattr(owner, name)(*args, **kwargs)
        if len(owner) > before:
            self.grow(owner, 0)
            self.room(len(owner) - before)
        if type(result) in (type({}.keys()), type({}.values()), type({}.items())):
            result = list(result)
        return self.charge(result)

    def call(self, node: ast.Call, scope: Scope) -> Any:
        args: list[Any] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                args.extend(self.iterate(arg.value, scope))
            else:
                args.append(self.eval(arg, scope))
        kwargs: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                spread = self.eval(kw.value, scope)
                if not isinstance(spread, dict) or not all(isinstance(k, str) for k in spread):
                    raise self.fail(node, "** takes a dict with names as keys")
                kwargs.update(spread)
            else:
                kwargs[kw.arg] = self.eval(kw.value, scope)
        if isinstance(node.func, ast.Attribute):
            fn = self.attribute(node.func, self.eval(node.func.value, scope))
        else:
            fn = self.eval(node.func, scope)
        if not isinstance(fn, (Func, Host, Method)):
            raise self.fail(node, f"a {kind(fn)} cannot be called")
        return self.guarded(node, lambda: fn(*args, **kwargs))

    def comprehension(self, node: Any, scope: Scope) -> Any:
        local = Scope(scope, {})
        kind_ = type(node)
        out: Any = {} if kind_ is ast.DictComp else set() if kind_ is ast.SetComp else []

        def walk(i: int) -> None:
            if i == len(node.generators):
                if kind_ is ast.DictComp:
                    key, value = self.eval(node.key, local), self.eval(node.value, local)
                    self.guarded(node, lambda: operator.setitem(out, self.key(key), value))
                elif kind_ is ast.SetComp:
                    item = self.eval(node.elt, local)
                    self.guarded(node, lambda: out.add(self.key(item)))
                else:
                    out.append(self.eval(node.elt, local))
                return
            gen = node.generators[i]
            if gen.is_async:
                raise self.fail(node, "async is not part of this language")
            for item in self.iterate(gen.iter, local):
                self.tick()
                self.assign(gen.target, item, local)
                if all(self.eval(cond, local) for cond in gen.ifs):
                    walk(i + 1)

        walk(0)
        return self.charge(out)

    # -- tools the program kept ----------------------------------------------------------------------

    def define(self, source: str) -> str | None:
        """Load a kept tool (one `def`). Nothing of it runs here: its defaults are constants.

        Returns an error text, or None when its function is there.
        """
        try:
            tree = ast.parse(source) if len(source) <= 6000 else None
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return "the source cannot be read"
        if tree is None or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return "a kept tool is one function"
        fn = tree.body[0]
        if self.reserved(fn.name) or any(self.reserved(a.arg) for a in fn.args.args):
            return "a kept tool cannot take the name of a tool or a built-in"
        if fn.decorator_list or not all(harmless(d) for d in fn.args.defaults):
            return "a kept tool has only constants as default values"
        self.source, self.ops, self.dead, self.deadline = source, 0, None, self.clock() + 2.0
        try:
            self.exec(fn, self.globals)
        except (SandboxError, Limit) as exc:
            return str(exc)
        return None

    def functions(self) -> dict[str, Func]:
        return {name: value for name, value in self.globals.vars.items() if isinstance(value, Func)}
