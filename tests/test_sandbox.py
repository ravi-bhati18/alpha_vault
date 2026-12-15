"""The sandbox of code mode: what a program may do, what it may not, and how a runaway program ends."""

import pytest

from vault.agent.sandbox import Sandbox


def run(code, tools=None, **limits):
    box = Sandbox(tools or {}, **limits)
    return box, box.run(code)


def test_a_research_script_runs():
    rows = [{"expr": "rank(a)", "sharpe": 1.4, "turnover": 0.2}, {"expr": "rank(b)", "sharpe": 0.3, "turnover": 0.6},
            {"expr": "ts_rank(a, 5)", "sharpe": 1.1, "turnover": 0.9}]
    _, r = run('''
def good(rows, bar=1.0):
    """Rows at the bar, calmest first."""
    return sorted([r for r in rows if r["sharpe"] >= bar], key=lambda r: r["turnover"])

best = good(results())
by_op = Counter(r["expr"].split("(")[0] for r in results())
print(f"{len(best)} good, calmest {best[0]['expr']} at {best[0]['turnover']:.2f}")
print(by_op.most_common(1), round(stats.mean([r["sharpe"] for r in best]), 3), math.sqrt(16))
total = 0
for i, row in enumerate(best):
    total += i if row["sharpe"] > 1.2 else 10
while total > 3:
    total -= 3
{"left": total, **{"n": len(best)}}
''', {"results": lambda: rows})
    assert r.error is None, r.error
    assert r.output.splitlines() == ["2 good, calmest rank(a) at 0.20", "[('rank', 2)] 1.25 4.0"]
    assert r.value == {"left": 1, "n": 2}


def test_names_and_functions_stay_between_programs():
    box, r = run("def double(x):\n    return x * 2\nseen = [1]")
    assert r.error is None
    r = box.run("seen.append(double(4))\nseen")
    assert r.value == [1, 8]
    assert set(box.functions()) == {"double"} and box.functions()["double"].source.startswith("def double")
    other = Sandbox({})
    assert other.define(box.functions()["double"].source) is None
    assert other.run("double(21)").value == 42
    assert other.define("import os") == "a kept tool is one function"


@pytest.mark.parametrize("code, says", [
    ("import os", "no import"),
    ("__import__('os')", "not defined"),
    ("open('x')", "not defined"),
    ("eval('1')", "not defined"),
    ("(1).__class__", "underscore"),
    ("[].__class__.__base__", "underscore"),
    ("'{0.__class__}'.format(1)", "no method 'format'"),
    ("'%s' % 1", "f-string"),
    ("f = lambda: 1\nf.box", "no method"),
    ("math.factorial", "math has no"),
    ("class A:\n    pass", "not part of this language"),
    ("with x:\n    pass", "not part of this language"),
    ("global a", "not part of this language"),
    ("x = 1\nx.real", "no method"),
    ("len = 3", "built-in name"),
    ("tool = 3", "built-in name"),
    ("def f(*a):\n    pass", "plain arguments"),
    ("@print\ndef f():\n    pass", "decorators"),
    ("print.__self__", "underscore"),
    ("tool.__globals__", "underscore"),
    ("str.format", "no method"),
    ("[x for x in 5]", "cannot be looped"),
    ("{}['a']", "KeyError"),
    ("1 / 0", "ZeroDivisionError"),
    ("def f(:", "SyntaxError"),
])
def test_what_a_program_may_not_do(code, says):
    _, r = run(code, {"tool": lambda: 1})
    assert r.error and says in r.error, r.error


@pytest.mark.parametrize("code", [
    "while True:\n    pass",
    "x = 'a' * 10**9",
    "x = [0] * 10**9",
    "x = 2 ** (10**7)",
    "x = 10 ** 4000\nwhile True:\n    x = x * x",
    "s = 'ab'\nwhile True:\n    s = s + s",
    "s = 'a' * 100000\ns.replace('a', s)",
    "'x'.join(['a'] * 100000) * 9",
    "('a' * 1000).join(['b'] * 100000)",
    "def f(n):\n    return f(n + 1)\nf(0)",
    "big = range(100000)\nacc = []\nfor i in range(100000):\n    acc.append(list(big))",
    "range(10**9)",
    "f'{1:>99999}'",
    "x = 1\n" * 30000,
])
def test_a_runaway_program_is_stopped(code):
    _, r = run(code, max_ops=60_000, max_seconds=5.0)
    assert r.error and r.ms < 5000, (r.error, r.ms)


def test_a_budget_cannot_be_caught_and_an_error_can():
    _, r = run("try:\n    while True:\n        pass\nexcept Exception:\n    print('caught')", max_ops=5_000)
    assert r.limit and "caught" not in r.output
    _, r = run("try:\n    x = {}['a']\nexcept KeyError as e:\n    print('caught', e)\nfinally:\n    print('done')")
    assert r.error is None and r.output.startswith("caught") and "done" in r.output
    _, r = run("try:\n    raise ValueError('bad input')\nexcept ValueError as e:\n    print(e)")
    assert "bad input" in r.output


def test_a_tool_answers_with_plain_data_and_its_errors_reach_the_program():
    class Row(dict):
        secret = "host object"

    def tool(n=1):
        if n < 0:
            raise ValueError("n must be positive")
        return (Row(a=1), {2, 3}, object())

    _, r = run("a = tool()\nprint(isinstance(a, list), isinstance(a[0], dict), a[1], isinstance(a[2], str))\ntool(-1)", {"tool": tool})
    assert r.output.strip() == "True True [2, 3] True"
    assert "n must be positive" in r.error
    _, r = run("a = tool()[0]\na.secret", {"tool": tool})
    assert "no method" in r.error


def test_output_is_cut_and_line_numbers_are_given():
    _, r = run("for i in range(5000):\n    print('line', i)", max_output=300)
    assert len(r.output) < 400 and "output cut" in r.output
    _, r = run("x = 1\ny = [1, 2]\ny[5]")
    assert r.error.startswith("line 3: IndexError")


# -- what an independent review of the sandbox found (2026-12-11), each as a program that must end well -------------

def quick(code, tools=None, seconds=3.0, **limits):
    """Run a hostile program: it must come back, and soon."""
    import time as _time

    began = _time.monotonic()
    box, r = run(code, tools, **limits)
    assert _time.monotonic() - began < seconds, "the program was not stopped in time"
    return box, r


def test_a_finally_cannot_swallow_a_used_up_budget():
    for program in ("for i in [1]:\n    try:\n        x = 'a' * 10**9\n    finally:\n        break\nprint('still running')",
                    "def f(n):\n    try:\n        return f(n + 1)\n    finally:\n        return n\nprint(f(0))",
                    "def g():\n    try:\n        return 2 ** 100000\n    finally:\n        return 1\nprint(g())",
                    "while True:\n    try:\n        while True:\n            pass\n    finally:\n        continue"):
        _, r = quick(program, max_ops=50_000)
        assert r.limit and r.error.startswith("Stopped") and r.output == "", (program, r.error, r.output)
    ticks = iter(range(10**9))
    box = Sandbox({}, max_seconds=5, clock=lambda: next(ticks) * 0.01)      # a clock that moves 0.01 s at every look
    r = box.run("def spin(n):\n    i = 0\n    try:\n        while i < n:\n            i += 1\n    finally:\n        return i\n"
                "done = 0\nwhile done < 10**9:\n    done += spin(1000)\nprint('finished')")
    assert r.limit and "longer than 5 seconds" in r.error and r.output == ""
    _, r = run("try:\n    x = [1][5]\nfinally:\n    print('tidied')")            # an ordinary error still runs its finally
    assert r.output == "tidied\n" and "IndexError" in r.error and not r.limit


def test_deep_and_shared_values_do_not_reach_python_whole():
    deep = "t = ()\nfor i in range(30000):\n    t = (t,)\n"          # hashing this would end the process, not the program
    for use in ("d = {t: 1}", "s = set([t])", "print(t in {1: 2})", "c = Counter([t])", "x = {}.get(t)", "s = {t}",
                "d = {}\nd[t] = 1", "d = {k: 1 for k in [t]}", "s = set()\ns.add(t)", "d = dict([(t, 1)])"):
        _, r = quick(deep + use, max_ops=400_000)
        assert r.error and "nests deeper" in r.error and not r.limit, (use, r.error)
    _, r = quick("t = ()\nd = {}\nfor i in range(30000):\n    d = {t: 1}\n    t = d.items()[0]\nprint('built')")
    assert "nests deeper" in r.error and "built" not in r.output
    twice = "a = [0]\nb = [0]\nfor i in range(60):\n    a = [a, a]\n    b = [b, b]\n"     # 120 lists, 2**60 items to walk
    for use in ("print(a == b)", "print(sorted([a, b]))", "print(a in [b])", "print(str(a))", "x = json.dumps(a)",
                "print(max(a, b))", "x = [b].count(a)", "x = f'{a}'", "print(min([a, b]))", "x = [b].index(a)"):
        _, r = quick(twice + use)
        assert r.error and not r.limit, (use, r.error)
        assert any(w in r.error for w in ("too much to", "too large to", "nests deeper")), (use, r.error)
    _, r = quick(twice + "print(a)\nprint(len(a), a == a)")                  # printing says so and goes on
    assert r.error is None and "cannot be printed whole" in r.output and "2 True" in r.output
    _, r = quick("a = [1]\na.append(a)\nb = [1]\nb.append(b)\nprint(a == [1], a == a)\nprint(a == b)")
    assert r.output == "False True\n" and "contains itself" in r.error


def test_one_built_in_call_cannot_take_long():
    big = "a = range(200000)\n"
    for program, word in (
            ("x = [[0] * 1000] * 8000\ny = sum(x, [])", "sum() adds numbers"),
            ("x = round(1, -10**7)", "round() takes"),
            ("x = stats.quantiles([1, 2], n=10**9)", "n is a whole number"),
            ("x = stats.variance([int('f' * 200, 16), 1] * 300)", "ordinary numbers"),
            ("x = json.dumps([0] * 200, indent=10**6)", "indent"),
            ("s = 'a' * 399999\nu = s + 'b'\nv = s + 'c'\nbig = [u] * 200000\nn = big.count(v)", "too much to search"),
            ("m = 2**61 - 1\nx = set(range(0, 200000 * m, m))", "cannot be keys"),
            ("c = Counter()\nc['a'] = [1]\nc['b'] = [2]\nx = c.most_common(1)", "numbers as counts"),
            ("x = int('f' * 100000, 16)", "short string"),
            ("x = (-8) ** 0.5", "no real result")):
        _, r = quick(program)
        assert r.error and word in r.error and not r.limit, (program, r.error)
    for program in (big + "x = map(sum, [a] * 200000)", big + "x = sorted([a] * 200000, key=sum)",
                    big + "x = filter(sum, [a] * 200000)", big + "x = max([a] * 200000, key=sorted)",
                    big + "b = [a] * 200000\nb.sort(key=sum)", "x = int('f' * 5000, 16)\ny = [x + i for i in range(100000)]"):
        _, r = quick(program, max_seconds=1.0)                                # every call inside is short: the clock is read
        assert r.limit, (program, r.error)                                    # between them, and the budget ends the program


def test_what_a_program_builds_is_counted_wherever_it_is_built():
    s = "s = 'a' * 400000\n"
    for program in ("a = [0]\nfor i in range(24):\n    a.extend(a)", "a = [0]\nfor i in range(24):\n    a[len(a):] = a",
                    "a = [0]\nfor i in range(24):\n    a = [*a, *a]", "a = range(200000)\nx = map(list, [a] * 300)",
                    "a = range(200000)\nx = zip(*[a] * 200)", "x = ('y' * 400000).join('z' * 700)",
                    s + "x = f'" + "{s}" * 700 + "'", s + "r = map(s.replace, ['a'], ['b' * 700])",
                    "d = {}\nfor i in range(3):\n    d.update(zip(range(i * 100000, (i + 1) * 100000), range(100000)))"):
        _, r = quick(program)
        assert r.limit and ("grew too large" in r.error or "too much data" in r.error), (program[:50], r.error)
    _, r = quick(s + "print(*['a'] * 700, sep='y' * 400000)\nprint('after')")
    assert r.error is None and len(r.output) < 7000
    _, r = quick(s + "x = str([s] * 700)")
    assert "too large to turn into text" in r.error
    _, r = quick(s + "try:\n    raise Exception([s] * 50)\nexcept Exception as e:\n    print(len(e))")
    assert r.error is None and int(r.output) < 2100
    _, r = quick(s + "raise Exception(s)")
    assert len(r.error) < 2100


def test_names_of_tools_and_built_ins_cannot_be_taken():
    tools = {"results": lambda: [1]}
    for program in ("def print(a):\n    pass", "def results():\n    return 'made up'", "def f(len):\n    return 1",
                    "g = lambda sorted: 1", "try:\n    x = [1][5]\nexcept Exception as len:\n    pass",
                    "for math in [1]:\n    pass", "x = [1 for results in [1]]"):
        box, r = run(program, tools)
        assert "choose another name" in (r.error or ""), program
        assert box.run("print(len(results()))").output == "1\n"


def test_a_kept_tool_runs_nothing_when_it_loads():
    calls = []
    box = Sandbox({"note": lambda text: calls.append(text)})
    assert "constants" in box.define("def helper(rows, k=note('ran at load')):\n    return rows")
    assert "constants" in box.define("def helper(rows, k=[note('x')]):\n    return rows")
    assert "name of a tool" in box.define("def note(text):\n    return 1")
    assert "name of a tool" in box.define("def helper(print):\n    return 1")
    assert box.define("@note\ndef helper():\n    return 1") is not None
    assert box.define("def helper(rows, cap=0.5, sign=-1, names=('a', 'b'), more=None, table={'a': [1, 2]}):\n    return cap") is None
    assert calls == [] and box.run("helper([])").value == 0.5


def test_a_program_never_ends_as_an_exception_of_the_host():
    for program in ("-" * 23000 + "1", "x = '\ud800'", "print('\ud800')", "x = 1\n\x00", "(" * 500 + ")" * 500):
        r = Sandbox({}).run(program)
        (r.output + (r.error or "") + r.shown).encode("utf-8")              # storable as it is
    r = Sandbox({}).run("half = json.loads('\"\\\\ud800\"')\nprint('half:', half)\nhalf + ' end'")     # made while it runs
    assert r.error is None and r.output == "half: ?\n" and r.shown == "'\\ud800 end'"


def test_tools_are_checked_however_they_are_called():
    seen = []

    class Row(dict):
        secret = "of the host"

    def lookup(text="", limit=5):
        seen.append(text)
        return [Row(a=1)]

    _, r = quick("x = map(lookup, ['q'] * 200000)", {"lookup": lookup})
    assert r.limit and len(seen) < 25_000                                   # every call paid for, as a direct call does
    box, r = run("rows = map(lookup, ['q'])\nprint(isinstance(rows[0][0], dict), rows)", {"lookup": lookup})
    assert r.error is None and type(box.globals.vars["rows"][0][0]) is dict
    for program in ("lookup([1, 2])", "lookup(limit={'a': 1})", "lookup(lookup)", "lookup(2 ** 80)", "lookup('x' * 30000)",
                    "a = [0]\nfor i in range(30):\n    a = [a, a]\nlookup(a)"):
        _, r = quick(program, {"lookup": lookup})
        assert "takes text and numbers" in r.error, program
    _, r = run("print(str(print), str([].append), [len, lookup], repr(math))\nprint(json.dumps([print]))", {"lookup": lookup})
    assert r.error is None and "0x" not in r.output and " at " not in r.output and "<tool lookup>" in r.output


def test_small_things_of_the_language():
    _, r = run("i = 0\nwhile i < 2:\n    i += 1\nelse:\n    print('ended')\nwhile True:\n    break\nelse:\n    print('never')\n"
               "x = 'it'\nprint(f'{x!r} {x!s:>4} {[1, x]!r}')\nadd = [].append\nadd(1)\n"
               "print(sorted([3, 1, 2], reverse=True), sorted(['b', 'a'], key=len), min([], default=7), max(3, 9, key=abs))\n"
               "d = defaultdict(list)\nd['a'].append(1)\nprint(dict(d), isinstance(d, dict), sum([1, 2.5], 1), list(zip('ab', [1, 2])))")
    assert r.error is None, r.error
    assert r.output.splitlines() == ["ended", "'it'   it [1, 'it']", "[3, 2, 1] ['b', 'a'] 7 9",
                                     "{'a': [1]} True 4.5 [('a', 1), ('b', 2)]"]


def test_a_kept_tool_brings_its_own_source():
    """On Python 3.11 a lambda inside a kept tool ended the program: its text was looked up in the wrong source."""
    kept = ("def maker(k):\n    # the lines below are further down than a short program is long\n    def inner(x):\n"
            "        return x * k\n\n\n\n    pick = lambda x: x + k\n    return [inner, sorted([3, 1], key=lambda v: -v), pick]")
    box = Sandbox({})
    assert box.define(kept) is None
    r = box.run("made = maker(3)\ninner = made[0]\n[inner(2) + made[2](1), made[1]]")
    assert r.error is None and r.value == [10, [3, 1]]
    assert box.functions()["inner"].source == "def inner(x):\n        return x * k"     # the text of the tool, not of the program
    assert box.functions()["maker"].source == kept
    r = box.run("def later(x):\n    return inner(x) + 1\nlater(1)")                    # and a program's own def is still its own
    assert r.value == 4 and box.functions()["later"].source == "def later(x):\n    return inner(x) + 1"


def test_an_item_changed_in_place_is_worked_out_once():
    """`seen[tool(x)] += 1` called the tool twice: once to read the item, once to store it."""
    calls = []
    box = Sandbox({"mark": lambda text: calls.append(text) or f"{text}{len(calls)}"})
    r = box.run("seen = Counter()\nfor name in ['a', 'b']:\n    seen[mark(name)] += 1\nrows = [[1, 2], [3]]\n"
                "def at(i):\n    mark('i')\n    return i\nrows[at(0)][at(1)] *= 5\nrows[at(1)] += [4]\n[sorted(seen.items()), rows]")
    assert r.error is None and r.value == [[("a1", 1), ("b2", 1)], [[1, 10], [3, 4]]]
    assert calls == ["a", "b", "i", "i", "i"]
    r = box.run("text = 'abc'\ntext[0] += 'x'")
    assert "cannot be changed by item" in r.error
    assert "has no items" in box.run("n = 5\nn[0] += 1").error
