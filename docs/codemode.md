# Code mode

Research in which the model writes small programs instead of one plan. It is on the dashboard under
**Research > Code mode**.

## What a session is

A session has a goal: a sentence you type, or one of your research directions. The model then works in steps.

1. It writes one small program.
2. The program runs on your computer, inside the vault's sandbox, against the vault's research tools.
3. What the program printed, its error if it had one, and the simulations it asked for go back to the model.
4. The model writes the next step. A session ends when the model says it is finished, or at the step limit.

A program can look before the model commits to an idea: count the fields of a dataset, rank what the agent has
already simulated, compare constructions, find fields nobody here has used. That is the difference from an
ordinary research session, where the model sees one prepared prompt and answers once.

## The tools a program has

| Tool | What it gives |
|---|---|
| `target()` | region, delay, universe, default settings, valid neutralizations, group fields |
| `datasets(search, category, limit)` | datasets of the target |
| `fields(search, dataset, type, limit)` | data fields of the target with coverage and how crowded they are |
| `operators(search)` | operators with their definitions |
| `results(search, dataset, min_sharpe, limit)` | what the agent already simulated in the target, with the statistics |
| `my_alphas(search, status, limit)` | your own alphas, only when every provider in use is ticked "sees my alphas" |
| `sql(query, *params)`, `tables()` | one `SELECT` over the research tables |
| `check(expression)` | why an expression cannot be simulated, or `""` |
| `simulate(expression, decay, neutralization, why)` | asks for a simulation |
| `sims()` | the session's simulations with their results |
| `note(text)` | keeps a finding; a finished session's notes are read by later research plans |
| `keep_tool(name, doc)` | keeps a function the program defined |
| `finish(summary)` | ends the session |

## Tools the agent builds for itself

When a program defines a function and calls `keep_tool`, the function's source is stored. Every later session
starts with it already defined, and the model is told which functions it has. The Code mode tab lists them with
their source; you can switch one off or delete it.

## The sandbox

The programs are written by a model, so they are not run by Python itself. `vault.agent.sandbox` parses a program
and walks it node by node; nothing is passed to `exec` or `eval`.

- The language: numbers, strings, f-strings, lists, dicts, sets, tuples, `if` / `for` / `while`, `def` and
  `lambda`, comprehensions, `try` / `except` / `finally`, and `math`, `stats`, `json`, `Counter`, `defaultdict`.
- Not in the language: `import`, classes, files, the network, `str.format`, any name that starts with an
  underscore, any attribute other than the usual methods of `str`, `list`, `dict` and `set`. The name of a tool
  or a built-in cannot be given to a variable, a function or an argument.
- Budgets per program: interpreter steps (`codemode.max_ops`), seconds (`codemode.max_seconds`), the size of
  what it builds, and the length of its output. A used-up budget ends the program; `try` / `finally` cannot
  catch it.
- Python cannot stop a built-in call that is already running. So no built-in is handed to a program as it is:
  `sorted`, `sum`, `print`, `==`, a dict key and the others first look at what they were given, and refuse what
  would take long: values nested deeper than 40 levels, a list that holds itself many times over, a comparison
  or a sort of millions of items, whole numbers of thousands of digits, `sum()` of lists.
- The database is opened read-only for a program, and a rule on that connection lets it read the research tables
  only. Identifiers of alphas on the platform read as empty. Your own alphas are readable only when every
  provider in use is one you allowed to see them. Joins are written with `ON`: SQLite does not ask the rule about
  the columns a `NATURAL` or `USING` join merges, so those words are refused. One text a query builds is at most
  1 MB.
- A program does not write anything. `simulate`, `note`, `keep_tool` and `finish` take text and numbers only and
  leave requests; the agent carries them out after the program ended.
- A kept tool is one `def` whose default values are constants. Loading it into a later session runs nothing; its
  body runs when a program calls it, inside that program's budgets.

An independent review of the sandbox (2026-12-11) found no way out of it: no file, no network, no object of the
agent. It did find a way to read hidden columns through `USING` joins, a way to end the agent's process (a
tuple nested 30,000 deep used as a key), and several ways to run or grow past the budgets. All of them are closed
and are tests now (`tests/test_sandbox.py`, `tests/test_codemode.py`). What remains true: the budgets are checked
between the steps of a program, so a single call that is slow in a way nobody has thought of would hold the agent
until it returns. It could not reach anything outside the sandbox.

## Simulations and limits

A simulation asked for by a program passes the same gate as every other one: syntax and operators, the analyst's
rules, duplicates, your diversity settings, the day's quota. It counts in the day's simulations. Nothing is
submitted, and code mode makes no platform call of its own.

Settings (`config/agent.yaml`, `codemode:`; the main ones are on the Settings tab): steps per session,
simulations per session and per step, LLM calls per day (its own budget), and `auto_sessions_per_day` (0 = only
the sessions you start).

## My research direction

On the Research tab you can type what you want researched ("low turnover alphas on fundamentals that hold for
weeks"). While a direction is active:

- every research plan gets it, ahead of the agent's own angles, and the session is recorded under it;
- every review reads its results against it;
- a code-mode session can be started on it with one button, and automatic sessions take it as their goal.

The table under the box shows, per direction, the sessions, simulations, finalists, best Sharpe and average
turnover so far. A direction needs an LLM provider: the offline playbook cannot read one.
