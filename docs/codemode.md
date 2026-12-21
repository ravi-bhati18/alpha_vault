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
| `sims(limit=1000, best_first=False)` | the session's simulations with their results (all of them; best Sharpe first on request) |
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

## Wide search

A session is a **wide search** unless you choose "Free session" on the tab (or set `codemode.wide.default: false`).
A free session asks for a few simulations at a time. A wide search plans a whole batch from one command or one
research direction:

1. **It understands the command.** The model first says what the command asks for in terms it can build:
   "low turnover" means slow data, long windows, decay.
2. **It picks datasets, ten at most.** It reads the datasets of the target with several searches, opens the ones
   that could fit (`dataset_info`: description, fields by type, sample fields, what the agent already simulated
   there) and takes them with `pick_dataset(id, why)`. The engine refuses the eleventh.
3. **It takes many fields, 200 or more.** It reads the fields of every picked dataset. A plan with fewer fields is
   launched only when the model says why there are no more that fit; the reason is shown on the tab.
4. **It writes the expressions, a thousand at most.** Several constructions ("families") times the fields, written
   with loops. Every expression goes in with `plan(expression, belief, family, why)`: belief is 1 to 5, the model's
   own estimate of how likely the expression shows a signal that fits the goal. One field can be in six
   expressions at most, so a few fields cannot take the plan. Every expression is checked when it is planned
   (syntax, operators, the field exists and is a signal, its dataset is picked).
5. **The agent orders the plan and queues it.** Not the model, and not all at once:
   - *Belief first.* An expression's place is its belief, a little higher for a field the agent never simulated
     in this target.
   - *Diversity before repeats.* Each time a field, a family or a dataset is taken, the next expression with the
     same one moves back. So the head of the plan is the best belief of every field, family by family, dataset by
     dataset, before anything comes a second time.
   - *Evidence.* After every 50 results the rest of the plan is ordered again: a family or a dataset that shows
     signals more often than the session's average moves forward, one that shows nothing moves back.
   - *A few at a time.* Thirty expressions of a plan are in the simulation queue at once. While other work waits
     there, a plan takes 60% of the simulations; when nothing else waits it takes every slot; all wide searches
     together stay under 2,000 a day. What is left goes on the next day.
6. **The model looks again.** After every 200 results it gets the numbers by family and by dataset and the best
   results. It can `drop()` a family or a dataset that is dead, `plan()` refinements of what works, and note what
   it learned. When the plan is through it writes the summary; its notes become lessons for later research.

On the tab a wide search shows its datasets with the reason for each, its families with expressions, simulated,
signals and best Sharpe, what is next in the plan, and what the queue is doing. You can **drop** a family or a
dataset yourself. With **show me the plan first** nothing is simulated until you press **Queue the plan**.

Every simulation of a plan passes the ordinary gate. Two things follow. An expression the gate refuses (the same
idea was simulated before, the analyst knows it fails) is marked refused and costs nothing. An expression that
hits a daily cap of the diversity gate (one dataset's share of the day, simulations per field per day) is not
lost: it waits for the next day.

Settings (`codemode.wide`): `max_datasets` 10, `min_fields` 200, `max_expressions` 1000, `max_per_field` 6,
`share_of_slots` 0.6, `max_sims_per_day` 2000, `ask_first`, and for the pace `plan_steps` 6, `review_steps` 4,
`review_every` 200, `reorder_every` 50, `queue_ahead` 30, `priority` 82. The main ones are on the Settings tab.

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
