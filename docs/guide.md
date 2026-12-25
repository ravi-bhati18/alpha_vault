# Alpha Vault guide

## The idea

Alpha Vault has two halves that share one local database (`data/brain.db`).

1. The **vault** copies what your BRAIN account can see: the simulation settings, the operators, every
   dataset and data field for each region / delay / universe, your own alphas, your diversity. It only reads.
2. The **agent** uses that copy to research: it writes hypotheses, turns them into expressions, simulates
   them, studies the results, refines the promising ones and holds every finalist against an overfitting
   guard before calling it "ready". It never submits.

Everything is slow on purpose. The client sends about one request a second, reads the rate-limit headers the
API returns, honours `Retry-After`, and stops cleanly instead of hammering when something fails.

## Signing in

- **Dashboard**: press *Log in*. The password is used for one request and then dropped; it is never written
  to disk, the database or a log. With biometrics switched on, the page shows the link to complete it.
- **Files**, if you prefer the command line: a file `.brain_credentials` in your home folder containing
  `["email","password"]`, or `BRAIN_EMAIL` / `BRAIN_PASSWORD` in a `.env` file in your data folder (the installed app: *Open my data folder* in its
  window) or in the program folder (from source).
- The session lasts about 12 hours and is saved in your home folder as `.brain_vault_session.json`, so a
  restart does not ask again. That file is a live token: keep it private; delete it to force a fresh login.
- A rejected login is never retried automatically, because repeated attempts can lock an account.

## The dashboard

| Tab | What it is for |
| --- | --- |
| Overview | Today's simulations, the funnel, the data vault with **Sync data** and **Sync alphas**. (The **Sync** button at the top of every tab does both.) |
| Research | Your research direction (what you want researched, in your own words), and where the agent works: region, delay, primary universe, testing universes, data categories. |
| Research: Themes and competitions | What runs on the platform now (themes, your competitions), read from its announcements, and whether the agent follows it until its last day. "Use under-utilised fields only" is in the Research focus below it; see `docs/programs.md`. |
| Alphas: lists, filters, report | Three buttons with counts (Passed every check, Ready to submit, Being screened), filters by region and data category, a search box (field, data set, operator, alpha id), an order, Export CSV, and Report: what the last days of simulations found. See `docs/report.md`. |
| Research: Code mode | Sessions in which the model researches with small programs and builds its own tools. A wide search plans up to 1,000 expressions on 200+ fields of up to 10 datasets and queues them by belief and diversity; see `docs/codemode.md`. |
| Research: First looks | First looks at data fields never simulated: coverage per data category, signals found, the AI team. |
| Research: Idea library | The idea templates in use. |
| Alphas | Opens on *Ready to submit*: alphas that passed everything the agent can check (correlation is checked when you press the button). The list at the top switches to every other stage: being screened, tests in your other universes, queued, failed. |
| Robustness check | Stress tests and a final verdict (submit / hold / drop) before you submit by hand; see `docs/robustness.md`. |
| SuperAlpha | The SuperAlpha lab: selections counted with Run Selection, combos, simulations. |
| SPC | A prompt library and an output checker for the Systematic Prediction Challenge; see `docs/spc.md`. |
| Osmosis | Which of your submitted alphas get Osmosis points, and how many. It suggests; it writes only after you type a confirmation. See `docs/osmosis.md`. |
| AQP | Which of your alphas to tag for the Alpha Quality Project competition, with a description for each. It only suggests; see `docs/aqp.md`. |
| Settings | The agent's settings and optional LLM keys. Values set here override `config/agent.yaml`. |

What the agent did and why (the log) is at the end of *Overview*.

Sections with a small arrow fold. What you open or close is remembered in your browser.

## Robustness check

The last look before you submit an alpha yourself. Paste alpha ids on the tab (your hand-made alphas too), press
*Robustness check* on a row of the Alphas tab, or let the agent check its own finalists. Each alpha gets up to 20 test
simulations that change its conditions on purpose, and time tests on its daily PnL. Limits that are fixed
before the tests run give a rule verdict; an LLM then reads the scorecard and gives the final verdict. It may
be more careful than the rules, never less. The test simulations go first in the queue and count against
the daily quota. The limits are preferences in the *Settings* tab (group *Robustness check*), not platform
rules: set them before you rely on a verdict. Nothing is submitted. Details: `docs/robustness.md`.

On a day when the agent has no finalist, up to three automatic checks go to the best alphas that came close:
its near-finalists first, then your own unsubmitted alphas in the vault that have no failed check. The number
is on the tab (*with no finalists, check the best*); 0 means finalists only.

## Primary and testing universes

On *Research* each region has a **primary universe** (where the agent searches) and **Also test in** (other
universes of the same region). An alpha that is good in the primary universe is simulated again, unchanged
apart from the universe, in every ticked universe. A test that holds up is kept as a candidate of its own.
You can also type alpha ids of your own alphas to have them tested the same way.

How much of the Sharpe a test must keep is `guard.test_universe_keep` in the settings. It is a preference,
not a platform rule: set it to what you consider "still works".

## Region ALL (Region Agnostic alphas)

Region **ALL** on the Research tab is not a fifth region. It is BRAIN's Region Agnostic simulation: one
expression is run in USA, EUR, ASI and GLB at once (delay 1; universe LARGE, MEDIUM or SMALL), and the result
is a *parent* alpha without statistics of its own plus one *child* alpha per region.

- The agent reads the children. A candidate's Sharpe, fitness and alpha id are those of its **second best
  region**, because BRAIN takes a Region Agnostic alpha when at least two regions pass. The Alphas tab shows
  every region's Sharpe ("Region Agnostic: 2 of 4 regions pass").
- One such simulation takes the simulation slots of its children and counts as four in the daily limit.
- The agent researches region ALL only if you tick it. It is never picked automatically.
- A child is an alpha of its region: it can go through the Robustness check and it is in your vault with its
  own statistics. The parent is kept, but not counted in statistics.
- Data fields: a Region Agnostic simulation uses fields that exist in more than one region. A field that does
  not is refused by the platform, and the agent shows the platform's message.

The author could not run a Region Agnostic simulation against the live platform. The rules above are the
platform's Learn page ("Region Agnostic Alpha"); what the platform answers is shown as it comes.

## Your research direction and code mode

On the **Research** tab you can tell the agent what to look for: "low turnover alphas on fundamentals that hold
for weeks", "analyst revisions, no price reversal". While a direction is active, every research plan and review
follows it, and the table under the box shows what came of it. Pause it, close it, or add another; several take
turns.

**Code mode** (Research > Code mode) is research done with programs. You give a session a goal; the model then
works in steps, and each step is a small program that runs on your computer: it reads the fields of the target
and what was already simulated, counts and compares, checks expressions and asks for simulations, and reads the
results before it writes the next step. Functions it finds useful it keeps as its own tools for later sessions.
The programs run in a sandbox (no import, no file, no network, limits on steps and seconds), read research tables
only, and their simulations count like any others. Both need an LLM provider. More in `docs/codemode.md`.

A session you start is a **wide search** unless you choose "Free session". From one command or direction the
model picks up to 10 datasets, takes 200 or more data fields in them and writes up to 1,000 expressions, each
with its belief (1 to 5) that it shows a signal. The agent orders that plan, belief first and spread over fields,
constructions and datasets before anything repeats, queues it a few at a time so other work keeps its share of
the day, and moves what shows signals forward as results arrive. The model looks again at checkpoints, drops what
is dead and refines what works. Tick **show me the plan first** to approve a plan before anything is simulated;
you can drop a construction or a dataset from a plan at any time.

## LLM providers (optional)

The research agent asks an LLM for hypotheses and for a review of the results. This is the lane the agent
leans on most: half of the day's simulations are kept for it. Providers are tried in the order of
`research.providers` in `config/agent.yaml`: services with free keys (Gemini, Groq, OpenRouter, Cerebras),
optionally a local model through Ollama. With none of them, the agent plans from `knowledge/playbook.yaml`.
Keys go in the *Settings* tab or in `.env`; never in a config file. `vault llm status --test` makes one tiny
call to each provider.

Made for free keys:

- **Several keys are better than one.** Each service has its own limit per minute and per day. The agent
  spreads calls that come close together over the services, and when one says "rate limit" it rests for as long
  as that service asks (often a few seconds), not for a quarter of an hour.
- **Short prompts.** The plan prompt is cut to what a model needs, about half the tokens. A prompt that is
  still too long for one service (some free keys count tokens per minute) goes to the next one, and the size is
  remembered.
- **The Claude Code CLI is optional.** It is not in the list a new installation starts with. If Claude Code is
  installed on your computer, press **Add Claude Code CLI** on the Settings tab (AI providers), then **Save
  providers** and **Test**. It needs no API key: it uses your own Claude login (`claude auth login` in a
  terminal, once). How many requests you get is what your Claude plan allows; when it has none left, the next
  provider in your list answers. `research.claude_cli: false` hides it.

The switches are `research.free_pacing`, `research.compact_prompts` and `research.temperature`.

What is sent to an LLM: descriptions of data fields and operators, your settings, and the results of the
agent's own simulations. Use a provider only if you are comfortable with that.

## Your own order of research

Many people run this program. If all of them looked at the same data in the same order with the same forms,
they would find the same alphas, and alphas that are correlated with everybody else's are worth little.

So your installation draws one random number the first time the agent runs. It stays in your database and is
sent nowhere. From it come your installation's own tastes: which data categories and datasets it likes a
little more, which forms and which SuperAlpha filters it reaches for first, which member of a family of
similar fields it tries, and two research angles it gives the LLM for every session ("flows", "surprises
against expectations", ...). Results still decide what is followed up; the taste only decides where your
research starts and which of two equal choices comes first. Every 30 days the tastes are drawn again, so
nothing is avoided for ever.

`variety.enabled`, `variety.strength` and `variety.rotate_days` in `config/agent.yaml`, or the *Settings* tab.

## One step at a time

A data field is not given every template at once. With `lanes.style_plan: progressive`:

- a new field gets **one** simulation, with a pattern drawn by chance among those that fit it;
- only a result earns the next one, with a pattern of another family, one at a time;
- a field gets at most `lanes.style_max_per_field` (5) of them, and one that showed nothing is left alone;
- new fields are drawn over all data categories and datasets instead of taken from the top of a list, so a day
  of work is a spread of different data.

The same cap of five holds for the nugget and expand lanes (`diversity.max_sims_per_field`). The LLM research
lane tests a hypothesis with several expressions on its fields, so it has the wider cap of all lanes together
(`diversity.max_sims_per_field_per_day`).

## SuperAlpha lab

The lab starts from five combo expressions of the platform's own Learn pages (equal weight, two `combo_a`
modes, the information ratio, and one minus the highest correlation). Everything else is yours: the combos of
your own SuperAlphas, those you submitted first (`superalpha.history_prefer_submitted`), and what the LLM
writes from the Learn pages and your results. Its simulations go to *selections*: more filters per selection,
thresholds anywhere near the usual values, freely drawn mixes of data categories, and a selection that
overlaps an earlier one by more than 60 % is skipped (`superalpha.selection_variety: wide`,
`superalpha.max_overlap`).

If you have combo expressions of your own, put them in `knowledge/super_combos.yaml`:

```yaml
combos:
  - expression: |-
      stats = generate_stats(alpha);
      ts_ir(stats.returns, 500)
    rationale: Information ratio over two years.
```

## Your own knowledge

- `knowledge/playbook.yaml`: return mechanisms and the transformation that fits each kind of data.
- `knowledge/templates.yaml`: the template library of the nugget lane. A small starter set is included.
- `knowledge/regions/<REGION>.yaml`: optional rules for one region (settings to start from, datasets to try
  first, checks that are judged differently). None is included.
- `ideas/*.yaml`: idea templates for the no-LLM template mode.
- `notes/`: your own notes; the research agent can draw on them. Never part of the repository.
- `config/rules.yaml`: numbers of the platform (check limits and the like). They are marked for you to
  confirm; the program does not invent thresholds.

## Commands

The dashboard covers daily use. In a terminal, `vault` gives the same and more. The installed app has it next
to the window program (Windows: `"%LOCALAPPDATA%\Programs\Alpha Vault\vault.exe"`, Mac:
`"/Applications/Alpha Vault.app/Contents/MacOS/vault"`); from source it is `.venv\Scripts\vault` in the
program folder:

| Command | What it does |
| --- | --- |
| `vault dashboard` | The local dashboard. |
| `vault login` | Refresh the BRAIN session. |
| `vault sync settings,operators,datasets,datafields` | The catalogue. `--dry-run` shows the request count first. |
| `vault sync submitted` / `vault sync alphas` | Your alphas: first run is a backfill, later runs are incremental. |
| `vault sync all` | Everything, one job after the other. |
| `vault status` / `vault report` / `vault verify` | Counts and job states / summaries / local counts against the platform. |
| `vault analyze` | Parse every stored expression into fields, operators and parameters. |
| `vault learn` | Sync the newest alphas and rebuild your style model. |
| `vault agent run` / `pause` / `resume` / `stop` / `status` | The agent without the dashboard. |
| `vault super start` / `stop` / `status` / `count` | The SuperAlpha lab. |
| `vault llm status --test` | Every LLM provider in the chain. |
| `vault version` / `vault update` | The installed version; install the latest release. |

Every `sync` takes `--dry-run` and `--limit N`, and continues from where it stopped.

## Where things are

| Path | Content |
| --- | --- |
| `data/brain.db` | The database (SQLite). Open it with any SQLite tool; DuckDB can read it too. |
| `data/raw/` | Untouched API responses, compressed. Tables can be rebuilt from them. |
| `logs/` | Request and agent logs, without secrets; e-mail addresses are masked. |
| `.env` | Optional keys. Never commit it. |
| `config/` | Defaults you may edit. An update keeps an edited file and writes the new default as `<name>.new`. |

Back up `data/` if you care about the history; an update never touches it, but a disk can fail.

## Safety design

- **Allow-list in the client** (`src/vault/client/guard.py`): every request is checked against explicit
  method and path routes before it reaches the network. Other hosts, path tricks and any `/submit` path are
  refused. Redirects are not followed.
- **Throttle** (`throttle.py`): local caps plus the server's `x-ratelimit-*` headers.
- **Retries**: 429, 5xx and network errors back off with jitter, a capped number of times, then the job stops
  with its progress saved. A 401 means one new login, then stop.
- **Daily quota** for simulations (`quota` in `config/agent.yaml`).
- **Overfitting guard** (`src/vault/agent/guard.py`): a hidden test period, a deflated Sharpe, support from
  other implementations of the same hypothesis, a parameter plateau, stability over the years, other
  universes, and the retention your own submitted alphas showed out of sample. Its thresholds are
  preferences in `config/agent.yaml`, not platform rules.
