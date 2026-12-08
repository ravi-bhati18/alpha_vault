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
| Overview | Today's simulations, the funnel, the data vault with **Sync data** and **Sync alphas**. |
| Research | Where the agent works: region, delay, primary universe, testing universes, data categories. Start, pause, stop. |
| Research: First looks | First looks at data fields never simulated: coverage per data category, signals found, the AI team. |
| Research: Idea library | The idea templates in use. |
| Alphas | Opens on *Ready to submit*: alphas that passed everything the agent can check (correlation is checked when you press the button). The list at the top switches to every other stage: being screened, tests in your other universes, queued, failed. |
| Robustness check | Stress tests and a final verdict (submit / hold / drop) before you submit by hand; see `docs/robustness.md`. |
| SuperAlpha | The SuperAlpha lab: selections counted with Run Selection, combos, simulations. |
| SPC | A prompt library and an output checker for the Systematic Prediction Challenge; see `docs/spc.md`. |
| Osmosis | Which of your submitted alphas get Osmosis points, and how many. It suggests; it writes only after you type a confirmation. See `docs/osmosis.md`. |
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

## Primary and testing universes

On *Research* each region has a **primary universe** (where the agent searches) and **Also test in** (other
universes of the same region). An alpha that is good in the primary universe is simulated again, unchanged
apart from the universe, in every ticked universe. A test that holds up is kept as a candidate of its own.
You can also type alpha ids of your own alphas to have them tested the same way.

How much of the Sharpe a test must keep is `guard.test_universe_keep` in the settings. It is a preference,
not a platform rule: set it to what you consider "still works".

## LLM providers (optional)

The research agent asks an LLM for hypotheses and for a review of the results. Providers are tried in the
order of `research.providers` in `config/agent.yaml`: Claude through the Claude CLI (`vault llm login`), then
services with free tiers (Gemini, Groq, OpenRouter, Cerebras), optionally a local model through Ollama. With
none of them, the agent plans from `knowledge/playbook.yaml`. Keys go in the *Settings* tab or in `.env`; never
in a config file. `vault llm status --test` makes one tiny call to each provider.

What is sent to an LLM: descriptions of data fields and operators, your settings, and the results of the
agent's own simulations. Use a provider only if you are comfortable with that.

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
