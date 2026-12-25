# Changes

## 0.8.0

- **Fixed: only SuperAlphas were simulated.** Start on the SuperAlpha tab started the agent as "lab only" when no
  agent was running; the top of the page then said Running, Start agent was disabled, and no regular alpha was
  simulated until Stop and Start were pressed. Now the top says "SuperAlpha lab only · regular alphas are off",
  and Start regular alphas switches them on in the running agent within seconds; the lab keeps running.
- **Fixed: syncing your alphas again read the whole history (hours).** The later runs asked the platform for
  alphas "modified since the last sync". On 22 Dec 2026 the platform did not apply that filter and returned
  341,007 alphas in 3.9 hours. New alphas are now read by their creation date, the way the full download walks
  the history. The "modified since" pass is still asked, and ends after one request when an alpha comes back
  that is older than the date asked for (the run then says so). A sync with nothing new is a handful of
  requests. A sync of the older kind that was stopped half way is not continued.
- **A tag with the data category.** Every alpha the agent simulates gets one more tag: the data category of its
  main field (analyst, fundamental, sentiment ...), as BRAIN names it. Alphas simulated earlier that passed
  their checks get it added; their own tags and descriptions stay. `properties.category_tag`,
  `category_tag_format` and `category_backfill` (passed | all | off) in `config/agent.yaml`.
- **Alphas tab: passed alphas are one press away.** Three buttons with their counts: Passed every check, Ready to
  submit, Being screened. If nothing is ready yet the tab opens on Passed every check. New: a Data category
  column, filters by region and data category, a search box (field, data set, operator or alpha id), an order
  (Sharpe, fitness, score, turnover, newest), and Export CSV of the list as filtered.
- **Report (Alphas tab, and `vault agent report --days N`).** What the last days of simulations found, readable in
  a minute: totals, the best alphas that passed, results by data category and by region, the checks that failed
  most, the errors, the queue, and a few observations drawn from those counts. Download as a text file.
  Counts of your vault only: no platform call, no model call. See `docs/report.md`.
- **Claude with an API key.** New provider `claude_api` (Settings > LLM providers > Add a provider): paste a key
  from the Claude Console, press Save key and Test. It talks to the Claude Platform's Messages API directly; the
  model is `claude-opus-5-6` unless you set another (`claude-sonnet-5-6`, `claude-haiku-5-5`; Load models lists
  what your key has). The Claude Code CLI provider, which uses a Claude login and no key, is still there.
- **AQP descriptions.** The writer now gets each field's full note, the platform's definition of every operator
  used, which side is bought and what the settings do; it must name every data field, go through the operators
  from the inside out, and leave performance numbers out. Each text is checked and sent back with what is wrong,
  two times at most. See `docs/aqp.md`.
- **Fewer simulations lost to refused expressions.** An input name the operator does not have (seen:
  `ts_decay_exp_window(x, d, decay=0.85)`, the input is `factor`) is caught before simulating. An input the
  platform asks for by name although the definition shows a default (seen 89 times:
  `jump_decay(x, d)` > "Required attribute sensitivity must have a value") is learned from the refusal and
  not queued again without it.

## 0.7.0

- **The agent follows what runs on the platform now (Research tab).** It reads the theme announcements and the
  list of your competitions that the platform sync already downloads: the name, the first and last day, the
  region, delay and universe, whether under-utilised fields are required, and the recommended datasets. A running
  one is followed: its markets are researched too, its field rule holds, its recommended datasets are drawn twice
  as often, and the model is told about it. The day after its last day all of that is gone by itself. The new
  card "Themes and competitions running now" lists them with their source; Stop following takes one out, and
  one switch decides whether new ones are followed by themselves (on in this edition). The agent still never
  submits and never enters a competition. See `docs/programs.md`.
- **"Use under-utilised fields only" (Research tab > Research focus).** One switch; targets, data categories and
  neutralizations stay as you set them. With it on the agent draws only fields BRAIN marks Underutilized and
  queues an expression only when every data field in it is one (the grouping fields such as industry or country
  are allowed beside them; price and volume fields are not). The flag is downloaded with the data fields; a
  market without flags yet is downloaded again by the agent in the background. The free list now uses the same
  flag, as BRAIN's announcement of 2026-12-09 says.
- **Fixed: "the agent runs on older code" after every restart.** The notice compared the wrong value once a
  code-mode session existed. It now shows only when the program really changed.
- **Fixed in code mode.** A goal or direction that names a market ("EUR TOP800 delay 1") runs there, also outside
  your focus, and stops with the reason when the vault has no data for it (it used to run in another region). An
  `import` line no longer ends a step. `sims()` returns up to 1,000 results (it stopped at 200, so every review
  saw the same number). Expressions are checked when they are planned, not only when queued; numbers such as
  `1e-6` are written out. A planning step that broke gets one more try, and a search whose plan is simulated ends
  instead of reviewing again.
- **Fixed at sign-in.** A correct email and password could end in "sign-in failed" when a second request right
  after it was refused: the session is now saved from the sign-in's own answer. A biometrics step that was left
  waiting can be started over. A password with unusual characters no longer breaks the request. A robot check by
  BRAIN (reCAPTCHA) is named as such, and the email you typed stays in the form.
- **Claude Code CLI in one press.** When the CLI is not one of your providers, the Research tab and Settings >
  LLM providers show "Use the Claude Code CLI": it becomes the first provider and the others stay as a fallback.
  It uses your own Claude login, no API key.
- Restart the dashboard and the agent once after updating (the data fields get a new column). The Underutilized
  flags of the markets the agent works in are downloaded by the agent itself, one market at a time;
  `vault sync datafields --full` downloads every market again.

## 0.6.0

- **Wide search (Research > Code mode).** A code-mode session now plans a whole batch from one command or one
  research direction. The model says what the command asks for, reads the datasets of the target and picks up to
  10, takes 200 or more data fields in them, and writes up to 1,000 expressions: constructions ("families") times
  fields, each with its belief from 1 to 5 that it shows a signal. That is a plan, not a queue. The agent orders it,
  belief first and spread over fields, families and datasets before anything comes a second time, and feeds the
  simulation queue from it a few at a time: 60% of the simulations while other work waits, every slot when nothing
  else does, at most 2,000 a day.
- **The plan learns as it runs.** After every 50 results what is left is ordered again: a family or a dataset that
  shows signals moves forward, one that shows nothing moves back. After every 200 the model looks at the numbers,
  drops what is dead, adds refinements of what works, and at the end writes the summary; its notes become lessons
  for later research.
- **You stay in control.** The tab shows the datasets with the reason for each, the families with their results,
  and what is next in the plan. Drop a family or a dataset with one button. Tick "show me the plan first" and
  nothing is simulated before you press Queue the plan. "Free session" (the step-by-step kind of 0.5.0) is still
  there; `codemode.wide.default: false` makes it the default again.
- Every simulation of a plan passes the ordinary gate and counts in the day's simulations. An expression that
  hits a daily cap of the diversity settings is not lost: it waits for the next day.
- New tool for every code-mode session: `dataset_info(dataset_id)`, one dataset in full.
- Fixed in the sandbox: `counts[f(x)] += 1` called `f` twice. An item changed in place is now worked out once.
- All limits are settings (`codemode.wide`, the main ones on the Settings tab). See `docs/codemode.md`.
- Restart the dashboard and the agent once after updating: the plan has a new table.

## 0.5.0

- **Code mode (Research > Code mode).** A new way for the agent to research: the model works in steps, and each
  step is a small program that runs on your computer against the vault. A program can read the data fields of the
  target, the operators and everything the agent has already simulated, count and rank with its own code, check
  expressions and ask for simulations; the results are in front of the model when it writes the next step. A
  function it wants again it keeps: the agent builds its own tools, and the tab lists them with their source
  (switch one off or delete it there). The programs run in the vault's own sandbox: a small part of Python with
  no import, no file and no network, a budget of steps and seconds, and read-only access to research tables.
  Simulations pass the same gates as all others and count in the day's simulations. You start a session with a
  goal in your own words; `codemode.auto_sessions_per_day` lets the agent start them itself. See `docs/codemode.md`.
- **My research direction (Research tab).** Type what you want researched, for example "low turnover alphas on
  fundamentals that hold for weeks". While a direction is active, every research plan, every review and every
  code-mode session follows it, and the table under the box shows what was done under it: sessions, simulations,
  finalists, best Sharpe, average turnover. Several directions take turns. A direction needs an LLM provider.
- **AQP lab (new tab).** For the Alpha Quality Project competition: it suggests which of your alphas to tag and
  writes the description of each (Idea / Rationale for data used / Rationale for operators used). It takes your
  alphas that fit the pool you set, ranks each inside that pool on what was measured, has a model you allowed to
  see your alphas rate the idea behind the best dozen, and picks different ideas. It reads the vault only: no
  platform call, nothing changed there; tagging and pasting stay yours. The competition's FAQ needs your BRAIN
  sign-in, so you paste it on the tab and the model reads it with your alphas. See `docs/aqp.md`.
- Code mode and the AQP lab have their own LLM call counts; they do not use up the research lane's.
- The sandbox of code mode was reviewed by a second, independent pass before this release. It found no way out of
  the sandbox; what it did find (a join that read hidden columns, a value that could end the agent's process,
  programs that ran or grew past their budgets) is closed and covered by tests. `docs/codemode.md` says what the
  sandbox holds and what it does not.

## 0.4.0

- **Region ALL is understood as what it is: a Region Agnostic simulation.** One simulation runs the expression in
  USA, EUR, ASI and GLB and gives a parent alpha without statistics and one alpha per region. Before, the agent
  read only the parent and called every such result weak. Now it reads the regional alphas, keeps all of them in
  your vault, and judges the candidate on its **second best region**, because BRAIN takes a Region Agnostic
  alpha when at least two regions pass. The Alphas tab shows every region's Sharpe. Such a simulation takes the
  slots of its children, is sent alone (not in a batch) and counts as four in the daily limit. Region ALL is
  never chosen for you: it is researched only if you tick it on the Research tab. A regional child can be put
  through the Robustness check like any alpha of that region; the parent is left out of statistics.
  Not checked against the live platform by the author: if BRAIN refuses the simulation, its own message is
  shown on the candidate.
- **Research writes new things instead of the same things.** The plan prompt now lists the expressions already
  simulated on the dataset, with their Sharpe, and asks for another construction. When half or more of a plan
  is refused (unknown operator, wrong inputs, already simulated), the model is told why, once, and writes
  replacements. The real reason of a refusal is logged (it used to read "already simulated" for everything).
  `negate(x)` is rewritten to BRAIN's `reverse(x)` instead of being thrown away.
- **SuperAlpha combos written by an LLM stop failing on BRAIN.** Harmless slips are put right before the
  simulation (`stats` used but never defined, `combo_a(alpha=alpha, ...)`, numbers like `1e-6`), and what BRAIN
  refused is stopped locally (per-day `reduce_*` values mixed with per-alpha weights, statistics read from a
  name that is not `generate_stats(alpha)`).
- **Robustness check on a day without finalists.** Up to three automatic checks a day now go to the best alphas
  that came close: the agent's near-finalists first, then your own unsubmitted alphas without a failed check.
  The number is on the tab ("with no finalists, check the best"); 0 = finalists only.
- **Claude Code CLI as an AI provider.** Settings tab, AI providers: **Add Claude Code CLI**. No API key: it
  uses the Claude login of the Claude Code installed on your computer, and as many requests as your plan
  allows. The tab shows whether Claude Code was found.
- **Faster sync.** Alphas: the first pages of the next date windows are fetched together (they were fetched
  one behind the other; in a measured run that was 449 of 1,525 requests), and submitted alphas are paged in
  parallel like the others. Data fields: a large dataset of a market that does not come whole (region ALL) is
  asked for in one request instead of 50 fields at a time, with the paged download as the way back. The
  platform's own limit of 30 requests a minute stays the ceiling.
- **A Sync button at the top** of every tab: one press brings alphas and data up to date and shows how far it
  is. The two buttons on Overview are still there.
- **Buttons.** A pressed button shows that its request is on the way and cannot be pressed twice. The page's
  5-second refresh no longer redraws under your finger (a redraw between press and release lost the click) and
  leaves the page alone when nothing changed. Cards, the header, dialogs and buttons have depth; buttons answer
  to hover, press and keyboard focus.
- **SPC.** A prompt whose test was running when the dashboard closed is released ("Press Test again") instead of
  staying on "testing" for good. An empty answer of a model is a failed test, not an output. The character
  counter uses the real limit.
- A logged-out agent writes "Saved session has N s left" once, not every half minute.

## 0.3.2

- **Fixed: "Check for updates" on Windows stopped with "the program folder is in use".** The app started the
  installer from inside its own program folder, and Windows does not replace a folder a running program works
  in: the installer itself was what kept it in use. The installer now works from the temp folder, the app no
  longer sits in its program folder, and a browser that was opened by an older version (and still has that
  folder as its own) no longer stops an update either.
- If an update of 0.3.0 or 0.3.1 stopped with that message: press **Check for updates** again. This version's
  installer gets through.

## 0.3.1

- **Sync data is minutes, not hours.** The data fields of a market (region, delay, universe) now come in one
  request instead of one request per 50 fields: about 50 requests for the whole catalogue where there were
  11,400. Every answer is checked against the dataset list; a market the platform does not hand over whole,
  or a dataset whose number of fields differs, is downloaded the old way, 50 at a time.
- Every universe now has its own coverage and alpha counts for its fields (before, the other universes of a
  region took them from the one that was downloaded).
- If you changed `config/settings.yaml` yourself, add `bulk: true` under `datafields:` (the new file is next to
  yours as `settings.yaml.new`).

## 0.3.0

Made for many people on free AI keys.

- **Your own order of research.** Every installation draws one random number at its first run (kept in your
  database, sent nowhere) and gets its own taste for data categories, datasets, forms and SuperAlpha filters,
  and its own research angles for the LLM. Two people running the program no longer look at the same fields in
  the same order.
- **One step at a time.** A data field gets one simulation; only a result earns the next one, at most five. New
  fields are drawn over all data categories instead of taken from the top of a list.
- **The LLM research lane comes first** and works better on free keys: half of the day's simulations are kept
  for it; prompts are about half as long; a provider that reports a rate limit rests for as long as it asks
  instead of a quarter of an hour; a prompt too long for one provider goes to the next; calls that come close
  together are spread over the providers. The Ideas tab asks your AI providers too.
- **No Claude CLI.** The provider list starts with the free services. (It can be switched back on in
  `config/agent.yaml`.)
- **SuperAlpha lab.** It starts from five combo expressions of the platform's own Learn pages; the rest comes
  from the combos of your own SuperAlphas (submitted ones first) and from the LLM. Selections are far more
  varied. Your own combos can go in `knowledge/super_combos.yaml`.
- **Downloads.** The data fields of the regions you research are downloaded first, so the agent can start
  while the rest is still coming.
- Fixed: the daily number of sign flips for earlier results was not counted in the first hours after midnight UTC.

If you changed `config/agent.yaml` yourself, the update keeps your file and writes the new one next to it as
`agent.yaml.new`: copy the settings you want from there.

## 0.2.0

Alpha Vault is now an app you install.

- **Windows:** `AlphaVault-windows-x64-setup.exe` installs it for your user account, with Start menu and Desktop
  shortcuts and an entry under Installed apps. **Mac:** a `.dmg` for Apple Silicon and one for Intel.
- Python is inside the app. Nothing else to install, and no download at the first start (the zip edition needed
  Python on the computer and installed its packages from the internet, which could stop half way).
- A small window is the program: Open dashboard, Check for updates, Open my data folder, Quit.
- Your database, logs, keys and settings live in your own data folder, outside the program, so an update or an
  uninstall never touches them.
- Updates: the Windows app downloads the new setup, checks its checksum and installs it; the Mac app opens the
  release page.
- The zip edition is still attached to every release, for developers and for computers that have Python.

## 0.1.1

The first version with a release to download.

- Runs on Python 3.11: one line only Python 3.12 accepted stopped the program from starting there.
- The tests run on GitHub for every push, on Python 3.11 and 3.12.
- The dashboard of an installed copy uses port 8780 (named in `app.json`).

## 0.1.0

First public version (no release to download).

- Local vault: settings options, operators, datasets, data fields, your alphas and your diversity, in one
  SQLite file on your computer, with the raw API responses archived next to it.
- Alpha agent: research plans from an LLM (or an offline playbook), simulation within a daily quota,
  an overfitting guard before "ready", research lanes, a SuperAlpha lab. It never submits.
- Primary and testing universes: an alpha that is good in your primary universe is simulated unchanged in
  the other universes you tick.
- Robustness check: before you submit an alpha by hand, up to 20 test simulations (rank and sign test, extra
  days of lag, changed parameters, other universes, the other delay, a second region) and time tests on its
  daily PnL. Limits set beforehand give a rule verdict; an LLM gives the final one and may only be more
  careful. Its simulations go first in the queue. See `docs/robustness.md`.
- Osmosis lab: for a region and delay it reads your submitted alphas and their Osmosis points, scores each
  alpha (investability-constrained Sharpe, how it held up, turnover), compares their daily PnL so that one idea
  is paid once, spreads the points over data categories and datasets, and an LLM gives the final split with a
  reason per alpha. It only suggests; points are written to BRAIN only after you type a confirmation, one
  request per alpha with nothing but the points, and the previous points can be put back. See `docs/osmosis.md`.
- SPC: a test run uses Gemini with Google Search and, when Gemini does not answer, the next LLM provider of
  your list (Claude with web search, the others without, which the prompt's note says).
- Dashboard at http://127.0.0.1:8780: Overview, Research (sessions, first looks, idea library), Alphas,
  Robustness check, SuperAlpha, SPC, Osmosis, Settings. Long explanations and secondary tables fold; settings
  are grouped and searchable.
- `Alpha Vault.exe`: one file to double-click. It installs on the first start, starts the dashboard without a
  console window, stays as an icon near the clock, and offers a newer release when there is one.
  Installer, start and update files for a console as well; `vault version` and `vault update`.
