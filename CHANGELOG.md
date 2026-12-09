# Changes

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
