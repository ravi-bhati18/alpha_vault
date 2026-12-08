# Changes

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
