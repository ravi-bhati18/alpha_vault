# Alpha Vault

A local research vault and alpha agent for a [WorldQuant BRAIN](https://platform.worldquantbrain.com) account.
It runs on your own computer, with your own account, and keeps everything it reads in one local database.

- **Vault**: copies your account's research data into a local SQLite database: simulation settings, operators,
  datasets, data fields, your alphas and your diversity. Read-only, slow and polite to the API, resumable.
- **Alpha agent**: plans research from what the data fields mean and from your own track record, simulates
  within a daily quota, refines, and screens alphas up to "ready to submit" behind an overfitting guard.
- **Dashboard**: a local page at `http://127.0.0.1:8780` to watch and steer all of it.

**Alpha Vault never submits an alpha.** Submitting is always your own step on the BRAIN site.

> This is an independent, unofficial tool. It is not made, endorsed or supported by WorldQuant. You need your
> own BRAIN account, and you are responsible for using it within the platform's terms and rate limits.

## What it sends, and what it keeps

- It talks to the BRAIN API with your account, and to the LLM services you choose to configure (optional).
  The update check asks GitHub for the latest release. Nothing else leaves your computer.
- Your database, raw API responses and logs stay in the `data/` and `logs/` folders of the program folder.
  Your saved session is in your home folder (`.brain_vault_session.json`). None of these are part of this
  repository, and the `.gitignore` keeps them out.
- The HTTP client has an allow-list built in: read requests, the login, starting and reading simulations,
  writing the tag and description of alphas the agent itself simulated, and (only after you type a confirmation
  on the Osmosis tab) the Osmosis points of your submitted alphas. Anything else, including every `/submit`
  path, is refused before it reaches the network.

## Install (Windows)

1. Install [Python 3.11 or newer](https://www.python.org/downloads/) and tick **Add python.exe to PATH**.
2. Download `alpha-vault-<version>.zip` from the [Releases](../../releases) page and unpack it into a folder
   you will keep, for example `C:\AlphaVault`. Your data will live inside that folder.
3. Double-click **Alpha Vault.exe**. On the first start it asks to install: it creates the program's own
   Python environment in that folder, installs its packages (this needs the internet) and adds an
   **Alpha Vault** shortcut to the Desktop and the Start menu.
4. From then on **Alpha Vault** starts the dashboard and opens it in your browser. Its icon sits in the
   notification area near the clock: right-click it to open the dashboard, check for updates, or stop.

`Alpha Vault.exe` is a small starter (source: `tools/launcher.cs`, built with the C# compiler that is part of
Windows). It is not signed, so Windows may show "Windows protected your PC" the first time: *More info*, then
*Run anyway*. If you prefer not to run it, **Install Alpha Vault.cmd** and **Start Alpha Vault.cmd** do the same
in a console window.

## First steps

1. Press **Log in** at the top of the dashboard and sign in with your BRAIN account. The password is used
   for that one request and is not stored. If your account uses biometrics, the page gives you the link to
   complete it.
2. On **Overview**, under *Data vault*, press **Sync data** (settings, operators, datasets, data fields).
   The first run takes hours because it is deliberately slow; it can be stopped and continued.
3. Press **Sync alphas**. The agent learns your research style from your own alphas.
4. On **Research**, choose where the agent works (region, delay, primary universe, and the universes good
   alphas are also tested in), then press **Start agent**.
5. Finished alphas appear on **Alphas** (the view *Ready to submit*). Look at them, check correlation, and
   submit by hand on BRAIN.

Optional: add LLM keys under **Settings** (or in a `.env` file, see `.env.example`). Without any LLM the
agent still works from the offline playbook in `knowledge/playbook.yaml`.

More detail: [docs/guide.md](docs/guide.md).

## Update

Alpha Vault looks for a newer release when it starts and asks whether to install it; *Check for updates* in
the menu of its icon does the same on request. By hand: close Alpha Vault, then double-click
**Update Alpha Vault.cmd** (or run `vault update`). The update downloads the latest release from this
repository and replaces the program files. It never touches `data/`, `logs/`, `.env`
or your settings; a file in `config/` that you edited by hand is kept, with the new default written next to
it as `<name>.new`. The dashboard shows a note at the top when a newer version exists.

## Uninstall

Run `.venv\Scripts\python tools\shortcuts.py --remove` in the program folder to remove the two shortcuts,
then delete the folder. Your saved session is the file `.brain_vault_session.json` in your home folder.

## From source (developers, macOS, Linux)

Alpha Vault is written and tested on Windows. From source it is plain Python and should run elsewhere, but
that is not tested.

```bash
git clone <this repository>
cd <the folder>
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # .venv/bin/python on macOS / Linux
.venv/Scripts/python -m pytest -q                   # the tests use a fake server, no network
.venv/Scripts/vault dashboard
```

A folder with a `.git` folder is a development folder: update it with `git pull`, not with `vault update`.

Releases: set the number in `VERSION`, push a tag `v<number>`, and the *release* workflow runs the tests,
builds the launcher (`tools/build_launcher.py`) and the zip (`tools/build_release.py`) and publishes it.
Installed copies then offer the update the next time they start.

## Layout

```
src/vault/client/      HTTP client: allow-list, throttle, login, retries
src/vault/jobs/        sync jobs (settings, operators, datasets, data fields, alphas, diversity, ...)
src/vault/agent/       the alpha agent: research, lanes, overfitting guard, SuperAlpha, robustness and Osmosis labs
src/vault/dashboard/   the local dashboard (one page, standard library server)
src/vault/update.py    version and updates of an installed copy
tools/                 launcher source and build, release zip, shortcuts
db/migrations/         the database schema, plain SQL, applied automatically
config/                settings.yaml (throttle), agent.yaml (the agent), rules.yaml (platform numbers)
knowledge/, ideas/     playbook, template library, idea templates: edit them freely
tests/                 mocked HTTP, no network
data/, logs/           yours, local only, never in git
```
