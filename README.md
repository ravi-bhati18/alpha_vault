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
- Your database, raw API responses and logs stay in the `data` and `logs` folders of your data folder (see Install).
  Your saved session is in your home folder (`.brain_vault_session.json`). None of these are part of this
  repository, and the `.gitignore` keeps them out.
- The HTTP client has an allow-list built in: read requests, the login, starting and reading simulations,
  writing the tag and description of alphas the agent itself simulated, and (only after you type a confirmation
  on the Osmosis tab) the Osmosis points of your submitted alphas. Anything else, including every `/submit`
  path, is refused before it reaches the network.

## Install

Download the file for your computer from the [latest release](../../releases/latest) and install it. Python is
inside the app: nothing else is needed, and nothing is downloaded at the first start.

- **Windows:** `AlphaVault-windows-x64-setup.exe`. Windows warns that it does not recognise the app, because it is
  not signed: choose **More info**, then **Run anyway**. It installs for your user account only (no administrator
  rights), adds **Alpha Vault** to the Start menu and the Desktop, and starts it.
- **Mac:** `AlphaVault-macOS-arm64.dmg` for Apple Silicon (M1 or later), `AlphaVault-macOS-x86_64.dmg` for an
  Intel Mac. Open it and drag **Alpha Vault** into Applications. The first time, macOS will not open it because it
  is not signed: open **System Settings > Privacy & Security**, scroll down, and choose **Open Anyway**.
  The Mac app is built and started on GitHub's Macs for every release, but nobody has used it by hand yet:
  please report what you see.

**Alpha Vault** opens a small window and the dashboard in your browser. The window is the program: *Open dashboard*,
*Check for updates*, *Open my data folder*, *Quit*. Quit stops the dashboard; an agent you started keeps running
until you stop it on the dashboard.

Where your things are (database, logs, keys, settings), outside the program so that updates never touch them:

| System  | Your data folder                              |
|---------|-----------------------------------------------|
| Windows | `%LOCALAPPDATA%\Alpha Vault`                  |
| macOS   | `~/Library/Application Support/Alpha Vault`   |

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

Alpha Vault looks for a newer release when it starts and asks whether to install it; *Check for updates* in its
window does the same on request. On Windows it downloads the new setup, checks it against the checksum GitHub
publishes, and runs it: the program is replaced and starts again. On a Mac it opens the release page: download
the new `.dmg` and drag the app into Applications again. Your data folder is not touched; a file in its `config`
folder that you edited by hand is kept, with the new default written next to it as `<name>.new`. The dashboard
shows a note at the top when a newer version exists.

## Uninstall

Windows: **Settings > Apps > Installed apps > Alpha Vault > Uninstall** (or `Uninstall Alpha Vault.exe` in the
program folder). It asks whether your data folder goes as well; the default is to keep it. Mac: move the app from
Applications to the Bin, and delete the data folder above if you want it gone. Your saved session is the file
`.brain_vault_session.json` in your home folder.

## From source (developers, Linux)

The program is plain Python (3.11 or newer). The installed apps above are this code packed with its own Python.

```bash
git clone <this repository>
cd <the folder>
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # .venv/bin/python on macOS / Linux
.venv/Scripts/python -m pytest -q                   # the tests use a fake server, no network
.venv/Scripts/vault dashboard                       # or: python -m vault.desktop  (the window)
```

From a folder, the settings and the data live in that folder (`data/`, `logs/`, `.env`). A folder with a `.git`
folder is a development folder: update it with `git pull`. The release also carries `alpha-vault-<version>.zip`,
the same source for a computer that has Python: unpack it, run **Install Alpha Vault.cmd** once, then
**Alpha Vault.exe** or **Start Alpha Vault.cmd** (Windows); it updates itself with `vault update`.

Releases: set the number in `VERSION`, push a tag `v<number>`, and the *release* workflow runs the tests, packs
the apps with PyInstaller (`tools/build_app.py`: the Windows setup from `tools/setup.cs`, the Mac disk images),
builds the source zip and publishes all of it. Installed copies then offer the update the next time they start.
To build the app of your own system: `python -m pip install -e ".[build]"`, then `python tools/build_app.py`.

## Layout

```
src/vault/client/      HTTP client: allow-list, throttle, login, retries
src/vault/jobs/        sync jobs (settings, operators, datasets, data fields, alphas, diversity, ...)
src/vault/agent/       the alpha agent: research, code mode, lanes, overfitting guard, SuperAlpha, robustness, Osmosis and AQP labs
src/vault/dashboard/   the local dashboard (one page, standard library server)
src/vault/desktop.py   the window of the installed app; bootstrap.py finds its folders
src/vault/update.py    version and updates of an installed copy
tools/                 packing the apps (build_app.py, setup.cs, app/), release zip, launcher of the zip edition
db/migrations/         the database schema, plain SQL, applied automatically
config/                settings.yaml (throttle), agent.yaml (the agent), rules.yaml (platform numbers)
knowledge/, ideas/     playbook, template library, idea templates: edit them freely
tests/                 mocked HTTP, no network
data/, logs/           yours, local only, never in git
```
