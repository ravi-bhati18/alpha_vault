"""What an installed app does before anything else: find its folders.

Alpha Vault runs in two shapes:

- from a folder (a git checkout, or an unpacked release zip): the program files, the settings and the data all sit
  in that one folder, and Python comes from the computer;
- as an installed app (setup.exe on Windows, the .app on a Mac): the program and its own Python are packed in the
  app, read-only, and everything that is mine (database, logs, keys, settings) lives in my user folder:

      Windows   %LOCALAPPDATA%\\Alpha Vault
      macOS     ~/Library/Application Support/Alpha Vault
      other     ~/.local/share/alpha-vault

The rest of the program knows one folder only (`vault.config.PROJECT_ROOT`, taken from the environment variable
VAULT_HOME). So an installed app points VAULT_HOME at the user folder and copies the files the program reads from
there (migrations, default settings, idea library, knowledge) out of the app, once per version, with the same
rules as an update: a settings file I edited is kept and the new default is written next to it as `<name>.new`.

This module imports nothing of the program at the top, because `vault.config` reads VAULT_HOME when it is imported.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Alpha Vault"
RESOURCES = "resources"            # folder inside the app that holds the files copied to the user folder
CLI_NAME = "vault"                 # the command-line program next to the app's window program


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path:
    """Where the packed app keeps its files (PyInstaller sets sys._MEIPASS)."""
    return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))


def user_home(platform: str = sys.platform, env: dict[str, str] | None = None, home: Path | None = None) -> Path:
    env = os.environ if env is None else env
    home = home or Path.home()
    if platform.startswith("win"):
        return Path(env.get("LOCALAPPDATA") or home / "AppData" / "Local") / APP_NAME
    if platform == "darwin":
        return home / "Library" / "Application Support" / APP_NAME
    return Path(env.get("XDG_DATA_HOME") or home / ".local" / "share") / "alpha-vault"


def cli_command() -> list[str]:
    """How to start the command-line program from here: `cli_command() + ["dashboard", "--port", "8780"]`."""
    if is_frozen():
        return [str(Path(sys.executable).resolve().with_name(CLI_NAME + (".exe" if os.name == "nt" else "")))]
    return [sys.executable, "-m", "vault.cli"]


def resource_files(resources: Path) -> dict[str, bytes]:
    return {path.relative_to(resources).as_posix(): path.read_bytes() for path in sorted(resources.rglob("*")) if path.is_file()}


def seed(resources: Path, home: Path) -> dict | None:
    """Bring the user folder to the version of the app. Returns what was written, or None when it was current."""
    from vault import update          # after VAULT_HOME is set

    version = (resources / "VERSION").read_text(encoding="utf-8").strip()
    if update.installed_version(home) == version and (home / "VERSION").is_file():
        return None
    home.mkdir(parents=True, exist_ok=True)
    return update.apply(home, resource_files(resources))


def prepare() -> Path | None:
    """Called first by the installed app. Does nothing when run from a folder. Returns the user folder."""
    if not is_frozen():
        return None
    home = Path(os.environ.get("VAULT_HOME") or user_home())
    os.environ["VAULT_HOME"] = str(home)
    resources = bundle_dir() / RESOURCES
    if (resources / "VERSION").is_file():
        seed(resources, home)
    # The shortcut starts the app inside its program folder. Everything it starts in turn (the browser, a sync,
    # the installer of an update) would inherit that, and Windows cannot replace a folder some program works in.
    # (A command typed in a terminal somewhere else keeps its folder: file names given to it are relative to it.)
    try:
        here, program = Path.cwd().resolve(), Path(sys.executable).resolve().parent
        if here == program or program in here.parents:
            os.chdir(home)
    except OSError:
        pass
    # A child process is started as "<program> -m vault.cli <command>" everywhere in the program. The installed
    # program is the command line itself, so those two words are dropped.
    if sys.argv[1:3] == ["-m", "vault.cli"]:
        del sys.argv[1:3]
    return home
