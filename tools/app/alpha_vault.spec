# PyInstaller recipe of the installed app. Run through tools/build_app.py, not by hand.
#
# Two programs share one folder of libraries:
#   "Alpha Vault"  the window (src/vault/desktop.py), no console
#   "vault"        the command line (src/vault/cli.py); the window starts the dashboard with it, and the dashboard
#                  starts the agent with it
# The files the program reads from its folder (migrations, default settings, idea library, knowledge, docs) are
# packed under "resources" and copied to the user folder at the first start of each version (src/vault/bootstrap.py).

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
MAC = sys.platform == "darwin"

datas = [(str(ROOT / "src" / "vault" / "dashboard" / "index.html"), "vault/dashboard")]
for name in ("VERSION", "app.json", ".env.example", "README.md", "CHANGELOG.md"):
    if (ROOT / name).is_file():
        datas.append((str(ROOT / name), "resources"))
for folder in ("config", "db", "ideas", "knowledge", "docs", "assets"):
    if (ROOT / folder).is_dir():
        datas.append((str(ROOT / folder), f"resources/{folder}"))

hidden = collect_submodules("vault")
excluded = ["pytest", "_pytest", "PyInstaller", "pip", "setuptools", "wheel"]
icon = ROOT / "assets" / ("alpha-vault.icns" if MAC else "alpha-vault.ico")
icon = str(icon) if icon.is_file() else None


def analysis(script, extra_excludes=()):
    return Analysis([str(ROOT / "tools" / "app" / script)], pathex=[str(ROOT / "src")], datas=datas, hiddenimports=hidden,
                    excludes=excluded + list(extra_excludes), noarchive=False)


cli = analysis("vault_cli.py", extra_excludes=["tkinter"])
window = analysis("alpha_vault.py")

cli_exe = EXE(PYZ(cli.pure), cli.scripts, [], exclude_binaries=True, name="vault", console=True, icon=icon, upx=False)
window_exe = EXE(PYZ(window.pure), window.scripts, [], exclude_binaries=True, name="Alpha Vault", console=False, icon=icon, upx=False)

folder = COLLECT(window_exe, window.binaries, window.datas, cli_exe, cli.binaries, cli.datas, name="Alpha Vault", upx=False)

if MAC:
    BUNDLE(folder, name="Alpha Vault.app", icon=icon, bundle_identifier="io.github.alpha-vault", version=VERSION,
           info_plist={"CFBundleShortVersionString": VERSION, "NSHighResolutionCapable": True,
                       "LSMinimumSystemVersion": "11.0", "CFBundleDisplayName": "Alpha Vault"})
