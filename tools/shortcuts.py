"""Create (or remove) the "Alpha Vault" shortcuts on the Desktop and in the Start menu. Windows only.

    python tools/shortcuts.py            create both
    python tools/shortcuts.py --remove   delete both

The shortcut runs "Alpha Vault.exe" of this folder (or "Start Alpha Vault.cmd", minimised, where the launcher
is missing). Windows has no built-in
command for shortcut files, so this asks PowerShell's WScript.Shell object; the paths are handed over in
environment variables, and no script file is run.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "Alpha Vault.lnk"

CREATE = (
    "$shell = New-Object -ComObject WScript.Shell; "
    "foreach ($folder in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { "
    "if (-not $folder) { continue }; "
    "$link = $shell.CreateShortcut((Join-Path $folder $env:AV_NAME)); "
    "$link.TargetPath = $env:AV_TARGET; $link.WorkingDirectory = $env:AV_ROOT; $link.IconLocation = $env:AV_ICON; "
    "$link.WindowStyle = 7; $link.Description = 'Alpha Vault dashboard'; $link.Save(); "
    "Write-Output ('  Shortcut: ' + (Join-Path $folder $env:AV_NAME)) }"
)
REMOVE = (
    "foreach ($folder in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { "
    "if (-not $folder) { continue }; $path = Join-Path $folder $env:AV_NAME; "
    "if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path; Write-Output ('  Removed: ' + $path) } }"
)


def main() -> int:
    if os.name != "nt":
        print("  Shortcuts are made on Windows only. Start the program with: vault dashboard")
        return 0
    launcher = ROOT / "Alpha Vault.exe"
    env = {**os.environ, "AV_NAME": NAME, "AV_ROOT": str(ROOT),
           "AV_TARGET": str(launcher if launcher.exists() else ROOT / "Start Alpha Vault.cmd"),
           "AV_ICON": str(ROOT / "assets" / "alpha-vault.ico")}
    script = REMOVE if "--remove" in sys.argv else CREATE
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=env, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"  No shortcut made ({exc}). Start the program with the file \"Start Alpha Vault.cmd\".")
        return 0
    if done.returncode != 0:
        print("  No shortcut made. Start the program with the file \"Start Alpha Vault.cmd\".")
    return 0


if __name__ == "__main__":
    sys.exit(main())
