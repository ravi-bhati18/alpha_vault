"""Build "Alpha Vault.exe" (the program you double-click) from tools/launcher.cs. Windows only.

    python tools/build_launcher.py

It uses the C# compiler that is part of Windows (.NET Framework 4, C:\\Windows\\Microsoft.NET\\Framework64\\v4.0.30319\\csc.exe):
nothing is downloaded and nothing is installed. The result is a small program (about 15 kB) in the top folder.
The release workflow runs this before it packs the zip, so a release always carries a launcher built from the
source next to this file.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tools" / "launcher.cs"
ICON = ROOT / "assets" / "alpha-vault.ico"
OUT = ROOT / "Alpha Vault.exe"
REFERENCES = ("System.dll", "System.Drawing.dll", "System.Windows.Forms.dll", "System.Management.dll")


def compiler() -> Path | None:
    windows = Path(os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows")
    for folder in ("Framework64", "Framework"):
        found = windows / "Microsoft.NET" / folder / "v4.0.30319" / "csc.exe"
        if found.exists():
            return found
    return None


def main() -> int:
    if os.name != "nt":
        print("The launcher is a Windows program: nothing built here. Start the program with: vault dashboard")
        return 0
    csc = compiler()
    if csc is None:
        print("The C# compiler of .NET Framework 4 was not found under C:\\Windows\\Microsoft.NET. Nothing built.")
        return 1
    args = [str(csc), "/nologo", "/target:winexe", "/optimize+", "/platform:anycpu", f"/out:{OUT}",
            *[f"/r:{name}" for name in REFERENCES]]
    if ICON.exists():
        args.append(f"/win32icon:{ICON}")
    args.append(str(SOURCE))
    done = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True)
    if done.returncode != 0 or not OUT.exists():
        print((done.stdout + done.stderr).strip() or "The compiler failed without a message.")
        return 1
    print(f"{OUT.name}: {OUT.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
