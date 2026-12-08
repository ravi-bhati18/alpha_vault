"""Build the installed app of this computer's system: the files a release offers for download.

    python -m pip install -e ".[build]"      once: PyInstaller, the only tool this needs
    python tools/build_app.py                Windows: dist/AlphaVault-windows-x64-setup.exe
                                             macOS:   dist/AlphaVault-macOS-arm64.dmg (or -x86_64 on an Intel Mac)

What it does:
  1. PyInstaller packs the program with its own Python (recipe: tools/app/alpha_vault.spec) into dist/app/.
  2. Windows: the folder is zipped and compiled into a setup program (tools/setup.cs) with the C# compiler that is
     part of Windows. macOS: the .app is put in a disk image next to a link to Applications.
  3. A self-test of what was packed, on a user folder that does not exist yet: the command line must print its
     version, the dashboard must answer in the browser's way, and the window must come up and start it.

Nothing is signed: Windows SmartScreen and macOS Gatekeeper warn at the first start (see the README).
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
APP = DIST / "app"
NAME = "Alpha Vault"
SETUP_REFERENCES = ("System.dll", "System.Core.dll", "System.Drawing.dll", "System.Windows.Forms.dll",
                    "System.IO.Compression.dll", "System.IO.Compression.FileSystem.dll", "Microsoft.CSharp.dll")


def fail(text: str) -> int:
    print(f"::error::{text}" if os.environ.get("GITHUB_ACTIONS") else text)
    return 1


def run(args: list[str], **more) -> subprocess.CompletedProcess:
    print(">", " ".join(str(a) for a in args), flush=True)
    return subprocess.run([str(a) for a in args], **more)


def freeze() -> Path | None:
    """Step 1. Returns the folder (Windows) or the .app (macOS) that PyInstaller made."""
    shutil.rmtree(APP, ignore_errors=True)
    env = dict(os.environ)
    # An Anaconda Python keeps the DLLs of its modules (sqlite3, ffi, tcl/tk ...) in Library\bin, where PyInstaller
    # only finds them through PATH.
    conda = Path(sys.base_prefix) / "Library" / "bin"
    if conda.is_dir():
        env["PATH"] = str(conda) + os.pathsep + env.get("PATH", "")
    done = run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "ERROR",
                "--distpath", APP, "--workpath", ROOT / "build" / "app", ROOT / "tools" / "app" / "alpha_vault.spec"],
               cwd=ROOT, env=env)
    made = APP / (f"{NAME}.app" if sys.platform == "darwin" else NAME)
    return made if done.returncode == 0 and made.exists() else None


def cli_of(made: Path) -> Path:
    if sys.platform == "darwin":
        return made / "Contents" / "MacOS" / "vault"
    return made / ("vault.exe" if os.name == "nt" else "vault")


def window_of(made: Path) -> Path:
    if sys.platform == "darwin":
        return made / "Contents" / "MacOS" / NAME
    return made / (f"{NAME}.exe" if os.name == "nt" else NAME)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def page_answers(port: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as reply:
                return reply.status == 200 and b"Alpha Vault" in reply.read()
        except OSError:
            time.sleep(0.5)
    return False


def self_test(made: Path) -> bool:
    """What was packed, on a user folder that does not exist yet."""
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        env = {**os.environ, "VAULT_HOME": str(Path(home) / "user"), "PYTHONIOENCODING": "utf-8"}
        # 1. the command line fills the user folder and knows its version
        done = run([cli_of(made), "version"], env=env, capture_output=True, text=True, timeout=180)
        text = (done.stdout or "") + (done.stderr or "")
        print(text.strip())
        if done.returncode != 0 or f"Alpha Vault {version}" not in text or not (Path(home) / "user" / "db" / "migrations").is_dir():
            print("self-test: the packed command line did not start or did not fill the user folder")
            return False
        # 2. the dashboard serves its page
        port = free_port()
        dash = subprocess.Popen([str(cli_of(made)), "dashboard", "--no-open", "--port", str(port)], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        try:
            if not page_answers(port, 120):
                print("self-test: the packed dashboard did not answer")
                return False
        finally:
            dash.terminate()
            try:
                dash.wait(timeout=15)
            except subprocess.TimeoutExpired:
                dash.kill()
        print("self-test: the dashboard answers")
        # 3. the window comes up, starts the dashboard and closes again. A build machine without a screen cannot
        #    show a window: there this step only warns.
        try:
            shown = run([window_of(made), "--self-test", "--port", str(free_port())], env=env, timeout=240).returncode
        except subprocess.TimeoutExpired:
            shown = -1
        if shown != 0:
            text = f"self-test: the window did not come up (exit code {shown})"
            print(f"::warning::{text}" if os.environ.get("GITHUB_ACTIONS") else text)
            return bool(os.environ.get("GITHUB_ACTIONS"))
        print("self-test: the window starts the dashboard")
        return True


# -- Windows: setup.exe ---------------------------------------------------------------------------

def compiler() -> Path | None:
    windows = Path(os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows")
    for folder in ("Framework64", "Framework"):
        found = windows / "Microsoft.NET" / folder / "v4.0.30319" / "csc.exe"
        if found.exists():
            return found
    return None


def windows_setup(made: Path) -> Path | None:
    csc = compiler()
    if csc is None:
        print("The C# compiler of .NET Framework 4 was not found under C:\\Windows\\Microsoft.NET.")
        return None
    payload = ROOT / "build" / "payload.zip"
    payload.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(made.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(made).as_posix())
    out = DIST / "AlphaVault-windows-x64-setup.exe"
    args = [csc, "/nologo", "/target:winexe", "/optimize+", "/platform:anycpu", f"/out:{out}",
            *[f"/r:{name}" for name in SETUP_REFERENCES], f"/resource:{payload},payload.zip"]
    icon = ROOT / "assets" / "alpha-vault.ico"
    if icon.exists():
        args.append(f"/win32icon:{icon}")
    args.append(ROOT / "tools" / "setup.cs")
    done = run(args, cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0 or not out.exists():
        print((done.stdout + done.stderr).strip() or "The compiler failed without a message.")
        return None
    return out


# -- macOS: disk image ----------------------------------------------------------------------------

def mac_image(made: Path) -> Path | None:
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"
    # Not signed with a developer certificate; an ad-hoc signature is what Apple Silicon needs to run it at all.
    run(["codesign", "--force", "--deep", "--sign", "-", made])
    stage = ROOT / "build" / "dmg"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copytree(made, stage / made.name, symlinks=True)
    os.symlink("/Applications", stage / "Applications")
    out = DIST / f"AlphaVault-macOS-{arch}.dmg"
    out.unlink(missing_ok=True)
    done = run(["hdiutil", "create", "-volname", NAME, "-srcfolder", stage, "-ov", "-format", "UDZO", out])
    return out if done.returncode == 0 and out.exists() else None


def main() -> int:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        return fail('PyInstaller is not installed. Run: python -m pip install -e ".[build]"')
    if sys.platform not in ("win32", "darwin"):
        return fail("The installed app is built for Windows and macOS. On this system run it from the folder: vault dashboard")
    DIST.mkdir(exist_ok=True)
    made = freeze()
    if made is None:
        return fail("PyInstaller did not produce the app.")
    if not self_test(made):
        return fail("The packed program does not start (its output is above).")
    out = windows_setup(made) if sys.platform == "win32" else mac_image(made)
    if out is None:
        return fail("The installer file was not built.")
    print(f"{out.name}: {out.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
