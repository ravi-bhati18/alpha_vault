"""The Windows installer, compiled and run for real in a temporary folder (portable and silent: nothing is
written outside it). Windows only; skipped where the C# compiler of .NET Framework 4 is missing."""
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
SOURCE = next((p for p in (HERE / "tools" / "setup.cs", HERE / "publish" / "overlay" / "tools" / "setup.cs") if p.is_file()), None)
REFERENCES = ("System.dll", "System.Core.dll", "System.Drawing.dll", "System.Windows.Forms.dll",
              "System.IO.Compression.dll", "System.IO.Compression.FileSystem.dll", "Microsoft.CSharp.dll")


def compiler():
    windows = Path(os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows")
    for folder in ("Framework64", "Framework"):
        found = windows / "Microsoft.NET" / folder / "v4.0.30319" / "csc.exe"
        if found.exists():
            return found
    return None


pytestmark = pytest.mark.skipif(os.name != "nt" or SOURCE is None or compiler() is None,
                                reason="needs Windows, tools/setup.cs and the C# compiler of .NET Framework 4")


def build(folder: Path, version: str) -> Path:
    """A setup.exe whose program is three small files."""
    payload = folder / f"payload-{version}.zip"
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("Alpha Vault.exe", f"window {version}")
        archive.writestr("vault.exe", f"command line {version}")
        archive.writestr("_internal/resources/VERSION", version)
    out = folder / f"setup-{version}.exe"
    done = subprocess.run([str(compiler()), "/nologo", "/target:winexe", f"/out:{out}", *[f"/r:{r}" for r in REFERENCES],
                           f"/resource:{payload},payload.zip", str(SOURCE)], capture_output=True, text=True, cwd=str(folder))
    assert done.returncode == 0 and out.exists(), done.stdout + done.stderr
    return out


def install(setup: Path, program: Path, cwd: Path) -> int:
    return subprocess.run([str(setup), "/silent", "/nostart", "/portable", f"/dir={program}"], cwd=str(cwd), timeout=120).returncode


def version_of(program: Path) -> str:
    return (program / "_internal" / "resources" / "VERSION").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def setups(tmp_path_factory):
    folder = tmp_path_factory.mktemp("setup")
    return build(folder, "1.0.0"), build(folder, "2.0.0")


def leftovers(program: Path) -> list[str]:
    return [p.name for p in program.parent.iterdir() if p.name != program.name and p.name.startswith(program.name)]


def test_setup_started_inside_the_program_folder_replaces_it(setups, tmp_path):
    """The app starts setup for an update, and the app's working folder is the program folder: setup must not be
    the one that keeps the folder in use (this stopped every update from inside the app)."""
    old, new = setups
    program = tmp_path / "Programs" / "Alpha Vault"
    assert install(old, program, tmp_path) == 0 and version_of(program) == "1.0.0"
    assert install(new, program, program) == 0                      # started with the program folder as its own
    assert version_of(program) == "2.0.0" and (program / "Alpha Vault.exe").read_text() == "window 2.0.0"
    assert (program / "Uninstall Alpha Vault.exe").is_file() and not leftovers(program)


def test_a_program_that_works_in_the_folder_does_not_stop_the_update(setups, tmp_path):
    """A browser the app opened has inherited the program folder as its working folder. No file is in use, so the
    contents are replaced although the folder itself cannot be renamed."""
    old, new = setups
    program = tmp_path / "Programs" / "Alpha Vault"
    assert install(old, program, tmp_path) == 0
    sitting = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=str(program))
    try:
        time.sleep(0.5)
        assert install(new, program, tmp_path) == 0
        assert version_of(program) == "2.0.0" and (program / "vault.exe").read_text() == "command line 2.0.0"
    finally:
        sitting.kill()
        sitting.wait(10)
    assert not leftovers(program)


def test_a_file_in_use_stops_the_update_and_the_old_program_stays(setups, tmp_path):
    old, new = setups
    program = tmp_path / "Programs" / "Alpha Vault"
    assert install(old, program, tmp_path) == 0
    with open(program / "vault.exe", "rb"):                         # an open file cannot be moved on Windows
        assert install(new, program, tmp_path) != 0
    assert version_of(program) == "1.0.0" and (program / "Alpha Vault.exe").read_text() == "window 1.0.0"
    assert (program / "vault.exe").read_text() == "command line 1.0.0" and not leftovers(program)
    assert install(new, program, tmp_path) == 0 and version_of(program) == "2.0.0"      # and afterwards it works
