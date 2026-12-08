"""Build the release file: dist/alpha-vault-<version>.zip with one top folder.

    python tools/build_release.py                 version from the VERSION file
    python tools/build_release.py --tag v1.2.3    also checks that the tag and VERSION agree (used by the release workflow)

In a git checkout only files that git tracks go in, so nothing local (data, logs, .env) can slip into a release.
Outside git, the folder is walked and the local-only names below are left out.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = "Alpha Vault.exe"
LOCAL_ONLY = {"data", "logs", "notes", "dist", "build", ".venv", ".git", ".env", ".installed.json", ".pytest_cache", "__pycache__",
              ".alpha-vault-public"}


def tracked() -> list[str] | None:
    if not (ROOT / ".git").exists():
        return None
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if out.returncode != 0:
        return None
    return [name for name in out.stdout.decode("utf-8").split("\0") if name]


def walked() -> list[str]:
    names = []
    for path in sorted(ROOT.rglob("*")):
        parts = path.relative_to(ROOT).parts
        if path.is_file() and not (set(parts) & LOCAL_ONLY) and not any(p.endswith(".egg-info") for p in parts) \
                and path.suffix not in (".pyc", ".new"):
            names.append(path.relative_to(ROOT).as_posix())
    return names


def main() -> int:
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if "--tag" in sys.argv:
        tag = sys.argv[sys.argv.index("--tag") + 1]
        if tag.lstrip("vV") != version:
            print(f"The tag {tag} does not match the VERSION file ({version}). Nothing built.")
            return 1
    names = tracked()
    if names is None:
        names = walked()
    names = [n for n in names if not (set(Path(n).parts) & LOCAL_ONLY) and (ROOT / n).is_file()]
    if (ROOT / LAUNCHER).is_file() and LAUNCHER not in names:      # built by tools/build_launcher.py just before
        names.append(LAUNCHER)
    if "VERSION" not in names or not any(n.startswith("src/vault/") for n in names):
        print("This folder does not look like Alpha Vault (no VERSION or no src/vault). Nothing built.")
        return 1
    top = f"alpha-vault-{version}"
    out = ROOT / "dist" / f"{top}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(names):
            archive.write(ROOT / name, f"{top}/{name}")
    print(f"{out.relative_to(ROOT).as_posix()}: {len(names)} files, {out.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
