"""Version and updates of an installed copy.

An installed copy is a folder unpacked from a release zip. It has a `VERSION` file and an `app.json` that names
the GitHub repository its releases come from. `vault update` asks GitHub for the latest release, downloads its
zip and replaces the program files in that folder.

An installed app (setup.exe on Windows, the .app on a Mac, see `vault.bootstrap`) is updated differently: its
program files are inside the app, so the new installer of the release is downloaded and run (Windows), or the
release page is opened (Mac). The check is the same.

What an update never touches: `data/` (the database and raw pages), `logs/`, `.env`, the virtual environment,
`notes/`, and any file in `config/` that was edited by hand (the new default is written next to it as
`<name>.new`). Settings changed on the dashboard live in the database and are kept as well.

A development folder (it has a `.git` folder, or no `VERSION` file) is never updated this way.

The only request made here goes to GitHub (the releases of the configured repository). Nothing about the
account, the database or the machine is sent: a plain GET with a generic client name.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import requests

from vault import bootstrap
from vault.config import PROJECT_ROOT

API = "https://api.github.com/repos/{repo}/releases/latest"
CLIENT = "alpha-vault-updater"
# Never read, replaced or removed by an update (first path component, or the whole relative path).
PROTECTED = ("data", "logs", "notes", ".venv", ".git", ".env", ".installed.json", "dist", ".pytest_cache")
SKIPPED_PARTS = ("__pycache__",)
INSTALLED = ".installed.json"
MAX_ZIP_BYTES = 200 * 1024 * 1024
DOWNLOAD_HOSTS = ("github.com", "api.github.com", "codeload.github.com", "objects.githubusercontent.com",
                  "release-assets.githubusercontent.com")


class UpdateError(Exception):
    """An update that cannot go on; the message is for the user."""


# -- what is installed -------------------------------------------------------------------------

DEFAULT_PORT = 8765

def current_version(root: Path = PROJECT_ROOT) -> str | None:
    try:
        return (root / "VERSION").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def app_info(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    try:
        data = json.loads((root / "app.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def dashboard_port(root: Path = PROJECT_ROOT) -> int:
    """The port of the dashboard when none is given. app.json may name one ("port"), so an installed copy and a
    development folder on the same computer do not ask for the same port."""
    port = app_info(root).get("port")
    if isinstance(port, int) and not isinstance(port, bool) and 1024 <= port <= 65535:
        return port
    return DEFAULT_PORT


def repository(root: Path = PROJECT_ROOT) -> str | None:
    repo = str(app_info(root).get("repo") or "").strip()
    return repo if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) else None


def is_development(root: Path = PROJECT_ROOT) -> bool:
    return (root / ".git").exists() or current_version(root) is None


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version)[:4])


def newer(candidate: str | None, installed: str | None) -> bool:
    return bool(candidate and installed and version_key(candidate) > version_key(installed))


# -- what GitHub offers ------------------------------------------------------------------------

def latest(repo: str, get: Callable[..., Any] = requests.get) -> dict[str, Any] | None:
    """The latest published release, or None when the repository has none."""
    response = get(API.format(repo=repo), headers={"Accept": "application/vnd.github+json", "User-Agent": CLIENT}, timeout=20)
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise UpdateError(f"GitHub answered {response.status_code} for the releases of {repo}. Try again later.")
    data = response.json()
    asset = next((a for a in data.get("assets") or [] if str(a.get("name", "")).lower().endswith(".zip")), None)
    assets = [{"name": str(a.get("name") or ""), "url": a.get("browser_download_url"), "digest": a.get("digest")}
              for a in data.get("assets") or [] if a.get("browser_download_url")]
    return {"version": str(data.get("tag_name") or "").lstrip("vV"), "notes": str(data.get("body") or "")[:2000],
            "page": data.get("html_url"), "zip_url": (asset or {}).get("browser_download_url") or data.get("zipball_url"),
            "assets": assets}


def installer_asset(release: dict[str, Any], system: str = sys.platform, machine: str | None = None) -> dict[str, Any] | None:
    """The file of a release that installs the app on this kind of computer, or None."""
    machine = (machine or platform.machine()).lower()
    arm = machine in ("arm64", "aarch64")
    for asset in release.get("assets") or []:
        name = asset["name"].lower()
        if system.startswith("win") and name.endswith("-setup.exe"):
            return asset
        if system == "darwin" and name.endswith(".dmg") and (("arm64" in name) == arm):
            return asset
    return None


def fetch_installer(release: dict[str, Any], folder: Path, get: Callable[..., Any] = requests.get) -> Path:
    """Download the installer of a release into a folder and check it against the checksum GitHub publishes."""
    asset = installer_asset(release)
    if asset is None:
        raise UpdateError("This release has no installer for this computer. Open the release page and choose a file.")
    blob = download(asset["url"], get)
    digest = str(asset.get("digest") or "")
    if digest.startswith("sha256:") and digest.split(":", 1)[1].lower() != _sha(blob):
        raise UpdateError("The downloaded installer does not match the checksum of the release. Not run.")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / PurePosixPath(asset["name"]).name
    target.write_bytes(blob)
    return target


def download(url: str, get: Callable[..., Any] = requests.get) -> bytes:
    host = re.sub(r"^https://([^/]+)/.*$", r"\1", url)
    if not url.startswith("https://") or host not in DOWNLOAD_HOSTS:
        raise UpdateError("The release points to a download outside GitHub. Not downloaded.")
    response = get(url, headers={"User-Agent": CLIENT}, timeout=120, stream=True)
    if response.status_code != 200:
        raise UpdateError(f"Download failed ({response.status_code}).")
    buffer = io.BytesIO()
    for chunk in response.iter_content(1 << 16):
        buffer.write(chunk)
        if buffer.tell() > MAX_ZIP_BYTES:
            raise UpdateError("The release file is larger than expected. Not installed.")
    return buffer.getvalue()


# -- putting a release in place ----------------------------------------------------------------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _protected(relative: str) -> bool:
    parts = PurePosixPath(relative).parts
    return (not parts or parts[0] in PROTECTED or relative in PROTECTED or any(p in SKIPPED_PARTS for p in parts)
            or any(p.endswith(".egg-info") for p in parts) or relative.endswith((".pyc", ".new", ".updating", ".old")))


def release_files(blob: bytes) -> dict[str, bytes]:
    """Path -> content of the program files in a release zip. A single top folder (GitHub's own zips have one)
    is dropped; a path that would leave the folder is refused."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile as exc:
        raise UpdateError("The downloaded file is not a zip archive.") from exc
    names = [n for n in archive.namelist() if not n.endswith("/")]
    tops = {n.split("/", 1)[0] for n in names}
    strip = len(tops) == 1 and all("/" in n for n in names)
    out: dict[str, bytes] = {}
    for name in names:
        relative = name.split("/", 1)[1] if strip else name
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or ":" in relative or "\\" in relative:
            raise UpdateError(f"The release contains an unsafe path ({relative}). Not installed.")
        if not _protected(relative):
            out[relative] = archive.read(name)
    if "VERSION" not in out or not any(n.startswith("src/vault/") for n in out):
        raise UpdateError("The downloaded file is not an Alpha Vault release.")
    return out


def installed_files(root: Path = PROJECT_ROOT) -> dict[str, str]:
    try:
        data = json.loads((root / INSTALLED).read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in (data.get("files") or {}).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def installed_version(root: Path = PROJECT_ROOT) -> str | None:
    """The version whose program files were last written into this folder (None: never recorded)."""
    try:
        return json.loads((root / INSTALLED).read_text(encoding="utf-8")).get("version") or None
    except (OSError, ValueError, AttributeError):
        return None


def record_installed(root: Path, files: dict[str, str], version: str | None) -> None:
    (root / INSTALLED).write_text(json.dumps({"version": version, "files": files}, indent=0, sort_keys=True), encoding="utf-8")


def baseline(root: Path = PROJECT_ROOT) -> int:
    """Run once by the installer: remember what the release put here, so a later update can tell which config
    files I edited and which old files it may remove."""
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_file() and not _protected(relative):
            files[relative] = _sha(path.read_bytes())
    record_installed(root, files, current_version(root))
    return len(files)


def apply(root: Path, files: dict[str, bytes]) -> dict[str, Any]:
    """Write a release into the folder. Returns what was written, kept and removed."""
    before = installed_files(root)
    written, kept, removed = 0, [], 0
    for relative, content in sorted(files.items()):
        target = root / relative
        new = _sha(content)
        current = _sha(target.read_bytes()) if target.is_file() else None
        if current == new:
            continue
        if relative.startswith("config/") and current is not None and before.get(relative) != current:
            target.with_name(target.name + ".new").write_bytes(content)      # edited by hand: mine stays
            kept.append(relative)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".updating")
        temporary.write_bytes(content)
        try:
            temporary.replace(target)
        except PermissionError:
            # Windows does not overwrite a program that is running (the launcher), but lets it be renamed:
            # the running copy becomes <name>.old (removed by the next update) and the new one takes its place.
            old = target.with_name(target.name + ".old")
            try:
                old.unlink(missing_ok=True)
                target.rename(old)
                temporary.replace(target)
            except OSError:
                temporary.unlink(missing_ok=True)
                if old.exists() and not target.exists():      # put the running copy back under its name
                    try:
                        old.rename(target)
                    except OSError:
                        pass
                raise UpdateError(f"{relative} is in use. Close Alpha Vault (its icon near the clock: Stop the dashboard "
                                  "and exit) and run the update again.") from None
        written += 1
    for relative, old in before.items():        # files of the old release that the new one no longer has
        target = root / relative
        if relative in files or _protected(relative) or not target.is_file():
            continue
        if _sha(target.read_bytes()) == old:    # untouched since it was installed
            target.unlink()
            removed += 1
    version = files["VERSION"].decode("utf-8").strip()
    # A kept file is recorded with the new release's content: it stays "edited" until I take the .new file over.
    record_installed(root, {name: _sha(content) for name, content in files.items()}, version)
    return {"version": version, "written": written, "kept": kept, "removed": removed}


def refresh_packages(root: Path) -> bool:
    """New releases may need new Python packages: install the folder into its own environment again."""
    result = subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(root), "--quiet", "--disable-pip-version-check"],
                            cwd=str(root), capture_output=True, text=True)
    return result.returncode == 0


# -- the two questions a user has --------------------------------------------------------------

def check(root: Path = PROJECT_ROOT, get: Callable[..., Any] = requests.get) -> dict[str, Any]:
    """Is there a newer release? Never raises: the answer says why it could not tell."""
    installed, repo = current_version(root), repository(root)
    out: dict[str, Any] = {"installed": installed, "repo": repo, "latest": None, "available": False, "page": None, "note": None,
                           "app": bootstrap.is_frozen(), "release": None}
    if is_development(root):
        out["note"] = "development folder (updated with git, not with releases)"
    elif repo is None:
        out["note"] = "no release source set in app.json"
    else:
        try:
            release = latest(repo, get)
        except (requests.RequestException, UpdateError, ValueError) as exc:
            out["note"] = f"could not ask GitHub: {exc}"
        else:
            if release is None or not release["version"]:
                out["note"] = "no release published yet"
            else:
                out.update(latest=release["version"], page=release["page"], available=newer(release["version"], installed),
                           release=release)
    return out


def update(root: Path = PROJECT_ROOT, echo: Callable[[str], None] = print, get: Callable[..., Any] = requests.get,
           packages: Callable[[Path], bool] = refresh_packages) -> dict[str, Any]:
    if bootstrap.is_frozen():
        raise UpdateError("This is the installed app: its updates come as a new installer. Open the Alpha Vault window "
                          "and press \"Check for updates\".")
    if is_development(root):
        raise UpdateError("This is a development folder (it has a .git folder or no VERSION file). Update it with git.")
    repo = repository(root)
    if repo is None:
        raise UpdateError("app.json names no GitHub repository, so there is nowhere to update from.")
    installed = current_version(root)
    release = latest(repo, get)
    if release is None or not release["version"]:
        raise UpdateError(f"{repo} has no published release yet.")
    if not newer(release["version"], installed):
        echo(f"Alpha Vault {installed} is the latest version.")
        return {"version": installed, "written": 0, "kept": [], "removed": 0, "current": True}
    if not release["zip_url"]:
        raise UpdateError("The release has no file to download.")
    echo(f"Updating {installed} -> {release['version']} from {repo} ...")
    done = apply(root, release_files(download(release["zip_url"], get)))
    if not packages(root):
        echo("The program files are updated, but installing its Python packages failed. Run the installer once more.")
    echo(f"Updated to {done['version']}: {done['written']} files written, {done['removed']} old files removed.")
    for name in done["kept"]:
        echo(f"  {name} was edited by you and is kept; the new default is in {name}.new")
    echo("Your data, logs, .env and settings were not touched. Close Alpha Vault and start it again.")
    return {**done, "current": False}


if __name__ == "__main__":      # python -m vault.update --baseline   (called by the installer)
    if "--baseline" in sys.argv:
        print(f"{baseline()} program files recorded.")
