"""Version and updates of an installed copy (no network: GitHub is a fake)."""

import io
import json
import zipfile

import pytest

from vault import update as updater


class Reply:
    def __init__(self, status=200, data=None, body=b""):
        self.status_code, self._data, self._body = status, data, body

    def json(self):
        return self._data

    def iter_content(self, _size):
        yield self._body


def release_zip(files, top="AlphaVault-1.1.0/"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(top + name, text)
    return buffer.getvalue()


NEW = {"VERSION": "1.1.0\n", "app.json": '{"repo": "someone/alpha-vault"}', "src/vault/cli.py": "new code",
       "src/vault/added.py": "added", "config/agent.yaml": "quota: 2\n", "config/rules.yaml": "rules: new\n",
       "data/brain.db": "must never be written", ".env": "must never be written"}


def github(files=NEW, tag="v1.1.0", asset=True):
    blob = release_zip(files)

    def get(url, **_kwargs):
        if url.startswith("https://api.github.com/repos/someone/alpha-vault/releases/latest"):
            data = {"tag_name": tag, "body": "notes", "html_url": "https://github.com/someone/alpha-vault/releases/tag/" + tag,
                    "zipball_url": "https://api.github.com/repos/someone/alpha-vault/zipball/" + tag,
                    "assets": [{"name": "AlphaVault-1.1.0.zip",
                                "browser_download_url": "https://github.com/someone/alpha-vault/releases/download/v1.1.0/AlphaVault-1.1.0.zip"}]
                    if asset else []}
            return Reply(200, data)
        if url.startswith(("https://github.com/someone/alpha-vault/releases/download/", "https://api.github.com/repos/someone/alpha-vault/zipball/")):
            return Reply(200, body=blob)
        return Reply(404)

    return get


@pytest.fixture
def installed(tmp_path):
    """A folder as the installer leaves it: release 1.0.0, then my own data and one config file edited by hand."""
    old = {"VERSION": "1.0.0\n", "app.json": '{"repo": "someone/alpha-vault"}', "src/vault/cli.py": "old code",
           "src/vault/gone.py": "removed in 1.1.0", "config/agent.yaml": "quota: 1\n", "config/rules.yaml": "rules: old\n"}
    for name, text in old.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert updater.baseline(tmp_path) == len(old)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "brain.db").write_text("my alphas", encoding="utf-8")
    (tmp_path / ".env").write_text("BRAIN_PASSWORD=mine", encoding="utf-8")
    (tmp_path / "config" / "rules.yaml").write_text("rules: edited by me\n", encoding="utf-8")
    return tmp_path


def test_versions_compare_as_numbers():
    assert updater.newer("1.10.0", "1.9.3") and updater.newer("2.0", "1.99.99") and not updater.newer("1.0.0", "1.0.0")
    assert not updater.newer("1.0.0", None) and not updater.newer(None, "1.0.0")


def test_update_replaces_the_program_and_keeps_what_is_mine(installed):
    said = []
    done = updater.update(installed, echo=said.append, get=github(), packages=lambda _root: True)
    assert done["version"] == "1.1.0" and updater.current_version(installed) == "1.1.0"
    read = lambda name: (installed / name).read_text(encoding="utf-8")     # noqa: E731
    assert read("src/vault/cli.py") == "new code" and read("src/vault/added.py") == "added"
    assert not (installed / "src/vault/gone.py").exists() and done["removed"] == 1       # the old release's leftover
    assert read("config/agent.yaml") == "quota: 2\n"                                      # untouched default: replaced
    assert read("config/rules.yaml") == "rules: edited by me\n" and read("config/rules.yaml.new") == "rules: new\n"
    assert done["kept"] == ["config/rules.yaml"] and any("rules.yaml was edited by you" in line for line in said)
    assert read("data/brain.db") == "my alphas" and read(".env") == "BRAIN_PASSWORD=mine"  # never written
    # asked again: nothing to do, and my config file is still mine
    again = updater.update(installed, echo=said.append, get=github(), packages=lambda _root: True)
    assert again["current"] and read("config/rules.yaml") == "rules: edited by me\n"


def test_update_works_from_githubs_own_zip_when_the_release_has_no_file(installed):
    done = updater.update(installed, echo=lambda _m: None, get=github(asset=False), packages=lambda _root: True)
    assert done["version"] == "1.1.0" and (installed / "src/vault/added.py").exists()


def test_check_says_what_is_available_and_never_raises(installed):
    info = updater.check(installed, get=github())
    assert info["available"] and info["latest"] == "1.1.0" and info["installed"] == "1.0.0"
    assert updater.check(installed, get=lambda *_a, **_k: Reply(404))["note"] == "no release published yet"
    assert "could not ask GitHub" in updater.check(installed, get=lambda *_a, **_k: Reply(500))["note"]


def test_a_development_folder_is_never_updated(installed):
    (installed / ".git").mkdir()
    assert updater.check(installed, get=github())["note"].startswith("development folder")
    with pytest.raises(updater.UpdateError, match="development folder"):
        updater.update(installed, echo=lambda _m: None, get=github(), packages=lambda _root: True)
    assert (installed / "src/vault/cli.py").read_text(encoding="utf-8") == "old code"


def test_unsafe_or_foreign_downloads_are_refused(installed):
    with pytest.raises(updater.UpdateError, match="unsafe path"):
        updater.release_files(release_zip({"VERSION": "9", "src/vault/a.py": "x", "../outside.py": "x"}))
    with pytest.raises(updater.UpdateError, match="not an Alpha Vault release"):
        updater.release_files(release_zip({"readme.txt": "something else"}))
    with pytest.raises(updater.UpdateError, match="outside GitHub"):
        updater.download("https://example.com/AlphaVault.zip", get=github())
    (installed / "app.json").write_text('{"repo": "not a repository"}', encoding="utf-8")
    assert updater.repository(installed) is None and updater.check(installed, get=github())["note"] == "no release source set in app.json"


def test_a_running_launcher_is_moved_aside_not_overwritten(installed, monkeypatch):
    """Windows refuses to overwrite a program that is running, but lets it be renamed: the running "Alpha Vault.exe"
    becomes .old and the new one takes its place. A file that cannot even be renamed stops the update with a reason."""
    from pathlib import Path

    exe = installed / "Alpha Vault.exe"
    exe.write_bytes(b"old launcher")
    updater.baseline(installed)
    real, state = Path.replace, {"locked": 1}

    def replace(self, target):
        if Path(target).name == "Alpha Vault.exe" and state["locked"]:
            state["locked"] -= 1
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    files = {**NEW, "Alpha Vault.exe": "new launcher"}
    updater.update(installed, echo=lambda _m: None, get=github(files), packages=lambda _root: True)
    assert exe.read_bytes() == b"new launcher" and (installed / "Alpha Vault.exe.old").read_bytes() == b"old launcher"
    assert "Alpha Vault.exe.old" not in updater.installed_files(installed)            # the leftover is not a program file

    state["locked"] = 99                                                                # nothing helps: say so, leave no litter
    with pytest.raises(updater.UpdateError, match="is in use"):
        updater.apply(installed, {**{k: v.encode() for k, v in files.items()}, "Alpha Vault.exe": b"newer"})
    assert not (installed / "Alpha Vault.exe.updating").exists()
    assert exe.read_bytes() == b"new launcher"                                          # and the program is still there


def test_the_dashboard_port_comes_from_app_json_when_it_names_one(tmp_path):
    assert updater.dashboard_port(tmp_path) == updater.DEFAULT_PORT == 8765        # no app.json: a development folder
    (tmp_path / "app.json").write_text('{"repo": "someone/alpha-vault", "port": 8780}', encoding="utf-8")
    assert updater.dashboard_port(tmp_path) == 8780
    for bad in ('"8780"', "80", "70000", "true", "null"):                          # not a usable port: the default
        (tmp_path / "app.json").write_text('{"port": %s}' % bad, encoding="utf-8")
        assert updater.dashboard_port(tmp_path) == 8765
