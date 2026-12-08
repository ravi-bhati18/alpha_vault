"""The installed app: where its files live, how the user folder is filled, and the dashboard process of its window."""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

from vault import bootstrap, desktop
from vault import update as updater


def test_the_user_folder_of_each_system():
    home = Path("/home/me")
    assert bootstrap.user_home("win32", {"LOCALAPPDATA": r"C:\Users\me\AppData\Local"}, home) == Path(r"C:\Users\me\AppData\Local") / "Alpha Vault"
    assert bootstrap.user_home("darwin", {}, home) == home / "Library" / "Application Support" / "Alpha Vault"
    assert bootstrap.user_home("linux", {}, home) == home / ".local" / "share" / "alpha-vault"
    assert bootstrap.user_home("linux", {"XDG_DATA_HOME": "/data"}, home) == Path("/data") / "alpha-vault"


def test_from_a_folder_nothing_is_prepared_and_the_command_line_is_python():
    assert not bootstrap.is_frozen() and bootstrap.prepare() is None
    assert bootstrap.cli_command() == [sys.executable, "-m", "vault.cli"]


def resources(folder: Path, version: str, settings: str = "throttle: 1\n") -> Path:
    files = {"VERSION": version + "\n", "app.json": '{"repo": "someone/alpha-vault", "port": 8780}',
             "config/settings.yaml": settings, "db/migrations/001_init.sql": "-- one\n", "ideas/starter.yaml": "ideas: []\n"}
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_the_user_folder_is_filled_once_per_version_and_my_settings_stay(tmp_path):
    home = tmp_path / "home"
    first = bootstrap.seed(resources(tmp_path / "app1", "1.0.0"), home)
    assert first["version"] == "1.0.0" and (home / "db" / "migrations" / "001_init.sql").is_file()
    assert updater.installed_version(home) == "1.0.0" and updater.dashboard_port(home) == 8780
    assert bootstrap.seed(tmp_path / "app1", home) is None                       # same version: nothing to do

    (home / "data").mkdir()
    (home / "data" / "brain.db").write_text("mine", encoding="utf-8")
    (home / "config" / "settings.yaml").write_text("throttle: 5   # mine\n", encoding="utf-8")
    second = bootstrap.seed(resources(tmp_path / "app2", "1.1.0", "throttle: 2\n"), home)
    assert second["version"] == "1.1.0" and second["kept"] == ["config/settings.yaml"]
    assert "mine" in (home / "config" / "settings.yaml").read_text(encoding="utf-8")             # my edit is kept
    assert (home / "config" / "settings.yaml.new").read_text(encoding="utf-8") == "throttle: 2\n"
    assert (home / "data" / "brain.db").read_text(encoding="utf-8") == "mine" and (home / "VERSION").read_text().strip() == "1.1.0"


def test_the_installer_of_a_release_for_this_computer():
    release = {"assets": [{"name": "alpha-vault-1.2.0.zip", "url": "z"}, {"name": "AlphaVault-windows-x64-setup.exe", "url": "w"},
                          {"name": "AlphaVault-macOS-arm64.dmg", "url": "a"}, {"name": "AlphaVault-macOS-x86_64.dmg", "url": "i"}]}
    assert updater.installer_asset(release, "win32", "AMD64")["url"] == "w"
    assert updater.installer_asset(release, "darwin", "arm64")["url"] == "a"
    assert updater.installer_asset(release, "darwin", "x86_64")["url"] == "i"
    assert updater.installer_asset(release, "linux", "x86_64") is None and updater.installer_asset({}, "win32", "AMD64") is None


def test_a_downloaded_installer_must_match_the_checksum_of_the_release(tmp_path):
    import hashlib

    import pytest

    blob = b"MZ setup"

    class Reply:
        status_code = 200

        def iter_content(self, size):
            yield blob

    url = "https://github.com/someone/alpha-vault/releases/download/v1.2.0/AlphaVault-windows-x64-setup.exe"
    good = {"assets": [{"name": "AlphaVault-windows-x64-setup.exe", "url": url, "digest": "sha256:" + hashlib.sha256(blob).hexdigest()}]}
    original = updater.installer_asset
    updater.installer_asset = lambda release, *a, **k: release["assets"][0]          # any system runs this test
    try:
        saved = updater.fetch_installer(good, tmp_path / "downloads", get=lambda *a, **k: Reply())
        assert saved.name == "AlphaVault-windows-x64-setup.exe" and saved.read_bytes() == blob
        bad = {"assets": [{**good["assets"][0], "digest": "sha256:" + "0" * 64}]}
        with pytest.raises(updater.UpdateError, match="checksum"):
            updater.fetch_installer(bad, tmp_path / "other", get=lambda *a, **k: Reply())
        assert not (tmp_path / "other").exists()
        elsewhere = {"assets": [{**good["assets"][0], "url": "https://example.com/setup.exe"}]}
        with pytest.raises(updater.UpdateError, match="outside GitHub"):
            updater.fetch_installer(elsewhere, tmp_path / "other", get=lambda *a, **k: Reply())
    finally:
        updater.installer_asset = original


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_window_starts_and_stops_its_dashboard_process(tmp_path):
    port = free_port()
    serve = ("import socket; s = socket.socket(); "                       # a plain listener: nothing to look up, on any system
             f"s.bind(('127.0.0.1', {port})); s.listen(); print('serving', flush=True)" + chr(10)
             + "while True: s.accept()[0].close()")
    dash = desktop.Dashboard(tmp_path, port, command=[sys.executable, "-c", serve])
    assert dash.url == f"http://127.0.0.1:{port}/" and not dash.alive()
    dash.start()
    try:
        assert not dash.found, "the port answered before anything was started"
        assert dash.wait_ready(60), dash.log_tail()
        assert dash.alive()
        assert json.loads(dash.pid_file.read_text()) == dash.process.pid

        again = desktop.Dashboard(tmp_path, port, command=[sys.executable, "-c", "raise SystemExit(3)"])
        again.start()                                    # the port answers: it is taken over, nothing new is started
        assert again.found and again.process is None and again.wait_ready(5)
    finally:
        dash.stop()
    assert not dash.alive() and not desktop.port_open(port) and not dash.pid_file.exists()
    assert "serving" in dash.log_tail()


def test_a_dashboard_that_ends_at_once_is_reported_with_its_log(tmp_path):
    dash = desktop.Dashboard(tmp_path, free_port(), command=[sys.executable, "-c", "print('no database'); raise SystemExit(2)"])
    dash.start()
    assert dash.wait_ready(20) is False and not dash.alive()
    assert "no database" in dash.log_tail()
    dash.stop()


def test_only_one_window_per_user_folder(tmp_path):
    first, second = desktop.OneWindow(tmp_path), desktop.OneWindow(tmp_path)
    assert first.take() and not second.take()
    first.handle.close()
    assert desktop.OneWindow(tmp_path).take()
