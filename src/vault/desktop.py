"""The window of the installed app (Windows and Mac): starts the dashboard, opens it in the browser, offers updates.

The dashboard itself is a local web page. This small window is what "the program is running" looks like: it starts
the dashboard as a background process, tells where it is, and stops it when the window is closed. An agent started
from the dashboard is its own process and keeps running; it is stopped on the dashboard.

    python -m vault.desktop            from a folder (uses that folder)
    "Alpha Vault"                      the installed app (uses the user folder, see vault.bootstrap)
    ... --port N  --no-browser  --no-update-check
    ... --self-test                    start, wait for the dashboard, close again: exit code 0 when it came up

Nothing here talks to the internet except the update check (one request to GitHub, see vault.update).
"""

from __future__ import annotations

import os
import queue
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable

from vault import bootstrap

READY_SECONDS = 120          # the first start builds the database
PID_FILE = "dashboard.pid"
LOG_FILE = "dashboard-window.log"


def port_open(port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def _process_name(pid: int) -> str:
    """Name of a running process, or "" (never a signal: on Windows that would end it)."""
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                                 creationflags=subprocess.CREATE_NO_WINDOW, timeout=10).stdout
            first = out.strip().splitlines()[0] if out.strip() else ""
            return first.split(",")[0].strip('"') if first.startswith('"') else ""
        return subprocess.run(["ps", "-p", str(pid), "-o", "comm="], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def _end_process(pid: int) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
        else:
            import signal

            os.kill(pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass


class Dashboard:
    """The dashboard process of one folder: started here, or found running (left by a window that was closed hard)."""

    def __init__(self, home: Path, port: int, command: list[str] | None = None):
        self.home, self.port = Path(home), port
        self.command = command or bootstrap.cli_command() + ["dashboard", "--no-open", "--port", str(port)]
        self.process: subprocess.Popen | None = None
        self.found = False

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def log(self) -> Path:
        return self.home / "logs" / LOG_FILE

    @property
    def pid_file(self) -> Path:
        return self.home / "logs" / PID_FILE

    def start(self) -> None:
        if port_open(self.port):
            self.found = True
            return
        self.log.parent.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with open(self.log, "w", encoding="utf-8") as out:
            self.process = subprocess.Popen(self.command, cwd=str(self.home), stdout=out, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, creationflags=flags)
        self.pid_file.write_text(str(self.process.pid), encoding="utf-8")

    def alive(self) -> bool:
        if self.found:
            return port_open(self.port)
        return self.process is not None and self.process.poll() is None

    def wait_ready(self, seconds: float = READY_SECONDS, sleep: Callable[[float], None] = time.sleep) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if port_open(self.port):
                return True
            if not self.found and not self.alive():
                return False
            sleep(0.3)
        return False

    def stop(self) -> None:
        """End the dashboard process only. Its children (an agent, a sync) are separate programs and go on."""
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            self.process = None
        elif self.found:
            try:
                pid = int(self.pid_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                pid = 0
            name = _process_name(pid).lower() if pid else ""
            if bootstrap.CLI_NAME in name or "python" in name:      # still the dashboard, not a number used again
                _end_process(pid)
            self.found = False
        try:
            self.pid_file.unlink()
        except OSError:
            pass

    def log_tail(self, lines: int = 12) -> str:
        try:
            return "\n".join(self.log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-lines:])
        except OSError:
            return ""


class OneWindow:
    """One window per user folder: the second start only opens the browser. The lock ends with the process."""

    def __init__(self, home: Path):
        self.path = Path(home) / "logs" / "window.lock"
        self.handle: Any = None

    def take(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self.handle = handle
        return True


def open_folder(path: Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(str(path))          # noqa: S606 - my own data folder, in Explorer
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
    except OSError:
        pass


def run_installer(path: Path) -> bool:
    """Start the downloaded Windows installer in update mode. It waits for this app to close, then replaces it.
    It starts in its own folder: a program whose working folder is the program folder keeps that folder in use,
    and the installer could not replace it."""
    try:
        subprocess.Popen([str(path), "/update"], close_fds=True, cwd=str(path.parent),
                         creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        return True
    except OSError:
        return False


# -- the window -----------------------------------------------------------------------------------

class Window:
    def __init__(self, home: Path, port: int, version: str | None, open_browser: bool = True, update_check: bool = True,
                 self_test: bool = False):
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk, self.box = tk, messagebox
        self.home, self.version, self.open_browser, self.update_check = home, version, open_browser, update_check
        self.self_test, self.code = self_test, 0
        self.dash = Dashboard(home, port)
        self.todo: queue.Queue = queue.Queue()
        self.closing = self.started = False

        self.root = root = tk.Tk()
        root.title(bootstrap.APP_NAME)
        root.resizable(False, False)
        icon = bootstrap.bundle_dir() / bootstrap.RESOURCES / "assets" / "alpha-vault.ico"
        if os.name == "nt" and icon.is_file():
            try:
                root.iconbitmap(str(icon))
            except tk.TclError:
                pass
        frame = ttk.Frame(root, padding=18)
        frame.grid()
        ttk.Label(frame, text=bootstrap.APP_NAME + (f"  {version}" if version else ""), font=("", 14, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        self.status = tk.StringVar(value="Starting the dashboard. The first start takes up to a minute ...")
        ttk.Label(frame, textvariable=self.status, wraplength=380, justify="left").grid(row=1, column=0, columnspan=2, sticky="w", pady=(10, 12))
        self.open_button = ttk.Button(frame, text="Open dashboard", command=self.show, state="disabled")
        self.open_button.grid(row=2, column=0, sticky="ew", padx=(0, 6), pady=3)
        self.update_button = ttk.Button(frame, text="Check for updates", command=lambda: self.check_updates(True))
        self.update_button.grid(row=2, column=1, sticky="ew", pady=3)
        ttk.Button(frame, text="Open my data folder", command=lambda: open_folder(self.home)).grid(row=3, column=0, sticky="ew", padx=(0, 6), pady=3)
        ttk.Button(frame, text="Quit", command=self.quit).grid(row=3, column=1, sticky="ew", pady=3)
        ttk.Label(frame, wraplength=380, justify="left", foreground="#666",
                  text="Quit stops the dashboard. An agent you started keeps running: stop it on the dashboard first "
                       "(Stop, top right) if you want it to end.").grid(row=4, column=0, columnspan=2, sticky="w", pady=(12, 0))
        frame.columnconfigure(0, weight=1, minsize=190)
        frame.columnconfigure(1, weight=1, minsize=190)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        if sys.platform == "darwin":
            root.createcommand("tk::mac::Quit", self.quit)

    # work that must not block the window runs in a thread and reports through the queue
    def background(self, work: Callable[[], Any], then: Callable[[Any], None]) -> None:
        def run() -> None:
            try:
                result = work()
            except Exception as exc:  # shown to the user by `then`
                result = exc
            self.todo.put((then, result))

        threading.Thread(target=run, daemon=True).start()

    def poll(self) -> None:
        try:
            while True:
                then, result = self.todo.get_nowait()
                then(result)
        except queue.Empty:
            pass
        if not self.closing:
            if self.started and not self.dash.alive():
                self.started = False
                self.failed("The dashboard stopped.")
            self.root.after(250, self.poll)

    def run(self) -> int:
        self.background(self.start_dashboard, self.after_start)
        self.root.after(250, self.poll)
        if self.self_test:
            self.root.after(int((READY_SECONDS + 30) * 1000), lambda: self.end_test(1))
        self.root.mainloop()
        return self.code

    def end_test(self, code: int) -> None:
        self.code = code
        self.quit()

    def start_dashboard(self) -> bool:
        self.dash.start()
        return self.dash.wait_ready()

    def after_start(self, ready: Any) -> None:
        if self.self_test:
            if ready is not True:
                print(f"self-test: the dashboard did not start ({ready})\n{self.dash.log_tail()}", file=sys.stderr)
            self.end_test(0 if ready is True else 1)
            return
        if ready is not True:
            self.failed("The dashboard did not start." if not isinstance(ready, Exception) else f"The dashboard did not start: {ready}")
            return
        self.started = True
        self.status.set(f"Running. The dashboard is at {self.dash.url}"
                        + ("\n(It was already running; this window took it over.)" if self.dash.found else ""))
        self.open_button.config(state="normal")
        if self.open_browser:
            self.show()
        if self.update_check:
            self.root.after(8000, lambda: self.check_updates(False))

    def failed(self, what: str) -> None:
        tail = self.dash.log_tail()
        self.status.set(what + " Details are in the folder logs of your data folder.")
        self.open_button.config(state="disabled")
        self.box.showwarning(bootstrap.APP_NAME, what + ("\n\nThe last lines of its log:\n\n" + tail if tail else ""))

    def show(self) -> None:
        webbrowser.open(self.dash.url)

    # -- updates ---------------------------------------------------------------------------------

    def check_updates(self, asked: bool) -> None:
        from vault import update

        self.update_button.config(state="disabled")
        self.background(lambda: update.check(self.home), lambda info: self.after_check(info, asked))

    def after_check(self, info: Any, asked: bool) -> None:
        self.update_button.config(state="normal")
        if isinstance(info, Exception) or not info.get("available"):
            if asked:
                why = str(info) if isinstance(info, Exception) else (info.get("note") or "this is the latest version")
                self.box.showinfo(bootstrap.APP_NAME, f"No update: {why}.")
            return
        from vault import update

        release = info.get("release") or {}
        direct = bootstrap.is_frozen() and os.name == "nt" and update.installer_asset(release) is not None
        text = (f"Version {info['latest']} of Alpha Vault is available (you have {info['installed']}).\n\n"
                + ("Install it now? The dashboard closes, the installer runs and Alpha Vault starts again. "
                   "Your data, keys and settings are kept.\n\nIf the agent is running, stop it first (Stop, top right of the dashboard)."
                   if direct else "Open the download page? Download the file for your computer and install it over this one. "
                                  "Your data, keys and settings are kept."))
        if not self.box.askyesno(bootstrap.APP_NAME, text):
            return
        if not direct:
            webbrowser.open(info.get("page") or f"https://github.com/{info.get('repo')}/releases/latest")
            return
        self.status.set(f"Downloading version {info['latest']} ...")
        self.update_button.config(state="disabled")
        self.background(lambda: update.fetch_installer(release, self.home / "downloads"), self.after_download)

    def after_download(self, path: Any) -> None:
        self.update_button.config(state="normal")
        if isinstance(path, Exception) or not run_installer(path):
            self.status.set(f"Running. The dashboard is at {self.dash.url}")
            self.box.showwarning(bootstrap.APP_NAME, f"The update could not be installed: {path if isinstance(path, Exception) else 'the installer did not start'}.")
            return
        self.quit()

    def quit(self) -> None:
        if self.closing:
            return
        self.closing = True
        try:
            self.dash.stop()
        finally:
            self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    home = bootstrap.prepare()                 # the installed app: sets the user folder before the program loads
    from vault import update
    from vault.config import PROJECT_ROOT

    home = home or PROJECT_ROOT
    port = update.dashboard_port(home)
    if "--port" in argv[:-1]:
        try:
            port = int(argv[argv.index("--port") + 1])
        except ValueError:
            pass
    lock = OneWindow(home)
    if not lock.take():                        # the window is open already: show the dashboard and leave
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return 0
    test = "--self-test" in argv
    window = Window(home, port, update.current_version(home), open_browser=not test and "--no-browser" not in argv,
                    update_check=not test and "--no-update-check" not in argv, self_test=test)
    return window.run()


if __name__ == "__main__":
    sys.exit(main())
