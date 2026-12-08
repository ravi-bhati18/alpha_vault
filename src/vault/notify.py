"""Desktop notifications without extra dependencies (Windows balloon tip; a no-op elsewhere).

Used for things that stop the agent until you act, such as the BRAIN session expiring. The text is
passed through environment variables, never interpolated into the command line.
"""

from __future__ import annotations

import logging
import os
import subprocess

logger = logging.getLogger(__name__)

_SCRIPT = (
    "Add-Type -AssemblyName System.Windows.Forms; Add-Type -AssemblyName System.Drawing; "
    "$n = New-Object System.Windows.Forms.NotifyIcon; $n.Icon = [System.Drawing.SystemIcons]::Warning; "
    "$n.Visible = $true; $n.ShowBalloonTip(20000, $env:VAULT_NOTIFY_TITLE, $env:VAULT_NOTIFY_TEXT, 'Warning'); "
    "Start-Sleep -Seconds 21; $n.Dispose()"
)


def desktop(title: str, text: str) -> bool:
    """Show a notification and return at once. Never raises."""
    if os.name != "nt":
        return False
    try:
        env = {**os.environ, "VAULT_NOTIFY_TITLE": title[:60], "VAULT_NOTIFY_TEXT": text[:240]}
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", _SCRIPT],
                         env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=subprocess.CREATE_NO_WINDOW)
        return True
    except OSError as exc:
        logger.warning("desktop notification failed: %s", exc)
        return False
