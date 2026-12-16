"""Real-server smoke tests: run managers against a local Radicale CalDAV server.

Run with: pytest tests/smoke -m smoke
Requires the ``radicale`` package (part of the ``dev`` extra); tests skip
cleanly when it is not installed.
"""

import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

from chronos_mcp import credentials as credentials_module
from chronos_mcp.accounts import AccountManager
from chronos_mcp.calendars import CalendarManager
from chronos_mcp.config import ConfigManager
from chronos_mcp.events import EventManager
from chronos_mcp.journals import JournalManager
from chronos_mcp.models import Account
from chronos_mcp.tasks import TaskManager

RADICALE_CONFIG = """\
[server]
hosts = 127.0.0.1:{port}
[storage]
filesystem_folder = {root}/data
[auth]
type = none
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="session")
def radicale_base_url():
    """Start a Radicale server on a free localhost port; skip if not installed."""
    pytest.importorskip("radicale")
    root = Path(tempfile.mkdtemp(prefix="chronos-smoke-radicale-"))
    port = _free_port()
    config = root / "config"
    config.write_text(RADICALE_CONFIG.format(port=port, root=root))
    process = subprocess.Popen(
        [sys.executable, "-m", "radicale", "--config", str(config)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}/"
    try:
        for _ in range(50):
            try:
                if urllib.request.urlopen(base_url, timeout=1).status == 200:
                    break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail("Radicale server did not start within 10 seconds")
        yield base_url
    finally:
        process.terminate()
        process.wait()


@pytest.fixture(scope="session")
def smoke_env(radicale_base_url):
    """AccountManager and one calendar on the Radicale server, config in a temp dir."""
    root = Path(tempfile.mkdtemp(prefix="chronos-smoke-config-"))
    credential_manager = credentials_module.get_credential_manager()
    keyring_was_available = credential_manager.keyring_available
    # Keep smoke tests out of the system keyring: store passwords in the temp config.
    credential_manager.keyring_available = False
    try:
        with patch("chronos_mcp.config.Path.home", return_value=root):
            config = ConfigManager()
            accounts = AccountManager(config)
            accounts.config.add_account(
                Account(
                    alias="smoke",
                    url=radicale_base_url,
                    username="smoke",
                    password="smoke",
                )
            )
            assert accounts.connect_account("smoke")
            calendars = CalendarManager(accounts)
            calendar = calendars.create_calendar(name="smoke", account_alias="smoke")
            assert calendar is not None
            yield {
                "accounts": accounts,
                "calendars": calendars,
                "calendar_uid": calendar.uid,
                "events": EventManager(calendars),
                "tasks": TaskManager(calendars),
                "journals": JournalManager(calendars),
            }
    finally:
        credential_manager.keyring_available = keyring_was_available
