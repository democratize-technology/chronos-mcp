"""Access levels controlling which MCP tools are available.

Levels:
- ``read-only``: only read tools are registered.
- ``no-send``: all tools, but events with attendees cannot be created,
  updated or deleted.
- ``everything`` (default): unchanged behaviour.

Resolved from the ``--access`` CLI flag, the ``CHRONOS_ACCESS`` env var,
or the default, in that order.
"""

from __future__ import annotations

import os

from .exceptions import AccessDeniedError

READ_ONLY = "read-only"
NO_SEND = "no-send"
EVERYTHING = "everything"
VALID_ACCESS_LEVELS = (READ_ONLY, NO_SEND, EVERYTHING)

# Every tool registered by tools/*.py (see register_all_tools).
ALL_TOOLS = frozenset(
    {
        "add_account",
        "list_accounts",
        "remove_account",
        "test_account",
        "list_calendars",
        "create_calendar",
        "delete_calendar",
        "create_event",
        "get_events_range",
        "delete_event",
        "update_event",
        "create_recurring_event",
        "search_events",
        "create_task",
        "list_tasks",
        "update_task",
        "delete_task",
        "create_journal",
        "list_journals",
        "update_journal",
        "delete_journal",
        "bulk_create_events",
        "bulk_delete_events",
        "bulk_create_tasks",
        "bulk_delete_tasks",
        "bulk_create_journals",
        "bulk_delete_journals",
    }
)

# Tools kept in read-only mode; the rest of ALL_TOOLS is removed after registration.
READ_ONLY_TOOLS = frozenset(
    {
        "list_accounts",
        "test_account",
        "list_calendars",
        "get_events_range",
        "search_events",
        "list_tasks",
        "list_journals",
    }
)

_access_level = EVERYTHING


def access_from_args(argv: list[str]) -> str | None:
    """Extract the --access flag value from argv ('--access X' or '--access=X')."""
    for i, arg in enumerate(argv):
        if arg == "--access":
            if i + 1 >= len(argv):
                valid = ", ".join(VALID_ACCESS_LEVELS)
                raise ValueError(f"--access requires a value (valid levels: {valid})")
            return argv[i + 1]
        if arg.startswith("--access="):
            return arg[len("--access=") :]
    return None


def resolve_access_level(cli_value: str | None = None) -> str:
    """Resolve the access level: CLI flag wins, then CHRONOS_ACCESS, then default."""
    value = cli_value or os.environ.get("CHRONOS_ACCESS") or EVERYTHING
    if value not in VALID_ACCESS_LEVELS:
        valid = ", ".join(VALID_ACCESS_LEVELS)
        raise ValueError(f"Invalid access level {value!r} (valid levels: {valid})")
    return value


def set_access_level(level: str) -> None:
    """Set the active access level for the process."""
    global _access_level
    _access_level = level


def get_access_level() -> str:
    """Return the active access level."""
    return _access_level


def enforce_no_send(has_attendees: bool) -> None:
    """Raise AccessDeniedError in no-send mode when attendees are involved."""
    if _access_level == NO_SEND and has_attendees:
        raise AccessDeniedError("Access level 'no-send' forbids modifying events with attendees")
