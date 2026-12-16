"""Smoke tests against a real Radicale CalDAV server (marked ``smoke``)."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from chronos_mcp.exceptions import EventNotFoundError
from chronos_mcp.tools import events as event_tools

pytestmark = pytest.mark.smoke


def test_create_and_delete_event(smoke_env):
    events = smoke_env["events"]
    calendar_uid = smoke_env["calendar_uid"]
    start = datetime(2026, 6, 1, 10, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=1)

    event = events.create_event(calendar_uid, "Smoke Event", start, end, account_alias="smoke")
    assert event is not None
    assert event.summary == "Smoke Event"

    found = events.get_events_range(calendar_uid, start, end, account_alias="smoke")
    assert any(e.uid == event.uid for e in found)

    assert events.delete_event(calendar_uid, event.uid, account_alias="smoke") is True

    remaining = events.get_events_range(calendar_uid, start, end, account_alias="smoke")
    assert not any(e.uid == event.uid for e in remaining)
    with pytest.raises(EventNotFoundError):
        events.delete_event(calendar_uid, event.uid, account_alias="smoke")


@pytest.mark.xfail(
    reason="update_event writes LAST-MODIFIED in a format vobject cannot parse; "
    "see PR #37 (fix: update_event corrupts LAST-MODIFIED)",
    strict=True,
)
def test_update_event(smoke_env):
    events = smoke_env["events"]
    calendar_uid = smoke_env["calendar_uid"]
    start = datetime(2026, 6, 2, 10, 0, tzinfo=timezone.utc)
    event = events.create_event(calendar_uid, "Before Update", start, start, account_alias="smoke")

    updated = events.update_event(
        calendar_uid, event.uid, summary="After Update", account_alias="smoke"
    )
    assert updated is not None
    assert updated.summary == "After Update"


def test_recurring_event(smoke_env):
    events = smoke_env["events"]
    calendar_uid = smoke_env["calendar_uid"]
    start = datetime(2026, 6, 3, 9, 0, tzinfo=timezone.utc)
    rrule = "FREQ=WEEKLY;BYDAY=WE;COUNT=4"

    event = events.create_event(
        calendar_uid,
        "Smoke Recurring",
        start,
        start + timedelta(hours=1),
        recurrence_rule=rrule,
        account_alias="smoke",
    )
    assert event is not None
    assert event.recurrence_rule == rrule

    month = events.get_events_range(
        calendar_uid, start, start + timedelta(days=30), account_alias="smoke"
    )
    assert any(e.uid == event.uid for e in month)


def test_task_create_and_update(smoke_env):
    tasks = smoke_env["tasks"]
    calendar_uid = smoke_env["calendar_uid"]

    task = tasks.create_task(calendar_uid, "Smoke Task", account_alias="smoke")
    assert task is not None
    assert task.summary == "Smoke Task"

    listed = tasks.list_tasks(calendar_uid, account_alias="smoke")
    assert any(t.uid == task.uid for t in listed)

    updated = tasks.update_task(task.uid, calendar_uid, priority=5, account_alias="smoke")
    assert updated is not None
    assert updated.priority == 5


def test_journal_create_and_list(smoke_env):
    journals = smoke_env["journals"]
    calendar_uid = smoke_env["calendar_uid"]

    journal = journals.create_journal(calendar_uid, "Smoke Journal", account_alias="smoke")
    assert journal is not None
    assert journal.summary == "Smoke Journal"

    listed = journals.list_journals(calendar_uid, account_alias="smoke")
    assert any(j.uid == journal.uid for j in listed)


def test_search_events(smoke_env):
    """Tool-level search over a specific calendar with a date range."""
    event_tools._managers.update(
        {
            "event_manager": smoke_env["events"],
            "calendar_manager": smoke_env["calendars"],
            "account_manager": smoke_env["accounts"],
        }
    )
    events = smoke_env["events"]
    calendar_uid = smoke_env["calendar_uid"]
    start = datetime(2026, 6, 4, 10, 0, tzinfo=timezone.utc)
    created = events.create_event(
        calendar_uid, "Smoke Searchable", start, start, account_alias="smoke"
    )
    assert created is not None

    result = asyncio.run(
        event_tools.search_events(
            query="Smoke Searchable",
            fields=["summary"],
            date_start="2026-06-01",
            date_end="2026-06-30",
            calendar_uid=calendar_uid,
            max_results=10,
            account="smoke",
        )
    )
    assert result["success"] is True
    summaries = [m.get("summary") for m in result["matches"]]
    assert "Smoke Searchable" in summaries
