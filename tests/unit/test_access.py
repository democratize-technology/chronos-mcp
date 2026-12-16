"""Unit tests for access levels (read-only, no-send, everything)"""

from datetime import datetime
from unittest.mock import Mock, patch

import pytz
import pytest
from fastmcp import FastMCP

from chronos_mcp.access import (
    ALL_TOOLS,
    EVERYTHING,
    NO_SEND,
    READ_ONLY,
    READ_ONLY_TOOLS,
    access_from_args,
    resolve_access_level,
    set_access_level,
)
from chronos_mcp.bulk import BulkOperationManager
from chronos_mcp.calendars import CalendarManager
from chronos_mcp.events import EventManager
from chronos_mcp.exceptions import AccessDeniedError, CalendarNotFoundError
from chronos_mcp.tools import register_all_tools

ICS_WITH_ATTENDEE = (
    "BEGIN:VCALENDAR\r\n"
    "VERSION:2.0\r\n"
    "PRODID:-//test//EN\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:evt-1\r\n"
    "SUMMARY:Meeting\r\n"
    "DTSTART:20260101T100000Z\r\n"
    "DTEND:20260101T110000Z\r\n"
    "ATTENDEE;CN=Alice:mailto:alice@example.com\r\n"
    "END:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)

ICS_WITHOUT_ATTENDEE = (
    "BEGIN:VCALENDAR\r\n"
    "VERSION:2.0\r\n"
    "PRODID:-//test//EN\r\n"
    "BEGIN:VEVENT\r\n"
    "UID:evt-1\r\n"
    "SUMMARY:Meeting\r\n"
    "DTSTART:20260101T100000Z\r\n"
    "DTEND:20260101T110000Z\r\n"
    "END:VEVENT\r\n"
    "END:VCALENDAR\r\n"
)

ATTENDEES = [{"email": "alice@example.com", "name": "Alice"}]


@pytest.fixture(autouse=True)
def restore_access_level():
    """Reset the global access level after each test"""
    yield
    set_access_level(EVERYTHING)


@pytest.fixture
def event_manager():
    manager = EventManager(Mock(spec=CalendarManager))
    manager.calendars.get_calendar.return_value = Mock()
    return manager


class TestResolveAccessLevel:
    def test_default(self, monkeypatch):
        monkeypatch.delenv("CHRONOS_ACCESS", raising=False)
        assert resolve_access_level() == EVERYTHING

    def test_env_var(self, monkeypatch):
        monkeypatch.setenv("CHRONOS_ACCESS", READ_ONLY)
        assert resolve_access_level() == READ_ONLY

    def test_flag_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("CHRONOS_ACCESS", READ_ONLY)
        assert resolve_access_level(NO_SEND) == NO_SEND

    def test_invalid_value_lists_valid_levels(self):
        with pytest.raises(ValueError) as exc_info:
            resolve_access_level("bogus")
        message = str(exc_info.value)
        assert "bogus" in message
        for level in (READ_ONLY, NO_SEND, EVERYTHING):
            assert level in message

    def test_access_from_args_space_form(self):
        assert access_from_args(["--access", READ_ONLY]) == READ_ONLY

    def test_access_from_args_equals_form(self):
        assert access_from_args(["--access=no-send"]) == NO_SEND

    def test_access_from_args_missing_value(self):
        with pytest.raises(ValueError):
            access_from_args(["--access"])

    def test_access_from_args_absent(self):
        assert access_from_args(["--verbose"]) is None


async def _tool_names(mcp):
    """Registered tool names; fastmcp 2 has get_tools(), fastmcp 3+ list_tools()."""
    if hasattr(mcp, "get_tools"):
        return set(await mcp.get_tools())
    return {t.name for t in await mcp.list_tools()}


class TestRegistration:
    @pytest.mark.asyncio
    async def test_everything_registers_all_tools(self):
        mcp = FastMCP("test")
        register_all_tools(mcp, {}, EVERYTHING)
        assert await _tool_names(mcp) == ALL_TOOLS

    @pytest.mark.asyncio
    async def test_read_only_registers_only_read_tools(self):
        mcp = FastMCP("test")
        register_all_tools(mcp, {}, READ_ONLY)
        names = await _tool_names(mcp)
        assert names == READ_ONLY_TOOLS
        assert "create_event" not in names
        assert "bulk_delete_events" not in names

    @pytest.mark.asyncio
    async def test_default_is_everything(self):
        mcp = FastMCP("test")
        register_all_tools(mcp, {})
        assert await _tool_names(mcp) == ALL_TOOLS


class TestNoSend:
    def test_create_with_attendees_refused(self, event_manager):
        set_access_level(NO_SEND)
        with pytest.raises(AccessDeniedError):
            event_manager.create_event(
                "cal-1",
                "Meeting",
                datetime(2026, 1, 1, 10, 0, tzinfo=pytz.utc),
                datetime(2026, 1, 1, 11, 0, tzinfo=pytz.utc),
                attendees=ATTENDEES,
            )
        event_manager.calendars.get_calendar.assert_not_called()

    def test_create_without_attendees_allowed(self, event_manager):
        set_access_level(NO_SEND)
        event_manager.calendars.get_calendar.return_value = None
        with pytest.raises(CalendarNotFoundError):
            event_manager.create_event(
                "cal-1",
                "Meeting",
                datetime(2026, 1, 1, 10, 0, tzinfo=pytz.utc),
                datetime(2026, 1, 1, 11, 0, tzinfo=pytz.utc),
            )

    def test_everything_allows_attendees(self, event_manager):
        event_manager.calendars.get_calendar.return_value = None
        with pytest.raises(CalendarNotFoundError):
            event_manager.create_event(
                "cal-1",
                "Meeting",
                datetime(2026, 1, 1, 10, 0, tzinfo=pytz.utc),
                datetime(2026, 1, 1, 11, 0, tzinfo=pytz.utc),
                attendees=ATTENDEES,
            )

    def test_update_event_with_attendees_refused(self, event_manager):
        set_access_level(NO_SEND)
        caldav_event = Mock()
        caldav_event.data = ICS_WITH_ATTENDEE
        with patch("chronos_mcp.events.get_item_with_fallback", return_value=caldav_event):
            with pytest.raises(AccessDeniedError):
                event_manager.update_event("cal-1", "evt-1", summary="New title")

    def test_update_setting_attendees_refused(self, event_manager):
        set_access_level(NO_SEND)
        caldav_event = Mock()
        caldav_event.data = ICS_WITHOUT_ATTENDEE
        with patch("chronos_mcp.events.get_item_with_fallback", return_value=caldav_event):
            with pytest.raises(AccessDeniedError):
                event_manager.update_event("cal-1", "evt-1", attendees=ATTENDEES)

    def test_update_event_without_attendees_allowed(self, event_manager):
        set_access_level(NO_SEND)
        caldav_event = Mock()
        caldav_event.data = ICS_WITHOUT_ATTENDEE
        with patch("chronos_mcp.events.get_item_with_fallback", return_value=caldav_event):
            with patch.object(EventManager, "_parse_caldav_event", return_value=Mock()):
                result = event_manager.update_event("cal-1", "evt-1", summary="New title")
        assert result is not None

    def test_delete_event_with_attendees_refused(self, event_manager):
        set_access_level(NO_SEND)
        caldav_event = Mock()
        caldav_event.data = ICS_WITH_ATTENDEE
        with patch("chronos_mcp.events.get_item_with_fallback", return_value=caldav_event):
            with pytest.raises(AccessDeniedError):
                event_manager.delete_event("cal-1", "evt-1")
        caldav_event.delete.assert_not_called()

    def test_delete_event_without_attendees_allowed(self, event_manager):
        set_access_level(NO_SEND)
        caldav_event = Mock()
        caldav_event.data = ICS_WITHOUT_ATTENDEE
        with patch("chronos_mcp.events.get_item_with_fallback", return_value=caldav_event):
            assert event_manager.delete_event("cal-1", "evt-1") is True
        caldav_event.delete.assert_called_once()

    def test_bulk_delete_respects_no_send_per_item(self, event_manager):
        set_access_level(NO_SEND)
        event_with_attendees = Mock()
        event_with_attendees.data = ICS_WITH_ATTENDEE
        event_without_attendees = Mock()
        event_without_attendees.data = ICS_WITHOUT_ATTENDEE
        with patch(
            "chronos_mcp.events.get_item_with_fallback",
            side_effect=[event_with_attendees, event_without_attendees],
        ):
            bulk_manager = BulkOperationManager(event_manager=event_manager)
            result = bulk_manager.bulk_delete_events("cal-1", ["evt-1", "evt-2"])
        assert result.failed == 1
        assert result.successful == 1
        failed = next(r for r in result.results if not r.success)
        assert "no-send" in failed.error
