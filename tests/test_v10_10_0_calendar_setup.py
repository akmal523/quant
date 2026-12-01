"""test_v10_10_0_calendar_setup.py — calendar link and gift list set up from chat/UI/CLI."""
from __future__ import annotations

import os
import stat

import pytest

from quant import paths
from quant.engine import occasions as O
from quant.engine import telegram_bot as B

URL = "https://calendar.google.com/calendar/ical/abc%40group/private-SECRET123/basic.ics"
ICS = (
    "BEGIN:VEVENT\nSUMMARY:Anna Smith\nDTSTART;VALUE=DATE:20200316\nRRULE:FREQ=YEARLY\nEND:VEVENT\n"
    "BEGIN:VEVENT\nSUMMARY:Bob Jones\nDTSTART;VALUE=DATE:20200902\nRRULE:FREQ=YEARLY\nEND:VEVENT\n"
    "BEGIN:VEVENT\nSUMMARY:Dentist\nDTSTART;VALUE=DATE:20261105\nEND:VEVENT\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    out.mkdir()
    monkeypatch.setattr(paths, "DATA_DIR", data)
    monkeypatch.setattr(paths, "OUTPUTS_DIR", out)
    monkeypatch.delenv(O.ENV_KEY, raising=False)
    monkeypatch.setattr(O, "_fetch", lambda url: ICS)
    return tmp_path


def test_url_validation():
    assert O.validate_calendar_url(URL) == URL
    assert O.validate_calendar_url("https://cloud.example.org/cal/me.ics")
    for bad in ("http://calendar.google.com/x", "https://evil.example/x", "nonsense", ""):
        with pytest.raises(ValueError):
            O.validate_calendar_url(bad)


def test_set_clear_keeps_lines_and_mode(env):
    envf = env / ".env.local"
    envf.write_text("OTHER=1\nQUANT_CALENDAR_ICS_URL=https://old.example/a.ics\nKEEP=2\n")
    O.set_calendar_url(URL)
    text = envf.read_text()
    assert "OTHER=1" in text and "KEEP=2" in text and "old.example" not in text
    assert stat.S_IMODE(os.stat(envf).st_mode) == 0o600
    assert O._ics_url() == URL
    O.clear_calendar_url()
    assert envf.read_text() == "OTHER=1\nKEEP=2\n"
    assert O._ics_url() is None


def test_cache_cleared_when_url_changes(env):
    (env / "out" / O.CACHE_NAME).write_text("x")
    O.set_calendar_url(URL)
    assert not (env / "out" / O.CACHE_NAME).exists()


def test_status_has_no_url_and_lists_unmatched(env):
    assert O.calendar_status()["connected"] is False
    O.set_calendar_url(URL)
    O.add_occasion("Anna", "16.03")
    st = O.calendar_status()
    assert st["connected"] and st["events"] == 3
    assert st["matched"] == ["Anna"]
    assert st["unmatched_birthday_like"] == ["Bob Jones"]
    assert "SECRET123" not in repr(st)


def test_add_remove_pot_import(env):
    O.add_occasion("Aunt Clara", "16.03.", budget_eur="12,5")
    O.add_occasion("Easter", "easter")
    O.set_gift_pot(35)
    O.set_remind_days(5)
    cfg = O.load_config()
    assert cfg["gift_pot_eur_month"] == 35 and cfg["remind_days_before"] == 5
    clara = cfg["occasions"][0]
    assert clara["date"] == "03-16" and clara["match"] == "Aunt Clara"
    assert clara["budget_eur"] == 12.5
    assert cfg["occasions"][1]["easter"] is True
    assert O.remove_occasion("aunt clara") is True
    assert O.remove_occasion("nobody") is False
    O.set_calendar_url(URL)
    assert O.import_from_calendar(10) == ["Anna Smith", "Bob Jones"]
    assert O.import_from_calendar() == []
    assert O.load_config()["occasions"][-1]["budget_eur"] == 10


@pytest.mark.parametrize("bad", ["31.02", "32.01", "1.13", "abc", "16", "16.03.2020"])
def test_invalid_dates(env, bad):
    with pytest.raises(ValueError):
        O.add_occasion("X", bad)


def test_leap_day_ok(env):
    O.add_occasion("Leap", "29.02")
    assert O.load_config()["occasions"][0]["date"] == "02-29"


def test_telegram_calendar_link_deletes_message(env):
    calls = []

    def api(token, method, params, timeout):
        calls.append((method, params))
        if method == "getUpdates":
            return {"ok": True, "result": [{"update_id": 1, "message": {
                "chat": {"id": 42}, "message_id": 77, "date": 1,
                "text": f"/calendar {URL}"}}]}
        return {"ok": True}

    cfg = {"telegram_bot_token": "T", "telegram_chat_id": "42"}
    B.poll_once(cfg, B.Session(), 0, api=api, now=1)
    methods = [m for m, _ in calls]
    assert "deleteMessage" in methods
    assert dict(calls[methods.index("deleteMessage")][1]) == {"chat_id": "42", "message_id": 77}
    sent = [p["text"] for m, p in calls if m == "sendMessage"][0]
    assert "SECRET123" not in sent and "http" not in sent and "deleted" in sent
    assert O._ics_url() == URL


def test_telegram_bad_link_and_off_and_status(env):
    s = B.Session()
    reply = B.handle("/calendar https://evil.example/x", s)
    assert "calendar link" in reply and not s.drop_message
    assert "Google Calendar" in B.handle("/calendar", s)
    B.handle(f"/calendar {URL}", s)
    assert "3 events" in B.handle("/calendar", s)
    assert "SECRET123" not in B.handle("/calendar", s)
    assert B.handle("/calendar off", s) == "Calendar disconnected."
    assert O._ics_url() is None


def test_telegram_gift_commands(env):
    s = B.Session()
    assert B.handle('/gift add "Aunt Clara" 16.03 20', s) == "Added Aunt Clara."
    assert B.handle("/gift add Uncle Tom 02.09", s) == "Added Uncle Tom."
    assert B.handle("/gift add Cousin Li 05.05 12,5", s) == "Added Cousin Li."
    occs = {o["name"]: o for o in O.load_config()["occasions"]}
    assert occs["Aunt Clara"]["budget_eur"] == 20 and occs["Aunt Clara"]["date"] == "03-16"
    assert occs["Uncle Tom"]["date"] == "09-02" and "budget_eur" not in occs["Uncle Tom"]
    assert occs["Cousin Li"]["budget_eur"] == 12.5
    assert "Not a date" in B.handle("/gift add Bad 31.02", s)
    assert "35" in B.handle("/gift pot 35", s)
    assert B.handle('/gift remove "Aunt Clara"', s) == "Removed Aunt Clara."
    assert "Aunt Clara" not in O.load_config()["occasions"].__repr__()
    assert "Gift pot" in B.handle("/gift", s)


def test_telegram_gift_import(env):
    s = B.Session()
    assert "No calendar" in B.handle("/gift import", s)
    O.set_calendar_url(URL)
    assert B.handle("/gift import 10", s) == "Added: Anna Smith, Bob Jones"


def test_help_and_commands():
    names = [c for c, _ in B.COMMANDS]
    assert "gift" in names and "calendar" in names
    for needle in ("/gift add", "/calendar LINK", "/calendar off", "/gift import"):
        assert needle in B.HELP
    assert "no /confirm" in B.HELP


def test_cli_status(env, capsys):
    from quant.cli import main

    assert main(["calendar"]) == 0
    assert "not connected" in capsys.readouterr().out
