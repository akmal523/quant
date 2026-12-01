"""test_v10_9_2_savings_occasions.py — savings-plan heads-up, occasions, honest return."""
from __future__ import annotations

from datetime import date

import pytest

from quant.engine import flows, notify, occasions, reminders
from quant.engine import telegram_bot as B

ROWS = [{"Symbol": "EUNL.DE", "Plan_EUR_month": 200},
        {"Symbol": "X", "Plan_EUR_month": float("nan")},
        {"Symbol": "Y", "Plan_EUR_month": 0},
        {"Symbol": "Z", "Plan_EUR_month": None}]


def test_plan_tomorrow_today_rollover_none():
    assert reminders.upcoming_savings_plan(date(2026, 12, 1), 2, ROWS) == (
        "Tomorrow (2 Dec): savings plan buys 200 EUR EUNL.DE automatically - nothing to do.")
    assert reminders.upcoming_savings_plan(date(2026, 12, 2), 2, ROWS).startswith("Today (2 Dec)")
    assert reminders.upcoming_savings_plan(date(2026, 11, 30), 1, ROWS).startswith(
        "Tomorrow (1 Dec)")
    assert reminders.upcoming_savings_plan(date(2026, 12, 5), 2, ROWS) is None
    assert reminders.upcoming_savings_plan(date(2026, 12, 1), 2, [ROWS[1], ROWS[2]]) is None
    assert reminders.upcoming_savings_plan(date(2026, 12, 1), None, ROWS) is None


def test_not_recorded_message():
    rem = {"amount_eur": 200.0, "date": date(2026, 12, 2)}
    assert reminders.not_recorded_message(rem, ROWS) == (
        "Savings plan of 2 Dec 2026 (200 EUR) not recorded yet: send /buy EUNL.DE 200 "
        "once it shows in Trade Republic.")


def test_occasions_year_wrap_easter_budget():
    occs = [{"name": "Xmas", "date": "12-24", "budget_eur": 100},
            {"name": "NY", "date": "01-02"},
            {"name": "Easter", "easter": True, "budget_eur": 40}]
    got = occasions.upcoming(occs, date(2026, 12, 20), days=20)
    assert [o["name"] for o in got] == ["Xmas", "NY"]
    assert got[0]["days_left"] == 4 and got[0]["budget_eur"] == 100
    assert got[1]["date"] == date(2027, 1, 2) and got[1]["budget_eur"] is None
    east = occasions.upcoming(occs, date(2027, 3, 20), days=14)
    assert east[0]["date"] == date(2027, 3, 28)


ICS = ("BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:Birthday of Frie\r\n nd A\r\n"
       "DTSTART;VALUE=DATE:20200317\r\nRRULE:FREQ=YEARLY\r\nEND:VEVENT\r\n"
       "BEGIN:VEVENT\r\nSUMMARY:Dentist\r\nDTSTART;VALUE=DATE:20261205\r\nEND:VEVENT\r\n"
       "END:VCALENDAR\r\n")


def test_ics_override(tmp_path, monkeypatch):
    events = occasions.parse_ics(ICS)
    assert events[0]["summary"] == "Birthday of Friend A" and events[0]["yearly"]
    occs = [{"name": "Friend A", "match": "friend a", "date": "03-16"},
            {"name": "Dentist2", "date": "05-05"}]
    out = occasions.apply_calendar(occs, events, date(2027, 3, 1))
    assert out[0]["date"] == "03-17" and out[1]["date"] == "05-05"
    # fetch is monkeypatched, no network; failure falls back silently
    monkeypatch.setenv("QUANT_CALENDAR_ICS_URL", "http://example.invalid/x.ics")
    monkeypatch.setattr(occasions.paths, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(occasions, "_fetch", lambda url: ICS)
    assert "VEVENT" in occasions._ics_text()
    monkeypatch.setattr(occasions, "_fetch", lambda url: (_ for _ in ()).throw(OSError()))
    (tmp_path / occasions.CACHE_NAME).unlink()
    assert occasions._ics_text() is None


def test_digest_renders_savings_and_coming_up():
    snap = {"today": date(2026, 12, 1), "total": 1000.0, "day_eur": 1, "day_pct": 0.1,
            "since_pct": -3.0, "regime_word": "calm",
            "savings": ["Tomorrow (2 Dec): savings plan buys 200 EUR EUNL.DE automatically - "
                        "nothing to do."],
            "coming_up": ["Dirk: 16 Dec, in 15 days, budget 15 EUR"], "items": []}
    text = notify.build_digest(snap)
    lines = text.split("\n")
    assert "since first purchase -3.0%" in text
    assert lines[lines.index("Savings plan:") - 2].startswith("Market:")
    assert "Coming up:" in text and "- Dirk: 16 Dec" in text
    snap.pop("savings")
    snap.pop("coming_up")
    assert "Savings plan:" not in notify.build_digest(snap)


def test_todo_empty_with_savings_line(monkeypatch):
    monkeypatch.setattr(B, "_current_items", lambda: [])
    monkeypatch.setattr(B, "_savings_lines", lambda: ["Tomorrow (2 Dec): plan."])
    assert B.handle("/todo", B.Session()) == f"{B.TODO_EMPTY}\nTomorrow (2 Dec): plan."
    item = {"horizon": "Today", "verb": "buy", "symbol": "A", "amount_eur": 10}
    monkeypatch.setattr(B, "_current_items", lambda: [item])
    out = B.handle("/todo", B.Session())
    assert out.startswith("1. ") and out.endswith("Tomorrow (2 Dec): plan.")


def test_dates_command(tmp_path, monkeypatch):
    from quant import paths

    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    monkeypatch.delenv("QUANT_CALENDAR_ICS_URL", raising=False)
    (tmp_path / "occasions.yaml").write_text(
        "gift_pot_eur_month: 35\noccasions:\n  - {name: A, date: '12-16', budget_eur: 15}\n")
    out = occasions.dates_reply(date(2026, 12, 1))
    assert "- A: 16 Dec, in 15 days, budget 15 EUR" in out and "Gift pot: 35 EUR/month" in out
    assert "/dates" in B.HELP and any(c == "dates" for c, _ in B.COMMANDS)


def test_cost_based_return():
    rows = [{"Current_Value_EUR": 1000, "Broker_PnL_EUR": 100},
            {"Current_Value_EUR": 500, "Broker_PnL_EUR": -50}]
    assert flows.cost_based_return(rows, -30) == pytest.approx(20 / 1450)
    assert flows.cost_based_return(rows, None) == pytest.approx(50 / 1450)
    assert flows.cost_based_return([], 5) is None
