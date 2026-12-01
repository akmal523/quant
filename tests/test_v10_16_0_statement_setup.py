"""v10.16.0: monthly statement, plan setup in Telegram, digest section."""
from datetime import date

from quant.engine import notify
from quant.engine import plan as P
from quant.engine import telegram_bot as B


def test_statement_period_is_the_last_full_plan_month():
    assert P.statement_period(date(2026, 12, 3), 2) == \
        (date(2026, 11, 2), date(2026, 12, 1), date(2027, 1, 2))
    # before this month's plan day: the month before
    assert P.statement_period(date(2026, 12, 1), 2)[0] == date(2026, 10, 2)
    assert P.statement_period(date(2027, 1, 3), 2)[2] == date(2027, 2, 2)


def test_statement_splits_plan_buys_from_other_trades():
    trades = [{"date": date(2026, 11, 2), "symbol": "W", "action": "buy", "amount_eur": 200},
              {"date": date(2026, 11, 9), "symbol": "A", "action": "buy", "amount_eur": 256},
              {"date": date(2026, 11, 9), "symbol": "B", "action": "sell", "amount_eur": 259},
              {"date": date(2026, 10, 30), "symbol": "A", "action": "buy", "amount_eur": 99}]
    w = {"plan": 200, "to_cash": 100, "free": 0, "free_to": None}
    lines = P.statement_lines(trades, {"W": 200.0}, P.PlanSettings(), w,
                              date(2026, 11, 2), date(2026, 12, 1), date(2027, 1, 2))
    assert lines[0] == ("Month 2 Nov - 1 Dec: savings plan 200 EUR recorded of 200 EUR "
                        "planned.")
    assert lines[1] == "Other buys 256 EUR, sales 259 EUR."
    assert lines[2] == "Next: savings plan 200 EUR on 2 Jan, 100 EUR to cash."


def test_statement_says_when_the_plan_buy_is_missing():
    w = {"plan": 200, "to_cash": 0, "free": 0, "free_to": None}
    lines = P.statement_lines([], {"W": 200.0}, P.PlanSettings(), w,
                              date(2026, 11, 2), date(2026, 12, 1), date(2027, 1, 2))
    assert "record it with /buy" in lines[0]


def test_digest_shows_the_month_section():
    text = notify.build_digest({"today": date(2026, 12, 3), "items": [],
                                "month": ["Month 2 Nov - 1 Dec: ..."]})
    assert "This month:\n- Month 2 Nov - 1 Dec" in text


def test_setup_asks_five_questions_and_saves(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "_path", lambda: str(tmp_path / "plan.yaml"))
    s = B.Session()
    assert "Question 1 of 5" in B.handle("/plan", s)
    assert "Please send a number" in B.handle("lots", s)
    assert "400 EUR (half" in B.handle("800", s)
    assert "1,200 EUR" in B.handle("ok", s)
    B.handle("5000", s)
    assert "Question 5 of 5" in B.handle("40", s)
    assert "Send three numbers" in B.handle("70/25", s)
    out = B.handle("70/25/5", s)
    assert out.startswith("Saved. Here is what I understood:") and s.setup is None
    got = P.load_settings(str(tmp_path / "plan.yaml"))
    assert got.income == 800 and got.spending == 400 and got.cash_goal == 5000
    assert got.cash_share == 0.4 and got.pots == {"core": 70.0, "active": 25.0, "spec": 5.0}


def test_setup_can_be_cancelled_and_survives_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "_path", lambda: str(tmp_path / "plan.yaml"))
    s = B.Session()
    B.handle("/plan setup", s)
    B.handle("900", s)
    restored = B.Session({"setup": s.setup})
    assert restored.setup["step"] == 1
    assert "stopped" in B.handle("/cancel", restored) and restored.setup is None


def test_help_ends_with_the_rules_note():
    assert B.HELP.endswith("it is not financial advice.")
