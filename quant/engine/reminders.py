"""
reminders.py — the savings-plan reminder lifecycle (v10.8.4, T4).

Intent: the old Portfolio reminder was a floating banner that never cleared.
A reminder is now a STATEFUL object:

  - it triggers when the plan execution date has passed this month AND the
    expected flow is not yet reflected in the ledger/holdings;
  - it clears automatically once a confirm reflects the flow;
  - it can be dismissed explicitly ("Done / Nothing changed") and the dismissal
    persists across reruns and days (stored in the ``meta`` key-value table).

It renders as a task item in the action area, never a banner between the chart
and the decisions.

Invariants:
  - Pure date math; the ``meta`` read/write never raises.
  - Returns one dict ``{kind, amount_eur, date, message, status, key}`` or None.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

_log = logging.getLogger(__name__)

KIND_SAVINGS = "savings_plan"


def _days_in_month(year: int, month: int) -> int:
    if month == 2:
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        return 29 if leap else 28
    return 30 if month in (4, 6, 9, 11) else 31


def plan_date(today: date, day: int) -> date:
    """This month's plan execution date (clamped to the month's last day)."""
    return date(today.year, today.month, min(int(day), _days_in_month(
        today.year, today.month)))


def _meta_get(conn: Any, key: str) -> str | None:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", [key]).fetchone()
        return row[0] if row else None
    except Exception:  # noqa: BLE001
        return None


def _meta_set(conn: Any, key: str, value: str) -> None:
    try:
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                     [key, str(value)])
    except Exception:  # noqa: BLE001
        pass


def _expected_amount(conn: Any, amount_eur: float | None) -> float:
    """The expected flow: the passed amount, else the sum of Plan_EUR_month."""
    if amount_eur is not None:
        return float(amount_eur)
    try:
        from quant.portfolio.portfolio import load_portfolio

        df = load_portfolio()
        if df is not None and not df.empty and "Plan_EUR_month" in df.columns:
            return float(df["Plan_EUR_month"].fillna(0).sum())
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def is_reflected(conn: Any, when: date, today: date) -> bool:
    """True when a buy flow dated in [when, today] exists (the plan landed)."""
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM flows WHERE date >= ? AND date <= ? "
            "AND type = 'buy'", [when, today]).fetchone()
        return bool(row and row[0])
    except Exception:  # noqa: BLE001
        return False


def _meta_key(when: date) -> str:
    return f"savings_reminder_dismissed_{when.isoformat()}"


def savings_plan_reminder(conn: Any, today: date | None = None,
                          day: int | None = None,
                          amount_eur: float | None = None) -> dict | None:
    """The reminder object, or None when not triggered / cleared / dismissed."""
    today = today or date.today()
    if day is None:
        try:
            from quant.portfolio.account import load_account

            day = load_account().savings_plan_day
        except Exception:  # noqa: BLE001
            day = None
    if not day:
        return None
    when = plan_date(today, int(day))
    if today < when:
        return None
    if _meta_get(conn, _meta_key(when)) is not None:
        return None
    if is_reflected(conn, when, today):
        return None
    amount = _expected_amount(conn, amount_eur)
    if amount <= 0:
        return None   # no savings plan in the table: nothing to remind (v10.8.10)
    from quant.ui import copy as C

    message = C.SAVINGS_PLAN_REMINDER.format(
        amount=f"{amount:.0f}", date=C.fmt_date(when))
    return {"kind": KIND_SAVINGS, "amount_eur": amount, "date": when,
            "message": message, "status": "open", "key": _meta_key(when)}


def dismiss(conn: Any, today: date | None = None, day: int | None = None) -> bool:
    """Mark the reminder done for this month (persists across reruns/days)."""
    today = today or date.today()
    if day is None:
        try:
            from quant.portfolio.account import load_account

            day = load_account().savings_plan_day
        except Exception:  # noqa: BLE001
            return False
    if not day:
        return False
    when = plan_date(today, int(day))
    _meta_set(conn, _meta_key(when), today.isoformat())
    return True


# ── v10.9.2: the heads-up (the broker runs the plan; never a to-do) ──────────

def _plan_amounts(rows: list[dict] | None) -> dict[str, float]:
    """Per-symbol monthly plan amount; rows without a positive plan are skipped."""
    out: dict[str, float] = {}
    for r in rows or []:
        sym = str(r.get("Symbol") or "").strip()
        try:
            amt = float(r.get("Plan_EUR_month"))
        except (TypeError, ValueError):
            continue
        if not sym or amt != amt or amt <= 0:
            continue
        out[sym] = out.get(sym, 0.0) + amt
    return out


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def upcoming_savings_plan(today: date, day: int | None,
                          rows: list[dict] | None) -> str | None:
    """"Tomorrow (2 Dec): savings plan buys ..." when the plan runs today/tomorrow."""
    if not day:
        return None
    amounts = _plan_amounts(rows)
    if not amounts:
        return None
    tomorrow = today + timedelta(days=1)
    if plan_date(today, int(day)) == today:
        word, when = "Today", today
    elif plan_date(tomorrow, int(day)) == tomorrow:
        word, when = "Tomorrow", tomorrow
    else:
        return None
    buys = _join([f"{a:.0f} EUR {s}" for s, a in amounts.items()])
    return (f"{word} ({when.day} {when.strftime('%b')}): savings plan buys "
            f"{buys} automatically - nothing to do.")


def not_recorded_message(reminder: dict, rows: list[dict] | None) -> str:
    """The "not recorded yet" line: what to send once the buy shows in the broker."""
    from quant.ui import copy as C

    amounts = _plan_amounts(rows)
    total = sum(amounts.values()) or float(reminder.get("amount_eur") or 0)
    cmds = _join([f"/buy {s} {a:.0f}" for s, a in amounts.items()]) if amounts else "/buy"
    return (f"Savings plan of {C.fmt_date(reminder['date'])} ({total:.0f} EUR) "
            f"not recorded yet: send {cmds} once it shows in Trade Republic.")


def savings_lines(conn: Any, today: date | None = None, day: int | None = None,
                  rows: list[dict] | None = None) -> list[str]:
    """The savings-plan lines for the digest and /todo. Never raises."""
    try:
        today = today or date.today()
        if day is None:
            from quant.portfolio.account import load_account

            day = load_account().savings_plan_day
        if not day:
            return []
        if rows is None:
            from quant import paths
            from quant.portfolio.portfolio import load_portfolio

            df = load_portfolio(paths.DATA_PORTFOLIO)
            rows = [] if df is None or df.empty else df.to_dict("records")
        lines = []
        heads_up = upcoming_savings_plan(today, int(day), rows)
        if heads_up:
            lines.append(heads_up)
        amount = sum(_plan_amounts(rows).values())
        rem = savings_plan_reminder(conn, today, int(day), amount) if amount > 0 else None
        if rem:
            lines.append(not_recorded_message(rem, rows))
        return lines
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "savings_lines", type(e).__name__)
        return []
