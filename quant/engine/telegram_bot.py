"""
telegram_bot.py — update holdings and log actions from Telegram (v10.9.0; v10.9.1).

Intent: the digest arrives on the phone, next to Trade Republic; the answer
should go back the same way. The bot reads commands from the ONE configured
chat and turns them into the actions the app already has:

  /portfolio                    the holdings, value, profit, now vs target
  /set SYM VALUE PROFIT [COST]  type the three broker numbers for one holding
  /buy SYM EUR [PRICE]          add a buy to a holding (price: latest close)
  /sell SYM EUR|all [PRICE]     take a sell off a holding
  /confirm  /cancel             save or drop the pending change
  /todo                         the ONE list, numbered
  /done N                       Mark done item N of the last /todo
  /history                      the latest trades and done actions
  /commands  /help              this list (also the "/" menu in Telegram)

A table change is only a proposal until /confirm: the bot shows the same
Review diff as Update holdings, and /confirm runs Confirm and save (the table,
the snapshot, the ledger, the valuation store, the ONE list). /done runs Mark
done. No new writer exists (R-C4).

The bot runs on the computer that holds the data folder, so every change is
saved there. While that computer is off or asleep, Telegram keeps the messages
(for up to 24 hours) and the bot answers them in order when it starts again;
an answer to a message that waited says so (v10.9.1). The pending change and
the last /todo are kept in the state file, so a restart between /buy and
/confirm loses nothing.

Invariants:
  - Messages from any chat other than ``telegram_chat_id`` are ignored.
  - :func:`handle` never raises; every reply is plain text.
  - The update offset is persisted, so a restart never replays a /confirm.
  - The pending change and the last /todo survive a restart.
  - The bot token never appears in any log or reply.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any

from quant import paths
from quant.config import VALID_TIERS

STATE_NAME = "telegram_bot_state.json"
_log = logging.getLogger(__name__)

POLL_TIMEOUT = 30          # seconds; Telegram long polling
ERROR_BACKOFF = 15         # seconds after a failed poll
HISTORY_ROWS = 10
LATE_SECONDS = 120         # an answer to an older message says it waited

# The "/" menu Telegram shows in the chat (setMyCommands), in this order.
COMMANDS = [
    ("plan", "Your monthly plan; /plan FIELD VALUE changes one line"),
    ("todo", "What to do this month, numbered"),
    ("buy", "SYMBOL EUR [PRICE]: record a buy"),
    ("sell", "SYMBOL EUR|all [PRICE]: record a sell"),
    ("set", "SYMBOL VALUE PROFIT [COST] | SYMBOL core|active|spec [TARGET%]"),
    ("watch", "How close each holding is to a sell, swap or alert"),
    ("dates", "Birthdays and gifts; /gift and /calendar to edit"),
    ("help", "Every command with examples"),
]
# Still answered, not in the menu (v10.14.0): /portfolio /done /confirm /cancel
# /history /class /gift /calendar /commands.

# Inline buttons under a pending change (v10.14.0).
CONFIRM_BUTTONS = json.dumps({"inline_keyboard": [[
    {"text": "Confirm", "callback_data": "/confirm"},
    {"text": "Cancel", "callback_data": "/cancel"}]]})

HELP = (
    "Quant-AI commands:\n"
    "/plan - your monthly plan: income, spending, cash goal, savings plan, pots\n"
    "/plan FIELD VALUE - change one line, e.g. /plan income 650 (fields: income, "
    "spending, cash, share, invest, core, active, spec, cap)\n"
    "/plan setup - answer the plan questions again; /plan month - last month's statement\n"
    "/plan funds - the core fund shortlist; /plan fund add SYMBOL INDEX TER [NAME]\n"
    "/portfolio - holdings, value, profit, now vs target\n"
    "/set SYMBOL VALUE PROFIT [COST] - the broker numbers for one holding "
    "(COST = average cost per share; needed for a new holding)\n"
    "/buy SYMBOL EUR [PRICE] - add a buy (price per share in EUR; default the "
    "latest close)\n"
    "/sell SYMBOL EUR|all [PRICE] - record a sell\n"
    "/confirm, /cancel - save or drop the pending change (or tap the buttons)\n"
    "/todo - what to do, numbered\n"
    "/done N - mark item N of the last /todo done\n"
    "/history - latest trades and done actions\n"
    "/watch - per holding: score, loss alert distance, best swap candidate\n"
    "/set SYMBOL core|active|spec [TARGET%] - set a holding's pot and target, e.g. "
    "/set PSX active 20 (applies at once; a new holding is Active with no target)\n"
    "/class - every holding's pot and target\n"
    "/dates - birthdays and gifts in the next 60 days, gift pot\n"
    "/gift - birthdays and gifts for the whole year\n"
    "/gift add NAME DD.MM [BUDGET] - add one, e.g. /gift add \"Aunt Clara\" 16.03 20\n"
    "/gift remove NAME | /gift pot EUR | /gift import [BUDGET] (from your calendar)\n"
    "/calendar - calendar status and how to connect it\n"
    "/calendar LINK - save your secret iCal link (your message is deleted)\n"
    "/calendar off - disconnect it\n"
    "/gift and /calendar changes apply at once, no /confirm (not portfolio changes)\n"
    "/help, /commands - this list\n"
    "Decimals may use a comma: 12,5\n"
    "Examples: /buy EUNL.DE 100 | /sell AMZN all | /set AMZN 180 30 150\n"
    "Quant-AI applies the rules you set; it is not financial advice."
)
NO_PENDING = "Nothing to confirm. Change a holding first with /set, /buy or /sell."
CANCELLED = "Change dropped. Nothing was written."
SAVED = "Saved. {n} change(s) recorded."
SAVE_FAILED = "Could not save. Nothing was written."
NO_CHANGES = "No changes against the saved table."
PENDING_HINT = "Tap Confirm to save or Cancel to drop it (or send /confirm, /cancel)."
UNKNOWN = "Unknown command. Send /commands for the list."
NO_HOLDINGS = "No holdings saved yet."
NOT_HELD = "{sym} is not in your holdings."
NO_PRICE = "No price for {sym} yet. Add the price per share: {example}"
BAD_NUMBER = "Not a number: {text}"
USAGE = "Usage: {usage}"
TODO_EMPTY = "Nothing to do."
TODO_FIRST = "Send /todo first, then /done N with a number from that list."
TODO_RANGE = "No item {n} in the last list (1 to {last})."
DONE = "Marked done: {line}"
DONE_FAILED = "Could not save. Nothing was written."
HISTORY_EMPTY = "No trades or done actions yet."
LATE = "Sent {when} while the computer was off; answered now."


# ── Telegram API ──────────────────────────────────────────────────────────────

def _api(token: str, method: str, params: dict, timeout: float) -> dict | None:
    """One Bot API call. Returns the decoded body, or None. Never raises."""
    url = f"https://api.telegram.org/bot{token}/{method}"
    data = urllib.parse.urlencode(params).encode()
    try:
        request = urllib.request.Request(url, data=data)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body if isinstance(body, dict) else None
    except Exception:  # noqa: BLE001
        # Never include the token (it is in the URL) in a message.
        return None


def _state_path() -> str:
    return os.path.join(str(paths.OUTPUTS_DIR), STATE_NAME)


def _read_state() -> dict:
    """``{offset, pending, todo}`` from the state file; {} when absent."""
    try:
        with open(_state_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _write_state(offset: int, session: Session) -> None:
    """Atomically write the offset, the pending change and the last /todo."""
    try:
        os.makedirs(str(paths.OUTPUTS_DIR), exist_ok=True)
        tmp = _state_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"offset": int(offset), "pending": session.pending,
                       "todo": session.todo, "setup": session.setup}, f, default=str)
        os.replace(tmp, _state_path())
    except Exception:  # noqa: BLE001
        pass


# ── Parsing ───────────────────────────────────────────────────────────────────

def _num(text: str) -> float:
    """A typed number; a comma is a decimal separator (Trade Republic, DE)."""
    try:
        return float(str(text).replace("EUR", "").replace(",", ".").strip())
    except ValueError:
        raise ValueError(BAD_NUMBER.format(text=text)) from None


def _fmt(v: Any) -> str:
    return f"{float(v or 0):,.2f} EUR"


# ── The holdings table ────────────────────────────────────────────────────────

_TABLE_COLS = ["Symbol", "Avg_Entry_Price", "Current_Value_EUR", "Broker_PnL_EUR",
               "Plan_EUR_month"]


def _saved_rows() -> list[dict]:
    """The saved holdings table as broker rows (the editor's columns only)."""
    from quant.portfolio.portfolio import load_portfolio

    df = load_portfolio(paths.DATA_PORTFOLIO)
    if df is None or df.empty:
        return []
    rows = []
    for r in df.to_dict("records"):
        row = {c: r.get(c) for c in _TABLE_COLS if c in r}
        plan = row.get("Plan_EUR_month")
        if plan is None or plan != plan:   # NaN / NA: no plan
            row["Plan_EUR_month"] = None
        rows.append(row)
    return rows


def _find(rows: list[dict], symbol: str) -> dict | None:
    want = symbol.strip().upper()
    for r in rows:
        if str(r.get("Symbol") or "").strip().upper() == want:
            return r
    return None


def _live_price(symbol: str) -> float | None:
    from quant.data.currency import price_in_eur

    try:
        p = price_in_eur(symbol)
        return float(p) if p else None
    except Exception:  # noqa: BLE001
        return None


def _invested(row: dict) -> float:
    return float(row.get("Current_Value_EUR") or 0) - float(row.get("Broker_PnL_EUR") or 0)


def _apply_set(rows: list[dict], args: list[str]) -> list[dict]:
    usage = "/set SYMBOL VALUE PROFIT [COST]"
    if len(args) not in (3, 4):
        raise ValueError(USAGE.format(usage=usage))
    sym, value, profit = args[0], _num(args[1]), _num(args[2])
    rows = [dict(r) for r in rows]
    row = _find(rows, sym)
    if row is None:
        if len(args) < 4:
            raise ValueError(USAGE.format(usage="/set SYMBOL VALUE PROFIT COST "
                                                "(COST is needed for a new holding)"))
        row = {"Symbol": sym.upper(), "Plan_EUR_month": None}
        rows.append(row)
    if len(args) == 4:
        row["Avg_Entry_Price"] = _num(args[3])
    row["Current_Value_EUR"] = value
    row["Broker_PnL_EUR"] = profit
    return rows


def _apply_buy(rows: list[dict], args: list[str]) -> list[dict]:
    usage = "/buy SYMBOL EUR [PRICE]"
    if len(args) not in (2, 3):
        raise ValueError(USAGE.format(usage=usage))
    sym, amount = args[0], _num(args[1])
    if amount <= 0:
        raise ValueError(USAGE.format(usage=usage))
    rows = [dict(r) for r in rows]
    row = _find(rows, sym)
    price = _num(args[2]) if len(args) == 3 else _live_price(
        row["Symbol"] if row else sym.upper())
    if not price or price <= 0:
        raise ValueError(NO_PRICE.format(sym=sym.upper(),
                                         example=f"/buy {sym.upper()} {args[1]} 123,45"))
    if row is None:
        rows.append({"Symbol": sym.upper(), "Avg_Entry_Price": price,
                     "Current_Value_EUR": amount, "Broker_PnL_EUR": 0.0,
                     "Plan_EUR_month": None})
        return rows
    entry = float(row.get("Avg_Entry_Price") or 0)
    invested = _invested(row)
    shares = invested / entry if entry > 0 else 0.0
    new_invested = invested + amount
    new_shares = shares + amount / price
    # The profit is unchanged by a buy: value and invested both grow by the amount.
    row["Avg_Entry_Price"] = new_invested / new_shares
    row["Current_Value_EUR"] = float(row.get("Current_Value_EUR") or 0) + amount
    return rows


def _apply_sell(rows: list[dict], args: list[str]) -> list[dict]:
    usage = "/sell SYMBOL EUR|all [PRICE]"
    if len(args) not in (2, 3):
        raise ValueError(USAGE.format(usage=usage))
    sym = args[0]
    rows = [dict(r) for r in rows]
    row = _find(rows, sym)
    if row is None:
        raise ValueError(NOT_HELD.format(sym=sym.upper()))
    if args[1].lower() == "all":
        return [r for r in rows if r is not row]
    amount = _num(args[1])
    if amount <= 0:
        raise ValueError(USAGE.format(usage=usage))
    price = _num(args[2]) if len(args) == 3 else _live_price(str(row["Symbol"]))
    if not price or price <= 0:
        raise ValueError(NO_PRICE.format(sym=str(row["Symbol"]),
                                         example=f"/sell {row['Symbol']} {args[1]} 123,45"))
    entry = float(row.get("Avg_Entry_Price") or 0)
    invested = _invested(row)
    shares = invested / entry if entry > 0 else 0.0
    sold = amount / price
    if sold >= shares * (1 - 1e-6):
        return [r for r in rows if r is not row]
    value = max(0.0, float(row.get("Current_Value_EUR") or 0) - amount)
    # The average cost per share is unchanged by a sell.
    row["Current_Value_EUR"] = value
    row["Broker_PnL_EUR"] = value - (invested - sold * entry)
    return rows


def _diff_text(diff: dict) -> str:
    from quant.ui import copy as C

    summary = diff["summary"]
    if not summary["changed"]:
        return NO_CHANGES
    lines = [f"Review: bought {summary['bought_eur']:.0f} EUR, "
             f"sold {summary['sold_eur']:.0f} EUR, "
             f"realized {summary['realized_eur']:+.2f} EUR."]
    for ch in diff["changes"]:
        label = (C.DIFF_BOUGHT_SAVINGS if ch.get("savings_plan")
                 else f"Split {ch['ratio']:g}:1" if ch["kind"] == "Split"
                 else ch["kind"])
        amount = ch.get("amount_eur")
        lines.append(f"- {label} {ch['symbol']}"
                     + (f": {_fmt(amount)}" if amount else ""))
    lines.append(PENDING_HINT)
    return "\n".join(lines)


def _clean(rows: list[dict]):
    import pandas as pd

    from quant.portfolio.editor import validate_positions

    df = pd.DataFrame(rows, columns=_TABLE_COLS)
    if df["Plan_EUR_month"].isna().all():
        df = df.drop(columns=["Plan_EUR_month"])
    cleaned, _warnings, errors = validate_positions(df)
    return cleaned, errors


# ── Session ───────────────────────────────────────────────────────────────────

class Session:
    """What the bot remembers between two messages (kept in the state file)."""

    def __init__(self, state: dict | None = None) -> None:
        state = state or {}
        pending = state.get("pending")
        todo = state.get("todo")
        self.pending: dict | None = pending if isinstance(pending, dict) else None
        self.todo: list[dict] = todo if isinstance(todo, list) else []
        self.drop_message = False   # v10.10.0: set when the message holds a secret
        setup = state.get("setup")    # v10.16.0: the plan questions, one at a time
        self.setup: dict | None = setup if isinstance(setup, dict) else None


def _propose(session: Session, rows: list[dict]) -> str:
    from quant.engine.diff import diff_tables

    old = _saved_rows()
    _cleaned, errors = _clean(rows)
    if errors:
        session.pending = None
        return "\n".join(errors)
    diff = diff_tables(old, rows, prices={
        str(r["Symbol"]): p for r in old if (p := _live_price(str(r["Symbol"])))})
    session.pending = {"rows": rows, "diff": diff} if diff["summary"]["changed"] else None
    return _diff_text(diff)


def _cmd_confirm(session: Session) -> str:
    from quant.engine.confirm import confirm_save

    if session.pending is None:
        return NO_PENDING
    cleaned, errors = _clean(session.pending["rows"])
    if errors:
        return "\n".join(errors)
    sold = any(str(c.get("kind")) == "Sold"
               for c in session.pending["diff"].get("changes", []))
    res = confirm_save(cleaned, session.pending["diff"])
    session.pending = None
    if not res.get("ok"):
        return SAVE_FAILED
    return SAVED.format(n=res.get("changes", 0)) + (_proceeds_line() if sold else "")


def _proceeds_line() -> str:
    """Where the money from a sale goes (v10.13.0). Never raises."""
    try:
        from quant.engine.plan import POT_WORD, money_for_list

        m = money_for_list()
        if m["proceeds"] >= 25 and m["pot"]:
            return (f"\nMoney from your sales ({m['proceeds']:.0f} EUR) goes to the "
                    f"{POT_WORD[m['pot']].lower()} pot, furthest below its target; "
                    "the buy is on /todo.")
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "_proceeds_line", type(e).__name__)
    return ""


def _cmd_portfolio() -> str:
    from quant.engine.holdings_view import holdings_view

    holdings = holdings_view()
    if not holdings:
        return NO_HOLDINGS
    total = sum(float(h.get("value_eur") or 0) for h in holdings)
    profit = sum(float(h.get("profit_eur") or 0) for h in holdings)
    lines = [f"Portfolio {_fmt(total)}, profit {profit:+,.2f} EUR"]
    for h in sorted(holdings, key=lambda x: -float(x.get("value_eur") or 0)):
        tgt = h.get("target_weight")
        lines.append(
            f"- {h.get('name') or h['symbol']} [{h['symbol']}]: "
            f"{_fmt(h.get('value_eur'))}, profit {float(h.get('profit_eur') or 0):+,.2f} EUR, "
            f"{float(h.get('current_weight') or 0) * 100:.0f}%"
            + (f" of target {float(tgt) * 100:.0f}%" if tgt is not None else ""))
    return "\n".join(lines)


def _current_items() -> list[dict]:
    """The ONE list exactly as the Portfolio page shows it (read-only)."""
    from quant.engine import advice_state
    from quant.engine.holdings_view import holdings_view
    from quant.engine.today_list import build_items
    from quant.reporting.artifacts import read_regime

    items = build_items(holdings_view(), regime=read_regime())
    return advice_state.annotate(items)


def _savings_lines() -> list[str]:
    """The savings-plan heads-up lines (never numbered, never a to-do)."""
    try:
        from quant.data.database import read_only_connection
        from quant.engine.reminders import savings_lines

        with read_only_connection() as conn:
            return savings_lines(conn, rows=_saved_rows())
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "_savings_lines", type(e).__name__)
        return []


def _cmd_todo(session: Session) -> str:
    from quant.engine.decisions import format_item_line

    session.todo = _current_items()
    extra = _savings_lines()
    if not session.todo:
        return "\n".join([TODO_EMPTY, *extra])
    lines = []
    for n, it in enumerate(session.todo, 1):
        lines.append(f"{n}. [{it.get('horizon')}] {format_item_line(it)}"
                     + (f": {it['reason']}" if it.get("reason") else ""))
    lines.append("Send /done N after you placed the order.")
    lines += extra
    return "\n".join(lines)


def _cmd_done(session: Session, args: list[str]) -> str:
    from quant.data.database import write_connection
    from quant.engine import advice_state
    from quant.engine.decisions import format_item_line

    if len(args) != 1:
        return USAGE.format(usage="/done N")
    if not session.todo:
        return TODO_FIRST
    try:
        n = int(args[0])
    except ValueError:
        return BAD_NUMBER.format(text=args[0])
    if not 1 <= n <= len(session.todo):
        return TODO_RANGE.format(n=n, last=len(session.todo))
    item = session.todo[n - 1]
    try:
        with write_connection() as conn:
            ok = advice_state.mark_item_done(conn, item)
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        return DONE_FAILED
    session.todo = []   # the numbers no longer match the list
    return DONE.format(line=format_item_line(item))


SETUP_STEPS = ("income", "spending", "cash_goal", "cash_share", "pots")
SETUP_QUESTIONS = {
    "income": "Question 1 of 5: how much money comes in each month (EUR)? Example: 600",
    "spending": "Question 2 of 5: how much do you spend a month (food, transport, "
                "gifts)? Send a number, or ok for {default} EUR (half of your income).",
    "cash_goal": "Question 3 of 5: how much cash do you want to keep, not invested? "
                 "Send a number, or ok for {default} EUR (three months of spending).",
    "cash_share": "Question 4 of 5: of what is left each month, what percent goes to "
                  "cash until that goal? Send a number, or ok for 50.",
    "pots": "Question 5 of 5: how should invested money be split, core / active / "
            "speculative? Core = broad funds by savings plan, active = single stocks, "
            "speculative = small bets. Example: 80/18/2, or ok for that.",
}


def _setup_question(session: Session) -> str:
    from quant.engine import plan as P

    a = session.setup["answers"]
    step = SETUP_STEPS[session.setup["step"]]
    spending = a.get("spending") or round(a.get("income", 0) * P.DEFAULT_SPENDING_SHARE)
    default = {"spending": round(a.get("income", 0) * P.DEFAULT_SPENDING_SHARE),
               "cash_goal": spending * P.DEFAULT_CASH_GOAL_MONTHS}.get(step, "")
    return SETUP_QUESTIONS[step].format(default=f"{default:,.0f}" if default != "" else "")


def _setup_start(session: Session) -> str:
    session.setup = {"step": 0, "answers": {}}
    return ("Let us set up your monthly plan: five short questions. Send /cancel to "
            "stop.\n" + _setup_question(session))


def _setup_answer(session: Session, text: str) -> str:
    """One answer of the plan questions; the last one saves and shows the plan."""
    from dataclasses import replace

    from quant.engine import plan as P

    step = SETUP_STEPS[session.setup["step"]]
    a = session.setup["answers"]
    word = text.strip().lower()
    if step == "pots":
        if word in ("ok", "yes", "skip"):
            a["pots"] = dict(P.DEFAULT_POTS)
        else:
            parts = [p for p in word.replace(",", ".").replace(" ", "/").split("/") if p]
            if len(parts) != 3:
                return "Send three numbers like 80/18/2, or ok."
            a["pots"] = P.normalize_pots(dict(zip(P.POTS, (_num(x) for x in parts),
                                                  strict=True)))
    elif word in ("ok", "yes", "skip") and step != "income":
        a[step] = None
    else:
        try:
            v = _num(word.rstrip("%"))
        except ValueError:
            return "Please send a number" + ("." if step == "income" else ", or ok.")
        if v < 0 or (step == "income" and v <= 0):
            return "Please send a positive number."
        a[step] = v / 100.0 if step == "cash_share" else v
    session.setup["step"] += 1
    if session.setup["step"] < len(SETUP_STEPS):
        return _setup_question(session)
    base = P.defaults_for(a["income"])
    spending = a.get("spending") or base.spending
    s = replace(base, spending=spending,
                cash_goal=a.get("cash_goal") or spending * P.DEFAULT_CASH_GOAL_MONTHS,
                cash_share=(a["cash_share"] if a.get("cash_share") is not None
                            else P.DEFAULT_CASH_SHARE),
                pots=a["pots"], spec_cap=max(P.DEFAULT_POTS["spec"], a["pots"]["spec"]))
    P.save_settings(s)
    session.setup = None
    _s, _w, lines = P.current()
    return ("Saved. Here is what I understood:\n" + "\n".join(f"- {x}" for x in lines)
            + "\nChange any line with /plan FIELD VALUE. Add what you own with /set, "
            "or on the Holdings page.")


def _cmd_plan(args: list[str], session: Session | None = None) -> str:
    """Show the plan card, or change one field and echo what changed."""
    from quant.engine import plan as P

    if args and args[0].lower() == "month":
        lines = P.month_statement()
        return ("\n".join(lines) if lines
                else "Set the savings-plan day in Settings to get a monthly statement.")
    if args and args[0].lower() == "funds":
        from quant.engine.core_funds import shortlist_reply

        return shortlist_reply()
    if len(args) >= 5 and args[0].lower() == "fund" and args[1].lower() == "add":
        from quant.engine.core_funds import add_user_fund

        row = add_user_fund(args[2], args[3], args[4], " ".join(args[5:]))
        return (f"Added {row['name']} ({row['symbol']}, {row['index_key']}, "
                f"{row['ter_pct']:.2f}%) to your fund list.")
    s, _w, lines = P.current()
    if session is not None and (args == ["setup"] or (not args and not s.configured)):
        return _setup_start(session)
    if not args:
        return "Your plan:\n" + "\n".join(f"- {x}" for x in lines)
    if len(args) != 2:
        raise ValueError("Use: /plan FIELD VALUE, e.g. /plan income 650")
    before = set(lines)
    new = P.apply_edit(s, args[0], args[1])
    P.save_settings(new)
    _s, _w, after = P.current()
    changed = [x for x in after if x not in before] or ["Nothing else changes."]
    return ("Saved. What changed:\n" + "\n".join(f"- {x}" for x in changed)
            + "\nSend /plan for the whole plan.")


def _cmd_watch() -> str:
    from quant.engine.holdings_view import holdings_view
    from quant.engine.today_list import watch_lines

    lines = watch_lines(holdings_view())
    if not lines:
        return "No holdings to watch yet."
    return ("Watching (nothing fires until a limit is crossed):\n"
            + "\n".join(f"- {x}" for x in lines))


# Internal class keys come from config.VALID_TIERS (core, active, spec order).
_CORE, _ACTIVE, _SPEC = VALID_TIERS
_CLASS_WORDS = {"core": _CORE, "long-term": _CORE, "active": _ACTIVE,
                "spec": _SPEC, "speculative": _SPEC}
_CLASS_NAMES = {_CORE: "core", _ACTIVE: "active", _SPEC: "spec"}


def _plan_shares(df) -> dict | None:
    """With a plan set: {symbol: target fraction of invested} inside its pots."""
    import pandas as pd

    from quant.engine.plan import load_settings, pot_targets

    s = load_settings()
    if not s.configured:
        return None
    rows = [{"symbol": r.symbol, "tier": r.tier,
             "target": None if pd.isna(r.target_pct) else float(r.target_pct)}
            for r in df.itertuples()]
    return pot_targets(rows, s.pots)


def _cmd_class(args: list[str]) -> str:
    """List classes and targets, or set one (SYMBOL CLASS [TARGET%])."""
    from datetime import date

    import pandas as pd

    from quant.portfolio import tier_manager as tm

    df = tm.load_tiers()
    if not args:
        if df.empty:
            return "No classes set. Every holding is Active with no target."
        eff = _plan_shares(df)
        if eff is not None:
            rows = [f"- {r.symbol}: {_CLASS_NAMES.get(r.tier, r.tier.lower())}"
                    + (f", {eff[r.symbol] * 100:.0f}% of invested" if r.symbol in eff
                       else ", no target")
                    for r in df.itertuples()]
            return ("Classes and targets (inside your plan's pots):\n"
                    + "\n".join(rows))
        rows = [f"- {r.symbol}: {_CLASS_NAMES.get(r.tier, r.tier.lower())}"
                + ("" if pd.isna(r.target_pct) else f", target {r.target_pct:g}%")
                for r in df.itertuples()]
        total = float(df["target_pct"].fillna(0).sum())
        return "Classes and targets:\n" + "\n".join(rows) + f"\nTargets add up to {total:g}%."
    if len(args) < 2 or args[1].lower() not in _CLASS_WORDS:
        raise ValueError("Use: /class SYMBOL core|active|spec [TARGET%], "
                         "e.g. /class PSX active 20")
    sym, tier = args[0].upper(), _CLASS_WORDS[args[1].lower()]
    target = None
    if len(args) > 2:
        target = float(args[2].rstrip("%").replace(",", "."))
        if not 0 <= target <= 100:
            raise ValueError("The target is a percent from 0 to 100.")
    df = df[df["symbol"] != sym]
    row = {"symbol": sym, "tier": tier, "target_pct": target,
           "last_updated": date.today().isoformat(), "notes": "Set from Telegram"}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    tm.save_tiers(df)
    eff = _plan_shares(df)
    if eff is not None:
        pot = _CLASS_NAMES[tier]
        mates = df[df["tier"] == tier]["symbol"].tolist()
        return (f"Saved: {sym} is {pot}. Your plan's {pot} pot is shared by "
                + ", ".join(f"{m} {eff[m] * 100:.0f}%" for m in mates if m in eff)
                + " of invested. A target here is a weight inside the pot; "
                "change the pot itself with /plan " + pot + " PERCENT.")
    total = float(pd.to_numeric(df["target_pct"], errors="coerce").fillna(0).sum())
    return (f"Saved: {sym} is {_CLASS_NAMES[tier]}"
            + (f", target {target:g}%" if target is not None else ", no target")
            + f". Targets add up to {total:g}%."
            + (" Over 100%: lower another target." if total > 100 else ""))


def _cmd_history() -> str:
    from quant.engine.advice_state import STATUS_DONE, _query
    from quant.ui import copy as C

    trades = _query(None, "SELECT date, action, symbol, amount_eur FROM trades "
                          "ORDER BY date DESC LIMIT ?", [HISTORY_ROWS])
    done = _query(None, "SELECT done_at, verb, symbol, amount_eur FROM advice_log "
                        "WHERE status = ? ORDER BY done_at DESC LIMIT ?",
                  [STATUS_DONE, HISTORY_ROWS])
    if not trades and not done:
        return HISTORY_EMPTY
    lines = []
    if trades:
        lines.append("Trades:")
        lines += [f"- {C.fmt_date(d)} {a} {s} {_fmt(amt)}" for d, a, s, amt in trades]
    if done:
        lines.append("Done:")
        lines += [f"- {C.fmt_date(d)} {str(v).replace('_', ' ')} {s}"
                  + (f" {_fmt(amt)}" if amt else "") for d, v, s, amt in done]
    return "\n".join(lines)


CAL_HOWTO = (
    "To connect: 1) open Google Calendar on a computer, 2) click the gear, Settings, "
    "3) pick your calendar, then Integrate calendar, 4) copy \"Secret address in iCal "
    "format\" and send \"/calendar <link>\" here.")


def _cmd_calendar(text: str, session: Session) -> str:
    from quant.engine import occasions as O

    rest = text.strip().split(None, 1)
    arg = rest[1].strip() if len(rest) > 1 else ""
    if arg.lower() == "off":
        O.clear_calendar_url()
        return "Calendar disconnected."
    if arg:
        O.set_calendar_url(arg)       # ValueError text never contains the link
        session.drop_message = True
        return "Saved. I deleted your message so the link is not left in the chat."
    st = O.calendar_status()
    if not st["connected"]:
        return "No calendar connected.\n" + CAL_HOWTO
    if st["error"]:
        return st["error"] + " Check the link, or send /calendar off."
    lines = [f"Calendar connected: {st['events']} events."]
    if st["matched"]:
        lines.append("Matched: " + ", ".join(st["matched"]))
    if st["unmatched_birthday_like"]:
        lines.append("Not in your list yet: " + ", ".join(st["unmatched_birthday_like"])
                     + "\nSend /gift import to add them.")
    return "\n".join(lines)


def _looks_like_date(tok: str) -> bool:
    return tok.lower() == "easter" or re.fullmatch(r"\d{1,2}\.\d{1,2}\.?", tok) is not None


def _split_gift_args(rest: str) -> tuple[str, list[str]]:
    """(name, trailing tokens): a quoted name, else all but the trailing tokens."""
    rest = rest.strip()
    if rest[:1] in ('"', "\u201c"):
        end = max(rest.find('"', 1), rest.find("\u201d", 1))
        if end > 0:
            return rest[1:end].strip(), rest[end + 1:].split()
    return rest, []


def _cmd_gift(text: str) -> str:
    from quant.engine import occasions as O

    parts = text.strip().split(None, 2)
    sub = parts[1].lower() if len(parts) > 1 else ""
    rest = parts[2] if len(parts) > 2 else ""
    if not sub:
        return O.year_reply()
    if sub == "pot":
        if not rest.strip():
            raise ValueError(USAGE.format(usage="/gift pot EUR"))
        O.set_gift_pot(_num(rest))
        return f"Gift pot set to {_num(rest):g} EUR/month."
    if sub == "import":
        added = O.import_from_calendar(_num(rest) if rest.strip() else None)
        return ("Added: " + ", ".join(added)) if added else "Nothing new to add."
    if sub == "remove":
        name, _extra = _split_gift_args(rest)
        if not name:
            raise ValueError(USAGE.format(usage="/gift remove NAME"))
        return f"Removed {name}." if O.remove_occasion(name) else f"No occasion named {name}."
    if sub == "add":
        usage = USAGE.format(
            usage='/gift add NAME DD.MM [BUDGET], e.g. /gift add "Aunt Clara" 16.03 20')
        name, tail = _split_gift_args(rest)
        if not tail:
            toks = rest.split()
            i = len(toks) - 1
            if i >= 2 and _looks_like_date(toks[i - 1]):
                i -= 1
            name, tail = " ".join(toks[:i]), toks[i:]
        if not name or not tail:
            raise ValueError(usage)
        when, others = tail[0], tail[1:]
        O.add_occasion(name, when, _num(others[0]) if others else None)
        return f"Added {name}."
    raise ValueError(USAGE.format(usage="/gift [add|remove|pot|import]"))


def handle(text: str, session: Session) -> str:
    """The reply to one message. Never raises."""
    parts = str(text or "").strip().split()
    if not parts:
        return UNKNOWN
    cmd = parts[0].split("@", 1)[0].lower()   # "/todo@MyBot" in a group
    args = parts[1:]
    if session.setup is not None and not cmd.startswith("/"):
        try:
            return _setup_answer(session, text)
        except Exception as e:  # noqa: BLE001
            _log.debug("%s failed: %s", "setup", type(e).__name__)
            return "Something went wrong. Send the answer again, or /cancel."
    if session.setup is not None and cmd == "/cancel":
        session.setup = None
        return "Plan setup stopped. Send /plan to start again."
    try:
        if cmd in ("/start", "/help", "/commands"):
            return HELP
        if cmd == "/portfolio":
            return _cmd_portfolio()
        if cmd == "/set" and len(args) >= 2 and args[1].lower() in _CLASS_WORDS:
            return _cmd_class(args)
        if cmd in ("/set", "/buy", "/sell"):
            apply = {"/set": _apply_set, "/buy": _apply_buy, "/sell": _apply_sell}[cmd]
            base = session.pending["rows"] if session.pending else _saved_rows()
            return _propose(session, apply(base, args))
        if cmd == "/confirm":
            return _cmd_confirm(session)
        if cmd == "/cancel":
            session.pending = None
            return CANCELLED
        if cmd == "/todo":
            return _cmd_todo(session)
        if cmd == "/done":
            return _cmd_done(session, args)
        if cmd == "/history":
            return _cmd_history()
        if cmd == "/plan":
            return _cmd_plan(args, session)
        if cmd == "/watch":
            return _cmd_watch()
        if cmd == "/class":
            return _cmd_class(args)
        if cmd == "/calendar":
            return _cmd_calendar(text, session)
        if cmd == "/gift":
            return _cmd_gift(text)
        if cmd == "/dates":
            from quant.engine.occasions import dates_reply

            return dates_reply()
        return UNKNOWN
    except ValueError as e:
        return str(e)
    except Exception:  # noqa: BLE001
        return SAVE_FAILED if cmd == "/confirm" else "Something went wrong. Try again."


# ── The polling loop ──────────────────────────────────────────────────────────

def _late_note(message: dict, now: float) -> str:
    """The prefix for a message that waited (the computer was off), else ""."""
    try:
        sent = float(message.get("date") or 0)
    except (TypeError, ValueError):
        return ""
    if not sent or now - sent < LATE_SECONDS:
        return ""
    from quant.ui import copy as C

    return LATE.format(when=C.fmt_ts(datetime.fromtimestamp(sent))) + "\n"


def poll_once(cfg: dict, session: Session, offset: int,
              api: Any = None, now: float | None = None) -> int:
    """Fetch and answer one batch of updates. Returns the next offset."""
    api = api or _api
    token = str(cfg.get("telegram_bot_token") or "")
    chat_id = str(cfg.get("telegram_chat_id") or "")
    body = api(token, "getUpdates", {"offset": offset, "timeout": POLL_TIMEOUT,
                                     "allowed_updates": '["message","callback_query"]'},
               POLL_TIMEOUT + 10)
    if not body or not body.get("ok"):
        raise ConnectionError("getUpdates failed")
    for update in body.get("result") or []:
        offset = max(offset, int(update.get("update_id", 0)) + 1)
        _write_state(offset, session)   # before acting: a crash never replays one
        callback = update.get("callback_query") or {}
        message = update.get("message") or callback.get("message") or {}
        if str((message.get("chat") or {}).get("id")) != chat_id:
            continue
        text = callback.get("data") if callback else message.get("text")
        if callback:   # a button tap: stop the spinner, never re-show old buttons
            api(token, "answerCallbackQuery", {"callback_query_id": callback.get("id")}, 10)
        if not text:
            continue
        late = "" if callback else _late_note(message, time.time() if now is None else now)
        reply = late + handle(text, session)
        _write_state(offset, session)   # the pending change / last /todo
        params = {"chat_id": chat_id, "text": reply}
        if session.pending is not None and text.split()[0].lower() in ("/set", "/buy", "/sell"):
            params["reply_markup"] = CONFIRM_BUTTONS
        api(token, "sendMessage", params, 10)
        if session.drop_message:    # the message held a secret link
            session.drop_message = False
            api(token, "deleteMessage", {"chat_id": chat_id,
                                         "message_id": message.get("message_id")}, 10)
    return offset


def set_menu(cfg: dict, api: Any = None) -> bool:
    """Publish :data:`COMMANDS` as the chat's "/" menu. Never raises."""
    api = api or _api
    body = api(str(cfg.get("telegram_bot_token") or ""), "setMyCommands",
               {"commands": json.dumps([{"command": c, "description": d}
                                        for c, d in COMMANDS])}, 10)
    return bool(body and body.get("ok"))


def run(config: dict | None = None) -> int:
    """Answer commands until interrupted. Returns an exit code."""
    from quant.engine import notify

    cfg = config if config is not None else notify.load_config()
    if (str(cfg.get("channel", "none")).lower() != "telegram"
            or not cfg.get("telegram_bot_token") or not cfg.get("telegram_chat_id")):
        print("Telegram is not set up; run quant notify-setup first.")
        return 2
    state = _read_state()
    session = Session(state)
    offset = int(state.get("offset") or 0)
    set_menu(cfg)
    print("Telegram bot running. Send /commands to your bot. Ctrl+C stops it.")
    try:
        while True:
            try:
                offset = poll_once(cfg, session, offset)
            except Exception:  # noqa: BLE001
                time.sleep(ERROR_BACKOFF)
    except KeyboardInterrupt:
        return 0


__all__ = ["COMMANDS", "HELP", "Session", "handle", "poll_once", "run", "set_menu"]
