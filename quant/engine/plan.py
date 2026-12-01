"""
plan.py — the monthly money plan: a waterfall into pots (v10.12.0).

Intent: the user's whole month in one model they can hold in their head.
Money flows down a waterfall and each step fills before the next one gets
anything:

    income -> spending budget -> cash goal -> savings plan -> free money

Free money goes to the pot furthest below its target (core / active / spec);
below ``MIN_ORDER_EUR`` it is carried over to next month, because a 1 EUR order
fee on less than 25 EUR costs more than 4%.

The settings live in ``plan.yaml`` in the user data dir. The savings-plan amount
is never set here: it is what the broker really runs (``Plan_EUR_month`` in the
holdings), so the plan can only describe the truth. A suggested plan amount is
shown next to it when the two differ.

Invariants:
  - ``waterfall`` and ``card_lines`` are pure (no I/O).
  - ``load_settings`` never raises; a missing file yields ``configured=False``.
  - Pot targets always sum to 100; ``spec_cap`` is never below the spec target.
  - Nothing here suggests a sell.
"""
from __future__ import annotations

import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta

import yaml

from quant import paths

_log = logging.getLogger(__name__)

PLAN_FILE = "plan.yaml"
MIN_ORDER_EUR = 25.0
ROUND_EUR = 5.0
POTS = ("core", "active", "spec")
POT_TIER = {"core": "FORTRESS", "active": "ALPHA", "spec": "SPECULATIVE"}
POT_WORD = {"core": "Core", "active": "Active", "spec": "Speculative"}
DEFAULT_POTS = {"core": 80.0, "active": 18.0, "spec": 2.0}
DEFAULT_SPENDING_SHARE = 0.5
DEFAULT_CASH_SHARE = 0.5
DEFAULT_CASH_GOAL_MONTHS = 3


@dataclass(frozen=True)
class PlanSettings:
    """What the user told us. Amounts in EUR per month unless named otherwise."""

    income: float = 0.0
    spending: float = 0.0
    cash_goal: float = 0.0
    cash_share: float = DEFAULT_CASH_SHARE      # share of spare money to cash
    invest_goal: float = 0.0                    # optional, e.g. 3,000 in stocks
    pots: dict = field(default_factory=lambda: dict(DEFAULT_POTS))
    spec_cap: float = DEFAULT_POTS["spec"]      # percent of invested
    configured: bool = False


# ── Storage ───────────────────────────────────────────────────────────────────

def _path() -> str:
    return os.path.join(str(paths.DATA_DIR), PLAN_FILE)


def _f(value, default: float = 0.0) -> float:
    try:
        v = float(value)
        return default if v != v else v
    except (TypeError, ValueError):
        return default


def normalize_pots(pots: dict | None) -> dict:
    """Three pots in percent, summing to 100. Empty or zero -> the defaults."""
    raw = {p: max(_f((pots or {}).get(p)), 0.0) for p in POTS}
    total = sum(raw.values())
    if total <= 0:
        return dict(DEFAULT_POTS)
    return {p: round(raw[p] * 100.0 / total, 1) for p in POTS}


def load_settings(path: str | None = None) -> PlanSettings:
    """Read plan.yaml. Missing or broken file -> defaults with configured=False."""
    try:
        with open(path or _path(), encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            return PlanSettings()
    except FileNotFoundError:
        return PlanSettings()
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "load_settings", type(e).__name__)
        return PlanSettings()
    pots = normalize_pots(data.get("pots"))
    return PlanSettings(
        income=max(_f(data.get("income_eur_month")), 0.0),
        spending=max(_f(data.get("spending_eur_month")), 0.0),
        cash_goal=max(_f(data.get("cash_goal_eur")), 0.0),
        cash_share=min(max(_f(data.get("cash_share"), DEFAULT_CASH_SHARE), 0.0), 1.0),
        invest_goal=max(_f(data.get("invest_goal_eur")), 0.0),
        pots=pots,
        spec_cap=max(_f(data.get("spec_cap_pct"), pots["spec"]), pots["spec"]),
        configured=_f(data.get("income_eur_month")) > 0,
    )


def save_settings(s: PlanSettings, path: str | None = None) -> None:
    """Write plan.yaml atomically with local-only permissions."""
    path = path or _path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {
        "income_eur_month": s.income, "spending_eur_month": s.spending,
        "cash_goal_eur": s.cash_goal, "cash_share": s.cash_share,
        "invest_goal_eur": s.invest_goal, "pots": normalize_pots(s.pots),
        "spec_cap_pct": max(s.spec_cap, normalize_pots(s.pots)["spec"]),
    }
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("# Your monthly money plan. Edit with /plan in Telegram or on Home.\n")
            yaml.safe_dump(data, f, sort_keys=False)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ── One-step edits ────────────────────────────────────────────────────────────

# The words a user may type, mapped to a field. Percent fields take 0-100.
EDIT_KEYS = {
    "income": "income", "spending": "spending", "spend": "spending",
    "cash": "cash_goal", "cashgoal": "cash_goal", "goal": "cash_goal",
    "cashshare": "cash_share", "share": "cash_share",
    "invest": "invest_goal", "investgoal": "invest_goal", "stocks": "invest_goal",
    "core": "core", "active": "active", "spec": "spec", "cap": "spec_cap",
}


def apply_edit(s: PlanSettings, key: str, value) -> PlanSettings:
    """Return the settings with one field changed. Raises ValueError on bad input."""
    name = EDIT_KEYS.get(str(key).lower().replace("_", "").replace("-", ""))
    if name is None:
        raise ValueError("Unknown plan field. Use one of: income, spending, cash, "
                         "share, invest, core, active, spec, cap.")
    try:
        v = float(str(value).replace(",", ".").rstrip("%"))
    except ValueError:
        raise ValueError(f"Not a number: {value}") from None
    if v < 0:
        raise ValueError("The value cannot be negative.")
    if name == "cash_share":
        if v > 100:
            raise ValueError("The cash share is a percent from 0 to 100.")
        return replace(s, cash_share=v / 100.0 if v > 1 else v)
    if name in POTS:
        if v > 100:
            raise ValueError("A pot is a percent from 0 to 100.")
        pots = dict(s.pots)
        others = [p for p in POTS if p != name]
        rest = sum(pots[p] for p in others)
        pots[name] = v
        for p in others:  # the other two keep their ratio and fill the remainder
            pots[p] = (100.0 - v) * (pots[p] / rest if rest > 0 else 0.5)
        pots = normalize_pots(pots)
        return replace(s, pots=pots, spec_cap=max(s.spec_cap, pots["spec"]))
    if name == "spec_cap":
        if v > 100:
            raise ValueError("The cap is a percent from 0 to 100.")
        return replace(s, spec_cap=max(v, s.pots["spec"]))
    out = replace(s, **{name: v})
    return replace(out, configured=out.income > 0)


def defaults_for(income: float) -> PlanSettings:
    """A full plan from one number (onboarding): every other answer defaulted."""
    spending = round(income * DEFAULT_SPENDING_SHARE)
    return PlanSettings(income=income, spending=spending,
                        cash_goal=spending * DEFAULT_CASH_GOAL_MONTHS,
                        configured=income > 0)


# ── The waterfall (pure) ──────────────────────────────────────────────────────

def _round_down(x: float, step: float = ROUND_EUR) -> float:
    return math.floor(max(x, 0.0) / step) * step


def _months_to(target: float, have: float, per_month: float) -> int | None:
    if have >= target:
        return 0
    if per_month <= 0:
        return None
    return math.ceil((target - have) / per_month)


def pot_of(tier) -> str:
    """The pot a tier belongs to; anything unknown is active."""
    tier = str(tier or "ALPHA").upper()
    return next((p for p, t in POT_TIER.items() if t == tier), "active")


def pot_targets(rows: list[dict], pots: dict) -> dict:
    """Per symbol: its target fraction of invested, inside the plan's pots (v10.17.0).

    The plan's pot split is the one source of truth. A holding's own target is
    only its weight inside its pot: core 60% with EUNL 50 and 5J50 10 gives EUNL
    50% and 5J50 10%; with EUNL 5 and 5J50 1 it gives the same. A pot whose
    holdings have no target at all is split equally between them; inside a pot
    with targets, a holding without one keeps no target (no drift advice).
    ``rows``: ``[{"symbol", "tier", "target"}]`` with ``target`` a fraction or
    None. Pure.
    """
    members: dict = {p: [] for p in POTS}
    for r in rows:
        members[pot_of(r.get("tier"))].append(r)
    out: dict = {}
    for pot, group in members.items():
        share = _f(pots.get(pot)) / 100.0
        weights = {str(r["symbol"]): _f(r.get("target")) for r in group
                   if r.get("target") is not None}
        total = sum(weights.values())
        if total > 0:
            out.update({sym: share * w / total for sym, w in weights.items()})
        elif group:
            out.update({str(r["symbol"]): share / len(group) for r in group})
    return out


def pot_shares(holdings: list[dict] | None) -> dict:
    """Invested value and share per pot from the holdings (tier field)."""
    value = {p: 0.0 for p in POTS}
    for h in holdings or []:
        value[pot_of(h.get("tier"))] += _f(h.get("value_eur"))
    total = sum(value.values())
    return {"value": value, "total": total,
            "share": {p: (value[p] / total * 100.0 if total > 0 else 0.0) for p in POTS}}


def core_lines(holdings: list[dict] | None, shortlist: list[dict] | None) -> list[str]:
    """Core-fund notes (v10.15.0): a recommendation when there is no core fund,
    else the shortlist checks (sector fund, overlap, cheaper twin). Pure."""
    if shortlist is None:
        return []
    from quant.engine import core_funds as CF

    core = [{"symbol": h.get("symbol"), "name": h.get("name") or h.get("symbol")}
            for h in holdings or [] if str(h.get("tier") or "").upper() == "FORTRESS"]
    if not core:
        rec = CF.recommend(1, shortlist)
        if not rec:
            return []
        f = rec[0]
        return [f"No core fund yet. One fund that owns the whole world: {f['name']} "
                f"({f['symbol']}, {f['ter_pct']:.2f}% a year). /plan funds lists the "
                "alternatives."]
    return CF.check_core(core, shortlist)


def waterfall(s: PlanSettings, cash_now: float | None, plan_eur: float,
              holdings: list[dict] | None, shortlist: list[dict] | None = None) -> dict:
    """This month's flow. ``plan_eur`` is what the broker's savings plan buys."""
    spare = max(s.income - s.spending, 0.0)
    cash = _f(cash_now)
    cash_open = max(s.cash_goal - cash, 0.0)
    to_cash = min(spare * s.cash_share, cash_open) if s.cash_goal > 0 else 0.0
    invest = spare - to_cash
    shortfall = max(plan_eur - invest, 0.0)
    free = max(invest - plan_eur, 0.0)
    pots = pot_shares(holdings)
    gaps = {p: s.pots[p] - pots["share"][p] for p in POTS}
    empty_pots = [p for p in POTS if s.pots[p] > 0 and pots["value"][p] <= 0]
    if pots["share"]["spec"] >= s.spec_cap:
        gaps["spec"] = -1e9  # never send free money into a full speculative pot
    free_to = max(POTS, key=lambda p: gaps[p]) if free >= MIN_ORDER_EUR else None
    return {
        "spare": spare, "to_cash": to_cash, "invest": invest, "plan": plan_eur,
        "shortfall": shortfall, "free": free, "free_to": free_to,
        "carry": free if free_to is None else 0.0,
        "suggested_plan": _round_down(invest * s.pots["core"] / 100.0),
        "cash": cash, "cash_months": (_months_to(s.cash_goal, cash, to_cash)
                                      if s.cash_goal > 0 else None),
        "invested": pots["total"],
        "invest_months": (_months_to(s.invest_goal, pots["total"], invest)
                          if s.invest_goal > 0 else None),
        "pots": pots, "gaps": gaps, "empty_pots": empty_pots,
        "core_notes": core_lines(holdings, shortlist),
    }


def _month_name(today: date, months: int) -> str:
    y, m = divmod(today.month - 1 + months, 12)
    return date(today.year + y, m + 1, 1).strftime("%B %Y")


def _eur(v: float) -> str:
    return f"{v:,.0f} EUR"


def card_lines(s: PlanSettings, w: dict, today: date | None = None) -> list[str]:
    """The "Your plan" card: every line one sentence the user can check."""
    today = today or date.today()
    if not s.configured:
        return ["No plan yet. Tell me your monthly income: /plan income 600 "
                "(or open Home in the app)."]
    out = [f"Income {_eur(s.income)} a month; spending budget {_eur(s.spending)}; "
           f"{_eur(w['spare'])} left to save."]
    if s.cash_goal > 0:
        if w["cash"] >= s.cash_goal:
            out.append(f"Cash goal {_eur(s.cash_goal)} reached; its share now goes "
                       "to investing.")
        else:
            eta = (f", about {_month_name(today, w['cash_months'])}"
                   if w["cash_months"] else "")
            out.append(f"{_eur(w['to_cash'])} a month to cash until {_eur(s.cash_goal)} "
                       f"(now {_eur(w['cash'])}{eta}).")
    if w["plan"] > 0:
        line = f"Savings plan buys {_eur(w['plan'])} a month automatically."
        if abs(w["suggested_plan"] - w["plan"]) >= MIN_ORDER_EUR:
            line += (f" Your split ({s.pots['core']:.0f}% core) suggests "
                     f"{_eur(w['suggested_plan'])}.")
        out.append(line)
    else:
        out.append(f"No savings plan yet; your split suggests {_eur(w['suggested_plan'])} "
                   "a month into core funds.")
    if w["shortfall"] > 0:
        out.append(f"The plan is {_eur(w['shortfall'])} more than you have left; "
                   "it runs partly from cash.")
    if w["free_to"]:
        out.append(f"{_eur(w['free'])} free each month for the "
                   f"{POT_WORD[w['free_to']].lower()} pot (furthest below its target).")
    elif w["carry"] > 0:
        out.append(f"{_eur(w['carry'])} free a month; under {_eur(MIN_ORDER_EUR)} it is "
                   "saved up for next month.")
    if s.invest_goal > 0:
        if w["invested"] >= s.invest_goal:
            out.append(f"Investment goal {_eur(s.invest_goal)} reached.")
        elif w["invest_months"]:
            out.append(f"Invested {_eur(w['invested'])} of {_eur(s.invest_goal)}; "
                       f"about {_month_name(today, w['invest_months'])} at this pace "
                       "(without market moves).")
    out += [f"Core funds: {x}" for x in w.get("core_notes") or []]
    for p in w.get("empty_pots") or []:
        if p == "core" and w.get("core_notes"):
            continue   # the core-fund note already recommends one
        out.append(f"The {POT_WORD[p].lower()} pot ({s.pots[p]:.0f}%) has no holding yet; "
                   f"free money for it waits until you add one (/set SYMBOL {p}).")
    share = w["pots"]["share"]
    out.append("Pots now vs target: " + ", ".join(
        f"{POT_WORD[p]} {share[p]:.0f}% ({s.pots[p]:.0f}%)" for p in POTS)
        + f"; speculative cap {s.spec_cap:.0f}%.")
    return out


# ── Sale proceeds (pure) ──────────────────────────────────────────────────────

PROCEEDS_WINDOW_DAYS = 45


def pending_proceeds(trades: list[dict], plan_amounts: dict | None = None,
                     today: date | None = None,
                     window_days: int = PROCEEDS_WINDOW_DAYS) -> float:
    """Sale money not yet spent on a buy, over the last ``window_days``. Pure.

    Walks the trades in date order: a sell adds its amount, a buy spends from it
    (never below zero). A savings-plan buy (the plan's symbol and amount, within
    1 EUR) is new money, not proceeds, and spends nothing.
    """
    today = today or date.today()
    plan_amounts = plan_amounts or {}
    left = 0.0
    for t in sorted(trades or [], key=lambda t: str(t.get("date"))):
        d = t.get("date")
        d = d if isinstance(d, date) else date.fromisoformat(str(d)[:10])
        if (today - d).days > window_days:
            continue
        amt, sym = _f(t.get("amount_eur")), str(t.get("symbol") or "")
        if str(t.get("action")) == "sell":
            left += amt
        elif str(t.get("action")) == "buy":
            plan = plan_amounts.get(sym)
            if plan and abs(amt - plan) <= 1.0:
                continue
            left = max(left - amt, 0.0)
    return round(left, 2)


def proceeds_target(w: dict) -> str | None:
    """The pot furthest below target that may receive money (spec only under cap)."""
    gaps = w.get("gaps") or {}
    ok = {p: g for p, g in gaps.items() if g > -1e8}
    return max(ok, key=lambda p: ok[p]) if ok else None


# ── Monthly statement (pure) ──────────────────────────────────────────────────

def _prev_month(d: date) -> date:
    return date(d.year - 1, 12, 1) if d.month == 1 else date(d.year, d.month - 1, 1)


def _next_month(d: date) -> date:
    return date(d.year + 1, 1, 1) if d.month == 12 else date(d.year, d.month + 1, 1)


def statement_period(today: date, day: int) -> tuple[date, date, date]:
    """(start, end, next plan date): the last full plan month before ``today``."""
    from quant.engine.reminders import plan_date

    this = plan_date(today, day)
    if this > today:   # this month's plan has not run yet
        this = plan_date(_prev_month(today), day)
    start = plan_date(_prev_month(this), day)
    return start, this - timedelta(days=1), plan_date(_next_month(this), day)


def statement_lines(trades: list[dict], plan_amounts: dict, s: PlanSettings, w: dict,
                    start: date, end: date, next_date: date) -> list[str]:
    """Planned / happened / next month, as sentences. Pure."""
    def _d(t):
        d = t.get("date")
        return d if isinstance(d, date) else date.fromisoformat(str(d)[:10])

    period = [t for t in trades or [] if start <= _d(t) <= end]
    plan_buys = other_buys = sells = 0.0
    for t in period:
        amt, sym = _f(t.get("amount_eur")), str(t.get("symbol") or "")
        if str(t.get("action")) == "sell":
            sells += amt
        elif str(t.get("action")) == "buy":
            p = plan_amounts.get(sym)
            if p and abs(amt - p) <= 1.0:
                plan_buys += amt
            else:
                other_buys += amt
    span = f"{start.day} {start.strftime('%b')} - {end.day} {end.strftime('%b')}"
    planned = sum(plan_amounts.values())
    out = [f"Month {span}: savings plan {_eur(plan_buys)} recorded of {_eur(planned)} "
           "planned" + ("." if plan_buys + 1 >= planned
                        else " - record it with /buy once it shows in the broker.")]
    if other_buys or sells:
        out.append(f"Other buys {_eur(other_buys)}, sales {_eur(sells)}.")
    nxt = f"{next_date.day} {next_date.strftime('%b')}"
    line = f"Next: savings plan {_eur(w['plan'])} on {nxt}"
    if w.get("to_cash"):
        line += f", {_eur(w['to_cash'])} to cash"
    if w.get("free_to"):
        line += f", {_eur(w['free'])} free for the {POT_WORD[w['free_to']].lower()} pot"
    out.append(line + ".")
    return out


# ── Reading the live state (I/O) ──────────────────────────────────────────────

def current(today: date | None = None) -> tuple[PlanSettings, dict, list[str]]:
    """Settings, waterfall and card lines from the stored data. Never raises."""
    s = load_settings()
    try:
        from quant.engine.holdings_view import holdings_view
        from quant.engine.reminders import _plan_amounts
        from quant.portfolio.account import load_account
        from quant.portfolio.portfolio import load_portfolio

        df = load_portfolio(paths.DATA_PORTFOLIO)
        rows = [] if df is None or df.empty else df.to_dict("records")
        from quant.engine.core_funds import load_shortlist

        w = waterfall(s, load_account().cash_eur, sum(_plan_amounts(rows).values()),
                      holdings_view(), load_shortlist())
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "plan.current", type(e).__name__)
        w = waterfall(s, 0.0, 0.0, [])
    return s, w, card_lines(s, w, today)


def money_for_list(conn=None, today: date | None = None) -> dict:
    """Budget for the to-do list: free money, unspent proceeds and their pot.

    Without a plan returns ``{"budget": None, ...}`` so the list keeps the old,
    uncapped behaviour. Never raises.
    """
    s, w, _lines = current(today)
    out = {"budget": None, "proceeds": 0.0, "pot": proceeds_target(w)}
    try:
        from quant.engine.reminders import _plan_amounts
        from quant.engine.today_list import _rows
        from quant.portfolio.portfolio import load_portfolio

        df = load_portfolio(paths.DATA_PORTFOLIO)
        rows = [] if df is None or df.empty else df.to_dict("records")
        trades = [dict(zip(("date", "symbol", "action", "amount_eur"), r, strict=True))
                  for r in _rows("SELECT date, symbol, action, amount_eur FROM trades",
                                 conn=conn)]
        out["proceeds"] = pending_proceeds(trades, _plan_amounts(rows), today)
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "money_for_list", type(e).__name__)
    if s.configured:
        out["budget"] = w["free"]
    return out


def month_statement(today: date | None = None, conn=None) -> list[str]:
    """The statement for the last plan month from stored data. Never raises."""
    today = today or date.today()
    try:
        from quant.engine.reminders import _plan_amounts
        from quant.engine.today_list import _rows
        from quant.portfolio.account import load_account
        from quant.portfolio.portfolio import load_portfolio

        day = load_account().savings_plan_day
        if not day:
            return []
        s, w, _lines = current(today)
        df = load_portfolio(paths.DATA_PORTFOLIO)
        rows = [] if df is None or df.empty else df.to_dict("records")
        trades = [dict(zip(("date", "symbol", "action", "amount_eur"), r, strict=True))
                  for r in _rows("SELECT date, symbol, action, amount_eur FROM trades",
                                 conn=conn)]
        start, end, nxt = statement_period(today, int(day))
        return statement_lines(trades, _plan_amounts(rows), s, w, start, end, nxt)
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "month_statement", type(e).__name__)
        return []


def as_dict(s: PlanSettings) -> dict:
    return asdict(s)
