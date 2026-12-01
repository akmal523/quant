"""
core_funds.py — the short list of core (long-term, savings-plan) funds.

Intent: core funds are not picked by momentum. A short list of broad, cheap,
accumulating UCITS equity ETFs is bundled; the app recommends one or two and
checks the user's core holdings for overlap, sector funds and cost.

Invariants:
  - Only ``load_shortlist`` touches the disk and it never raises.
  - Pure functions otherwise; nothing here ever suggests selling a holding.
  - A user file ``core_funds_user.csv`` in DATA_DIR is merged after the bundled
    list; on the same symbol the user row wins.
"""
from __future__ import annotations

import csv
import logging
import os
from datetime import date
from typing import Any

from quant.paths import BUNDLED_DATA_DIR, DATA_DIR

logger = logging.getLogger(__name__)

MAX_CORE_FUNDS = 3
WORLD_EM_SPLIT: tuple[float, float] = (0.90, 0.10)
MIN_TER_GAIN = 0.10

CONTAINS: dict[str, set[str]] = {
    "ACWI_IMI": {"ACWI", "ALL_WORLD", "WORLD", "EM", "SP500", "EUROPE"},
    "ACWI": {"ALL_WORLD", "WORLD", "EM", "SP500", "EUROPE"},
    "ALL_WORLD": {"ACWI", "WORLD", "EM", "SP500", "EUROPE"},
    "WORLD": {"SP500", "EUROPE"},
}
_EQUIVALENT = {frozenset({"ACWI", "ALL_WORLD"})}
_WORLD_KEYS = ("ALL_WORLD", "ACWI", "ACWI_IMI")


def _read(path: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sym = (row.get("symbol") or "").strip()
            if not sym:
                continue
            out.append({
                "symbol": sym,
                "isin": (row.get("isin") or "").strip(),
                "name": (row.get("name") or "").strip() or sym,
                "index_key": (row.get("index_key") or "").strip().upper(),
                "ter_pct": float(row["ter_pct"]),
                "distribution": (row.get("distribution") or "acc").strip(),
                "ter_checked": (row.get("ter_checked") or "").strip(),
            })
    return out


def load_shortlist(user_path: str | None = None) -> list[dict]:
    """Bundled list plus the user file; a broken file is skipped. Never raises."""
    merged: dict[str, dict] = {}
    paths = [str(BUNDLED_DATA_DIR / "core_funds.csv"),
             user_path if user_path is not None else str(DATA_DIR / "core_funds_user.csv")]
    for p in paths:
        try:
            if not os.path.exists(p):
                continue
            rows = _read(p)
        except Exception as e:  # noqa: BLE001 - a bad file must not break the app
            logger.debug("core_funds read failed: %s", type(e).__name__)
            continue
        for r in rows:
            merged[r["symbol"]] = r
    return list(merged.values())


def _equivalent(a: str, b: str) -> bool:
    return a == b or frozenset({a, b}) in _EQUIVALENT


def overlaps(a: str, b: str) -> bool:
    """True when the indices are equal, equivalent, or one contains the other."""
    return _equivalent(a, b) or b in CONTAINS.get(a, set()) or a in CONTAINS.get(b, set())


def _cheapest(shortlist: list[dict], keys: tuple[str, ...]) -> dict | None:
    pool = [f for f in shortlist if f.get("index_key") in keys]
    return min(pool, key=lambda f: f["ter_pct"]) if pool else None


def _pick(f: dict, weight: float) -> dict:
    return {"symbol": f["symbol"], "name": f["name"], "isin": f["isin"],
            "ter_pct": f["ter_pct"], "weight": weight}


def recommend(n_funds: int = 1, shortlist: list[dict] | None = None) -> list[dict]:
    """1 fund: cheapest all-world fund. 2 funds: cheapest World 90% + cheapest EM 10%."""
    sl = load_shortlist() if shortlist is None else shortlist
    if n_funds <= 1:
        f = _cheapest(sl, _WORLD_KEYS)
        return [_pick(f, 1.0)] if f else []
    w = _cheapest(sl, ("WORLD",))
    em = _cheapest(sl, ("EM",))
    if not w or not em:
        return []
    return [_pick(w, WORLD_EM_SPLIT[0]), _pick(em, WORLD_EM_SPLIT[1])]


def check_core(core_holdings: list[dict], shortlist: list[dict] | None = None) -> list[str]:
    """Plain notes on a core holding list: sector funds, overlap, cheaper twins."""
    sl = load_shortlist() if shortlist is None else shortlist
    by_sym = {f["symbol"]: f for f in sl}
    notes: list[str] = []
    known: list[tuple[dict, dict]] = []
    for h in core_holdings:
        name = h.get("name") or h.get("symbol", "")
        f = by_sym.get(h.get("symbol"))
        if f is None:
            notes.append(f"{name} is not a broad world fund on the shortlist; "
                         "a sector or theme fund fits the active pot better.")
        else:
            known.append((h, f))
    for i, (ha, fa) in enumerate(known):
        for hb, fb in known[i + 1:]:
            if overlaps(fa["index_key"], fb["index_key"]):
                notes.append(f"{ha.get('name') or fa['name']} and "
                             f"{hb.get('name') or fb['name']} overlap "
                             "(one index contains the other); one of them is enough.")
    for _h, f in known:
        twins = [g for g in sl if _equivalent(g["index_key"], f["index_key"])]
        best = min(twins, key=lambda g: g["ter_pct"])
        gain = f["ter_pct"] - best["ter_pct"]
        if best["symbol"] != f["symbol"] and gain >= MIN_TER_GAIN - 1e-9:
            notes.append(f"{best['name']} tracks the same market for {gain:.2f}% less per "
                         "year; switch the savings plan, do not sell.")
    return notes


def plan_split(funds: list[dict], plan_eur: float) -> dict[str, float]:
    """Split by weight in 5 EUR steps; the remainder goes to the largest weight."""
    if not funds or plan_eur < 5:
        return {f["symbol"]: 0.0 for f in funds}
    total = int(plan_eur // 5) * 5
    out = {f["symbol"]: float(round(total * f["weight"] / 5) * 5) for f in funds}
    big = max(funds, key=lambda f: f["weight"])["symbol"]
    out[big] += total - sum(out.values())
    return out


INDEX_KEYS = ("ALL_WORLD", "ACWI", "ACWI_IMI", "WORLD", "EM", "SP500", "EUROPE")


def add_user_fund(symbol: str, index_key: str, ter_pct, name: str = "",
                  isin: str = "", user_path: str | None = None) -> dict:
    """Add or replace one fund in the user's own list. Raises ValueError on bad input."""
    key = str(index_key).upper()
    if key not in INDEX_KEYS:
        raise ValueError("Index must be one of: " + ", ".join(INDEX_KEYS) + ".")
    try:
        ter = float(str(ter_pct).replace(",", ".").rstrip("%"))
    except ValueError:
        raise ValueError(f"Not a cost in percent: {ter_pct}") from None
    if not 0 <= ter <= 3:
        raise ValueError("The yearly cost (TER) is a percent from 0 to 3.")
    path = user_path if user_path is not None else str(DATA_DIR / "core_funds_user.csv")
    rows = []
    if os.path.exists(path):
        try:
            rows = [r for r in _read(path) if r["symbol"] != symbol.upper()]
        except Exception as e:  # noqa: BLE001 - a broken file is rewritten
            logger.debug("core_funds user read failed: %s", type(e).__name__)
    row = {"symbol": symbol.upper(), "isin": isin, "name": name or symbol.upper(),
           "index_key": key, "ter_pct": ter, "distribution": "acc",
           "ter_checked": date.today().strftime("%Y-%m")}
    rows.append(row)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["symbol", "isin", "name", "index_key", "ter_pct", "distribution", "ter_checked"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    return row


def shortlist_reply(shortlist: list[dict] | None = None) -> str:
    """The shortlist as text, cheapest first per market, with the recommendation."""
    sl = load_shortlist() if shortlist is None else shortlist
    one = recommend(1, sl)
    two = recommend(2, sl)
    lines = ["Core fund shortlist (yearly cost, checked month):"]
    for f in sorted(sl, key=lambda f: (f["index_key"], f["ter_pct"])):
        lines.append(f"- {f['index_key']}: {f['name']} ({f['symbol']}) "
                     f"{f['ter_pct']:.2f}%" + (f", {f['ter_checked']}" if f["ter_checked"]
                                               else ""))
    if one:
        lines.append(f"One fund: {one[0]['name']} ({one[0]['symbol']}).")
    if len(two) == 2:
        lines.append(f"Two funds: {two[0]['symbol']} {two[0]['weight']:.0%} + "
                     f"{two[1]['symbol']} {two[1]['weight']:.0%}.")
    lines.append("Never combine funds where one index contains the other (World and "
                 "S&P 500, All-World and World). Add your own: /plan fund add SYMBOL "
                 "INDEX TER [NAME], INDEX one of " + ", ".join(INDEX_KEYS) + ".")
    return "\n".join(lines)
