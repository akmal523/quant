"""
occasions.py — birthdays and gifts from data/occasions.yaml (v10.9.2).

Intent: the digest and /dates tell you what is coming up and the gift budget.
The YAML file is the source of truth; an optional Google Calendar ICS link
(env QUANT_CALENDAR_ICS_URL, or in ``.env.local`` next to the data folder) can
override the date of an occasion whose ``match`` text appears in an event title.

Invariants:
  - Missing file, network error or parse error -> YAML only, silently.
  - The ICS URL is never printed or logged.
  - :func:`upcoming` is pure.
"""
from __future__ import annotations

import logging
import os
import time
import urllib.request
from datetime import date, datetime, timedelta

from quant import paths

_log = logging.getLogger(__name__)

ENV_KEY = "QUANT_CALENDAR_ICS_URL"
CACHE_NAME = "calendar_cache.ics"
CACHE_SECONDS = 24 * 3600
DEFAULT_REMIND_DAYS = 7


def load_config(path: str | None = None) -> dict:
    """{gift_pot_eur_month, remind_days_before, occasions}; missing file -> empty."""
    path = path or os.path.join(str(paths.DATA_DIR), "occasions.yaml")
    try:
        import yaml

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            return {"occasions": []}
        occ = [o for o in (data.get("occasions") or []) if isinstance(o, dict)]
        return {**data, "occasions": occ}
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "load_config", type(e).__name__)
        return {"occasions": []}


def _occurrence(occ: dict, year: int) -> date | None:
    try:
        if occ.get("easter"):
            from dateutil.easter import easter

            return easter(year)
        raw = occ.get("date")
        if isinstance(raw, datetime):
            raw = raw.date()
        if isinstance(raw, date):
            return date(year, raw.month, raw.day)
        parts = str(raw).strip().split("-")
        month, day = int(parts[-2]), int(parts[-1])
        if month == 2 and day == 29 and not (
                year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
            day = 28
        return date(year, month, day)
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "_occurrence", type(e).__name__)
        return None


def upcoming(occasions: list[dict], today: date, days: int = 14) -> list[dict]:
    """Occasions within ``days`` days (today included), sorted by date. Pure."""
    out = []
    for occ in occasions or []:
        for year in (today.year, today.year + 1):
            when = _occurrence(occ, year)
            if when is None:
                continue
            left = (when - today).days
            if 0 <= left <= days:
                budget = occ.get("budget_eur")
                out.append({"name": str(occ.get("name") or ""), "date": when,
                            "budget_eur": budget, "days_left": left})
                break
    return sorted(out, key=lambda o: (o["date"], o["name"]))


# ── Optional calendar ─────────────────────────────────────────────────────────

def _ics_url() -> str | None:
    url = os.environ.get(ENV_KEY)
    if url:
        return url.strip()
    try:
        env_file = os.path.join(str(paths.DATA_DIR), "..", ".env.local")
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and key.strip() == ENV_KEY:
                    return value.strip().strip("'\"") or None
    except Exception:  # noqa: BLE001
        pass
    return None


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=15) as response:  # noqa: S310
        return response.read().decode("utf-8", errors="replace")


def _ics_text() -> str | None:
    """The calendar text (24 h cache), or None. Never raises, never logs the URL."""
    try:
        url = _ics_url()
        if not url:
            return None
        cache = os.path.join(str(paths.OUTPUTS_DIR), CACHE_NAME)
        try:
            if time.time() - os.path.getmtime(cache) < CACHE_SECONDS:
                with open(cache, encoding="utf-8") as f:
                    return f.read()
        except OSError:
            pass
        text = _fetch(url)
        try:
            os.makedirs(str(paths.OUTPUTS_DIR), exist_ok=True)
            with open(cache, "w", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass
        return text
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "_ics_text", type(e).__name__)
        return None


def parse_ics(text: str) -> list[dict]:
    """All-day VEVENTs as {summary, date, yearly}. Minimal; never raises."""
    events: list[dict] = []
    try:
        lines: list[str] = []
        for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if raw[:1] in (" ", "\t") and lines:
                lines[-1] += raw[1:]
            else:
                lines.append(raw)
        cur: dict | None = None
        for line in lines:
            if line == "BEGIN:VEVENT":
                cur = {"summary": "", "date": None, "yearly": False}
            elif line == "END:VEVENT":
                if cur and cur["summary"] and cur["date"]:
                    events.append(cur)
                cur = None
            elif cur is not None:
                name, _, value = line.partition(":")
                base = name.split(";")[0].upper()
                if base == "SUMMARY":
                    cur["summary"] = value.replace("\\,", ",").strip()
                elif base == "DTSTART" and "VALUE=DATE" in name.upper() \
                        and len(value.strip()) == 8:
                    v = value.strip()
                    cur["date"] = date(int(v[:4]), int(v[4:6]), int(v[6:8]))
                elif base == "RRULE" and "FREQ=YEARLY" in value.upper():
                    cur["yearly"] = True
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "parse_ics", type(e).__name__)
        return []
    return events


def apply_calendar(occasions: list[dict], events: list[dict], today: date) -> list[dict]:
    """Occasions with ``match`` take their date from the matching ICS event."""
    out = []
    for occ in occasions:
        occ = dict(occ)
        match = str(occ.get("match") or "").strip().lower()
        if match:
            for ev in events:
                if match not in ev["summary"].lower():
                    continue
                d = ev["date"]
                if ev["yearly"]:
                    occ["date"] = f"{d.month:02d}-{d.day:02d}"
                    occ.pop("easter", None)
                elif d >= today - timedelta(days=1):
                    occ["date"] = d
                    occ.pop("easter", None)
                else:
                    continue
                break
        out.append(occ)
    return out


def coming_up(today: date, days: int, config: dict | None = None) -> list[dict]:
    """Upcoming occasions with the optional calendar applied. Never raises."""
    try:
        cfg = config if config is not None else load_config()
        occs = cfg.get("occasions") or []
        text = _ics_text()
        if text:
            try:
                occs = apply_calendar(occs, parse_ics(text), today)
            except Exception:  # noqa: BLE001
                pass
        return upcoming(occs, today, days)
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "coming_up", type(e).__name__)
        return []


def _budget(o: dict) -> str:
    b = o.get("budget_eur")
    try:
        return f", budget {float(b):.0f} EUR" if b is not None else ""
    except (TypeError, ValueError) as e:
        _log.debug("budget not a number: %s", type(e).__name__)
        return ""


def format_line(o: dict) -> str:
    d = o["date"]
    left = o["days_left"]
    when = "today" if left == 0 else "tomorrow" if left == 1 else f"in {left} days"
    return f"{o['name']}: {d.day} {d.strftime('%b')}, {when}{_budget(o)}"


def digest_lines(today: date | None = None) -> list[str]:
    """The "Coming up" lines for the digest. Never raises."""
    try:
        today = today or date.today()
        cfg = load_config()
        days = int(cfg.get("remind_days_before") or DEFAULT_REMIND_DAYS)
        return [format_line(o) for o in coming_up(today, days, cfg)]
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "digest_lines", type(e).__name__)
        return []


def dates_reply(today: date | None = None, days: int = 60) -> str:
    """The /dates reply."""
    today = today or date.today()
    cfg = load_config()
    found = coming_up(today, days, cfg)
    lines = [f"- {format_line(o)}" for o in found] or [f"Nothing in the next {days} days."]
    if cfg.get("gift_pot_eur_month") is not None:
        try:
            lines.append(f"Gift pot: {float(cfg['gift_pot_eur_month']):g} EUR/month")
        except (TypeError, ValueError):
            pass
    return "\n".join(lines)
