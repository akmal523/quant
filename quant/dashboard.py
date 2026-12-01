"""
dashboard.py — Multipage navigation entry (v10.8.2).

Intent: st.Page must reference FILE-based pages so tests can drive navigation
via AppTest.switch_page, so the renderers live in quant/ui/pages.py and the thin
scripts under quant/pages/ call them. This module is the entry: it runs the
startup hooks then st.navigation over the five pages.

Invariants: the sidebar shows the page names only (no name/tagline/version
repeat); page order is Portfolio, Update holdings, History, Full analysis,
Settings.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import streamlit as st

st.set_page_config(page_title="Quant-AI", layout="centered")

# v10.8.0 (Phase 3): responsive layout. Tables scroll horizontally instead of
# clipping at 1280px; the layout collapses cleanly at 390px (phone).
st.markdown(
    """
    <style>
    [data-testid="stDataFrame"] { overflow-x: auto; }
    [data-testid="stDataFrame"] > div { min-width: 0; }
    @media (max-width: 420px) {
      .block-container { padding-left: 0.6rem; padding-right: 0.6rem; }
      [data-testid="stDataFrame"] { font-size: 0.8rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# (script path, title, default) in the fixed order.
# v10.8.2 (section 4): the final five pages, in order.
# v10.14.0: three pages; Full analysis only with Settings -> Advanced. The
# Update holdings and History pages stay as files (Holdings shows both as tabs).
_NAV = [
    ("pages/portfolio.py", "Portfolio", True),
    ("pages/holdings.py", "Holdings", False),
    ("pages/settings.py", "Settings", False),
]
_NAV_ADVANCED = ("pages/analysis.py", "Full analysis", False)
_ALL_PAGES = [*_NAV, _NAV_ADVANCED, ("pages/update.py", "Update holdings", False),
              ("pages/history.py", "History", False)]


def nav_entries(advanced: bool) -> list[tuple[str, str, bool]]:
    """The navigation in order; Full analysis before Settings when advanced."""
    return _NAV[:2] + ([_NAV_ADVANCED] if advanced else []) + _NAV[2:]


def _startup_user_data() -> None:
    """v10.8.1 (A2): migrate legacy repo state and seed the per-user data dir.

    Copy-only and idempotent; never raises. Runs once per session.
    """
    if st.session_state.get("_user_data_ready"):
        return
    try:
        from quant.data.bootstrap import seed_user_data

        seed_user_data()
    except Exception:  # noqa: BLE001
        pass
    st.session_state["_user_data_ready"] = True


# v10.8.7 (T5/R-C4): BOTH startup backfills (display names, valuation catch-up)
# run once per process start, never inside a rerun. A module-level guard (not
# session state) makes them process-scoped, so a rerun writes nothing.
_STARTUP_DONE = False


def _startup_backfill() -> None:
    """Names sync + valuation catch-up, once per process, before first render.

    Documented write-enabled connection exception (app startup); later reads stay
    read-only. Each backfill has bounded retry + exponential backoff and marks its
    stage stale in run_manifest on final failure (v10.8.7, T5/R-C4). Zero writes
    during reruns.
    """
    global _STARTUP_DONE
    if _STARTUP_DONE:
        return
    _STARTUP_DONE = True
    try:
        from quant.data.names import ensure_display_names

        ensure_display_names()
    except Exception:  # noqa: BLE001
        pass
    try:
        from quant.engine import mtm

        mtm.catch_up()
    except Exception:  # noqa: BLE001
        pass


def _startup_staleness() -> None:
    """App-open fallback (v10.7.0, Section 3.5): heal staleness on open.

    If the last successful daily run is older than the previous trading day and
    the runner lock is free, trigger a quiet background refresh and show a
    one-line status. If the lock is busy, show the status line only.
    """
    if st.session_state.get("_staleness_checked"):
        return
    st.session_state["_staleness_checked"] = True
    try:
        from quant.engine import daily
        from quant.engine import lock as lock_mod

        status = daily.staleness_status()
        if not status:
            return
        st.info(status)
        held = lock_mod.read_lock()
        if not (held and lock_mod.pid_alive(held.get("pid"))):
            import subprocess
            import sys

            subprocess.Popen(
                [sys.executable, "-m", "quant.cli", "daily"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:  # noqa: BLE001
        pass


def main() -> None:
    """Run the startup hooks and the multipage navigation (page names only)."""
    _startup_user_data()
    _startup_backfill()
    _startup_staleness()
    from quant.ui import prefs

    shown = nav_entries(prefs.advanced())
    # Every page stays registered (links and old bookmarks keep working); the
    # sidebar lists only the shown ones.
    registered = shown + [e for e in _ALL_PAGES if e[0] not in {p for p, _t, _d in shown}]
    pages = {path: st.Page(path, title=title, default=default)
             for path, title, default in registered}
    nav = st.navigation(list(pages.values()), position="hidden")
    with st.sidebar:
        for path, _title, _default in shown:
            st.page_link(pages[path])
    nav.run()


main()
